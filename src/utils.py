"""
utils.py -- seeding, git gate, environment capture, run directories, logging, timers.

Implements: design.md section 9.6 (run directory layout, run-id, seeds, determinism
statement, git gate "the runner refuses to start if git status --porcelain is
non-empty") and the CLAUDE.md storage rule (HF_HOME / TORCH_HOME on D:).

Import this module BEFORE anything that may download pretrained weights: importing it
sets HF_HOME and TORCH_HOME from config.yaml.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

# --------------------------------------------------------------------------- paths
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent              # .../experiment  (the git repository root)
CONFIG_PATH = SRC_DIR / "config.yaml"


def load_config(path: Path | str | None = None) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CFG = load_config()

# Storage rule (CLAUDE.md): caches of pretrained weights must stay on D:.
os.environ.setdefault("HF_HOME", str(CFG["paths"]["hf_home"]))
os.environ.setdefault("TORCH_HOME", str(CFG["paths"]["torch_home"]))


def repo_path(key_or_rel: str) -> Path:
    """Resolve a config path key (or a relative path) against the repo root."""
    rel = CFG["paths"].get(key_or_rel, key_or_rel)
    p = Path(rel)
    return p if p.is_absolute() else (REPO_ROOT / p)


# ----------------------------------------------------------------------------- git
def _git_exe() -> str:
    exe = shutil.which("git")
    if exe:
        return exe
    fallback = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MinGit/cmd/git.exe"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("git not found in PATH nor at the MinGit fallback location")


def git_run(*args: str) -> str:
    out = subprocess.run(
        [_git_exe(), "-C", str(REPO_ROOT), *args],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def git_commit() -> str:
    try:
        return git_run("rev-parse", "HEAD")
    except Exception:
        return "nogit"


def git_is_dirty() -> tuple[bool, str]:
    try:
        status = git_run("status", "--porcelain")
    except Exception as exc:
        return True, f"git status failed: {exc!r}"
    return bool(status.strip()), status


def require_clean_repo(allow_dirty: bool = False) -> dict:
    """design 9.6: the runner refuses to start on a dirty tree.

    Returns the git stamp recorded in config.json.  `allow_dirty=True` is for
    debugging only and stamps {"dirty": true} into every run it produces.
    """
    dirty, status = git_is_dirty()
    commit = git_commit()
    stamp = {"commit": commit, "commit7": commit[:7], "dirty": bool(dirty)}
    if dirty and not allow_dirty:
        raise SystemExit(
            "ABORT: the experiment repository is not clean, so results could not be\n"
            "attributed to a code version (design.md section 9.6).\n"
            "Commit your changes, or pass --allow-dirty for a throw-away debug run.\n"
            f"--- git status --porcelain ---\n{status}"
        )
    if dirty:
        stamp["dirty_status"] = status
    return stamp


# --------------------------------------------------------------------------- seeds
def setting_index(setting: str) -> int:
    order = CFG["runtime"]["settings_order"]
    if setting not in order:
        raise KeyError(f"unknown setting {setting!r}; known: {order}")
    return order.index(setting)


def seed_for(fold: int, setting: str) -> int:
    """design 9.6: seed = 1000 * fold + setting_index."""
    return 1000 * int(fold) + setting_index(setting)


def set_seed(seed: int) -> None:
    """Seed every library we use. cudnn.benchmark stays on (design 9.6).

    § 9.6 also names "the DataLoader generator": there is no torch DataLoader in this
    pipeline (`data.iterate_batches` walks index batches with a local
    `np.random.Generator`, seeded from this same seed in `train.train_neural`), so the
    equivalent object is seeded -- the clause is satisfied, not skipped.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = bool(CFG["training"]["cudnn_benchmark"])
    except Exception:
        pass


# --------------------------------------------------------------- environment capture
def env_report() -> dict:
    """design 9.6 env.json: versions + GPU + driver, captured per run."""
    rep: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": {},
        "gpu": {},
    }
    for mod in ("numpy", "scipy", "polars", "pyarrow", "pandas", "sklearn", "torch",
                "torch_geometric", "rdkit", "optuna", "yaml"):
        try:
            m = __import__(mod)
            rep["packages"][mod] = getattr(m, "__version__", "unknown")
        except Exception as exc:
            rep["packages"][mod] = f"missing ({exc.__class__.__name__})"
    try:
        from rdkit import rdBase

        rep["packages"]["rdkit"] = rdBase.rdkitVersion
    except Exception:
        pass
    try:
        import torch

        rep["gpu"] = {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "total_memory_gb": (
                round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
                if torch.cuda.is_available() else None
            ),
        }
    except Exception as exc:
        rep["gpu"] = {"error": repr(exc)}
    try:
        nv = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        rep["gpu"]["driver_version"] = nv.stdout.strip() or None
    except Exception:
        rep["gpu"]["driver_version"] = None
    return rep


# ------------------------------------------------------------------- run directories
def make_run_id(dataset: str, regime: str, fold: int, setting: str, git7: str,
                arm: str | None = None) -> str:
    """design 9.6: `{dataset}_{regime}_f{fold}_{setting}_{YYYYMMDDHHMMSS}_{git7}`, and
    for A5 runs the `_{arm}` field is inserted **after the fold**, giving
    `davis_a5-C1_f0_warm_M2_graphdta_...` -- the layout § 9.6 prescribes."""
    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    mid = f"f{fold}" if arm is None else f"f{fold}_{arm}"
    return f"{dataset}_{regime}_{mid}_{setting}_{ts}_{git7}"


def create_run_dir(run_id: str, root: Path | None = None) -> Path:
    d = (root or repo_path("runs")) / run_id
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(path: Path | str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path | str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------- logging
@contextmanager
def file_lock(target: Path | str, timeout_s: float = 1800.0, poll_s: float = 0.25):
    """Cross-process exclusive lock for one shared artefact (`<target>.lock`).

    Needed because parallel runs share the molecular-graph cache, the ECFP/AAC caches
    and the Optuna SQLite storage: two processes writing the same file corrupt it
    silently. `O_CREAT | O_EXCL` is atomic on NTFS; a stale lock older than
    `timeout_s` is broken with a warning so a killed process cannot block the batch
    forever.
    """
    lock = Path(str(target) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fd = None
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {datetime.now().isoformat()}".encode())
            break
        except FileExistsError:
            age = time.time() - lock.stat().st_mtime if lock.exists() else 0.0
            if age > timeout_s:
                logging.getLogger("utils").warning(
                    "breaking stale lock %s (age %.0f s)", lock, age)
                try:
                    lock.unlink()
                except OSError:
                    pass
                continue
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"could not acquire {lock} within {timeout_s} s")
            time.sleep(poll_s)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock.unlink()
        except OSError:
            pass


def get_logger(name: str, logfile: Path | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


@contextmanager
def timer(label: str, sink: dict | None = None, log: logging.Logger | None = None):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if sink is not None:
        sink[label] = round(dt, 3)
    if log is not None:
        log.info("%s took %.2f s", label, dt)


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def gpu_mem_report() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        }
    except Exception:
        return {}


def host_ram_report() -> dict:
    """Process RSS, used for the design R1 "RAM headroom logged each run" watch."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        h = kernel32.GetCurrentProcess()
        ok = 0
        for dll, name in ((kernel32, "K32GetProcessMemoryInfo"),
                          (ctypes.windll.psapi, "GetProcessMemoryInfo")):
            try:
                fn = getattr(dll, name)
                fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
                fn.restype = wintypes.BOOL
                ok = fn(h, ctypes.byref(pmc), pmc.cb)
            except Exception:
                ok = 0
            if ok:
                break
        if not ok:
            return {"ram_report_error": "GetProcessMemoryInfo failed"}
        return {
            "peak_working_set_gb": round(pmc.PeakWorkingSetSize / 2**30, 3),
            "working_set_gb": round(pmc.WorkingSetSize / 2**30, 3),
        }
    except Exception:
        return {}
