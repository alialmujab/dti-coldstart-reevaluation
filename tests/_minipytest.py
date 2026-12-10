"""
_minipytest.py -- a ~150-line stand-in for the slice of the pytest API the two test
modules use, so the test suite can run in the research environment EXACTLY AS IT IS.

Why this exists: pytest is not installed in %USERPROFILE%\\envs\\research (checked
2026-12-05) and the project rule is not to install packages on the researcher's
machine without approval. The test files are written as ordinary pytest modules, so
once `pip install pytest` is approved they run unchanged under real pytest; until then
`python tests/run_checks.py` executes the same assertions through this shim.

Supported: pytest.approx, pytest.raises, pytest.fail, pytest.skip,
pytest.mark.parametrize, module-scoped and function-scoped fixtures, the built-in
tmp_path_factory / tmp_path / monkeypatch fixtures. Nothing else.
"""

from __future__ import annotations

import inspect
import math
import sys
import tempfile
import traceback
import types
from contextlib import contextmanager
from pathlib import Path


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _close(self, a, b) -> bool:
        if isinstance(b, float) and math.isnan(b):
            return isinstance(a, float) and math.isnan(a)
        tol_abs = self.abs if self.abs is not None else 1e-12
        tol_rel = self.rel if self.rel is not None else 1e-6
        return abs(a - b) <= max(tol_abs, tol_rel * abs(b))

    def __eq__(self, other):
        try:
            iter(self.expected)
        except TypeError:
            return self._close(float(other), float(self.expected))
        return all(self._close(float(x), float(y))
                   for x, y in zip(other, self.expected))

    def __repr__(self):
        return f"approx({self.expected!r})"


class Skipped(Exception):
    pass


@contextmanager
def _raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"expected {exc!r} to be raised")


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value, raising=True):
        old = getattr(target, name)
        self._undo.append((target, name, old))
        setattr(target, name, value)

    def setenv(self, name, value):
        import os

        old = os.environ.get(name)
        self._undo.append((os.environ, name, old))
        os.environ[name] = value

    def undo(self):
        for target, name, old in reversed(self._undo):
            if isinstance(target, dict) or hasattr(target, "__setitem__") and not hasattr(target, name):
                continue
            setattr(target, name, old)
        self._undo.clear()


class _TmpPathFactory:
    def __init__(self, root: Path):
        self.root = root
        self._n = 0

    def mktemp(self, name: str, numbered: bool = True) -> Path:
        self._n += 1
        p = self.root / f"{name}{self._n}"
        p.mkdir(parents=True, exist_ok=True)
        return p


def _make_pytest_module():
    m = types.ModuleType("pytest")
    m.approx = lambda expected, rel=None, abs=None: _Approx(expected, rel, abs)
    m.raises = _raises
    m.skip = lambda reason="": (_ for _ in ()).throw(Skipped(reason))
    m.fail = lambda reason="": (_ for _ in ()).throw(AssertionError(reason))

    def fixture(func=None, *, scope="function", **kw):
        def deco(f):
            f._is_fixture = True
            f._scope = scope
            return f

        return deco(func) if func is not None else deco

    m.fixture = fixture

    class _Mark:
        @staticmethod
        def parametrize(argnames, argvalues):
            names = [a.strip() for a in argnames.split(",")]

            def deco(f):
                # stacked @parametrize decorators accumulate and are expanded as a
                # cartesian product, like real pytest
                existing = list(getattr(f, "_paramsets", []))
                existing.append((names, list(argvalues)))
                f._paramsets = existing
                return f

            return deco

        def __getattr__(self, item):
            def deco(*a, **k):
                def inner(f):
                    return f

                return inner if not a or not callable(a[0]) else a[0]

            return deco

    m.mark = _Mark()
    return m


def run(test_files: list[Path], tmp_root: Path) -> int:
    sys.modules.setdefault("pytest", _make_pytest_module())
    import importlib.util

    tmp_root.mkdir(parents=True, exist_ok=True)
    factory = _TmpPathFactory(Path(tempfile.mkdtemp(dir=tmp_root)))
    n_pass = n_fail = n_skip = 0
    failures = []
    skips: list[str] = []

    for path in test_files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = mod
        try:
            spec.loader.exec_module(mod)
        except (Exception, SystemExit):
            # a module that cannot even be imported is ONE failure, not a dead suite
            n_fail += 1
            failures.append(f"{path.stem} (import)\n" + traceback.format_exc())
            print(f"  FAIL {path.stem} (import)")
            continue
        fixtures = {n: f for n, f in vars(mod).items()
                    if callable(f) and getattr(f, "_is_fixture", False)}
        cache: dict[str, object] = {}

        def resolve(name):
            if name == "tmp_path_factory":
                return factory
            if name == "tmp_path":
                return factory.mktemp("tmp")
            if name == "monkeypatch":
                return _MonkeyPatch()
            if name in cache:
                return cache[name]
            f = fixtures[name]
            kwargs = {p: resolve(p) for p in inspect.signature(f).parameters}
            val = f(**kwargs)
            if f._scope in ("module", "session"):
                cache[name] = val
            return val

        tests = [(n, f) for n, f in vars(mod).items()
                 if n.startswith("test_") and callable(f)]
        for name, func in tests:
            paramsets = getattr(func, "_paramsets", None)
            cases = [({}, "")]
            if paramsets:
                import itertools

                expanded = []
                for names, values in paramsets:
                    opts = []
                    for v in values:
                        v = v if isinstance(v, (tuple, list)) else (v,)
                        opts.append((dict(zip(names, v)), "-".join(map(str, v))))
                    expanded.append(opts)
                cases = []
                for combo in itertools.product(*expanded):
                    bound_: dict = {}
                    labels = []
                    for d, lab in combo:
                        bound_.update(d)
                        labels.append(lab)
                    cases.append((bound_, f"[{'-'.join(labels)}]"))
            for bound, label in cases:
                sig = inspect.signature(func).parameters
                kwargs = dict(bound)
                try:
                    # fixture resolution is INSIDE the try: a fixture that raises (or
                    # skips, e.g. because the processed data is not on disk) used to
                    # escape and kill the whole runner, so the suite stopped silently
                    # halfway. Found 2026-12-11 on a clean clone.
                    for p in sig:
                        if p not in kwargs:
                            kwargs[p] = resolve(p)
                    func(**kwargs)
                    n_pass += 1
                    print(f"  PASS {path.stem}::{name}{label}")
                except FileNotFoundError as exc:
                    # class 2 of tests/conftest.py: the PROCESSED DATA is a missing
                    # INPUT, not a failing test. Git does not track
                    # data/processed/*.parquet (src/data.py raises exactly this message),
                    # so on a fresh clone these tests must skip loudly instead of
                    # failing. The real data check has no skip path: it lives in
                    # `run_all.py --blocks preflight`, which verifies every manifest
                    # checksum and processed-data digest on the machine that runs the
                    # grid.
                    if "run data_prep.py first" not in str(exc):
                        n_fail += 1
                        failures.append(f"{path.stem}::{name}{label}\n"
                                        + traceback.format_exc())
                        print(f"  FAIL {path.stem}::{name}{label}")
                        continue
                    n_skip += 1
                    msg = "processed data absent (run `python src/data_prep.py` first)"
                    skips.append(f"{path.stem}::{name}{label}: {msg}")
                    print(f"  SKIP {path.stem}::{name}{label} ({msg})")
                except Skipped as exc:
                    n_skip += 1
                    skips.append(f"{path.stem}::{name}{label}: {exc}")
                    print(f"  SKIP {path.stem}::{name}{label} ({exc})")
                # SystemExit is a BaseException: the production code uses it for every
                # hard gate, so an unexpected one must fail the TEST, not kill the run
                except (Exception, SystemExit):
                    n_fail += 1
                    failures.append(f"{path.stem}::{name}{label}\n"
                                    + traceback.format_exc())
                    print(f"  FAIL {path.stem}::{name}{label}")

    print(f"\n{n_pass} passed, {n_fail} failed, {n_skip} skipped")
    if skips:
        # a skip must be LOUD: a silent skip is how a vacuous suite comes to look green
        print("\nSKIPPED (each one with its reason -- read them):")
        for s in skips:
            print("  - " + s)
    for f in failures:
        print("\n" + "=" * 70 + "\n" + f)
    return 1 if n_fail else 0
