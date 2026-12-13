"""
run_checks.py -- runs the test suite without requiring pytest (see _minipytest.py).

    %USERPROFILE%\\envs\\research\\Scripts\\python.exe tests\\run_checks.py

Once pytest is installed (approval pending as of 2026-12-05) prefer:
    python -m pytest -q tests
which runs exactly the same files.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
for p in (str(SRC), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _minipytest  # noqa: E402

RESULTS = HERE.parent / "results"


def _snapshot() -> dict[str, tuple[int, int]]:
    """name -> (size, mtime_ns) for every file in results/, recursively."""
    if not RESULTS.is_dir():
        return {}
    out = {}
    for p in sorted(RESULTS.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(RESULTS))] = (st.st_size, st.st_mtime_ns)
    return out


if __name__ == "__main__":
    files = sorted(HERE.glob("test_*.py"))
    print(f"running {len(files)} test module(s): {[f.name for f in files]}")
    tmp_root = HERE.parent.parent / "tmp" / "pytest"

    # System rule 2: the tests run on synthetic data, so NOTHING they do may touch
    # results/ -- that directory may only ever be written by a real grid run. A
    # per-test check cannot see a side effect fired by an earlier test (it is already
    # in that test's own "before" snapshot), so the suite is bracketed here, where a
    # stray write by ANY test is visible. Measured: a deliberate stray write inside
    # write_stats_csv was invisible to the per-test assertion and is caught here.
    before = _snapshot()
    rc = _minipytest.run(files, tmp_root)
    after = _snapshot()

    if before != after:
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
        print()
        print("FAIL: the test suite wrote into results/, which only a real grid run may do")
        for label, names in (("added", added), ("removed", removed),
                             ("modified", changed)):
            if names:
                print(f"  {label}: {names}")
        rc = rc or 1
    else:
        print(f"results/ untouched by the suite ({len(before)} file(s) checked)")

    sys.exit(rc)
