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

if __name__ == "__main__":
    files = sorted(HERE.glob("test_*.py"))
    print(f"running {len(files)} test module(s): {[f.name for f in files]}")
    tmp_root = HERE.parent.parent / "tmp" / "pytest"
    sys.exit(_minipytest.run(files, tmp_root))
