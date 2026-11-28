#!/usr/bin/env python3
"""Single source of truth for the pipeline (Jenkinsfile, GitHub Actions and laptops run these).

python ci.py lint    ruff lint + format check
python ci.py unit     unit + property/fuzz tests, coverage >= 95%
python ci.py bench    regenerate results/ and assert every README claim (bench.py --check)
python ci.py all      everything above, in order
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(*cmd: str) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"command failed ({res.returncode}): {' '.join(cmd)}")


def lint() -> None:
    run(PY, "-m", "ruff", "check", "src", "tests", "ci.py", "bench.py")
    run(PY, "-m", "ruff", "format", "--check", "src", "tests", "ci.py", "bench.py")


def unit() -> None:
    run(
        PY,
        "-m",
        "pytest",
        "-q",
        "--cov=hashring",
        "--cov-report=term-missing",
        "--cov-fail-under=95",
        "--junitxml=reports/unit.xml",
    )


def bench() -> None:
    run(PY, "bench.py", "--check")


STAGES = {"lint": lint, "unit": unit, "bench": bench}


def main(argv: list[str]) -> int:
    names = list(STAGES) if argv in ([], ["all"]) else argv
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        print(f"unknown stage(s) {unknown}; choose from {list(STAGES)} or all")
        return 2
    (ROOT / "reports").mkdir(exist_ok=True)
    for n in names:
        t0 = time.monotonic()
        print(f"\n===== stage: {n} =====", flush=True)
        STAGES[n]()
        print(f"===== {n} passed in {time.monotonic() - t0:.1f}s =====", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
