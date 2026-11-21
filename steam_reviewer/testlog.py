"""Run the full pytest suite and keep a dated, commit-stamped log under data/results/.

Checkpoint 4 left seven pytest logs (99 to 113 tests) but none from after the final
fetch.py change, so the reported test count could not be matched to a log. This writes
one log per run with a header naming the commit, whether the tree was clean, and the
Python/pytest versions, followed by pytest's own output:

    python -m steam_reviewer.testlog            # -> data/results/pytest_<date>_<short sha>.log
    python -m steam_reviewer.testlog --label cp5
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path("data/results")


def _git(args) -> str:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def log_path(results_dir: Path, label: str | None, now: datetime, sha: str) -> Path:
    parts = ["pytest"] + ([label] if label else []) + [now.strftime("%Y-%m-%d"), (sha or "nogit")[:7]]
    return Path(results_dir) / ("_".join(parts) + ".log")


def header(now: datetime, sha: str, dirty: bool) -> str:
    return (
        f"# run_at_utc: {now.isoformat()}\n"
        f"# commit: {sha or 'unknown'}\n"
        f"# working_tree_clean: {not dirty}\n"
        f"# python: {platform.python_version()}\n"
        f"# command: {sys.executable} -m pytest -v\n\n"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run pytest and save a dated log.")
    ap.add_argument("--label", default=None)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    sha = _git(["rev-parse", "HEAD"])
    dirty = bool(_git(["status", "--porcelain", "--", "steam_reviewer", "tests"]))
    out = log_path(args.results_dir, args.label, now, sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, "-m", "pytest", "-v"], capture_output=True, text=True,
                          check=False)
    out.write_text(header(now, sha, dirty) + done.stdout + done.stderr, encoding="utf-8")
    tail = (done.stdout.strip().splitlines() or [""])[-1]
    print(f"{tail}\nSaved {out}")
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
