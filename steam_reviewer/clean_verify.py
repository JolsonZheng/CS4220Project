"""Checkpoint 6: follow the README from a clean clone and keep the log.

Clones the repository (a local path or a URL) at a branch into a fresh temporary
directory, creates a new virtual environment there, installs ``requirements.txt``,
and runs the README's offline verification commands one by one. Every command's exit
code and output are written to ``data/results/clean_clone_<date>_<sha>.log`` in the
repository you ran it from, so the log can be committed as evidence.

    python -m steam_reviewer.clean_verify                      # clone this repo's main branch
    python -m steam_reviewer.clean_verify --branch main --source https://github.com/<owner>/<repo>.git

Works on Windows (PowerShell) and Linux/macOS; needs git and network access for
``pip install`` only. Nothing is fetched from Steam.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path("data/results")

# Offline README workflows; each must exit 0. No live Steam requests.
README_COMMANDS = (
    ("pytest", ["-m", "pytest", "-q"]),
    ("440 reference check", ["-m", "steam_reviewer.holdout", "440", "--mode", "check",
                             "--holdout-file", "data/manual/440_manual_verified_second_50_updated.csv"]),
    ("730 v3/v4 reproduce", ["-m", "steam_reviewer.final_eval", "evaluate",
                             "data/manual/730_cp5_reference_50_labeled.csv",
                             "--out", "data/results/730_v3_v4_reproduced.json",
                             "--expect", "data/results/730_cp5_v3_v4_comparison.json"]),
    ("440 v3/v4 reproduce", ["-m", "steam_reviewer.final_eval", "evaluate",
                             "data/manual/440_manual_verified_second_50_updated.csv",
                             "--out", "data/results/440_v3_v4_reproduced.json"]),
    ("730 overlap", ["-m", "steam_reviewer.final_eval", "overlap",
                     "data/manual/730_cp5_reference_50_labeled.csv", "--raw-dir", "data/raw/730",
                     "--expect", "data/results/730_cp5_overlap.json"]),
    ("440 CP6 reproduce", ["-m", "steam_reviewer.final_eval", "evaluate",
                            "data/manual/440_manual_verified_second_50_updated.csv", "--methods", "v3", "v4", "v5",
                            "--out", "data/results/440_cp6_reproduced.json",
                            "--expect", "data/results/440_cp6_comparison.json"]),
    ("730 CP6 reproduce", ["-m", "steam_reviewer.final_eval", "evaluate",
                            "data/manual/730_cp5_reference_50_labeled.csv", "--methods", "v3", "v4", "v5",
                            "--out", "data/results/730_cp6_reproduced.json",
                            "--expect", "data/results/730_cp6_comparison.json"]),
    ("provenance", ["-m", "steam_reviewer.final_eval", "provenance",
                    "--out", "data/results/data_provenance.json"]),
    ("consolidate", ["-m", "steam_reviewer.final_eval", "consolidate"]),
    ("CP4 first set", ["-m", "steam_reviewer.final_eval", "evaluate",
                       "data/manual/440_ai_assisted_reference_50.csv", "--methods", "v1", "v2",
                       "--out", "data/results/440_cp4_first_reproduced.json"]),
    ("CP4 second set", ["-m", "steam_reviewer.final_eval", "evaluate",
                        "data/manual/440_manual_verified_second_50.csv", "--methods", "v1", "v2",
                        "--out", "data/results/440_cp4_second_reproduced.json"]),
    ("matched time window", ["scripts/cp6_matched_window.py"]),
    ("saved game comparison", ["-m", "steam_reviewer.compare", "440", "730"]),
    ("saved daily trends", ["-m", "steam_reviewer.trends", "440", "--frequency", "D", "--min-reviews", "10"]),
)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(cmd, cwd, timeout=1800) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                              check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def verify(source: str, branch: str, keep: bool = False) -> tuple[bool, str, str]:
    """Return (all_ok, log_text, cloned_commit)."""
    work = Path(tempfile.mkdtemp(prefix="steam_reviewer_clean_"))
    clone = work / "repo"
    log = [f"# run_at_utc: {datetime.now(timezone.utc).isoformat()}",
           f"# source: {source}", f"# branch: {branch}",
           f"# host_python: {platform.python_version()} ({platform.system()})", ""]
    ok = True
    sha = ""
    try:
        steps = [("git clone", ["git", "clone", "--branch", branch, "--depth", "1", source, str(clone)], work)]
        code, out = _run(steps[0][1], work)
        log += [f"## git clone -> exit {code}", _tail(out), ""]
        if code != 0:
            return False, "\n".join(log), sha
        _, sha = _run(["git", "rev-parse", "HEAD"], clone)
        sha = sha.strip()
        log.insert(3, f"# commit: {sha}")

        venv = clone / ".venv"
        code, out = _run([sys.executable, "-m", "venv", str(venv)], clone)
        log += [f"## python -m venv .venv -> exit {code}", _tail(out), ""]
        py = str(venv_python(venv))
        code, out = _run([py, "-m", "pip", "install", "-r", "requirements.txt"], clone)
        log += [f"## pip install -r requirements.txt -> exit {code}", _tail(out, 15), ""]
        if code != 0:
            return False, "\n".join(log), sha
        _, freeze = _run([py, "-m", "pip", "freeze"], clone)
        log += ["## pip freeze", freeze.strip(), ""]

        for name, args in README_COMMANDS:
            code, out = _run([py, *args], clone)
            ok = ok and code == 0
            log += [f"## {name}: python {' '.join(args)} -> exit {code}", _tail(out), ""]
        log.append(f"# RESULT: {'ALL COMMANDS PASSED' if ok else 'SOME COMMANDS FAILED'}")
        return ok, "\n".join(log), sha
    finally:
        if keep:
            print(f"Clone kept at {clone}")
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Follow the README in a clean clone and save a log.")
    ap.add_argument("--source", default=str(Path(".").resolve()),
                    help="repository to clone (default: this working copy)")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--keep", action="store_true", help="keep the temporary clone")
    args = ap.parse_args(argv)
    ok, text, sha = verify(args.source, args.branch, keep=args.keep)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = args.results_dir / f"clean_clone_{date}_{(sha or 'nocommit')[:7]}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text.splitlines()[-1])
    print(f"Saved {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
