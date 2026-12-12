"""Checkpoint 5: evidence manifest tying each committed artifact to a commit hash.

The report's Supporting Evidence table names files under ``data/`` and asks the reader
to confirm they exist at the Submission Commit. This module writes
``data/results/evidence_manifest.json`` with, for every artifact: whether it exists,
its sha256, size, the last commit that touched it, and whether it has uncommitted
changes. Run it after the final commit and copy the hashes into the report.

    python -m steam_reviewer.evidence
    python -m steam_reviewer.evidence data/results/440_holdout_first.json data/raw/730
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ARTIFACTS = (
    "data/manual/440_manual_verified_second_50.csv",
    "data/manual/440_manual_verified_second_50_updated.csv",
    "data/manual/730_cp5_reference_50_labeled.csv",
    "data/results/440_holdout_first.json",
    "data/results/440_holdout_errors.csv",
    "data/results/440_holdout_error_categories_verified.csv",
    "data/results/440_holdout_error_categories_suggested.csv",
    "data/results/440_holdout_error_categories_ai_reviewed.csv",
    "data/results/440_cp6_comparison.json",
    "data/results/730_cp6_comparison.json",
    "data/results/cp6_live",
    "data/results/cp6_linux_archive_audit.log",
    "scripts/cp6_matched_window.py",
    "steam_reviewer/web.py",
    "steam_reviewer/dashboard.js",
    "steam_reviewer/dashboard.css",
    "README.md",
    "requirements.txt",
    "data/results/440_vs_730_comparison.json",
    "data/results/440_trends_d.json",
    "data/results/cp5_baseline/440_holdout_first.json",
    "data/results/cp5_baseline/440_holdout_run_01.json",
    "data/results/730_cp5_v3_v4_comparison.json",
    "data/results/730_cp5_overlap.json",
    "data/raw/440",
    "data/raw/730",
    "data/raw/730_cp5_positive",
    "data/raw/730_cp5_negative",
)
OUT = Path("data/results/evidence_manifest.json")


def _git(args, cwd) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file())
    return [path] if path.is_file() else []


def describe(path: str, root: Path = Path(".")) -> dict:
    target = root / path
    files = _files(target)
    entry = {"path": path, "exists": bool(files), "n_files": len(files)}
    if not files:
        return entry
    digest = hashlib.sha256()
    size = 0
    for f in files:
        data = f.read_bytes()
        size += len(data)
        digest.update(f.relative_to(root).as_posix().encode("utf-8") + b"\0" + data)
    entry["sha256"] = digest.hexdigest()
    entry["bytes"] = size
    last = _git(["log", "-1", "--format=%H %cI", "--", path], root)
    if last:
        commit, date = last.split(" ", 1)
        entry["last_commit"], entry["last_commit_date"] = commit, date
    else:
        entry["last_commit"] = None
    status = _git(["status", "--porcelain", "--", path], root)
    entry["uncommitted_changes"] = bool(status) if status is not None else None
    return entry


def branch_status(root: Path = Path("."), branch: str = "main") -> dict:
    """Is HEAD on ``branch``? The report's Submission Commit should be reachable from main,
    so a reader who clones the default branch sees the graded code."""
    head = _git(["rev-parse", "HEAD"], root)
    tip = _git(["rev-parse", branch], root)
    contained = _git(["merge-base", "--is-ancestor", "HEAD", branch], root) is not None
    return {"branch": branch, "branch_tip": tip, "head": head,
            "head_on_branch": bool(head and tip and contained),
            "head_is_branch_tip": bool(head and tip and head == tip)}


def build_manifest(paths=DEFAULT_ARTIFACTS, root: Path = Path("."), branch: str | None = None) -> dict:
    entries = [describe(p, root) for p in paths]
    problems = [f"{e['path']}: missing" for e in entries if not e["exists"]]
    problems += [f"{e['path']}: not committed" for e in entries
                 if e["exists"] and not e.get("last_commit")]
    problems += [f"{e['path']}: has uncommitted changes" for e in entries
                 if e.get("uncommitted_changes")]
    branch_info = branch_status(root, branch) if branch else None
    if branch_info and not branch_info["head_on_branch"]:
        problems.append(f"HEAD is not on {branch}: merge the submission branch into {branch} "
                        "before quoting the Submission Commit")
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "head": _git(["rev-parse", "HEAD"], root),
        "branch": branch_info,
        "artifacts": entries,
        "ok": not problems,
        "problems": problems,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Record sha256 and commit for each evidence artifact.")
    ap.add_argument("paths", nargs="*", help="artifacts (files or directories); default: CP4/CP5 evidence")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--branch", default="main",
                    help="branch the Submission Commit must be on ('' to skip the check)")
    args = ap.parse_args(argv)
    manifest = build_manifest(args.paths or DEFAULT_ARTIFACTS, branch=args.branch or None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Saved {args.out}")
    if not manifest["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
