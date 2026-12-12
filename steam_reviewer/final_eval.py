"""Checkpoint 6: reproduce the reported evaluation from committed files, record data
provenance, and consolidate every reference-set comparison in one place.

Checkpoint 5 reported v3/v4 numbers for App 440 and App 730 and a zero-overlap check,
but ``data/results/730_cp5_v3_v4_comparison.json`` and ``730_cp5_overlap.json`` were
not written by any command in the repository. This module makes each of those results
a command that a clean clone can run offline (no API key, no network):

evaluate     score labelers (default v3 and v4) against a reference CSV and write the
             compact summary used in the report, plus the full per-method detail and a
             provenance block (sha256 of the reference file and of analyze.py).
             ``--expect`` compares the result with a committed summary and exits 1 on
             any difference, so the README can say "this must print MATCH".
overlap      count review IDs shared by a reference CSV and one or more raw page
             directories (the Checkpoint 5 independence check).
provenance   freeze every reference set: file sha256, row count, sorted review IDs,
             thumbs-up/down, label_source counts, how the labels were produced, and
             whether each ID is present in the committed raw pages.
consolidate  one table with the Checkpoint 4 first set, the Checkpoint 4 second set,
             the Checkpoint 5 App 440 rerun, and App 730, plus the differences between
             the two Checkpoint 4 sets (shared IDs, balance, accuracy deltas).

    python -m steam_reviewer.final_eval evaluate data/manual/730_cp5_reference_50_labeled.csv \
        --out data/results/730_v3_v4_reproduced.json --expect data/results/730_cp5_v3_v4_comparison.json
    python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50_updated.csv \
        --out data/results/440_v3_v4_reproduced.json
    python -m steam_reviewer.final_eval overlap data/manual/730_cp5_reference_50_labeled.csv \
        --raw-dir data/raw/730 --expect data/results/730_cp5_overlap.json
    python -m steam_reviewer.final_eval provenance
    python -m steam_reviewer.final_eval consolidate
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .evaluate import compare_methods
from .holdout import METHOD_NAMES, file_sha256, rules_fingerprint
from .analyze import label_dataframe

RESULTS_DIR = Path("data/results")

# Every reference set the reports rely on, with how its labels were produced (taken
# from the Checkpoint 4 and 5 reports) and where its reviews came from.
REFERENCE_SETS = {
    "440_dev_30": {
        "file": "data/manual/440_manual.csv",
        "raw_dirs": ["data/raw/440"],
        "labels": "Checkpoint 2 development sample; AI-assisted labels; rules were tuned on it.",
        "used_in": "Checkpoint 2-3 development scores",
    },
    "440_first_50": {
        "file": "data/manual/440_ai_assisted_reference_50.csv",
        "raw_dirs": ["data/raw/440"],
        "labels": "AI-annotated, not human-verified (Checkpoint 4 first set).",
        "used_in": "data/results/440_ai_assisted_comparison_50.json",
    },
    "440_second_50": {
        "file": "data/manual/440_manual_verified_second_50.csv",
        "raw_dirs": ["data/raw/440"],
        "labels": "AI-prelabeled, then reviewed by the developer (not blind).",
        "used_in": "data/results/440_holdout_first.json",
    },
    "440_second_50_updated": {
        "file": "data/manual/440_manual_verified_second_50_updated.csv",
        "raw_dirs": ["data/raw/440"],
        "labels": "Same labels as 440_second_50; notes updated after the developer's review.",
        "used_in": "data/results/cp5_baseline/440_holdout_run_01.json",
    },
    "730_cp5_50": {
        "file": "data/manual/730_cp5_reference_50_labeled.csv",
        "raw_dirs": ["data/raw/730_cp5_positive/730", "data/raw/730_cp5_negative/730"],
        "labels": "AI-assisted (Checkpoint 5); not a blind human reference set.",
        "used_in": "data/results/730_cp5_v3_v4_comparison.json",
    },
}

# Rows of the consolidated table: (label, results file, reference set key).
CONSOLIDATED_ROWS = (
    ("CP4 first set (App 440)", "data/results/440_ai_assisted_comparison_50.json", "440_first_50"),
    ("CP4 second set (App 440)", "data/results/440_holdout_first.json", "440_second_50"),
    ("CP5 rerun (App 440)", "data/results/cp5_baseline/440_holdout_run_01.json",
     "440_second_50_updated"),
    ("CP5 v3/v4 (App 440, reproduced)", "data/results/440_v3_v4_reproduced.json",
     "440_second_50_updated"),
    ("CP6 v3/v4/v5 (App 440)", "data/results/440_cp6_comparison.json", "440_second_50_updated"),
    ("CP6 v3/v4/v5 (App 730)", "data/results/730_cp6_comparison.json", "730_cp5_50"),
    ("CP5 v3/v4 (App 730)", "data/results/730_cp5_v3_v4_comparison.json", "730_cp5_50"),
)


def read_reference(path) -> pd.DataFrame:
    """Read a reference CSV (the Checkpoint 5 files start with a UTF-8 BOM)."""
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    frame.columns = [c.strip().strip('"') for c in frame.columns]
    return frame


def raw_review_ids(raw_dirs) -> set[str]:
    ids: set[str] = set()
    for directory in raw_dirs:
        for page in sorted(Path(directory).glob("*.json")):
            data = json.loads(page.read_text(encoding="utf-8"))
            ids.update(str(r["recommendationid"]) for r in data.get("reviews", []))
    return ids


# --- evaluate -------------------------------------------------------------------------

def compact(method_result: dict) -> dict:
    """The six numbers the Checkpoint 5 report quotes for each labeler."""
    themes = method_result.get("themes", {})
    return {
        "n_reviews": method_result.get("n_compared", 0),
        "sentiment_accuracy": method_result.get("sentiment_accuracy"),
        "praise_precision": themes.get("praise", {}).get("precision"),
        "praise_recall": themes.get("praise", {}).get("recall"),
        "complaint_precision": themes.get("complaints", {}).get("precision"),
        "complaint_recall": themes.get("complaints", {}).get("recall"),
    }


def evaluate_reference(reference_path, methods=("v3", "v4")) -> dict:
    reference_path = Path(reference_path)
    reference = read_reference(reference_path)
    reviews = reference[["recommendation_id", "review_text"]]
    labels = {METHOD_NAMES[m]: label_dataframe(reviews, method=m) for m in methods}
    # compare_methods re-reads the CSV by path; give it a BOM-free copy of the columns.
    clean = RESULTS_DIR / ".reference_clean.csv"
    clean.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(clean, index=False, encoding="utf-8")
    try:
        detail = compare_methods(labels, clean)
    finally:
        clean.unlink(missing_ok=True)
    summary = {m: compact(detail["methods"][METHOD_NAMES[m]]) for m in methods}
    return {
        **summary,
        "provenance": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reference_file": reference_path.as_posix(),
            "reference_sha256": file_sha256(reference_path),
            "rules_sha256": rules_fingerprint(),
            "methods": [METHOD_NAMES[m] for m in methods],
        },
        "detail": detail,
        "predictions": {m: labels[METHOD_NAMES[m]].to_dict(orient="records") for m in methods},
    }


def compare_with_expected(result: dict, expected: dict, tol: float = 0.0015) -> list[str]:
    """Differences between a reproduced summary and a committed one (rounding tolerant)."""
    problems = []
    for method, numbers in expected.items():
        if not isinstance(numbers, dict) or method in ("provenance", "detail", "predictions"):
            continue
        got = result.get(method)
        if got is None:
            problems.append(f"{method}: not reproduced")
            continue
        for key, want in numbers.items():
            have = got.get(key)
            if isinstance(want, (int, float)) and isinstance(have, (int, float)):
                if abs(want - have) > tol:
                    problems.append(f"{method}.{key}: committed {want}, reproduced {have}")
            elif want != have:
                problems.append(f"{method}.{key}: committed {want}, reproduced {have}")
    return problems


# --- overlap --------------------------------------------------------------------------

def overlap(reference_path, raw_dirs) -> dict:
    ref_ids = set(read_reference(reference_path)["recommendation_id"].astype(str))
    raw_ids = raw_review_ids(raw_dirs)
    shared = sorted(ref_ids & raw_ids)
    return {
        "reference_file": Path(reference_path).as_posix(),
        "raw_dirs": [Path(d).as_posix() for d in raw_dirs],
        "evaluation_reviews": len(ref_ids),
        "original_reviews": len(raw_ids),
        "overlapping_reviews": len(shared),
        "overlapping_ids": shared,
    }


# --- provenance -----------------------------------------------------------------------

def _dir_digest(directory: Path) -> dict:
    pages = sorted(directory.glob("*.json"))
    digest = hashlib.sha256()
    n_reviews = 0
    for page in pages:
        data = page.read_bytes()
        digest.update(page.name.encode("utf-8") + b"\0" + data)
        n_reviews += len(json.loads(data.decode("utf-8")).get("reviews", []))
    return {"path": directory.as_posix(), "pages": len(pages), "reviews": n_reviews,
            "sha256": digest.hexdigest()}


def describe_reference(key: str, spec: dict, root: Path = Path(".")) -> dict:
    path = root / spec["file"]
    entry = {"key": key, "file": spec["file"], "labels": spec["labels"],
             "used_in": spec["used_in"], "exists": path.exists()}
    if not path.exists():
        return entry
    frame = read_reference(path)
    ids = sorted(frame["recommendation_id"].astype(str))
    voted = frame.get("voted_up", pd.Series([""] * len(frame))).astype(str).str.lower()
    sources = frame.get("label_source", pd.Series(["unspecified"] * len(frame)))
    raw_dirs = [root / d for d in spec["raw_dirs"]]
    raw_ids = raw_review_ids([d for d in raw_dirs if d.exists()])
    entry.update({
        "sha256": file_sha256(path),
        "n_reviews": len(frame),
        "thumbs_up": int(voted.isin({"true", "1"}).sum()),
        "thumbs_down": int(voted.isin({"false", "0"}).sum()),
        "label_source_counts": {str(k): int(v) for k, v in sources.value_counts().items()},
        "raw_sources": [_dir_digest(d) for d in raw_dirs if d.exists()],
        "ids_missing_from_raw": sorted(set(ids) - raw_ids),
        "review_ids": ids,
    })
    return entry


def build_provenance(root: Path = Path(".")) -> dict:
    sets = [describe_reference(k, s, root) for k, s in REFERENCE_SETS.items()]
    by_key = {s["key"]: set(s.get("review_ids", [])) for s in sets}
    shared = {
        f"{a}&{b}": len(by_key[a] & by_key[b])
        for i, a in enumerate(by_key) for b in list(by_key)[i + 1:]
        if a.split("_")[0] == b.split("_")[0] and by_key[a] and by_key[b]
    }
    return {"created_at": datetime.now(timezone.utc).isoformat(), "reference_sets": sets,
            "shared_ids_between_sets": shared}


# --- consolidate ----------------------------------------------------------------------

def _summary_rows(results: dict) -> dict:
    """Map labeler name -> compact numbers, for both result-file shapes in data/results."""
    if "methods" in results and isinstance(results["methods"], dict):
        return {name.replace("keyword_baseline_", ""): compact(r)
                for name, r in results["methods"].items()}
    return {name: numbers for name, numbers in results.items()
            if isinstance(numbers, dict) and "sentiment_accuracy" in numbers}


def consolidate(root: Path = Path(".")) -> dict:
    rows = []
    for label, path, ref_key in CONSOLIDATED_ROWS:
        file = root / path
        if not file.exists():
            rows.append({"set": label, "results_file": path, "missing": True})
            continue
        for method, numbers in _summary_rows(json.loads(file.read_text(encoding="utf-8"))).items():
            rows.append({"set": label, "reference": ref_key, "method": method,
                         "results_file": path, **numbers})

    first = root / REFERENCE_SETS["440_first_50"]["file"]
    second = root / REFERENCE_SETS["440_second_50"]["file"]
    differences = {}
    if first.exists() and second.exists():
        a, b = read_reference(first), read_reference(second)
        acc = {r["method"]: r["sentiment_accuracy"] for r in rows if r.get("set", "").startswith("CP4 first")}
        acc2 = {r["method"]: r["sentiment_accuracy"] for r in rows if r.get("set", "").startswith("CP4 second")}
        differences = {
            "shared_review_ids": len(set(a["recommendation_id"]) & set(b["recommendation_id"])),
            "first_set_thumbs": _thumbs(a),
            "second_set_thumbs": _thumbs(b),
            "first_set_sentiments": _counts(a["sentiment"]),
            "second_set_sentiments": _counts(b["sentiment"]),
            "accuracy_second_minus_first": {
                m: round(acc2[m] - acc[m], 3) for m in acc if m in acc2
                and acc[m] is not None and acc2[m] is not None
            },
        }
    return {"created_at": datetime.now(timezone.utc).isoformat(), "rows": rows,
            "cp4_set_differences": differences}


def _counts(column: pd.Series) -> dict:
    return {str(k): int(v) for k, v in column.astype(str).str.strip().str.lower().value_counts().items()}


def _thumbs(frame: pd.DataFrame) -> dict:
    voted = frame.get("voted_up", pd.Series([""] * len(frame))).astype(str).str.lower()
    return {"up": int(voted.isin({"true", "1"}).sum()), "down": int(voted.isin({"false", "0"}).sum())}


def _pct(value) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def to_markdown(table: dict) -> str:
    lines = ["| Set | Method | n | Sentiment acc. | Praise P | Praise R | Complaint P | Complaint R |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table["rows"]:
        if r.get("missing"):
            lines.append(f"| {r['set']} | (missing: `{r['results_file']}`) | | | | | | |")
            continue
        lines.append(
            f"| {r['set']} | {r['method']} | {r['n_reviews']} | {_pct(r['sentiment_accuracy'])} | "
            f"{_pct(r['praise_precision'])} | {_pct(r['praise_recall'])} | "
            f"{_pct(r['complaint_precision'])} | {_pct(r['complaint_recall'])} |")
    diff = table.get("cp4_set_differences")
    if diff:
        lines += ["", "Checkpoint 4 first vs second App 440 set:",
                  f"- shared review IDs: {diff['shared_review_ids']}",
                  f"- thumbs up/down: first {diff['first_set_thumbs']}, second {diff['second_set_thumbs']}",
                  f"- reference sentiments: first {diff['first_set_sentiments']}, "
                  f"second {diff['second_set_sentiments']}",
                  f"- accuracy change (second - first): {diff['accuracy_second_minus_first']}"]
    return "\n".join(lines) + "\n"


# --- CLI ------------------------------------------------------------------------------

def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"Saved {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce and consolidate the reported evaluation.")
    sub = ap.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="score labelers against a reference CSV")
    ev.add_argument("reference", type=Path)
    ev.add_argument("--methods", nargs="+", default=["v3", "v4"], choices=sorted(METHOD_NAMES))
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--expect", type=Path, default=None, help="committed summary to match")

    ov = sub.add_parser("overlap", help="review IDs shared with raw page directories")
    ov.add_argument("reference", type=Path)
    ov.add_argument("--raw-dir", type=Path, action="append", required=True)
    ov.add_argument("--out", type=Path, default=None)
    ov.add_argument("--expect", type=Path, default=None)

    pv = sub.add_parser("provenance", help="freeze every reference set")
    pv.add_argument("--out", type=Path, default=RESULTS_DIR / "data_provenance.json")

    co = sub.add_parser("consolidate", help="one table of every comparison")
    co.add_argument("--out", type=Path, default=RESULTS_DIR / "final_comparison.json")
    co.add_argument("--markdown", type=Path, default=RESULTS_DIR / "final_comparison.md")

    args = ap.parse_args(argv)

    if args.command == "evaluate":
        result = evaluate_reference(args.reference, tuple(args.methods))
        _write(args.out, result)
        for method in args.methods:
            print(method, json.dumps(result[method]))
        if args.expect:
            problems = compare_with_expected(result, json.loads(args.expect.read_text(encoding="utf-8")))
            print("MATCH" if not problems else "MISMATCH:\n  " + "\n  ".join(problems))
            return 1 if problems else 0
        return 0

    if args.command == "overlap":
        result = overlap(args.reference, args.raw_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "overlapping_ids"}, indent=2))
        if args.out:
            _write(args.out, result)
        if args.expect:
            want = json.loads(args.expect.read_text(encoding="utf-8"))
            keys = ("evaluation_reviews", "original_reviews", "overlapping_reviews")
            problems = [f"{k}: committed {want.get(k)}, reproduced {result[k]}"
                        for k in keys if k in want and want[k] != result[k]]
            print("MATCH" if not problems else "MISMATCH:\n  " + "\n  ".join(problems))
            return 1 if problems else 0
        return 0

    if args.command == "provenance":
        result = build_provenance()
        _write(args.out, result)
        for s in result["reference_sets"]:
            missing = len(s.get("ids_missing_from_raw", []))
            print(f"{s['key']}: {s.get('n_reviews', 'missing')} reviews, "
                  f"{missing} not found in committed raw pages")
        return 0

    table = consolidate()
    _write(args.out, table)
    _write(args.markdown, to_markdown(table))
    print(to_markdown(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
