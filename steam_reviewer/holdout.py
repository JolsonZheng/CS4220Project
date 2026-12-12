"""Checkpoint 4: independent holdout evaluation, frozen first result and error review.

The Checkpoint 3 numbers come from the 30-review development sample that the v2 rules
were tuned on. This module keeps the Checkpoint 4 holdout honest:

check        validate the holdout CSV before it is used: every row labelled, every
             ``label_source`` == ``human``, no review shared with the development sample,
             and the thumbs-up/down and short/long balance reported
first        evaluate v1 and v2 on the holdout ONCE and write
             ``data/results/<appid>_holdout_first.json`` together with a fingerprint of the
             rules (sha256 of analyze.py) and of the holdout file. Refuses to overwrite it,
             so the first result cannot be replaced after the rules are tuned.
rerun        evaluate again after rule changes -> ``<appid>_holdout_run_NN.json``, with the
             delta against the frozen first result and whether the rules changed
errors       export every review where v1 or v2 disagrees with the human labels (text,
             true/predicted sentiment, missed/extra themes) to
             ``data/results/<appid>_holdout_errors.csv`` with an empty ``error_category``
             column to fill in by hand
review-sheet (Checkpoint 5) order the exported errors for review - missed complaints
             first - into ``<appid>_holdout_error_review.csv``, copying any suggested
             categories into ``suggested_category`` and leaving ``error_category`` and
             ``category_source`` for a person to fill in
error-summary  count the categorised errors -> ``<appid>_holdout_error_summary.json``
             (fails if fewer than ``--min-reviewed`` rows have a category; when the file
             has a ``category_source`` column only rows marked ``human`` count)
rerun        also evaluates keyword_baseline_v3 (Checkpoint 5 complaint cues)

    python -m steam_reviewer.holdout 440 --mode check
    python -m steam_reviewer.holdout 440 --mode first
    python -m steam_reviewer.holdout 440 --mode errors
    #   fill error_category for at least 10 rows, then
    python -m steam_reviewer.holdout 440 --mode error-summary
    #   only now change analyze.py, then
    python -m steam_reviewer.holdout 440 --mode rerun
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import analyze
from .analyze import label_dataframe
from .evaluate import _split_themes, compare_methods
from .manual_eval import check_manual

MANUAL_DIR = Path("data/manual")
RESULTS_DIR = Path("data/results")

ERROR_CATEGORIES = (
    "missing_vocabulary",   # sentiment/theme word not in the keyword lists
    "negation",             # negation handled wrongly ("not bad", "can't stop playing")
    "sarcasm",              # literal words contradict the intent
    "implicit_complaint",   # complaint without a negative word ("tf3 when?")
    "theme_polarity",       # theme found but attached to the wrong polarity
    "theme_missed",         # theme present in the text but not detected
    "spurious_theme",       # theme predicted that the reviewer did not discuss
    "non_english",          # review not in English
    "label_ambiguity",      # the human label itself is debatable
    "other",
)

METHOD_NAMES = {"v1": "keyword_baseline_v1", "v2": "keyword_baseline_v2",
                "v3": "keyword_baseline_v3", "v4": "keyword_baseline_v4", "v5": "keyword_baseline_v5"}

# Category provenance in the error review sheet. Only rows a person confirmed count
# towards the "at least 10 categorised errors" milestone.
CATEGORY_SOURCES = ("human", "ai_suggested_unverified")


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rules_fingerprint() -> str:
    """sha256 of analyze.py: changes whenever the keyword rules change."""
    return file_sha256(analyze.__file__)


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("")


def _default_holdout(appid) -> Path:
    return MANUAL_DIR / f"{appid}_manual_v2.csv"


def _default_dev(appid) -> Path:
    return MANUAL_DIR / f"{appid}_manual.csv"


def check_holdout(holdout: pd.DataFrame, dev_ids=(), min_rows: int = 50) -> dict:
    """Return ``{"ok": bool, "problems": [...], "balance": {...}}`` for a holdout frame."""
    problems = list(check_manual(holdout))
    if len(holdout) < min_rows:
        problems.append(f"only {len(holdout)} reviews; the plan calls for {min_rows}")

    if "label_source" not in holdout.columns:
        problems.append("no label_source column; set it to 'human' for every row you labelled")
        n_human = 0
    else:
        sources = holdout["label_source"].astype(str).str.strip()
        n_human = int((sources == "human").sum())
        if n_human != len(holdout):
            problems.append(f"{len(holdout) - n_human} row(s) not labelled by a person "
                            "(label_source != 'human')")

    overlap = sorted(set(holdout["recommendation_id"].astype(str)) & {str(i) for i in dev_ids})
    if overlap:
        problems.append(f"{len(overlap)} review(s) also in the development sample "
                        f"(first: {overlap[0]})")

    voted = holdout.get("voted_up", pd.Series([""] * len(holdout))).astype(str).str.lower()
    lengths = holdout["review_text"].astype(str).str.len()
    median = float(lengths.median()) if len(lengths) else 0.0
    balance = {
        "n_reviews": int(len(holdout)),
        "n_human": n_human,
        "thumbs_up": int(voted.isin({"true", "1"}).sum()),
        "thumbs_down": int(voted.isin({"false", "0"}).sum()),
        "median_length": median,
        "long_reviews": int((lengths > median).sum()),
        "true_sentiment_counts": {
            s: int((holdout["sentiment"].str.strip().str.lower() == s).sum())
            for s in ("positive", "negative", "mixed")
        },
        "overlap_with_dev": len(overlap),
    }
    return {"ok": not problems, "problems": problems, "balance": balance}


def evaluate_holdout(holdout_path, methods=("v1", "v2")) -> dict:
    holdout = _read(holdout_path)
    reviews = holdout[["recommendation_id", "review_text"]]
    labels = {METHOD_NAMES[m]: label_dataframe(reviews, method=m) for m in methods}
    return compare_methods(labels, Path(holdout_path))


def _provenance(holdout_path, dev_path, check) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "holdout_file": Path(holdout_path).as_posix(),
        "holdout_sha256": file_sha256(holdout_path),
        "dev_file": Path(dev_path).as_posix() if dev_path else None,
        "rules_sha256": rules_fingerprint(),
        "balance": check["balance"],
    }


def _load_checked(appid, holdout_file, dev_file, min_rows):
    holdout_path = Path(holdout_file) if holdout_file else _default_holdout(appid)
    dev_path = Path(dev_file) if dev_file else _default_dev(appid)
    if not holdout_path.exists():
        raise SystemExit(f"Missing {holdout_path}; create it with manual_eval --mode balanced.")
    dev_ids = _read(dev_path)["recommendation_id"] if dev_path.exists() else []
    check = check_holdout(_read(holdout_path), dev_ids, min_rows=min_rows)
    return holdout_path, (dev_path if dev_path.exists() else None), check


def record_first(appid, holdout_file=None, dev_file=None, results_dir=RESULTS_DIR,
                 min_rows=50) -> Path:
    """Evaluate the holdout once and freeze the result. Never overwrites."""
    out = Path(results_dir) / f"{appid}_holdout_first.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: the first holdout result is frozen. "
                         "Use --mode rerun for evaluations after rule changes.")
    holdout_path, dev_path, check = _load_checked(appid, holdout_file, dev_file, min_rows)
    if not check["ok"]:
        raise SystemExit("Holdout not ready: " + "; ".join(check["problems"]))
    result = {"provenance": _provenance(holdout_path, dev_path, check),
              **evaluate_holdout(holdout_path)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out


def _next_run_path(results_dir, appid) -> Path:
    pattern = re.compile(rf"^{appid}_holdout_run_(\d+)\.json$")
    runs = [int(m.group(1)) for p in Path(results_dir).glob(f"{appid}_holdout_run_*.json")
            if (m := pattern.match(p.name))]
    return Path(results_dir) / f"{appid}_holdout_run_{(max(runs) if runs else 0) + 1:02d}.json"


def record_rerun(appid, holdout_file=None, dev_file=None, results_dir=RESULTS_DIR,
                 min_rows=50) -> Path:
    """Evaluate again after rule changes and report the delta against the frozen first run."""
    first_path = Path(results_dir) / f"{appid}_holdout_first.json"
    if not first_path.exists():
        raise SystemExit("Record the first holdout result (--mode first) before any rerun.")
    first = json.loads(first_path.read_text(encoding="utf-8"))
    holdout_path, dev_path, check = _load_checked(appid, holdout_file, dev_file, min_rows)
    if not check["ok"]:
        raise SystemExit("Holdout not ready: " + "; ".join(check["problems"]))
    prov = _provenance(holdout_path, dev_path, check)
    if prov["holdout_sha256"] != first["provenance"]["holdout_sha256"]:
        raise SystemExit("The holdout file changed since the first result; relabelling the "
                         "holdout after seeing results invalidates it. Restore the frozen file.")
    result = evaluate_holdout(holdout_path, methods=("v1", "v2", "v3", "v4"))
    delta = {}
    for name, now in result["summary"].items():
        before = first["summary"].get(name, {})
        delta[name] = {
            k: (round(now[k] - before[k], 3)
                if isinstance(now.get(k), (int, float)) and isinstance(before.get(k), (int, float))
                else None)
            for k in now
        }
    prov["rules_changed_since_first"] = prov["rules_sha256"] != first["provenance"]["rules_sha256"]
    out = _next_run_path(results_dir, appid)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"provenance": prov, "delta_vs_first": delta, **result}, indent=2),
                   encoding="utf-8")
    return out


def _fmt(themes) -> str:
    return ";".join(sorted(themes))


def error_rows(holdout: pd.DataFrame, methods=("v1", "v2")) -> pd.DataFrame:
    """One row per review where any method's sentiment or themes differ from the human label."""
    reviews = holdout[["recommendation_id", "review_text"]]
    preds = {m: label_dataframe(reviews, method=m).set_index("recommendation_id") for m in methods}
    rows = []
    for r in holdout.itertuples(index=False):
        rid = str(r.recommendation_id)
        true_s = str(r.sentiment).strip().lower()
        true_p, true_c = _split_themes(r.praise), _split_themes(r.complaints)
        row = {"recommendation_id": rid, "review_text": r.review_text,
               "true_sentiment": true_s, "true_praise": _fmt(true_p),
               "true_complaints": _fmt(true_c)}
        wrong = False
        for m in methods:
            p = preds[m].loc[rid]
            pred_p, pred_c = _split_themes(p["praise"]), _split_themes(p["complaints"])
            row[f"{m}_sentiment"] = p["sentiment"]
            row[f"{m}_missed"] = _fmt((true_p - pred_p) | (true_c - pred_c))
            row[f"{m}_extra"] = _fmt((pred_p - true_p) | (pred_c - true_c))
            if p["sentiment"] != true_s or row[f"{m}_missed"] or row[f"{m}_extra"]:
                wrong = True
        if wrong:
            row["error_category"] = ""
            row["notes"] = ""
            rows.append(row)
    columns = (["recommendation_id", "review_text", "true_sentiment", "true_praise",
                "true_complaints"]
               + [f"{m}_{k}" for m in methods for k in ("sentiment", "missed", "extra")]
               + ["error_category", "notes"])
    return pd.DataFrame(rows, columns=columns)


def export_errors(appid, holdout_file=None, results_dir=RESULTS_DIR) -> Path:
    holdout_path = Path(holdout_file) if holdout_file else _default_holdout(appid)
    out = Path(results_dir) / f"{appid}_holdout_errors.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; it may already hold your categories. Move it first.")
    errors = error_rows(_read(holdout_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out, index=False)
    return out


def _priority(row) -> tuple:
    """Sort key for the review sheet: missed complaints first, then v2 sentiment
    errors on negative/mixed reviews, then other sentiment errors, then theme-only."""
    missed_complaint = bool(str(row.get("true_complaints", "")).strip()) and any(
        theme in str(row.get(f"{m}_missed", "")).split(";")
        for m in ("v1", "v2")
        for theme in str(row.get("true_complaints", "")).split(";") if theme
    )
    true_s = str(row.get("true_sentiment", ""))
    v2_wrong = str(row.get("v2_sentiment", "")) != true_s
    return (
        0 if missed_complaint else 1,
        0 if v2_wrong and true_s in {"negative", "mixed"} else 1,
        0 if v2_wrong else 1,
    )


def review_sheet(errors: pd.DataFrame, suggestions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the sheet a person fills in to confirm error categories.

    Rows are ordered by :func:`_priority`. Suggested categories (e.g. the Checkpoint 4
    AI suggestions) go in ``suggested_category`` only; ``error_category`` stays empty
    and ``category_source`` is blank until a person writes ``human`` there, so a
    suggestion can never be counted as a confirmed category by accident.
    """
    sheet = errors.copy()
    sheet["recommendation_id"] = sheet["recommendation_id"].astype(str)
    sheet["suggested_category"] = ""
    sheet["suggestion_note"] = ""
    if suggestions is not None and not suggestions.empty:
        sug = suggestions.copy()
        sug["recommendation_id"] = sug["recommendation_id"].astype(str)
        sug = sug.drop_duplicates("recommendation_id").set_index("recommendation_id")
        sheet["suggested_category"] = sheet["recommendation_id"].map(
            sug.get("error_category", pd.Series(dtype=str))).fillna("")
        sheet["suggestion_note"] = sheet["recommendation_id"].map(
            sug.get("notes", pd.Series(dtype=str))).fillna("")
    keys = sheet.apply(lambda r: _priority(r.to_dict()), axis=1)
    sheet = sheet.assign(_key=keys).sort_values("_key", kind="stable").drop(columns="_key")
    sheet.insert(0, "priority", range(1, len(sheet) + 1))
    sheet["error_category"] = ""
    sheet["category_source"] = ""
    sheet["notes"] = ""
    return sheet.reset_index(drop=True)


def export_review_sheet(appid, errors_file=None, suggestions_file=None,
                        results_dir=RESULTS_DIR) -> Path:
    errors_path = Path(errors_file) if errors_file else Path(results_dir) / f"{appid}_holdout_errors.csv"
    if not errors_path.exists():
        raise SystemExit(f"Missing {errors_path}; run --mode errors first.")
    out = Path(results_dir) / f"{appid}_holdout_error_review.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; it may already hold confirmed categories. Move it first.")
    suggestions = _read(suggestions_file) if suggestions_file and Path(suggestions_file).exists() else None
    review_sheet(_read(errors_path), suggestions).to_csv(out, index=False)
    return out


def summarize_errors(errors: pd.DataFrame, min_reviewed: int = 10) -> dict:
    cats = errors["error_category"].astype(str).str.strip()
    if "category_source" in errors.columns:
        sources = errors["category_source"].astype(str).str.strip()
        bad = sorted(set(sources[sources != ""]) - set(CATEGORY_SOURCES))
        if bad:
            raise ValueError(f"unknown category_source value(s) {bad}; use one of {CATEGORY_SOURCES}")
        # A category only counts once a person confirmed it.
        reviewed = errors[(cats != "") & (sources == "human")]
    else:
        reviewed = errors[cats != ""]
    cats = reviewed["error_category"].astype(str).str.strip()
    unknown = sorted(set(cats[cats != ""]) - set(ERROR_CATEGORIES))
    if unknown:
        raise ValueError(f"unknown error_category value(s) {unknown}; use one of {ERROR_CATEGORIES}")
    if len(reviewed) < min_reviewed:
        raise ValueError(f"only {len(reviewed)} error(s) categorised; review at least {min_reviewed}")
    counts = reviewed["error_category"].str.strip().value_counts()
    return {
        "n_errors": int(len(errors)),
        "n_reviewed": int(len(reviewed)),
        "by_category": {k: int(v) for k, v in counts.items()},
        "v2_sentiment_errors_reviewed": int((reviewed["v2_sentiment"] != reviewed["true_sentiment"]).sum())
        if "v2_sentiment" in reviewed else None,
        "missed_complaints_reviewed": int(sum(
            _priority(r.to_dict())[0] == 0 for _, r in reviewed.iterrows())),
        "missed_complaints_total": int(sum(
            _priority(r.to_dict())[0] == 0 for _, r in errors.iterrows())),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Independent holdout evaluation (Checkpoint 4).")
    ap.add_argument("appid", type=int)
    ap.add_argument("--mode", required=True,
                    choices=["check", "first", "rerun", "errors", "review-sheet", "error-summary"])
    ap.add_argument("--errors-file", type=Path, default=None,
                    help="error CSV to read (review-sheet: default <appid>_holdout_errors.csv; "
                         "error-summary: default <appid>_holdout_error_review.csv if present)")
    ap.add_argument("--suggestions-file", type=Path, default=None,
                    help="CSV of suggested categories to copy into suggested_category (review-sheet)")
    ap.add_argument("--holdout-file", type=Path, default=None,
                    help="default data/manual/<appid>_manual_v2.csv")
    ap.add_argument("--dev-file", type=Path, default=None,
                    help="development sample the rules were tuned on (default data/manual/<appid>_manual.csv)")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--min-rows", type=int, default=50)
    ap.add_argument("--min-reviewed", type=int, default=10)
    args = ap.parse_args(argv)

    if args.mode == "check":
        _, _, check = _load_checked(args.appid, args.holdout_file, args.dev_file, args.min_rows)
        print(json.dumps(check, indent=2))
        if not check["ok"]:
            raise SystemExit(1)
    elif args.mode == "first":
        print(f"Saved {record_first(args.appid, args.holdout_file, args.dev_file, args.results_dir, args.min_rows)}")
    elif args.mode == "rerun":
        print(f"Saved {record_rerun(args.appid, args.holdout_file, args.dev_file, args.results_dir, args.min_rows)}")
    elif args.mode == "errors":
        print(f"Saved {export_errors(args.appid, args.holdout_file, args.results_dir)}")
    elif args.mode == "review-sheet":
        print(f"Saved {export_review_sheet(args.appid, args.errors_file, args.suggestions_file, args.results_dir)}")
    else:
        errors_path = args.errors_file
        if errors_path is None:
            review = args.results_dir / f"{args.appid}_holdout_error_review.csv"
            errors_path = review if review.exists() else args.results_dir / f"{args.appid}_holdout_errors.csv"
        summary = summarize_errors(_read(errors_path), args.min_reviewed)
        summary["errors_file"] = Path(errors_path).as_posix()
        out = args.results_dir / f"{args.appid}_holdout_error_summary.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
