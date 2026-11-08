"""Paired, reproducible diagnostics for provisional or human-verified labels.

Never infers that AI-assisted reference labels are human annotations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from .analyze import label_dataframe

SENTIMENTS = ("positive", "negative", "mixed")


def _classification_stats(y_true, y_pred):
    results = {}
    for c in SENTIMENTS:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None
        results[c] = {"support": sum(t == c for t in y_true), "precision": precision,
                      "recall": recall, "f1": f1}
    results["macro_f1"] = sum(results[c]["f1"] or 0 for c in SENTIMENTS) / len(SENTIMENTS)
    results["accuracy"] = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else None
    return results


def _exact_mcnemar(b, c):
    """Two-sided exact binomial McNemar p-value, discordant counts b/c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def _bootstrap_paired(a, b, *, seed=42, iterations=10000):
    """95% percentile bootstrap CI for difference accuracy(b)-accuracy(a)."""
    if not a:
        raise ValueError("empty comparison")
    rng = random.Random(seed)
    n = len(a)
    changes = [int(y) - int(x) for x, y in zip(a, b)]
    samples = [sum(changes[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(iterations)]
    samples.sort()
    return [samples[int(.025 * (iterations - 1))], samples[int(.975 * (iterations - 1))]]


def build_diagnostics(reference: pd.DataFrame, *, seed=42, iterations=10000):
    required = {"recommendation_id", "review_text", "sentiment", "label_source", "voted_up"}
    missing = required - set(reference.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if reference["recommendation_id"].astype(str).duplicated().any():
        raise ValueError("duplicate recommendation_id")
    if not reference["sentiment"].isin(SENTIMENTS).all():
        raise ValueError("invalid or missing reference sentiments")
    if not reference["label_source"].isin(["human", "ai_assisted"]).all():
        raise ValueError("every label_source must be human or ai_assisted")
    if len(reference) == 0:
        raise ValueError("reference is empty")
    reference = reference.copy()
    reference["recommendation_id"] = reference["recommendation_id"].astype(str)
    reviews = reference[["recommendation_id", "review_text"]]
    predictions = {}
    for version in ("v1", "v2"):
        df = label_dataframe(reviews, method=version)
        df["recommendation_id"] = df["recommendation_id"].astype(str)
        predictions[version] = df.set_index("recommendation_id")["sentiment"]
    data = reference.set_index("recommendation_id")
    for version, labels in predictions.items():
        data[f"pred_{version}"] = labels.reindex(data.index)
    if data[["pred_v1", "pred_v2"]].isna().any().any():
        raise ValueError("missing predictions")

    truth = data["sentiment"].tolist()
    correct_v1 = [t == p for t, p in zip(truth, data["pred_v1"])]
    correct_v2 = [t == p for t, p in zip(truth, data["pred_v2"])]
    only_v1 = sum(a and not b for a, b in zip(correct_v1, correct_v2))
    only_v2 = sum(b and not a for a, b in zip(correct_v1, correct_v2))
    def section(frame):
        y = frame["sentiment"].tolist()
        return {v: _classification_stats(y, frame[f"pred_{v}"].tolist()) for v in ("v1", "v2")}

    lengths = data["review_text"].fillna("").astype(str).str.len()
    median = float(lengths.median())
    data["length_bucket"] = ["short_or_median" if x <= median else "long" for x in lengths]
    data["vote_bucket"] = data["voted_up"].astype(str).str.lower().map(
        lambda s: "thumbs_up" if s in ("true", "1") else "thumbs_down" if s in ("false", "0") else "unknown")
    slices = {}
    for key in ("length_bucket", "vote_bucket", "sentiment"):
        slices[key] = {str(val): {"n": len(g), "metrics": section(g)}
                       for val, g in data.groupby(key, dropna=False)}
    rows = []
    for rid, row in data.iterrows():
        if row["pred_v1"] != row["sentiment"] or row["pred_v2"] != row["sentiment"]:
            rows.append({"recommendation_id": str(rid), "reference": row["sentiment"],
                         "v1_prediction": row["pred_v1"], "v2_prediction": row["pred_v2"],
                         "v1_correct": bool(row["pred_v1"] == row["sentiment"]),
                         "v2_correct": bool(row["pred_v2"] == row["sentiment"]),
                         "label_source": row["label_source"],
                         "review_text": str(row["review_text"])})
    result = {
        "n_reviews": len(data), "reference_label_sources": {str(k): int(v) for k, v in data["label_source"].value_counts().items()},
        "is_all_human_verified": bool((data["label_source"] == "human").all()),
        "metrics": section(data),
        "paired": {"both_correct": sum(a and b for a, b in zip(correct_v1, correct_v2)),
                   "only_v1_correct": only_v1, "only_v2_correct": only_v2,
                   "neither_correct": sum(not a and not b for a, b in zip(correct_v1, correct_v2)),
                   "v2_minus_v1_accuracy": (sum(correct_v2) - sum(correct_v1)) / len(data),
                   "accuracy_delta_bootstrap_95pct_ci": _bootstrap_paired(correct_v1, correct_v2, seed=seed, iterations=iterations),
                   "mcnemar_exact_two_sided_p": _exact_mcnemar(only_v1, only_v2),
                   "bootstrap_seed": seed, "bootstrap_iterations": iterations},
        "slices": slices, "median_review_length_chars": median,
        "disagreements": rows,
        "interpretation_note": "Statistical intervals reflect sampling variability within this reference; they do NOT validate AI-assisted ground truth or sampling representativeness."
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired v1/v2 baseline diagnostics")
    parser.add_argument("--reference", default="data/manual/440_ai_assisted_reference_50.csv")
    parser.add_argument("--output", default="data/results/440_diagnostics_50.json")
    parser.add_argument("--errors", default="data/results/440_diagnostics_errors_50.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args(argv)
    ref_path = Path(args.reference)
    reference = pd.read_csv(ref_path, dtype={"recommendation_id": str}).fillna("")
    result = build_diagnostics(reference, seed=args.seed, iterations=args.iterations)
    result["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["reference_file"] = str(ref_path)
    result["reference_sha256"] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    result["rules_sha256"] = hashlib.sha256(Path(__file__).with_name("analyze.py").read_bytes()).hexdigest()
    outfile = Path(args.output)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text(json.dumps(result, indent=2), encoding="utf-8")
    errfile = Path(args.errors)
    errfile.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["disagreements"]).to_csv(errfile, index=False)
    print(json.dumps({"n_reviews": result["n_reviews"], "label_sources": result["reference_label_sources"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
