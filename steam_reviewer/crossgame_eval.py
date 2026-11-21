"""Checkpoint 5: cross-game sentiment accuracy from two frozen reference evaluations.

``compare.py`` only describes two samples; it cannot say whether v1/v2 are as accurate
on App 730 as on App 440. That needs a separately labelled reference set for the second
game, evaluated once with ``holdout --mode first``. This module reads the two frozen
``<appid>_holdout_first.json`` files and reports, per method, the accuracy on each game,
a 95% Wilson interval, and the gap, together with the checks that decide whether the
gap can be interpreted:

* both evaluations used the same rules (``rules_sha256``),
* every reference row was labelled by a person (``n_human == n_reviews``),
* each reference set has enough thumbs-down reviews (``--min-negative``).

Workflow for App 730 (network and a person are needed for the first three steps):

    python -m steam_reviewer.fetch 730 --max-reviews 300 --review-type negative --raw-dir data/raw_negative
    python -m steam_reviewer.manual_eval 730 --mode balanced --raw-dir data/raw --raw-dir data/raw_negative --min-length 10
    #   label data/manual/730_manual_v2.csv yourself (label_source=human), then
    python -m steam_reviewer.holdout 730 --mode check
    python -m steam_reviewer.holdout 730 --mode first
    python -m steam_reviewer.crossgame_eval 440 730
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RESULTS_DIR = Path("data/results")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion; None when n is 0."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; evaluate that game's reference set with "
            "`python -m steam_reviewer.holdout <appid> --mode first` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _method_block(frozen: dict, name: str) -> dict:
    method = frozen.get("methods", {}).get(name, {})
    n = int(method.get("n_compared") or frozen.get("n_common") or 0)
    acc = method.get("sentiment_accuracy")
    correct = int(round(acc * n)) if acc is not None and n else 0
    themes = method.get("themes", {})
    return {
        "n": n,
        "sentiment_accuracy": acc,
        "accuracy_ci95": wilson_interval(correct, n) if acc is not None else None,
        "sentiment_coverage": method.get("sentiment_coverage"),
        "polar_accuracy": method.get("polar_accuracy"),
        "praise_recall": themes.get("praise", {}).get("recall"),
        "complaints_recall": themes.get("complaints", {}).get("recall"),
    }


def cross_game_accuracy(first: dict, second: dict, first_appid: int, second_appid: int,
                        min_negative: int = 10) -> dict:
    prov_a, prov_b = first.get("provenance", {}), second.get("provenance", {})
    bal_a, bal_b = prov_a.get("balance", {}), prov_b.get("balance", {})
    warnings = []
    if prov_a.get("rules_sha256") != prov_b.get("rules_sha256"):
        warnings.append("the two evaluations used different analyze.py rules; "
                        "re-evaluate one of them so the comparison is paired on the rules")
    for appid, bal in ((first_appid, bal_a), (second_appid, bal_b)):
        if bal.get("n_human") != bal.get("n_reviews"):
            warnings.append(f"App {appid}: not every reference row is labelled by a person")
        if int(bal.get("thumbs_down") or 0) < min_negative:
            warnings.append(f"App {appid}: only {bal.get('thumbs_down', 0)} thumbs-down review(s) "
                            f"(< {min_negative}); negative-class accuracy is not measurable")
    methods = sorted(set(first.get("methods", {})) & set(second.get("methods", {})))
    per_method = {}
    for name in methods:
        a, b = _method_block(first, name), _method_block(second, name)
        gap = (round(b["sentiment_accuracy"] - a["sentiment_accuracy"], 3)
               if a["sentiment_accuracy"] is not None and b["sentiment_accuracy"] is not None else None)
        overlap = (a["accuracy_ci95"] is not None and b["accuracy_ci95"] is not None
                   and a["accuracy_ci95"][0] <= b["accuracy_ci95"][1]
                   and b["accuracy_ci95"][0] <= a["accuracy_ci95"][1])
        per_method[name] = {
            str(first_appid): a,
            str(second_appid): b,
            "accuracy_gap_second_minus_first": gap,
            "intervals_overlap": overlap,
        }
    return {
        "appids": [first_appid, second_appid],
        "reference_balance": {str(first_appid): bal_a, str(second_appid): bal_b},
        "reference_files": {str(first_appid): prov_a.get("holdout_file"),
                            str(second_appid): prov_b.get("holdout_file")},
        "methods": per_method,
        "interpretable": not warnings,
        "warnings": warnings,
        "note": ("Overlapping 95% intervals mean the sample cannot distinguish the two games' "
                 "accuracy; a gap is only evidence of a generalisation difference when the "
                 "intervals separate and there are no warnings."),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Cross-game accuracy from two frozen reference evaluations.")
    ap.add_argument("first_appid", type=int)
    ap.add_argument("second_appid", type=int)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--min-negative", type=int, default=10)
    args = ap.parse_args(argv)
    if args.first_appid == args.second_appid:
        ap.error("provide two different app IDs")
    try:
        first = _load(args.results_dir / f"{args.first_appid}_holdout_first.json")
        second = _load(args.results_dir / f"{args.second_appid}_holdout_first.json")
    except FileNotFoundError as exc:
        ap.error(str(exc))
    result = cross_game_accuracy(first, second, args.first_appid, args.second_appid,
                                 args.min_negative)
    out = args.results_dir / f"{args.first_appid}_vs_{args.second_appid}_accuracy.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
