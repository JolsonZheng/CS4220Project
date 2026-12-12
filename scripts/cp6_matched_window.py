"""Recompute matched-window descriptive statistics from frozen dashboard exports."""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "data/results/cp6_live"

def timestamp(row):
    return datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))

def summarize(rows):
    n = len(rows)
    sentiments = Counter(r["sentiment"] for r in rows)
    def themes(key):
        counts = Counter(t for r in rows for t in set(r[key]))
        return {t: {"count": c, "pct": round(100*c/n, 3)}
                for t, c in sorted(counts.items())}
    return {
        "n_reviews": n,
        "recommended_count": sum(r["voted_up"] for r in rows),
        "recommended_pct": round(100*sum(r["voted_up"] for r in rows)/n, 3),
        "median_playtime_h": median(r["playtime_at_review_h"] for r in rows if r["playtime_at_review_h"] is not None),
        "median_review_length": median(r["review_length"] for r in rows),
        "sentiment_counts": dict(sorted(sentiments.items())),
        "sentiment_pct": {k: round(100*v/n, 3) for k,v in sorted(sentiments.items())},
        "praise": themes("praise"), "complaints": themes("complaints"),
    }

def main():
    datasets = {}
    for appid in (440, 730):
        report = json.loads((ROOT / f"steam-{appid}-v5.json").read_text(encoding="utf-8-sig"))
        rows = report["reviews"]
        assert report["appid"] == appid and report["model"] == "v5"
        ids = [r["recommendation_id"] for r in rows]
        with (ROOT / f"steam-{appid}-v5.csv").open(encoding="utf-8-sig", newline="") as f:
            csv_ids = [r["recommendation_id"] for r in csv.DictReader(f)]
        assert len(ids) == len(set(ids)) == len(csv_ids) and set(ids) == set(csv_ids)
        assert all(r["appid"] == appid for r in rows)
        datasets[appid] = rows
    start = max(min(map(timestamp, rows)) for rows in datasets.values())
    end = min(max(map(timestamp, rows)) for rows in datasets.values())
    if start > end:
        raise ValueError("No overlapping review dates")
    result = {"model": "v5", "start_utc": start.isoformat(), "end_utc": end.isoformat(),
              "method": "Inclusive intersection of observed creation timestamp ranges; frozen exported predictions; no new inference.",
              "games": {}}
    for appid, rows in datasets.items():
        matched = [r for r in rows if start <= timestamp(r) <= end]
        result["games"][str(appid)] = {"original_count": len(rows), "excluded_count": len(rows)-len(matched), **summarize(matched)}
        with (ROOT / f"matched_{appid}_ids.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["recommendation_id", "created_at"])
            writer.writerows((r["recommendation_id"], r["created_at"]) for r in matched)
    (ROOT / "matched_window_summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
