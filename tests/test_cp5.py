"""Checkpoint 5 additions: v3 complaint cues, error review sheet, matched time windows,
cross-game accuracy, evidence manifest and test-log naming (all offline)."""

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from steam_reviewer import analyze, compare, crossgame_eval, evidence, holdout, testlog


# --- v3 labeler ---------------------------------------------------------------------

@pytest.mark.parametrize("text, theme", [
    ("valve please give this game a proper update the last update was in 2019!", "developer_support"),
    ("It's pretty cool. It would be cooler if the MvM update came out sooner so I can gamble",
     "developer_support"),
    ("Its a really good game it just you will have to get used to the controls", "difficulty"),
    ("the community is cancer", "multiplayer"),
])
def test_v3_finds_implicit_complaints(text, theme):
    v3 = analyze.label_review("1", text, method="v3")
    assert theme in v3["complaints"]
    assert v3["label_method"] == "keyword_baseline_v3"


def test_v3_keeps_plain_praise_and_v2_unchanged():
    text = "best team shooter of all time 10/10"
    assert analyze.label_review("1", text, "v3")["sentiment"] == "positive"
    assert analyze.label_review("1", text, "v3")["complaints"] == []
    # v2 must still miss the update request, so the frozen CP4 result stays reproducible
    v2 = analyze.label_review("2", "give this game a proper update", "v2")
    assert v2["complaints"] == []


def test_v3_negation_flips_new_negative_terms():
    assert analyze.clause_score_v3("not outdated at all") > 0


def test_label_dataframe_accepts_v3():
    frame = pd.DataFrame({"recommendation_id": ["1"], "review_text": ["lost so much money"]})
    labels = analyze.label_dataframe(frame, method="v3")
    assert labels.loc[0, "sentiment"] == "negative"


# --- error review sheet -------------------------------------------------------------

ERRORS = pd.DataFrame([
    {"recommendation_id": "1", "review_text": "Fun", "true_sentiment": "positive",
     "true_praise": "gameplay", "true_complaints": "", "v1_sentiment": "positive",
     "v1_missed": "gameplay", "v1_extra": "", "v2_sentiment": "positive",
     "v2_missed": "gameplay", "v2_extra": "", "error_category": "", "notes": ""},
    {"recommendation_id": "2", "review_text": "give it a proper update", "true_sentiment": "negative",
     "true_praise": "", "true_complaints": "developer_support", "v1_sentiment": "mixed",
     "v1_missed": "developer_support", "v1_extra": "", "v2_sentiment": "mixed",
     "v2_missed": "developer_support", "v2_extra": "", "error_category": "", "notes": ""},
    {"recommendation_id": "3", "review_text": "meh", "true_sentiment": "mixed",
     "true_praise": "", "true_complaints": "", "v1_sentiment": "positive", "v1_missed": "",
     "v1_extra": "", "v2_sentiment": "positive", "v2_missed": "", "v2_extra": "",
     "error_category": "", "notes": ""},
]).astype(str)


def test_review_sheet_orders_missed_complaints_first_and_keeps_suggestions_separate():
    suggestions = pd.DataFrame({"recommendation_id": ["2"], "error_category": ["implicit_complaint"],
                                "notes": ["update request"]})
    sheet = holdout.review_sheet(ERRORS, suggestions)
    assert list(sheet["recommendation_id"]) == ["2", "3", "1"]
    assert sheet.loc[0, "suggested_category"] == "implicit_complaint"
    assert (sheet["error_category"] == "").all() and (sheet["category_source"] == "").all()
    assert list(sheet["priority"]) == [1, 2, 3]


def test_summary_counts_only_human_confirmed_categories():
    sheet = holdout.review_sheet(ERRORS)
    sheet["error_category"] = ["implicit_complaint", "label_ambiguity", "theme_missed"]
    sheet["category_source"] = ["human", "ai_suggested_unverified", "human"]
    s = holdout.summarize_errors(sheet, min_reviewed=2)
    assert s["n_reviewed"] == 2
    assert s["by_category"] == {"implicit_complaint": 1, "theme_missed": 1}
    assert s["missed_complaints_reviewed"] == 1 and s["missed_complaints_total"] == 1
    with pytest.raises(ValueError, match="review at least 3"):
        holdout.summarize_errors(sheet, min_reviewed=3)


def test_summary_rejects_unknown_category_source():
    sheet = holdout.review_sheet(ERRORS)
    sheet["category_source"] = ["me", "", ""]
    with pytest.raises(ValueError, match="category_source"):
        holdout.summarize_errors(sheet, min_reviewed=0)


def test_export_review_sheet_refuses_to_overwrite(tmp_path):
    ERRORS.to_csv(tmp_path / "440_holdout_errors.csv", index=False)
    out = holdout.export_review_sheet(440, results_dir=tmp_path)
    assert out.name == "440_holdout_error_review.csv"
    with pytest.raises(SystemExit, match="exists"):
        holdout.export_review_sheet(440, results_dir=tmp_path)


# --- matched time windows -----------------------------------------------------------

def frame(appid, dates):
    return pd.DataFrame({
        "appid": [appid] * len(dates),
        "recommendation_id": [f"{appid}-{i}" for i in range(len(dates))],
        "review_text": ["great gameplay"] * len(dates),
        "voted_up": [True] * len(dates),
        "review_length": [14] * len(dates),
        "playtime_at_review_h": [1.0] * len(dates),
        "created_at": pd.to_datetime(dates, utc=True),
    })


def test_filter_window_is_half_open():
    f = frame(440, ["2026-10-09 10:00", "2026-10-10 10:00", "2026-10-11 10:00"])
    kept = compare.filter_window(f, "2026-10-10", "2026-10-11")
    assert list(kept["recommendation_id"]) == ["440-1"]
    with pytest.raises(ValueError):
        compare.filter_window(f, "2026-10-11", "2026-10-10")


def test_overlap_window_rejects_disjoint_samples():
    a = frame(440, ["2026-10-09", "2026-10-11"])
    b = frame(730, ["2026-11-08 18:00", "2026-11-08 23:00"])
    with pytest.raises(ValueError, match="do not overlap"):
        compare.matched_windows(a, b, "overlap")


def test_overlap_and_recent_windows():
    a = frame(440, ["2026-11-01", "2026-11-05", "2026-11-08"])
    b = frame(730, ["2026-11-04", "2026-11-08", "2026-11-09"])
    ka, kb, meta = compare.matched_windows(a, b, "overlap")
    assert list(ka["recommendation_id"]) == ["440-1", "440-2"]
    assert list(kb["recommendation_id"]) == ["730-0", "730-1"]
    assert meta["first_dropped"] == 1 and meta["second_dropped"] == 1
    ra, rb, meta = compare.matched_windows(a, b, "recent", days=2)
    assert len(ra) == 1 and len(rb) == 2 and meta["days"] == 2
    with pytest.raises(ValueError):
        compare.matched_windows(a, b, "recent")


def test_cli_align_writes_suffixed_result(tmp_path, monkeypatch):
    a = frame(440, ["2026-11-01", "2026-11-05", "2026-11-08"])
    b = frame(730, ["2026-11-04", "2026-11-08", "2026-11-09"])
    monkeypatch.setattr(compare, "load_raw_dir",
                        lambda appid, raw_dir: a if appid == 440 else b)
    compare.main(["440", "730", "--align", "overlap", "--out-dir", str(tmp_path)])
    saved = json.loads((tmp_path / "440_vs_730_comparison_overlap.json").read_text())
    assert saved["window"]["mode"] == "overlap"
    assert saved["games"]["440"]["review_statistics"]["n_reviews"] == 2


# --- cross-game accuracy ------------------------------------------------------------

def frozen(acc, n=50, down=25, human=None, rules="r1"):
    return {
        "provenance": {"rules_sha256": rules, "holdout_file": "x.csv",
                       "balance": {"n_reviews": n, "n_human": n if human is None else human,
                                   "thumbs_down": down, "thumbs_up": n - down}},
        "n_common": n,
        "methods": {"keyword_baseline_v2": {
            "n_compared": n, "sentiment_accuracy": acc, "sentiment_coverage": 0.5,
            "polar_accuracy": 0.9,
            "themes": {"praise": {"recall": 0.2}, "complaints": {"recall": 0.1}}}},
    }


def test_wilson_interval():
    assert crossgame_eval.wilson_interval(0, 0) is None
    lo, hi = crossgame_eval.wilson_interval(32, 50)
    assert lo < 0.64 < hi and 0.49 < lo < 0.51


def test_cross_game_gap_and_warnings():
    r = crossgame_eval.cross_game_accuracy(frozen(0.64), frozen(0.40), 440, 730)
    m = r["methods"]["keyword_baseline_v2"]
    assert m["accuracy_gap_second_minus_first"] == -0.24
    assert r["interpretable"] is True
    r = crossgame_eval.cross_game_accuracy(frozen(0.64, down=2), frozen(0.6, human=40, rules="r2"),
                                           440, 730)
    assert r["interpretable"] is False
    assert len(r["warnings"]) == 3


def test_cross_game_cli_needs_both_frozen_results(tmp_path):
    (tmp_path / "440_holdout_first.json").write_text(json.dumps(frozen(0.64)))
    with pytest.raises(SystemExit):
        crossgame_eval.main(["440", "730", "--results-dir", str(tmp_path)])
    (tmp_path / "730_holdout_first.json").write_text(json.dumps(frozen(0.5)))
    crossgame_eval.main(["440", "730", "--results-dir", str(tmp_path)])
    assert (tmp_path / "440_vs_730_accuracy.json").exists()


# --- evidence manifest and test logs ------------------------------------------------

def test_evidence_manifest_flags_missing_and_hashes_dirs(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.json").write_text("{}")
    m = evidence.build_manifest(["d", "missing.csv"], root=tmp_path)
    by_path = {e["path"]: e for e in m["artifacts"]}
    assert by_path["d"]["exists"] and len(by_path["d"]["sha256"]) == 64
    assert not by_path["missing.csv"]["exists"]
    assert m["ok"] is False and "missing.csv: missing" in m["problems"]


def test_testlog_path_and_header():
    now = datetime(2026, 11, 20, tzinfo=timezone.utc)
    p = testlog.log_path("data/results", "cp5", now, "abcdef123456")
    assert p.name == "pytest_cp5_2026-11-20_abcdef1.log"
    assert "commit: abcdef123456" in testlog.header(now, "abcdef123456", False)
