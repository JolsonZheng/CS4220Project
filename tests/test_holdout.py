"""Tests for the Checkpoint 4 holdout workflow and the LLM budget estimate (offline)."""

import json

import pandas as pd
import pytest

from steam_reviewer import budget, holdout

HOLDOUT_ROWS = [
    {"recommendation_id": "101", "review_text": "Great maps but the servers are dead",
     "voted_up": "True", "sentiment": "mixed", "praise": "gameplay",
     "complaints": "multiplayer", "label_source": "human", "notes": ""},
    {"recommendation_id": "102", "review_text": "awesome", "voted_up": "True",
     "sentiment": "positive", "praise": "", "complaints": "", "label_source": "human",
     "notes": ""},
    {"recommendation_id": "103", "review_text": "crashes every match", "voted_up": "False",
     "sentiment": "negative", "praise": "", "complaints": "bugs;multiplayer",
     "label_source": "human", "notes": ""},
    {"recommendation_id": "104", "review_text": "best game ever", "voted_up": "False",
     "sentiment": "negative", "praise": "", "complaints": "", "label_source": "human",
     "notes": "sarcastic"},
]


def _write(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def files(tmp_path):
    hold = _write(tmp_path / "440_manual_v2.csv", HOLDOUT_ROWS)
    dev = _write(tmp_path / "440_manual.csv", [{"recommendation_id": "1", "review_text": "x",
                                                "sentiment": "positive"}])
    return tmp_path, hold, dev


# --- check --------------------------------------------------------------------------

def test_check_accepts_complete_human_holdout():
    r = holdout.check_holdout(pd.DataFrame(HOLDOUT_ROWS), dev_ids=["1"], min_rows=4)
    assert r["ok"], r["problems"]
    assert r["balance"]["thumbs_up"] == 2 and r["balance"]["thumbs_down"] == 2
    assert r["balance"]["true_sentiment_counts"] == {"positive": 1, "negative": 2, "mixed": 1}


def test_check_flags_ai_labels_overlap_and_size():
    rows = [dict(HOLDOUT_ROWS[0], label_source="ai_assisted")] + HOLDOUT_ROWS[1:]
    r = holdout.check_holdout(pd.DataFrame(rows), dev_ids=["102"], min_rows=50)
    text = " | ".join(r["problems"])
    assert not r["ok"]
    assert "not labelled by a person" in text
    assert "development sample" in text
    assert "plan calls for 50" in text


def test_check_flags_missing_label_source_column():
    rows = [{k: v for k, v in row.items() if k != "label_source"} for row in HOLDOUT_ROWS]
    r = holdout.check_holdout(pd.DataFrame(rows), min_rows=1)
    assert any("label_source" in p for p in r["problems"])


# --- first / rerun ------------------------------------------------------------------

def test_first_result_is_frozen(files):
    tmp, hold, dev = files
    out = holdout.record_first(440, hold, dev, results_dir=tmp, min_rows=4)
    saved = json.loads(out.read_text())
    assert saved["provenance"]["holdout_sha256"] == holdout.file_sha256(hold)
    assert saved["provenance"]["rules_sha256"] == holdout.rules_fingerprint()
    assert set(saved["summary"]) == {"keyword_baseline_v1", "keyword_baseline_v2"}
    assert saved["methods"]["keyword_baseline_v2"]["n_compared"] == 4
    with pytest.raises(SystemExit, match="frozen"):
        holdout.record_first(440, hold, dev, results_dir=tmp, min_rows=4)


def test_first_refuses_unready_holdout(files):
    tmp, hold, dev = files
    with pytest.raises(SystemExit, match="not ready"):
        holdout.record_first(440, hold, dev, results_dir=tmp, min_rows=50)


def test_rerun_needs_first_and_numbers_runs(files):
    tmp, hold, dev = files
    with pytest.raises(SystemExit, match="first"):
        holdout.record_rerun(440, hold, dev, results_dir=tmp, min_rows=4)
    holdout.record_first(440, hold, dev, results_dir=tmp, min_rows=4)
    r1 = holdout.record_rerun(440, hold, dev, results_dir=tmp, min_rows=4)
    r2 = holdout.record_rerun(440, hold, dev, results_dir=tmp, min_rows=4)
    assert r1.name == "440_holdout_run_01.json" and r2.name == "440_holdout_run_02.json"
    run = json.loads(r1.read_text())
    assert run["provenance"]["rules_changed_since_first"] is False
    assert run["delta_vs_first"]["keyword_baseline_v2"]["sentiment_accuracy"] == 0.0


def test_rerun_rejects_relabelled_holdout(files):
    tmp, hold, dev = files
    holdout.record_first(440, hold, dev, results_dir=tmp, min_rows=4)
    _write(hold, [dict(HOLDOUT_ROWS[0], sentiment="positive")] + HOLDOUT_ROWS[1:])
    with pytest.raises(SystemExit, match="holdout file changed"):
        holdout.record_rerun(440, hold, dev, results_dir=tmp, min_rows=4)


# --- error review -------------------------------------------------------------------

def test_error_rows_lists_only_disagreements():
    errors = holdout.error_rows(pd.DataFrame(HOLDOUT_ROWS).astype(str))
    ids = set(errors["recommendation_id"])
    # the sarcastic review is predicted positive by both baselines
    assert "104" in ids
    row = errors.set_index("recommendation_id").loc["104"]
    assert row["v2_sentiment"] == "positive" and row["true_sentiment"] == "negative"
    assert list(errors.columns)[-2:] == ["error_category", "notes"]


def test_export_errors_does_not_overwrite(files):
    tmp, hold, _ = files
    out = holdout.export_errors(440, hold, results_dir=tmp)
    assert out.exists()
    with pytest.raises(SystemExit, match="exists"):
        holdout.export_errors(440, hold, results_dir=tmp)


def test_summarize_errors_requires_enough_reviewed():
    errors = pd.DataFrame({"error_category": ["sarcasm", "", "negation"],
                           "true_sentiment": ["negative"] * 3,
                           "v2_sentiment": ["positive", "positive", "negative"]})
    with pytest.raises(ValueError, match="review at least 10"):
        holdout.summarize_errors(errors, min_reviewed=10)
    s = holdout.summarize_errors(errors, min_reviewed=2)
    assert s == {"n_errors": 3, "n_reviewed": 2, "by_category": {"sarcasm": 1, "negation": 1},
                 "v2_sentiment_errors_reviewed": 1,
                 "missed_complaints_reviewed": 0, "missed_complaints_total": 0}


def test_summarize_errors_rejects_unknown_category():
    errors = pd.DataFrame({"error_category": ["typo"], "true_sentiment": ["x"],
                           "v2_sentiment": ["y"]})
    with pytest.raises(ValueError, match="unknown error_category"):
        holdout.summarize_errors(errors, min_reviewed=1)


# --- budget -------------------------------------------------------------------------

def test_budget_counts_batches_and_prices():
    reviews = pd.DataFrame({"recommendation_id": [str(i) for i in range(25)],
                            "review_text": ["fun game " * 10] * 25})
    b = budget.estimate_budget(reviews, batch_size=10, completion_tokens_per_review=50,
                               input_price_per_m=1.0, output_price_per_m=2.0)
    assert b["n_requests"] == 3
    assert b["max_requests_with_retries"] == 6
    assert b["est_completion_tokens"] == 1250
    expected = (b["est_prompt_tokens"] * 1.0 + 1250 * 2.0) / 1e6
    assert b["est_cost_usd"] == round(expected, 4)
    assert b["worst_case_cost_usd"] == round(expected * 2, 4)


def test_budget_without_prices_has_no_cost():
    reviews = pd.DataFrame({"recommendation_id": ["1"], "review_text": ["ok"]})
    b = budget.estimate_budget(reviews)
    assert "est_cost_usd" not in b and b["n_requests"] == 1
