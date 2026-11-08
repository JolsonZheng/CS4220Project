import pytest
import pandas as pd
from steam_reviewer.diagnostics import _exact_mcnemar, _bootstrap_paired, _classification_stats, build_diagnostics


def test_mcnemar_symmetry():
    assert _exact_mcnemar(0, 0) == 1.0
    assert _exact_mcnemar(1, 0) == 1.0
    assert _exact_mcnemar(0, 7) == pytest.approx(.015625)
    assert _exact_mcnemar(7, 0) == pytest.approx(.015625)


def test_bootstrap_deterministic_and_bounds():
    one = _bootstrap_paired([False, True, False], [True, True, True], iterations=200, seed=7)
    assert one == _bootstrap_paired([False, True, False], [True, True, True], iterations=200, seed=7)
    assert 0 <= one[0] <= one[1] <= 1


def test_classification_f1():
    r = _classification_stats(["positive", "negative", "mixed"], ["positive", "positive", "mixed"])
    assert r["positive"]["precision"] == .5
    assert r["negative"]["recall"] == 0
    assert r["mixed"]["f1"] == 1


def test_rejects_bad_reference():
    with pytest.raises(ValueError, match="missing required"):
        build_diagnostics(pd.DataFrame({"sentiment": ["positive"]}))


def test_rejects_false_human_label_source():
    df = pd.DataFrame({"recommendation_id": ["1"], "review_text": ["fun"], "sentiment": ["positive"], "label_source": ["unknown"], "voted_up": [True]})
    with pytest.raises(ValueError, match="label_source"):
        build_diagnostics(df)


def test_diagnostics_end_to_end():
    df = pd.DataFrame({"recommendation_id": ["1", "2"], "review_text": ["great game", "bad game"], "sentiment": ["positive", "negative"], "label_source": ["ai_assisted"] * 2, "voted_up": [True, False]})
    r = build_diagnostics(df, iterations=100)
    assert r["n_reviews"] == 2
    assert r["is_all_human_verified"] is False
    assert sum(r["paired"][k] for k in ("both_correct", "only_v1_correct", "only_v2_correct", "neither_correct")) == 2
    assert "thumbs_up" in r["slices"]["vote_bucket"]
