"""Checkpoint 6: reproduction, provenance and consolidation helpers (offline)."""

import json

import pandas as pd

from steam_reviewer import clean_verify, evidence, final_eval, holdout


def _reference(path, rows, bom=True):
    frame = pd.DataFrame(rows, columns=["recommendation_id", "review_text", "voted_up",
                                        "sentiment", "praise", "complaints", "label_source",
                                        "notes"])
    frame.to_csv(path, index=False, encoding="utf-8-sig" if bom else "utf-8")
    return path


ROWS = [
    ["1", "This game is really fun", "TRUE", "positive", "gameplay", "", "human", ""],
    ["2", "This game is not fun", "FALSE", "negative", "", "gameplay", "human", ""],
    ["3", "The community is terrible but the game is fun", "TRUE", "mixed", "gameplay",
     "multiplayer", "human", ""],
    ["4", "Please give this game a proper update", "FALSE", "negative", "",
     "developer_support", "human", ""],
]


def _page(directory, ids):
    directory.mkdir(parents=True, exist_ok=True)
    reviews = [{"recommendationid": i, "review": "x", "voted_up": True} for i in ids]
    (directory / "page_000.json").write_text(json.dumps({"reviews": reviews}))


def test_v4_registered_for_holdout_runs():
    assert holdout.METHOD_NAMES["v4"] == "keyword_baseline_v4"


def test_read_reference_strips_bom(tmp_path):
    path = _reference(tmp_path / "ref.csv", ROWS)
    assert list(final_eval.read_reference(path).columns)[0] == "recommendation_id"


def test_evaluate_reference_compact_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "RESULTS_DIR", tmp_path / "results")
    path = _reference(tmp_path / "ref.csv", ROWS)
    result = final_eval.evaluate_reference(path, ("v3", "v4"))
    for method in ("v3", "v4"):
        assert result[method]["n_reviews"] == 4
        assert set(result[method]) == {"n_reviews", "sentiment_accuracy", "praise_precision",
                                       "praise_recall", "complaint_precision", "complaint_recall"}
    # v4 only adds gameplay praise, so its praise recall can't be lower than v3's.
    assert (result["v4"]["praise_recall"] or 0) >= (result["v3"]["praise_recall"] or 0)
    assert len(result["provenance"]["reference_sha256"]) == 64
    assert not (tmp_path / "results" / ".reference_clean.csv").exists()


def test_compare_with_expected_flags_differences():
    got = {"v3": {"sentiment_accuracy": 0.58, "praise_recall": 0.182}}
    assert final_eval.compare_with_expected(got, {"v3": {"sentiment_accuracy": 0.58}}) == []
    problems = final_eval.compare_with_expected(got, {"v3": {"praise_recall": 0.273},
                                                      "v4": {"praise_recall": 0.3}})
    assert any("v3.praise_recall" in p for p in problems)
    assert "v4: not reproduced" in problems


def test_overlap_counts_shared_ids(tmp_path):
    path = _reference(tmp_path / "ref.csv", ROWS)
    _page(tmp_path / "raw", ["3", "9", "10"])
    result = final_eval.overlap(path, [tmp_path / "raw"])
    assert result["evaluation_reviews"] == 4
    assert result["original_reviews"] == 3
    assert result["overlapping_ids"] == ["3"]


def test_describe_reference_reports_balance_and_missing_ids(tmp_path):
    _reference(tmp_path / "ref.csv", ROWS)
    _page(tmp_path / "raw", ["1", "2", "3"])
    spec = {"file": "ref.csv", "raw_dirs": ["raw"], "labels": "test", "used_in": "test"}
    entry = final_eval.describe_reference("t", spec, root=tmp_path)
    assert entry["thumbs_up"] == 2 and entry["thumbs_down"] == 2
    assert entry["ids_missing_from_raw"] == ["4"]
    assert entry["label_source_counts"] == {"human": 4}
    assert entry["raw_sources"][0]["reviews"] == 3


def test_consolidate_reads_both_result_shapes(tmp_path, monkeypatch):
    results = tmp_path / "data" / "results"
    results.mkdir(parents=True)
    full = {"methods": {"keyword_baseline_v1": {"n_compared": 50, "sentiment_accuracy": 0.54,
                                                "themes": {"praise": {"precision": 0.5, "recall": 0.1},
                                                           "complaints": {"precision": None, "recall": 0.0}}}}}
    (results / "a.json").write_text(json.dumps(full))
    (results / "b.json").write_text(json.dumps({"v3": {"n_reviews": 50, "sentiment_accuracy": 0.58,
                                                       "praise_precision": 0.333, "praise_recall": 0.182,
                                                       "complaint_precision": 0.857,
                                                       "complaint_recall": 0.545}}))
    monkeypatch.setattr(final_eval, "CONSOLIDATED_ROWS", (
        ("A", "data/results/a.json", "x"), ("B", "data/results/b.json", "y"),
        ("C", "data/results/missing.json", "z")))
    table = final_eval.consolidate(root=tmp_path)
    methods = [(r["set"], r.get("method")) for r in table["rows"]]
    assert ("A", "v1") in methods and ("B", "v3") in methods
    assert any(r.get("missing") for r in table["rows"])
    md = final_eval.to_markdown(table)
    assert "| A | v1 | 50 | 54.0% |" in md and "missing" in md


def test_evidence_branch_check_reported_outside_git(tmp_path):
    m = evidence.build_manifest([], root=tmp_path, branch="main")
    assert m["branch"]["head_on_branch"] is False
    assert any("HEAD is not on main" in p for p in m["problems"])


def test_clean_verify_commands_cover_readme_results():
    names = [name for name, _ in clean_verify.README_COMMANDS]
    assert names[0] == "pytest"
    assert "730 v3/v4 reproduce" in names and "730 overlap" in names
    assert clean_verify.venv_python(clean_verify.Path("v")).name.startswith("python")
