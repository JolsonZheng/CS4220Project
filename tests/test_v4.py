
from steam_reviewer.analyze import label_review


def test_v4_positive_gameplay():
    result = label_review("1", "This game is really fun", method="v4")
    assert result["sentiment"] == "positive"
    assert "gameplay" in result["praise"]


def test_v4_negated_gameplay():
    result = label_review("2", "This game is not fun", method="v4")
    assert result["sentiment"] == "negative"
    assert "gameplay" not in result["praise"]


def test_v4_mixed_review():
    result = label_review(
        "3",
        "The community is terrible but the game is fun",
        method="v4",
    )
    assert result["sentiment"] == "mixed"
    assert "gameplay" in result["praise"]
    assert "multiplayer" in result["complaints"]


def test_v4_preserves_implicit_complaints():
    text = "Please give this game a proper update"
    v3 = label_review("4", text, method="v3")
    v4 = label_review("4", text, method="v4")
    assert v4["complaints"] == v3["complaints"]


def test_v4_method_name():
    result = label_review("5", "A really fun game", method="v4")
    assert result["label_method"] == "keyword_baseline_v4"
