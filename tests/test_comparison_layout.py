from steam_reviewer.web import render, comparison_panel


def test_comparison_summary_precedes_details():
    page = render({'appid':['440'], 'compare':['730'], 'limit':['5']})
    assert page.index('Game comparison</h2>') < page.index('Team Fortress 2</h2>')
    assert page.count('class="comparison-table"') == 4
    assert 'Team Fortress 2' in page and 'Counter-Strike 2' in page
    assert page.count('class="review-table"') == 2


def test_single_game_has_no_comparison_summary():
    assert 'class="comparison"' not in render({'appid':['440'], 'limit':['5']})


def test_comparison_normalizes_rates_and_includes_missing_themes():
    def game(appid, name, n, count, theme):
        stats = dict(n_reviews=n, pct_positive=80, median_playtime_at_review_h=5,
                     median_review_length=20, first_review='2026-01-01', last_review='2026-01-02')
        insights = dict(sentiment_counts={'positive':count}, top_praise={theme:count}, top_complaints={})
        return appid, name, stats, insights, None
    page = comparison_panel([game(1,'A < B',10,5,'story'),game(2,'C',20,5,'gameplay')])
    assert '5 (50.0%)' in page and '5 (25.0%)' in page and '0 (0.0%)' in page
    assert 'A &lt; B' in page and 'No themes detected' in page
