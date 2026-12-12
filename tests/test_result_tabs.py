from steam_reviewer.web import render


def test_comparison_has_three_views_defaulting_to_summary():
    page = render({'appid':['440'], 'compare':['730'], 'limit':['5']})
    assert 'id="view-comparison" checked' in page
    assert 'id="view-game1"' in page and 'id="view-game2"' in page
    assert 'for="view-comparison">Game comparison' in page
    assert 'for="view-game1">Team Fortress 2' in page
    assert 'for="view-game2">Counter-Strike 2' in page
    assert page.index('class="tab-comparison"') < page.index('class="comparison"') < page.index('class="tab-game1"') < page.index('class="review-table"')
    assert page.count('class="review-table"') == 2


def test_single_game_does_not_require_tabs():
    page = render({'appid':['440'], 'limit':['5']})
    assert 'class="result-tabs"' not in page
    assert page.count('class="review-table"') == 1
