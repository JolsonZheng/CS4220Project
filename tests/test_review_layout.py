from steam_reviewer.web import render


def test_review_table_layout():
    page = render({'appid': ['440'], 'limit': ['5']})
    assert '<table class="review-table"><colgroup>' in page
    assert 'table-layout:fixed;min-width:820px' in page
    assert 'position:sticky;top:0' in page
    assert 'class="review-id"' in page
    assert 'class="review-text"' in page
    assert 'class="sentiment-label sentiment-' in page
    assert 'aria-label="Individual review predictions" tabindex="0"' in page


def test_comparison_has_two_review_tables():
    page = render({'appid': ['440'], 'compare': ['730'], 'limit': ['5']})
    assert page.count('<table class="review-table">') == 2
