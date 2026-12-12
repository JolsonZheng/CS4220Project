from datetime import date
from unittest.mock import Mock
import pytest
from steam_reviewer import web


def test_relative_range_inclusive():
    assert web.date_window({'window':['7']}, date(2026,12,11)) == (date(2026,12,5),date(2026,12,11))


def test_invalid_range():
    with pytest.raises(ValueError):
        web.date_window({'window':['custom'],'start':['2026-12-11'],'end':['2026-12-01']})


def test_date_filter_before_limit():
    stats,_,rows=web.analyze_game(440,1000,'v5','saved',date(2026,10,9),date(2026,10,9))
    assert stats['n_reviews'] > 0 and set(rows.created_at.dt.date)=={date(2026,10,9)}
    assert len(rows)<200


def test_empty_range():
    with pytest.raises(ValueError,match='No sampled reviews'):
        web.analyze_game(440,10,'v5','saved',date(2025,1,1),date(2025,1,2))


def test_shared_window_and_nonoverlap_warning():
    page=web.render({'appid':['440'],'compare':['730'],'window':['custom'],'start':['2026-10-01'],'end':['2026-11-30']})
    assert 'Shared requested UTC window: 2026-10-01 to 2026-11-30' in page
    assert 'Observed date ranges do not overlap' in page


def test_trend_counts_and_sample_size():
    _,_,rows=web.analyze_game(440,20,'v5','saved')
    points=web.trend_points(rows)
    assert sum(p['n_reviews'] for p in points)==20
    for p in points:
        assert sum(p['predicted_sentiment'].values())==p['n_reviews']
        assert p['sufficient_sample']==(p['n_reviews']>=5)


def test_dashboard_fixed_model(monkeypatch):
    original=web.analyze_game
    spy=Mock(side_effect=original)
    monkeypatch.setattr(web,'analyze_game',spy)
    page=web.render({'appid':['440'],'method':['v1'],'limit':['5']})
    assert spy.call_args.args[2]=='v5' and 'name="method"' not in page


def test_live_cache(monkeypatch):
    monkeypatch.setattr(web,'CACHE',web.OrderedDict())
    fetch=Mock(return_value=iter([{'reviews':[]}]))
    monkeypatch.setattr(web,'iter_pages',fetch)
    assert web.fetch_sample(440,100)==web.fetch_sample(440,100)
    fetch.assert_called_once()


def test_autocomplete(monkeypatch):
    response=Mock(); response.json.return_value={'items':[{'id':620,'name':'Portal 2','type':'app'}]}
    monkeypatch.setattr(web.requests,'get',Mock(return_value=response))
    assert web.suggestions('portal')==[{'id':620,'name':'Portal 2'}]


def test_review_features_and_artwork():
    result=web.analyze_game(440,10,'v5','saved')
    page=web.panel(440,*result,name='Team Fortress 2',source='live')
    for text in ['header.jpg','review-search','review-sort','review-complaints','data-trends','export-csv','export-json','theme-link']:
        assert text in page
    assert 'header.jpg' not in web.panel(440,*result)


def test_review_link():
    from types import SimpleNamespace
    assert 'https://steamcommunity.com/profiles/123/recommended/440/' in web.review_link(SimpleNamespace(author_steamid='123',recommendation_id='9'),440)
    assert web.review_link(SimpleNamespace(author_steamid='',recommendation_id='9'),440)=='9'
