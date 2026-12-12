from unittest.mock import Mock
import pytest
import requests
from steam_reviewer.web import resolve_game, render

@pytest.mark.parametrize('value,expected', [('440',440),(' TF2 ',440),('team fortress 2',440),('CS2',730),('Counter-Strike 2',730)])
def test_offline_names(value, expected):
    assert resolve_game(value, 'saved')[0] == expected


def mock_search(monkeypatch, items):
    response = Mock()
    response.json.return_value = {'items': items}
    get = Mock(return_value=response)
    monkeypatch.setattr('steam_reviewer.web.requests.get', get)
    return get


def test_exact_match(monkeypatch):
    get = mock_search(monkeypatch, [{'type':'app','id':620,'name':'Portal 2'}, {'type':'app','id':400,'name':'Portal'}])
    assert resolve_game('portal','live') == (400,'Portal')
    assert get.call_args.kwargs['params']['term'] == 'portal'


def test_ambiguous(monkeypatch):
    mock_search(monkeypatch,[{'type':'app','id':620,'name':'Portal 2'}, {'type':'app','id':400,'name':'Portal'}])
    with pytest.raises(ValueError,match='Portal 2 \\(620\\)'):
        resolve_game('port','live')


def test_missing(monkeypatch):
    mock_search(monkeypatch,[])
    with pytest.raises(ValueError,match='No Steam games'):
        resolve_game('unknown','live')


def test_network_failure(monkeypatch):
    monkeypatch.setattr('steam_reviewer.web.requests.get',Mock(side_effect=requests.Timeout))
    with pytest.raises(ValueError,match='unavailable'):
        resolve_game('Terraria','live')


def test_saved_unknown():
    with pytest.raises(ValueError,match='Select live mode'):
        resolve_game('Terraria','saved')


def test_named_comparison():
    page = render({'appid':['TF2'],'compare':['Counter-Strike 2'],'limit':['5']})
    assert 'Team Fortress 2</h2>' in page and 'Counter-Strike 2</h2>' in page


def test_numeric_live_title(monkeypatch):
    response = Mock()
    response.json.return_value = {'105600': {'success': True, 'data': {'name': 'Terraria'}}}
    get = Mock(return_value=response)
    monkeypatch.setattr('steam_reviewer.web.requests.get', get)
    assert resolve_game('105600', 'live') == (105600, 'Terraria')
    assert get.call_args.kwargs['params']['appids'] == 105600


def test_numeric_metadata_failure(monkeypatch):
    monkeypatch.setattr('steam_reviewer.web.requests.get', Mock(side_effect=requests.Timeout))
    assert resolve_game('105600', 'live') == (105600, None)


def test_numeric_metadata_missing(monkeypatch):
    response = Mock()
    response.json.return_value = {'105600': {'success': False}}
    monkeypatch.setattr('steam_reviewer.web.requests.get', Mock(return_value=response))
    assert resolve_game('105600', 'live') == (105600, None)


def test_numeric_known_title_offline(monkeypatch):
    get = Mock(side_effect=AssertionError('Unexpected network request'))
    monkeypatch.setattr('steam_reviewer.web.requests.get', get)
    assert resolve_game('440', 'saved') == (440, 'Team Fortress 2')
    get.assert_not_called()


def test_numeric_result_heading(monkeypatch):
    from steam_reviewer.web import analyze_game
    result = analyze_game(440, 5, 'v5', 'saved')
    monkeypatch.setattr('steam_reviewer.web.analyze_game', Mock(return_value=result))
    response = Mock()
    response.json.return_value = {'105600': {'success': True, 'data': {'name': 'Terraria'}}}
    monkeypatch.setattr('steam_reviewer.web.requests.get', Mock(return_value=response))
    page = render({'appid': ['105600'], 'source': ['live']})
    assert '<h2>Terraria</h2>' in page
    assert 'Steam App ID: 105600' in page


def test_store_links_for_comparison():
    page = render({'appid':['TF2'],'compare':['730'],'limit':['5']})
    for appid in (440, 730):
        assert f'href="https://store.steampowered.com/app/{appid}/" target="_blank" rel="noopener noreferrer"' in page

def test_store_link_without_title(monkeypatch):
    from steam_reviewer.web import analyze_game
    result = analyze_game(440, 5, 'v5', 'saved')
    monkeypatch.setattr('steam_reviewer.web.analyze_game', Mock(return_value=result))
    monkeypatch.setattr('steam_reviewer.web.requests.get', Mock(side_effect=requests.Timeout))
    page = render({'appid':['105600'],'source':['live']})
    assert '<h2>App 105600</h2>' in page
    assert 'href="https://store.steampowered.com/app/105600/"' in page
