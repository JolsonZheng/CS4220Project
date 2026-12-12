import pytest
from steam_reviewer.analyze import label_review
from steam_reviewer.web import analyze_game, render

@pytest.mark.parametrize('text,theme', [('Cheating everywhere','multiplayer'),('Packet loss every round','performance'),('Game freezes every match','bugs'),('No updates for months','developer_support'),('Forced to pay','monetization'),('Not fun','gameplay')])
def test_new_complaint(text,theme):
    old=label_review('1',text,'v4'); new=label_review('1',text,'v5')
    assert theme in new['complaints']
    assert new['sentiment']==old['sentiment'] and new['praise']==old['praise']

@pytest.mark.parametrize('text', ['No cheating','Without packet loss','Cheating is gone'])
def test_no_new_negated_complaints(text):
    assert label_review('1',text,'v5')['complaints']==label_review('1',text,'v4')['complaints']

def test_saved_dashboard():
    stats, insights, rows=analyze_game(440,10,'v5','saved')
    assert stats['n_reviews']==len(rows)==10
    assert sum(insights['sentiment_counts'].values())==10
    page=render({'appid':['440'],'compare':['730'],'limit':['10']})
    assert 'Team Fortress 2</h2>' in page and 'Counter-Strike 2</h2>' in page
    assert 'Individual review predictions (10)' in page

def test_invalid_dashboard():
    assert 'Analysis failed' in render({'appid':['-1']})
    assert 'Analysis failed' in render({'appid':['440'],'limit':['1001']})
    assert '&lt;script&gt;' in render({'appid':['<script>']})
