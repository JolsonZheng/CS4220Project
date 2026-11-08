import json

import pandas as pd
import pytest

from steam_reviewer.compare import compare_games, main
from steam_reviewer.parser import load_raw_dir


def frame(appid, texts, votes):
    return pd.DataFrame({
        'appid': [appid] * len(texts),
        'recommendation_id': [f'{appid}-{i}' for i in range(len(texts))],
        'review_text': texts,
        'voted_up': votes,
        'review_length': [len(text) for text in texts],
        'playtime_at_review_h': [10.0] * len(texts),
        'created_at': pd.to_datetime(['2026-10-09'] * len(texts), utc=True),
    })


def test_cross_game_comparison_contains_both_baselines():
    a = frame(440, ['great gameplay', 'bad performance'], [True, False])
    b = frame(730, ['fun multiplayer', 'great gameplay'], [True, True])
    result = compare_games(a, b, 440, 730)
    assert result['appids'] == [440, 730]
    assert result['second_minus_first']['steam_recommendation_percentage_points'] == 50.0
    assert set(result['games']['440']['methods']) == {'v1', 'v2'}
    assert result['games']['730']['review_statistics']['n_reviews'] == 2
    assert 'Cross-game sentiment accuracy' in result['limitations']
    json.dumps(result, allow_nan=False)


def test_theme_and_sentiment_stats_present():
    first = frame(440, ['terrible bugs', 'great performance'], [False, True])
    second = frame(730, ['great gameplay'], [True])
    r = compare_games(first, second, 440, 730)
    for app in ('440', '730'):
        for method in ('v1', 'v2'):
            details = r['games'][app]['methods'][method]
            assert sum(details['predicted_sentiment'].values()) == r['games'][app]['review_statistics']['n_reviews']
            assert 'top_praise' in details
            assert 'top_complaints' in details


@pytest.mark.parametrize('appid1,appid2', [(440, 440), (0, 730), (440, -1)])
def test_invalid_appids(appid1, appid2):
    with pytest.raises(ValueError):
        compare_games(frame(440, ['fun'], [True]), frame(730, ['bad'], [False]), appid1, appid2)


def test_empty_or_mismatched_samples():
    a = frame(440, ['great'], [True])
    b = frame(730, ['bad'], [False])
    with pytest.raises(ValueError, match='nonempty'):
        compare_games(a, b.iloc[:0], 440, 730)
    with pytest.raises(ValueError, match='mismatched'):
        compare_games(a, b, 440, 999)


def test_cli_missing_game_does_not_write_result(tmp_path, capsys):
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    with pytest.raises(SystemExit) as exc:
        main(['440', '730', '--raw-dir', str(raw_dir), '--out-dir', str(tmp_path / 'out')])
    assert exc.value.code == 2
    assert 'no saved reviews for app 440' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()


def test_cli_saves_and_loads_two_game_fixtures(tmp_path, capsys):
    raw = tmp_path / 'raw'
    for appid, voted in [(440, True), (730, False)]:
        directory = raw / str(appid)
        directory.mkdir(parents=True)
        page = {'reviews': [{'recommendationid': str(appid) + '01', 'review': 'great gameplay' if voted else 'bad bugs',
                             'voted_up': voted, 'timestamp_created': 1791504000, 'author': {'playtime_at_review': 180}}]}
        (directory / 'page_000.json').write_text(json.dumps(page))
    out = tmp_path / 'results'
    main(['440', '730', '--raw-dir', str(raw), '--out-dir', str(out)])
    result_path = out / '440_vs_730_comparison.json'
    assert result_path.exists()
    assert json.loads(result_path.read_text())['games']['730']['review_statistics']['n_reviews'] == 1
    assert 'Saved:' in capsys.readouterr().out
    assert len(load_raw_dir(730, raw)) == 1
