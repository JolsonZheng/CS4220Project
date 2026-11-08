import pandas as pd
import pytest

from steam_reviewer.trends import time_windows


def sample():
    reviews = pd.DataFrame({
        'recommendation_id': ['1', '2', '3', '4'],
        'created_at': ['2026-10-09T23:00:00Z', '2026-10-09T23:59:59Z',
                       '2026-10-10T00:00:00Z', '2026-10-10T12:00:00Z'],
        'voted_up': [True, False, True, True],
    })
    labels = pd.DataFrame({
        'recommendation_id': ['1', '2', '3', '4'],
        'sentiment': ['positive', 'negative', 'mixed', 'positive'],
        'themes': ['bugs;performance', 'bugs', '', 'performance'],
    })
    return reviews, labels


def test_daily_utc_and_delta():
    result = time_windows(*sample(), min_reviews=2)
    a, b = result['windows']
    assert [a['period_start_utc'], b['period_start_utc']] == ['2026-10-09', '2026-10-10']
    assert a['pct_steam_recommended'] == 50.0
    assert b['pct_steam_recommended'] == 100.0
    assert a['theme_mentions']['bugs'] == 2
    assert b['theme_mention_pct']['performance'] == 50.0
    assert result['first_to_last_sufficient_window']['steam_recommended_percentage_point_change'] == 50.0


def test_small_windows_do_not_claim_trend():
    result = time_windows(*sample(), min_reviews=3)
    assert all(not w['sufficient_sample'] for w in result['windows'])
    assert result['first_to_last_sufficient_window'] is None


def test_weekly_calendar_start_monday():
    result = time_windows(*sample(), frequency='W')
    assert len(result['windows']) == 1
    assert result['windows'][0]['period_start_utc'] == '2026-10-05'


def test_invalid_frequency_and_minimum():
    reviews, labels = sample()
    with pytest.raises(ValueError, match='frequency'):
        time_windows(reviews, labels, 'Q')
    with pytest.raises(ValueError, match='min_reviews'):
        time_windows(reviews, labels, min_reviews=0)


def test_duplicate_ids_or_missing_labels_rejected():
    reviews, labels = sample()
    with pytest.raises(ValueError, match='duplicate'):
        time_windows(pd.concat([reviews, reviews.iloc[:1]]), labels)
    with pytest.raises(ValueError, match='missing'):
        time_windows(reviews, labels.iloc[:-1])


def test_invalid_dates_and_votes():
    reviews, labels = sample()
    reviews.loc[0, 'created_at'] = 'not a date'
    with pytest.raises(ValueError, match='created_at'):
        time_windows(reviews, labels)
    reviews, labels = sample()
    reviews['voted_up'] = reviews['voted_up'].astype(object)
    reviews.loc[0, 'voted_up'] = 'unknown'
    with pytest.raises(ValueError, match='voted_up'):
        time_windows(reviews, labels)


def test_list_themes_from_live_labeler():
    reviews, labels = sample()
    labels['themes'] = [['bugs', 'performance'], ['bugs'], [], ['performance']]
    result = time_windows(reviews, labels, min_reviews=2)
    assert result['windows'][0]['theme_mentions']['bugs'] == 2
    labels['themes'] = ["['bugs', 'performance']", "['bugs']", '[]', "['performance']"]
    result = time_windows(reviews, labels, min_reviews=2)
    assert result['windows'][0]['theme_mentions']['performance'] == 1
