"""Compare two locally saved Steam review samples with unchanged v1/v2 rules.

This is a descriptive sample comparison, not an estimate of all players and not
an accuracy evaluation unless an independently labelled reference set is supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .analyze import aggregate_insights, label_dataframe
from .parser import load_raw_dir, summarize


def _game_summary(reviews: pd.DataFrame) -> dict:
    if reviews.empty:
        raise ValueError('cannot compare an empty review sample')
    methods = {}
    for method in ('v1', 'v2'):
        labels = label_dataframe(reviews, method=method)
        insights = aggregate_insights(reviews, labels)
        methods[method] = {
            'predicted_sentiment': insights['sentiment_counts'],
            'sentiment_coverage': insights['sentiment_coverage'],
            'theme_coverage': insights['theme_coverage'],
            'top_praise': dict(sorted(insights['top_praise'].items(), key=lambda kv: (-kv[1], kv[0]))),
            'top_complaints': dict(sorted(insights['top_complaints'].items(), key=lambda kv: (-kv[1], kv[0]))),
            'theme_mentions': dict(sorted(insights['theme_mentions'].items(), key=lambda kv: (-kv[1], kv[0]))),
            'agreement_with_steam': insights['agreement_with_steam'],
        }
    return {'review_statistics': summarize(reviews), 'methods': methods}


def compare_games(first: pd.DataFrame, second: pd.DataFrame,
                  first_appid: int, second_appid: int) -> dict:
    """Return a stable JSON-serializable side-by-side comparison.

    The raw samples may have different sizes and collection windows. Percentage
    differences are descriptive only and do not imply statistical significance.
    """
    if first_appid <= 0 or second_appid <= 0 or first_appid == second_appid:
        raise ValueError('expected two different positive Steam app IDs')
    if first.empty or second.empty:
        raise ValueError('both games must have saved, nonempty reviews')
    for appid, reviews in ((first_appid, first), (second_appid, second)):
        if 'appid' in reviews and not (reviews['appid'] == appid).all():
            raise ValueError(f'reviews for app {appid} contain mismatched app IDs')
    a, b = _game_summary(first), _game_summary(second)
    stats_a, stats_b = a['review_statistics'], b['review_statistics']
    return {
        'appids': [first_appid, second_appid],
        'games': {str(first_appid): a, str(second_appid): b},
        'second_minus_first': {
            'steam_recommendation_percentage_points': round(
                stats_b['pct_positive'] - stats_a['pct_positive'], 1),
            'median_playtime_at_review_hours': round(
                stats_b['median_playtime_at_review_h'] - stats_a['median_playtime_at_review_h'], 2)
                if pd.notna(stats_b['median_playtime_at_review_h']) and pd.notna(stats_a['median_playtime_at_review_h']) else None,
            'median_review_length_characters': (
                stats_b['median_review_length'] - stats_a['median_review_length']),
            'sample_review_count': stats_b['n_reviews'] - stats_a['n_reviews'],
        },
        'limitations': (
            'These are saved convenience samples, which can differ in size and date range. '
            'Keyword sentiment is a prediction; Steam thumbs-up is a separate author signal. '
            'Cross-game sentiment accuracy requires reference labels for each game.'
        ),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Compare two games from saved Steam review pages.')
    ap.add_argument('first_appid', type=int)
    ap.add_argument('second_appid', type=int)
    ap.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    ap.add_argument('--out-dir', type=Path, default=Path('data/results'))
    ap.add_argument('--no-save', action='store_true', help='Print JSON without writing a result file')
    args = ap.parse_args(argv)
    if args.first_appid <= 0 or args.second_appid <= 0 or args.first_appid == args.second_appid:
        ap.error('provide two distinct positive Steam app IDs')
    frames = []
    for appid in (args.first_appid, args.second_appid):
        reviews = load_raw_dir(appid, args.raw_dir)
        if reviews.empty:
            ap.error(f'no saved reviews for app {appid}; run: '
                     f'python -m steam_reviewer.fetch {appid} --max-reviews 200')
        frames.append(reviews)
    result = compare_games(*frames, args.first_appid, args.second_appid)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / f'{args.first_appid}_vs_{args.second_appid}_comparison.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'\nSaved: {path}')


if __name__ == '__main__':
    main()
