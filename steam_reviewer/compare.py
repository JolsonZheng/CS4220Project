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


def _utc(value) -> pd.Timestamp | None:
    if value is None or value == '':
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')


def filter_window(reviews: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Keep reviews created in ``[start, end)`` (UTC). A date-only ``end`` such as
    ``2026-11-08`` therefore excludes that day; pass the following day to include it."""
    start_ts, end_ts = _utc(start), _utc(end)
    if start_ts is not None and end_ts is not None and start_ts >= end_ts:
        raise ValueError('window start must be before window end')
    created = pd.to_datetime(reviews['created_at'], utc=True)
    keep = pd.Series(True, index=reviews.index)
    if start_ts is not None:
        keep &= created >= start_ts
    if end_ts is not None:
        keep &= created < end_ts
    return reviews[keep]


def matched_windows(first: pd.DataFrame, second: pd.DataFrame, mode: str = 'overlap',
                    days: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Make two samples comparable in time.

    ``overlap``  keep only reviews created while *both* samples were being written
                 (intersection of their date ranges). Fails if the ranges are disjoint,
                 which is the honest answer for the Checkpoint 4 samples (App 440:
                 Oct 9-11; App 730: Nov 8): refetch one game in the other's window.
    ``recent``   keep each game's most recent ``days`` days before its own last review.
                 The calendar dates differ, but both windows have the same length and
                 the same position relative to collection time.
    """
    created_a = pd.to_datetime(first['created_at'], utc=True)
    created_b = pd.to_datetime(second['created_at'], utc=True)
    ranges = {
        'first_range': [created_a.min().isoformat(), created_a.max().isoformat()],
        'second_range': [created_b.min().isoformat(), created_b.max().isoformat()],
    }
    if mode == 'overlap':
        start = max(created_a.min(), created_b.min())
        end = min(created_a.max(), created_b.max())
        if start > end:
            raise ValueError(
                'the two samples do not overlap in time '
                f"({ranges['first_range']} vs {ranges['second_range']}); "
                'refetch one game so both cover the same dates, or use --align recent')
        a = first[(created_a >= start) & (created_a <= end)]
        b = second[(created_b >= start) & (created_b <= end)]
        meta = {'mode': 'overlap', 'start': start.isoformat(), 'end': end.isoformat(), **ranges}
    elif mode == 'recent':
        if not days or days <= 0:
            raise ValueError('--align recent needs a positive --days')
        span = pd.Timedelta(days=days)
        a = first[created_a > created_a.max() - span]
        b = second[created_b > created_b.max() - span]
        meta = {'mode': 'recent', 'days': days, **ranges}
    else:
        raise ValueError("align mode must be 'overlap' or 'recent'")
    if a.empty or b.empty:
        raise ValueError('the matched window leaves no reviews for one of the games')
    meta.update({'first_kept': int(len(a)), 'second_kept': int(len(b)),
                 'first_dropped': int(len(first) - len(a)),
                 'second_dropped': int(len(second) - len(b))})
    return a, b, meta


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
    ap.add_argument('--start', default=None, help='keep reviews created on/after this UTC date (both games)')
    ap.add_argument('--end', default=None, help='keep reviews created before this UTC date (both games)')
    ap.add_argument('--align', choices=['overlap', 'recent'], default=None,
                    help='match the two samples in time (see matched_windows)')
    ap.add_argument('--days', type=float, default=None, help='window length for --align recent')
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
    window = None
    try:
        if args.start or args.end:
            frames = [filter_window(f, args.start, args.end) for f in frames]
            window = {'mode': 'fixed', 'start': args.start, 'end': args.end}
            if any(f.empty for f in frames):
                ap.error('the date filter leaves no reviews for one of the games')
        if args.align:
            frames[0], frames[1], align_meta = matched_windows(frames[0], frames[1], args.align, args.days)
            window = {**(window or {}), **align_meta}
    except ValueError as exc:
        ap.error(str(exc))
    result = compare_games(*frames, args.first_appid, args.second_appid)
    if window is not None:
        result['window'] = window
    print(json.dumps(result, indent=2, allow_nan=False))
    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        suffix = '' if window is None else f"_{window.get('mode', 'window')}"
        path = args.out_dir / f'{args.first_appid}_vs_{args.second_appid}_comparison{suffix}.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'\nSaved: {path}')


if __name__ == '__main__':
    main()
