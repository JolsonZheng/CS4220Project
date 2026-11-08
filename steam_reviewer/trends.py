"""Time-window analysis of saved Steam reviews, without changing the label baselines.

These are *sampled review* trends, not estimates for all Steam players. Steam
pagination and collection settings affect the sample. Dates use UTC creation time.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import pandas as pd

from .analyze import METHODS, label_dataframe
from .parser import load_raw_dir
from .prompts import THEMES


def _theme_set(value) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value if str(item)}
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    raw = str(value).strip()
    if raw.startswith('[') and raw.endswith(']'):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, (list, tuple, set)):
                return {str(item) for item in parsed if str(item)}
        except (SyntaxError, ValueError):
            pass
    return {item.strip() for item in raw.split(';') if item.strip()}


def time_windows(reviews: pd.DataFrame, labels: pd.DataFrame, frequency: str = 'D',
                 min_reviews: int = 10) -> dict:
    """Aggregate thumbs-up, predicted sentiment and theme mentions by calendar period."""
    if frequency not in {'D', 'W', 'M'}:
        raise ValueError('frequency must be D, W, or M')
    if min_reviews < 1:
        raise ValueError('min_reviews must be positive')
    required = {'recommendation_id', 'created_at', 'voted_up'}
    if not required.issubset(reviews):
        raise ValueError(f'reviews need columns {sorted(required)}')
    if not {'recommendation_id', 'sentiment', 'themes'}.issubset(labels):
        raise ValueError('labels need recommendation_id, sentiment, themes')
    if reviews['recommendation_id'].astype(str).duplicated().any() or labels['recommendation_id'].astype(str).duplicated().any():
        raise ValueError('duplicate recommendation_id')
    data = reviews.copy()
    data['recommendation_id'] = data['recommendation_id'].astype(str)
    predicted = labels[['recommendation_id', 'sentiment', 'themes']].copy()
    predicted['recommendation_id'] = predicted['recommendation_id'].astype(str)
    data = data.merge(predicted, on='recommendation_id', how='left', validate='one_to_one')
    if data['sentiment'].isna().any():
        raise ValueError('labels missing for some reviews')
    dates = pd.to_datetime(data['created_at'], utc=True, errors='coerce', format='mixed')
    if dates.isna().any():
        raise ValueError('invalid created_at timestamp')
    # Weekly buckets start Monday; monthly buckets start on the first.
    naive = dates.dt.tz_localize(None)
    period_freq = {'D': 'D', 'W': 'W-SUN', 'M': 'M'}[frequency]
    data['period'] = naive.dt.to_period(period_freq).dt.start_time.dt.strftime('%Y-%m-%d')
    voted = data['voted_up'].astype(str).str.lower()
    if not voted.isin({'true', 'false', '1', '0'}).all():
        raise ValueError('voted_up must be boolean')
    data['is_positive'] = voted.isin({'true', '1'})
    rows = []
    for period, group in data.groupby('period', sort=True):
        n = len(group)
        theme_sets = [_theme_set(raw) for raw in group['themes']]
        theme_counts = {theme: sum(theme in found for found in theme_sets) for theme in THEMES}
        rows.append({
            'period_start_utc': period,
            'n_reviews': int(n),
            'sufficient_sample': bool(n >= min_reviews),
            'pct_steam_recommended': round(100 * group['is_positive'].mean(), 1),
            'predicted_sentiment': {name: int((group['sentiment'] == name).sum()) for name in ('positive', 'negative', 'mixed')},
            'theme_mentions': {name: count for name, count in theme_counts.items() if count},
            'theme_mention_pct': {name: round(100 * count / n, 1) for name, count in theme_counts.items() if count},
        })
    eligible = [r for r in rows if r['sufficient_sample']]
    delta = None
    if len(eligible) >= 2:
        first, last = eligible[0], eligible[-1]
        delta = {
            'from_period': first['period_start_utc'],
            'to_period': last['period_start_utc'],
            'steam_recommended_percentage_point_change': round(last['pct_steam_recommended'] - first['pct_steam_recommended'], 1),
            'theme_mention_percentage_point_change': {
                theme: round(last['theme_mention_pct'].get(theme, 0) - first['theme_mention_pct'].get(theme, 0), 1)
                for theme in THEMES
                if first['theme_mentions'].get(theme, 0) or last['theme_mentions'].get(theme, 0)
            },
        }
    return {
        'frequency': frequency,
        'min_reviews_per_window': min_reviews,
        'n_reviews': int(len(data)),
        'windows': rows,
        'first_to_last_sufficient_window': delta,
        'limitations': ('Convenience sample from saved Steam pages; windows are UTC review creation dates. '
                        'No patch attribution or population-level inference; small windows are flagged.'),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Review sentiment and theme trends over UTC time windows.')
    ap.add_argument('appid', type=int)
    ap.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    ap.add_argument('--frequency', choices=['D', 'W', 'M'], default='D')
    ap.add_argument('--method', choices=METHODS, default='v2')
    ap.add_argument('--min-reviews', type=int, default=10)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    reviews = load_raw_dir(args.appid, args.raw_dir)
    if reviews.empty:
        ap.error('No saved reviews found; fetch them first.')
    labels = label_dataframe(reviews, method=args.method)
    result = {'appid': args.appid, 'method': args.method,
              **time_windows(reviews, labels, args.frequency, args.min_reviews)}
    out = args.out or Path('data/results') / f'{args.appid}_trends_{args.frequency.lower()}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
