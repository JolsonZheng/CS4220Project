"""Local browser dashboard using the existing analyzer, with no extra dependencies."""
from __future__ import annotations

import argparse
import html
import json
import time
import threading
from datetime import date, datetime, timedelta, timezone
from collections import OrderedDict
import pandas as pd

import requests
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .analyze import METHODS, aggregate_insights, label_dataframe
from .fetch import iter_pages
from .parser import pages_to_dataframe, summarize

ROOT = Path(__file__).resolve().parent.parent


SAVED_NAMES = {440: 'Team Fortress 2', 730: 'Counter-Strike 2'}


def lookup_game_name(appid, source):
    """Return the official store title, or None if metadata is unavailable."""
    if appid in SAVED_NAMES:
        return SAVED_NAMES[appid]
    if source != 'live':
        return None
    try:
        response = requests.get('https://store.steampowered.com/api/appdetails',
                                params={'appids': appid, 'l': 'english'}, timeout=5)
        response.raise_for_status()
        entry = response.json().get(str(appid), {})
        name = entry.get('data', {}).get('name') if entry.get('success') else None
        return name.strip() if isinstance(name, str) and name.strip() else None
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return None


def resolve_game(value, source):
    """Resolve a numeric ID or a Steam store title; never guess among matches."""
    value = value.strip()
    if value.isascii() and value.isdecimal():
        appid = int(value)
        if 1 <= appid <= 4294967295:
            return appid, lookup_game_name(appid, source)
        raise ValueError('Enter a valid Steam App ID.')
    if not value or len(value) > 200 or not any(c.isalpha() for c in value):
        raise ValueError('Enter a valid Steam App ID or game name.')
    normalized = ' '.join(value.casefold().split())
    aliases = {'tf2': 440, 'cs2': 730, 'counter strike 2': 730,
               **{name.casefold(): appid for appid, name in SAVED_NAMES.items()}}
    if normalized in aliases:
        appid = aliases[normalized]
        return appid, SAVED_NAMES[appid]
    if source == 'saved':
        raise ValueError('Saved mode supports Team Fortress 2 and Counter-Strike 2. Select live mode for other game names.')
    try:
        response = requests.get('https://store.steampowered.com/api/storesearch/',
                                params={'term': value, 'l': 'english', 'cc': 'US'}, timeout=10)
        response.raise_for_status()
        items = response.json()['items']
        if not isinstance(items, list):
            raise ValueError('Invalid search response')
        matches = list(dict.fromkeys((item['id'], item['name']) for item in items
                        if isinstance(item, dict) and item.get('type') == 'app'
                        and type(item.get('id')) is int and 1 <= item['id'] <= 4294967295
                        and isinstance(item.get('name'), str)))
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise ValueError('Steam name search is unavailable. Try again or enter an App ID.') from exc
    exact = [match for match in matches if ' '.join(match[1].casefold().split()) == normalized]
    if len(exact) == 1:
        return exact[0]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f'No Steam games found for {value!r}. Try another name or App ID.')
    choices = '; '.join(f'{name} ({appid})' for appid, name in matches[:8])
    raise ValueError(f'Multiple matches for {value!r}. Enter the desired App ID: {choices}')


CACHE = OrderedDict()
CACHE_LOCK = threading.Lock()
CACHE_SECONDS = 300
MAX_REVIEWS = 1000


def date_window(params, today=None):
    today = today or datetime.now(timezone.utc).date()
    mode = params.get('window', ['all'])[0]
    if mode == 'all':
        return None, None
    if mode in ('7', '30', '90'):
        return today - timedelta(days=int(mode)-1), today
    if mode != 'custom':
        raise ValueError('Invalid date range.')
    try:
        start = date.fromisoformat(params.get('start', [''])[0])
        end = date.fromisoformat(params.get('end', [''])[0])
    except ValueError as exc:
        raise ValueError('Choose valid start and end dates.') from exc
    if start > end:
        raise ValueError('Start date must precede or equal end date.')
    return start, end


def fetch_sample(appid, limit):
    key = (appid, limit)
    with CACHE_LOCK:
        cached = CACHE.get(key)
        if cached and time.monotonic()-cached[0] < CACHE_SECONDS:
            CACHE.move_to_end(key)
            return cached[1]
    pages = list(iter_pages(appid, max_reviews=limit))
    with CACHE_LOCK:
        CACHE[key] = (time.monotonic(), pages)
        CACHE.move_to_end(key)
        while len(CACHE) > 16:
            CACHE.popitem(last=False)
    return pages


def analyze_game(appid, limit, method, source, start=None, end=None):
    if not 1 <= appid <= 4294967295 or not 1 <= limit <= MAX_REVIEWS:
        raise ValueError('Enter a valid App ID and a review limit from 1 to 1000.')
    if method not in METHODS or source not in ('saved', 'live'):
        raise ValueError('Invalid model or review source.')
    if source == 'saved':
        pages = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((ROOT / 'data/raw' / str(appid)).glob('page_*.json'))]
    else:
        # Date filtering operates on a bounded recent sample, not a historical API search.
        pages = fetch_sample(appid, MAX_REVIEWS if start or end else limit)
    reviews = pages_to_dataframe(pages, appid)
    if reviews.empty:
        raise ValueError(f'No reviews for App {appid}. Try live mode or a different game.')
    if start or end:
        days = pd.to_datetime(reviews.created_at, utc=True).dt.date
        if start:
            reviews = reviews[days >= start]
        if end:
            reviews = reviews[days.loc[reviews.index] <= end]
    reviews = reviews.tail(limit).reset_index(drop=True)
    if reviews.empty:
        raise ValueError(f'No sampled reviews for App {appid} in the selected range. Try a wider range or another source.')
    authors = {str(r.get('recommendationid')): str((r.get('author') or {}).get('steamid','')) for page in pages for r in page.get('reviews', [])}
    labels = label_dataframe(reviews, method=method)
    rows = reviews.merge(labels, on='recommendation_id')
    rows['author_steamid'] = rows.recommendation_id.map(authors).fillna('')
    return summarize(reviews), aggregate_insights(reviews, labels), rows


def trend_points(rows, frequency='D'):
    from .trends import time_windows
    return time_windows(rows[['recommendation_id','created_at','voted_up']], rows, frequency=frequency, min_reviews=5)['windows']


def esc(value):
    return html.escape(str(value), quote=True)


def table_counts(counts, kind="praise", n=1):
    return ''.join(f'<tr><td><button type="button" class="theme-link" data-kind="{kind}" data-theme="{esc(k)}">{esc(k.replace("_", " "))}</button><div class="compare-track"><div class="compare-a" style="width:{100*v/n:.2f}%"></div></div></td><td>{v} ({v/n:.1%})</td></tr>'  for k,v in counts.items()) or '<tr><td>No themes detected</td></tr>'


def readable(value):
    return pd.to_datetime(value, utc=True).strftime('%b %d, %Y')


def review_link(row, appid):
    steamid = str(getattr(row, 'author_steamid', ''))
    rid = esc(row.recommendation_id)
    if steamid.isascii() and steamid.isdecimal():
        return f'<a href="https://steamcommunity.com/profiles/{steamid}/recommended/{appid}/" target="_blank" rel="noopener noreferrer">{rid}</a>'
    return rid


def trend_panel(rows):
    data = []
    for freq, label in [('D','Daily'), ('W','Weekly'), ('M','Monthly')]:
        points = trend_points(rows, freq)
        data.append({'label':label, 'points':points})
    return f'<h3>Sentiment over time</h3><p class="muted">UTC review creation dates · Sample only. Periods with fewer than 5 reviews are marked low sample.</p><label>Group by<select class="trend-frequency"><option value="0">Daily</option><option value="1" selected>Weekly</option><option value="2">Monthly</option></select></label><div class="trend-chart" data-trends="{esc(json.dumps(data))}"></div>'


def filter_controls(rows):
    def opts(col):
        return ''.join(f'<option value="{esc(k)}">{esc(k.replace("_", " "))}</option>' for k in sorted({k for values in rows[col] for k in values}))
    return f'<div class="review-controls"><label>Search reviews<input class="review-search" type="search" placeholder="Keyword or review ID"></label><label>Sentiment<select class="review-sentiment"><option value="">All</option><option>positive</option><option>mixed</option><option>negative</option></select></label><label>Praise<select class="review-praise"><option value="">All</option>{opts("praise")}</select></label><label>Complaint<select class="review-complaints"><option value="">All</option>{opts("complaints")}</select></label><label>Sort<select class="review-sort"><option value="new">Newest first</option><option value="old">Oldest first</option><option value="long">Longest first</option></select></label><button type="button" class="clear-filters">Clear filters</button></div><p class="filter-count" aria-live="polite"></p><button type="button" class="export-csv">Download CSV (all rows)</button> <button type="button" class="export-json">Download JSON (full report)</button>'


def panel(appid, stats, insights, rows, name=None, source="saved"):
    n = stats['n_reviews']
    cards = [('Reviews', n), ('Recommended', f"{stats['pct_positive']}%"), ('Median playtime', f"{stats['median_playtime_at_review_h']:.1f} h"), ('Median length', f"{stats['median_review_length']} characters")]
    metrics = ''.join(f'<div class="metric"><small>{k}</small><strong>{v}</strong></div>' for k,v in cards)
    bars = ''.join(f'<div class="barlabel">{k.title()} — {v} ({v/n:.1%})</div><div class="track"><div class="bar {k}" style="width:{100*v/n:.2f}%"></div></div>' for k,v in insights['sentiment_counts'].items())
    detail = ''.join(f'<tr data-date="{esc(r.created_at)}" data-sentiment="{esc(r.sentiment)}" data-praise="{esc(json.dumps(r.praise))}" data-complaints="{esc(json.dumps(r.complaints))}"><td class="review-id">{review_link(r, appid)}<small class="review-date">{readable(r.created_at)}</small></td><td class="review-text">{esc(r.review_text)}</td><td><span class="sentiment-label sentiment-{esc(r.sentiment)}">{esc(r.sentiment.title())}</span></td><td>{esc(", ".join(r.praise)) or "—"}</td><td>{esc(", ".join(r.complaints)) or "—"}</td></tr>'  for r in rows.itertuples())
    summary = esc(json.dumps({"stats":stats,"insights":insights}, default=str))
    export = rows.drop(columns=['author_steamid'], errors='ignore').to_json(orient='records', date_format='iso')
    artwork = f'<img class="game-art" src="https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg" alt="Steam game artwork" loading="lazy">' if source == 'live' else ''
    return f'''<section class="game-report" data-appid="{appid}" data-export="{esc(export)}" data-summary="{summary}">{artwork}<h2>{esc(name) if name else f"App {appid}"}</h2><a class="store-link" href="https://store.steampowered.com/app/{appid}/" target="_blank" rel="noopener noreferrer">View on Steam ↗</a><p class="muted">{f"Steam App ID: {appid} · " if name else ""}Review dates: {readable(stats['first_review'])} to {readable(stats['last_review'])} (UTC)</p><div class="metrics">{metrics}</div><h3>Sentiment distribution</h3>{bars}<div class="themes"><div><h3>Praise</h3><table>{table_counts(insights['top_praise'], 'praise', n)}</table></div><div><h3>Complaints</h3><table>{table_counts(insights['top_complaints'], 'complaints', n)}</table></div></div>{trend_panel(rows)}<details><summary>Individual review predictions ({n})</summary>{filter_controls(rows)}<div class="scroll" role="region" aria-label="Individual review predictions" tabindex="0"><table class="review-table"><colgroup><col style="width:14%"><col style="width:42%"><col style="width:14%"><col style="width:15%"><col style="width:15%"></colgroup><thead><tr><th scope="col">ID</th><th scope="col">Review</th><th scope="col">Sentiment</th><th scope="col">Praise</th><th scope="col">Complaints</th></tr></thead><tbody>{detail}</tbody></table></div></details></section>'''


def comparison_panel(games):
    """Compare two samples using rates rather than raw counts alone."""
    names = [esc(name or f'App {appid}') for appid, name, *_ in games]
    stats = [game[2] for game in games]
    insights = [game[3] for game in games]
    sizes = [item['n_reviews'] for item in stats]
    def row(label, values):
        return f'<tr><th scope="row">{label}</th><td>{values[0]}</td><td>{values[1]}</td></tr>'
    def rate(count, n, color):
        pct = 100 * count / n
        return (f'<span>{count} ({pct:.1f}%)</span><div class="compare-track">'
                f'<div class="{color}" style="width:{pct:.2f}%"></div></div>')
    header = f'<thead><tr><th scope="col">Metric</th><th scope="col" class="game-a">{names[0]}</th><th scope="col" class="game-b">{names[1]}</th></tr></thead>'
    metrics = row('Reviews analyzed', sizes)
    metrics += row('Recommended', [f"{x['pct_positive']:.1f}%" for x in stats])
    metrics += row('Median playtime', [f"{x['median_playtime_at_review_h']:.1f} h" for x in stats])
    metrics += row('Median review length', [f"{x['median_review_length']} characters" for x in stats])
    metrics += row('Review dates (UTC)', [f"{esc(x['first_review'][:10])} – {esc(x['last_review'][:10])}" for x in stats])
    sentiment = ''.join(row(key.title(), [rate(x['sentiment_counts'].get(key, 0), n, key) for x,n in zip(insights,sizes)]) for key in ('positive','mixed','negative'))
    def themes(key):
        counts = [x[key] for x in insights]
        keys = sorted(set(counts[0]) | set(counts[1]), key=lambda k: (-max(c.get(k,0)/n for c,n in zip(counts,sizes)), k))
        return ''.join(row(esc(k.replace('_',' ')), [rate(c.get(k,0), n, color) for c,n,color in zip(counts,sizes,('compare-a','compare-b'))]) for k in keys) or '<tr><td colspan="3">No themes detected</td></tr>'
    def table(title, content):
        return f'<h3>{title}</h3><div class="comparison-scroll" tabindex="0" role="region" aria-label="{title}"><table class="comparison-table">{header}<tbody>{content}</tbody></table></div>'
    overlap = max(x["first_review"][:10] for x in stats) <= min(x["last_review"][:10] for x in stats)
    coverage = "Observed date ranges overlap; sampling may still differ." if overlap else "Observed date ranges do not overlap. Do not interpret this as a matched-period comparison."
    return (f'<section class="comparison"><h2>Game comparison</h2><p class="muted">Side-by-side sample results · Rates use each game’s own review count. Review dates may differ. {coverage}</p>'
            + table('Overview', metrics) + table('Sentiment distribution', sentiment)
            + table('Praise themes', themes('top_praise')) + table('Complaint themes', themes('top_complaints'))
            + '<p class="muted">A review can contain multiple themes; theme percentages need not add to 100%. Sentiment and themes are model predictions, not Steam ratings.</p></section>')



def result_tabs(games, details):
    names = [esc(g[1] or f'App {g[0]}') for g in games]
    return ('<div class="result-tabs">'
            '<input class="tab-radio" type="radio" name="result-view" id="view-comparison" checked>'
            '<input class="tab-radio" type="radio" name="result-view" id="view-game1">'
            '<input class="tab-radio" type="radio" name="result-view" id="view-game2">'
            '<div class="tab-nav" role="group" aria-label="Result view">'
            '<label for="view-comparison">Game comparison</label>'
            f'<label for="view-game1">{names[0]}</label><label for="view-game2">{names[1]}</label></div>'
            '<div class="tab-comparison">' + comparison_panel(games) + '</div>'
            '<div class="tab-game1">' + details[0] + '</div>'
            '<div class="tab-game2">' + details[1] + '</div></div>')


def render(params):
    app = params.get('appid', ['440'])[0]
    second = params.get('compare', [''])[0]
    limit = params.get('limit', ['200'])[0]
    method = 'v5'
    window = params.get('window', ['all'])[0]
    start_value = params.get('start', [''])[0]
    end_value = params.get('end', [''])[0]
    source = params.get('source', ['saved'])[0]
    options = lambda values, current: ''.join(f'<option value="{esc(v)}"{" selected" if v == current else ""}>{esc({'all':'All sampled dates','7':'Last 7 days','30':'Last 30 days','90':'Last 90 days','custom':'Custom range'}.get(v,v))}</option>' for v in values)
    body = ''
    games = []
    details = []
    if params:
        try:
            start, end = date_window(params)
            for value in [app] + ([second] if second.strip() else []):
                appid, name = resolve_game(value, source)
                result = analyze_game(appid, int(limit), method, source, start, end) if start or end else analyze_game(appid, int(limit), method, source)
                games.append((appid, name, *result))
                details.append(panel(appid, *result, name=name, source=source))
                body = "".join(details)
            if len(games) == 2:
                body = result_tabs(games, details)
            if start or end:
                body = f'<p class="muted">Shared requested UTC window: {start} to {end}. Bounded sample, not exhaustive historical coverage.</p>' + body
        except Exception as exc:
            body += f'<p class="error" role="alert">Analysis failed: {esc(exc)}</p><button type="button" onclick="location.reload()">Retry</button>'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Steam Review Analyzer</title><style>
*{{box-sizing:border-box}} body{{background:#171a21;color:#e6edf5;font:16px system-ui;margin:0}} main{{max-width:1100px;margin:auto;padding:32px 20px}} h1{{color:#66c0f4;margin-bottom:6px}} h2,h3{{margin-top:24px}} .store-link{{display:inline-block;color:#66c0f4;text-decoration:none;border:1px solid #61788e;border-radius:6px;padding:8px 12px}} .store-link:hover,.store-link:focus-visible{{background:#293b4d;text-decoration:underline}} .muted,small{{color:#aab9c9}} section,form{{background:#202c3a;border:1px solid #36485b;border-radius:12px;padding:22px;margin:20px 0}} form{{display:flex;flex-wrap:wrap;align-items:end;gap:14px}} label{{display:grid;gap:6px;flex:1;min-width:125px}} input,select,button{{font:inherit;color:#fff;background:#172331;border:1px solid #61788e;padding:10px;border-radius:6px;width:100%}} button{{background:#24658c;cursor:pointer;width:auto}} .metrics,.themes{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}} .metric{{background:#293b4d;padding:16px;border-radius:8px}} strong{{display:block;font-size:25px;margin-top:6px}} .track{{background:#39485a;border-radius:8px;height:12px;margin:6px 0 14px;overflow:hidden}} .bar{{height:100%}} .positive{{background:#6bc98c}} .mixed{{background:#e0b768}} .negative{{background:#e37b80}} table{{width:100%;border-collapse:collapse}} td,th{{padding:10px;text-align:left;border-bottom:1px solid #435266;overflow-wrap:anywhere}} .scroll{{overflow:auto;max-height:560px;margin-top:14px;border:1px solid #435266;border-radius:8px}} .review-table{{table-layout:fixed;min-width:820px;border-collapse:separate;border-spacing:0;font-size:14px;line-height:1.55}} .review-table th,.review-table td{{padding:12px;vertical-align:top;overflow-wrap:break-word}} .review-table th{{position:sticky;top:0;z-index:1;background:#293b4d;white-space:nowrap}} .review-table tbody tr:nth-child(even){{background:#243342}} .review-id{{white-space:nowrap;font-variant-numeric:tabular-nums;color:#aab9c9}} .review-text{{white-space:pre-wrap;overflow-wrap:anywhere}} .sentiment-label{{display:inline-block;white-space:nowrap;font-weight:600;border-radius:5px;padding:2px 7px}} .sentiment-positive{{color:#a4e6b7;background:#244638}} .sentiment-negative{{color:#ffb4b4;background:#512f39}} .sentiment-mixed{{color:#f3d38b;background:#493e2a}} summary{{cursor:pointer;margin-top:20px}} .error{{color:#ffb4b4}} @media(min-width:750px){{.metrics{{grid-template-columns:repeat(4,1fr)}}}} @media(max-width:520px){{.themes{{grid-template-columns:1fr}}}} .comparison-scroll{{overflow-x:auto;border:1px solid #435266;border-radius:8px}} .comparison-table{{table-layout:fixed;min-width:480px}} .comparison-table th,.comparison-table td{{vertical-align:middle;padding:12px}} .comparison-table th:first-child{{width:28%}} .comparison-table thead th{{background:#293b4d}} .comparison-table tbody tr:nth-child(even){{background:#243342}} .comparison-table tbody th{{font-weight:500}} .game-a{{color:#66c0f4}} .game-b{{color:#d5b4ff}} .compare-track{{height:8px;background:#39485a;border-radius:8px;overflow:hidden;margin-top:6px}} .compare-track div{{height:100%;border-radius:8px}} .compare-a{{background:#66c0f4}} .compare-b{{background:#d5b4ff}} .result-tabs{{position:relative;margin-top:24px}} .tab-radio{{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}} .tab-nav{{display:flex;gap:6px;padding:5px;background:#202c3a;border:1px solid #36485b;border-radius:10px}} .tab-nav label{{display:block;flex:1;min-width:0;text-align:center;padding:12px 8px;border-radius:6px;color:#aab9c9;cursor:pointer;font-weight:600}} .tab-nav label:hover{{background:#293b4d;color:#fff}} #view-comparison:checked ~ .tab-nav label[for="view-comparison"],#view-details:checked ~ .tab-nav label[for="view-details"]{{background:#24658c;color:#fff}} #view-comparison:focus-visible ~ .tab-nav label[for="view-comparison"],#view-details:focus-visible ~ .tab-nav label[for="view-details"]{{outline:2px solid #66c0f4;outline-offset:2px}} .tab-comparison,.tab-details{{display:none}} #view-comparison:checked ~ .tab-comparison,#view-details:checked ~ .tab-details{{display:block}}
{EXTRA_CSS}</style></head><body><main><h1>Steam Review Analyzer</h1><p class="muted">Explore player feedback with reproducible keyword models.</p><form method="get"><label>Game name or App ID<input name="appid" list="game-suggestions-a" autocomplete="off" type="text" maxlength="200" placeholder="e.g. Terraria or 105600" required value="{esc(app)}"></label><label>Compare game (optional)<input name="compare" list="game-suggestions-b" autocomplete="off" type="text" maxlength="200" placeholder="e.g. Portal 2" value="{esc(second)}"></label><label>Review limit<input name="limit" type="number" min="1" max="1000" required value="{esc(limit)}"></label><label>Source<select name="source">{options(('saved','live'),source)}</select></label><label>Date range<select name="window" id="window">{options(('all','7','30','90','custom'),window)}</select></label><label class="custom-date">Start (UTC)<input type="date" name="start" value="{esc(start_value)}"></label><label class="custom-date">End (UTC)<input type="date" name="end" value="{esc(end_value)}"></label><button id="analyze-button">Analyze reviews</button><span id="loading" role="status" hidden>Fetching and analyzing reviews…</span></form><datalist id="game-suggestions-a"></datalist><datalist id="game-suggestions-b"></datalist><p class="muted">Saved mode works offline for Team Fortress 2 (440) and Counter-Strike 2 (730). Live mode searches Steam by name and requests reviews. If several games match, enter the desired App ID. Both games use the same requested UTC date window when selected. Live date filtering searches at most 1,000 recent reviews per game; older dates may be unavailable. Results may be cached for five minutes. Predictions use v5 and are approximate.</p>{body}</main><script>{CLIENT_JS}</script></body></html>'''


def suggestions(term):
    if not 2 <= len(term) <= 200:
        return []
    try:
        response = requests.get('https://store.steampowered.com/api/storesearch/', params={'term':term,'l':'english','cc':'US'}, timeout=5)
        response.raise_for_status()
        return [{'id':x['id'], 'name':x['name']} for x in response.json().get('items', [])[:10] if isinstance(x,dict) and x.get('type')=='app' and type(x.get('id')) is int and isinstance(x.get('name'),str)]
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return []


EXTRA_CSS = Path(__file__).with_name('dashboard.css').read_text(encoding='utf-8')
CLIENT_JS = Path(__file__).with_name('dashboard.js').read_text(encoding='utf-8')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/suggest':
            term = parse_qs(url.query).get('q', [''])[0].strip()
            data = suggestions(term)
            content = json.dumps(data).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        if url.path != '/':
            self.send_error(404)
            return
        content = render(parse_qs(url.query)).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'Open http://127.0.0.1:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
