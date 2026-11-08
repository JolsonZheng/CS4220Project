
"""Retrieve public Steam reviews using IUserReviewsService."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

import requests

REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
MAX_PER_PAGE = 100
DEFAULT_RAW_DIR = Path("data/raw")


class SteamAPIError(RuntimeError):
    """Raised when the review endpoint returns an unusable response."""


def build_params(
    cursor: str = "*",
    num_per_page: int = MAX_PER_PAGE,
    language: str = "english",
    review_filter: str = "recent",
    review_type: str = "all",
    purchase_type: str = "all",
    appid: Optional[int] = None,
) -> dict:
    """Prepare Web API parameters using input_json."""
    if not 1 <= num_per_page <= MAX_PER_PAGE:
        raise ValueError(
            f"num_per_page must be in [1, {MAX_PER_PAGE}], got {num_per_page}"
        )

    filters = {
        "helpful": 0,
        "all": 0,
        "recent": 1,
        "updated": 2,
        "funny": 3,
    }
    review_types = {"all": 0, "positive": 1, "negative": 2}
    purchase_types = {
        "steam": 0,
        "all": 1,
        "non_steam_purchase": 2,
    }

    if review_filter not in filters:
        raise ValueError(f"unknown review filter: {review_filter}")
    if review_type not in review_types:
        raise ValueError(f"unknown review type: {review_type}")
    if purchase_type not in purchase_types:
        raise ValueError(f"unknown purchase type: {purchase_type}")

    request = {
        "cursor": cursor,
        "num_per_page": num_per_page,
        "languages": [language],
        "filter": filters[review_filter],
        "review_type": review_types[review_type],
        "purchase_type": purchase_types[purchase_type],
    }

    if appid is not None:
        request["appid"] = int(appid)

    return {
        "input_json": json.dumps(
            request,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    }


def fetch_page(
    appid: int,
    cursor: str = "*",
    session: Optional[requests.Session] = None,
    max_retries: int = 3,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    **param_overrides,
) -> dict:
    """Fetch one page of reviews with retries for temporary errors."""
    http = session or requests.Session()
    params = build_params(cursor=cursor, appid=appid, **param_overrides)

    last_error: Optional[str] = None

    for attempt in range(max_retries + 1):
        resp = http.get(REVIEWS_URL, params=params, timeout=30)

        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            if attempt < max_retries:
                sleep(backoff_s * (2 ** attempt))
                continue
            break

        if resp.status_code != 200:
            raise SteamAPIError(
                f"appid {appid}: HTTP {resp.status_code}"
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            content_type = resp.headers.get(
                "Content-Type", "unknown"
            )
            last_error = (
                f"HTTP {resp.status_code}, non-JSON response "
                f"(Content-Type: {content_type})"
            )

            if attempt < max_retries:
                sleep(backoff_s * (2 ** attempt))
                continue

            raise SteamAPIError(
                f"appid {appid}: {last_error}; "
                "Steam may be rate-limiting or blocking the request"
            ) from exc

        if not isinstance(payload, dict):
            raise SteamAPIError(
                f"appid {appid}: expected JSON object, "
                f"received {type(payload).__name__}"
            )

        # The replacement Steam API nests reviews inside "response".
        # Return that object so existing analysis code still works.
        page = payload.get("response", payload)

        if not isinstance(page, dict):
            raise SteamAPIError(
                f"appid {appid}: invalid API response envelope"
            )

        if not isinstance(page.get("reviews"), list):
            details = payload.get(
                "error", payload.get("message", "")
            )
            suffix = (
                f" ({str(details)[:200]})" if details else ""
            )
            raise SteamAPIError(
                f"appid {appid}: missing or invalid reviews list{suffix}"
            )

        return page

    raise SteamAPIError(
        f"appid {appid}: gave up after "
        f"{max_retries + 1} attempts ({last_error})"
    )


def iter_pages(
    appid: int,
    max_reviews: int = 500,
    session: Optional[requests.Session] = None,
    delay_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    **param_overrides,
) -> Iterator[dict]:
    """Yield review pages until the limit or the last page."""
    http = session or requests.Session()
    cursor = "*"
    seen_cursors = set()
    total = 0

    while total < max_reviews:
        page = fetch_page(
            appid,
            cursor=cursor,
            session=http,
            sleep=sleep,
            **param_overrides,
        )

        reviews = page.get("reviews", [])

        if not reviews:
            return

        yield page
        total += len(reviews)

        next_cursor = page.get("cursor")

        if not next_cursor or next_cursor in seen_cursors:
            return

        seen_cursors.add(next_cursor)
        cursor = next_cursor
        sleep(delay_s)


def save_pages(
    appid: int,
    pages: Iterator[dict],
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> list[Path]:
    """Save downloaded review pages as JSON files."""
    out_dir = Path(raw_dir) / str(appid)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for i, page in enumerate(pages):
        path = out_dir / f"page_{i:03d}.json"
        path.write_text(
            json.dumps(page, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths.append(path)

    return paths


def main(argv: Optional[list[str]] = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Download Steam reviews for one app id."
    )
    ap.add_argument("appid", type=int)
    ap.add_argument("--max-reviews", type=int, default=500)
    ap.add_argument("--language", default="english")
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
    )
    ap.add_argument(
        "--review-type",
        choices=["all", "positive", "negative"],
        default="all",
        help="Use a separate --raw-dir for negative-only downloads.",
    )

    args = ap.parse_args(argv)

    pages = iter_pages(
        args.appid,
        max_reviews=args.max_reviews,
        language=args.language,
        review_type=args.review_type,
    )

    paths = save_pages(
        args.appid,
        pages,
        raw_dir=args.raw_dir,
    )

    print(
        f"wrote {len(paths)} page(s) to "
        f"{Path(args.raw_dir) / str(args.appid)}"
    )


if __name__ == "__main__":
    main()
