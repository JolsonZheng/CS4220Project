"""Checkpoint 4: estimate the request/token/cost budget of an LLM comparison before running it.

The plan asks for the model, the review count, the token/request budget and the cost to be
named before any model comparison is put in scope. This builds exactly the batch prompts
``model_label.py`` would send (``prompts.build_prompt``) for a given review CSV, so the
estimate matches the real requests, and prices them with per-million-token prices you pass
in (prices change; look them up on the provider's pricing page on the day you decide).

Token counts are estimated as characters / ``--chars-per-token`` (about 4 for English text
with OpenAI-style tokenizers); the completion size per review is an assumption you set with
``--completion-tokens-per-review`` (the schema asks for sentiment, two theme lists and a
summary of at most 20 words, about 40-70 tokens). After a real run, compare the estimate with
``prompt_tokens`` / ``completion_tokens`` in the run log written by ``model_label.py``.

    python -m steam_reviewer.budget 440 --reviews data/manual/440_manual_v2.csv \
        --model gpt-4o-mini --input-price 0.15 --output-price 0.60
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from .prompts import PROMPT_VERSION, build_prompt


def estimate_budget(
    reviews: pd.DataFrame,
    batch_size: int = 10,
    chars_per_token: float = 4.0,
    completion_tokens_per_review: int = 60,
    input_price_per_m: float | None = None,
    output_price_per_m: float | None = None,
    max_attempts: int = 2,
) -> dict:
    """Estimate requests, tokens and cost for labelling ``reviews`` with the model labeler."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pairs = list(zip(reviews["recommendation_id"].astype(str),
                     reviews["review_text"].fillna("").astype(str)))
    prompt_chars = []
    for start in range(0, len(pairs), batch_size):
        prompt_chars.append(len(build_prompt(pairs[start:start + batch_size])))

    n_requests = len(prompt_chars)
    prompt_tokens = sum(math.ceil(c / chars_per_token) for c in prompt_chars)
    completion_tokens = completion_tokens_per_review * len(pairs)

    result = {
        "prompt_version": PROMPT_VERSION,
        "n_reviews": len(pairs),
        "batch_size": batch_size,
        "n_requests": n_requests,
        "max_requests_with_retries": n_requests * max_attempts,
        "prompt_chars": sum(prompt_chars),
        "est_prompt_tokens": prompt_tokens,
        "est_completion_tokens": completion_tokens,
        "assumptions": {
            "chars_per_token": chars_per_token,
            "completion_tokens_per_review": completion_tokens_per_review,
        },
    }
    if input_price_per_m is not None and output_price_per_m is not None:
        cost = (prompt_tokens * input_price_per_m + completion_tokens * output_price_per_m) / 1e6
        result["est_cost_usd"] = round(cost, 4)
        # Every batch failing validation once and being retried doubles the bill.
        result["worst_case_cost_usd"] = round(cost * max_attempts, 4)
        result["prices_per_million_tokens"] = {"input": input_price_per_m,
                                               "output": output_price_per_m}
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Estimate the cost of an LLM labelling run.")
    ap.add_argument("appid", type=int)
    ap.add_argument("--reviews", type=Path, required=True,
                    help="CSV with recommendation_id and review_text (e.g. the holdout)")
    ap.add_argument("--model", required=True, help="model you intend to use (recorded only)")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--completion-tokens-per-review", type=int, default=60)
    ap.add_argument("--input-price", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--output-price", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    reviews = pd.read_csv(args.reviews, dtype={"recommendation_id": str})
    result = {"model": args.model, "reviews_file": args.reviews.as_posix(),
              **estimate_budget(reviews, args.batch_size, args.chars_per_token,
                                args.completion_tokens_per_review,
                                args.input_price, args.output_price)}
    out = args.out or Path("data/results") / f"{args.appid}_model_budget.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
