# CS4220Project
Steam Game Reviewer: ingest Steam user reviews, structure them with pandas, label sentiment and
gameplay themes with a model, and evaluate those labels against Steam's own recommend flag and
manual labels.

## Layout

- `steam_reviewer/fetch.py` - pages through `api.steampowered.com/IUserReviewsService/GetAppReviews/v1//<appid>` (cursor
  pagination, retry/backoff on 429/5xx) and saves raw JSON to `data/raw/<appid>/page_NNN.json`.
- `steam_reviewer/parser.py` - flattens raw pages into a DataFrame (dedup by recommendation id,
  empty reviews dropped, UTC timestamps, playtime in hours) and writes `data/processed/<appid>_reviews.csv`.
- `steam_reviewer/prompts.py` - closed sentiment/theme schema, batch prompt builder, strict JSON
  validation of model replies; the model is injected as `complete(prompt) -> str`.
- `steam_reviewer/evaluate.py` - agreement with the reviewer's thumbs-up and with a manual-label CSV
  (`recommendation_id,sentiment,praise,complaints`, themes `;`-separated).
- `tests/` - unit tests using a synthetic fixture and a fake HTTP session / fake model (no network).

## Usage

    pip install -r requirements.txt
    python -m steam_reviewer.fetch 440 --max-reviews 500
    python -m steam_reviewer.parser 440
    pytest

## Checkpoint 3: label quality

- `steam_reviewer/analyze.py` - two keyword baselines. `v1` is the Checkpoint 2 labeler, kept
  unchanged for comparison. `v2` (default) scores sentiment per clause (split on punctuation and
  "but/however/though"), flips a term negated within three words ("cannot enjoy", "no lag"),
  reads ratings such as `10/10` and `<3`, and uses a broader vocabulary built from the
  Checkpoint 2 false negatives. Themes take the polarity of the clause they appear in, so a
  review that is mixed overall still yields praise and complaints; every theme found is also
  kept in a `themes` (mentions) column.
- `steam_reviewer/cli.py --method v1|v2` - the report now includes sentiment coverage, theme
  coverage and theme mentions.
- `steam_reviewer/manual_eval.py`
  - `--mode balanced` draws a 50-review set balanced across thumbs-up/down and short/long
    reviews, excluding the Checkpoint 2 sample (`--exclude data/manual/440_manual.csv`), into
    `data/manual/<appid>_manual_v2.csv`. Fill `sentiment`, `praise`, `complaints` (themes
    `;`-separated) and set `label_source` to `human` for every row you read and labelled.
  - `--mode evaluate` reports accuracy, coverage (share of non-mixed predictions), polar
    accuracy, confusion matrix, the list of disagreements, theme precision/recall for praise,
    complaints and mentions, and per-theme precision/recall.
  - `--mode compare` relabels the manual reviews with v1 and v2 (and, with `--model-labels`,
    an LLM) and compares them on the same reviews -> `data/results/<appid>_comparison.json`.
- `steam_reviewer/model_label.py` - optional LLM labeler over any OpenAI-compatible endpoint
  (`MODEL_API_KEY`, `MODEL_BASE_URL`, `MODEL_NAME`), with retry/backoff and a run log of every
  request (status, latency, tokens).

Checkpoint 3 workflow:

    python -m steam_reviewer.fetch 440 --max-reviews 300 --review-type negative --raw-dir data/raw_negative
    python -m steam_reviewer.cli 440                       # v2 labels + report
    python -m steam_reviewer.manual_eval 440 --mode balanced --raw-dir data/raw --raw-dir data/raw_negative \
        --exclude data/manual/440_manual.csv --min-length 10
    # label data/manual/440_manual_v2.csv by hand, label_source=human
    python -m steam_reviewer.manual_eval 440 --mode compare --manual-file data/manual/440_manual_v2.csv
    # optional: MODEL_API_KEY=... python -m steam_reviewer.model_label 440 --manual-file data/manual/440_manual_v2.csv
    #           then rerun compare with --model-labels data/results/440_model_labels.csv
    pytest

## Checkpoint 4: evaluation and reference labels

The Checkpoint 3 development scores were measured on rules tuned on the original 30 reviews. For Checkpoint 4, v1 and v2 were tested against two **different** sets of 50 review IDs. The first set was initially AI-annotated (44% vs 58% accuracy). The second set was also initially AI-annotated and was subsequently verified by the student (54% vs 64% accuracy).

- Canonical verified source, preserved byte-for-byte: `data/manual/440_manual_verified_second_50.csv`.
- Frozen first verified-set result: `data/results/440_holdout_first.json`, including source/rules fingerprints and detailed confusion matrices.
- Review balance: 48 Steam thumbs-up / 2 thumbs-down. This is **not** a balanced negative class evaluation.
- These 50 reviews are different from the original 30 development reviews, but the verified annotations were previously AI-prelabeled, so the review process was **not blind**.
- The `label_source` values in historical CSVs are preserved for traceability; per-row AI disclosure is not asserted as a course requirement. No rule was modified before freezing the result.
- Both compared baselines are keyword rule systems, not separately trained language models.

`steam_reviewer/holdout.py` can validate the student-submitted reference set (`--mode check`), freeze results once (`--mode first`), export disagreements (`--mode errors`), and summarize user-categorized errors (`--mode error-summary`). The original file's `label_source=human` is how the uploaded verified source was provided; it does not mean AI never helped create the labels. Do not rewrite the canonical CSV or frozen JSON without intentionally starting a new evaluation.

Checkpoint 4 verification commands (from the project root):

```powershell
python -m steam_reviewer.holdout 440 --mode check --holdout-file data/manual/440_manual_verified_second_50.csv
python -m pytest -v
```

The first result is already frozen; do not rerun `--mode first` on top of it. `data/results/440_holdout_errors.csv` has 38 disagreements and `data/results/440_holdout_error_categories_suggested.csv` has 12 **unverified AI suggestions**. Inspect and categorize at least 10 actual errors yourself before reporting the error-analysis milestone as finished. The frozen JSON and CSV evidence is stored under `data/results/`.

## Checkpoint 4 extension: temporal trend analysis (additional work beyond ai-suggestions/cp4)

`steam_reviewer/trends.py` groups saved reviews by UTC calendar day, week (Monday
start), or month and reports, for each window, sample size, Steam recommendation
rate, predicted sentiment counts, and per-theme mention rates. It compares the
first and last windows meeting a configurable minimum sample size. It never
modifies the keyword rules or the independent holdout labels.

    python -m steam_reviewer.trends 440 --frequency D --min-reviews 10
    python -m steam_reviewer.trends 440 --frequency W --min-reviews 10
    python -m pytest -v > data/results/pytest_cp4_2026-11-08.log

The committed daily example at `data/results/440_trends_d.json` uses the existing
200 saved reviews dated Oct 9–11, 2026. Recommendation percentages are 90.0%,
96.2%, and 87.0% for 50, 104, and 46 reviews respectively. The Oct 9 to Oct 11
change is -3.0 percentage points. This is a *short convenience sample*, not a
claim about player sentiment across all of Steam or about a patch impact.

### Remaining Checkpoint 4 submission work

- Review and categorize at least 10 disagreements; generate the error summary.
- Carry forward all Checkpoint 2 technology assumptions and explain all changed milestones.
- Document the instructor-provided `ai-suggestions/cp4` baseline and what was independently added beyond it (trends, diagnostics, evaluation evidence).
- Insert the actual committed Git SHA in the report; archive ZIPs do not include Git history.
- Describe the labeling process accurately: student-verified AI-prelabeled reference set; avoid calling it blind.

## Checkpoint 4 additional diagnostics

`python -m steam_reviewer.diagnostics` computes paired bootstrap and exact McNemar test, per-class F1, and review-length slices for the **first** separate set of 50 AI annotations. Its JSON and CSV results are in `data/results/`. These are not the same 50 as the later verified set.

## Checkpoint 4: multi-game comparison

`steam_reviewer/compare.py` compares **two locally saved game samples**, runs the
unchanged v1 and v2 keyword baselines on each game, and reports Steam recommendation
rates, review counts/date ranges, median review length/playtime, sentiment and theme
summaries, and the differences between the two games. It writes JSON to
`data/results/<first>_vs_<second>_comparison.json`. No frontend or API key is needed.

Run this from the project root after installing dependencies:

```powershell
python -m steam_reviewer.fetch 730 --max-reviews 200
python -m steam_reviewer.compare 440 730
python -m pytest -q
```

Game `440` (Team Fortress 2) already has saved raw review pages. Game `730`
(Counter-Strike 2) requires an additional download; the compare command
**fails clearly instead of inventing data** if either game is missing. To compare
other games, fetch both IDs and pass them to `steam_reviewer.compare`.

**Interpretation:** This compares the saved samples, not full game populations.
Sampling windows and sizes may differ. V1/v2 sentiment and theme counts are
predictions; comparing their counts across games is not a measurement of
classification accuracy. To claim cross-game generalization accuracy, create
independent reference labels for the second game and evaluate them separately.
