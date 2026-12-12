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

## Checkpoint 5 results: reproduce them from a clean clone

Everything below runs offline from committed files: no Steam request, no API key.
Target: Python 3.9-3.12 on Windows (PowerShell) and Linux. Package versions are
pinned in `requirements.txt` (requests 2.32.3, pandas 2.2.3, pytest 8.3.4).

### 1. Setup

```bash
git clone --branch main <repository URL> CS4220Project
cd CS4220Project
python -m venv .venv
source .venv/bin/activate          # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Tests

```bash
python -m steam_reviewer.testlog --label cp6
```

Expected: the last line reads `NNN passed` with no failures, and a dated log
`data/results/pytest_cp6_<date>_<sha>.log` is written (commit hash in its header).

### 3. Reference sets and data provenance

```bash
python -m steam_reviewer.holdout 440 --mode check --holdout-file data/manual/440_manual_verified_second_50_updated.csv
python -m steam_reviewer.final_eval provenance
```

`data/results/data_provenance.json` lists, for each reference set (App 440 development 30,
App 440 first 50, App 440 second 50 and its notes update, App 730 Checkpoint 5 50): the file
sha256, every sampled review ID, thumbs-up/down, `label_source` counts, how the labels were
made, the raw pages they came from (sha256 per directory) and any ID not found in those pages.

How the labels were made (also in that file):

| Set | File | Labels |
|---|---|---|
| App 440 first 50 | `data/manual/440_ai_assisted_reference_50.csv` | AI-annotated, not verified |
| App 440 second 50 | `data/manual/440_manual_verified_second_50.csv` (+ `_updated`) | AI-prelabeled, then reviewed by the developer; not blind; 48 up / 2 down |
| App 730 Checkpoint 5 | `data/manual/730_cp5_reference_50_labeled.csv` | AI-assisted, then reviewed by the developer; 25 up / 25 down |

The App 730 reviews come from two separate fetches (`data/raw/730_cp5_positive/730`,
`data/raw/730_cp5_negative/730`, 100 reviews each); 25 of each were kept.

### 4. v3 vs v4 on App 730, and the zero-overlap check

```bash
python -m steam_reviewer.final_eval evaluate data/manual/730_cp5_reference_50_labeled.csv --out data/results/730_v3_v4_reproduced.json --expect data/results/730_cp5_v3_v4_comparison.json
python -m steam_reviewer.final_eval overlap data/manual/730_cp5_reference_50_labeled.csv --raw-dir data/raw/730 --expect data/results/730_cp5_overlap.json
```

Each must end with `MATCH`. The committed App 730 numbers are:

| | Sentiment acc. | Praise P | Praise R | Complaint P | Complaint R |
|---|---|---|---|---|---|
| v3 | 58.0% | 33.3% | 18.2% | 85.7% | 54.5% |
| v4 | 58.0% | 37.5% | 27.3% | 85.7% | 54.5% |

Overlap with the 200 App 730 reviews fetched at Checkpoint 4: 0 review IDs.
If `MISMATCH` is printed, the committed JSON was not produced by the current rules or
reference file: the lines after it name each differing number.

### 5. v3 vs v4 on App 440 (development set)

```bash
python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50_updated.csv --out data/results/440_v3_v4_reproduced.json
```

v4 was designed after looking at the App 440 praise misses, so this is a development-set
result, not a holdout. `holdout --mode rerun` now also reports v4.

### 6. One table for every comparison (Checkpoint 4 first and second sets included)

```bash
python -m steam_reviewer.final_eval consolidate
```

Writes `data/results/final_comparison.json` and `data/results/final_comparison.md`: v1/v2 on
the Checkpoint 4 first App 440 set (44% / 58%) and second set (54% / 64%), the Checkpoint 5
App 440 rerun with v3, v3/v4 on App 440 and App 730, and the differences between the two
Checkpoint 4 sets (shared review IDs, thumbs balance, reference sentiment mix, accuracy change).

### 7. Clean-clone verification and evidence check

```bash
python -m steam_reviewer.clean_verify --branch main
python -m steam_reviewer.evidence --branch main
```

`clean_verify` clones the branch into a temporary folder, builds a fresh virtual environment,
installs the pinned requirements, runs steps 2-6 and writes
`data/results/clean_clone_<date>_<sha>.log` (commit it). `evidence` writes
`data/results/evidence_manifest.json` with each evidence file's sha256 and last commit, and
fails if HEAD is not on `main`: merge the submission branch into `main` before quoting the
Submission Commit.

### LLM comparison: deferred

No LLM labeler was run. `steam_reviewer/model_label.py` (OpenAI-compatible) and
`steam_reviewer/budget.py` (request/token/cost estimate) exist but need an API key and a
budget. If one is run later, use a named model, label the same reference CSVs without editing
them, and add it as a separate row in the consolidated table.

### Troubleshooting

- `ModuleNotFoundError: steam_reviewer`: run commands from the repository root.
- PowerShell refuses `Activate.ps1`: `Set-ExecutionPolicy -Scope Process RemoteSigned`.
- `holdout --mode first` refuses to run: the first result is frozen on purpose; use `--mode rerun`.
- `KeyError: 'recommendation_id'` on a CSV saved by Excel: the file has a byte-order mark;
  `final_eval` reads it with `utf-8-sig`, other modules expect plain UTF-8.

## Checkpoint 6: complaint detection and browser dashboard

Built on the instructor's `ai-suggestions/cp6` branch. Additional AI-assisted work adds v5 explicit complaint cues, per-review prediction exports, a local browser dashboard, tests, and corrected App 730 label provenance. v5 preserves v4 sentiment and praise. App 730 complaint recall increases from 54.5% to 72.7% and precision from 85.7% to 88.9%; App 440 metrics are unchanged. These are existing reference sets, not a new blind test. Praise recall remains a limitation (27.3% on App 730).

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m steam_reviewer.web
```

Open http://127.0.0.1:8501. Use saved mode for App 440 or 730 (offline), or live mode to request Steam reviews. Enter a game name or App ID in either field to compare games (saved mode supports TF2 and CS2 aliases; live mode searches Steam Store and lists candidate IDs for ambiguous names), analyze using the default v5 model, and expand individual review predictions. Results display the official game title with the App ID below it; numeric live inputs use Steam Store app details for title lookup and fall back to the ID if metadata is unavailable. Review limit is per game; median review length is in characters. Press Ctrl+C to stop. The dashboard uses Python's standard-library HTTP server, intended for local use only, not public deployment.

Reproduce Checkpoint 6 (offline):

```powershell
python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50_updated.csv --methods v3 v4 v5 --out data/results/440_cp6_comparison.json
python -m steam_reviewer.final_eval evaluate data/manual/730_cp5_reference_50_labeled.csv --methods v3 v4 v5 --out data/results/730_cp6_comparison.json
python -m steam_reviewer.final_eval provenance
python -m steam_reviewer.final_eval consolidate
python -m pytest -q
```

Expected v5: App 440 sentiment 0.66, praise precision/recall 0.80/0.50, complaint precision/recall 0.545/0.75; App 730 sentiment 0.58, praise precision/recall 0.375/0.273, complaint precision/recall 0.889/0.727. Each comparison includes predictions for all 50 reviews per model. App 730 provenance reports 50 `ai_assisted` labels. The 12 App 440 suggested error categories still require personal verification; do not claim the milestone as complete. The dashboard now supports a shared requested UTC date window, but the saved App 440 and 730 datasets have no overlapping dates. An actual matched-period evaluation remains outstanding.

Each game result includes a **View on Steam** link to its store page, opening in a new tab using the resolved App ID.

### Dashboard features and time-window comparison

Compare two games using three tabs: Game comparison and one report per game. The website uses v5 only; historical model evaluation commands remain available. The overview compares counts and sample-normalized percentages. Choose all sampled dates, the last 7/30/90 UTC calendar days (including today), or an inclusive custom UTC range. Both games receive the same requested range. Live date filtering searches at most 1,000 recent reviews per game before filtering and applying the requested per-game limit; it is not exhaustive historical retrieval. Saved mode filters the existing snapshots. Empty ranges produce an error; comparison warns if observed date ranges do not overlap. Saved App 440 spans October 9–11, 2026 and App 730 spans November 8, 2026; they cannot establish a matched-period evaluation.

Each game report shows daily/weekly/monthly sentiment and Steam recommendation trends, with fewer than five reviews marked low sample. Theme names open matching review rows. Search by keyword or ID, filter by sentiment and praise/complaint themes, and sort by date or length. CSV exports all analyzed rows (not just filtered rows); JSON includes statistics, insights, and per-review predictions. Review IDs link to Steam where an author Steam ID exists. Live mode displays official Steam header artwork when available, and provides debounced game-name suggestions. Saved mode remains offline, so artwork is omitted. A loading indicator and retry button accompany analysis. Live review pages are cached in memory for five minutes (up to 16 sample keys); restarting clears the cache. The maximum review limit is 1,000. No new dependencies are required.

Example saved test: compare TF2 and CS2 with a custom range 2026-10-01 to 2026-11-30; both reports appear with a non-overlap warning. To test an actual matched-period comparison, collect both games during the same date window and verify the observed dates and sample sizes. All trends and theme classifications describe sampled reviews, not population-level estimates.
