# Steam Reviewer

A Python Steam-review analysis tool and local browser dashboard. It fetches and caches public Steam reviews, computes review statistics, labels sentiment and praise/complaint themes with deterministic keyword models (v1–v5), and compares games and review-time windows. The dashboard uses v5. No paid model or LLM is needed for the final deliverables.

## Requirements and setup (Linux grading workflow)

- Python 3.13 (checked with 3.13.5 on Linux x86-64); Git and pip/venv.
- Direct dependencies are pinned in `requirements.txt`: NumPy 2.3.5, pandas 2.2.3, requests 2.32.5, pytest 9.0.2. These are the versions used for the Linux archive audit. Installation into a new virtual environment should be checked with the clean-clone helper below.
- CPU only, no GPU, API key, account, database, or Node installation. The committed `data/` directory is about 3 MB. No Git LFS or additional dataset download is required. The grader's 4-core/6-GB machine is sufficient for these small samples; peak memory has not been measured.
- Internet is needed to install packages and optionally fetch new Steam data. All numbered evaluation steps use committed data only.
- From a fresh clone of the submitted `main` commit, run the following in the repository root. Do not pull a newer commit during grading.

```bash
git clone https://github.com/JolsonZheng/CS4220Project.git
cd CS4220Project
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Expected: installation completes successfully. On Windows, use `python -m venv .venv` with Python 3.13 and `.venv\Scripts\Activate.ps1` instead of the Linux activation command.

## Quickstart: reproduce the final classifier and matched-window results

### 1. Automated tests

```bash
python -m pytest -q
```

Expected: `198 passed` with no failures (2.21 s in the initial Linux audit; runtime varies). Tests use cached data and mocked network calls. The final evaluation does not require live Steam access.

### 2. Recompute the App 440 and App 730 v3/v4/v5 evaluations

```bash
python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50_updated.csv --methods v3 v4 v5 --out data/results/440_cp6_reproduced.json --expect data/results/440_cp6_comparison.json
python -m steam_reviewer.final_eval evaluate data/manual/730_cp5_reference_50_labeled.csv --methods v3 v4 v5 --out data/results/730_cp6_reproduced.json --expect data/results/730_cp6_comparison.json
```

Expected: both commands end with `MATCH`. They rerun each classifier against the 50 saved reference reviews, recompute metrics, and write full predictions and summary JSON. The check uses a tolerance of 0.0015 on fractional summary metrics. Dates and provenance metadata can differ from the original run.

| App | Version | Sentiment accuracy | Praise precision | Praise recall | Complaint precision | Complaint recall |
|---|---|---:|---:|---:|---:|---:|
| 440 | v3 | 0.66 | 0.750 | 0.125 | 0.545 | 0.750 |
| 440 | v4 | 0.66 | 0.800 | 0.500 | 0.545 | 0.750 |
| 440 | v5 | 0.66 | 0.800 | 0.500 | 0.545 | 0.750 |
| 730 | v3 | 0.58 | 0.333 | 0.182 | 0.857 | 0.545 |
| 730 | v4 | 0.58 | 0.375 | 0.273 | 0.857 | 0.545 |
| 730 | v5 | 0.58 | 0.375 | 0.273 | 0.889 | 0.727 |

On App 730, v5 improves complaint recall by 18.2 percentage points and precision by 3.2 points (rounded), with no sentiment-accuracy or praise-recall improvement over v4. App 440 is unchanged. These are reused reference sets, not a blind evaluation; the App 730 labels are AI-assisted. v5 does not establish independent generalization.

### 3. Recompute the actual matched time-window comparison

```bash
python scripts/cp6_matched_window.py
```

Expected: regenerates `data/results/cp6_live/matched_window_summary.json` and `matched_440_ids.csv` / `matched_730_ids.csv` in that directory from the committed exports. It checks unique JSON review IDs and identical CSV/JSON ID sets, computes the inclusive intersection of observed UTC creation timestamps, and recalculates statistics (rather than printing an existing result file).

Exact window: **2026-12-08T06:56:51+00:00 through 2026-12-12T03:21:41+00:00**. The original live run was December 11 ET / December 12 UTC, with December 6–12 requested and a 1,000-review retrieval cap per game.

| Metric | App 440 (Team Fortress 2) | App 730 (Counter-Strike 2) |
|---|---:|---:|
| Original reviews | 429 | 999 |
| Matched reviews | 265 | 994 |
| Excluded | 164 | 5 |
| Recommended count | 257 | 779 |
| Recommended % | 96.981 | 78.370 |
| Positive / mixed / negative predictions | 145 / 113 / 7 | 362 / 515 / 117 |
| Median playtime (hours) | 61.55 | 221.65 |
| Median review length (characters) | 22 | 14 |
| Gameplay praise % | 23.396 | 10.966 |
| Multiplayer complaint % | 1.132 | 10.966 |

Total matched reviews: 1,259. Counts and timestamp boundaries should match exactly; percentages should match to 0.001 percentage point. This workflow recomputes descriptive statistics from frozen exported predictions; it does not rerun the classifier or request fresh Steam reviews. The samples have unequal sizes and bounded coverage, not a representative population or an accuracy benchmark. See [matched-window methodology](data/results/cp6_live/README.md).

## Additional offline workflows

### 4. Reproduce the Checkpoint 5 cross-game claims

```bash
python -m steam_reviewer.final_eval evaluate data/manual/730_cp5_reference_50_labeled.csv --out data/results/730_v3_v4_reproduced.json --expect data/results/730_cp5_v3_v4_comparison.json
python -m steam_reviewer.final_eval overlap data/manual/730_cp5_reference_50_labeled.csv --raw-dir data/raw/730 --expect data/results/730_cp5_overlap.json
python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50_updated.csv --out data/results/440_v3_v4_reproduced.json
```

Expected: first two commands print `MATCH`; App 730 has 50 evaluation reviews, 200 original cached reviews and zero overlapping IDs. App 440 v3/v4 prints the same metrics as Step 2. The output JSONs contain regenerated predictions. Zero ID overlap with the original sample is not equivalent to a blind benchmark.

### 5. Reproduce the two distinct Checkpoint 4 comparisons and reference checks

```bash
python -m steam_reviewer.final_eval evaluate data/manual/440_ai_assisted_reference_50.csv --methods v1 v2 --out data/results/440_cp4_first_reproduced.json
python -m steam_reviewer.final_eval evaluate data/manual/440_manual_verified_second_50.csv --methods v1 v2 --out data/results/440_cp4_second_reproduced.json
python -m steam_reviewer.holdout 440 --mode check --holdout-file data/manual/440_manual_verified_second_50_updated.csv
```

Expected: first set v1/v2 sentiment accuracy 0.44/0.58, second set 0.54/0.64. First-set praise recall 0.042/0.250, complaint recall 0/0.300; second-set praise recall 0.042/0.167, complaint recall 0/0. Compare printed metrics with `440_ai_assisted_comparison_50.json` and `440_holdout_first.json` under `data/results/`. These older artifacts have a different nested format from the newer `--expect` input, so compare the printed summary numbers rather than passing them to `--expect`. Reference check reports `ok: true`, 50 rows, 48 thumbs-up / 2 thumbs-down and zero overlap with the development sample. The historical `n_human` field counts rows marked human in the preserved reference file; the original labels were AI-prelabeled and are not a blind human reference. Do not overwrite frozen historical results.

### 6. Generate provenance and consolidate historical and current comparisons

```bash
python -m steam_reviewer.final_eval provenance
python -m steam_reviewer.final_eval consolidate
```

Expected: `data/results/data_provenance.json` contains five reference records (30, 50, 50, 50, 50 rows, including the updated copy of the second set), each with zero IDs missing from committed raw pages. App 730 has 50 `ai_assisted` labels. `data/results/final_comparison.json` and `final_comparison.md` consolidate existing reference-set results; the two CP4 sets have zero shared IDs, recommendation balances 42/8 and 48/2, and accuracy changes +0.10 for v1 and +0.06 for v2. Consolidation reads result files rather than rerunning classifiers; Steps 2, 4 and 5 regenerate metrics independently.

### 7. Reproduce saved game comparison and trends

```bash
python -m steam_reviewer.compare 440 730
python -m steam_reviewer.trends 440 --frequency D --min-reviews 10
```

Expected: `data/results/440_vs_730_comparison.json` reports 200 reviews per game, Steam recommended 92.5% vs 88.5%, v2 sentiment coverage 0.53 vs 0.40. `data/results/440_trends_d.json` reports Oct 9–11 UTC sample sizes 50, 104 and 46, with recommendation percentages 90.0, 96.2 and 87.0. The two historical game samples have disjoint dates (October 9–11 vs November 8); use Step 3 for the matched-window comparison.

### 8. Run the final dashboard

```bash
python -m steam_reviewer.web
```

Expected console line: `Open http://127.0.0.1:8501`. The server should respond at that address; stop with Ctrl+C. It is a local development/demo server, not a public production deployment.

For a manual offline demonstration: select saved source, enter `440` (or `TF2`) and optional comparison `730` (or `CS2`), use all sampled dates and a review limit of 200, and analyze. Both games show 200 reviews. The comparison tab and separate game tabs show review statistics, sentiment/theme distributions, daily/weekly/monthly trends, and individual predictions. The historical date ranges do not overlap. Try a shared custom range covering 2026-10-01 through 2026-11-30 to see the non-overlap warning. Expand Individual review predictions to filter by text, ID, sentiment or theme and download CSV/JSON. CSV contains all analyzed rows, not just filtered rows. The server is stopped by the grading harness after checking the address; no manual UI input is needed for the offline automated steps.

Optional live demonstration (network required): switch source to live, enter a Steam game name or App ID, set a review limit up to 1,000 and select a shared UTC date range. Live mode supports Steam Store title lookup, autocomplete and header artwork; saved mode avoids network calls and omits artwork. The live results vary with Steam availability and new reviews; use Step 3 to reproduce the exact reported comparison. Date filtering searches at most 1,000 recent reviews per game and is not an exhaustive historical search. Review links are shown when author IDs exist in memory; dashboard exports omit the author Steam ID. Live results are cached in memory for five minutes. Low-sample trend periods have fewer than five reviews.

## Data provenance and output map

All files below are committed. Counts refer to review records, not header lines. Raw snapshots are public Steam review samples; no credentials are needed. Do not interpret Steam language tags as a guarantee that every review is English.

| Input or output | Rows / purpose | Source / date |
|---|---|---|
| `data/raw/440/` | 200 cached reviews | Steam, Oct 9–11, 2026 UTC review dates |
| `data/raw/730/` | 200 cached reviews | Steam, Nov 8, 2026 |
| `data/raw/730_cp5_positive/730/`, `data/raw/730_cp5_negative/730/` | 100 each, 25 retained per side | Steam, CP5 Nov 20 |
| `data/manual/440_manual.csv` | 30 development reviews | AI-assisted, CP2; used for rule development |
| `data/manual/440_ai_assisted_reference_50.csv` | 50 reference reviews | AI-annotated, CP4 first set, not human verified |
| `data/manual/440_manual_verified_second_50.csv`, `440_manual_verified_second_50_updated.csv` | same 50 IDs; preserve original and notes update | AI-prelabeled, previously reported student-reviewed, not blind; 48/2 recommendation balance |
| `data/manual/730_cp5_reference_50_labeled.csv` | 50, 25/25 recommendation balance | AI-assisted, CP5; all 50 rows explicitly `ai_assisted` |
| `data/results/440_holdout_error_categories_suggested.csv` | 12 instructor-provided suggestions | AI-suggested, unverified |
| `data/results/440_holdout_error_categories_verified.csv` | 12 historical instructor-provided rows | source field blank; filename does not establish human verification |
| `data/results/440_holdout_error_categories_ai_reviewed.csv` | 12 AI-assisted error analyses | CP6, Dec 11; no personal verification claimed |
| `data/results/440_cp6_comparison.json`, `730_cp6_comparison.json` | v3/v4/v5 summary and per-review predictions | CP6 evaluation, Step 2 |
| `data/results/cp6_live/steam-440-v5.json`, `.csv` | 429 live exported predictions | Dec 11 ET / Dec 12 UTC |
| `data/results/cp6_live/steam-730-v5.json`, `.csv` | 999 live exported predictions | Dec 11 ET / Dec 12 UTC |
| `data/results/cp6_live/matched_window_summary.json`, `matched_440_ids.csv`, `matched_730_ids.csv` | matched results, 265 and 994 rows | Step 3 |
| `data/results/cp6_linux_archive_audit.log` | execution evidence from extracted repository | Linux/Python 3.13.5; existing package environment, not fresh clone |
| `data/results/cp6_offline_verification.log` | earlier 162-test evaluation log | historical CP6 baseline; not final test count |

The data provenance generator records reference and raw-page hashes and sample IDs. Live exports are separate from the labeled reference sets and are not used to compute accuracy. Mixed sentiment can include insufficient decisive keyword evidence. Existing labels, short reviews, sarcasm, multilingual text, sampling imbalance and tuning on reused reference sets limit accuracy and theme recall. The CP6 personal review of at least 10 App 440 error categories was not completed: all 12 new category analyses are AI-assisted. No LLM comparison or new blind reference benchmark was performed.

## Implementation and checkpoint history

- `steam_reviewer/fetch.py`: Steam review retrieval, cursor paging, retries and raw JSON caching. An API response change in CP4 required endpoint and nested-envelope handling.
- `parser.py`, `analyze.py`, `evaluate.py`: normalization, deterministic models and reference-based metrics. CP2 v1; CP3 v2 clause polarity/negation; instructor CP5 v3 implicit complaint handling; CP5 v4 gameplay praise cues; CP6 v5 additional complaint cues.
- `compare.py`, `trends.py`, `final_eval.py`, `holdout.py`: multi-game comparison, time aggregation, evaluation and provenance.
- `web.py`, `dashboard.js`, `dashboard.css`: local interactive dashboard and exports. Tests are under `tests/`.
- CP6 started with the instructor-provided `ai-suggestions/cp6` implementation imported in `e172016`. Additional AI-assisted changes are separated in `4596fca` (v5 and dashboard) and `046a803` (matched-window evidence). The student directed changes and ran local tests and live demonstration. The instructor baseline is not claimed as original work.
- Optional LLM labeling and cost estimation modules exist (`model_label.py`, `budget.py`); no LLM labeler benchmark was run. Live use would need `MODEL_API_KEY`, `MODEL_BASE_URL` and `MODEL_NAME`, with a separately selected model and budget. Do not run it to reproduce the submitted results.

## Troubleshooting and maintainer verification

- `ModuleNotFoundError`: activate the virtual environment, install requirements and run from the repository root.
- PowerShell activation blocked: use the environment's Python executable directly or `Set-ExecutionPolicy -Scope Process RemoteSigned` for the current shell.
- `MATCH` missing / `MISMATCH`: check that the graded code and reference CSV are unchanged; printed lines identify differing metrics. Do not edit the committed expected numbers to make a failing comparison pass.
- Port 8501 already in use: stop the existing server or use `python -m steam_reviewer.web --port 8502`.
- Steam/API failure: use saved mode or the committed exports. No live fetch is needed for any reported offline metric.
- `holdout --mode first` rejects an existing result: this is intentional. Use the non-destructive evaluation commands in Step 5 instead.
- For the project owner, `python -m steam_reviewer.clean_verify --branch checkpoint6` clones the committed branch locally into a temporary folder, creates an isolated venv, installs requirements, runs the offline workflows, and saves a dated `clean_clone_*.log` in `data/results/`. Use `--branch main` after merging. This requires package-install internet access; it is a developer check, not a required extra grader step. The audit log distinguishes the extracted-archive test from an isolated fresh-install test.
- For the project owner, `python -m steam_reviewer.evidence --branch main` records file hashes and Git commits in a manifest once the final evidence is committed on main. This is optional audit metadata and does not replace reproduction.
