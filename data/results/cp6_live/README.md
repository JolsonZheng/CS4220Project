# CP6 live matched-window evidence

Dashboard exports supplied by the student from the December 11, 2026 ET live comparison (December 12 UTC). Requested UTC dates: December 6–12, review limit 1,000 per game, model v5.

From the repository root run `python scripts/cp6_matched_window.py`. The script checks unique JSON review IDs and matching CSV ID sets and recomputes descriptive statistics and matched review ID lists from the original exports. It does not refetch reviews or rerun the classifier.

Expected inclusive overlap: 2026-12-08 06:56:51 UTC through 2026-12-12 03:21:41 UTC. Expected counts: 265 (440), 994 (730), total 1,259.

Limitations: bounded recent samples, unequal sample sizes, no guarantee of exhaustive coverage or representativeness. Sentiment and themes are model predictions, not human reference labels. This is a descriptive comparison, not an accuracy evaluation. The mixed class may include reviews without decisive keyword evidence.
