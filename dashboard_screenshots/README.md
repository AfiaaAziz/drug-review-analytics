# Dashboard screenshots: MedPulse Analytics (Drug Review Analytics, CS323 Big Data)

Screenshots of every page, every sub-tab and every interactive control of our Streamlit dashboard
(redesigned UI), taken on 4 December 2026 from the final pipeline results (Spark 3.5 on the Ubuntu VM).
The dashboard was also black-box tested: see **[TEST_REPORT.md](TEST_REPORT.md)**
(94 checks, every input, expected vs actual result, with a link to the screenshot of each).

Open the folders in order. Full-page screenshots are tall: scroll down inside the image.

| Folder | What it shows |
|---|---|
| `01_overview/` | KPI cards (dataset size, cleaning, train/test, years), cleaning steps, rating distribution, reviews per year, top conditions; `02_` has the "Show data" tables open |
| `02_models/` | The 4 sub-tabs: duplicate-leakage check (accuracy and macro F1), tuned 3-class models with confusion matrix, binary model and rating regression (KPI cards + tables), top predictive words |
| `03_topics/` | LDA topics for each of the 8 largest conditions (one image per condition), the k = 5 comparison, and how k was chosen |
| `04_side_effects/` | The 4 sub-tabs: mention rates and rating difference, heatmap by condition, co-occurrence (lift), dictionary and manual validation |
| `05_drug_comparison/` | 95% confidence-interval plot per drug (Birth Control, Depression, Pain, Insomnia, Rosacea); `06_` brand and generic listings separately; `07_` minimum-reviews slider at its maximum; `08_` effectiveness vs risk quadrant; `09_` side-effect profile; `10_` data table with the CSV download |
| `06_trends/` | Trends 2008–2017: overall, per condition (different measures, no selection, the "up to 4" limit) and per drug |
| `07_live_analyzer/` | Live review analyzer: empty state, the 3 presets, 15 typed inputs (positive, negative, negation, mixed, condition rules, single word, gibberish, numbers, Urdu, emoji, HTML/script, uppercase, sarcasm, a 6,000-word review), empty input |
| `08_methodology_ethics/` | Pipeline, privacy and ethical limits |
| `09_mobile_and_layout/` | First view on a laptop screen; on a phone: sidebar closed, menu open, live analyzer |

Other files:
- `TEST_REPORT.md`: the black-box test report (observations and all 94 checks)
- `results.json`: the same test results in machine-readable form
