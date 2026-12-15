# Patient Drug Review Analytics: Sentiment, Topics and Side-Effect Mentions

CS323 Big Data semester project: Afia Aziz (231561), Zumer Dhillun (231597).

A PySpark pipeline over ~215,000 patient drug reviews from Drugs.com that:

1. **predicts the rating / sentiment** from the review text (Spark MLlib),
2. **finds the main topics for each condition** with LDA,
3. **extracts side-effect mentions** with a dictionary plus negation rules,
4. **compares drugs prescribed for the same condition**, and
5. shows everything in a **Streamlit dashboard**.

The report also covers the privacy and ethical limits of using patient text.

**Live demo:** <https://medpulse-drug-reviews.streamlit.app/> (Streamlit Community Cloud; if the
app has been idle it may take about a minute to wake up).

---

## Dataset

**Drug Review Dataset (Drugs.com)**, Gräßer, Kallumadi, Malberg & Zaunseder (2018),
*Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and
Cross-Data Learning*, Proc. Digital Health (DH '18).

- UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com>
- We used the Kaggle copy "UCI ML Drug Review dataset"
  (<https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018>, downloaded as
  `archive.zip`), which contains the same two files as CSV.
  <!-- TODO (team): check the licence on the UCI page and state it here -->

Put the two files here (this folder is not in git):

```
data/raw/drugsComTrain_raw.csv    161,297 reviews
data/raw/drugsComTest_raw.csv      53,766 reviews
```

Columns: `uniqueID, drugName, condition, review, rating (1-10), date, usefulCount`.

---

## Environment (tested)

| Component | Version used |
|---|---|
| OS | Ubuntu Linux (VMware VM, 4 cores, 8 GB RAM) |
| Java | OpenJDK 17 |
| Python | 3.10 |
| Apache Spark (PySpark) | 3.5.10, local mode `local[4]`, 4 GB driver memory |
| Hadoop / HDFS | 3.3.6, single node (optional, for the raw input) |

Spark settings (memory, partitions, seed) are in [`src/config.py`](src/config.py).
We have only tested on Linux. Running Spark on Windows also needs `HADOOP_HOME` and `winutils.exe`.

### Setup

```bash
git clone <repo-url> Big-Data-Project
cd Big-Data-Project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
java -version          # must show 17 (Spark 3.5 supports Java 8/11/17)
```

### Optional: read the raw data from HDFS

```bash
start-dfs.sh
hdfs dfs -mkdir -p /user/$USER/drug_reviews/raw
hdfs dfs -put data/raw/drugsCom*_raw.csv /user/$USER/drug_reviews/raw/
hdfs dfs -ls /user/$USER/drug_reviews/raw

# tell the pipeline to read from HDFS (add to ~/.bashrc to make it permanent)
export DRUG_RAW_DIR=hdfs://localhost:9000/user/$USER/drug_reviews/raw
```

Check the NameNode address with `hdfs getconf -confKey fs.defaultFS`.
Without `DRUG_RAW_DIR` the pipeline reads `data/raw/` from local disk.

---

## Running the pipeline

```bash
python run_all.py --list        # show all steps
python run_all.py               # run everything in order (about 90 min on 4 cores: 02b ~50 min, 03b ~20 min)
python run_all.py --skip-slow   # skip the 45-minute tuning step
python run_all.py --from 03     # continue from a step
python run_all.py --only 04     # run one step
```

`run_all.py` stops at the first failing step. Each step's output is saved in
`outputs/logs/` and the timings in `outputs/run_all_timings.csv`.

| Step | Script | What it does |
|---|---|---|
| 01 | `src/01_ingest_clean.py` | Reads the CSVs (multi-line, quoted), unescapes HTML, drops corrupt rows, adds sentiment labels, and writes Parquet plus `data_quality.csv` |
| 01b | `src/check_leakage.py` | Finds review texts that appear in both train and test (59.8% of test texts) |
| 02a | `src/02_train_models.py --keep-duplicates` | Baseline models on the original, leaky split (for comparison only) |
| 02 | `src/02_train_models.py` | Baseline models on the de-duplicated split |
| 02b | `src/02b_tune_models.py` | Feature and hyper-parameter tuning (TrainValidationSplit, macro F1), binary model, rating regression |
| 03b | `src/03b_lda_k_selection.py` | Chooses the number of topics k per condition from held-out perplexity (k = 3, 5, 7, 10) |
| 03 | `src/03_lda_topics.py` | LDA topics for the 8 largest conditions, using the k chosen in 03b |
| 04 | `src/04_side_effects.py` | Side-effect extraction (23 categories) per review, condition and drug, plus co-occurrence |
| 05 | `src/05_drug_comparison.py` | Compares drugs within each condition (≥ 30 reviews, 95% confidence intervals, brand/generic listings merged) and computes yearly trends for 2008–2017 |
| 06 | `src/06_export_live_model.py` | Trains the binary sentiment model for the live analyzer, chooses the "mixed" probability band on validation data, exports the weights, and checks that the plain-Python scorer matches Spark |

### Dashboard

```bash
streamlit run app/dashboard.py   # run from the project root, so .streamlit/config.toml (theme) is used
```

The dashboard reads only `outputs/` (result CSVs and the exported live model), so it
starts without Spark or Java. It has eight pages in the sidebar: Executive Overview,
ML Model Benchmarks, Condition Topics (LDA), Side-Effect Intelligence, Drug Comparison
& Risk, Temporal Trends (2008–17), Live Review Analyzer, and Methodology & Ethics.
`app/ui_components.py` holds the styling (cards, KPI tiles, sidebar). Icons are Google
Material Symbols, which ship with Streamlit, so they work offline; the Inter font is
loaded from Google Fonts and falls back to the system font without internet.

**Hosted version:** the same dashboard runs on Streamlit Community Cloud at
<https://medpulse-drug-reviews.streamlit.app/> (repository `main` branch, main file
`app/dashboard.py`). It installs only `app/requirements.txt` (streamlit, pandas, numpy,
plotly), not PySpark: the hosted app shows the committed result tables in `outputs/`, and the
Spark pipeline itself runs on the Ubuntu VM.

Screenshots of every page and a black-box test report (94 checks, all passed) are in
[`dashboard_screenshots/`](dashboard_screenshots/README.md).

### Manual validation of the side-effect extraction

```bash
python src/07_make_validation_files.py   # once: creates validation/*.csv to label by hand
# label the files, following validation/LABELLING_GUIDE.md
python src/08_score_validation.py        # precision, recall, F1, labeller agreement (kappa)
```

`run_all.py` never runs step 07, so a pipeline run cannot overwrite the labels.

### Tests

```bash
python tests/test_side_effects.py   # side-effect rules: negation, improvement, condition exclusion
```

Step 06 also checks that the dashboard's plain-Python scorer gives the same
predictions as the Spark models on 500 test reviews.

---

## Method notes (important for interpreting the results)

- **Data leakage found and fixed.** Drugs.com lists the same review under both the brand
  name and the generic name, so **59.8%** of test review texts also appeared in the
  training set. With duplicates, Logistic Regression accuracy was 88%; after
  de-duplication and an anti-join of test against train, the same model reaches about
  73%, and the tuned models 71–74% (exact scores in `outputs/final_model_metrics.csv`).
  All reported results use the de-duplicated split.
- **No test information in the features.** `CountVectorizer` and `IDF` are fitted on the
  training data only, inside a Spark ML `Pipeline`.
- **Model selection uses validation data, never the test set.** Classes are imbalanced
  (about 66% positive), so models are selected by **macro F1** on a validation split of
  the training data (`TrainValidationSplit`), and the majority-class baseline is always
  reported.
- **Condition-specific topic modelling (LDA).** One LDA model per condition, with domain
  stop words and the condition's own name removed. The number of topics (k) is chosen on
  held-out data (step 03b).
- **Rule-based side-effect extraction.** Side effects are found with a 23-category
  lay-term dictionary ([`src/side_effect_dictionary.py`](src/side_effect_dictionary.py))
  and three filtering rules:
  - a **negation rule**, so phrases like "no nausea" are not counted;
  - an **improvement rule**, so phrases like "cleared my acne" are not counted;
  - a **condition-exclusion rule**, so a symptom is not counted when it is the condition
    being treated (for example "anxiety" in Anxiety reviews).
- **Manual validation.** Extraction quality was checked by hand-labelling samples
  (`validation/precision_sample.csv`, `validation/recall_sample.csv`): **69.8%**
  precision weighted by category frequency (72.9% on random reviews), **70.3%** recall
  (**F1 = 0.716**). Both team members labelled the same 30 rows: 93.3% agreement,
  Cohen's kappa = 0.86.

## Repository layout

```
run_all.py               runs the pipeline in order
src/                     pipeline steps and shared modules (config.py, ml_common.py, ...)
app/                     Streamlit dashboard (dashboard.py) and its UI components
.streamlit/config.toml   dashboard theme
outputs/                 result tables (CSV) used by the report and the dashboard
dashboard_screenshots/   screenshots of every page + black-box test report
data/, models/           created by the pipeline (not in git)
```
