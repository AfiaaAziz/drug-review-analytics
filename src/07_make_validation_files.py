"""
07_make_validation_files.py
---------------------------
Creates the files for the MANUAL check of the side-effect extraction (step 04).
Run it ONCE; the files are then labelled by hand and scored with
08_score_validation.py. It is not part of run_all.py, so a pipeline run can
never overwrite labels.

Output (folder validation/, kept in git):
    precision_sample.csv   matched snippets from outputs/side_effect_samples.csv
                           (12 random matches per category). Question per row:
                           is this a side effect the reviewer experienced? -> 1 / 0
    recall_sample.csv      100 random reviews (any condition). Question per row:
                           which side-effect categories does the reviewer report?
                           -> category codes, e.g. "4, 9", or "0" for none.
                           The dictionary's answer is NOT in this file, so it
                           cannot influence the person labelling.
    recall_predictions.csv the dictionary's answer for those 100 reviews (hidden key)
    side_effect_codes.csv  code -> category name
    LABELLING_GUIDE.md     the rules both labellers follow

Run (from the project root, after step 04):
    python -u src/07_make_validation_files.py           # refuses to overwrite labels
    python -u src/07_make_validation_files.py --force   # start again from scratch
"""

import argparse
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

import config
from side_effect_dictionary import SIDE_EFFECTS

VALIDATION_DIR = config.PROJECT_ROOT / "validation"
RECALL_REVIEWS = 100
OVERLAP_ROWS = 30   # rows labelled by BOTH people, to measure agreement (Cohen's kappa)

GUIDE = """# Labelling guide: side-effect validation

Two people label independently. Do not discuss rows until both have finished.

## Who labels what

- `precision_sample.csv`: **both** fill rows 1-{overlap} (agreement check).
  Then person A fills `label_A` for rows {a_from}-{a_to}, and person B fills
  `label_B` for rows {b_from}-{b_to}.
- `recall_sample.csv`: split the rows in half. Use `true_codes_A` or
  `true_codes_B` for your rows. If there is time, both label rows 1-20.

## What counts as a side effect

A side effect is a symptom that the reviewer says **they (or the patient they write
about) had while taking or after taking THIS drug**. It does not have to be caused by
the drug for certain; the reviewer only has to report it.

These are **not** side effects (label 0, or leave the code out):
- a symptom that is the reason for taking the drug ("I take it for my anxiety")
- a symptom that existed **before** the drug and did not get worse
- a symptom the reviewer did **not** have ("no nausea", "I was afraid of weight gain")
- an improvement ("my acne cleared up")
- a side effect of **another** drug they took earlier
- general statements ("this drug can cause headaches in some people")

## Precision file (`precision_sample.csv`)

Read `snippet` (NEG / IMP mark words hidden by the negation / improvement rules).
Write **1** if the matched words describe a side effect of the category in
`category` as defined above, otherwise **0**. If the snippet is not enough to decide,
write **0** and add a short note in `notes`.

## Recall file (`recall_sample.csv`)

Read the whole `review`. In `true_codes_A` / `true_codes_B`, write the code of
**every** category the reviewer reports as a side effect (codes in
`side_effect_codes.csv`), separated by commas, for example `4, 9`.
Write **0** if the review reports no side effect. Leave the cell **empty**
only if you did not label the row.

Use only the 23 categories. A symptom that fits no category (e.g. "blurred vision")
goes in `notes`, not in the codes.

Save as CSV (UTF-8). In Excel: File > Save As > "CSV UTF-8".
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()

    VALIDATION_DIR.mkdir(exist_ok=True)
    targets = ["precision_sample.csv", "recall_sample.csv", "recall_predictions.csv"]
    existing = [t for t in targets if (VALIDATION_DIR / t).exists()]
    if existing and not args.force:
        raise SystemExit(f"ERROR: {existing} already exist in {VALIDATION_DIR} and may contain "
                         "labels. Use --force only if you really want to start again.")

    cats = list(SIDE_EFFECTS)
    codes = pd.DataFrame({"code": range(1, len(cats) + 1), "category": cats})
    codes.to_csv(VALIDATION_DIR / "side_effect_codes.csv", index=False)
    code_of = dict(zip(codes["category"], codes["code"]))

    # 1) Precision sample: snapshot of step 04's random matches -------------------
    samples_path = config.OUTPUTS_DIR / "side_effect_samples.csv"
    if not samples_path.exists():
        raise SystemExit(f"ERROR: {samples_path} not found - run step 04 first.")
    prec = pd.read_csv(samples_path)
    prec = prec[["category", "condition", "drugName", "rating", "snippet"]] \
        .sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)  # mix categories
    prec.insert(0, "row", range(1, len(prec) + 1))
    prec["label_A"], prec["label_B"], prec["notes"] = "", "", ""
    prec.to_csv(VALIDATION_DIR / "precision_sample.csv", index=False)

    # 2) Recall sample: random distinct reviews + hidden dictionary answers -------
    spark = config.get_spark("07_make_validation_files")
    reviews = spark.read.parquet(config.CLEAN_REVIEWS_PATH).select(
        "uniqueID", "condition", "drugName", "rating", "review", "review_clean")
    flags = spark.read.parquet(config.SIDE_EFFECTS_PATH).select("uniqueID", "side_effects")
    sample = (reviews.join(flags, "uniqueID")
              .dropDuplicates(["condition", "review_clean"])
              .orderBy(F.rand(config.RANDOM_SEED)).limit(RECALL_REVIEWS)
              .drop("review_clean").toPandas())
    spark.stop()

    sample.insert(0, "row", range(1, len(sample) + 1))
    sample[["row", "uniqueID", "condition", "drugName", "rating", "review"]] \
        .assign(true_codes_A="", true_codes_B="", notes="") \
        .to_csv(VALIDATION_DIR / "recall_sample.csv", index=False)
    pd.DataFrame({
        "uniqueID": sample["uniqueID"],
        "predicted_codes": [", ".join(str(code_of[c]) for c in cats_) if len(cats_) else "0"
                            for cats_ in sample["side_effects"]],
        "predicted_categories": ["; ".join(cats_) for cats_ in sample["side_effects"]],
    }).to_csv(VALIDATION_DIR / "recall_predictions.csv", index=False)

    n = len(prec)
    half = OVERLAP_ROWS + (n - OVERLAP_ROWS) // 2
    (VALIDATION_DIR / "LABELLING_GUIDE.md").write_text(
        GUIDE.format(overlap=OVERLAP_ROWS, a_from=OVERLAP_ROWS + 1, a_to=half,
                     b_from=half + 1, b_to=n), encoding="utf-8")

    print(f"Wrote to {VALIDATION_DIR}:")
    print(f"  precision_sample.csv   {n} rows (both label rows 1-{OVERLAP_ROWS}; "
          f"A: {OVERLAP_ROWS + 1}-{half}, B: {half + 1}-{n})")
    print(f"  recall_sample.csv      {len(sample)} reviews "
          f"({int((sample['side_effects'].map(len) > 0).sum())} have a dictionary match - hidden)")
    print("  recall_predictions.csv, side_effect_codes.csv, LABELLING_GUIDE.md")


if __name__ == "__main__":
    main()
