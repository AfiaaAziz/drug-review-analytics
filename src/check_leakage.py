"""
check_leakage.py
----------------
Quick data-quality check: are there reviews whose text appears more than once,
and does the same review text appear in BOTH the train and the test split?
If yes, test scores could be optimistic (the model has "seen" those texts).

Run:  python src/check_leakage.py
"""

from pyspark.sql import functions as F

import config

spark = config.get_spark("check_leakage")
df = spark.read.parquet(config.CLEAN_REVIEWS_PATH).select("uniqueID", "source", "drugName", "review_clean")

total = df.count()
distinct_texts = df.select("review_clean").distinct().count()
print(f"Total reviews          : {total:,}")
print(f"Distinct review texts  : {distinct_texts:,}")
print(f"Rows with repeated text: {total - distinct_texts:,}")

train_texts = df.filter("source = 'train'").select("review_clean").distinct()
test = df.filter("source = 'test'")
n_test = test.count()
overlap = test.join(train_texts, on="review_clean", how="left_semi").count()
print(f"\nTest reviews                         : {n_test:,}")
print(f"Test reviews whose text is also in train: {overlap:,} ({overlap / n_test:.1%})")

print("\nExample of one repeated text and the drug names it appears under:")
(df.groupBy("review_clean")
   .agg(F.count("*").alias("copies"), F.collect_set("drugName").alias("drug_names"))
   .filter("copies > 1")
   .orderBy(F.desc("copies"))
   .select("copies", "drug_names", F.substring("review_clean", 1, 80).alias("review_start"))
   .show(5, truncate=False))

# saved for the report and the dashboard (no numbers typed by hand)
import pandas as pd  # noqa: E402
pd.DataFrame([{"total_reviews": total, "distinct_texts": distinct_texts,
               "rows_with_repeated_text": total - distinct_texts,
               "test_reviews": n_test, "test_texts_also_in_train": overlap,
               "test_overlap_pct": round(100 * overlap / n_test, 1)}]) \
  .to_csv(config.OUTPUTS_DIR / "leakage_check.csv", index=False)
print("Saved outputs/leakage_check.csv")

spark.stop()
