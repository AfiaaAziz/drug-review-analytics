"""
01_ingest_clean.py
------------------
Step 1 of the pipeline: load, merge and clean the Drugs.com review data.

Input : drugsComTrain_raw.csv + drugsComTest_raw.csv (from HDFS or data/raw/)
Output: data/processed/reviews_clean.parquet  (cleaned table used by all later steps)
        outputs/data_quality.csv              (row counts before/after each cleaning rule)
        outputs/eda_rating_distribution.csv   (small tables for the dashboard)
        outputs/eda_top_conditions.csv
        outputs/eda_reviews_per_year.csv

Raw format (checked with `head` on the real file):
    uniqueID,drugName,condition,review,rating,date,usefulCount
    206461,Valsartan,Left Ventricular Dysfunction,<review>,9,20-May-12,27
  * Comma separated, header row present
  * The review field is wrapped in three double-quote characters in the file,
    contains doubled quotes ("") and real newlines
  * After CSV parsing the review itself starts and ends with a literal " character
  * Date looks like 20-May-12  ->  pattern d-MMM-yy

Run (from the project root, venv active):
    python src/01_ingest_clean.py
"""

import html
import time

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import StringType

import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# StringType() object (not the "string" text) so the UDF can be defined
# before the SparkSession exists.
@pandas_udf(StringType())
def html_unescape(s: pd.Series) -> pd.Series:
    """
    Decode every HTML entity (&#039; -> ', &quot; -> ", &amp; -> &, ...).
    Python's html.unescape handles all named and numeric entities, which is
    safer than a hand-written list of regexp_replace calls.
    A pandas UDF processes data in Arrow batches, so it is much faster than
    a plain row-by-row Python UDF.
    """
    return s.map(lambda x: html.unescape(x) if x is not None else None)


def read_raw(spark, file_name: str, source: str):
    """Read one raw CSV file and tag every row with its origin (train/test)."""
    path = f"{config.RAW_DIR.rstrip('/')}/{file_name}"
    df = (
        spark.read
        .option("header", True)
        .option("multiLine", True)    # reviews contain real line breaks
        .option("quote", '"')
        .option("escape", '"')        # "" inside a quoted field means a literal "
        .option("inferSchema", False) # read everything as string, cast ourselves
        .csv(path)
    )
    return df.withColumn("source", F.lit(source))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    spark = config.get_spark("01_ingest_clean")
    quality = []  # (step, rows) pairs for the data-quality report

    # 1) Load and merge ------------------------------------------------------
    train = read_raw(spark, config.TRAIN_FILE, "train")
    test = read_raw(spark, config.TEST_FILE, "test")
    df = train.unionByName(test)

    n_train, n_test = train.count(), test.count()
    quality += [("raw_train_rows", n_train), ("raw_test_rows", n_test),
                ("raw_total_rows", n_train + n_test)]
    print(f"Loaded train={n_train:,}  test={n_test:,}")

    # 2) Cast types ------------------------------------------------------------
    df = (
        df.withColumn("uniqueID", F.col("uniqueID").cast("long"))
          .withColumn("rating", F.col("rating").cast("double").cast("int"))
          .withColumn("usefulCount", F.col("usefulCount").cast("int"))
    )

    # 3) Clean text fields -----------------------------------------------------
    df = (
        df
        # decode HTML entities in all text columns
        .withColumn("drugName", F.trim(html_unescape(F.col("drugName"))))
        .withColumn("condition", F.trim(html_unescape(F.col("condition"))))
        .withColumn("review", html_unescape(F.col("review")))
        # remove the literal quote characters that wrap every review
        .withColumn("review", F.regexp_replace("review", r'^\s*"+|"+\s*$', ""))
        # collapse newlines / repeated spaces into one space
        .withColumn("review", F.trim(F.regexp_replace("review", r"\s+", " ")))
        # lower-cased copy used for ML, LDA and side-effect matching;
        # the original-case `review` is kept for display in the dashboard
        .withColumn("review_clean", F.lower(F.col("review")))
    )

    # 4) Drop bad rows ---------------------------------------------------------
    # 4a. rows that failed to parse (missing id, rating or review text)
    df = df.filter(F.col("uniqueID").isNotNull()
                   & F.col("rating").between(1, 10)
                   & F.col("review").isNotNull()
                   & (F.length("review") > 0))
    quality.append(("after_drop_unparsed_rows", df.count()))

    # 4b. missing condition
    df = df.filter(F.col("condition").isNotNull() & (F.length("condition") > 0))
    quality.append(("after_drop_null_condition", df.count()))

    # 4c. corrupt condition text scraped from the web page, e.g.
    #     "3</span> users found this comment helpful."
    df = df.filter(~F.col("condition").contains("</span>")
                   & ~F.lower(F.col("condition")).contains("users found this comment helpful"))
    quality.append(("after_drop_corrupt_condition", df.count()))

    # 4d. duplicate review IDs (safety check across train + test)
    df = df.dropDuplicates(["uniqueID"])
    quality.append(("after_drop_duplicate_ids", df.count()))

    # 4e. fix a condition name that is truncated in the source data
    df = df.withColumn(
        "condition",
        F.when(F.col("condition") == "Bipolar Disorde", "Bipolar Disorder")
         .otherwise(F.col("condition"))
    )

    # 5) Dates -----------------------------------------------------------------
    df = (
        df.withColumn("review_date", F.to_date("date", "d-MMM-yy"))
          .withColumn("year", F.year("review_date"))
          .withColumn("month", F.month("review_date"))
          .drop("date")
    )

    # 6) Labels and simple features ----------------------------------------
    # sentiment_label: 0 = Negative (1-4), 1 = Neutral (5-6), 2 = Positive (7-10)
    df = (
        df.withColumn(
            "sentiment_label",
            F.when(F.col("rating") >= 7, 2).when(F.col("rating") >= 5, 1).otherwise(0)
        )
        .withColumn(
            "sentiment",
            F.when(F.col("sentiment_label") == 2, "Positive")
             .when(F.col("sentiment_label") == 1, "Neutral")
             .otherwise("Negative")
        )
        # binary label (rating >= 7) for an optional 2-class experiment
        .withColumn("is_positive", (F.col("rating") >= 7).cast("int"))
        .withColumn("review_word_count", F.size(F.split("review_clean", " ")))
    )

    df = df.select(
        "uniqueID", "source", "drugName", "condition", "review", "review_clean",
        "rating", "sentiment_label", "sentiment", "is_positive",
        "usefulCount", "review_date", "year", "month", "review_word_count",
    )

    # 7) Save cleaned table ----------------------------------------------------
    df = df.cache()
    final_rows = df.count()
    df.coalesce(4).write.mode("overwrite").parquet(config.CLEAN_REVIEWS_PATH)
    print(f"Saved {final_rows:,} clean rows -> {config.CLEAN_REVIEWS_PATH}")

    bad_dates = df.filter(F.col("review_date").isNull()).count()
    quality.append(("rows_with_unparsed_date", bad_dates))
    if bad_dates:
        print(f"WARNING: {bad_dates:,} rows have a date that did not parse")

    pd.DataFrame(quality, columns=["step", "rows"]).to_csv(
        config.OUTPUTS_DIR / "data_quality.csv", index=False)

    # 8) Small EDA tables for the dashboard -----------------------------------
    # (aggregations are computed in Spark; only the small results go to pandas)
    (df.groupBy("rating").count().orderBy("rating")
       .toPandas().to_csv(config.OUTPUTS_DIR / "eda_rating_distribution.csv", index=False))

    (df.groupBy("condition")
       .agg(F.count("*").alias("reviews"),
            F.countDistinct("drugName").alias("drugs"),
            F.round(F.avg("rating"), 2).alias("avg_rating"))
       .orderBy(F.desc("reviews")).limit(50)
       .toPandas().to_csv(config.OUTPUTS_DIR / "eda_top_conditions.csv", index=False))

    (df.groupBy("year")
       .agg(F.count("*").alias("reviews"), F.round(F.avg("rating"), 2).alias("avg_rating"))
       .orderBy("year")
       .toPandas().to_csv(config.OUTPUTS_DIR / "eda_reviews_per_year.csv", index=False))

    # 9) Print a short summary -------------------------------------------------
    print("\nData quality:")
    for step, rows in quality:
        print(f"  {step:<32} {rows:>10,}")
    print("\nSentiment distribution:")
    df.groupBy("sentiment").count().orderBy("sentiment").show()
    print("Top 10 conditions:")
    df.groupBy("condition").count().orderBy(F.desc("count")).show(10, truncate=False)
    print("Year range:")
    df.agg(F.min("year").alias("min_year"), F.max("year").alias("max_year")).show()
    print("Sample cleaned rows:")
    df.select("drugName", "condition", "rating", "review_date", "review") \
      .show(3, truncate=80)

    df.unpersist()
    spark.stop()
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
