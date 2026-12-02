"""
02_train_models.py
------------------
Step 2 of the pipeline: predict sentiment / rating from review text with Spark MLlib.

Input : data/processed/reviews_clean.parquet   (from step 01)
Output: models/best_sentiment_model/            (full PipelineModel: text -> sentiment)
        models/rating_regression_model/         (full PipelineModel: text -> 1-10 rating)
        outputs/model_metrics.csv               (accuracy, precision, recall, F1 per model)
        outputs/per_class_metrics.csv           (precision / recall / F1 for each class)
        outputs/confusion_matrices.csv          (label x prediction counts per model)
        outputs/regression_metrics.csv          (RMSE / MAE / R2 for the 1-10 rating model)
        outputs/top_words_by_sentiment.csv      (most important words per class, from LR)

Text features (one shared pipeline):
    review_clean -> RegexTokenizer -> StopWordsRemover (keeps negations)
                 -> NGram(2) -> unigrams + bigrams -> CountVectorizer -> IDF

Classifiers compared (3 classes: 0 Negative, 1 Neutral, 2 Positive):
    1. Logistic Regression (multinomial)
    2. Naive Bayes (multinomial)
    3. Linear SVM  (LinearSVC is binary-only in MLlib, so it is wrapped in OneVsRest)

Train/test split: the dataset's own train and test files (column `source`).

Duplicate texts / leakage (found with src/check_leakage.py):
    Drugs.com lists the same review under the brand AND the generic drug name,
    so ~60% of test review texts also appear in train. By default this script
    removes duplicate texts inside each split and drops test reviews whose text
    is in train, so the test score is honest.

Run (from the project root, venv active):
    python src/02_train_models.py                    # de-duplicated (main results, saves models)
    python src/02_train_models.py --keep-duplicates  # original split, for the before/after
                                                     # comparison in the report (no models saved)
"""

import argparse
import json
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (LinearSVC, LogisticRegression,
                                       NaiveBayes, OneVsRest)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import (IDF, CountVectorizer, NGram, RegexTokenizer,
                                SQLTransformer, StopWordsRemover)
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

import config

LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Balanced class weights: rare classes (Neutral) count more during training,
# otherwise the models mostly learn to predict "Positive".
USE_CLASS_WEIGHTS = True

VOCAB_SIZE = 50_000   # max number of distinct unigrams + bigrams kept
MIN_DOC_FREQ = 5      # a term must appear in at least 5 reviews

# Words that flip sentiment. Spark's default English stop-word list contains
# them, so we keep them (removing "not" turns "not good" into "good").
KEEP_WORDS = {
    "no", "not", "nor", "against", "very", "too", "more", "most", "few",
    "don't", "didn't", "doesn't", "isn't", "wasn't", "weren't", "aren't",
    "won't", "wouldn't", "can't", "cannot", "couldn't", "shouldn't",
    "haven't", "hasn't", "hadn't",
}


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------
def build_feature_pipeline() -> Pipeline:
    stop_words = [w for w in StopWordsRemover.loadDefaultStopWords("english")
                  if w not in KEEP_WORDS]
    return Pipeline(stages=[
        # words made of letters and apostrophes, at least 2 characters
        RegexTokenizer(inputCol="review_clean", outputCol="tokens",
                       pattern="[a-z']+", gaps=False, minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="filtered",
                         stopWords=stop_words),
        NGram(n=2, inputCol="filtered", outputCol="bigrams"),
        # one list with unigrams + bigrams ("not", "work", "not work")
        SQLTransformer(statement="SELECT *, concat(filtered, bigrams) AS terms FROM __THIS__"),
        CountVectorizer(inputCol="terms", outputCol="tf",
                        vocabSize=VOCAB_SIZE, minDF=MIN_DOC_FREQ),
        IDF(inputCol="tf", outputCol="features"),
    ])


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def classification_report(pred_df, model_name: str):
    """
    Build accuracy, weighted and macro precision/recall/F1 from the confusion
    matrix. Only the 3x3 count table is brought to pandas.
    """
    cm = (pred_df.groupBy("label", "prediction").count()
                 .toPandas().astype({"label": int, "prediction": int}))
    cm["model"] = model_name

    total = cm["count"].sum()
    correct = cm.loc[cm["label"] == cm["prediction"], "count"].sum()

    per_class = []
    for k, name in LABEL_NAMES.items():
        tp = cm.loc[(cm["label"] == k) & (cm["prediction"] == k), "count"].sum()
        pred_k = cm.loc[cm["prediction"] == k, "count"].sum()
        true_k = cm.loc[cm["label"] == k, "count"].sum()
        precision = tp / pred_k if pred_k else 0.0
        recall = tp / true_k if true_k else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({"model": model_name, "class": name, "support": int(true_k),
                          "precision": precision, "recall": recall, "f1": f1})
    pc = pd.DataFrame(per_class)
    w = pc["support"] / pc["support"].sum()

    summary = {
        "model": model_name,
        "accuracy": correct / total,
        "weighted_precision": (pc["precision"] * w).sum(),
        "weighted_recall": (pc["recall"] * w).sum(),
        "weighted_f1": (pc["f1"] * w).sum(),
        "macro_f1": pc["f1"].mean(),
    }
    return summary, pc, cm


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="use the original split with duplicate texts (leaky)")
    args = parser.parse_args()
    dedup = not args.keep_duplicates
    # output file suffix so the two runs never overwrite each other
    sfx = "" if dedup else "_with_duplicates"
    print(f"Mode: {'DE-DUPLICATED (no leakage)' if dedup else 'ORIGINAL split (with duplicates)'}")

    t_start = time.time()
    spark = config.get_spark("02_train_models")

    df = spark.read.parquet(config.CLEAN_REVIEWS_PATH) \
              .select("review_clean", "rating", "sentiment_label", "source") \
              .withColumnRenamed("sentiment_label", "label")

    train_df = df.filter("source = 'train'")
    test_df = df.filter("source = 'test'")
    n_train0, n_test0 = train_df.count(), test_df.count()
    if dedup:
        # 1. one row per distinct text inside each split
        train_df = train_df.dropDuplicates(["review_clean"])
        test_df = test_df.dropDuplicates(["review_clean"])
        # 2. drop test reviews whose text already appears in train
        test_df = test_df.join(train_df.select("review_clean"), on="review_clean", how="left_anti")
    train_df, test_df = train_df.cache(), test_df.cache()
    n_train, n_test = train_df.count(), test_df.count()
    print(f"Train rows: {n_train0:,} -> {n_train:,}   Test rows: {n_test0:,} -> {n_test:,}")
    pd.DataFrame([{"mode": "dedup" if dedup else "with_duplicates",
                   "train_before": n_train0, "train_after": n_train,
                   "test_before": n_test0, "test_after": n_test}]) \
      .to_csv(config.OUTPUTS_DIR / f"split_sizes{sfx}.csv", index=False)
    df = train_df.unionByName(test_df)

    # class weights = N / (num_classes * class_count), computed on train only
    counts = {r["label"]: r["count"] for r in
              df.filter("source = 'train'").groupBy("label").count().collect()}
    n_total = sum(counts.values())
    weights = {k: n_total / (len(counts) * v) for k, v in counts.items()}
    print("Train class counts :", counts)
    print("Class weights      :", {k: round(v, 3) for k, v in weights.items()})
    weight_expr = F.when(F.col("label") == 0, weights[0]) \
                   .when(F.col("label") == 1, weights[1]) \
                   .otherwise(weights[2])
    df = df.withColumn("class_weight", weight_expr if USE_CLASS_WEIGHTS else F.lit(1.0))

    train_raw = df.filter("source = 'train'")
    test_raw = df.filter("source = 'test'")

    # 1) Fit the shared text-feature pipeline on TRAIN only -----------------
    t0 = time.time()
    feature_model = build_feature_pipeline().fit(train_raw)
    keep = ["label", "rating", "class_weight", "features"]
    train = feature_model.transform(train_raw).select(keep).persist(StorageLevel.MEMORY_AND_DISK)
    test = feature_model.transform(test_raw).select(keep).persist(StorageLevel.MEMORY_AND_DISK)
    print(f"Features ready: train={train.count():,}  test={test.count():,}  "
          f"({time.time() - t0:.0f}s)")
    vocab = feature_model.stages[4].vocabulary
    print(f"Vocabulary size: {len(vocab):,}")

    # Majority-class baseline: always predict the most common class
    majority = max(counts, key=counts.get)
    baseline_acc = test.filter(F.col("label") == majority).count() / test.count()
    print(f"Baseline (always '{LABEL_NAMES[majority]}') accuracy: {baseline_acc:.4f}")

    # 2) Train and evaluate the 3 classifiers --------------------------------
    classifiers = {
        "Logistic Regression": LogisticRegression(
            featuresCol="features", labelCol="label", weightCol="class_weight",
            family="multinomial", maxIter=50, regParam=0.01, elasticNetParam=0.0),
        "Naive Bayes": NaiveBayes(
            featuresCol="features", labelCol="label", weightCol="class_weight",
            modelType="multinomial", smoothing=1.0),
        "Linear SVM (OneVsRest)": OneVsRest(
            classifier=LinearSVC(maxIter=50, regParam=0.01),
            featuresCol="features", labelCol="label", weightCol="class_weight",
            parallelism=1),   # 1 binary model at a time -> lower memory
    }

    summaries, per_class_all, cm_all, fitted = [], [], [], {}
    for name, clf in classifiers.items():
        t0 = time.time()
        print(f"\nTraining {name} ...")
        model = clf.fit(train)
        train_secs = time.time() - t0
        pred = model.transform(test)
        summary, pc, cm = classification_report(pred, name)
        summary["train_seconds"] = round(train_secs, 1)
        summaries.append(summary)
        per_class_all.append(pc)
        cm_all.append(cm)
        fitted[name] = model
        print(f"  accuracy={summary['accuracy']:.4f}  weighted_f1={summary['weighted_f1']:.4f}  "
              f"macro_f1={summary['macro_f1']:.4f}  ({train_secs:.0f}s)")

    summaries.append({"model": "Baseline (majority class)", "accuracy": baseline_acc,
                      "weighted_precision": None, "weighted_recall": None,
                      "weighted_f1": None, "macro_f1": None, "train_seconds": 0})
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(config.OUTPUTS_DIR / f"model_metrics{sfx}.csv", index=False)
    pd.concat(per_class_all).to_csv(config.OUTPUTS_DIR / f"per_class_metrics{sfx}.csv", index=False)
    pd.concat(cm_all).to_csv(config.OUTPUTS_DIR / f"confusion_matrices{sfx}.csv", index=False)

    if not dedup:
        # comparison run only: print results, do not overwrite the saved models
        print("\n=== Classification results (test set, WITH duplicates) ===")
        print(metrics.round(4).to_string(index=False))
        train.unpersist()
        test.unpersist()
        spark.stop()
        print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")
        return

    # 3) Save the best classifier as ONE PipelineModel (text -> prediction) --
    # Best = highest macro F1, because it treats the small Neutral class fairly.
    ranked = metrics.dropna(subset=["macro_f1"]).sort_values("macro_f1", ascending=False)
    best_name = ranked.iloc[0]["model"]
    best_pipeline = PipelineModel(stages=feature_model.stages + [fitted[best_name]])
    best_path = str(config.MODELS_DIR / "best_sentiment_model")
    best_pipeline.write().overwrite().save(best_path)
    with open(config.MODELS_DIR / "best_sentiment_model_info.json", "w") as f:
        json.dump({"model": best_name, "labels": LABEL_NAMES,
                   "macro_f1": float(ranked.iloc[0]["macro_f1"]),
                   "accuracy": float(ranked.iloc[0]["accuracy"])}, f, indent=2)
    print(f"\nBest model: {best_name}  -> saved to {best_path}")

    # 4) Most important words per class (Logistic Regression coefficients) --
    lr_model = fitted["Logistic Regression"]
    coef = lr_model.coefficientMatrix.toArray()   # shape: (3 classes, vocab)
    rows = []
    for k, name in LABEL_NAMES.items():
        for rank, idx in enumerate(coef[k].argsort()[::-1][:30], start=1):
            rows.append({"sentiment": name, "rank": rank, "term": vocab[idx],
                         "weight": float(coef[k][idx])})
    pd.DataFrame(rows).to_csv(config.OUTPUTS_DIR / "top_words_by_sentiment.csv", index=False)

    # 5) Rating regression: predict the exact 1-10 score ---------------------
    t0 = time.time()
    print("\nTraining Linear Regression for the 1-10 rating ...")
    lin = LinearRegression(featuresCol="features", labelCol="rating",
                           maxIter=50, regParam=0.1, elasticNetParam=0.0)
    lin_model = lin.fit(train)
    reg_pred = lin_model.transform(test) \
        .withColumn("prediction", F.least(F.lit(10.0), F.greatest(F.lit(1.0), "prediction")))
    reg_rows = []
    for metric in ("rmse", "mae", "r2"):
        ev = RegressionEvaluator(labelCol="rating", predictionCol="prediction", metricName=metric)
        reg_rows.append({"model": "Linear Regression (TF-IDF)", "metric": metric,
                         "value": ev.evaluate(reg_pred)})
    # baseline: always predict the mean training rating
    mean_rating = train.agg(F.avg("rating")).first()[0]
    base_pred = test.withColumn("prediction", F.lit(float(mean_rating)))
    for metric in ("rmse", "mae"):
        ev = RegressionEvaluator(labelCol="rating", predictionCol="prediction", metricName=metric)
        reg_rows.append({"model": "Baseline (mean rating)", "metric": metric,
                         "value": ev.evaluate(base_pred)})
    reg_metrics = pd.DataFrame(reg_rows)
    reg_metrics.to_csv(config.OUTPUTS_DIR / "regression_metrics.csv", index=False)
    PipelineModel(stages=feature_model.stages + [lin_model]).write().overwrite() \
        .save(str(config.MODELS_DIR / "rating_regression_model"))
    print(f"  done ({time.time() - t0:.0f}s)")

    # 6) Summary -------------------------------------------------------------
    pd.set_option("display.width", 140)
    print("\n=== Classification results (test set) ===")
    print(metrics.round(4).to_string(index=False))
    print("\n=== Per-class results ===")
    print(pd.concat(per_class_all).round(4).to_string(index=False))
    print("\n=== Rating regression (test set) ===")
    print(reg_metrics.round(4).to_string(index=False))

    train.unpersist()
    test.unpersist()
    spark.stop()
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
