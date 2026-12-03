"""
02_train_models.py
------------------
Step 2 of the pipeline: BASELINE comparison of 3 classifiers with Spark MLlib
(default-style hyper-parameters). Tuning happens in 02b_tune_models.py.

Input : data/processed/reviews_clean.parquet   (from step 01)
Output: outputs/model_metrics{sfx}.csv          (accuracy, precision, recall, F1 per model)
        outputs/per_class_metrics{sfx}.csv      (precision / recall / F1 for each class)
        outputs/confusion_matrices{sfx}.csv     (label x prediction counts per model)
        outputs/split_sizes{sfx}.csv            (train/test rows before and after de-duplication)
        outputs/regression_metrics.csv          (RMSE / MAE / R2 for the 1-10 rating model)
        outputs/top_words_by_sentiment.csv      (most important words per class, from LR)
        models/best_sentiment_model/            (baseline best; replaced by 02b)
        models/rating_regression_model/         (baseline; replaced by 02b)

Text features (shared, see ml_common.py):
    review_clean -> RegexTokenizer -> StopWordsRemover (keeps negations)
                 -> NGram(2) -> unigrams + bigrams -> CountVectorizer -> IDF

Classifiers compared (3 classes: 0 Negative, 1 Neutral, 2 Positive):
    1. Logistic Regression (multinomial)
    2. Naive Bayes (multinomial)
    3. Linear SVM  (LinearSVC is binary-only in MLlib, so it is wrapped in OneVsRest)

Duplicate texts / leakage (found with src/check_leakage.py):
    Drugs.com lists the same review under the brand AND the generic drug name,
    so ~60% of test review texts also appear in train. By default the split is
    de-duplicated so the test score is honest.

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
from pyspark.ml import PipelineModel
from pyspark.ml.classification import (LinearSVC, LogisticRegression,
                                       NaiveBayes, OneVsRest)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

import config
from ml_common import (LABEL_NAMES, add_class_weights, build_feature_pipeline,
                       classification_report, get_vocabulary, load_split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="use the original split with duplicate texts (leaky)")
    args = parser.parse_args()
    dedup = not args.keep_duplicates
    sfx = "" if dedup else "_with_duplicates"   # keeps the two runs' files apart
    print(f"Mode: {'DE-DUPLICATED (no leakage)' if dedup else 'ORIGINAL split (with duplicates)'}")

    t_start = time.time()
    spark = config.get_spark("02_train_models")

    # 0) Split + class weights -------------------------------------------------
    train_raw, test_raw, sizes = load_split(spark, dedup=dedup)
    print(f"Train rows: {sizes['train_before']:,} -> {sizes['train_after']:,}   "
          f"Test rows: {sizes['test_before']:,} -> {sizes['test_after']:,}")
    pd.DataFrame([sizes]).to_csv(config.OUTPUTS_DIR / f"split_sizes{sfx}.csv", index=False)

    train_raw, test_raw, counts, weights = add_class_weights(train_raw, test_raw)
    print("Train class counts :", counts)
    print("Class weights      :", {k: round(v, 3) for k, v in weights.items()})

    # 1) Fit the shared text-feature pipeline on TRAIN only -----------------
    t0 = time.time()
    feature_model = build_feature_pipeline().fit(train_raw)
    keep = ["label", "rating", "class_weight", "features"]
    train = feature_model.transform(train_raw).select(keep).persist(StorageLevel.MEMORY_AND_DISK)
    test = feature_model.transform(test_raw).select(keep).persist(StorageLevel.MEMORY_AND_DISK)
    n_test = test.count()
    print(f"Features ready: train={train.count():,}  test={n_test:,}  ({time.time() - t0:.0f}s)")
    vocab = get_vocabulary(feature_model)
    print(f"Vocabulary size: {len(vocab):,}")

    # Majority-class baseline: always predict the most common class
    majority = max(counts, key=counts.get)
    baseline_acc = test.filter(F.col("label") == majority).count() / n_test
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
        summary, pc, cm = classification_report(model.transform(test), name)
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

    pd.set_option("display.width", 140)
    if not dedup:
        # comparison run only: print results, do not overwrite the saved models
        print("\n=== Classification results (test set, WITH duplicates) ===")
        print(metrics.round(4).to_string(index=False))
        spark.stop()
        print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")
        return

    # 3) Save the best classifier as ONE PipelineModel (text -> prediction) --
    # Best = highest macro F1, because it treats the small Neutral class fairly.
    ranked = metrics.dropna(subset=["macro_f1"]).sort_values("macro_f1", ascending=False)
    best_name = ranked.iloc[0]["model"]
    best_path = str(config.MODELS_DIR / "best_sentiment_model")
    PipelineModel(stages=feature_model.stages + [fitted[best_name]]) \
        .write().overwrite().save(best_path)
    with open(config.MODELS_DIR / "best_sentiment_model_info.json", "w") as f:
        json.dump({"model": best_name, "source": "02_train_models (baseline)",
                   "labels": LABEL_NAMES,
                   "macro_f1": float(ranked.iloc[0]["macro_f1"]),
                   "accuracy": float(ranked.iloc[0]["accuracy"])}, f, indent=2)
    print(f"\nBest baseline model: {best_name}  -> saved to {best_path}")

    # 4) Most important words per class (Logistic Regression coefficients) --
    coef = fitted["Logistic Regression"].coefficientMatrix.toArray()   # (3, vocab)
    rows = []
    for k, name in LABEL_NAMES.items():
        for rank, idx in enumerate(coef[k].argsort()[::-1][:30], start=1):
            rows.append({"sentiment": name, "rank": rank, "term": vocab[idx],
                         "weight": float(coef[k][idx])})
    pd.DataFrame(rows).to_csv(config.OUTPUTS_DIR / "top_words_by_sentiment.csv", index=False)

    # 5) Rating regression: predict the exact 1-10 score ---------------------
    t0 = time.time()
    print("\nTraining Linear Regression for the 1-10 rating ...")
    lin_model = LinearRegression(featuresCol="features", labelCol="rating",
                                 maxIter=50, regParam=0.1, elasticNetParam=0.0).fit(train)
    reg_pred = lin_model.transform(test) \
        .withColumn("prediction", F.least(F.lit(10.0), F.greatest(F.lit(1.0), "prediction")))
    reg_rows = []
    for metric in ("rmse", "mae", "r2"):
        ev = RegressionEvaluator(labelCol="rating", predictionCol="prediction", metricName=metric)
        reg_rows.append({"model": "Linear Regression (TF-IDF)", "metric": metric,
                         "value": ev.evaluate(reg_pred)})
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
    print("\n=== Classification results (test set) ===")
    print(metrics.round(4).to_string(index=False))
    print("\n=== Per-class results ===")
    print(pd.concat(per_class_all).round(4).to_string(index=False))
    print("\n=== Rating regression (test set) ===")
    print(reg_metrics.round(4).to_string(index=False))

    spark.stop()
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
