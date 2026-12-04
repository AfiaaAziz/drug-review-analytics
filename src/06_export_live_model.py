"""
06_export_live_model.py
-----------------------
Builds the model behind the dashboard's LIVE REVIEW ANALYZER and exports it so
the dashboard can score a typed review instantly, without starting Spark.

Why a binary model? The tuned 3-class model (02b) reaches a macro F1 of only
~0.59, because ratings 5-6 ("Neutral") are mixed reviews that are hard to
separate. Positive-vs-Negative is far more reliable (ROC-AUC ~0.91). Here we:

  1. reuse the TF-IDF feature pipeline saved with the rating model in 02b
     (same vocabulary, same IDF, fitted on the training data only)
  2. split TRAIN 90/10 (fixed seed); train Logistic Regression on the 90%
     Positive/Negative reviews. Its regParam is tuned HERE, for the binary
     task, by ROC-AUC on the 10% validation part. (The 3-class regParam from
     02b is not reused: a run showed it does not transfer - 02b picked a
     strong regParam=10 for 3-class macro F1, which squeezed the binary
     probabilities towards 0.5 and lowered the binary ROC-AUC.)
  3. choose the "Mixed / neutral" probability band on the 10% VALIDATION part
     (all 3 classes): P(positive) inside [low, high] is shown as Mixed / neutral.
     The band with the best macro F1 wins; the test set is not used for this.
  4. report the final numbers once on the TEST set:
       * binary metrics on Positive/Negative test reviews (accuracy, F1, ROC-AUC)
       * 3-class metrics of "binary + band", to compare with the 3-class model
  5. export weights (coefficient x IDF per term) of this model and of the 1-10
     rating regression model, and CHECK on 500 test reviews that the plain-Python
     scorer (src/live_scorer.py) gives the same numbers as Spark

Input : data/processed/reviews_clean.parquet, models/rating_regression_model (02b)
Output: outputs/live_model_weights.csv, outputs/live_model_meta.json,
        outputs/live_model_tuning.csv, outputs/live_model_band_selection.csv,
        outputs/live_model_metrics.csv,
        models/live_sentiment_model/  (the Spark PipelineModel, for completeness)
"""

import json
import time

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import IDFModel, NGram, RegexTokenizer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

import config
from live_scorer import LiveModel
from ml_common import (BINARY_LABEL_NAMES, LABEL_NAMES, add_class_weights,
                       classification_report, get_vocabulary, load_split)

REG_PARAMS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]   # L2; tuned by validation ROC-AUC
HALF_WIDTHS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
BANDS = [(round(0.5 - w, 3), round(0.5 + w, 3)) for w in HALF_WIDTHS]
VALIDATION_FRACTION = 0.10
CHECK_REVIEWS = 500


def band_predictions(pred_df, low, high):
    """3-class prediction from P(positive): < low Negative, > high Positive, else Neutral."""
    p = vector_to_array("probability")[1]
    return pred_df.withColumn("prediction",
                              F.when(p < low, 0.0).when(p > high, 2.0).otherwise(1.0))


def main():
    t_start = time.time()
    spark = config.get_spark("06_export_live_model")

    # 1) Feature pipeline + rating model from 02b ------------------------------
    reg_pipeline = PipelineModel.load(str(config.MODELS_DIR / "rating_regression_model"))
    feature_model = PipelineModel(stages=reg_pipeline.stages[:-1])
    lin_model = reg_pipeline.stages[-1]
    stages = feature_model.stages
    tokenizer = next(s for s in stages if isinstance(s, RegexTokenizer))
    remover = next(s for s in stages if isinstance(s, StopWordsRemover))
    idf = next(s for s in stages if isinstance(s, IDFModel)).idf.toArray()
    vocab = get_vocabulary(feature_model)
    use_bigrams = any(isinstance(s, NGram) for s in stages)
    print(f"Feature pipeline: vocab {len(vocab):,}, bigrams={use_bigrams}, "
          f"token pattern {tokenizer.getPattern()!r}, min length {tokenizer.getMinTokenLength()}")

    # 2) Data: train split 90/10, test untouched ---------------------------------
    train_raw, test_raw, sizes = load_split(spark, dedup=True)
    fit_raw, val_raw = train_raw.randomSplit([1 - VALIDATION_FRACTION, VALIDATION_FRACTION],
                                             seed=config.RANDOM_SEED)
    keep = ["review_clean", "rating", "label", "is_positive", "features"]
    fit = feature_model.transform(fit_raw).select(keep)
    val = feature_model.transform(val_raw).select(keep).cache()
    test = feature_model.transform(test_raw).select(keep).cache()

    def binary(df):
        return df.filter("label != 1").drop("label").withColumnRenamed("is_positive", "label")

    bin_fit, _, counts, weights = add_class_weights(binary(fit), binary(fit))
    bin_fit = bin_fit.cache()
    print(f"Binary training rows: {bin_fit.count():,}  class counts {counts}  "
          f"weights { {k: round(v, 3) for k, v in weights.items()} }")

    # Tune regParam for the BINARY task on the validation part (Pos/Neg reviews only)
    bin_val = binary(val).cache()
    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                             metricName="areaUnderROC")
    tune_rows, models = [], {}
    print("\n=== Binary LR: regParam tuned on validation (ROC-AUC) ===")
    for reg in REG_PARAMS:
        t0 = time.time()
        m = LogisticRegression(featuresCol="features", labelCol="label", weightCol="class_weight",
                               maxIter=50, regParam=reg, elasticNetParam=0.0).fit(bin_fit)
        auc = auc_eval.evaluate(m.transform(bin_val))
        models[reg] = m
        tune_rows.append({"regParam": reg, "val_roc_auc": auc})
        print(f"  regParam={reg:<6} val_roc_auc={auc:.4f}  ({time.time() - t0:.0f}s)")
    tuning = pd.DataFrame(tune_rows)
    tuning.to_csv(config.OUTPUTS_DIR / "live_model_tuning.csv", index=False)
    best_reg = float(tuning.sort_values("val_roc_auc").iloc[-1]["regParam"])
    params = {"regParam": best_reg, "elasticNetParam": 0.0}
    lr_model = models[best_reg]
    if best_reg in (REG_PARAMS[0], REG_PARAMS[-1]):
        print("  NOTE: best regParam is on the edge of the grid.")
    nonzero = int((lr_model.coefficients.toArray() != 0).sum())
    print(f"Chosen regParam={best_reg}; non-zero weights: {nonzero:,} of {len(vocab):,}")

    # 3) Choose the mixed band on VALIDATION ------------------------------------
    val_pred = lr_model.transform(val).cache()
    band_rows = []
    for low, high in BANDS:
        s, _, _ = classification_report(band_predictions(val_pred, low, high), f"band {low}-{high}")
        band_rows.append({"band_low": low, "band_high": high, "val_accuracy": s["accuracy"],
                          "val_macro_f1": s["macro_f1"], "val_weighted_f1": s["weighted_f1"]})
    bands = pd.DataFrame(band_rows)
    bands.to_csv(config.OUTPUTS_DIR / "live_model_band_selection.csv", index=False)
    best = bands.sort_values("val_macro_f1").iloc[-1]
    low, high = float(best["band_low"]), float(best["band_high"])
    print("\n=== Mixed / neutral band, chosen on validation (3 classes) ===")
    print(bands.round(4).to_string(index=False))
    print(f"Chosen band: P(positive) in [{low}, {high}] -> Mixed / neutral")

    # 4) Final evaluation on TEST --------------------------------------------------
    test_pred = lr_model.transform(test).cache()
    bin_test_pred = test_pred.filter("label != 1").drop("label") \
                             .withColumnRenamed("is_positive", "label")
    bin_summary, bin_pc, _ = classification_report(bin_test_pred, "Live model: binary (Pos vs Neg)",
                                                   BINARY_LABEL_NAMES)
    bin_summary["roc_auc"] = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(bin_test_pred)
    three_summary, three_pc, three_cm = classification_report(
        band_predictions(test_pred, low, high), f"Live model: binary + band [{low}, {high}]")
    metrics = pd.DataFrame([bin_summary, three_summary])
    metrics.to_csv(config.OUTPUTS_DIR / "live_model_metrics.csv", index=False)
    print("\n=== TEST set ===")
    print(metrics.round(4).to_string(index=False))
    print(three_pc.round(4).to_string(index=False))

    # 5) Export weights + meta -------------------------------------------------
    sent_w = lr_model.coefficients.toArray() * idf
    rate_w = lin_model.coefficients.toArray() * idf
    weights_df = pd.DataFrame({"term": vocab, "sentiment_weight": sent_w, "rating_weight": rate_w})
    weights_df = weights_df[(weights_df.sentiment_weight != 0) | (weights_df.rating_weight != 0)]
    weights_df.to_csv(config.OUTPUTS_DIR / "live_model_weights.csv", index=False, float_format="%.8g")
    meta = {
        "description": "Binary sentiment LR + 1-10 rating regression on TF-IDF features; "
                       "weights = coefficient x IDF. Scored by src/live_scorer.py.",
        "token_pattern": tokenizer.getPattern(),
        "min_token_length": tokenizer.getMinTokenLength(),
        "stop_words": remover.getStopWords(),
        "use_bigrams": use_bigrams,
        "sentiment_intercept": float(lr_model.intercept),
        "rating_intercept": float(lin_model.intercept),
        "mixed_band": [low, high],
        "lr_params": params,
        "trained_on": "90% of the de-duplicated train split (Positive/Negative reviews)",
        "test_binary_accuracy": bin_summary["accuracy"],
        "test_binary_roc_auc": bin_summary["roc_auc"],
        "test_3class_accuracy": three_summary["accuracy"],
        "test_3class_macro_f1": three_summary["macro_f1"],
    }
    meta_path = config.OUTPUTS_DIR / "live_model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    PipelineModel(stages=stages + [lr_model]).write().overwrite() \
        .save(str(config.MODELS_DIR / "live_sentiment_model"))
    print(f"\nExported {len(weights_df):,} term weights -> live_model_weights.csv")

    # 6) Check: plain-Python scorer == Spark ------------------------------------
    sample = (lin_model.transform(test_pred.drop("prediction"))
              .select("review_clean",
                      vector_to_array("probability")[1].alias("spark_p"),
                      F.col("prediction").alias("spark_rating"))
              .orderBy(F.rand(config.RANDOM_SEED)).limit(CHECK_REVIEWS).toPandas())
    scorer = LiveModel(config.OUTPUTS_DIR / "live_model_weights.csv", meta_path)
    scored = [scorer.predict(t, already_clean=True) for t in sample["review_clean"]]
    diff_p = (sample["spark_p"] - [s["p_positive"] for s in scored]).abs().max()
    diff_r = (sample["spark_rating"] - [s["rating_raw"] for s in scored]).abs().max()
    print(f"\nPython scorer vs Spark on {len(sample)} test reviews: "
          f"max |diff| probability = {diff_p:.2e}, rating = {diff_r:.2e}")
    if diff_p > 1e-4 or diff_r > 1e-3:
        raise SystemExit("ERROR: the plain-Python scorer does not match Spark - do not use it.")
    print("OK: the dashboard scorer reproduces the Spark models.")

    spark.stop()
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
