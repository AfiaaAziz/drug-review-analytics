"""
02b_tune_models.py
------------------
Step 2b: improve the baseline models from step 2 with hyper-parameter tuning,
then save the FINAL models used by the dashboard.

Why: after removing the duplicate-text leakage, the baseline models scored
~73% accuracy on unseen reviews while they had memorised the training text
(an overfitting signal). Regularisation and feature size were never tuned.

What it does (all on the de-duplicated split; the TEST set is only used at the end):
  A. Feature experiment   - vocabulary size and unigrams vs. unigrams+bigrams,
                            compared on a validation split (80/20 of train).
  B. Hyper-parameter search with Spark's TrainValidationSplit and a custom
     macro-F1 evaluator:
        Logistic Regression : regParam x elasticNetParam
        Linear SVM (OvR)    : regParam
        Naive Bayes         : smoothing
  C. Final test-set evaluation of the 3 tuned models; the best one (by
     VALIDATION macro F1) is saved as models/best_sentiment_model.
  D. Binary experiment    - Positive (7-10) vs Negative (1-4), Neutral removed.
  E. Error analysis       - examples of wrong predictions for the report.
  F. Rating regression    - tuned LinearRegression for the 1-10 score.

Outputs (outputs/):
  tuning_feature_experiment.csv, tuning_grid_results.csv,
  final_model_metrics.csv, final_per_class_metrics.csv, final_confusion_matrices.csv,
  binary_metrics.csv, error_examples.csv, final_regression_metrics.csv,
  top_words_by_sentiment.csv
Models (models/): best_sentiment_model/, best_sentiment_model_info.json,
                  rating_regression_model/

Run (from the project root, venv active):   python src/02b_tune_models.py
Expected time on the project VM: roughly 20-35 minutes.
"""

import json
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import PipelineModel
from pyspark.ml.classification import (LinearSVC, LogisticRegression,
                                       NaiveBayes, OneVsRest)
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   RegressionEvaluator)
from pyspark.ml.regression import LinearRegression
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import Window
from pyspark.sql import functions as F

import config
from ml_common import (BINARY_LABEL_NAMES, LABEL_NAMES, MacroF1Evaluator,
                       add_class_weights, build_feature_pipeline,
                       classification_report, get_vocabulary, load_split)

SEED = config.RANDOM_SEED

# A. feature configurations to compare
FEATURE_CONFIGS = [
    {"name": "unigrams, 50k vocab",           "vocab_size": 50_000,  "use_bigrams": False},
    {"name": "uni+bigrams, 20k vocab",        "vocab_size": 20_000,  "use_bigrams": True},
    {"name": "uni+bigrams, 50k vocab",        "vocab_size": 50_000,  "use_bigrams": True},
    {"name": "uni+bigrams, 100k vocab",       "vocab_size": 100_000, "use_bigrams": True},
]


def params_to_str(param_map):
    """{Param: value} -> 'regParam=0.1, elasticNetParam=0.0' (readable for CSV)."""
    return ", ".join(f"{p.name}={v}" for p, v in param_map.items())


def run_tvs(name, estimator, grid, train, evaluator):
    """Run TrainValidationSplit and return (fitted TVS model, rows of results)."""
    t0 = time.time()
    tvs = TrainValidationSplit(estimator=estimator, estimatorParamMaps=grid,
                               evaluator=evaluator, trainRatio=0.8,
                               parallelism=1, seed=SEED)
    model = tvs.fit(train)
    rows = [{"model": name, "params": params_to_str(pm), "val_macro_f1": m}
            for pm, m in zip(grid, model.validationMetrics)]
    best_i = max(range(len(rows)), key=lambda i: rows[i]["val_macro_f1"])
    print(f"  {name}: best {rows[best_i]['params']}  "
          f"val_macro_f1={rows[best_i]['val_macro_f1']:.4f}  ({time.time() - t0:.0f}s)")
    return model, rows, rows[best_i]


def main():
    t_start = time.time()
    spark = config.get_spark("02b_tune_models")
    pd.set_option("display.width", 160)

    train_raw, test_raw, sizes = load_split(spark, dedup=True)
    train_raw, test_raw, counts, weights = add_class_weights(train_raw, test_raw)
    print(f"Train={sizes['train_after']:,}  Test={sizes['test_after']:,}  weights="
          f"{ {k: round(v, 3) for k, v in weights.items()} }")

    # ------------------------------------------------------------------
    # A. Feature experiment (validation split of TRAIN, test untouched)
    # ------------------------------------------------------------------
    print("\n[A] Feature experiment")
    fit_part, val_part = train_raw.randomSplit([0.8, 0.2], seed=SEED)
    fit_part, val_part = fit_part.cache(), val_part.cache()
    ref_lr = LogisticRegression(featuresCol="features", labelCol="label",
                                weightCol="class_weight", family="multinomial",
                                maxIter=50, regParam=0.01)
    feat_rows = []
    for cfg in FEATURE_CONFIGS:
        t0 = time.time()
        fm = build_feature_pipeline(vocab_size=cfg["vocab_size"],
                                    use_bigrams=cfg["use_bigrams"]).fit(fit_part)
        tr = fm.transform(fit_part).select("label", "class_weight", "features").cache()
        model = ref_lr.fit(tr)
        val_pred = model.transform(fm.transform(val_part))
        summary, _, _ = classification_report(val_pred, cfg["name"])
        tr.unpersist()
        feat_rows.append({**cfg, "val_accuracy": summary["accuracy"],
                          "val_macro_f1": summary["macro_f1"],
                          "seconds": round(time.time() - t0, 1)})
        print(f"  {cfg['name']:<26} val_acc={summary['accuracy']:.4f}  "
              f"val_macro_f1={summary['macro_f1']:.4f}  ({time.time() - t0:.0f}s)")
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(config.OUTPUTS_DIR / "tuning_feature_experiment.csv", index=False)
    best_cfg = feat_df.sort_values("val_macro_f1", ascending=False).iloc[0].to_dict()
    print(f"  -> chosen features: {best_cfg['name']}")
    fit_part.unpersist()
    val_part.unpersist()

    # Fit the chosen feature pipeline on the FULL train set
    feature_model = build_feature_pipeline(vocab_size=int(best_cfg["vocab_size"]),
                                           use_bigrams=bool(best_cfg["use_bigrams"])).fit(train_raw)
    vocab = get_vocabulary(feature_model)
    cols = ["review_clean", "label", "rating", "is_positive", "class_weight", "features"]
    train = feature_model.transform(train_raw).select(cols).persist(StorageLevel.MEMORY_AND_DISK)
    test = feature_model.transform(test_raw).select(cols).persist(StorageLevel.MEMORY_AND_DISK)
    print(f"  features ready: train={train.count():,} test={test.count():,} vocab={len(vocab):,}")

    # ------------------------------------------------------------------
    # B. Hyper-parameter search (TrainValidationSplit, macro-F1)
    # ------------------------------------------------------------------
    print("\n[B] Hyper-parameter search (TrainValidationSplit, 80/20 of train)")
    evaluator = MacroF1Evaluator()
    # Grids were widened after a run where the best value was the largest one tried
    # (LR 0.3, NB 3.0, regression 1.0): a best value on the edge of the grid means
    # the true optimum may lie outside it. Check the results stay inside the grid.

    lr = LogisticRegression(featuresCol="features", labelCol="label",
                            weightCol="class_weight", family="multinomial", maxIter=50)
    lr_grid = (ParamGridBuilder()
               .addGrid(lr.regParam, [0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
               .addGrid(lr.elasticNetParam, [0.0, 0.5])
               .build())

    svc = LinearSVC(maxIter=50)
    ovr = OneVsRest(classifier=svc, featuresCol="features", labelCol="label",
                    weightCol="class_weight", parallelism=1)
    svm_grid = ParamGridBuilder().addGrid(svc.regParam, [0.01, 0.1, 0.3, 1.0, 3.0]).build()

    nb = NaiveBayes(featuresCol="features", labelCol="label",
                    weightCol="class_weight", modelType="multinomial")
    nb_grid = ParamGridBuilder().addGrid(nb.smoothing, [1.0, 3.0, 10.0, 30.0, 100.0]).build()

    searches = {
        "Logistic Regression": (lr, lr_grid),
        "Linear SVM (OneVsRest)": (ovr, svm_grid),
        "Naive Bayes": (nb, nb_grid),
    }
    grid_rows, best_val, tuned = [], {}, {}
    for name, (est, grid) in searches.items():
        tvs_model, rows, best_row = run_tvs(name, est, grid, train, evaluator)
        grid_rows += rows
        best_val[name] = best_row
        tuned[name] = tvs_model.bestModel   # refit on the full train set by TVS
    pd.DataFrame(grid_rows).to_csv(config.OUTPUTS_DIR / "tuning_grid_results.csv", index=False)

    # ------------------------------------------------------------------
    # C. Final test-set evaluation of the tuned models
    # ------------------------------------------------------------------
    print("\n[C] Test-set evaluation of tuned models")
    summaries, per_class_all, cm_all = [], [], []
    for name, model in tuned.items():
        summary, pc, cm = classification_report(model.transform(test), name + " (tuned)")
        summary["best_params"] = best_val[name]["params"]
        summary["val_macro_f1"] = best_val[name]["val_macro_f1"]
        summaries.append(summary)
        per_class_all.append(pc)
        cm_all.append(cm)
    majority = max(counts, key=counts.get)
    n_test = test.count()
    summaries.append({"model": "Baseline (majority class)",
                      "accuracy": test.filter(F.col("label") == majority).count() / n_test})
    final_metrics = pd.DataFrame(summaries)
    final_metrics.to_csv(config.OUTPUTS_DIR / "final_model_metrics.csv", index=False)
    pd.concat(per_class_all).to_csv(config.OUTPUTS_DIR / "final_per_class_metrics.csv", index=False)
    pd.concat(cm_all).to_csv(config.OUTPUTS_DIR / "final_confusion_matrices.csv", index=False)

    # Choose the final model by VALIDATION macro F1 (not by test score)
    best_name = max(best_val, key=lambda n: best_val[n]["val_macro_f1"])
    best_model = tuned[best_name]
    best_test = next(s for s in summaries if s["model"] == best_name + " (tuned)")
    PipelineModel(stages=feature_model.stages + [best_model]).write().overwrite() \
        .save(str(config.MODELS_DIR / "best_sentiment_model"))
    with open(config.MODELS_DIR / "best_sentiment_model_info.json", "w") as f:
        json.dump({"model": best_name, "source": "02b_tune_models (tuned)",
                   "params": best_val[best_name]["params"],
                   "features": best_cfg["name"], "labels": LABEL_NAMES,
                   "val_macro_f1": float(best_val[best_name]["val_macro_f1"]),
                   "test_macro_f1": float(best_test["macro_f1"]),
                   "test_accuracy": float(best_test["accuracy"])}, f, indent=2)
    print(f"  final model: {best_name} ({best_val[best_name]['params']}) -> saved")

    # Top words per class from the tuned Logistic Regression
    coef = tuned["Logistic Regression"].coefficientMatrix.toArray()
    rows = []
    for k, cname in LABEL_NAMES.items():
        for rank, idx in enumerate(coef[k].argsort()[::-1][:30], start=1):
            rows.append({"sentiment": cname, "rank": rank, "term": vocab[idx],
                         "weight": float(coef[k][idx])})
    pd.DataFrame(rows).to_csv(config.OUTPUTS_DIR / "top_words_by_sentiment.csv", index=False)

    # ------------------------------------------------------------------
    # D. Binary experiment: Positive vs Negative (Neutral removed)
    # ------------------------------------------------------------------
    print("\n[D] Binary experiment (Positive vs Negative)")
    bin_train = train.filter("label != 1").drop("class_weight", "label") \
                     .withColumnRenamed("is_positive", "label")
    bin_test = test.filter("label != 1").drop("class_weight", "label") \
                   .withColumnRenamed("is_positive", "label")
    bin_train, bin_test, _, _ = add_class_weights(bin_train, bin_test)
    best_lr = tuned["Logistic Regression"]
    bin_model = LogisticRegression(featuresCol="features", labelCol="label",
                                   weightCol="class_weight", maxIter=50,
                                   regParam=best_lr.getRegParam(),
                                   elasticNetParam=best_lr.getElasticNetParam()).fit(bin_train)
    bin_pred = bin_model.transform(bin_test)
    bin_summary, bin_pc, _ = classification_report(bin_pred, "LR binary (Pos vs Neg)",
                                                   BINARY_LABEL_NAMES)
    bin_summary["roc_auc"] = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(bin_pred)
    pd.DataFrame([bin_summary]).to_csv(config.OUTPUTS_DIR / "binary_metrics.csv", index=False)
    print(f"  accuracy={bin_summary['accuracy']:.4f}  macro_f1={bin_summary['macro_f1']:.4f}  "
          f"roc_auc={bin_summary['roc_auc']:.4f}")

    # ------------------------------------------------------------------
    # E. Error analysis: up to 40 wrong predictions per (true, predicted) pair
    # ------------------------------------------------------------------
    print("\n[E] Error analysis examples")
    label_map = F.create_map(*[x for k, v in LABEL_NAMES.items() for x in (F.lit(float(k)), F.lit(v))])
    errors = (best_model.transform(test)
              .filter(F.col("label") != F.col("prediction"))
              .withColumn("true_sentiment", label_map[F.col("label").cast("double")])
              .withColumn("predicted_sentiment", label_map[F.col("prediction")])
              .withColumn("rn", F.row_number().over(
                  Window.partitionBy("label", "prediction").orderBy(F.rand(SEED))))
              .filter("rn <= 40")
              .select("true_sentiment", "predicted_sentiment", "rating",
                      F.substring("review_clean", 1, 400).alias("review"))
              .toPandas())
    errors.to_csv(config.OUTPUTS_DIR / "error_examples.csv", index=False)
    print(f"  saved {len(errors)} examples")

    # ------------------------------------------------------------------
    # F. Rating regression (1-10), tuned regParam
    # ------------------------------------------------------------------
    print("\n[F] Rating regression tuning")
    lin = LinearRegression(featuresCol="features", labelCol="rating", maxIter=50,
                           elasticNetParam=0.0)
    lin_grid = ParamGridBuilder().addGrid(lin.regParam, [0.1, 0.3, 1.0, 3.0, 10.0]).build()
    rmse_eval = RegressionEvaluator(labelCol="rating", predictionCol="prediction", metricName="rmse")
    lin_tvs = TrainValidationSplit(estimator=lin, estimatorParamMaps=lin_grid,
                                   evaluator=rmse_eval, trainRatio=0.8,
                                   parallelism=1, seed=SEED).fit(train)
    lin_best = lin_tvs.bestModel
    for pm, m in zip(lin_grid, lin_tvs.validationMetrics):
        print(f"  {params_to_str(pm)}  val_rmse={m:.4f}")
    reg_pred = lin_best.transform(test) \
        .withColumn("prediction", F.least(F.lit(10.0), F.greatest(F.lit(1.0), "prediction")))
    reg_rows = [{"model": f"Linear Regression (regParam={lin_best.getRegParam()})",
                 "metric": m,
                 "value": RegressionEvaluator(labelCol="rating", predictionCol="prediction",
                                              metricName=m).evaluate(reg_pred)}
                for m in ("rmse", "mae", "r2")]
    mean_rating = train.agg(F.avg("rating")).first()[0]
    base_pred = test.withColumn("prediction", F.lit(float(mean_rating)))
    reg_rows += [{"model": "Baseline (mean rating)", "metric": m,
                  "value": RegressionEvaluator(labelCol="rating", predictionCol="prediction",
                                               metricName=m).evaluate(base_pred)}
                 for m in ("rmse", "mae")]
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(config.OUTPUTS_DIR / "final_regression_metrics.csv", index=False)
    PipelineModel(stages=feature_model.stages + [lin_best]).write().overwrite() \
        .save(str(config.MODELS_DIR / "rating_regression_model"))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n=== [A] Feature experiment (validation) ===")
    print(feat_df[["name", "val_accuracy", "val_macro_f1", "seconds"]].round(4).to_string(index=False))
    print("\n=== [B] Best hyper-parameters (validation macro F1) ===")
    for n, r in best_val.items():
        print(f"  {n:<24} {r['params']:<40} {r['val_macro_f1']:.4f}")
    print("\n=== [C] Tuned models on TEST set ===")
    print(final_metrics[["model", "accuracy", "weighted_f1", "macro_f1"]].round(4).to_string(index=False))
    print("\n=== [C] Per-class (tuned, TEST) ===")
    print(pd.concat(per_class_all).round(4).to_string(index=False))
    print("\n=== [D] Binary Pos vs Neg (TEST) ===")
    print(bin_pc.round(4).to_string(index=False))
    print(f"  ROC-AUC = {bin_summary['roc_auc']:.4f}")
    print("\n=== [F] Rating regression (TEST) ===")
    print(reg_df.round(4).to_string(index=False))
    print(f"\nFinal saved model: {best_name}")

    spark.stop()
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
