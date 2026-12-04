"""
ml_common.py
------------
Code shared by 02_train_models.py (baseline comparison) and
02b_tune_models.py (hyper-parameter tuning), so both use exactly the same
train/test split, text features and metrics.
"""

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import Evaluator
from pyspark.ml.feature import (IDF, CountVectorizer, CountVectorizerModel,
                                NGram, RegexTokenizer, SQLTransformer,
                                StopWordsRemover)
from pyspark.sql import functions as F

import config

LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
BINARY_LABEL_NAMES = {0: "Negative", 1: "Positive"}

# Words that flip sentiment. Spark's default English stop-word list contains
# them, so we keep them (removing "not" turns "not good" into "good").
KEEP_WORDS = {
    "no", "not", "nor", "against", "very", "too", "more", "most", "few",
    "don't", "didn't", "doesn't", "isn't", "wasn't", "weren't", "aren't",
    "won't", "wouldn't", "can't", "cannot", "couldn't", "shouldn't",
    "haven't", "hasn't", "hadn't",
}


# ---------------------------------------------------------------------------
# Data split
# ---------------------------------------------------------------------------
def load_split(spark, dedup: bool = True):
    """
    Return (train_df, test_df, sizes) using the dataset's own train/test files.

    dedup=True removes the leakage found by check_leakage.py:
      1. keep one row per distinct review text inside each split
      2. drop test reviews whose text also appears in train
    (Drugs.com lists the same review under the brand AND the generic name.)
    """
    df = (spark.read.parquet(config.CLEAN_REVIEWS_PATH)
          .select("uniqueID", "review_clean", "rating", "sentiment_label", "is_positive", "source")
          .withColumnRenamed("sentiment_label", "label"))
    train_df = df.filter("source = 'train'")
    test_df = df.filter("source = 'test'")
    n_train0, n_test0 = train_df.count(), test_df.count()

    if dedup:
        train_df = config.dedup(train_df, ["review_clean"])
        test_df = config.dedup(test_df, ["review_clean"])
        test_df = test_df.join(train_df.select("review_clean"), on="review_clean", how="left_anti")

    # fixed partitions + order, so seeded splits / tuning give the same result every run
    order = ("review_clean", "rating", "source")
    train_df = config.stable_order(train_df, *order).cache()
    test_df = config.stable_order(test_df, *order).cache()
    sizes = {"mode": "dedup" if dedup else "with_duplicates",
             "train_before": n_train0, "train_after": train_df.count(),
             "test_before": n_test0, "test_after": test_df.count()}
    return train_df, test_df, sizes


def add_class_weights(train_df, test_df, label_col: str = "label"):
    """
    Balanced weights = N / (num_classes * class_count), computed on TRAIN only.
    Rare classes (Neutral) count more, so the model does not just predict Positive.
    """
    counts = {r[label_col]: r["count"] for r in train_df.groupBy(label_col).count().collect()}
    n = sum(counts.values())
    weights = {k: n / (len(counts) * v) for k, v in counts.items()}
    expr = None
    for k, w in weights.items():
        expr = F.when(F.col(label_col) == k, w) if expr is None else expr.when(F.col(label_col) == k, w)
    expr = expr.otherwise(1.0)
    return (train_df.withColumn("class_weight", expr),
            test_df.withColumn("class_weight", expr),
            counts, weights)


# ---------------------------------------------------------------------------
# Text features
# ---------------------------------------------------------------------------
def build_feature_pipeline(vocab_size: int = 50_000, min_df: int = 5,
                           use_bigrams: bool = True) -> Pipeline:
    """
    review_clean -> RegexTokenizer -> StopWordsRemover (keeps negations)
                 -> [NGram(2) + concat]  -> CountVectorizer -> IDF -> features
    Must be called after the SparkSession exists (loads the stop-word list).
    """
    stop_words = [w for w in StopWordsRemover.loadDefaultStopWords("english")
                  if w not in KEEP_WORDS]
    stages = [
        RegexTokenizer(inputCol="review_clean", outputCol="tokens",
                       pattern="[a-z']+", gaps=False, minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="filtered", stopWords=stop_words),
    ]
    if use_bigrams:
        stages += [
            NGram(n=2, inputCol="filtered", outputCol="bigrams"),
            SQLTransformer(statement="SELECT *, concat(filtered, bigrams) AS terms FROM __THIS__"),
        ]
        terms_col = "terms"
    else:
        terms_col = "filtered"
    stages += [
        CountVectorizer(inputCol=terms_col, outputCol="tf", vocabSize=vocab_size, minDF=min_df),
        IDF(inputCol="tf", outputCol="features"),
    ]
    return Pipeline(stages=stages)


def get_vocabulary(feature_model):
    """Vocabulary list from a fitted feature pipeline."""
    for stage in feature_model.stages:
        if isinstance(stage, CountVectorizerModel):
            return stage.vocabulary
    raise ValueError("No CountVectorizerModel in pipeline")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_report(pred_df, model_name: str, label_names=None):
    """
    Accuracy, weighted and macro precision/recall/F1 from the confusion matrix.
    Only the small label x prediction count table is brought to pandas.
    Returns (summary dict, per-class DataFrame, confusion-matrix DataFrame).
    """
    label_names = label_names or LABEL_NAMES
    cm = (pred_df.groupBy("label", "prediction").count()
                 .toPandas().astype({"label": int, "prediction": int}))
    cm["model"] = model_name

    total = cm["count"].sum()
    correct = cm.loc[cm["label"] == cm["prediction"], "count"].sum()

    per_class = []
    for k, name in label_names.items():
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


class MacroF1Evaluator(Evaluator):
    """
    Spark's MulticlassClassificationEvaluator has no macro-F1 metric, so this
    small custom evaluator computes it (the plain average of per-class F1).
    It plugs into TrainValidationSplit / CrossValidator like any evaluator.
    """

    def __init__(self, labelCol: str = "label", predictionCol: str = "prediction"):
        super().__init__()
        self.labelCol = labelCol
        self.predictionCol = predictionCol

    def _evaluate(self, dataset):
        rows = dataset.groupBy(self.labelCol, self.predictionCol).count().collect()
        cm = {}
        for r in rows:
            cm[(int(r[self.labelCol]), int(r[self.predictionCol]))] = r["count"]
        labels = sorted({k[0] for k in cm})
        f1s = []
        for c in labels:
            tp = cm.get((c, c), 0)
            pred_c = sum(v for (t, p), v in cm.items() if p == c)
            true_c = sum(v for (t, p), v in cm.items() if t == c)
            prec = tp / pred_c if pred_c else 0.0
            rec = tp / true_c if true_c else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        return sum(f1s) / len(f1s) if f1s else 0.0

    def isLargerBetter(self):
        return True
