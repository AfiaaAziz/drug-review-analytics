"""
03b_lda_k_selection.py
----------------------
Chooses the number of LDA topics (k) with HELD-OUT data instead of guessing.

For each of the top conditions:
    1. distinct reviews are split 90% train / 10% held-out (fixed seed)
    2. the vocabulary (CountVectorizer) is fitted on the 90% only
    3. LDA is trained for k = 3, 5, 7, 10 on the 90%
    4. we measure
         * held-out log-perplexity on the unseen 10%  (lower = better fit)
         * train log-perplexity                       (for comparison only)
         * topic diversity = share of distinct words among all topics'
           top-10 words (1.0 = no word repeated across topics; low values
           mean topics are near-copies of each other)

Perplexity usually keeps improving a little as k grows, so k is chosen as the
SMALLEST k whose held-out perplexity is within 1% of the best one; extra
topics that barely improve the fit only make the results harder to read.

Settings (stop words, vocabulary, iterations) are imported from
03_lda_topics.py so both scripts use exactly the same setup.

Output: outputs/lda_k_selection.csv   one row per (condition, k)
        outputs/lda_k_choice.csv      chosen k per condition

Run (from the project root, venv active):
    python -u src/03b_lda_k_selection.py
"""

import importlib
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import LDA
from pyspark.ml.feature import CountVectorizer, RegexTokenizer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

import config

lda_cfg = importlib.import_module("03_lda_topics")   # file name starts with a digit

K_VALUES = [3, 5, 7, 10]
HOLDOUT_FRACTION = 0.10
TOLERANCE = 0.01        # "within 1% of the best held-out perplexity"
DIVERSITY_TOP_N = 10


def non_empty(df):
    """Keep documents that still have at least one vocabulary word."""
    return df.filter(F.aggregate(vector_to_array("tf"), F.lit(0.0),
                                 lambda acc, x: acc + x) > 0)


def main():
    t_start = time.time()
    spark = config.get_spark("03b_lda_k_selection")
    base_stop = StopWordsRemover.loadDefaultStopWords("english") + lda_cfg.MEDICAL_FILLER

    reviews = spark.read.parquet(config.CLEAN_REVIEWS_PATH).select("condition", "review_clean")
    top_conditions = [r["condition"] for r in
                      reviews.dropDuplicates(["condition", "review_clean"])
                             .groupBy("condition").count()
                             .orderBy(F.desc("count")).limit(lda_cfg.TOP_N_CONDITIONS).collect()]
    print("Conditions:", top_conditions)

    rows = []
    for cond in top_conditions:
        t0 = time.time()
        docs = config.stable_order(
            reviews.filter(F.col("condition") == cond).dropDuplicates(["review_clean"]),
            "review_clean")
        train_docs, held_docs = docs.randomSplit([1 - HOLDOUT_FRACTION, HOLDOUT_FRACTION],
                                                 seed=config.RANDOM_SEED)

        feat_model = Pipeline(stages=[
            RegexTokenizer(inputCol="review_clean", outputCol="tokens",
                           pattern="[a-z']+", gaps=False, minTokenLength=3),
            StopWordsRemover(inputCol="tokens", outputCol="words",
                             stopWords=sorted(set(base_stop + lda_cfg.condition_stop_words(cond)))),
            CountVectorizer(inputCol="words", outputCol="tf", vocabSize=lda_cfg.VOCAB_SIZE,
                            minDF=lda_cfg.MIN_DF, maxDF=lda_cfg.MAX_DF),
        ]).fit(train_docs)                       # vocabulary from the 90% only
        vocab = feat_model.stages[-1].vocabulary
        train = non_empty(feat_model.transform(train_docs).select("tf")).cache()
        held = non_empty(feat_model.transform(held_docs).select("tf")).cache()
        n_train, n_held = train.count(), held.count()
        print(f"\n=== {cond}: train {n_train:,} / held-out {n_held:,} reviews, vocab {len(vocab):,}")
        print("    k   held-out perplexity   train perplexity   topic diversity   seconds")

        for k in K_VALUES:
            tk = time.time()
            model = LDA(k=k, maxIter=lda_cfg.MAX_ITER, optimizer="online",
                        subsamplingRate=lda_cfg.SUBSAMPLING_RATE,
                        featuresCol="tf", seed=config.RANDOM_SEED).fit(train)
            held_lp = model.logPerplexity(held)
            train_lp = model.logPerplexity(train)
            top_words = [vocab[i] for r in model.describeTopics(DIVERSITY_TOP_N).collect()
                         for i in r["termIndices"]]
            diversity = len(set(top_words)) / len(top_words)
            secs = time.time() - tk
            rows.append({"condition": cond, "k": k, "train_docs": n_train, "heldout_docs": n_held,
                         "heldout_log_perplexity": round(held_lp, 4),
                         "train_log_perplexity": round(train_lp, 4),
                         "topic_diversity": round(diversity, 3), "seconds": round(secs, 1)})
            print(f"  {k:>3}   {held_lp:>19.4f}   {train_lp:>16.4f}   {diversity:>15.3f}   {secs:>7.0f}")

        train.unpersist()
        held.unpersist()
        print(f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(config.OUTPUTS_DIR / "lda_k_selection.csv", index=False)

    # smallest k whose held-out perplexity is within TOLERANCE of the best
    choice = []
    for cond, g in res.groupby("condition", sort=False):
        best = g["heldout_log_perplexity"].min()
        ok = g[g["heldout_log_perplexity"] <= best * (1 + TOLERANCE)]
        k_chosen = int(ok["k"].min())
        choice.append({"condition": cond,
                       "best_k_by_perplexity": int(g.loc[g["heldout_log_perplexity"].idxmin(), "k"]),
                       "chosen_k": k_chosen,
                       "heldout_log_perplexity_k5":
                           float(g.loc[g["k"] == 5, "heldout_log_perplexity"].iloc[0])
                           if 5 in g["k"].values else None})
    choice = pd.DataFrame(choice)
    choice.to_csv(config.OUTPUTS_DIR / "lda_k_choice.csv", index=False)

    pd.set_option("display.width", 140)
    print("\n=== Held-out log-perplexity (rows = condition, columns = k; lower is better) ===")
    print(res.pivot(index="condition", columns="k", values="heldout_log_perplexity")
             .loc[top_conditions].to_string())
    print("\n=== Topic diversity (1.0 = topics share no top words) ===")
    print(res.pivot(index="condition", columns="k", values="topic_diversity")
             .loc[top_conditions].to_string())
    print(f"\n=== Chosen k (smallest k within {TOLERANCE:.0%} of the best held-out perplexity) ===")
    print(choice.to_string(index=False))

    spark.stop()
    print(f"\nSaved lda_k_selection.csv, lda_k_choice.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
