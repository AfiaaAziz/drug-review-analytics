"""
03_lda_topics.py
----------------
Step 3 of the pipeline: find the main topics patients talk about for each
major medical condition, using Latent Dirichlet Allocation (LDA) in Spark MLlib.

Input : data/processed/reviews_clean.parquet   (from step 01)
Output: outputs/lda_topics.csv          one row per (condition, topic, term): term weight
        outputs/lda_topic_summary.csv   one row per (condition, topic): top terms,
                                        prevalence % (average topic share over reviews),
                                        topic-weighted average rating, and the
                                        dominant-topic share (argmax) for comparison
        outputs/lda_model_quality.csv   one row per condition: docs, vocab, k,
                                        log-perplexity, log-likelihood, run time

Method (one separate LDA model per condition):
    review_clean -> RegexTokenizer -> StopWordsRemover (English + medical
    filler words + the condition's own name) -> CountVectorizer -> LDA(k topics)

  * LDA needs raw term COUNTS and a vocabulary to map topics back to words,
    so we use CountVectorizer (not HashingTF, and no IDF).
  * Duplicate review texts (same review listed under brand + generic name)
    are removed per condition so they do not count twice.
  * Each review gets a topic distribution; its "dominant topic" is the topic
    with the highest probability. That lets us report how common each topic
    is and the average rating of reviews dominated by it (e.g. a topic about
    weight gain with a low average rating).

Topic labels (e.g. "weight gain / mood") are written by us in the report after
reading the top words; LDA itself only returns word lists.

Number of topics k:
    taken per condition from outputs/lda_k_choice.csv, written by
    03b_lda_k_selection.py (held-out perplexity). If that file does not exist,
    K_TOPICS is used. --fixed-k N forces the same k everywhere and writes the
    files with a suffix (e.g. lda_topic_summary_k5.csv), for comparison.

Run (from the project root, venv active):
    python -u src/03b_lda_k_selection.py         # first: choose k
    python -u src/03_lda_topics.py
    python -u src/03_lda_topics.py --fixed-k 5   # optional comparison run
"""

import argparse
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import LDA
from pyspark.ml.feature import CountVectorizer, RegexTokenizer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

import config

TOP_N_CONDITIONS = 8     # most-reviewed conditions
K_TOPICS = 5             # default topics per condition (if 03b has not been run)
MAX_ITER = 60
# Online LDA looks at a random mini-batch of reviews in every iteration.
# Spark's default (0.05 = 5%) with 30 iterations saw the data only ~1.5 times:
# version 1 of this script produced one giant topic (84-96% of reviews) plus
# tiny junk topics. 25% x 60 iterations = ~15 passes over the data.
SUBSAMPLING_RATE = 0.25
VOCAB_SIZE = 5_000
MIN_DF = 10              # word must appear in >= 10 reviews of that condition
MAX_DF = 0.3             # ignore words that appear in > 30% of reviews (too generic)
TERMS_PER_TOPIC = 12

# Words that are everywhere in drug reviews and say nothing about the topic.
MEDICAL_FILLER = [
    "take", "taking", "taken", "took", "start", "started", "starting", "stop", "stopped",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "time", "times",
    "daily", "night", "morning", "today", "now", "since", "ago", "first", "last",
    "mg", "dose", "doses", "dosage", "pill", "pills", "tablet", "tablets",
    "medication", "medications", "medicine", "meds", "drug", "drugs",
    "doctor", "doctors", "dr", "prescribed", "prescription",
    "get", "got", "getting", "go", "going", "went", "gone", "make", "made",
    "just", "also", "really", "even", "still", "much", "well", "like", "back",
    "one", "two", "three", "would", "could", "will", "can", "said", "say",
    "feel", "feeling", "felt", "thing", "things", "know", "think", "lot",
    "however", "though", "every", "ever", "never", "always",
    "didn't", "don't", "doesn't", "i'm", "i've", "it's", "can't", "won't", "i'd",
    "isn't", "wasn't", "haven't", "that's", "there's", "i'll",
    # generic review words that appeared in almost every topic of version 1
    "side", "effects", "effect", "life", "good", "bad", "better", "great", "worse",
    "work", "works", "worked", "working", "help", "helps", "helped", "helping",
    "tried", "try", "trying", "use", "used", "using", "hours", "hour",
    "anything", "nothing", "anyone", "everything", "something", "told", "found",
    "put", "little", "need", "given", "long", "able", "want", "around", "way",
    "right", "next", "away", "already", "lbs",
]


def condition_stop_words(condition: str):
    """The condition's own words, e.g. 'birth', 'control' for Birth Control."""
    return [w for w in condition.lower().replace("-", " ").split() if len(w) > 2]


def topics_per_condition():
    """{condition: k} chosen by 03b_lda_k_selection.py, or {} if not run yet."""
    path = config.OUTPUTS_DIR / "lda_k_choice.csv"
    if not path.exists():
        return {}
    choice = pd.read_csv(path)
    return dict(zip(choice["condition"], choice["chosen_k"].astype(int)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-k", type=int, default=None,
                        help="use this k for every condition (comparison run)")
    args = parser.parse_args()
    if args.fixed_k:
        k_map, sfx = {}, f"_k{args.fixed_k}"
        print(f"k = {args.fixed_k} for every condition (comparison run, suffix {sfx})")
    else:
        k_map, sfx = topics_per_condition(), ""
        print("k per condition:", k_map if k_map else
              f"lda_k_choice.csv not found -> k = {K_TOPICS} (run 03b first)")
    default_k = args.fixed_k or K_TOPICS

    t_start = time.time()
    spark = config.get_spark("03_lda_topics")
    base_stop = StopWordsRemover.loadDefaultStopWords("english") + MEDICAL_FILLER

    reviews = spark.read.parquet(config.CLEAN_REVIEWS_PATH) \
                   .select("uniqueID", "condition", "drugName", "review_clean", "rating")

    top_conditions = [r["condition"] for r in
                      reviews.dropDuplicates(["condition", "review_clean"])
                             .groupBy("condition").count()
                             .orderBy(F.desc("count")).limit(TOP_N_CONDITIONS).collect()]
    print("Conditions:", top_conditions)

    term_rows, summary_rows, quality_rows = [], [], []

    for cond in top_conditions:
        t0 = time.time()
        k = int(k_map.get(cond, default_k))
        # one row per distinct review text within this condition
        # fixed partitions + order, so the seeded online LDA is identical every run
        docs = config.stable_order(config.dedup(reviews.filter(F.col("condition") == cond),
                                                ["review_clean"]),
                                   "review_clean").cache()
        n_docs = docs.count()

        pipeline = Pipeline(stages=[
            RegexTokenizer(inputCol="review_clean", outputCol="tokens",
                           pattern="[a-z']+", gaps=False, minTokenLength=3),
            StopWordsRemover(inputCol="tokens", outputCol="words",
                             stopWords=sorted(set(base_stop + condition_stop_words(cond)))),
            CountVectorizer(inputCol="words", outputCol="tf", vocabSize=VOCAB_SIZE,
                            minDF=MIN_DF, maxDF=MAX_DF),
        ])
        feat_model = pipeline.fit(docs)
        vocab = feat_model.stages[-1].vocabulary
        # drop reviews with no vocabulary word left after stop-word removal
        # (sum of the term counts = 0); LDA cannot learn anything from them
        corpus = (feat_model.transform(docs).select("rating", "tf")
                  .filter(F.aggregate(vector_to_array("tf"), F.lit(0.0),
                                      lambda acc, x: acc + x) > 0)
                  .cache())

        lda = LDA(k=k, maxIter=MAX_ITER, optimizer="online",
                  subsamplingRate=SUBSAMPLING_RATE,
                  featuresCol="tf", seed=config.RANDOM_SEED)
        lda_model = lda.fit(corpus)

        log_perplexity = lda_model.logPerplexity(corpus)
        log_likelihood = lda_model.logLikelihood(corpus)

        # top words per topic
        for row in lda_model.describeTopics(maxTermsPerTopic=TERMS_PER_TOPIC).collect():
            for rank, (idx, w) in enumerate(zip(row["termIndices"], row["termWeights"]), start=1):
                term_rows.append({"condition": cond, "topic_id": row["topic"],
                                  "rank": rank, "term": vocab[idx], "weight": float(w)})

        # Each review is a MIXTURE of topics (topicDistribution sums to 1).
        transformed = (lda_model.transform(corpus)
                       .withColumn("dist", vector_to_array("topicDistribution"))
                       .select("rating", "dist")
                       .cache())
        n_used = transformed.count()

        # (1) Topic prevalence = average share of each topic over all reviews
        #     (the standard LDA measure), and topic-weighted average rating =
        #     sum(p * rating) / sum(p), so a review counts towards a topic in
        #     proportion to how much of it is about that topic.
        prevalence = (transformed
                      .select("rating", F.posexplode("dist").alias("topic_id", "p"))
                      .groupBy("topic_id")
                      .agg(F.avg("p").alias("prevalence"),
                           (F.sum(F.col("p") * F.col("rating")) / F.sum("p")).alias("w_rating"))
                      .toPandas().set_index("topic_id"))

        # (2) Dominant topic = the single largest topic of a review (argmax).
        #     Kept as a second view; it over-counts the most general topic.
        #     array_position is 1-based and written as SQL because the Python
        #     array_position() only accepts a fixed value, not a column.
        dominant = (transformed
                    .withColumn("dominant_topic",
                                F.expr("array_position(dist, array_max(dist)) - 1"))
                    .groupBy("dominant_topic").count()
                    .toPandas().set_index("dominant_topic")["count"])

        top_terms = (pd.DataFrame([r for r in term_rows if r["condition"] == cond])
                     .sort_values(["topic_id", "rank"])
                     .groupby("topic_id")["term"].apply(lambda s: ", ".join(s.head(8))))
        for t in range(k):   # every topic, even one that is never dominant
            dom = int(dominant.get(t, 0))
            summary_rows.append({
                "condition": cond, "topic_id": t,
                "top_terms": top_terms.get(t, ""),
                "prevalence_pct": round(100 * float(prevalence.loc[t, "prevalence"]), 1),
                "weighted_avg_rating": round(float(prevalence.loc[t, "w_rating"]), 2),
                "dominant_reviews": dom,
                "dominant_share_pct": round(100 * dom / n_used, 1),
            })
        transformed.unpersist()

        secs = time.time() - t0
        quality_rows.append({"condition": cond, "docs": n_docs, "docs_used": n_used,
                             "vocab_size": len(vocab), "k": k,
                             "log_perplexity": log_perplexity,
                             "log_likelihood": log_likelihood,
                             "seconds": round(secs, 1)})
        print(f"\n=== {cond}: k={k}, {n_docs:,} reviews, vocab {len(vocab):,}, "
              f"log-perplexity {log_perplexity:.3f} ({secs:.0f}s)")
        print("  topic  prevalence  w.rating  dominant  top terms")
        for _, r in (pd.DataFrame([s for s in summary_rows if s["condition"] == cond])
                     .sort_values("topic_id").iterrows()):
            print(f"  {r['topic_id']:>5}  {r['prevalence_pct']:>9}%  {r['weighted_avg_rating']:>8}"
                  f"  {r['dominant_share_pct']:>7}%  {r['top_terms']}")

        corpus.unpersist()
        docs.unpersist()

    pd.DataFrame(term_rows).to_csv(config.OUTPUTS_DIR / f"lda_topics{sfx}.csv", index=False)
    pd.DataFrame(summary_rows).sort_values(["condition", "topic_id"]) \
      .to_csv(config.OUTPUTS_DIR / f"lda_topic_summary{sfx}.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(config.OUTPUTS_DIR / f"lda_model_quality{sfx}.csv", index=False)

    spark.stop()
    print(f"\nSaved lda_topics{sfx}.csv, lda_topic_summary{sfx}.csv, lda_model_quality{sfx}.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
