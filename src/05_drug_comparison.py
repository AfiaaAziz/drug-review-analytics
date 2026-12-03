"""
05_drug_comparison.py
---------------------
Step 5 of the pipeline: compare drugs prescribed for the SAME condition, and
show how ratings and side-effect mentions change over time (2008-2017).

Input : data/processed/reviews_clean.parquet        (step 01)
        data/processed/review_side_effects.parquet  (step 04)
        outputs/side_effect_by_drug.csv             (step 04, for the top side effect)
Output: outputs/drug_comparison.csv        one row per (condition, drug) with >= 30 reviews
        outputs/drug_product_groups.csv    drug pairs that share most of their reviews
                                           (brand + generic listings of the same product)
        outputs/condition_summary.csv      one row per condition with >= 2 comparable drugs
        outputs/trends_overall_year.csv    all reviews per year
        outputs/trends_condition_year.csv  top conditions per year
        outputs/trends_drug_year.csv       compared drugs per year (years with >= 10 reviews)

Statistics, per (condition, drug):
  * avg rating with a 95% confidence interval: mean +/- 1.96 * sd / sqrt(n).
    With n >= 30 the normal approximation is reasonable, but ratings are skewed
    (many 1s and 10s), so the interval is approximate.
  * useful-weighted rating: sum(rating * (usefulCount + 1)) / sum(usefulCount + 1).
    Reviews other readers found helpful count more; the +1 keeps reviews with 0 votes.
  * % positive (rating >= 7) and % of reviews mentioning >= 1 side effect,
    both with Wilson 95% intervals (better than +/- 1.96 * sqrt(p(1-p)/n) near 0% or 100%)
  * vs_condition: "higher" / "lower" if the drug's rating interval lies completely
    above / below the condition's average rating, otherwise "no clear difference"

Minimum sample: 30 distinct reviews per (condition, drug). Smaller groups give
very wide intervals, and one or two angry reviews can move the average a lot.

Brand / generic duplicates:
  Drugs.com lists one review under the brand name AND the generic name (e.g.
  Nexplanon and Etonogestrel). Comparing them would compare a drug with itself.
  Two compared drugs of one condition are put in the same product group when at
  least 50% of the smaller drug's reviews also appear (same text) under the other
  drug. Only texts of >= 40 characters are matched, because short reviews like
  "good" occur under many unrelated drugs. Each group's largest member is its
  representative; rankings use representatives only.
"""

import math
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

import config

MIN_REVIEWS = 30
MIN_REVIEWS_PER_YEAR = 10
TOP_CONDITIONS_TRENDS = 15
SHARED_TEXT_THRESHOLD = 0.5
Z = 1.96


def wilson(p, n, z=Z):
    """Wilson score interval for a proportion p observed in n trials."""
    if n == 0 or pd.isna(p):
        return (None, None)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def product_groups(pairs, counts):
    """
    Union-find over drug pairs that share most of their reviews.
    Returns {(condition, drug): representative drug}.
    """
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, r in pairs.iterrows():
        a, b = (r["condition"], r["drug_a"]), (r["condition"], r["drug_b"])
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    members = {}
    for key in list(parent):
        members.setdefault(find(key), []).append(key)
    size = dict(zip(zip(counts["condition"], counts["drugName"]), counts["n"]))
    rep = {}
    for group in members.values():
        best = max(group, key=lambda k: (size.get(k, 0), k[1]))   # largest member
        for key in group:
            rep[key] = best[1]
    return rep


def main():
    t_start = time.time()
    if not Path(config.SIDE_EFFECTS_PATH).exists():
        raise SystemExit(f"ERROR: {config.SIDE_EFFECTS_PATH} not found - run step 04 first.")
    spark = config.get_spark("05_drug_comparison")

    clean = spark.read.parquet(config.CLEAN_REVIEWS_PATH).select(
        "uniqueID", "drugName", "condition", "review_clean", "rating", "usefulCount", "year",
        "review_word_count")
    se = spark.read.parquet(config.SIDE_EFFECTS_PATH).select("uniqueID", "n_side_effects")
    df = (clean.join(se, "uniqueID", "left")
          .withColumn("n_side_effects", F.coalesce("n_side_effects", F.lit(0)))
          .withColumn("has_se", (F.col("n_side_effects") > 0).cast("int"))
          .withColumn("positive", (F.col("rating") >= 7).cast("int"))
          .withColumn("w", F.col("usefulCount") + 1)
          .withColumn("text_hash", F.xxhash64("review_clean")))

    # one row per distinct text per drug (unit for drug statistics) and
    # per condition (unit for condition statistics)
    drug_rev = df.dropDuplicates(["condition", "drugName", "review_clean"]).cache()
    cond_rev = df.dropDuplicates(["condition", "review_clean"]).cache()
    print(f"Distinct (condition, drug, review): {drug_rev.count():,}   "
          f"distinct (condition, review): {cond_rev.count():,}")

    # 1) Brand / generic product groups ----------------------------------------
    # Only drugs that will be compared (>= 30 reviews), and only texts of >= 40
    # characters: very short reviews such as "good" or "great" appear under many
    # unrelated drugs and would wrongly link them into one group.
    counts = (drug_rev.groupBy("condition", "drugName").agg(F.count("*").alias("n"))
              .filter(F.col("n") >= MIN_REVIEWS).toPandas())
    eligible = spark.createDataFrame(counts[["condition", "drugName"]])
    long_texts = (drug_rev.filter(F.length("review_clean") >= 40)
                  .join(F.broadcast(eligible), ["condition", "drugName"]))
    a = long_texts.select("condition", F.col("drugName").alias("drug_a"), "text_hash")
    b = long_texts.select("condition", F.col("drugName").alias("drug_b"), "text_hash")
    shared = (a.join(b, ["condition", "text_hash"])
               .filter(F.col("drug_a") < F.col("drug_b"))
               .groupBy("condition", "drug_a", "drug_b").agg(F.count("*").alias("shared_reviews"))
               .toPandas())
    n_of = dict(zip(zip(counts["condition"], counts["drugName"]), counts["n"]))
    shared["n_a"] = [n_of[(c, d)] for c, d in zip(shared["condition"], shared["drug_a"])]
    shared["n_b"] = [n_of[(c, d)] for c, d in zip(shared["condition"], shared["drug_b"])]
    shared["shared_share_of_smaller"] = (shared["shared_reviews"] /
                                         shared[["n_a", "n_b"]].min(axis=1)).round(3)
    pairs = shared[shared["shared_share_of_smaller"] >= SHARED_TEXT_THRESHOLD] \
        .sort_values(["condition", "shared_reviews"], ascending=[True, False])
    pairs.to_csv(config.OUTPUTS_DIR / "drug_product_groups.csv", index=False)
    rep = product_groups(pairs, counts)
    print(f"Drug pairs sharing >= {SHARED_TEXT_THRESHOLD:.0%} of reviews (brand/generic): {len(pairs):,}")

    # 2) Per-drug statistics -----------------------------------------------------
    stats = (drug_rev.groupBy("condition", "drugName")
             .agg(F.count("*").alias("n_reviews"),
                  F.avg("rating").alias("avg_rating"),
                  F.stddev_samp("rating").alias("sd_rating"),
                  (F.sum(F.col("rating") * F.col("w")) / F.sum("w")).alias("useful_weighted_rating"),
                  F.avg("positive").alias("p_positive"),
                  F.avg("has_se").alias("p_side_effect"),
                  F.avg("n_side_effects").alias("avg_side_effects_per_review"),
                  F.sum("usefulCount").alias("total_useful_votes"),
                  F.min("year").alias("first_year"), F.max("year").alias("last_year"))
             .filter(F.col("n_reviews") >= MIN_REVIEWS)
             .toPandas())

    cond = (cond_rev.groupBy("condition")
            .agg(F.count("*").alias("condition_reviews"),
                 F.avg("rating").alias("condition_avg_rating"),
                 F.avg("positive").alias("condition_p_positive"),
                 F.avg("has_se").alias("condition_p_side_effect"))
            .toPandas())
    stats = stats.merge(cond, on="condition", how="left")

    half = Z * stats["sd_rating"] / stats["n_reviews"].pow(0.5)
    stats["ci_low"] = (stats["avg_rating"] - half).clip(lower=1)
    stats["ci_high"] = (stats["avg_rating"] + half).clip(upper=10)
    stats["vs_condition"] = "no clear difference"
    stats.loc[stats["ci_low"] > stats["condition_avg_rating"], "vs_condition"] = "higher"
    stats.loc[stats["ci_high"] < stats["condition_avg_rating"], "vs_condition"] = "lower"

    for col, out in (("p_positive", "pct_positive"), ("p_side_effect", "side_effect_pct")):
        ci = [wilson(p, n) for p, n in zip(stats[col], stats["n_reviews"])]
        stats[out] = 100 * stats[col]
        stats[out + "_ci_low"] = [100 * lo for lo, _ in ci]
        stats[out + "_ci_high"] = [100 * hi for _, hi in ci]

    # product_group = name of the group's largest member (the drug itself if it
    # shares reviews with no other drug); that member is the representative
    stats["product_group"] = [rep.get((c, d), d) for c, d in zip(stats["condition"], stats["drugName"])]
    stats["is_representative"] = stats["product_group"] == stats["drugName"]

    top_se_path = config.OUTPUTS_DIR / "side_effect_by_drug.csv"
    if top_se_path.exists():
        top_se = pd.read_csv(top_se_path)[["condition", "drugName", "top_side_effect"]]
        stats = stats.merge(top_se, on=["condition", "drugName"], how="left")

    reps = stats[stats["is_representative"]].copy()
    n_comparable = reps.groupby("condition")["drugName"].transform("count")
    reps = reps[n_comparable >= 2]
    reps["rank_by_rating"] = reps.groupby("condition")["avg_rating"] \
        .rank(ascending=False, method="min").astype(int)
    # conservative ranking: by the lower end of the interval (penalises small samples)
    reps["rank_by_ci_low"] = reps.groupby("condition")["ci_low"] \
        .rank(ascending=False, method="min").astype(int)
    stats = stats.merge(reps[["condition", "drugName", "rank_by_rating", "rank_by_ci_low"]],
                        on=["condition", "drugName"], how="left")
    for c in ("rank_by_rating", "rank_by_ci_low"):   # empty for non-representatives
        stats[c] = stats[c].astype("Int64")

    cols = ["condition", "drugName", "product_group", "is_representative", "n_reviews",
            "avg_rating", "ci_low", "ci_high", "sd_rating", "useful_weighted_rating",
            "pct_positive", "pct_positive_ci_low", "pct_positive_ci_high",
            "side_effect_pct", "side_effect_pct_ci_low", "side_effect_pct_ci_high",
            "avg_side_effects_per_review", "top_side_effect",
            "condition_avg_rating", "vs_condition", "rank_by_rating", "rank_by_ci_low",
            "total_useful_votes", "first_year", "last_year"]
    cols = [c for c in cols if c in stats.columns]
    out = stats[cols].copy().sort_values(["condition", "rank_by_rating", "n_reviews"],
                                  ascending=[True, True, False])
    num = out.select_dtypes("float").columns
    out[num] = out[num].round(2)
    out.to_csv(config.OUTPUTS_DIR / "drug_comparison.csv", index=False)

    by_rating = reps.sort_values("avg_rating")
    worst = by_rating.drop_duplicates("condition", keep="first")[["condition", "drugName", "avg_rating"]] \
        .rename(columns={"drugName": "worst_drug", "avg_rating": "worst_avg_rating"})
    best = by_rating.drop_duplicates("condition", keep="last")[["condition", "drugName", "avg_rating"]] \
        .rename(columns={"drugName": "best_drug", "avg_rating": "best_avg_rating"})
    cond_out = (reps.groupby("condition")
                .agg(comparable_drugs=("drugName", "count"),
                     reviews_in_compared_drugs=("n_reviews", "sum"))
                .reset_index()
                .merge(best, on="condition").merge(worst, on="condition")
                .merge(cond, on="condition", how="left")
                .sort_values("condition_reviews", ascending=False))
    cond_out["rating_spread"] = cond_out["best_avg_rating"] - cond_out["worst_avg_rating"]
    cond_out["condition_pct_positive"] = 100 * cond_out.pop("condition_p_positive")
    cond_out["condition_side_effect_pct"] = 100 * cond_out.pop("condition_p_side_effect")
    num = cond_out.select_dtypes("float").columns
    cond_out[num] = cond_out[num].round(2)
    cond_out.to_csv(config.OUTPUTS_DIR / "condition_summary.csv", index=False)

    # 3) Yearly trends -------------------------------------------------------------
    def yearly(frame, keys):
        return (frame.groupBy(*keys, "year")
                .agg(F.count("*").alias("n_reviews"),
                     F.round(F.avg("rating"), 2).alias("avg_rating"),
                     F.round(100 * F.avg("positive"), 1).alias("pct_positive"),
                     F.round(100 * F.avg("has_se"), 1).alias("side_effect_pct"),
                     # longer reviews mention more side effects: needed to read the trend
                     F.round(F.avg("review_word_count"), 1).alias("avg_words_per_review"))
                .filter(F.col("n_reviews") >= MIN_REVIEWS_PER_YEAR))

    yearly(cond_rev, []).orderBy("year").toPandas() \
        .to_csv(config.OUTPUTS_DIR / "trends_overall_year.csv", index=False)

    top_conds = cond.sort_values("condition_reviews", ascending=False) \
                    .head(TOP_CONDITIONS_TRENDS)["condition"].tolist()
    yearly(cond_rev.filter(F.col("condition").isin(top_conds)), ["condition"]) \
        .orderBy("condition", "year").toPandas() \
        .to_csv(config.OUTPUTS_DIR / "trends_condition_year.csv", index=False)

    compared = spark.createDataFrame(out[["condition", "drugName"]])
    yearly(drug_rev.join(F.broadcast(compared), ["condition", "drugName"]), ["condition", "drugName"]) \
        .orderBy("condition", "drugName", "year").toPandas() \
        .to_csv(config.OUTPUTS_DIR / "trends_drug_year.csv", index=False)

    # 4) Summary -------------------------------------------------------------------
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 20)
    print(f"\n(condition, drug) pairs with >= {MIN_REVIEWS} reviews: {len(out):,} "
          f"({int(out['is_representative'].sum()):,} after merging brand/generic listings)")
    print(f"Conditions with >= 2 comparable drugs: {len(cond_out):,}")
    print("\n=== Largest brand/generic groups found ===")
    print(pairs.sort_values("shared_reviews", ascending=False).head(8)
          [["condition", "drug_a", "drug_b", "n_a", "n_b", "shared_reviews",
            "shared_share_of_smaller"]].to_string(index=False))

    show = ["drugName", "n_reviews", "avg_rating", "ci_low", "ci_high", "useful_weighted_rating",
            "pct_positive", "side_effect_pct", "vs_condition", "rank_by_ci_low"]
    for c in top_conds[:3]:
        t = out[(out["condition"] == c) & out["is_representative"]]
        print(f"\n=== {c}: {len(t)} drugs (representatives), condition avg "
              f"{t['condition_avg_rating'].iloc[0]:.2f} ===")
        print(t[show].head(10).to_string(index=False))

    print("\n=== Conditions with the largest rating spread between drugs ===")
    print(cond_out.sort_values("rating_spread", ascending=False).head(8)
          [["condition", "comparable_drugs", "best_drug", "best_avg_rating",
            "worst_drug", "worst_avg_rating", "rating_spread"]].to_string(index=False))

    print("\n=== All reviews per year ===")
    print(pd.read_csv(config.OUTPUTS_DIR / "trends_overall_year.csv").to_string(index=False))

    drug_rev.unpersist()
    cond_rev.unpersist()
    spark.stop()
    print(f"\nSaved drug_comparison.csv, drug_product_groups.csv, condition_summary.csv, "
          f"trends_*.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
