"""
04_side_effects.py
------------------
Step 4 of the pipeline: find side-effect mentions in every review with a
dictionary of 23 side-effect categories (src/side_effect_dictionary.py),
then summarise them per condition, per drug and as a co-occurrence matrix.

Input : data/processed/reviews_clean.parquet   (from step 01)
Output: data/processed/review_side_effects.parquet  one row per review: flags + list
        outputs/side_effect_dictionary.csv     the dictionary used (for the report)
        outputs/side_effect_overall.csv        per category: % of reviews, effect of the
                                               negation rule, avg rating with / without
        outputs/side_effect_by_condition.csv   per (top condition, category): mention rate
        outputs/side_effect_by_drug.csv        per (condition, drug) with >= 30 reviews:
                                               rate of every category (wide table)
        outputs/side_effect_cooccurrence.csv   pairs of categories in the same review,
                                               with lift
        outputs/side_effect_samples.csv        random matched sentences per category,
                                               to label by hand (precision check)

Matching, for each review and category (all done in Spark SQL with regex):
    1. negated phrases ("no nausea", "didn't gain weight") and improvement
       phrases ("cleared my acne") are replaced by NEG / IMP
    2. the category's terms are matched as whole words (regex word boundaries)
    3. the category is skipped when it is the condition being treated
       (e.g. "anxiety" in a review for Anxiety)

Counting units:
    * per condition / overall: duplicate texts within a condition are counted
      once (the same review is listed under the brand and the generic name)
    * per drug: every (condition, drug, text) counted once
"""

import time

import pandas as pd
from pyspark.sql import functions as F

import config
from side_effect_dictionary import (IMPROVEMENT_AFTER_PATTERN, IMPROVEMENT_MASK, IMPROVEMENT_PATTERN,
                                    NEGATION_MASK, NEGATION_PATTERN, SIDE_EFFECTS,
                                    exclusion_pattern, is_excluded, slug, term_pattern)

MIN_DRUG_REVIEWS = 30      # drugs with fewer reviews give unstable percentages
TOP_CONDITIONS = 15
SAMPLES_PER_CATEGORY = 12   # 23 x 12 = 276 rows to label by hand
SIDE_EFFECTS_PATH = config.SIDE_EFFECTS_PATH

CATS = list(SIDE_EFFECTS)
COLS = {c: slug(c) for c in CATS}


def eligible(cat):
    """True when the category may be counted for the row's condition."""
    pat = exclusion_pattern(cat)
    return ~F.col("cond_lower").rlike(pat) if pat else F.lit(True)


def main():
    t_start = time.time()
    spark = config.get_spark("04_side_effects")

    reviews = spark.read.parquet(config.CLEAN_REVIEWS_PATH).select(
        "uniqueID", "drugName", "condition", "review_clean", "rating", "year", "usefulCount")

    # 1) Flags per review --------------------------------------------------------
    df = (reviews
          .withColumn("cond_lower", F.lower("condition"))
          # same order as side_effect_dictionary.mask_negations()
          .withColumn("text_masked", F.regexp_replace("review_clean", NEGATION_PATTERN, NEGATION_MASK))
          .withColumn("text_masked", F.regexp_replace("text_masked", IMPROVEMENT_AFTER_PATTERN,
                                                      IMPROVEMENT_MASK))
          .withColumn("text_masked", F.regexp_replace("text_masked", IMPROVEMENT_PATTERN, IMPROVEMENT_MASK)))
    for cat in CATS:
        df = df.withColumn(COLS[cat], F.col("text_masked").rlike(term_pattern(cat)) & eligible(cat))
    df = (df.withColumn("side_effects",
                        F.filter(F.array(*[F.when(F.col(COLS[c]), F.lit(c)) for c in CATS]),
                                 lambda x: x.isNotNull()))
            .withColumn("n_side_effects", F.size("side_effects"))
            .cache())
    n_all = df.count()

    (df.select("uniqueID", "drugName", "condition", "rating", "year", "usefulCount",
               "side_effects", "n_side_effects", *COLS.values())
       .coalesce(4).write.mode("overwrite").parquet(SIDE_EFFECTS_PATH))
    print(f"Flagged {n_all:,} reviews -> {SIDE_EFFECTS_PATH}")

    pd.DataFrame([{"category": c, "column": COLS[c],
                   "terms (regex)": " | ".join(SIDE_EFFECTS[c]["terms"]),
                   "not counted for conditions matching":
                       ", ".join(SIDE_EFFECTS[c]["exclude_conditions"])} for c in CATS]) \
      .to_csv(config.OUTPUTS_DIR / "side_effect_dictionary.csv", index=False)

    # one row per distinct text within a condition
    rev = config.dedup(df, ["condition", "review_clean"]).cache()
    n_rev = rev.count()
    print(f"Distinct (condition, review) pairs: {n_rev:,}")

    # 2) Overall table: one aggregation pass ------------------------------------
    aggs = [F.avg((F.col("n_side_effects") > 0).cast("int")).alias("any_rate"),
            F.avg(F.when(F.col("n_side_effects") > 0, F.col("rating"))).alias("any_rw"),
            F.avg(F.when(F.col("n_side_effects") == 0, F.col("rating"))).alias("any_rwo")]
    for c in CATS:
        s, el = COLS[c], eligible(c)
        aggs += [
            F.sum(el.cast("int")).alias(f"{s}__elig"),
            # same match WITHOUT the negation / improvement rules, to show their effect
            F.sum((F.col("review_clean").rlike(term_pattern(c)) & el).cast("int")).alias(f"{s}__raw"),
            F.sum(F.col(s).cast("int")).alias(f"{s}__n"),
            F.avg(F.when(F.col(s), F.col("rating"))).alias(f"{s}__rw"),
            F.avg(F.when(el & ~F.col(s), F.col("rating"))).alias(f"{s}__rwo"),
        ]
    a = rev.agg(*aggs).first().asDict()
    overall = []
    for c in CATS:
        s = COLS[c]
        n, raw, elig = a[f"{s}__n"] or 0, a[f"{s}__raw"] or 0, a[f"{s}__elig"] or 0
        overall.append({
            "category": c, "eligible_reviews": elig, "mentions_without_rules": raw,
            "mentions": n,
            "removed_by_rules_pct": round(100 * (raw - n) / raw, 1) if raw else None,
            "pct_of_reviews": round(100 * n / elig, 2) if elig else None,
            "avg_rating_with": round(a[f"{s}__rw"], 2) if a[f"{s}__rw"] else None,
            "avg_rating_without": round(a[f"{s}__rwo"], 2) if a[f"{s}__rwo"] else None,
        })
    overall = pd.DataFrame(overall).sort_values("mentions", ascending=False)
    overall["rating_gap"] = (overall["avg_rating_with"] - overall["avg_rating_without"]).round(2)
    overall.to_csv(config.OUTPUTS_DIR / "side_effect_overall.csv", index=False)

    # 3) Per condition ----------------------------------------------------------
    top = [r["condition"] for r in rev.groupBy("condition").count()
           .orderBy(F.desc("count")).limit(TOP_CONDITIONS).collect()]
    by_cond = (rev.filter(F.col("condition").isin(top)).groupBy("condition")
               .agg(F.count("*").alias("n_reviews"),
                    *[F.sum(F.col(COLS[c]).cast("int")).alias(COLS[c]) for c in CATS])
               .toPandas())
    cond_rows = []
    for _, r in by_cond.iterrows():
        for c in CATS:
            if is_excluded(c, r["condition"]):
                continue
            cond_rows.append({"condition": r["condition"], "category": c,
                              "n_reviews": int(r["n_reviews"]), "mentions": int(r[COLS[c]]),
                              "rate_pct": round(100 * r[COLS[c]] / r["n_reviews"], 2)})
    pd.DataFrame(cond_rows).sort_values(["condition", "rate_pct"], ascending=[True, False]) \
      .to_csv(config.OUTPUTS_DIR / "side_effect_by_condition.csv", index=False)

    # 4) Per drug within a condition (wide table, % of the drug's reviews) -------
    by_drug = (config.dedup(df, ["condition", "drugName", "review_clean"])
               .groupBy("condition", "drugName")
               .agg(F.count("*").alias("n_reviews"),
                    F.round(F.avg("rating"), 2).alias("avg_rating"),
                    F.round(100 * F.avg((F.col("n_side_effects") > 0).cast("int")), 1)
                     .alias("any_side_effect_pct"),
                    F.round(F.avg("n_side_effects"), 2).alias("avg_side_effects_per_review"),
                    *[F.round(100 * F.avg(F.col(COLS[c]).cast("int")), 1).alias(c) for c in CATS])
               .filter(F.col("n_reviews") >= MIN_DRUG_REVIEWS)
               .toPandas())
    for c in CATS:   # category is the treated condition -> not a side effect
        mask = by_drug["condition"].map(lambda cond, c=c: is_excluded(c, cond))
        by_drug.loc[mask, c] = float("nan")
    rates = by_drug[CATS].fillna(-1)
    by_drug["top_side_effect"] = rates.idxmax(axis=1).where(rates.max(axis=1) > 0, None)
    by_drug = by_drug.sort_values(["condition", "n_reviews"], ascending=[True, False])
    by_drug.to_csv(config.OUTPUTS_DIR / "side_effect_by_drug.csv", index=False)

    # 5) Co-occurrence: which side effects are mentioned together --------------
    pairs = (rev.filter(F.col("n_side_effects") >= 1)
             .select(F.explode("side_effects").alias("category_a"), "side_effects")
             .select("category_a", F.explode("side_effects").alias("category_b"))
             .groupBy("category_a", "category_b").count()
             .toPandas().rename(columns={"count": "reviews"}))
    single = pairs[pairs.category_a == pairs.category_b].set_index("category_a")["reviews"]
    # lift > 1: mentioned together more often than if they were independent
    pairs["lift"] = (pairs["reviews"] * n_rev /
                     (pairs["category_a"].map(single) * pairs["category_b"].map(single))).round(2)
    pairs.sort_values(["category_a", "category_b"]) \
         .to_csv(config.OUTPUTS_DIR / "side_effect_cooccurrence.csv", index=False)

    # 6) Random samples for a manual precision check ---------------------------
    samples = None
    for c in CATS:
        snippet_re = r"(.{0,80}" + term_pattern(c) + r".{0,80})"
        part = (rev.filter(F.col(COLS[c])).orderBy(F.rand(config.RANDOM_SEED))
                .limit(SAMPLES_PER_CATEGORY)
                .select(F.lit(c).alias("category"), "condition", "drugName", "rating",
                        F.regexp_extract("text_masked", snippet_re, 1).alias("snippet")))
        samples = part if samples is None else samples.unionByName(part)
    samples = samples.toPandas()
    samples["is_real_side_effect (fill y/n)"] = ""
    samples.to_csv(config.OUTPUTS_DIR / "side_effect_samples.csv", index=False)

    # 7) Print summary -------------------------------------------------------------
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print(f"\nReviews with >= 1 side effect: {100 * a['any_rate']:.1f}%   "
          f"avg rating with: {a['any_rw']:.2f}   without: {a['any_rwo']:.2f}")
    print("\n=== Side effects overall (distinct reviews per condition) ===")
    print(overall[["category", "mentions", "pct_of_reviews", "removed_by_rules_pct",
                   "avg_rating_with", "avg_rating_without", "rating_gap"]]
          .to_string(index=False))

    off = pairs[(pairs.category_a < pairs.category_b) & (pairs.reviews >= 100)]
    print("\n=== Strongest co-occurring pairs (>= 100 reviews, by lift) ===")
    print(off.sort_values("lift", ascending=False).head(10).to_string(index=False))

    print(f"\n=== Birth Control drugs (>= {MIN_DRUG_REVIEWS} reviews), top 10 by volume ===")
    show = ["drugName", "n_reviews", "avg_rating", "any_side_effect_pct", "top_side_effect",
            "Weight gain", "Depression / mood swings", "Irregular bleeding / spotting", "Acne / breakouts"]
    print(by_drug[by_drug.condition == "Birth Control"][show].head(10).to_string(index=False))
    print(f"\nDrug-condition pairs with >= {MIN_DRUG_REVIEWS} reviews: {len(by_drug):,}")

    rev.unpersist()
    df.unpersist()
    spark.stop()
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
