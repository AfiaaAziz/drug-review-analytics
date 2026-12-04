"""
08_score_validation.py
----------------------
Scores the hand-labelled validation files made by 07_make_validation_files.py
(no Spark needed).

  * Precision per category: of the dictionary's matches, how many are real
    side effects? (validation/precision_sample.csv, labels 1/0)
  * Recall, precision and F1 on 100 random reviews: how many of the side effects
    the labeller found did the dictionary also find? (validation/recall_sample.csv
    vs the hidden validation/recall_predictions.csv)
  * Agreement between the two labellers on the rows both labelled
    (percent agreement and Cohen's kappa), which shows how clear the task is.

95% intervals are Wilson intervals. With 12 matches per category, a single
category's precision is uncertain (interval about +/- 25 points); the overall
numbers are the reliable ones.

Output: outputs/side_effect_validation_precision.csv   per category + overall
        outputs/side_effect_validation_summary.csv     headline numbers
        outputs/side_effect_validation_errors.csv      missed / wrong categories (recall sample)

Run:  python src/08_score_validation.py
"""

import math
import re
import sys

import pandas as pd

import config

VALIDATION_DIR = config.PROJECT_ROOT / "validation"
Z = 1.96
YES, NO = {"1", "y", "yes", "true"}, {"0", "n", "no", "false"}


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def to_binary(value):
    s = str(value).strip().lower()
    if s.endswith(".0"):
        s = s[:-2]
    return 1 if s in YES else 0 if s in NO else None


def to_codes(value):
    """'4; 9', '4 9' or '4, 9' -> {4, 9};  '0' -> set();  empty -> None (not labelled)."""
    s = str(value).strip()
    if s in ("", "nan", "None"):
        return None
    codes = {int(float(x)) for x in re.split(r"[,;\s]+", s) if x}
    bad = codes - set(range(0, 24))
    if bad:
        raise SystemExit(f"ERROR: unknown side-effect code(s) {sorted(bad)} in {value!r} "
                         "(valid: 0-23, see validation/side_effect_codes.csv)")
    return codes - {0}


def cohen_kappa(a, b):
    """Kappa for two lists of 0/1 labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    prec_path = VALIDATION_DIR / "precision_sample.csv"
    rec_path = VALIDATION_DIR / "recall_sample.csv"
    pred_path = VALIDATION_DIR / "recall_predictions.csv"
    if not prec_path.exists():
        print("No validation files yet - run src/07_make_validation_files.py and label them.")
        return
    summary = []

    # 1) Precision ------------------------------------------------------------
    prec = pd.read_csv(prec_path, dtype=str, keep_default_na=False)
    prec["A"] = prec["label_A"].map(to_binary)
    prec["B"] = prec["label_B"].map(to_binary)
    prec["label"] = prec["A"].where(prec["A"].notna(), prec["B"])
    done = prec[prec["label"].notna()].copy()
    done["label"] = done["label"].astype(int)
    print(f"Precision sample: {len(done)} of {len(prec)} rows labelled")
    if len(done):
        rows = []
        for cat, g in done.groupby("category"):
            k, n = int(g["label"].sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"category": cat, "labelled": n, "real_side_effect": k,
                         "precision": k / n, "ci_low": lo, "ci_high": hi})
        k, n = int(done["label"].sum()), len(done)
        lo, hi = wilson(k, n)
        rows.append({"category": "ALL (micro)", "labelled": n, "real_side_effect": k,
                     "precision": k / n, "ci_low": lo, "ci_high": hi})
        per_cat = pd.DataFrame(rows).round(3)
        per_cat.to_csv(config.OUTPUTS_DIR / "side_effect_validation_precision.csv", index=False)
        summary += [{"metric": "precision (sample average, 12 per category)", "value": k / n,
                     "ci_low": lo, "ci_high": hi, "n": n}]
        print(per_cat.sort_values("precision").to_string(index=False))

        # The sample has the same number of rows per category, but common categories
        # (e.g. mood swings) have far more matches than rare ones (e.g. blood clots).
        # Weighting each category's precision by its share of all matches gives the
        # precision of the full output (stratified estimate, normal-approx. 95% CI).
        overall_path = config.OUTPUTS_DIR / "side_effect_overall.csv"
        if overall_path.exists():
            counts = pd.read_csv(overall_path)[["category", "mentions"]]
            cat = per_cat[per_cat["category"] != "ALL (micro)"].merge(counts, on="category")
            w = cat["mentions"] / cat["mentions"].sum()
            p_w = float((w * cat["precision"]).sum())
            se = math.sqrt(float((w ** 2 * cat["precision"] * (1 - cat["precision"])
                                  / cat["labelled"]).sum()))
            summary.append({"metric": "precision (weighted by category frequency)", "value": p_w,
                            "ci_low": max(0.0, p_w - Z * se), "ci_high": min(1.0, p_w + Z * se),
                            "n": n})
            print(f"\nPrecision weighted by how often each category is found: {p_w:.1%} "
                  f"[{p_w - Z * se:.1%}-{p_w + Z * se:.1%}]")

        both = prec[prec["A"].notna() & prec["B"].notna()]
        if len(both):
            a, b = both["A"].astype(int).tolist(), both["B"].astype(int).tolist()
            agree = sum(x == y for x, y in zip(a, b)) / len(a)
            kappa = cohen_kappa(a, b)
            summary += [{"metric": "labeller agreement (precision rows)", "value": agree, "n": len(a)},
                        {"metric": "Cohen's kappa (precision rows)", "value": kappa, "n": len(a)}]
            print(f"\nAgreement on {len(a)} rows labelled by both: {agree:.1%}, kappa {kappa:.2f}")

    # 2) Recall ------------------------------------------------------------------
    if rec_path.exists() and pred_path.exists():
        rec = pd.read_csv(rec_path, dtype=str, keep_default_na=False)
        pred = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
        rec = rec.merge(pred, on="uniqueID", how="left")
        codes = pd.read_csv(VALIDATION_DIR / "side_effect_codes.csv")
        name = dict(zip(codes["code"], codes["category"]))
        rec["A"] = rec["true_codes_A"].map(to_codes)
        rec["B"] = rec["true_codes_B"].map(to_codes)
        rec["truth"] = [a if a is not None else b for a, b in zip(rec["A"], rec["B"])]
        rec["pred"] = rec["predicted_codes"].map(lambda s: to_codes(s) or set())
        done = rec[rec["truth"].notna()]
        print(f"\nRecall sample: {len(done)} of {len(rec)} reviews labelled")
        if len(done):
            tp = sum(len(t & p) for t, p in zip(done["truth"], done["pred"]))
            n_true = sum(len(t) for t in done["truth"])
            n_pred = sum(len(p) for p in done["pred"])
            recall = tp / n_true if n_true else float("nan")
            precision = tp / n_pred if n_pred else float("nan")
            f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
            r_lo, r_hi = wilson(tp, n_true)
            p_lo, p_hi = wilson(tp, n_pred)
            any_true = [len(t) > 0 for t in done["truth"]]
            any_pred = [len(p) > 0 for p in done["pred"]]
            review_acc = sum(x == y for x, y in zip(any_true, any_pred)) / len(done)
            summary += [
                {"metric": "recall (side effects found / reported)", "value": recall,
                 "ci_low": r_lo, "ci_high": r_hi, "n": n_true},
                {"metric": "precision on random reviews", "value": precision,
                 "ci_low": p_lo, "ci_high": p_hi, "n": n_pred},
                {"metric": "F1 on random reviews", "value": f1, "n": len(done)},
                {"metric": "reviews correctly marked as with / without side effects",
                 "value": review_acc, "n": len(done)},
                {"metric": "share of reviews with >= 1 reported side effect (labeller)",
                 "value": sum(any_true) / len(done), "n": len(done)},
            ]
            print(f"  side effects reported by labeller: {n_true}, found by dictionary: {n_pred}, "
                  f"in both: {tp}")
            print(f"  recall {recall:.1%} [{r_lo:.1%}-{r_hi:.1%}]   precision {precision:.1%} "
                  f"[{p_lo:.1%}-{p_hi:.1%}]   F1 {f1:.3f}")
            errors = []
            for _, r in done.iterrows():
                for c in sorted(r["truth"] - r["pred"]):
                    errors.append({"row": r["row"], "error": "missed (false negative)",
                                   "category": name.get(c, c), "review": r["review"][:300]})
                for c in sorted(r["pred"] - r["truth"]):
                    errors.append({"row": r["row"], "error": "wrong (false positive)",
                                   "category": name.get(c, c), "review": r["review"][:300]})
            pd.DataFrame(errors, columns=["row", "error", "category", "review"]) \
              .to_csv(config.OUTPUTS_DIR / "side_effect_validation_errors.csv", index=False)

            both = rec[rec["A"].notna() & rec["B"].notna()]
            if len(both):
                jacc = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in zip(both["A"], both["B"])]
                summary.append({"metric": "labeller agreement (recall rows, mean Jaccard)",
                                "value": sum(jacc) / len(jacc), "n": len(jacc)})

    if summary:
        out = pd.DataFrame(summary)
        out.to_csv(config.OUTPUTS_DIR / "side_effect_validation_summary.csv", index=False)
        print("\n=== Summary ===")
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
