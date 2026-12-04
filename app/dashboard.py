"""
dashboard.py - Streamlit dashboard for the Patient Drug Review Analytics project.

Reads only the small result files in outputs/ (written by the Spark pipeline,
see run_all.py) and the exported live model, so it starts in seconds and does
not need Spark or Java.

Run from the project root:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "src"))
from live_scorer import LABEL_MIXED, LABEL_NEGATIVE, LABEL_POSITIVE, LiveModel  # noqa: E402
from side_effect_dictionary import SIDE_EFFECTS, find_side_effects  # noqa: E402

st.set_page_config(page_title="Drug Review Analytics", layout="wide")

# ---------------------------------------------------------------------------
# Visual style: one validated categorical order, one sequential hue (blue),
# one diverging pair (blue <-> red, grey midpoint), quiet grid and axes.
# ---------------------------------------------------------------------------
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
NEUTRAL = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = [[0.0, "#f3f8fe"], [0.15, "#cce3fd"], [0.35, "#9dc8f7"], [0.55, "#519ced"],
       [0.75, "#2370cd"], [1.0, "#0e3d7e"]]
DIV = [[0.0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#b3282a"]]
VS_COLORS = {"higher": BLUE, "no clear difference": NEUTRAL, "lower": ORANGE}
SENT_COLORS = {"Negative": RED, "Neutral": NEUTRAL, "Positive": BLUE}

_axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, showline=True,
             tickfont=dict(color=INK2), title_font=dict(color=INK2))
pio.templates["viz"] = go.layout.Template(layout=dict(
    font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK, size=13),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=CAT,
    xaxis=_axis, yaxis=_axis,
    legend=dict(font=dict(color=INK2), orientation="h", yanchor="bottom", y=1.02, x=0,
                title_text=""),
    hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS),
    margin=dict(l=10, r=20, t=60, b=10), bargap=0.3, barcornerradius=4,
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
))
pio.templates.default = "viz"


def show(fig, data=None, height=None, key=None):
    """Plot + an expandable table with the same numbers (never hover-only)."""
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, width="stretch", key=key)
    if data is not None:
        with st.expander("Show data"):
            st.dataframe(data, hide_index=True, width="stretch")


@st.cache_data
def load(name):
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def need(*names):
    """Load files; show which pipeline step to run if one is missing."""
    frames = [load(n) for n in names]
    missing = [n for n, f in zip(names, frames) if f is None]
    if missing:
        st.warning(f"Missing {', '.join(missing)} - run the pipeline first (`python run_all.py`).")
        return None
    return frames if len(frames) > 1 else frames[0]


@st.cache_resource
def live_model():
    w, m = OUT / "live_model_weights.csv", OUT / "live_model_meta.json"
    return LiveModel(w, m) if w.exists() and m.exists() else None


def pct(x):
    return f"{x:.1f}%"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Drug Review Analytics")
    st.caption("CS323 Big Data · Afia Aziz (231561) · Zumer Dhillun (231597)")
    st.markdown(
        "**Data:** ~215k patient reviews from Drugs.com (UCI Drug Review Dataset, "
        "Gräßer et al., 2018), 2008–2017.\n\n"
        "**Processing:** Apache Spark 3.5 (PySpark, MLlib) on HDFS input; this "
        "dashboard reads the pipeline's result tables.")
    st.info("Reviews are personal opinions of self-selected patients. Nothing here is "
            "medical advice or evidence that one drug works better than another.", icon="ℹ️")

tabs = st.tabs(["Overview", "Models", "Topics", "Side effects", "Drug comparison",
                "Trends", "Live analyzer", "About & ethics"])

# ===========================================================================
# 1. Overview
# ===========================================================================
with tabs[0]:
    res = need("data_quality.csv", "split_sizes.csv", "eda_rating_distribution.csv",
               "eda_reviews_per_year.csv", "eda_top_conditions.csv")
    if res:
        dq, split, ratings, years, conds = res
        q = dict(zip(dq["step"], dq["rows"]))
        c = st.columns(4)
        c[0].metric("Raw reviews", f"{q['raw_total_rows']:,}")
        c[1].metric("After cleaning", f"{q['after_drop_duplicate_ids']:,}",
                    f"-{q['raw_total_rows'] - q['after_drop_duplicate_ids']:,} rows",
                    delta_color="off")
        c[2].metric("Train / test after de-duplication",
                    f"{split['train_after'][0]:,} / {split['test_after'][0]:,}")
        c[3].metric("Years covered", f"{int(years['year'].min())}–{int(years['year'].max())}")

        left, right = st.columns(2)
        with left:
            steps = dq[~dq["step"].isin(["rows_with_unparsed_date", "raw_train_rows",
                                         "raw_test_rows"])].copy()
            steps["step"] = steps["step"].str.replace("_", " ")
            fig = go.Figure(go.Bar(x=steps["rows"], y=steps["step"], orientation="h",
                                   marker_color=BLUE, hovertemplate="%{y}: %{x:,} rows<extra></extra>"))
            fig.update_layout(title="Rows after each cleaning step",
                              yaxis=dict(autorange="reversed"),
                              xaxis=dict(range=[steps["rows"].min() * 0.98, steps["rows"].max() * 1.005]))
            show(fig, dq, height=300, key="dq")
        with right:
            r = ratings.copy()
            r["sentiment"] = np.select([r["rating"] <= 4, r["rating"] <= 6],
                                       ["Negative", "Neutral"], "Positive")
            fig = go.Figure()
            for s in ["Negative", "Neutral", "Positive"]:
                d = r[r["sentiment"] == s]
                fig.add_bar(x=d["rating"], y=d["count"], name=f"{s} ({d['rating'].min()}–{d['rating'].max()})",
                            marker_color=SENT_COLORS[s],
                            hovertemplate="Rating %{x}: %{y:,} reviews<extra></extra>")
            fig.update_layout(title="Rating distribution and the 3 sentiment classes",
                              xaxis=dict(dtick=1, title="Rating"), yaxis_title="Reviews")
            show(fig, r, height=300, key="ratings")

        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Bar(x=years["year"], y=years["reviews"], marker_color=BLUE,
                                   hovertemplate="%{x}: %{y:,} reviews<extra></extra>"))
            fig.update_layout(title="Reviews per year (all rows)", xaxis=dict(dtick=1))
            show(fig, years, height=300, key="years")
        with right:
            top = conds.head(15)
            fig = go.Figure(go.Bar(x=top["reviews"], y=top["condition"], orientation="h",
                                   marker_color=BLUE, customdata=top[["drugs", "avg_rating"]],
                                   hovertemplate="%{y}: %{x:,} reviews, %{customdata[0]} drugs, "
                                                 "avg rating %{customdata[1]}<extra></extra>"))
            fig.update_layout(title="15 most-reviewed conditions", yaxis=dict(autorange="reversed"))
            show(fig, conds, height=420, key="conds")

# ===========================================================================
# 2. Models
# ===========================================================================
with tabs[1]:
    st.subheader("Predicting the rating from the review text (Spark MLlib)")
    res = need("model_metrics.csv", "model_metrics_with_duplicates.csv", "split_sizes.csv",
               "split_sizes_with_duplicates.csv")
    if res:
        clean_m, dup_m, s_clean, s_dup = res
        leak = load("leakage_check.csv")
        overlap = (f"**{leak['test_overlap_pct'][0]:.1f}%** of test reviews "
                   f"({leak['test_texts_also_in_train'][0]:,} of {leak['test_reviews'][0]:,})"
                   if leak is not None else "many test reviews")
        st.markdown(
            "**Data leakage found and fixed.** Drugs.com lists the same review under the brand "
            f"and the generic name, so {overlap} had a text that also appeared in the "
            "training data. The first results were inflated; after de-duplicating and removing "
            "test texts seen in training, the honest scores are much lower.")
        both = pd.concat([dup_m.assign(split="With duplicates (leaky)"),
                          clean_m.assign(split="De-duplicated (honest)")])
        both = both[both["model"] != "Baseline (majority class)"]
        metric = st.radio("Metric", ["accuracy", "macro_f1"], horizontal=True, key="leak_metric",
                          format_func=lambda m: {"accuracy": "Accuracy", "macro_f1": "Macro F1"}[m])
        fig = go.Figure()
        for i, sp in enumerate(["With duplicates (leaky)", "De-duplicated (honest)"]):
            d = both[both["split"] == sp]
            fig.add_bar(x=d["model"], y=d[metric], name=sp, marker_color=CAT[i],
                        hovertemplate="%{x}: %{y:.3f}<extra>" + sp + "</extra>")
        fig.update_layout(title=f"{'Accuracy' if metric == 'accuracy' else 'Macro F1'} "
                                "before and after removing the leakage (baseline models)",
                          yaxis=dict(range=[0, 1]), bargap=0.35, bargroupgap=0.08)
        show(fig, both, height=360, key="leak")
        sizes = pd.concat([s_dup, s_clean])
        st.dataframe(sizes, hide_index=True)

    st.divider()
    res = need("final_model_metrics.csv", "final_per_class_metrics.csv",
               "final_confusion_matrices.csv")
    if res:
        fm, fpc, fcm = res
        st.markdown(
            "**Tuned models (test set).** Features and hyper-parameters were chosen on a "
            "validation split of the training data (TrainValidationSplit, macro F1); the test set "
            "was used once. Ratings 5–6 (Neutral) are mixed reviews and are hard for every model.")
        base = fm.loc[fm["model"] == "Baseline (majority class)", "accuracy"].iloc[0]
        models = fm[fm["model"] != "Baseline (majority class)"]
        fig = go.Figure()
        for i, (col, name) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
                                         ("weighted_f1", "Weighted F1")]):
            fig.add_bar(x=models["model"], y=models[col], name=name, marker_color=CAT[i],
                        hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>")
        fig.add_hline(y=base, line=dict(color=INK2, width=1.5),
                      annotation_text=f"majority baseline accuracy {base:.3f}",
                      annotation_position="top left", annotation_font_color=INK2)
        fig.update_layout(title="Tuned 3-class models on the test set", yaxis=dict(range=[0, 1]))
        show(fig, fm, height=380, key="final")
        best = models.sort_values("val_macro_f1").iloc[-1]
        st.caption(f"The saved 3-class model is {best['model'].replace(' (tuned)', '')}: it had the "
                   f"best validation macro F1 ({best['val_macro_f1']:.3f}). A model with higher "
                   "accuracy can still recognise Neutral reviews less often, because accuracy alone "
                   f"rewards predicting 'Positive' (the baseline already reaches {base:.1%}).")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for i, m in enumerate(fpc["model"].unique()):
                d = fpc[fpc["model"] == m]
                fig.add_bar(x=d["class"], y=d["f1"], name=m, marker_color=CAT[i],
                            hovertemplate="%{x}: F1 %{y:.3f}<extra>" + m + "</extra>")
            fig.update_layout(title="F1 per class", yaxis=dict(range=[0, 1]))
            show(fig, fpc, height=360, key="pc")
        with right:
            m = st.selectbox("Confusion matrix of", fcm["model"].unique(), key="cm_model")
            d = fcm[fcm["model"] == m].pivot(index="label", columns="prediction", values="count") \
                .reindex(index=[0, 1, 2], columns=[0, 1, 2]).fillna(0)
            share = d.div(d.sum(axis=1), axis=0)
            names = ["Negative", "Neutral", "Positive"]
            fig = go.Figure(go.Heatmap(
                z=share.values, x=names, y=names, colorscale=SEQ, zmin=0, zmax=1,
                text=[[f"{share.values[i][j]:.0%}<br>{int(d.values[i][j]):,}" for j in range(3)]
                      for i in range(3)],
                texttemplate="%{text}", xgap=2, ygap=2, colorbar=dict(title="share of row"),
                hovertemplate="true %{y}, predicted %{x}: %{text}<extra></extra>"))
            fig.update_layout(title="Rows = true class, columns = prediction",
                              yaxis=dict(autorange="reversed", title="True"),
                              xaxis=dict(title="Predicted", side="bottom"))
            table = d.astype(int).rename(index=dict(enumerate(names)), columns=dict(enumerate(names)))
            table = table.rename_axis(index="true \\ predicted", columns=None).reset_index()
            show(fig, table, height=360, key="cm")

    st.divider()
    res = need("live_model_metrics.csv", "live_model_band_selection.csv", "final_regression_metrics.csv")
    if res:
        lm, bands, reg = res
        st.markdown(
            "**Binary model (used in the live analyzer).** Positive (7–10) vs Negative (1–4) is far "
            "more reliable. A 'mixed' band of the predicted probability was tested as a way to find "
            "Neutral reviews; the band was chosen on validation data, but it does **not** beat the "
            "3-class model, so the analyzer only shows it as 'uncertain'.")
        c = st.columns(4)
        b = lm.iloc[0]
        c[0].metric("Binary accuracy (test)", f"{b['accuracy']:.3f}")
        c[1].metric("Binary ROC-AUC (test)", f"{b['roc_auc']:.3f}")
        rm = dict(zip(reg["model"] + "|" + reg["metric"], reg["value"]))
        lin = [k for k in rm if k.startswith("Linear") and k.endswith("|rmse")][0].split("|")[0]
        c[2].metric("Rating regression RMSE (1–10)", f"{rm[lin + '|rmse']:.2f}",
                    f"baseline {rm['Baseline (mean rating)|rmse']:.2f}", delta_color="off")
        c[3].metric("Rating regression R²", f"{rm[lin + '|r2']:.3f}")
        with st.expander("Binary / band / regression tables"):
            st.dataframe(lm, hide_index=True)
            st.dataframe(bands, hide_index=True)
            st.dataframe(reg, hide_index=True)

    words = load("top_words_by_sentiment.csv")
    if words is not None:
        st.markdown("**Words with the largest weight per class** (tuned Logistic Regression)")
        cols = st.columns(3)
        for col, s in zip(cols, ["Negative", "Neutral", "Positive"]):
            d = words[words["sentiment"] == s].head(12)
            fig = go.Figure(go.Bar(x=d["weight"], y=d["term"], orientation="h",
                                   marker_color=SENT_COLORS[s],
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_layout(title=s, yaxis=dict(autorange="reversed"), margin=dict(t=40))
            with col:
                show(fig, height=380, key=f"words_{s}")

    with st.expander("Tuning details (validation results)"):
        for name in ("tuning_feature_experiment.csv", "tuning_grid_results.csv"):
            d = load(name)
            if d is not None:
                st.caption(name)
                st.dataframe(d, hide_index=True, width="stretch")

# ===========================================================================
# 3. Topics
# ===========================================================================
with tabs[2]:
    st.subheader("Main topics per condition (LDA, Spark MLlib)")
    res = need("lda_topic_summary.csv", "lda_topics.csv", "lda_k_selection.csv")
    if res:
        summ, terms, ksel = res
        conds = summ.groupby("condition")["prevalence_pct"].size().index.tolist()
        order = ksel.drop_duplicates("condition")["condition"].tolist()
        conds = [c for c in order if c in conds] + [c for c in conds if c not in order]
        c1, c2 = st.columns([2, 3])
        cond = c1.selectbox("Condition", conds, key="topic_cond")
        has_k5 = load("lda_topic_summary_k5.csv") is not None
        version = c2.radio("Number of topics",
                           ["k chosen on held-out data", "k = 5 (comparison)"] if has_k5
                           else ["k chosen on held-out data"], horizontal=True, key="topic_k")
        if version.startswith("k = 5"):
            summ, terms = load("lda_topic_summary_k5.csv"), load("lda_topics_k5.csv")
        s = summ[summ["condition"] == cond].sort_values("prevalence_pct", ascending=False)
        st.caption("Prevalence = average share of the topic over all reviews. Rating = average "
                   "rating weighted by how much of each review is about the topic. Topic names "
                   "are not produced by LDA; read the words and interpret them.")
        cols = st.columns(len(s))
        for col, (_, t) in zip(cols, s.iterrows()):
            d = terms[(terms["condition"] == cond) & (terms["topic_id"] == t["topic_id"])].head(10)
            fig = go.Figure(go.Bar(x=d["weight"], y=d["term"], orientation="h", marker_color=BLUE,
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            fig.update_layout(title=f"Topic {t['topic_id']} · {t['prevalence_pct']:.0f}% · "
                                    f"rating {t['weighted_avg_rating']:.1f}",
                              yaxis=dict(autorange="reversed"), xaxis=dict(showticklabels=False),
                              margin=dict(t=40, l=10, r=10))
            with col:
                show(fig, height=360, key=f"topic_{version}_{cond}_{t['topic_id']}")
        st.dataframe(s, hide_index=True, width="stretch")

        st.markdown("**How k was chosen.** Each condition's reviews were split 90/10; LDA was "
                    "trained on 90% for k = 3, 5, 7, 10 and scored on the unseen 10%. Lower "
                    "held-out perplexity = better fit to new reviews.")
        d = ksel[ksel["condition"] == cond]
        fig = go.Figure()
        for i, (col, name) in enumerate([("heldout_log_perplexity", "Held-out (unseen 10%)"),
                                         ("train_log_perplexity", "Training data")]):
            fig.add_scatter(x=d["k"], y=d[col], mode="lines+markers", name=name,
                            line=dict(color=CAT[i], width=2), marker=dict(size=9),
                            hovertemplate="k=%{x}: %{y:.3f}<extra>" + name + "</extra>")
        fig.update_layout(title=f"{cond}: log-perplexity by number of topics",
                          xaxis=dict(tickvals=[3, 5, 7, 10], title="k"),
                          yaxis_title="log-perplexity (lower is better)")
        show(fig, ksel, height=340, key="ksel")

# ===========================================================================
# 4. Side effects
# ===========================================================================
with tabs[3]:
    st.subheader("Side-effect mentions (dictionary of 23 categories + negation rules)")
    res = need("side_effect_overall.csv", "side_effect_by_condition.csv", "side_effect_cooccurrence.csv")
    if res:
        overall, by_cond, cooc = res
        st.caption("A mention means the review uses words from the category, e.g. 'gained 20 lbs'. "
                   "Negated phrases ('no nausea') and improvements ('cleared my acne') are not "
                   "counted, nor words that name the condition being treated ('anxiety' in an "
                   "Anxiety review). Mentions are not confirmed side effects.")
        left, right = st.columns(2)
        o = overall.sort_values("pct_of_reviews")
        with left:
            fig = go.Figure(go.Bar(x=o["pct_of_reviews"], y=o["category"], orientation="h",
                                   marker_color=BLUE, customdata=o[["mentions", "removed_by_rules_pct"]],
                                   hovertemplate="%{y}: %{x:.1f}% of reviews (%{customdata[0]:,})<br>"
                                                 "negation/improvement rules removed "
                                                 "%{customdata[1]}% of raw matches<extra></extra>"))
            fig.update_layout(title="% of reviews mentioning each category", xaxis_ticksuffix="%")
            show(fig, overall, height=620, key="se_overall")
        with right:
            g = overall.sort_values("rating_gap")
            fig = go.Figure(go.Bar(
                x=g["rating_gap"], y=g["category"], orientation="h",
                marker_color=[RED if v < 0 else BLUE for v in g["rating_gap"]],
                customdata=g[["avg_rating_with", "avg_rating_without"]],
                hovertemplate="%{y}: %{x:+.2f}<br>with %{customdata[0]}, without %{customdata[1]}"
                              "<extra></extra>"))
            fig.update_layout(title="Rating difference: reviews with vs without the mention",
                              xaxis_title="average rating difference")
            show(fig, height=620, key="se_gap")

        cats = overall.sort_values("pct_of_reviews", ascending=False)["category"].tolist()
        hm = by_cond.pivot(index="condition", columns="category", values="rate_pct") \
            .reindex(columns=cats)
        hm = hm.loc[by_cond.groupby("condition")["n_reviews"].first().sort_values(ascending=False).index]
        fig = go.Figure(go.Heatmap(
            z=hm.values, x=hm.columns, y=hm.index, colorscale=SEQ, xgap=2, ygap=2,
            colorbar=dict(title="% of reviews"),
            hovertemplate="%{y} · %{x}: %{z:.1f}% of reviews<extra></extra>"))
        fig.update_layout(title="Mention rate by condition (blank = the category is the condition "
                                "itself, not counted)",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        show(fig, by_cond, height=620, key="se_heat")

        st.markdown("**Which side effects are mentioned together?** Lift = how much more often "
                    "two categories appear in the same review than if they were independent "
                    "(1 = independent). Only pairs with at least 30 reviews are coloured.")
        c = cooc.copy()
        c["log2_lift"] = np.where((c["category_a"] != c["category_b"]) & (c["reviews"] >= 30),
                                  np.log2(c["lift"]), np.nan)
        lift = c.pivot(index="category_a", columns="category_b", values="log2_lift") \
            .reindex(index=cats, columns=cats)
        raw = c.pivot(index="category_a", columns="category_b", values="lift").reindex(index=cats, columns=cats)
        n = c.pivot(index="category_a", columns="category_b", values="reviews").reindex(index=cats, columns=cats)
        lim = float(np.nanmax(np.abs(lift.values)))
        fig = go.Figure(go.Heatmap(
            z=lift.values, x=cats, y=cats, colorscale=DIV, zmid=0, zmin=-lim, zmax=lim,
            customdata=np.dstack([raw.values, n.values]), xgap=2, ygap=2,
            colorbar=dict(title="lift", tickvals=[-2, -1, 0, 1, 2],
                          ticktext=["0.25", "0.5", "1", "2", "4"]),
            hovertemplate="%{y} + %{x}<br>lift %{customdata[0]:.2f}, %{customdata[1]:,} reviews"
                          "<extra></extra>"))
        fig.update_layout(title="Co-occurrence of side-effect mentions (red = together more often)",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        top_pairs = cooc[(cooc["category_a"] < cooc["category_b"]) & (cooc["reviews"] >= 100)] \
            .sort_values("lift", ascending=False)
        show(fig, top_pairs, height=720, key="se_cooc")

    with st.expander("The dictionary and the manual precision check"):
        d = load("side_effect_dictionary.csv")
        if d is not None:
            st.dataframe(d, hide_index=True, width="stretch")
        s = load("side_effect_samples.csv")
        if s is not None:
            st.caption("Random matched sentences per category, labelled by hand to measure precision "
                       "(NEG / IMP mark text hidden by the negation / improvement rules).")
            st.dataframe(s, hide_index=True, width="stretch")

# ===========================================================================
# 5. Drug comparison
# ===========================================================================
with tabs[4]:
    st.subheader("Comparing drugs for the same condition")
    res = need("drug_comparison.csv", "condition_summary.csv", "drug_product_groups.csv")
    if res:
        dc, cs, groups = res
        c1, c2, c3 = st.columns([3, 2, 2])
        cond = c1.selectbox("Condition", cs["condition"].tolist(), key="dc_cond")
        all_listings = c2.toggle("Show brand and generic listings separately", value=False,
                                 help="Drugs.com lists one review under both names; by default "
                                      "each product is shown once.")
        n_max = int(dc.loc[dc["condition"] == cond, "n_reviews"].max())
        min_n = c3.slider("Minimum reviews per drug", 30, max(30, min(n_max, 500)), 30, step=10,
                          key="dc_min")
        d = dc[(dc["condition"] == cond) & (dc["n_reviews"] >= min_n)]
        if not all_listings:
            d = d[d["is_representative"]]
        d = d.sort_values("avg_rating")
        row = cs[cs["condition"] == cond].iloc[0]
        avg = row["condition_avg_rating"]
        c = st.columns(4)
        c[0].metric("Drugs compared", len(d))
        c[1].metric("Reviews (condition)", f"{int(row['condition_reviews']):,}")
        c[2].metric("Average rating (condition)", f"{avg:.2f}")
        c[3].metric("Reviews mentioning a side effect", pct(row["condition_side_effect_pct"]))

        fig = go.Figure()
        for label, color in VS_COLORS.items():
            x = d[d["vs_condition"] == label]
            if x.empty:
                continue
            fig.add_scatter(
                x=x["avg_rating"], y=x["drugName"], mode="markers", name=f"{label} than average"
                if label != "no clear difference" else label,
                marker=dict(size=10, color=color, line=dict(color="#ffffff", width=2)),
                error_x=dict(type="data", symmetric=False, array=x["ci_high"] - x["avg_rating"],
                             arrayminus=x["avg_rating"] - x["ci_low"], color=color, thickness=2, width=0),
                customdata=x[["ci_low", "ci_high", "n_reviews", "pct_positive"]],
                hovertemplate="%{y}<br>avg %{x:.2f} (95% CI %{customdata[0]:.2f}–%{customdata[1]:.2f})"
                              "<br>%{customdata[2]:,} reviews, %{customdata[3]:.0f}% positive"
                              "<extra></extra>")
        fig.add_vline(x=avg, line=dict(color=INK2, width=1.5),
                      annotation_text=f"condition average {avg:.2f}", annotation_font_color=INK2)
        fig.update_layout(title=f"{cond}: average rating with 95% confidence interval",
                          xaxis=dict(range=[1, 10.2], title="Average rating (1–10)"),
                          yaxis=dict(categoryorder="array", categoryarray=d["drugName"].tolist()))
        show(fig, height=max(320, 32 * len(d) + 140), key="ci")
        st.caption("A drug is 'higher' or 'lower' only if its whole interval is above or below the "
                   "condition average. With many drugs, a few such differences can appear by chance.")

        st.markdown("**Rating vs side-effect mentions** (bubble size = number of reviews)")
        se_avg = row["condition_side_effect_pct"]
        fig = go.Figure()
        for label, color in VS_COLORS.items():
            x = d[d["vs_condition"] == label]
            if x.empty:
                continue
            fig.add_scatter(
                x=x["side_effect_pct"], y=x["avg_rating"], mode="markers", name=label,
                marker=dict(size=np.clip(np.sqrt(x["n_reviews"]) * 1.2, 9, 60), color=color,
                            opacity=0.85, line=dict(color="#ffffff", width=2)),
                text=x["drugName"], customdata=x[["n_reviews", "top_side_effect"]],
                hovertemplate="%{text}<br>rating %{y:.2f}, side-effect mentions %{x:.0f}%"
                              "<br>%{customdata[0]:,} reviews · most mentioned: %{customdata[1]}"
                              "<extra></extra>")
        fig.add_hline(y=avg, line=dict(color=AXIS, width=1))
        fig.add_vline(x=se_avg, line=dict(color=AXIS, width=1))
        for xa, ya, txt in [(0.01, 0.99, "higher rating · fewer mentions"),
                            (0.99, 0.99, "higher rating · more mentions"),
                            (0.01, 0.01, "lower rating · fewer mentions"),
                            (0.99, 0.01, "lower rating · more mentions")]:
            fig.add_annotation(x=xa, y=ya, xref="paper", yref="paper", text=txt, showarrow=False,
                               xanchor="left" if xa < 0.5 else "right",
                               yanchor="top" if ya > 0.5 else "bottom", font=dict(color=INK2, size=11))
        fig.update_layout(xaxis=dict(title="% of reviews mentioning a side effect", ticksuffix="%"),
                          yaxis=dict(title="Average rating"),
                          title="Lines = condition averages")
        show(fig, height=520, key="quad")

        se = load("side_effect_by_drug.csv")
        if se is not None:
            cats = [c for c in SIDE_EFFECTS if c in se.columns]
            p = se[(se["condition"] == cond) & se["drugName"].isin(d["drugName"])] \
                .set_index("drugName").reindex(d["drugName"][::-1])[cats]
            p = p.loc[:, p.notna().any()]
            p = p[p.mean().sort_values(ascending=False).index]
            fig = go.Figure(go.Heatmap(
                z=p.values, x=p.columns, y=p.index, colorscale=SEQ, xgap=2, ygap=2,
                colorbar=dict(title="% of reviews"),
                hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>"))
            fig.update_layout(title=f"{cond}: side-effect profile per drug (% of the drug's reviews)",
                              xaxis=dict(tickangle=-40))
            show(fig, height=max(360, 28 * len(p) + 220), key="profile")

        table = d.sort_values("avg_rating", ascending=False)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download this table (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"drug_comparison_{cond.replace(' ', '_')}.csv", mime="text/csv")
        g = groups[groups["condition"] == cond]
        if not g.empty:
            with st.expander(f"Brand / generic listings merged for {cond} ({len(g)} pairs)"):
                st.dataframe(g, hide_index=True, width="stretch")

# ===========================================================================
# 6. Trends
# ===========================================================================
with tabs[5]:
    st.subheader("Trends 2008–2017")
    res = need("trends_overall_year.csv", "trends_condition_year.csv", "trends_drug_year.csv")
    if res:
        ty, tc, td = res
        st.caption("Each review text counted once per condition. Years with fewer than 10 reviews "
                   "are left out. Reviews got longer over time, and longer reviews mention more side "
                   "effects, so a rising side-effect share is not proof that drugs got worse.")
        cols = st.columns(3)
        for col, (m, title, color) in zip(cols, [
                ("avg_rating", "Average rating", BLUE),
                ("side_effect_pct", "% mentioning a side effect", ORANGE),
                ("avg_words_per_review", "Words per review", CAT[2])]):
            fig = go.Figure(go.Scatter(x=ty["year"], y=ty[m], mode="lines+markers",
                                       line=dict(color=color, width=2), marker=dict(size=8),
                                       customdata=ty["n_reviews"],
                                       hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra></extra>"))
            fig.update_layout(title=title, xaxis=dict(dtick=2))
            with col:
                show(fig, height=280, key=f"trend_{m}")
        with st.expander("Show data"):
            st.dataframe(ty, hide_index=True, width="stretch")

        metrics = {"avg_rating": "Average rating", "pct_positive": "% positive",
                   "side_effect_pct": "% mentioning a side effect",
                   "avg_words_per_review": "Words per review", "n_reviews": "Reviews"}
        top8 = tc.groupby("condition")["n_reviews"].sum().sort_values(ascending=False).head(8).index.tolist()
        color_of = {c: CAT[i] for i, c in enumerate(top8)}   # colour follows the condition
        c1, c2 = st.columns([3, 2])
        chosen = c1.multiselect("Conditions (up to 4)", top8, default=top8[:3], max_selections=4,
                                key="trend_conds")
        m = c2.selectbox("Measure", list(metrics), format_func=metrics.get, key="trend_metric")
        fig = go.Figure()
        for cnd in chosen:
            x = tc[tc["condition"] == cnd]
            fig.add_scatter(x=x["year"], y=x[m], mode="lines+markers", name=cnd,
                            line=dict(color=color_of[cnd], width=2), marker=dict(size=8),
                            customdata=x["n_reviews"],
                            hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra>" + cnd + "</extra>")
        fig.update_layout(title=f"{metrics[m]} by year", xaxis=dict(dtick=1))
        show(fig, tc[tc["condition"].isin(chosen)], height=380, key="trend_cond")

        dcmp = load("drug_comparison.csv")
        c1, c2 = st.columns([2, 3])
        cnd = c1.selectbox("Drugs of condition", top8, key="trend_drug_cond")
        reps = dcmp[(dcmp["condition"] == cnd) & dcmp["is_representative"]] \
            .sort_values("n_reviews", ascending=False)["drugName"].head(8).tolist() \
            if dcmp is not None else []
        drug_color = {dname: CAT[i] for i, dname in enumerate(reps)}
        drugs = c2.multiselect("Drugs (8 most-reviewed products, up to 4)", reps, default=reps[:3],
                               max_selections=4, key="trend_drugs")
        fig = go.Figure()
        for dname in drugs:
            x = td[(td["condition"] == cnd) & (td["drugName"] == dname)]
            fig.add_scatter(x=x["year"], y=x[m], mode="lines+markers", name=dname,
                            line=dict(color=drug_color[dname], width=2), marker=dict(size=8),
                            customdata=x["n_reviews"],
                            hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra>" + dname + "</extra>")
        fig.update_layout(title=f"{cnd}: {metrics[m].lower()} by year", xaxis=dict(dtick=1))
        show(fig, td[(td["condition"] == cnd) & td["drugName"].isin(drugs)], height=380, key="trend_drug")

# ===========================================================================
# 7. Live analyzer
# ===========================================================================
EXAMPLES = {
    "(type your own)": "",
    "Example 1 (made up)": "I have been on this pill for 3 months. My acne cleared up but I gained "
                           "15 pounds and my mood swings are terrible. Not sure I will stay on it.",
    "Example 2 (made up)": "This medicine changed my life. No side effects at all, I finally sleep "
                           "through the night and feel like myself again.",
    "Example 3 (made up)": "Worst experience ever. Severe nausea and headaches from the first day, "
                           "and it did nothing for my pain. Would not recommend.",
}

with tabs[6]:
    st.subheader("Live review analyzer")
    st.warning("For demonstration only. The model learnt patterns from past reviews; it does not "
               "know anything about the drug or the patient and must not be used for medical "
               "decisions. Text you type is processed in memory and not stored.", icon="⚠️")
    model = live_model()
    if model is None:
        st.info("Live model files not found - run step 06 (`python run_all.py --only 06`).")
    else:
        conds_list = load("eda_top_conditions.csv")
        c1, c2 = st.columns([2, 2])
        ex = c1.selectbox("Start from", list(EXAMPLES), key="live_example")
        cond = c2.selectbox("Condition (optional, used for side-effect rules)",
                            ["(not specified)"] + (conds_list["condition"].head(50).tolist()
                                                   if conds_list is not None else []),
                            key="live_cond")
        text = st.text_area("Review text", value=EXAMPLES[ex], height=140, key=f"live_text_{ex}")
        if text.strip():
            r = model.predict(text)
            se_found = find_side_effects(text, None if cond == "(not specified)" else cond)
            meta = model.meta
            c = st.columns(3)
            icon = {LABEL_POSITIVE: "🟦", LABEL_NEGATIVE: "🟥", LABEL_MIXED: "⬜"}[r["label"]]
            c[0].metric("Predicted sentiment", f"{icon} {r['label']}")
            c[1].metric("P(positive)", f"{r['p_positive']:.2f}")
            c[2].metric("Predicted rating (1–10)", f"{r['rating']:.1f}")
            if r["known_terms"] < 3:
                st.warning(f"Only {r['known_terms']} word(s) of this text carry weight in the model, "
                           "so the prediction is mostly the model's default and not reliable.")
            low, high = meta["mixed_band"]
            fig = go.Figure()
            fig.add_vrect(x0=low, x1=high, fillcolor="#efefef", line_width=0,
                          annotation_text="uncertain", annotation_position="top",
                          annotation_font_color=INK2)
            fig.add_bar(x=[r["p_positive"]], y=["P(positive)"], orientation="h", width=0.4,
                        marker_color=BLUE if r["p_positive"] >= 0.5 else RED,
                        hovertemplate="%{x:.3f}<extra></extra>")
            fig.update_layout(xaxis=dict(range=[0, 1], dtick=0.1), height=150,
                              margin=dict(t=30, b=10), showlegend=False)
            st.plotly_chart(fig, theme=None, width="stretch", key="live_p")

            left, right = st.columns(2)
            with left:
                top = r["contributions"][:12]
                if top:
                    t = pd.DataFrame(top, columns=["term", "effect"]).iloc[::-1]
                    fig = go.Figure(go.Bar(
                        x=t["effect"], y=t["term"], orientation="h",
                        marker_color=[BLUE if v > 0 else RED for v in t["effect"]],
                        hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
                    fig.update_layout(title="Words that moved the prediction "
                                            "(blue = towards positive, red = towards negative)",
                                      xaxis_title="effect on log-odds")
                    show(fig, height=max(260, 30 * len(t) + 120), key="live_words")
            with right:
                st.markdown("**Side-effect mentions found**")
                if se_found:
                    st.dataframe(pd.DataFrame(list(se_found.items()),
                                              columns=["category", "matched words"]),
                                 hide_index=True, width="stretch")
                else:
                    st.write("None found (negated phrases like 'no nausea' are ignored).")
            st.caption(f"Binary model test accuracy {meta['test_binary_accuracy']:.3f}, ROC-AUC "
                       f"{meta['test_binary_roc_auc']:.3f}. P(positive) between {low} and {high} "
                       "is shown as 'Mixed / neutral': the model is unsure.")

# ===========================================================================
# 8. About & ethics
# ===========================================================================
with tabs[7]:
    st.subheader("Method, limits and ethics")
    st.markdown("""
**Pipeline (Apache Spark 3.5).** Raw CSVs (HDFS) → cleaning and Parquet → leakage check →
TF-IDF features and MLlib classifiers (tuned on validation data) → LDA topics per condition
(k chosen on held-out data) → dictionary side-effect extraction → drug comparison with 95%
confidence intervals → this dashboard.

**Privacy.**
- The reviews are public and contain no names, but they describe health, sex, mental
  health and drug use, which is sensitive information. Free text can still identify a
  person (rare conditions, places, dates, family details).
- We use the data only in aggregate, show only short excerpts, and do not try to link
  reviews to people.
- Text typed in the live analyzer is not saved.

**Ethical and validity limits.**
- *Self-selection:* people with very good or very bad experiences are more likely to
  write a review. Ratings measure satisfaction, not how well a drug works. For example,
  opioids and sedatives get some of the highest ratings.
- *No clinical context:* dose, other medicines, diagnosis and duration are unknown or
  unverified.
- *Duplicates:* the same review is listed under brand and generic names. We
  de-duplicated it for modelling and grouped the listings for drug comparison.
- *Dictionary limits:* the side-effect extraction misses unusual wording and cannot
  always tell a past symptom from a new side effect. Precision was checked by hand on
  random samples.
- *Model limits:* the model can be wrong, especially for mixed (5–6) reviews, sarcasm
  and very short texts.
- *Many comparisons:* with hundreds of drugs, some "higher than average" results will
  appear by chance.

**Not medical advice.** Choosing or changing a medicine is a decision for a patient and
a clinician.
""")
