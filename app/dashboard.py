"""
dashboard.py - Streamlit dashboard for the Patient Drug Review Analytics project.

Reads only the small result files in outputs/ (written by the Spark pipeline,
see run_all.py) and the exported live model, so it starts in seconds and does
not need Spark or Java. Layout components (cards, KPI tiles, icons, CSS) live in
app/ui_components.py; this file holds the data logic and the charts.

Run from the project root (so .streamlit/config.toml is used):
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
sys.path.insert(0, str(ROOT / "app"))
from live_scorer import LiveModel  # noqa: E402
from side_effect_dictionary import SIDE_EFFECTS, find_side_effects  # noqa: E402
import ui_components as ui  # noqa: E402

st.set_page_config(page_title="MedPulse Analytics · Drug Reviews", page_icon=":material/ecg_heart:",
                   layout="wide", initial_sidebar_state="auto")
ui.inject_css()

# ---------------------------------------------------------------------------
# Chart style: one validated categorical order, one sequential hue (blue),
# one diverging pair (blue <-> red, grey midpoint), quiet grid and axes.
# ---------------------------------------------------------------------------
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
NEUTRAL = "#9c9c9c"
INK, INK2, GRID, AXIS = "#0F172A", "#64748B", "#E8EDF3", "#CBD5E1"
SEQ = [[0.0, "#f3f8fe"], [0.15, "#cce3fd"], [0.35, "#9dc8f7"], [0.55, "#519ced"],
       [0.75, "#2370cd"], [1.0, "#0e3d7e"]]
DIV = [[0.0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#b3282a"]]
VS_COLORS = {"higher": BLUE, "no clear difference": NEUTRAL, "lower": ORANGE}
SENT_COLORS = {"Negative": RED, "Neutral": NEUTRAL, "Positive": BLUE}
FONT = dict(family=ui.FONT_STACK, color=INK, size=13)

_axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, showline=True,
             tickfont=dict(color=INK2), title_font=dict(color=INK2))
pio.templates["viz"] = go.layout.Template(layout=dict(
    font=FONT, xaxis=dict(automargin=True, **_axis), yaxis=dict(automargin=True, **_axis),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=CAT,
    legend=dict(font=dict(color=INK2), orientation="h", yanchor="bottom", y=1.02, x=0,
                title_text=""),
    hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS, font_family=ui.FONT_STACK),
    margin=dict(l=10, r=20, t=36, b=10), bargap=0.3, barcornerradius=4,
))
pio.templates.default = "viz"


def style(fig):
    """
    Set the look directly on the figure. Streamlit's chart frontend does not
    apply every template setting (black-box test: grey plot background, and
    axis labels cut off because plotly.js turns `automargin` off by default).
    """
    fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=FONT)
    fig.update_xaxes(automargin=True, **_axis)
    fig.update_yaxes(automargin=True, **_axis)
    return fig


def show(fig, data=None, height=None, key=None, icon=None, subtitle=None, card=True):
    """
    A chart in a white card: the figure title becomes the card header, then the
    plot, then an expandable table with the same numbers (never hover-only).
    """
    title = fig.layout.title.text
    fig.update_layout(title=None, margin=dict(t=36))
    if height:
        fig.update_layout(height=height)

    def body():
        if title:
            ui.card_header(title, icon, subtitle)
        st.plotly_chart(style(fig), theme=None, width="stretch", key=key)
        if data is not None:
            with st.expander("Show data", icon=":material/table_view:"):
                st.dataframe(data, hide_index=True, width="stretch")

    if card:
        with ui.card(f"chart_{key}"):
            body()
    else:
        body()


@st.cache_data
def load(name):
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def need(*names):
    """Load files; show which pipeline step to run if one is missing."""
    frames = [load(n) for n in names]
    missing = [n for n, f in zip(names, frames) if f is None]
    if missing:
        st.warning(f"Missing {', '.join(missing)} - run the pipeline first (`python run_all.py`).",
                   icon=":material/error:")
        return None
    return frames if len(frames) > 1 else frames[0]


@st.cache_resource
def live_model():
    w, m = OUT / "live_model_weights.csv", OUT / "live_model_meta.json"
    return LiveModel(w, m) if w.exists() and m.exists() else None


def pct(x):
    return f"{x:.1f}%"


# ===========================================================================
# 1. Executive overview
# ===========================================================================
def page_overview():
    ui.hero("Executive overview", "215k patient reviews at a glance",
            "Dataset size, cleaning, ratings and the most-reviewed conditions, as processed by Spark.",
            "dashboard")
    res = need("data_quality.csv", "split_sizes.csv", "eda_rating_distribution.csv",
               "eda_reviews_per_year.csv", "eda_top_conditions.csv")
    if not res:
        return
    dq, split, ratings, years, conds = res
    q = dict(zip(dq["step"], dq["rows"]))
    removed = q["raw_total_rows"] - q["after_drop_duplicate_ids"]
    ui.kpi_row([
        ui.kpi_card("Raw reviews", f"{q['raw_total_rows']:,}", "blue", "database"),
        ui.kpi_card("After cleaning", f"{q['after_drop_duplicate_ids']:,}", "emerald", "cleaning_services",
                    badge=f"-{removed:,} rows removed"),
        ui.kpi_card("Train set", f"{split['train_after'][0]:,}", "sky", "model_training",
                    badge="de-duplicated"),
        ui.kpi_card("Test set", f"{split['test_after'][0]:,}", "amber", "fact_check",
                    badge="de-duplicated"),
        ui.kpi_card("Years covered", f"{int(years['year'].max()) - int(years['year'].min()) + 1}",
                    "red", "calendar_month",
                    badge=f"{int(years['year'].min())}–{int(years['year'].max())}"),
    ])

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
        show(fig, dq, height=300, key="dq", icon="filter_alt")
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
        show(fig, r, height=300, key="ratings", icon="star_half")

    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=years["year"], y=years["reviews"], marker_color=BLUE,
                               hovertemplate="%{x}: %{y:,} reviews<extra></extra>"))
        fig.update_layout(title="Reviews per year (all rows)", xaxis=dict(dtick=1))
        show(fig, years, height=320, key="years", icon="calendar_month")
    with right:
        top = conds.head(15)
        fig = go.Figure(go.Bar(x=top["reviews"], y=top["condition"], orientation="h",
                               marker_color=BLUE, customdata=top[["drugs", "avg_rating"]],
                               hovertemplate="%{y}: %{x:,} reviews, %{customdata[0]} drugs, "
                                             "avg rating %{customdata[1]}<extra></extra>"))
        fig.update_layout(title="15 most-reviewed conditions", yaxis=dict(autorange="reversed"))
        show(fig, conds, height=420, key="conds", icon="stethoscope")


# ===========================================================================
# 2. ML model benchmarks
# ===========================================================================
def page_models():
    ui.hero("ML model benchmarks", "Predicting the rating from the review text",
            "Spark MLlib classifiers on TF-IDF features: leakage check, tuned models, the live "
            "binary model and the words that drive each class.", "psychology")
    t1, t2, t3, t4 = st.tabs([":material/policy: 1. Data leakage impact",
                              ":material/model_training: 2. Tuned 3-class models",
                              ":material/tune: 3. Binary & regression",
                              ":material/text_fields: 4. Top predictive words"])

    with t1:
        res = need("model_metrics.csv", "model_metrics_with_duplicates.csv", "split_sizes.csv",
                   "split_sizes_with_duplicates.csv")
        if res:
            clean_m, dup_m, s_clean, s_dup = res
            leak = load("leakage_check.csv")
            overlap = (f"**{leak['test_overlap_pct'][0]:.1f}%** of test reviews "
                       f"({leak['test_texts_also_in_train'][0]:,} of {leak['test_reviews'][0]:,})"
                       if leak is not None else "many test reviews")
            st.info(
                "**Data leakage found and fixed.** Drugs.com lists the same review under the brand "
                f"and the generic name, so {overlap} had a text that also appeared in the "
                "training data. The first results were inflated; after de-duplicating and removing "
                "test texts seen in training, the honest scores are much lower.", icon=":material/policy:")
            both = pd.concat([dup_m.assign(split="With duplicates (leaky)"),
                              clean_m.assign(split="De-duplicated (honest)")])
            both = both[both["model"] != "Baseline (majority class)"]
            with ui.card("leak"):
                metric = st.radio("Metric", ["accuracy", "macro_f1"], horizontal=True,
                                  key="leak_metric",
                                  format_func=lambda m: {"accuracy": "Accuracy", "macro_f1": "Macro F1"}[m])
                fig = go.Figure()
                for i, sp in enumerate(["With duplicates (leaky)", "De-duplicated (honest)"]):
                    d = both[both["split"] == sp]
                    fig.add_bar(x=d["model"], y=d[metric], name=sp, marker_color=CAT[i],
                                hovertemplate="%{x}: %{y:.3f}<extra>" + sp + "</extra>")
                fig.update_layout(title=f"{'Accuracy' if metric == 'accuracy' else 'Macro F1'} "
                                        "before and after removing the leakage (baseline models)",
                                  yaxis=dict(range=[0, 1]), bargap=0.35, bargroupgap=0.08)
                show(fig, both, height=360, key="leak", icon="bar_chart", card=False)
            with ui.card("sizes", "Split sizes with and without duplicates", "table_view"):
                st.dataframe(pd.concat([s_dup, s_clean]), hide_index=True, width="stretch")

    with t2:
        res = need("final_model_metrics.csv", "final_per_class_metrics.csv",
                   "final_confusion_matrices.csv")
        if res:
            fm, fpc, fcm = res
            base = fm.loc[fm["model"] == "Baseline (majority class)", "accuracy"].iloc[0]
            models = fm[fm["model"] != "Baseline (majority class)"]
            best = models.sort_values("val_macro_f1").iloc[-1]
            fig = go.Figure()
            for i, (col, name) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
                                             ("weighted_f1", "Weighted F1")]):
                fig.add_bar(x=models["model"], y=models[col], name=name, marker_color=CAT[i],
                            hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>")
            fig.add_hline(y=base, line=dict(color=INK2, width=1.5),
                          annotation_text=f"majority baseline accuracy {base:.3f}",
                          annotation_position="top left", annotation_font_color=INK2)
            fig.update_layout(title="Tuned 3-class models on the test set", yaxis=dict(range=[0, 1]))
            show(fig, fm, height=380, key="final", icon="leaderboard",
                 subtitle="Features and hyper-parameters chosen on a validation split (macro F1); "
                          "the test set was used once.")
            st.caption(f"The saved 3-class model is {best['model'].replace(' (tuned)', '')}: it had the "
                       f"best validation macro F1 ({best['val_macro_f1']:.3f}). A model with higher "
                       "accuracy can still recognise Neutral reviews less often, because accuracy alone "
                       f"rewards predicting 'Positive' (the baseline already reaches {base:.1%}). "
                       "Ratings 5–6 (Neutral) are mixed reviews and are hard for every model.")

            left, right = st.columns(2)
            with left:
                fig = go.Figure()
                for i, m in enumerate(fpc["model"].unique()):
                    d = fpc[fpc["model"] == m]
                    fig.add_bar(x=d["class"], y=d["f1"], name=m, marker_color=CAT[i],
                                hovertemplate="%{x}: F1 %{y:.3f}<extra>" + m + "</extra>")
                fig.update_layout(title="F1 per class", yaxis=dict(range=[0, 1]))
                show(fig, fpc, height=380, key="pc", icon="equalizer")
            with right:
                with ui.card("cm", "Confusion matrix", "grid_on",
                             "Rows = true class, columns = prediction"):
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
                    fig.update_layout(yaxis=dict(autorange="reversed", title="True"),
                                      xaxis=dict(title="Predicted", side="bottom"))
                    table = d.astype(int).rename(index=dict(enumerate(names)),
                                                 columns=dict(enumerate(names)))
                    table = table.rename_axis(index="true \\ predicted", columns=None).reset_index()
                    show(fig, table, height=300, key="cm", card=False)

    with t3:
        res = need("live_model_metrics.csv", "live_model_band_selection.csv",
                   "final_regression_metrics.csv")
        if res:
            lm, bands, reg = res
            b = lm.iloc[0]
            rm = dict(zip(reg["model"] + "|" + reg["metric"], reg["value"]))
            lin = [k for k in rm if k.startswith("Linear") and k.endswith("|rmse")][0].split("|")[0]
            ui.kpi_row([
                ui.kpi_card("Binary accuracy (test)", f"{b['accuracy']:.3f}", "blue", "target"),
                ui.kpi_card("Binary ROC-AUC (test)", f"{b['roc_auc']:.3f}", "emerald", "monitoring"),
                ui.kpi_card("Rating regression RMSE (1–10)", f"{rm[lin + '|rmse']:.2f}", "amber",
                            "straighten", badge=f"baseline {rm['Baseline (mean rating)|rmse']:.2f}"),
                ui.kpi_card("Rating regression R²", f"{rm[lin + '|r2']:.3f}", "sky", "show_chart"),
            ])
            with ui.card("binary", "Binary model (used in the live analyzer)", "bolt"):
                st.markdown(
                    "Positive (7–10) vs Negative (1–4) is far more reliable than 3 classes. A 'mixed' "
                    "band of the predicted probability was tested as a way to find Neutral reviews; "
                    "the band was chosen on validation data, but it does **not** beat the 3-class "
                    "model, so the analyzer only shows it as 'uncertain'.")
                for title, d in [("Test metrics", lm), ("Band selection (validation)", bands),
                                 ("Rating regression (test)", reg)]:
                    ui.section_label(title)
                    st.dataframe(d, hide_index=True, width="stretch")

    with t4:
        words = load("top_words_by_sentiment.csv")
        if words is not None:
            st.caption("Words and word pairs with the largest weight per class in the tuned "
                       "Logistic Regression.")
            cols = st.columns(3)
            for col, s in zip(cols, ["Negative", "Neutral", "Positive"]):
                d = words[words["sentiment"] == s].head(12)
                fig = go.Figure(go.Bar(x=d["weight"], y=d["term"], orientation="h",
                                       marker_color=SENT_COLORS[s],
                                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
                fig.update_layout(title=s, yaxis=dict(autorange="reversed"))
                with col:
                    show(fig, height=400, key=f"words_{s}", icon="text_fields")
        with st.expander("Tuning details (validation results)", icon=":material/tune:"):
            for name in ("tuning_feature_experiment.csv", "tuning_grid_results.csv"):
                d = load(name)
                if d is not None:
                    st.caption(name)
                    st.dataframe(d, hide_index=True, width="stretch")


# ===========================================================================
# 3. Topics
# ===========================================================================
def page_topics():
    ui.hero("Condition topics (LDA)", "What patients write about, per condition",
            "Latent Dirichlet Allocation in Spark MLlib; the number of topics is chosen on held-out "
            "reviews.", "topic")
    res = need("lda_topic_summary.csv", "lda_topics.csv", "lda_k_selection.csv")
    if not res:
        return
    summ, terms, ksel = res
    conds = summ.groupby("condition")["prevalence_pct"].size().index.tolist()
    order = ksel.drop_duplicates("condition")["condition"].tolist()
    conds = [c for c in order if c in conds] + [c for c in conds if c not in order]
    with ui.card("topic_controls"):
        c1, c2 = st.columns([2, 3])
        cond = c1.selectbox("Condition", conds, key="topic_cond")
        has_k5 = load("lda_topic_summary_k5.csv") is not None
        version = c2.radio("Number of topics",
                           ["k chosen on held-out data", "k = 5 (comparison)"] if has_k5
                           else ["k chosen on held-out data"], horizontal=True, key="topic_k")
    if version.startswith("k = 5"):
        summ, terms = load("lda_topic_summary_k5.csv"), load("lda_topics_k5.csv")
    s = summ[summ["condition"] == cond].sort_values("prevalence_pct", ascending=False)

    t1, t2 = st.tabs([":material/topic: Topics", ":material/query_stats: How k was chosen"])
    with t1:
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
                              margin=dict(l=10, r=10))
            with col:
                show(fig, height=360, key=f"topic_{version}_{cond}_{t['topic_id']}", icon="label")
        with ui.card("topic_table", "Topic summary", "table_view"):
            st.dataframe(s, hide_index=True, width="stretch")
    with t2:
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
        show(fig, ksel, height=360, key="ksel", icon="query_stats",
             subtitle="Each condition's reviews were split 90/10; LDA was trained on 90% for "
                      "k = 3, 5, 7, 10 and scored on the unseen 10%. Lower = better fit to new reviews.")


# ===========================================================================
# 4. Side effects
# ===========================================================================
def page_side_effects():
    ui.hero("Side-effect intelligence", "Side-effect mentions in 128k distinct reviews",
            "Dictionary of 23 categories with negation and improvement rules, validated by hand.",
            "warning")
    res = need("side_effect_overall.csv", "side_effect_by_condition.csv", "side_effect_cooccurrence.csv")
    if not res:
        return
    overall, by_cond, cooc = res
    st.caption("A mention means the review uses words from the category, e.g. 'gained 20 lbs'. "
               "Negated phrases ('no nausea') and improvements ('cleared my acne') are not "
               "counted, nor words that name the condition being treated ('anxiety' in an "
               "Anxiety review). Mentions are not confirmed side effects.")
    cats = overall.sort_values("pct_of_reviews", ascending=False)["category"].tolist()
    t1, t2, t3, t4 = st.tabs([":material/bar_chart: Frequency & rating impact",
                              ":material/grid_on: By condition",
                              ":material/hub: Co-occurrence",
                              ":material/menu_book: Dictionary & validation"])
    with t1:
        left, right = st.columns(2)
        o = overall.sort_values("pct_of_reviews")
        with left:
            fig = go.Figure(go.Bar(x=o["pct_of_reviews"], y=o["category"], orientation="h",
                                   marker_color=BLUE, customdata=o[["mentions", "removed_by_rules_pct"]],
                                   hovertemplate="%{y}: %{x:.1f}% of reviews (%{customdata[0]:,})<br>"
                                                 "negation/improvement rules removed "
                                                 "%{customdata[1]}% of raw matches<extra></extra>"))
            fig.update_layout(title="% of reviews mentioning each category", xaxis_ticksuffix="%")
            show(fig, overall, height=640, key="se_overall", icon="percent")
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
            show(fig, height=640, key="se_gap", icon="trending_down")
    with t2:
        hm = by_cond.pivot(index="condition", columns="category", values="rate_pct").reindex(columns=cats)
        hm = hm.loc[by_cond.groupby("condition")["n_reviews"].first().sort_values(ascending=False).index]
        fig = go.Figure(go.Heatmap(
            z=hm.values, x=hm.columns, y=hm.index, colorscale=SEQ, xgap=2, ygap=2,
            colorbar=dict(title="% of reviews"),
            hovertemplate="%{y} · %{x}: %{z:.1f}% of reviews<extra></extra>"))
        fig.update_layout(title="Mention rate by condition",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        show(fig, by_cond, height=640, key="se_heat", icon="grid_on",
             subtitle="Blank = the category is the condition itself, not counted.")
    with t3:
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
        fig.update_layout(title="Which side effects are mentioned together?",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        top_pairs = cooc[(cooc["category_a"] < cooc["category_b"]) & (cooc["reviews"] >= 100)] \
            .sort_values("lift", ascending=False)
        show(fig, top_pairs, height=720, key="se_cooc", icon="hub",
             subtitle="Lift = how much more often two categories appear in the same review than if "
                      "they were independent (1 = independent; red = together more often). Only "
                      "pairs with at least 30 reviews are coloured.")
    with t4:
        with ui.card("se_dict", "The dictionary", "menu_book"):
            d = load("side_effect_dictionary.csv")
            if d is not None:
                st.dataframe(d, hide_index=True, width="stretch")
        with ui.card("se_samples", "Manual precision check", "fact_check",
                     "Random matched sentences per category, labelled by hand to measure precision "
                     "(NEG / IMP mark text hidden by the negation / improvement rules)."):
            s = load("side_effect_samples.csv")
            if s is not None:
                st.dataframe(s, hide_index=True, width="stretch")


# ===========================================================================
# 5. Drug comparison
# ===========================================================================
def page_drugs():
    ui.hero("Drug comparison & risk", "Comparing drugs for the same condition",
            "Average rating with 95% confidence intervals, side-effect mentions and brand/generic "
            "grouping.", "medication")
    res = need("drug_comparison.csv", "condition_summary.csv", "drug_product_groups.csv")
    if not res:
        return
    dc, cs, groups = res
    with ui.card("dc_controls"):
        c1, c2, c3 = st.columns([3, 2, 2])
        cond = c1.selectbox("Condition", cs["condition"].tolist(), key="dc_cond")
        n_max = int(dc.loc[dc["condition"] == cond, "n_reviews"].max())
        min_n = c3.slider("Minimum reviews per drug", 30, max(30, min(n_max, 500)), 30, step=10,
                          key="dc_min")
        with c2:
            st.write("")
            all_listings = st.toggle("Brand & generic separately", value=False,
                                     help="Drugs.com lists one review under both the brand and the "
                                          "generic name; by default each product is shown once.")
    d = dc[(dc["condition"] == cond) & (dc["n_reviews"] >= min_n)]
    if not all_listings:
        d = d[d["is_representative"]]
    d = d.sort_values("avg_rating")
    row = cs[cs["condition"] == cond].iloc[0]
    avg = row["condition_avg_rating"]
    ui.kpi_row([
        ui.kpi_card("Drugs compared", len(d), "blue", "medication"),
        ui.kpi_card("Reviews (condition)", f"{int(row['condition_reviews']):,}", "sky", "forum"),
        ui.kpi_card("Average rating (condition)", f"{avg:.2f}", "emerald", "star"),
        ui.kpi_card("Reviews mentioning a side effect", pct(row["condition_side_effect_pct"]), "red",
                    "warning"),
    ])

    t1, t2, t3, t4 = st.tabs([":material/linear_scale: 95% CI forest plot",
                              ":material/scatter_plot: Effectiveness vs risk",
                              ":material/grid_on: Side-effect profile",
                              ":material/table_view: Data table"])
    with t1:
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
        show(fig, height=max(320, 32 * len(d) + 160), key="ci", icon="linear_scale",
             subtitle="A drug is 'higher' or 'lower' only if its whole interval is above or below the "
                      "condition average. With many drugs, a few such differences appear by chance.")
    with t2:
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
        fig.update_layout(title="Rating vs side-effect mentions",
                          xaxis=dict(title="% of reviews mentioning a side effect", ticksuffix="%"),
                          yaxis=dict(title="Average rating"))
        show(fig, height=540, key="quad", icon="scatter_plot",
             subtitle="Bubble size = number of reviews. Lines = condition averages.")
    with t3:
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
            show(fig, height=max(360, 28 * len(p) + 220), key="profile", icon="grid_on")
    with t4:
        table = d.sort_values("avg_rating", ascending=False)
        with ui.card("dc_table", f"{cond}: all compared drugs", "table_view"):
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("Download this table (CSV)", table.to_csv(index=False).encode("utf-8"),
                               file_name=f"drug_comparison_{cond.replace(' ', '_')}.csv",
                               mime="text/csv", type="primary", icon=":material/download:")
        g = groups[groups["condition"] == cond]
        if not g.empty:
            with st.expander(f"Brand / generic listings merged for {cond} ({len(g)} pairs)",
                             icon=":material/merge:"):
                st.dataframe(g, hide_index=True, width="stretch")


# ===========================================================================
# 6. Trends
# ===========================================================================
def page_trends():
    ui.hero("Temporal trends (2008–17)", "How reviews changed over ten years",
            "Ratings, side-effect mentions and review length by year, overall and per condition "
            "or drug.", "trending_up")
    res = need("trends_overall_year.csv", "trends_condition_year.csv", "trends_drug_year.csv")
    if not res:
        return
    ty, tc, td = res
    st.caption("Each review text counted once per condition. Years with fewer than 10 reviews "
               "are left out. Reviews got longer over time, and longer reviews mention more side "
               "effects, so a rising side-effect share is not proof that drugs got worse.")
    cols = st.columns(3)
    for col, (m, title, color, ic) in zip(cols, [
            ("avg_rating", "Average rating", BLUE, "star"),
            ("side_effect_pct", "% mentioning a side effect", ORANGE, "warning"),
            ("avg_words_per_review", "Words per review", CAT[2], "notes")]):
        fig = go.Figure(go.Scatter(x=ty["year"], y=ty[m], mode="lines+markers",
                                   line=dict(color=color, width=2), marker=dict(size=8),
                                   customdata=ty["n_reviews"],
                                   hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra></extra>"))
        fig.update_layout(title=title, xaxis=dict(dtick=2))
        with col:
            show(fig, height=260, key=f"trend_{m}", icon=ic)
    with st.expander("Show data", icon=":material/table_view:"):
        st.dataframe(ty, hide_index=True, width="stretch")

    metrics = {"avg_rating": "Average rating", "pct_positive": "% positive",
               "side_effect_pct": "% mentioning a side effect",
               "avg_words_per_review": "Words per review", "n_reviews": "Reviews"}
    top8 = tc.groupby("condition")["n_reviews"].sum().sort_values(ascending=False).head(8).index.tolist()
    color_of = {c: CAT[i] for i, c in enumerate(top8)}   # colour follows the condition
    t1, t2 = st.tabs([":material/stethoscope: By condition", ":material/medication: By drug"])
    with t1:
        with ui.card("trend_cond_card"):
            c1, c2 = st.columns([3, 2])
            chosen = c1.multiselect("Conditions (up to 4)", top8, default=top8[:3], max_selections=4,
                                    key="trend_conds")
            m = c2.selectbox("Measure", list(metrics), format_func=metrics.get, key="trend_metric")
            if not chosen:
                st.info("Choose at least one condition to draw the trend.", icon=":material/info:")
            else:
                fig = go.Figure()
                for cnd in chosen:
                    x = tc[tc["condition"] == cnd]
                    fig.add_scatter(x=x["year"], y=x[m], mode="lines+markers", name=cnd,
                                    line=dict(color=color_of[cnd], width=2), marker=dict(size=8),
                                    customdata=x["n_reviews"],
                                    hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra>"
                                                  + cnd + "</extra>")
                fig.update_layout(title=f"{metrics[m]} by year", xaxis=dict(dtick=1))
                show(fig, tc[tc["condition"].isin(chosen)], height=380, key="trend_cond",
                     icon="show_chart", card=False)
    with t2:
        dcmp = load("drug_comparison.csv")
        with ui.card("trend_drug_card"):
            c1, c2, c3 = st.columns([2, 3, 2])
            cnd = c1.selectbox("Drugs of condition", top8, key="trend_drug_cond")
            reps = dcmp[(dcmp["condition"] == cnd) & dcmp["is_representative"]] \
                .sort_values("n_reviews", ascending=False)["drugName"].head(8).tolist() \
                if dcmp is not None else []
            drug_color = {dname: CAT[i] for i, dname in enumerate(reps)}
            drugs = c2.multiselect("Drugs (8 most-reviewed products, up to 4)", reps, default=reps[:3],
                                   max_selections=4, key=f"trend_drugs_{cnd}")
            md = c3.selectbox("Measure", list(metrics), format_func=metrics.get,
                              key="trend_drug_metric")
            if not drugs:
                st.info("Choose at least one drug to draw the trend.", icon=":material/info:")
            else:
                fig = go.Figure()
                for dname in drugs:
                    x = td[(td["condition"] == cnd) & (td["drugName"] == dname)]
                    fig.add_scatter(x=x["year"], y=x[md], mode="lines+markers", name=dname,
                                    line=dict(color=drug_color[dname], width=2), marker=dict(size=8),
                                    customdata=x["n_reviews"],
                                    hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra>"
                                                  + dname + "</extra>")
                fig.update_layout(title=f"{cnd}: {metrics[md].lower()} by year", xaxis=dict(dtick=1))
                show(fig, td[(td["condition"] == cnd) & td["drugName"].isin(drugs)], height=380,
                     key="trend_drug", icon="show_chart", card=False)


# ===========================================================================
# 7. Live analyzer
# ===========================================================================
EXAMPLES = {
    "Write your own": "",
    "Mixed example": "I have been on this pill for 3 months. My acne cleared up but I gained "
                     "15 pounds and my mood swings are terrible. Not sure I will stay on it.",
    "Positive example": "This medicine changed my life. No side effects at all, I finally sleep "
                        "through the night and feel like myself again.",
    "Negative example": "Worst experience ever. Severe nausea and headaches from the first day, "
                        "and it did nothing for my pain. Would not recommend.",
}


def page_live():
    ui.hero("Live review analyzer", "Score a review in real time",
            "The exported Spark model scores any text instantly in plain Python: sentiment, rating, "
            "the words behind it and side-effect mentions.", "bolt")
    st.warning("For demonstration only. The model learnt patterns from past reviews; it does not "
               "know anything about the drug or the patient and must not be used for medical "
               "decisions. Text you type is processed in memory and not stored.",
               icon=":material/health_and_safety:")
    model = live_model()
    if model is None:
        st.info("Live model files not found - run step 06 (`python run_all.py --only 06`).")
        return
    conds_list = load("eda_top_conditions.csv")
    left, right = st.columns([5, 6], gap="medium")
    with left:
        with ui.card("live_input", "Review input", "edit_note",
                     "Pick a preset or write your own review."):
            ex = st.pills("Start from", list(EXAMPLES), selection_mode="single",
                          default="Write your own", key="live_example") or "Write your own"
            cond = st.selectbox("Condition (optional, used for side-effect rules)",
                                ["(not specified)"] + (conds_list["condition"].head(50).tolist()
                                                       if conds_list is not None else []),
                                key="live_cond")
            text = st.text_area("Review text", value=EXAMPLES[ex], height=220,
                                key=f"live_text_{ex}",
                                placeholder="e.g. It helped my pain but I get headaches every morning…",
                                help="Press Ctrl+Enter (or click outside the box) to analyse.")
    with right:
        with ui.card("live_output", "Live sentiment diagnosis", "monitor_heart"):
            if not text.strip():
                ui.empty_state("Type or pick a review on the left to see the diagnosis.")
            else:
                r = model.predict(text)
                se_found = find_side_effects(text, None if cond == "(not specified)" else cond)
                meta = model.meta
                ui.diagnosis_card(r["label"], r["p_positive"], r["rating"], meta["mixed_band"])
                if r["known_terms"] < 3:
                    st.warning(f"Only {r['known_terms']} word(s) of this text carry weight in the "
                               "model, so the prediction is mostly the model's default and not "
                               "reliable.", icon=":material/error:")
                ui.section_label("Side-effect mentions found")
                if se_found:
                    ui.side_effect_pills(se_found)
                else:
                    st.caption("None found (negated phrases like 'no nausea' are ignored).")
                top = r["contributions"][:12]
                if top:
                    ui.section_label("Words that moved the prediction")
                    st.caption("Blue = towards positive, red = towards negative.")
                    t = pd.DataFrame(top, columns=["term", "effect"]).iloc[::-1]
                    fig = go.Figure(go.Bar(
                        x=t["effect"], y=t["term"], orientation="h",
                        marker_color=[BLUE if v > 0 else RED for v in t["effect"]],
                        hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
                    fig.update_layout(xaxis_title="effect on log-odds")
                    show(fig, height=max(260, 28 * len(t) + 100), key="live_words", card=False)
                low, high = meta["mixed_band"]
                st.caption(f"Binary model test accuracy {meta['test_binary_accuracy']:.3f}, ROC-AUC "
                           f"{meta['test_binary_roc_auc']:.3f}. P(positive) between {low} and {high} "
                           "is shown as UNCERTAIN (Mixed / neutral): the model is unsure.")


# ===========================================================================
# 8. Methodology & ethics
# ===========================================================================
def page_about():
    ui.hero("Methodology & ethics", "How the results were made, and their limits",
            "Pipeline, privacy and the ethical and validity limits of patient-review analytics.",
            "shield")
    left, right = st.columns(2)
    with left:
        with ui.card("about_pipeline", "Pipeline (Apache Spark 3.5)", "account_tree"):
            st.markdown(
                "Raw CSVs (HDFS) → cleaning and Parquet → leakage check → TF-IDF features and "
                "MLlib classifiers (tuned on validation data) → LDA topics per condition (k chosen "
                "on held-out data) → dictionary side-effect extraction → drug comparison with 95% "
                "confidence intervals → this dashboard.")
        with ui.card("about_privacy", "Privacy", "lock"):
            st.markdown(
                "- The reviews are public and contain no names, but they describe health, sex, "
                "mental health and drug use, which is sensitive information. Free text can still "
                "identify a person (rare conditions, places, dates, family details).\n"
                "- We use the data only in aggregate, show only short excerpts, and do not try to "
                "link reviews to people.\n"
                "- Text typed in the live analyzer is not saved.")
        with ui.card("about_advice", "Not medical advice", "medical_information"):
            st.markdown("Choosing or changing a medicine is a decision for a patient and a clinician.")
    with right:
        with ui.card("about_limits", "Ethical and validity limits", "balance"):
            st.markdown(
                "- *Self-selection:* people with very good or very bad experiences are more likely "
                "to write a review. Ratings measure satisfaction, not how well a drug works. For "
                "example, opioids and sedatives get some of the highest ratings.\n"
                "- *No clinical context:* dose, other medicines, diagnosis and duration are unknown "
                "or unverified.\n"
                "- *Duplicates:* the same review is listed under brand and generic names. We "
                "de-duplicated it for modelling and grouped the listings for drug comparison.\n"
                "- *Dictionary limits:* the side-effect extraction misses unusual wording and cannot "
                "always tell a past symptom from a new side effect. Precision was checked by hand "
                "on random samples.\n"
                "- *Model limits:* the model can be wrong, especially for mixed (5–6) reviews, "
                "sarcasm and very short texts.\n"
                "- *Many comparisons:* with hundreds of drugs, some \"higher than average\" results "
                "will appear by chance.")


# ===========================================================================
# Sidebar navigation
# ===========================================================================
PAGES = {
    "Executive Overview": ("dashboard", page_overview),
    "ML Model Benchmarks": ("psychology", page_models),
    "Condition Topics (LDA)": ("topic", page_topics),
    "Side-Effect Intelligence": ("warning", page_side_effects),
    "Drug Comparison & Risk": ("medication", page_drugs),
    "Temporal Trends (2008–17)": ("trending_up", page_trends),
    "Live Review Analyzer": ("bolt", page_live),
    "Methodology & Ethics": ("shield", page_about),
}

with st.sidebar:
    ui.sidebar_brand()
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
                    format_func=lambda p: f":material/{PAGES[p][0]}: {p}")
    ui.sidebar_footer()

PAGES[page][1]()
