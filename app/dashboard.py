"""
dashboard.py - Streamlit dashboard for the Patient Drug Review Analytics project.

Reads only the small result files in outputs/ (written by the Spark pipeline,
see run_all.py) and the exported live model, so it starts in seconds and does
not need Spark or Java. Layout components (cards, KPI tiles, CSS) live in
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

st.set_page_config(page_title="MedPulse — Drug Review Analytics",
                   page_icon=str(ROOT / "app" / "favicon.png"), layout="wide",
                   initial_sidebar_state=248)          # width in pixels, collapsed on phones
ui.inject_css()

# ---------------------------------------------------------------------------
# Chart style: steel blue for the main series, navy and light steel only when a
# chart has more series; red / green only for a negative / positive side.
# ---------------------------------------------------------------------------
ACCENT, RED, GREEN = ui.ACCENT, ui.NEGATIVE, ui.POSITIVE
NAVY, NEUTRAL = ui.SECONDARY, ui.NEUTRAL
INK, INK2, MUTED = ui.INK, ui.INK2, ui.MUTED
GRID, AXIS = "#EEF2F7", "#E2E8F0"
BARS = [ACCENT, NAVY, "#A9BDD3"]                      # grouped bars, always with value labels
FOCUS = [ACCENT, "#A9BDD3", "#D3DEE9"]                # one chosen series against the others
LINES = [(ACCENT, "solid"), (NAVY, "dash"), ("#9DB4CC", "solid"), (NEUTRAL, "dot")]
SEQ = [[0.0, "#F4F7FA"], [0.25, "#D3DFEB"], [0.5, "#9DB8D2"], [0.75, ACCENT], [1.0, NAVY]]
DIV = [[0.0, RED], [0.25, "#E6A3A3"], [0.5, "#F4F6F8"], [0.75, "#8FAFCE"], [1.0, NAVY]]
VS_COLORS = {"higher": GREEN, "no clear difference": NEUTRAL, "lower": RED}
SENT_COLORS = {"Negative": RED, "Neutral": NEUTRAL, "Positive": GREEN}
FONT = dict(family=ui.FONT_STACK, color=INK, size=12)
PAIR = 320                                          # height of any two charts side by side

_axis = dict(automargin=True, zeroline=False, linecolor=AXIS, gridcolor=GRID, ticks="",
             tickfont=dict(color=MUTED, size=12), title_font=dict(color=MUTED, size=12))
pio.templates["viz"] = go.layout.Template(layout=dict(
    font=FONT, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=BARS,
    hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS, font_family=ui.FONT_STACK),
    bargap=0.35, barcornerradius=3,
))
pio.templates.default = "viz"


def style(fig):
    """
    Set the look directly on the figure: Streamlit's chart frontend does not
    apply every template setting (background, automargin). Only horizontal
    gridlines are drawn; horizontal bars carry value labels instead.
    """
    hbar = any(getattr(t, "orientation", None) == "h" for t in fig.data)
    heat = any(t.type == "heatmap" for t in fig.data)
    fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=FONT)
    fig.update_xaxes(showgrid=False, showline=not (hbar or heat), **_axis)
    fig.update_yaxes(showgrid=not (hbar or heat), showline=False, ticklabelstandoff=8, **_axis)
    if heat:
        fig.update_traces(colorbar=dict(thickness=8, outlinewidth=0, len=0.6,
                                        tickfont=dict(color=MUTED, size=11),
                                        title=dict(font=dict(color=MUTED, size=11))),
                          selector=dict(type="heatmap"))
    return fig


def hbars(values, names, color, fmt, label_space=0.2, **kw):
    """Horizontal bars, first row on top, with the value printed at the end of each bar.
    label_space: room kept for those values, as a share of the value range."""
    values = pd.Series(values)
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker_color=color, cliponaxis=False,
        width=0.65 if len(values) > 6 else 0.35,
        text=[format(v, fmt) for v in values], textposition="outside",
        textfont=dict(color=INK2, size=12), **kw))
    low, high = min(0, values.min()), max(0, values.max())
    pad = (high - low) * label_space or 1
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      xaxis=dict(showticklabels=False,
                                 range=[low - pad if low < 0 else 0, high + pad if high > 0 else 0]))
    return fig


def table(df):
    """A result table with readable column names and at most 3 decimals."""
    def label(c):
        text = {"drugName": "drug", "n_reviews": "reviews", "pct_positive": "positive (%)"}.get(c, str(c))
        text = text.replace("_pct", " (%)").replace("_", " ").strip()
        text = text[:1].upper() + text[1:]
        for old, new in ((" f1", " F1"), ("Roc auc", "ROC AUC"), ("Ci ", "CI "), (" ci ", " CI ")):
            text = text.replace(old, new)
        return text

    d = df.round(3).rename(columns=label)
    formats = {c: st.column_config.NumberColumn(format="localized")
               for c in d.select_dtypes("integer") if c not in ("Year", "Rating")}
    for c in d.select_dtypes("float"):          # same number of decimals in a whole column
        places = next(k for k in range(4) if k == 3 or d[c].dropna().round(k).eq(d[c].dropna()).all())
        formats[c] = st.column_config.NumberColumn(format=f"%.{places}f")
    st.dataframe(d, hide_index=True, width="stretch", column_config=formats)


def legend_item(trace):
    """(name, colour, line style) of a trace for the legend in the card header."""
    if getattr(trace, "line", None) is not None and trace.line.color:
        css = {"dash": "dashed", "dot": "dotted"}.get(trace.line.dash, "solid")
        return trace.name, trace.line.color, css
    return trace.name, trace.marker.color, None


def show(fig, data=None, height=PAIR, key=None, subtitle=None, card=True, stretch=False,
         legend_space=False):
    """
    A chart in a card: the figure title becomes the card header, then the plot,
    then an expandable table with the same numbers (never hover-only). The legend
    is drawn in the header, so it always starts at the left edge of the card.
    """
    title = fig.layout.title.text
    legend = [legend_item(t) for t in fig.data if t.name]
    fig.update_layout(title=None, height=height, showlegend=False, margin=dict(l=0, r=8, t=12, b=0))

    def body():
        if title:
            ui.card_header(title, subtitle, legend if len(legend) > 1 else (), legend_space)
        st.plotly_chart(style(fig), theme=None, width="stretch", key=key,
                        config={"displayModeBar": False})
        if data is not None:
            with st.expander("Show data"):
                table(data)

    if card:
        with ui.card(f"chart_{key}", height="stretch" if stretch else "content"):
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
        ui.note(f"Missing {', '.join(missing)}. Run the pipeline first: python run_all.py")
        return None
    return frames if len(frames) > 1 else frames[0]


@st.cache_resource
def live_model():
    w, m = OUT / "live_model_weights.csv", OUT / "live_model_meta.json"
    return LiveModel(w, m) if w.exists() and m.exists() else None


# ===========================================================================
# 1. Overview
# ===========================================================================
CLEANING_STEPS = {
    "after_drop_unparsed_rows": "Unparsed rows",
    "after_drop_null_condition": "Missing condition",
    "after_drop_corrupt_condition": "Corrupt condition",
    "after_drop_duplicate_ids": "Duplicate IDs",
}


def page_overview():
    ui.page_header("Overview", "Size, ratings and coverage of the Drugs.com patient review dataset.")
    res = need("data_quality.csv", "split_sizes.csv", "eda_rating_distribution.csv",
               "eda_reviews_per_year.csv", "eda_top_conditions.csv")
    if not res:
        return
    dq, split, ratings, years, conds = res
    q = dict(zip(dq["step"], dq["rows"]))
    removed = q["raw_total_rows"] - q["after_drop_duplicate_ids"]
    first, last = int(years["year"].min()), int(years["year"].max())
    ui.kpi_row([
        ("Raw reviews", f"{q['raw_total_rows']:,}"),
        ("Cleaned reviews", f"{q['after_drop_duplicate_ids']:,}", f"−{removed:,}"),
        ("Training reviews", f"{split['train_after'][0]:,}"),
        ("Test reviews", f"{split['test_after'][0]:,}"),
        ("Years covered", last - first + 1, f"{first}–{last}"),
    ], lead=True)

    left, right = st.columns(2)
    with left:
        r = ratings.copy()
        r["sentiment"] = np.select([r["rating"] <= 4, r["rating"] <= 6],
                                   ["Negative", "Neutral"], "Positive")
        fig = go.Figure()
        for s in ["Negative", "Neutral", "Positive"]:
            d = r[r["sentiment"] == s]
            fig.add_bar(x=d["rating"], y=d["count"], name=f"{s} ({d['rating'].min()}–{d['rating'].max()})",
                        marker_color=SENT_COLORS[s],
                        hovertemplate="Rating %{x}: %{y:,} reviews<extra></extra>")
        fig.update_layout(title="Reviews by rating", xaxis=dict(dtick=1))
        show(fig, r, key="ratings", stretch=True)
    with right:
        fig = go.Figure(go.Bar(x=years["year"], y=years["reviews"], marker_color=ACCENT,
                               hovertemplate="%{x}: %{y:,} reviews<extra></extra>"))
        fig.update_layout(title="Reviews by year", xaxis=dict(dtick=1))
        show(fig, years, key="years", stretch=True, legend_space=True)

    left, right = st.columns(2)
    with left:
        top = conds.head(10)
        fig = hbars(top["reviews"], top["condition"], ACCENT, ",", customdata=top[["drugs", "avg_rating"]],
                    hovertemplate="%{y}: %{x:,} reviews, %{customdata[0]} drugs, "
                                  "average rating %{customdata[1]}<extra></extra>")
        fig.update_layout(title="Most-reviewed conditions")
        show(fig, conds, key="conds", stretch=True)
    with right:
        rows = [q["raw_total_rows"]] + [q[s] for s in CLEANING_STEPS]
        dropped = [before - after for before, after in zip(rows, rows[1:])]
        fig = hbars(dropped, list(CLEANING_STEPS.values()), NEUTRAL, ",",
                    hovertemplate="%{y}: %{x:,} rows removed<extra></extra>")
        fig.update_layout(title="Rows removed in cleaning")
        show(fig, dq, key="dq", stretch=True)

    with st.expander("Notes"):
        st.markdown(
            "- Conditions, years and ratings count every cleaned row. Training and test reviews are "
            "counted after removing repeated review texts.\n"
            "- Sentiment classes come from the rating: 1–4 negative, 5–6 neutral, 7–10 positive.")


# ===========================================================================
# 2. Models
# ===========================================================================
def grouped_bars(x, series, title, colors=BARS):
    """Grouped bars on a 0-1 scale with value labels. series: list of (name, values)."""
    fig = go.Figure()
    for color, (name, y) in zip(colors, series):
        fig.add_bar(x=x, y=y, name=name, marker_color=color, texttemplate="%{y:.2f}",
                    textposition="outside", textfont=dict(color=INK2, size=11), cliponaxis=False,
                    hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>")
    fig.update_layout(title=title, yaxis=dict(range=[0, 1], dtick=0.25), bargroupgap=0.08)
    return fig


def short_model(name):
    return name.replace(" (tuned)", "").replace(" (OneVsRest)", "")


def page_models():
    ui.page_header("Models", "Spark MLlib classifiers that predict a review's rating class from its text.")
    t1, t2, t3, t4 = st.tabs(["Three-class models", "Data leakage", "Binary and regression",
                              "Predictive words"])

    with t1:
        res = need("final_model_metrics.csv", "final_per_class_metrics.csv",
                   "final_confusion_matrices.csv")
        if res:
            fm, fpc, fcm = res
            base = fm.loc[fm["model"] == "Baseline (majority class)", "accuracy"].iloc[0]
            models = fm[fm["model"] != "Baseline (majority class)"]
            best = models.sort_values("val_macro_f1").iloc[-1]
            selected = fpc[(fpc["model"] == best["model"]) & (fpc["class"] == "Neutral")]
            ui.note(f"Selected model: {short_model(best['model'])}. Scores on the test set.")
            ui.kpi_row([
                ("Accuracy", f"{best['accuracy']:.3f}", f"baseline {base:.3f}"),
                ("Macro F1", f"{best['macro_f1']:.3f}"),
                ("Weighted F1", f"{best['weighted_f1']:.3f}"),
                ("Neutral-class F1", f"{selected['f1'].iloc[0]:.3f}"),
            ])
            fig = grouped_bars(models["model"].map(short_model),
                               [("Accuracy", models["accuracy"]), ("Macro F1", models["macro_f1"]),
                                ("Weighted F1", models["weighted_f1"])], "Test set scores")
            fig.add_hline(y=base, line=dict(color=INK2, width=1, dash="dot"), layer="below")
            show(fig, fm, key="final",
                 subtitle=f"Dotted line: accuracy of always predicting Positive, {base:.3f}")

            names = ["Negative", "Neutral", "Positive"]
            pick, _ = st.columns([1, 2])
            m = pick.selectbox("Model", fcm["model"].unique(), key="cm_model", format_func=short_model)
            left, right = st.columns(2)
            with left:
                # the chosen model is dark, the others stay light grey for comparison
                order = [m] + [x for x in fpc["model"].unique() if x != m]
                series = [(short_model(x), fpc[fpc["model"] == x].set_index("class")["f1"].reindex(names))
                          for x in order if x in set(fpc["model"])]
                show(grouped_bars(names, series[:3], "F1 by class", FOCUS), fpc, key="pc", stretch=True)
            with right:
                d = fcm[fcm["model"] == m].pivot(index="label", columns="prediction", values="count") \
                    .reindex(index=[0, 1, 2], columns=[0, 1, 2]).fillna(0)
                share = d.div(d.sum(axis=1), axis=0)
                fig = go.Figure(go.Heatmap(
                    z=share.values, x=names, y=names, colorscale=SEQ, zmin=0, zmax=1, showscale=False,
                    text=[[f"{share.values[i][j]:.0%}<br>{int(d.values[i][j]):,}" for j in range(3)]
                          for i in range(3)],
                    texttemplate="%{text}", xgap=2, ygap=2,
                    hovertemplate="true %{y}, predicted %{x}: %{text}<extra></extra>"))
                fig.update_layout(title="Confusion matrix", yaxis=dict(autorange="reversed", title="True"),
                                  xaxis=dict(title=dict(text="Predicted", standoff=12), side="bottom"))
                cm = d.astype(int).rename(index=dict(enumerate(names)), columns=dict(enumerate(names)))
                cm = cm.rename_axis(index="true / predicted", columns=None).reset_index()
                show(fig, cm, key="cm", stretch=True, legend_space=True)

            with st.expander("Notes"):
                st.markdown(
                    "- Features and hyper-parameters were chosen on a validation split by macro F1. The "
                    "test set was used once.\n"
                    f"- The saved model is {short_model(best['model'])}, with the best validation macro "
                    f"F1 ({best['val_macro_f1']:.3f}).\n"
                    "- Accuracy alone rewards predicting Positive: always doing so already reaches "
                    f"{base:.1%}. Macro F1 weighs the three classes equally.\n"
                    "- Neutral reviews (ratings 5–6) are mixed and hard for every model.\n"
                    "- Percentages in the confusion matrix are shares of the true class (row).")

    with t2:
        res = need("model_metrics.csv", "model_metrics_with_duplicates.csv", "split_sizes.csv",
                   "split_sizes_with_duplicates.csv")
        if res:
            clean_m, dup_m, s_clean, s_dup = res
            leak = load("leakage_check.csv")
            if leak is not None:
                ui.kpi_row([
                    ("Test reviews", f"{leak['test_reviews'][0]:,}", "before de-duplication"),
                    ("Also in training", f"{leak['test_texts_also_in_train'][0]:,}"),
                    ("Test overlap", f"{leak['test_overlap_pct'][0]:.1f}%"),
                ])
            leaky, honest = "With duplicates", "De-duplicated"
            both = pd.concat([dup_m.assign(split=leaky), clean_m.assign(split=honest)])
            both = both[both["model"] != "Baseline (majority class)"]
            metric_names = {"accuracy": "Accuracy", "macro_f1": "Macro F1"}
            with ui.card("leak"):
                metric = st.radio("Metric", list(metric_names), horizontal=True, key="leak_metric",
                                  format_func=metric_names.get)
                series = []
                for sp in (honest, leaky):
                    d = both[both["split"] == sp]
                    series.append((sp, d[metric]))
                show(grouped_bars(d["model"].map(short_model), series,
                                  f"{metric_names[metric]} with and without repeated reviews"),
                     both, key="leak", card=False)
            with ui.card("sizes", "Split sizes"):
                table(pd.concat([s_dup, s_clean]).replace({"mode": {"with_duplicates": leaky, "dedup": honest}}))
            with st.expander("Notes"):
                st.markdown(
                    "- Drugs.com lists the same review under the brand and the generic name, so many test "
                    "texts also appeared in the training data and the first scores were inflated.\n"
                    "- Repeated texts, and test texts seen in training, were removed. The other model "
                    "results on this page use the de-duplicated split.\n"
                    "- This comparison uses the baseline models, before tuning.")

    with t3:
        res = need("live_model_metrics.csv", "live_model_band_selection.csv",
                   "final_regression_metrics.csv")
        if res:
            lm, bands, reg = res
            b = lm.iloc[0]
            rm = dict(zip(reg["model"] + "|" + reg["metric"], reg["value"]))
            lin = [k for k in rm if k.startswith("Linear") and k.endswith("|rmse")][0].split("|")[0]
            ui.kpi_row([
                ("Binary accuracy", f"{b['accuracy']:.3f}"),
                ("Binary ROC AUC", f"{b['roc_auc']:.3f}"),
                ("Rating RMSE", f"{rm[lin + '|rmse']:.2f}", f"baseline {rm['Baseline (mean rating)|rmse']:.2f}"),
                ("Rating R²", f"{rm[lin + '|r2']:.3f}"),
            ])
            for key, title, d in [("bin_test", "Binary model, test set", lm),
                                  ("bin_band", "Uncertain band, validation set", bands),
                                  ("bin_reg", "Rating regression, test set", reg)]:
                with ui.card(key, title):
                    table(d)
            with st.expander("Notes"):
                st.markdown(
                    "- The binary model separates positive (7–10) from negative (1–4) reviews. It is the "
                    "model behind the review analyzer.\n"
                    "- A band of middle probabilities was tested as a way to find Neutral reviews. It was "
                    "chosen on validation data but does not beat the three-class model, so the analyzer "
                    "only labels such reviews as uncertain.")

    with t4:
        words = load("top_words_by_sentiment.csv")
        if words is not None:
            for col, s in zip(st.columns(3), ["Negative", "Neutral", "Positive"]):
                d = words[words["sentiment"] == s].head(12)
                fig = hbars(d["weight"], d["term"], SENT_COLORS[s], ".4f", label_space=0.45,
                            hovertemplate="%{y}: %{x:.4f}<extra></extra>")
                fig.update_layout(title=s)
                with col:
                    show(fig, height=360, key=f"words_{s}", stretch=True)
        with st.expander("Notes"):
            st.markdown("Words and word pairs with the largest weight per class in the tuned logistic "
                        "regression.")
        with st.expander("Tuning results"):
            for name, title in (("tuning_feature_experiment.csv", "Feature settings"),
                                ("tuning_grid_results.csv", "Hyper-parameter grid")):
                d = load(name)
                if d is not None:
                    ui.section_label(title)
                    table(d)


# ===========================================================================
# 3. Topics
# ===========================================================================
def page_topics():
    ui.page_header("Topics", "Themes found by LDA in the reviews of each condition.")
    res = need("lda_topic_summary.csv", "lda_topics.csv", "lda_k_selection.csv")
    if not res:
        return
    summ, terms, ksel = res
    conds = summ.groupby("condition")["prevalence_pct"].size().index.tolist()
    order = ksel.drop_duplicates("condition")["condition"].tolist()
    conds = [c for c in order if c in conds] + [c for c in conds if c not in order]
    c1, c2, _ = st.columns(3)
    cond = c1.selectbox("Condition", conds, key="topic_cond")
    has_k5 = load("lda_topic_summary_k5.csv") is not None
    version = c2.radio("Number of topics", ["Selected k", "k = 5"] if has_k5 else ["Selected k"],
                       horizontal=True, key="topic_k")
    if version == "k = 5":
        summ, terms = load("lda_topic_summary_k5.csv"), load("lda_topics_k5.csv")
    s = summ[summ["condition"] == cond].sort_values("prevalence_pct", ascending=False)

    t1, t2 = st.tabs(["Topics", "Choice of k"])
    with t1:
        for col, (_, t) in zip(st.columns(len(s)), s.iterrows()):
            d = terms[(terms["condition"] == cond) & (terms["topic_id"] == t["topic_id"])].head(10)
            fig = hbars(d["weight"], d["term"], ACCENT, ".3f", label_space=0.3 if len(s) < 4 else 0.6,
                        hovertemplate="%{y}: %{x:.4f}<extra></extra>")
            fig.update_layout(title=f"Topic {t['topic_id']}")
            with col:
                show(fig, key=f"topic_{version}_{cond}_{t['topic_id']}", stretch=True,
                     subtitle=f"{t['prevalence_pct']:.0f}% of text, rating {t['weighted_avg_rating']:.1f}")
        with ui.card("topic_table", "Topic summary"):
            table(s.drop(columns="condition"))
        with st.expander("Notes"):
            st.markdown(
                "- The bars show each topic's ten most probable words. LDA does not name topics; the "
                "words have to be interpreted.\n"
                "- Share of text is the topic's average share over all reviews. The rating is weighted "
                "by how much of each review belongs to the topic.")
    with t2:
        d = ksel[ksel["condition"] == cond]
        fig = go.Figure()
        for (color, dash), (col, name) in zip(LINES[::2], [("heldout_log_perplexity", "Held-out reviews"),
                                                           ("train_log_perplexity", "Training reviews")]):
            fig.add_scatter(x=d["k"], y=d[col], mode="lines+markers", name=name,
                            line=dict(color=color, width=2, dash=dash), marker=dict(size=8),
                            hovertemplate="k=%{x}: %{y:.3f}<extra>" + name + "</extra>")
        fig.update_layout(title="Log-perplexity by number of topics",
                          xaxis=dict(tickvals=[3, 5, 7, 10], title=dict(text="Number of topics (k)", standoff=12)))
        show(fig, ksel, key="ksel", subtitle="Lower is better")
        with st.expander("Notes"):
            st.markdown("Each condition's reviews were split 90/10. LDA was trained on 90% with k = 3, 5, 7 "
                        "and 10, then scored on the unseen 10%.")


# ===========================================================================
# 4. Side effects
# ===========================================================================
def page_side_effects():
    ui.page_header("Side effects", f"How often reviews mention each of {len(SIDE_EFFECTS)} side-effect categories.")
    res = need("side_effect_overall.csv", "side_effect_by_condition.csv", "side_effect_cooccurrence.csv")
    if not res:
        return
    overall, by_cond, cooc = res
    cats = overall.sort_values("pct_of_reviews", ascending=False)["category"].tolist()
    t1, t2, t3, t4 = st.tabs(["Frequency and rating", "By condition", "Co-occurrence",
                              "Dictionary and validation"])
    with t1:
        left, right = st.columns(2)
        with left:
            o = overall.sort_values("pct_of_reviews", ascending=False)
            fig = hbars(o["pct_of_reviews"], o["category"], ACCENT, ".1f",
                        customdata=o[["mentions", "removed_by_rules_pct"]],
                        hovertemplate="%{y}: %{x:.1f}% of reviews (%{customdata[0]:,})<br>"
                                      "rules removed %{customdata[1]}% of raw matches<extra></extra>")
            fig.update_layout(title="Share of reviews with a mention (%)")
            show(fig, overall, height=600, key="se_overall", stretch=True)
        with right:
            g = overall.sort_values("rating_gap")
            # bar direction already shows the sign, so one quiet colour is enough
            fig = hbars(g["rating_gap"], g["category"], NEUTRAL, "+.2f", label_space=0.28,
                        customdata=g[["avg_rating_with", "avg_rating_without"]],
                        hovertemplate="%{y}: %{x:+.2f}<br>with %{customdata[0]}, without "
                                      "%{customdata[1]}<extra></extra>")
            fig.update_layout(title="Rating difference, with vs without the mention")
            show(fig, g[["category", "avg_rating_with", "avg_rating_without", "rating_gap"]],
                 height=600, key="se_gap", stretch=True)
    with t2:
        hm = by_cond.pivot(index="condition", columns="category", values="rate_pct").reindex(columns=cats)
        hm = hm.loc[by_cond.groupby("condition")["n_reviews"].first().sort_values(ascending=False).index]
        fig = go.Figure(go.Heatmap(
            z=hm.values, x=hm.columns, y=hm.index, colorscale=SEQ, xgap=2, ygap=2,
            colorbar=dict(title="%"),
            hovertemplate="%{y}, %{x}: %{z:.1f}% of reviews<extra></extra>"))
        fig.update_layout(title="Share of reviews with a mention, by condition",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        show(fig, by_cond, height=600, key="se_heat",
             subtitle="Blank: the category is the condition itself and is not counted")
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
            colorbar=dict(title="Lift", tickvals=[-2, -1, 0, 1, 2],
                          ticktext=["0.25", "0.5", "1", "2", "4"]),
            hovertemplate="%{y} + %{x}<br>lift %{customdata[0]:.2f}, %{customdata[1]:,} reviews"
                          "<extra></extra>"))
        fig.update_layout(title="Categories mentioned together",
                          yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=-40))
        top_pairs = cooc[(cooc["category_a"] < cooc["category_b"]) & (cooc["reviews"] >= 100)] \
            .sort_values("lift", ascending=False)
        show(fig, top_pairs, height=680, key="se_cooc",
             subtitle="Blue: together more often than if independent. Red: less often")
    with t4:
        d = load("side_effect_dictionary.csv")
        if d is not None:
            with ui.card("se_dict", "Dictionary"):
                table(d)
        s = load("side_effect_samples.csv")
        if s is not None:
            with ui.card("se_samples", "Samples for the manual check",
                         "NEG and IMP mark text hidden by the negation and improvement rules"):
                table(s)
    with st.expander("Notes"):
        st.markdown(
            "- A mention means the review uses words from the category, such as \"gained 20 lbs\". It is "
            "not a confirmed side effect.\n"
            "- Negated phrases (\"no nausea\") and improvements (\"cleared my acne\") are not counted, nor "
            "are words that name the condition being treated.\n"
            "- Lift is how much more often two categories appear in one review than if they were "
            "independent (1 = independent). Pairs with fewer than 30 reviews are blank.\n"
            "- Precision was checked by hand on random matched sentences from every category.")


# ===========================================================================
# 5. Drug comparison
# ===========================================================================
def wilson(p, n, z=1.96):
    """95% Wilson interval of a share, as in src/05_drug_comparison.py."""
    centre, denom = p + z * z / (2 * n), 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def share_difference(p1, n1, p2, n2):
    """p1 - p2 with a 95% interval (Newcombe, built from the two Wilson intervals)."""
    (l1, u1), (l2, u2) = wilson(p1, n1), wilson(p2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def compare_two(listings, cond):
    """Two drugs of one condition next to each other. listings: every brand and generic name."""
    listings = listings.sort_values("n_reviews", ascending=False).set_index("drugName")
    if len(listings) < 2:
        ui.note("Fewer than two drugs have this many reviews. Lower the minimum to compare.")
        return
    names = listings.index.tolist()
    c1, c2 = st.columns(2)
    name_a = c1.selectbox("First drug", names, key=f"cmp_a_{cond}")
    others = [n for n in names if n != name_a]
    a = listings.loc[name_a]
    # start with a different product, not with the other name of the same one
    start = next((i for i, n in enumerate(others)
                  if listings.loc[n, "product_group"] != a["product_group"]), 0)
    name_b = c2.selectbox("Second drug", others, index=start, key=f"cmp_b_{cond}_{name_a}")
    b = listings.loc[name_b]
    if a["product_group"] == b["product_group"]:
        with ui.card("cmp_same"):
            ui.verdict("Same product", f"{name_a} and {name_b} share most of their reviews, because Drugs.com "
                       "lists one review under both the brand and the generic name. Comparing them would "
                       "compare a drug with itself. Choose another drug.")
        return

    diff = a["avg_rating"] - b["avg_rating"]
    half = 1.96 * np.sqrt(a["sd_rating"] ** 2 / a["n_reviews"] + b["sd_rating"] ** 2 / b["n_reviews"])
    low, high = abs(diff) - half, abs(diff) + half
    with ui.card("cmp_verdict", "Is the difference in rating clear?"):
        first, second = (name_a, name_b) if diff >= 0 else (name_b, name_a)
        if low > 0:
            # with thousands of reviews even a tiny gap is statistically clear, so say when it is small
            ui.verdict("Clear difference" if abs(diff) >= 0.5 else "Clear but small", f"Patients rate {first} {abs(diff):.2f} points higher than {second} "
                       f"(95% interval {low:.2f} to {high:.2f}). This is about satisfaction. It does not "
                       "show which drug works better or is safer.", flag=True)
        else:
            ui.verdict("No clear difference", f"The averages are {abs(diff):.2f} points apart, but the 95% interval "
                       f"({low:.2f} to {high:.2f}) includes zero. The gap could be chance.")

    left, right = st.columns([2, 3])
    with left:
        with ui.card("cmp_table", "Side by side", "Small print: 95% interval, years for the reviews", height="stretch"):
            def share(r, c):
                return f"{r[c]:.1f}%", f"{r[c + '_ci_low']:.1f}–{r[c + '_ci_high']:.1f}"

            def both(f):
                return f(a), f(b)
            ui.versus_table(name_a, name_b, [
                ("Average rating", *both(lambda r: (f"{r['avg_rating']:.2f}",
                                                    f"{r['ci_low']:.2f}–{r['ci_high']:.2f}"))),
                ("Positive reviews", *both(lambda r: share(r, "pct_positive"))),
                ("Any side effect", *both(lambda r: share(r, "side_effect_pct"))),
                ("Most mentioned", *both(lambda r: (r["top_side_effect"] if pd.notna(r["top_side_effect"])
                                                    else "None", ""))),
                ("Reviews", *both(lambda r: (f"{int(r['n_reviews']):,}",
                                             f"{int(r['first_year'])}–{int(r['last_year'])}"))),
            ])
    se = load("side_effect_by_drug.csv")
    if se is None:
        return
    se = se[se["condition"] == cond].set_index("drugName")
    cats = [c for c in SIDE_EFFECTS if c in se.columns]
    p = se.loc[[name_a, name_b], cats].T.astype(float).dropna()
    p = p.loc[p.max(axis=1).sort_values(ascending=False).index].head(10)
    p = p[p.max(axis=1) > 0]
    with right:
        fig = go.Figure()
        for name, color in ((name_a, BARS[0]), (name_b, BARS[2])):
            fig.add_bar(x=p[name], y=p.index, orientation="h", name=name, marker_color=color, cliponaxis=False,
                        text=[f"{v:.1f}" for v in p[name]], textposition="outside",
                        textfont=dict(color=INK2, size=11),
                        hovertemplate="%{y}: %{x:.1f}%<extra>" + name + "</extra>")
        fig.update_layout(title="Reviews mentioning each side effect (%)", barmode="group", bargap=0.3,
                          yaxis=dict(autorange="reversed"),
                          xaxis=dict(showticklabels=False, range=[0, p.max().max() * 1.15 if len(p) else 1]))
        rows = []
        for cat, r in p.iterrows():
            d, lo, hi = share_difference(r[name_a] / 100, a["n_reviews"], r[name_b] / 100, b["n_reviews"])
            rows.append({"side effect": cat, f"{name_a} (%)": r[name_a], f"{name_b} (%)": r[name_b],
                         "difference": round(100 * d, 1),
                         "95% interval": f"{100 * lo:.1f} to {100 * hi:.1f}",
                         "clear": "Yes" if lo > 0 or hi < 0 else "No"})
        show(fig, pd.DataFrame(rows), height=400, key="cmp_side_effects", stretch=True,
             subtitle="The ten most mentioned. \"Show data\" tells which differences are clear")


def page_drugs():
    ui.page_header("Drug comparison", "Ratings and side-effect mentions for drugs that treat the same condition.")
    res = need("drug_comparison.csv", "condition_summary.csv", "drug_product_groups.csv")
    if not res:
        return
    dc, cs, groups = res
    c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
    cond = c1.selectbox("Condition", cs["condition"].tolist(), key="dc_cond")
    n_max = int(dc.loc[dc["condition"] == cond, "n_reviews"].max())
    min_n = c2.slider("Minimum reviews per drug", 30, max(30, min(n_max, 500)), 30, step=10, key="dc_min")
    all_listings = c3.toggle("List brand and generic separately", value=False,
                             help="Drugs.com lists one review under both the brand and the "
                                  "generic name; by default each product is shown once.")
    d = dc[(dc["condition"] == cond) & (dc["n_reviews"] >= min_n)]
    listings = d
    if not all_listings:
        d = d[d["is_representative"]]
    d = d.sort_values("avg_rating")
    row = cs[cs["condition"] == cond].iloc[0]
    avg = row["condition_avg_rating"]
    ui.kpi_row([
        ("Drugs compared", len(d)),
        ("Condition reviews", f"{int(row['condition_reviews']):,}"),
        ("Average rating", f"{avg:.2f}", "of 10"),
        ("Side-effect mentions", f"{row['condition_side_effect_pct']:.1f}%", "of reviews"),
    ])

    t1, t5, t2, t3, t4 = st.tabs(["Ratings", "Compare two drugs", "Rating vs side effects",
                                  "Side-effect profile", "Table"])
    names = {"higher": "Above average", "no clear difference": "No clear difference",
             "lower": "Below average"}
    with t1:
        fig = go.Figure()
        for label, color in VS_COLORS.items():
            x = d[d["vs_condition"] == label]
            if x.empty:
                continue
            fig.add_scatter(
                x=x["avg_rating"], y=x["drugName"], mode="markers", name=names[label],
                marker=dict(size=9, color=color),
                error_x=dict(type="data", symmetric=False, array=x["ci_high"] - x["avg_rating"],
                             arrayminus=x["avg_rating"] - x["ci_low"], color=color, thickness=1.5, width=0),
                customdata=x[["ci_low", "ci_high", "n_reviews", "pct_positive"]],
                hovertemplate="%{y}<br>average %{x:.2f} (95% CI %{customdata[0]:.2f}–%{customdata[1]:.2f})"
                              "<br>%{customdata[2]:,} reviews, %{customdata[3]:.0f}% positive"
                              "<extra></extra>")
        fig.add_vline(x=avg, line=dict(color=INK2, width=1, dash="dot"), layer="below")
        fig.update_layout(title="Average rating with 95% confidence interval",
                          xaxis=dict(range=[1, 10.2], dtick=1),
                          yaxis=dict(categoryorder="array", categoryarray=d["drugName"].tolist()))
        show(fig, height=max(PAIR, 28 * len(d) + 80), key="ci",
             subtitle=f"Dotted line: {cond} average, {avg:.2f}")
    with t5:
        compare_two(listings, cond)
    with t2:
        se_avg = row["condition_side_effect_pct"]
        fig = go.Figure()
        for label, color in VS_COLORS.items():
            x = d[d["vs_condition"] == label]
            if x.empty:
                continue
            fig.add_scatter(
                x=x["side_effect_pct"], y=x["avg_rating"], mode="markers", name=names[label],
                marker=dict(size=np.clip(np.sqrt(x["n_reviews"]) * 0.9, 8, 44), color=color,
                            opacity=0.75, line=dict(color="#ffffff", width=1.5)),
                text=x["drugName"], customdata=x[["n_reviews", "top_side_effect"]],
                hovertemplate="%{text}<br>rating %{y:.2f}, side-effect mentions %{x:.0f}%"
                              "<br>%{customdata[0]:,} reviews, most mentioned: %{customdata[1]}"
                              "<extra></extra>")
        fig.add_hline(y=avg, line=dict(color=INK2, width=1, dash="dot"), layer="below")
        fig.add_vline(x=se_avg, line=dict(color=INK2, width=1, dash="dot"), layer="below")
        fig.update_layout(title="Average rating vs side-effect mentions",
                          xaxis=dict(title=dict(text="Reviews mentioning a side effect", standoff=12),
                                     ticksuffix="%"),
                          yaxis=dict(title="Average rating"))
        show(fig, height=480, key="quad",
             subtitle="Bubble size: number of reviews. Dotted lines: condition averages")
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
                colorbar=dict(title="%"),
                hovertemplate="%{y}, %{x}: %{z:.1f}%<extra></extra>"))
            fig.update_layout(title="Share of each drug's reviews with a mention",
                              xaxis=dict(tickangle=-40), yaxis=dict(autorange="reversed"))
            show(fig, height=max(360, 26 * len(p) + 180), key="profile",
                 subtitle="Drugs ordered by average rating, highest first")
    with t4:
        ranked = d.sort_values("avg_rating", ascending=False)
        with ui.card("dc_table", "Compared drugs"):
            table(ranked.drop(columns=["condition", "product_group", "is_representative"]))
            st.download_button("Download CSV", ranked.to_csv(index=False).encode("utf-8"),
                               file_name=f"drug_comparison_{cond.replace(' ', '_')}.csv",
                               mime="text/csv", type="primary")
        g = groups[groups["condition"] == cond]
        if not g.empty:
            with st.expander(f"Merged brand and generic listings ({len(g)} pairs)"):
                table(g)
    with st.expander("Notes"):
        st.markdown(
            "- A drug is above or below average only if its whole confidence interval lies on that side "
            "of the condition average. With many drugs, a few such differences appear by chance.\n"
            "- \"Compare two drugs\" tests the difference between the two averages directly, and offers brand and "
            "generic names. With many pairs to choose from, a few clear differences are chance.\n"
            "- Ratings are patient opinions. They do not show that one drug works better than another.\n"
            "- Condition averages use all reviews of the condition, including drugs filtered out here.")


# ===========================================================================
# 6. Trends
# ===========================================================================
def trend_lines(data, column, chosen, measure, title):
    """One line per chosen item: steel blue, navy, light steel and slate, told apart by dashes too."""
    fig = go.Figure()
    for (color, dash), name in zip(LINES, chosen):
        x = data[data[column] == name]
        fig.add_scatter(x=x["year"], y=x[measure], mode="lines+markers", name=name,
                        line=dict(color=color, width=2, dash=dash), marker=dict(size=6),
                        customdata=x["n_reviews"],
                        hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra>" + name + "</extra>")
    fig.update_layout(title=title, xaxis=dict(dtick=1))
    return fig


def page_trends():
    ui.page_header("Trends", "Ratings, side-effect mentions and review length by year.")
    res = need("trends_overall_year.csv", "trends_condition_year.csv", "trends_drug_year.csv")
    if not res:
        return
    ty, tc, td = res
    for col, (m, title) in zip(st.columns(3), [("avg_rating", "Average rating"),
                                               ("side_effect_pct", "Side-effect mentions (%)"),
                                               ("avg_words_per_review", "Words per review")]):
        fig = go.Figure(go.Scatter(x=ty["year"], y=ty[m], mode="lines+markers",
                                   line=dict(color=ACCENT, width=2), marker=dict(size=6),
                                   customdata=ty["n_reviews"],
                                   hovertemplate="%{x}: %{y}<br>%{customdata:,} reviews<extra></extra>"))
        fig.update_layout(title=title, xaxis=dict(dtick=3))
        with col:
            show(fig, ty[["year", "n_reviews", m]], height=220, key=f"trend_{m}", stretch=True)

    metrics = {"avg_rating": "Average rating", "pct_positive": "Positive reviews (%)",
               "side_effect_pct": "Side-effect mentions (%)",
               "avg_words_per_review": "Words per review", "n_reviews": "Reviews"}
    top8 = tc.groupby("condition")["n_reviews"].sum().sort_values(ascending=False).head(8).index.tolist()
    t1, t2 = st.tabs(["By condition", "By drug"])
    with t1:
        with ui.card("trend_cond_card"):
            c1, c2 = st.columns([3, 2])
            chosen = c1.multiselect("Conditions (up to 4)", top8, default=top8[:3], max_selections=4,
                                    key="trend_conds")
            m = c2.selectbox("Measure", list(metrics), format_func=metrics.get, key="trend_metric")
            if not chosen:
                ui.note("Choose at least one condition.")
            else:
                show(trend_lines(tc, "condition", chosen, m, f"{metrics[m]} by year"),
                     tc[tc["condition"].isin(chosen)], key="trend_cond", card=False)
    with t2:
        dcmp = load("drug_comparison.csv")
        with ui.card("trend_drug_card"):
            c1, c2, c3 = st.columns([2, 3, 2])
            cnd = c1.selectbox("Condition", top8, key="trend_drug_cond")
            reps = dcmp[(dcmp["condition"] == cnd) & dcmp["is_representative"]] \
                .sort_values("n_reviews", ascending=False)["drugName"].head(8).tolist() \
                if dcmp is not None else []
            drugs = c2.multiselect("Drugs (up to 4)", reps, default=reps[:3],
                                   max_selections=4, key=f"trend_drugs_{cnd}")
            md = c3.selectbox("Measure", list(metrics), format_func=metrics.get,
                              key="trend_drug_metric")
            if not drugs:
                ui.note("Choose at least one drug.")
            else:
                x = td[(td["condition"] == cnd) & td["drugName"].isin(drugs)]
                show(trend_lines(x, "drugName", drugs, md, f"{metrics[md]} by year"), x,
                     key="trend_drug", card=False)
    with st.expander("Notes"):
        st.markdown(
            "- Each review text is counted once per condition. Years with fewer than 10 reviews are left "
            "out. The drug list holds the eight most-reviewed products of the condition.\n"
            "- Reviews got longer over time, and longer reviews mention more side effects. A rising share "
            "of mentions does not show that drugs got worse.\n"
            "- Vertical axes do not start at zero.")


# ===========================================================================
# 7. Review analyzer
# ===========================================================================
EXAMPLES = {
    "Blank": "",
    "Mixed": "I have been on this pill for 3 months. My acne cleared up but I gained "
             "15 pounds and my mood swings are terrible. Not sure I will stay on it.",
    "Positive": "This medicine changed my life. No side effects at all, I finally sleep "
                "through the night and feel like myself again.",
    "Negative": "Worst experience ever. Severe nausea and headaches from the first day, "
                "and it did nothing for my pain. Would not recommend.",
    "Mismatch": "Terrible side effects. I was dizzy and sick every day, it did not help at all "
                "and I stopped taking it after two weeks.",
}
EXAMPLE_RATING = {"Mismatch": 9}                      # a rating that does not fit the text


def rating_check(given, predicted, mae):
    """
    Does the rating fit the text? The model is off by `mae` points on average, so a gap
    up to that size is a match and only a gap above twice that size is called a mismatch.
    """
    gap = abs(given - predicted)
    start = f"You gave {given}, the text reads like {predicted:.1f}. "
    if gap <= mae:
        ui.verdict("Match", start + f"The gap is within the model's average error of {mae:.1f} points.")
    elif gap <= 2 * mae:
        ui.verdict("Not conclusive", start + f"The gap is {gap:.1f} points. The model is often off by this much, "
                   "so this is not a mismatch.")
    else:
        ui.verdict("Clear mismatch", start + f"The gap of {gap:.1f} points is more than twice the model's "
                   f"average error of {mae:.1f}.", flag=True)
    ui.rating_scale(given, predicted, mae)


def page_live():
    ui.page_header("Review analyzer",
                   "Predicts sentiment and rating from the text of one review. "
                   "For demonstration only, not for medical decisions.")
    model = live_model()
    if model is None:
        ui.note("Live model files not found. Run step 06: python run_all.py --only 06")
        return
    conds_list = load("eda_top_conditions.csv")
    meta = model.meta
    reg = load("final_regression_metrics.csv")
    mae = None if reg is None else float(
        reg[reg["model"].str.startswith("Linear") & (reg["metric"] == "mae")]["value"].iloc[0])
    result = None
    left, right = st.columns(2)
    with left:
        with ui.card("live_input", "Review", height="stretch"):
            ex = st.segmented_control("Example", list(EXAMPLES), selection_mode="single",
                                      default="Blank", key="live_example") or "Blank"
            c1, c2 = st.columns(2)
            cond = c1.selectbox("Condition (optional)",
                                ["Not specified"] + (conds_list["condition"].head(50).tolist()
                                                     if conds_list is not None else []),
                                key="live_cond")
            given = c2.selectbox("Your rating (optional)", ["Not given"] + list(range(1, 11)),
                                 index=EXAMPLE_RATING.get(ex, 0), key=f"live_rating_{ex}")
            text = st.text_area("Text", value=EXAMPLES[ex], height=150, key=f"live_text_{ex}",
                                placeholder="It helped my pain but I get headaches every morning.")
    with right:
        with ui.card("live_output", "Result", height="stretch"):
            if not text.strip():
                ui.note("Enter a review or choose an example. The result appears here.")
            else:
                result = model.predict(text)
                se_found = find_side_effects(text, None if cond == "Not specified" else cond)
                ui.result_summary(result["label"], result["p_positive"], result["rating"], meta["mixed_band"])
                if result["known_terms"] < 3:
                    ui.note(f"Only {result['known_terms']} word(s) of this text carry weight in the model, "
                            "so this result is not reliable.")
                elif given != "Not given" and mae:
                    ui.section_label("Your rating against the text")
                    rating_check(given, result["rating"], mae)
                ui.section_label("Side-effect mentions")
                if se_found:
                    ui.side_effect_tags(se_found)
                else:
                    ui.note("None found")
    top = result["contributions"][:12] if result else []
    if top:
        t = pd.DataFrame(top, columns=["term", "effect"])
        fig = hbars(t["effect"], t["term"], [GREEN if v > 0 else RED for v in t["effect"]], "+.3f",
                    hovertemplate="%{y}: %{x:+.3f}<extra></extra>")
        fig.update_layout(title="Words with the largest effect")
        show(fig, t, height=max(160, 26 * len(t) + 24), key="live_words",
             subtitle="Effect on the log-odds. Green: towards positive. Red: towards negative")
    low, high = meta["mixed_band"]
    with st.expander("Notes"):
        st.markdown(
            f"- The model has a test accuracy of {meta['test_binary_accuracy']:.3f} and a ROC AUC of "
            f"{meta['test_binary_roc_auc']:.3f}. A positive probability between {low} and {high} is shown "
            "as uncertain.\n"
            "- The rating comes from a linear regression. It tends towards the middle of the scale and "
            "rarely gives 1 or 10, so the rating check only reports large gaps. A mismatch does not mean "
            "that the writer is wrong.\n"
            "- It learnt patterns from past reviews and knows nothing about the drug or the patient.\n"
            "- Negated phrases such as \"no nausea\" are not counted as side-effect mentions. The "
            "condition is used only by these rules.\n"
            "- Text typed here is processed in memory and not stored.")


# ===========================================================================
# 8. Methodology
# ===========================================================================
METHODOLOGY = """
### Pipeline

The pipeline runs on Apache Spark 3.5.

1. Load the raw CSV files from HDFS, clean them and write Parquet.
2. Check for review texts that appear in both the training and the test data, and remove them.
3. Train MLlib classifiers on TF-IDF features, tuned on validation data.
4. Fit LDA topics per condition, with k chosen on held-out data.
5. Extract side-effect mentions with a dictionary.
6. Compare drugs within a condition using 95% confidence intervals.

### Limits

- **Self-selection.** People with very good or very bad experiences are more likely to write a review.
  Ratings measure satisfaction, not how well a drug works. Opioids and sedatives, for example, get some
  of the highest ratings.
- **No clinical context.** Dose, other medicines, diagnosis and duration are unknown or unverified.
- **Duplicates.** The same review is listed under brand and generic names. It was de-duplicated for
  modelling, and the listings were grouped for drug comparison.
- **Dictionary.** The extraction misses unusual wording and cannot always tell a past symptom from a new
  side effect. Precision was checked by hand on random samples.
- **Models.** Predictions can be wrong, especially for mixed reviews (5–6), sarcasm and very short texts.
- **Many comparisons.** With hundreds of drugs, some above-average results will appear by chance.

### Privacy

- The reviews are public and contain no names, but they describe health, sex, mental health and drug use.
  Free text can still identify a person through rare conditions, places, dates or family details.
- The data is used in aggregate, only short excerpts are shown, and no attempt is made to link reviews to
  people.
- Text typed in the review analyzer is not saved.

### Not medical advice

Choosing or changing a medicine is a decision for a patient and a clinician.
"""


def page_about():
    ui.page_header("Methodology", "How the results were produced and what they cannot show.")
    with st.container(key="prose"):
        st.markdown(METHODOLOGY)


# ===========================================================================
# Sidebar navigation
# ===========================================================================
PAGES = {
    "Overview": page_overview,
    "Models": page_models,
    "Topics": page_topics,
    "Side effects": page_side_effects,
    "Drug comparison": page_drugs,
    "Trends": page_trends,
    "Review analyzer": page_live,
    "Methodology": page_about,
}

with st.sidebar:
    ui.sidebar_brand()
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed")
    ui.sidebar_footer()

# One keyed container per page: a new key is a new element, so its fade-in plays on a page change.
with st.container(key="page_" + page.lower().replace(" ", "_")):
    PAGES[page]()
