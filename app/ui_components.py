"""
ui_components.py - design system for the dashboard (layout only, no data logic).

Rules: cool slate greys, muted steel blue as the only accent (ACCENT), navy sidebar, flat
surfaces with a 1px border and 8px corners. POSITIVE / NEGATIVE / NEUTRAL are used only
for polarity, SECONDARY only in charts with several series. The logo is app/logo.svg;
app/favicon.png is the same drawing at 64 x 64.

The font is Inter (Google Fonts). Without internet the browser falls back to the
system font, nothing breaks.
"""

import base64
import html
import re
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

ACCENT = "#4F7CAC"
SECONDARY = "#2C5282"
POSITIVE, NEGATIVE, NEUTRAL = "#2F855A", "#C53030", "#64748B"
INK, INK2, MUTED = "#1F2D3D", "#5A6B7C", "#5A6B7C"
BORDER, HOVER, CANVAS, SURFACE = "#E2E8F0", "#EEF2F7", "#F7F9FB", "#FFFFFF"
BORDER_HOVER, BORDER_STRONG = "#CBD5E1", "#7FA6CE"
# dark sidebar: surface, border, accent on dark, then text from strong to quiet
SIDE, SIDE_BORDER, SIDE_ACTIVE, SIDE_ACCENT = "#1B2A4A", "#263A5E", "rgba(79, 124, 172, .22)", "#7FA6CE"
SIDE_TITLE, SIDE_TEXT, SIDE_SUB = "#FFFFFF", "#CBD5E1", "#94A3B8"
FONT_STACK = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
LOGO = base64.b64encode((Path(__file__).parent / "logo.svg").read_bytes()).decode()

# No blank lines inside: Markdown would end the HTML block there.
CSS = f"""
<link rel="stylesheet"
      href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
/* ---------- typography ---------- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th,
.stApp [data-baseweb="select"] div, .stApp [data-testid="stMarkdownContainer"] {{
  font-family: {FONT_STACK};
}}
.stApp [data-testid="stWidgetLabel"] p {{ font-size: 12px; font-weight: 500; color: {MUTED}; }}
/* ---------- canvas and Streamlit chrome ---------- */
.stApp {{ background: {CANVAS}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSkipToContent"] {{ color: {INK} !important; }}
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], .stDeployButton, [data-testid="stDecoration"] {{
  display: none !important;
}}
[data-testid="stMainBlockContainer"], .block-container {{
  padding: 1.2rem 2.5rem 3rem !important; max-width: 1280px;
}}
@media (max-width: 768px) {{   /* phones: leave room for the sidebar button */
  [data-testid="stMainBlockContainer"], .block-container {{ padding: 3.5rem 1rem 3rem !important; }}
}}
/* the element that carries this stylesheet must not take up a row */
[data-testid="stElementContainer"]:has(style) {{ display: none; }}
/* Streamlit pulls markdown up by 1rem; our own blocks must keep their spacing */
[data-testid="stMarkdownContainer"]:has(> .page-title, > .kpi-grid, > .result, > .gauge, > .tags, > .note, > .verdict, > .versus) {{
  margin-bottom: 0;
}}
[data-testid="stMarkdownContainer"]:has(> .card-title, > .section-label) {{ margin-bottom: -8px; }}
/* 24px between sections */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"], [class*="st-key-page_"],
.stTabs [role="tabpanel"] > [data-testid="stVerticalBlock"] {{ gap: 24px; }}
[data-testid="stHorizontalBlock"] {{ gap: 24px; }}
/* ---------- form controls: white fields, grey selection ---------- */
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"]:has(input),
[data-testid="stTextAreaRootElement"] {{ background: {SURFACE}; }}
[data-testid="stTextAreaRootElement"] textarea {{ background: transparent; }}
[data-testid="stMultiSelect"] [data-tag] {{ background: {HOVER}; color: {INK}; }}
[data-testid="stMultiSelect"] [data-tag] button {{ color: {MUTED}; }}
.stApp button[data-variant="segmented_control"] {{ background: {SURFACE}; border-color: {BORDER}; color: {INK2}; }}
.stApp button[data-variant="segmented_control"][data-selected="true"] {{
  background: {HOVER} !important; border-color: {BORDER} !important; color: {SECONDARY} !important;
}}
/* ---------- sidebar ---------- */
[data-testid="stSidebarContent"] {{ padding-left: 12px; padding-right: 12px; }}
[data-testid="stSidebarUserContent"] {{ padding-left: 0; padding-right: 0; }}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([role="radiogroup"]),
section[data-testid="stSidebar"] [data-testid="stRadio"] {{ width: 100%; }}
section[data-testid="stSidebar"] {{ background: {SIDE}; border-right: 1px solid {SIDE_BORDER}; }}
[data-testid="stSidebarCollapseButton"] span {{ color: {SIDE_SUB}; }}
.brand {{ display: flex; align-items: center; gap: 10px; padding: 0 10px 16px; }}
.brand img {{ flex: none; display: block; width: 32px; height: 32px; }}
.brand-title {{ color: {SIDE_TITLE}; font-weight: 600; font-size: 16px; line-height: 18px; letter-spacing: -.02em; }}
.brand-sub {{ color: {SIDE_SUB}; font-size: 11px; font-weight: 400; line-height: 14px; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
  width: 100%; margin: 0; padding: 6px 10px 6px 7px; cursor: pointer;
  border-left: 3px solid transparent; border-radius: 0 6px 6px 0;
  transition: background-color .15s ease, border-color .15s ease;
}}
/* hide the radio circle, keep the label */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{
  display: none;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
  font-size: 14px; color: {SIDE_TEXT}; transition: color .15s ease;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(255, 255, 255, .07); }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover p {{ color: {SIDE_TITLE}; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
  background: {SIDE_ACTIVE}; border-left-color: {SIDE_ACCENT};
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{
  color: {SIDE_TITLE}; font-weight: 500;
}}
.side-foot {{
  margin: 16px 10px 0; padding-top: 16px; border-top: 1px solid {SIDE_BORDER};
  font-size: 12px; line-height: 1.5; color: {SIDE_SUB};
}}
.side-foot div + div {{ margin-top: 10px; }}
/* ---------- page header ---------- */
.page-title {{
  font-size: 22px; font-weight: 600; color: {INK}; letter-spacing: -.02em; line-height: 1.3;
}}
.page-sub {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
/* ---------- KPI cards ---------- */
.kpi-grid {{ display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 16px; }}
.kpi {{
  box-sizing: border-box; height: 96px; display: flex; flex-direction: column;
  justify-content: center; padding: 16px 20px; background: {SURFACE};
  border: 1px solid {BORDER}; border-radius: 8px; overflow: hidden; white-space: nowrap;
}}
.kpi-label {{ font-size: 12px; font-weight: 500; line-height: 16px; color: {MUTED}; }}
.kpi-value {{
  margin-top: 4px; height: 32px; font-size: 24px; font-weight: 600; line-height: 32px; color: {INK};
  font-variant-numeric: tabular-nums; letter-spacing: -.01em;
}}
.kpi-note {{ margin-left: 8px; font-size: 12px; font-weight: 400; letter-spacing: 0; color: {MUTED}; }}
.kpi-lead, .kpi-lead:hover {{ border-color: {BORDER_STRONG}; }}
.kpi-lead .kpi-label {{ color: {SECONDARY}; }}
@media (max-width: 1100px) {{
  .kpi-grid {{ grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }}
}}
/* ---------- cards (st.container with key "card_...") ---------- */
[class*="st-key-card_"] {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 16px 20px;
}}
.card-title {{ font-size: 14px; font-weight: 600; line-height: 20px; color: {INK}; }}
.card-sub {{ font-size: 12px; line-height: 18px; color: {MUTED}; }}
/* chart legend, left-aligned under the card title */
.legend {{ display: flex; flex-wrap: wrap; gap: 4px 16px; min-height: 16px; margin-top: 8px; font-size: 12px; color: {INK2}; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; line-height: 16px; }}
.legend i {{ width: 8px; height: 8px; border-radius: 2px; }}
.legend i.line {{ width: 16px; height: 0; border-radius: 0; border-top: 2px solid; }}
/* ---------- motion: short and quiet ---------- */
@keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
[class*="st-key-page_"] {{ animation: fadeIn .18s ease; }}
.kpi, [class*="st-key-card_"] {{ transition: border-color .15s ease, box-shadow .15s ease; }}
.kpi:hover, [class*="st-key-card_"]:hover {{
  border-color: {BORDER_HOVER}; box-shadow: 0 1px 2px rgba(31, 45, 61, .05);
}}
@media (prefers-reduced-motion: reduce) {{
  [class*="st-key-page_"] {{ animation: none; }}
}}
/* ---------- tabs: plain underline ---------- */
.stTabs [role="tablist"] {{ gap: 20px; }}
.stTabs [data-testid="stTab"] {{ padding: 8px 0; background: transparent; }}
.stTabs [data-testid="stTab"] p {{ font-size: 13px; font-weight: 500; color: {MUTED}; }}
.stTabs [data-testid="stTab"]:hover p,
.stTabs [data-testid="stTab"][data-selected="true"] p {{ color: {INK}; }}
/* ---------- expanders: bordered on the page, plain text inside a card ---------- */
[data-testid="stExpander"] details {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px;
}}
[data-testid="stExpander"] summary p {{ font-size: 13px; font-weight: 500; color: {INK2}; }}
[data-testid="stExpander"] li {{ font-size: 13px; line-height: 1.6; color: {INK2}; }}
[data-testid="stExpanderDetails"] p {{ font-size: 13px; line-height: 1.6; color: {INK2}; }}
[class*="st-key-card_"] [data-testid="stExpander"] details {{ border: none; }}
[class*="st-key-card_"] [data-testid="stExpander"] summary {{
  padding: 0; min-height: 0; background: transparent;
}}
[class*="st-key-card_"] [data-testid="stExpander"] summary p {{ font-size: 12px; color: {MUTED}; }}
[class*="st-key-card_"] [data-testid="stExpanderDetails"] {{ padding: 8px 0 0; }}
/* ---------- review analyzer ---------- */
.result {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); white-space: nowrap; }}
.result > div + div {{ border-left: 1px solid {BORDER}; padding-left: 20px; }}
.pill {{
  display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 14px; font-weight: 600;
  line-height: 22px; letter-spacing: 0; vertical-align: top; margin-top: 2px;
}}
.pill-positive {{ background: #F0FAF5; color: {POSITIVE}; }}
.pill-negative {{ background: #FDF2F2; color: {NEGATIVE}; }}
.pill-uncertain {{ background: #F1F5F9; color: {NEUTRAL}; }}
.pill-flag {{ background: {SECONDARY}; color: #FFFFFF; }}
.verdict {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }}
.verdict .pill {{ margin-top: 0; white-space: nowrap; }}
.verdict .note {{ flex: 1 1 260px; }}
/* ---------- two drugs side by side ---------- */
.versus {{ width: 100%; border-collapse: collapse; font-size: 13px; color: {INK}; font-variant-numeric: tabular-nums; }}
.versus th, .versus td {{ border: none; border-bottom: 1px solid {BORDER}; padding: 10px 8px; text-align: right; vertical-align: top; }}
.versus th:first-child, .versus td:first-child {{ text-align: left; padding-left: 0; color: {MUTED}; font-weight: 500; }}
.versus thead th {{ font-weight: 600; color: {INK}; }}
.versus tbody tr:last-child td {{ border-bottom: none; }}
.versus small {{ display: block; font-size: 12px; color: {MUTED}; }}
.gauge {{ position: relative; height: 6px; border-radius: 3px; background: {BORDER}; margin-top: 8px; }}
.gauge-band {{ position: absolute; top: 0; bottom: 0; background: {NEUTRAL}; }}
.gauge-marker {{
  position: absolute; top: -5px; width: 3px; height: 16px; margin-left: -1.5px; border-radius: 2px;
  background: {INK}; box-shadow: 0 0 0 2px {SURFACE};
}}
.gauge-scale {{
  display: flex; justify-content: space-between; margin-top: 8px; font-size: 12px; color: {MUTED};
}}
.tags {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.tag {{
  padding: 4px 10px; border: 1px solid {BORDER}; border-radius: 6px; font-size: 13px;
  font-weight: 500; color: {INK};
}}
.tag small {{ margin-left: 6px; font-size: 12px; font-weight: 400; color: {MUTED}; }}
.section-label {{ font-size: 12px; font-weight: 500; color: {MUTED}; }}
.note {{ font-size: 13px; line-height: 1.5; color: {INK2}; }}
/* ---------- long text (methodology) ---------- */
.st-key-prose {{ max-width: 720px; }}
.st-key-prose h3 {{ font-size: 15px; font-weight: 600; letter-spacing: -.01em; padding: 12px 0 4px; }}
.st-key-prose p, .st-key-prose li {{ font-size: 14px; line-height: 1.65; color: {INK2}; }}
</style>
"""


def _html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def inject_css():
    _html(CSS)


def page_header(title, subtitle):
    _html(f'<div class="page-title">{html.escape(title)}</div>'
          f'<div class="page-sub">{html.escape(subtitle)}</div>')


def kpi_row(cards, lead=False):
    """
    cards: list of (label, value) or (label, value, short note) -> equal-size cards.
    lead: stronger border on the first card, for the number the rest of the page builds on.
    """
    cells = []
    for i, (label, value, *note_text) in enumerate(cards):
        cls = "kpi kpi-lead" if lead and i == 0 else "kpi"
        extra = f'<span class="kpi-note">{html.escape(str(note_text[0]))}</span>' if note_text else ""
        cells.append(f'<div class="{cls}"><div class="kpi-label">{html.escape(label)}</div>'
                     f'<div class="kpi-value">{html.escape(str(value))}{extra}</div></div>')
    _html(f'<div class="kpi-grid" style="--n:{len(cells)}">{"".join(cells)}</div>')


@contextmanager
def card(key, title=None, subtitle=None, height="content"):
    """White bordered card, styled by CSS through its key. height="stretch" fills the column."""
    box = st.container(key="card_" + re.sub(r"[^A-Za-z0-9_-]", "_", str(key)), height=height)
    with box:
        if title:
            card_header(title, subtitle)
        yield box


def card_header(title, subtitle=None, legend=(), legend_space=False):
    """
    legend: list of (name, colour, line style or None for a filled square).
    legend_space: keep an empty legend row, so the plot lines up with a neighbour that has one.
    """
    sub = f'<div class="card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    items = ""
    for name, color, line in legend:
        mark = (f'<i class="line" style="border-color:{color};border-top-style:{line}"></i>' if line
                else f'<i style="background:{color}"></i>')
        items += f"<span>{mark}{html.escape(name)}</span>"
    leg = f'<div class="legend">{items}</div>' if items or legend_space else ""
    _html(f'<div class="card-title">{html.escape(title)}</div>{sub}{leg}')


def section_label(text):
    _html(f'<div class="section-label">{html.escape(text)}</div>')


def note(text):
    """Plain grey text for messages, empty states and short caveats."""
    _html(f'<div class="note">{html.escape(text)}</div>')


def sidebar_brand():
    _html('<div class="brand">'
          f'<img src="data:image/svg+xml;base64,{LOGO}" alt="">'
          '<div><div class="brand-title">MedPulse</div>'
          '<div class="brand-sub">Drug review analytics</div></div></div>')


def sidebar_footer():
    _html('<div class="side-foot">'
          '<div>Drugs.com patient reviews, 2008–2017. Opinions, not medical advice.</div>'
          '<div>CS323 Big Data<br>Afia Aziz (231561)<br>Zumer Dhillun (231597)</div></div>')


def result_summary(label, p_positive, rating, band):
    """Sentiment, probability and rating, then the probability scale with the uncertain band."""
    text = label if label in ("Positive", "Negative") else "Uncertain"
    low, high = band
    _html(
        '<div class="result">'
        '<div><div class="kpi-label">Sentiment</div>'
        f'<div class="kpi-value" data-label="{html.escape(label)}">'
        f'<span class="pill pill-{text.lower()}">{text}</span></div></div>'
        '<div><div class="kpi-label">Positive probability</div>'
        f'<div class="kpi-value">{p_positive:.2f}</div></div>'
        '<div><div class="kpi-label">Predicted rating</div>'
        f'<div class="kpi-value">{rating:.1f}<span class="kpi-note">of 10</span></div></div></div>')
    _html(
        '<div class="gauge">'
        f'<div class="gauge-band" style="left:{low * 100:.1f}%;width:{(high - low) * 100:.1f}%"></div>'
        f'<div class="gauge-marker" style="left:{p_positive * 100:.1f}%"></div></div>'
        f'<div class="gauge-scale"><span>Negative</span><span>Uncertain {low:.2f}–{high:.2f}</span>'
        '<span>Positive</span></div>')


def verdict(label, text, flag=False):
    """A short conclusion as a pill, then one sentence. flag=True makes the pill stand out."""
    _html(f'<div class="verdict"><span class="pill pill-{"flag" if flag else "uncertain"}">{html.escape(label)}</span>'
          f'<div class="note">{html.escape(text)}</div></div>')


def rating_scale(given, predicted, error):
    """1-10 scale: the band is the predicted rating +/- the typical error, the mark is the given rating."""
    def pos(r):
        return (min(10.0, max(1.0, r)) - 1) / 9 * 100
    low, high = pos(predicted - error), pos(predicted + error)
    _html(
        '<div class="gauge">'
        f'<div class="gauge-band" style="left:{low:.1f}%;width:{high - low:.1f}%"></div>'
        f'<div class="gauge-marker" style="left:{pos(given):.1f}%"></div></div>'
        '<div class="gauge-scale"><span>1</span><span>Band: what the text suggests. Mark: your rating</span>'
        '<span>10</span></div>')


def versus_table(name_a, name_b, rows):
    """rows: list of (measure, (value, note) for drug a, (value, note) for drug b)."""
    def cell(v):
        return f'<td>{html.escape(v[0])}<small>{html.escape(v[1])}</small></td>'
    body = "".join(f"<tr><td>{html.escape(m)}</td>{cell(a)}{cell(b)}</tr>" for m, a, b in rows)
    _html(f'<table class="versus"><thead><tr><th></th><th>{html.escape(name_a)}</th>'
          f'<th>{html.escape(name_b)}</th></tr></thead><tbody>{body}</tbody></table>')


def side_effect_tags(found):
    """found: {category: [matched words]} from find_side_effects (user text -> escaped)."""
    tags = []
    for cat, words in found.items():
        w = ", ".join(words) if isinstance(words, (list, tuple, set)) else str(words)
        tags.append(f'<span class="tag">{html.escape(cat)}<small>{html.escape(w)}</small></span>')
    _html(f'<div class="tags">{"".join(tags)}</div>')
