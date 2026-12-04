"""
ui_components.py - design system for the dashboard (layout only, no data logic).

Icons: Google Material Symbols (Rounded). Streamlit ships this icon font itself,
so icons work offline:
  * in Streamlit widgets (tabs, radio, buttons, expanders) as ":material/<name>:"
  * in our own HTML (hero, KPI cards, badges) via icon("<name>"), which uses the
    same "Material Symbols Rounded" font
Icon names: https://fonts.google.com/icons (Rounded style).

The text font is Inter (Google Fonts). Without internet the browser falls back
to the system font, nothing breaks.
"""

import html
import re
from contextlib import contextmanager

import streamlit as st

# Palette (Tailwind slate scale + accents)
NAVY, SLATE_BG, CARD, BORDER = "#0F172A", "#F1F5F9", "#FFFFFF", "#E2E8F0"
TEXT, MUTED, SKY, ROYAL = "#0F172A", "#64748B", "#38BDF8", "#2563EB"
EMERALD, AMBER, RED = "#10B981", "#F59E0B", "#EF4444"
FONT_STACK = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet"
      href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
/* ---------- typography ---------- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th,
.stApp [data-baseweb="select"] div, .stApp [data-testid="stMarkdownContainer"] {{
  font-family: {FONT_STACK};
}}
.ms {{
  font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal;
  font-size: 18px; line-height: 1; letter-spacing: normal; text-transform: none;
  display: inline-block; white-space: nowrap; direction: ltr; vertical-align: middle;
  -webkit-font-feature-settings: "liga"; font-feature-settings: "liga";
  -webkit-font-smoothing: antialiased;
}}

/* ---------- canvas & streamlit chrome ---------- */
.stApp {{ background: {SLATE_BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], .stDeployButton, [data-testid="stDecoration"] {{
  display: none !important;
}}
[data-testid="stMainBlockContainer"], .block-container {{
  padding-top: 1.2rem !important; padding-bottom: 3rem; max-width: 1440px;
}}

/* ---------- dark sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {NAVY}; border-right: 1px solid #1E293B; }}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] div {{
  color: #CBD5E1;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span {{ color: #94A3B8; }}
.brand {{ display: flex; align-items: center; gap: 12px; padding: 4px 4px 18px; }}
.brand-logo {{
  width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, {ROYAL}, {SKY}); box-shadow: 0 6px 18px rgba(37,99,235,.35);
}}
.brand-logo .ms {{ color: #FFFFFF !important; font-size: 24px; }}
.brand-title {{ color: #F8FAFC !important; font-weight: 700; font-size: 17px; letter-spacing: -.01em; }}
.brand-sub {{ color: #94A3B8 !important; font-size: 11.5px; margin-top: 2px; }}
.nav-heading {{
  color: #64748B !important; font-size: 10.5px; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; padding: 6px 12px 6px;
}}
/* sidebar radio -> navigation pills */
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
  width: 100%; margin: 0; padding: 9px 12px; border-radius: 10px; cursor: pointer;
  transition: background .15s ease;
}}
/* hide the radio circle, keep the label */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{
  display: none;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(148,163,184,.10); }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
  background: rgba(37,99,235,.24); box-shadow: inset 3px 0 0 {SKY};
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] span {{
  color: #F8FAFC !important; font-weight: 600;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
  font-size: 14px; display: flex; align-items: center;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] span[role="img"] {{
  margin-right: 8px; font-size: 19px; color: #94A3B8;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] span[role="img"] {{
  color: {SKY} !important;
}}
.side-card {{
  margin-top: 22px; padding: 14px 16px; border-radius: 14px;
  background: rgba(30,41,59,.65); border: 1px solid rgba(148,163,184,.16);
}}
.side-card .label {{
  color: #64748B !important; font-size: 10.5px; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; margin-bottom: 6px;
}}
.side-card .team {{ color: #F1F5F9 !important; font-weight: 600; font-size: 13.5px; }}
.side-card .ids {{ color: #94A3B8 !important; font-size: 12px; margin-bottom: 10px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
.chip {{
  font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 999px;
  background: rgba(56,189,248,.12); color: {SKY} !important; border: 1px solid rgba(56,189,248,.25);
}}
.side-card .disclaimer {{ color: #94A3B8 !important; font-size: 11.5px; line-height: 1.45; }}

/* ---------- hero ---------- */
.hero {{ padding: 6px 2px 18px; }}
.hero-pill {{
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
  background: #DBEAFE; color: #1D4ED8; font-size: 12px; font-weight: 600; letter-spacing: .02em;
}}
.hero-pill .ms {{ font-size: 16px; color: #1D4ED8; }}
.hero-title {{
  font-size: 26px; font-weight: 700; color: {TEXT}; letter-spacing: -.02em; margin: 10px 0 4px;
  line-height: 1.2;
}}
.hero-desc {{ font-size: 14.5px; color: {MUTED}; margin: 0; }}

/* ---------- KPI cards ---------- */
.kpi-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px;
  margin: 2px 0 16px;
}}
.kpi {{
  position: relative; overflow: hidden; background: {CARD}; border: 1px solid {BORDER};
  border-radius: 14px; padding: 16px 18px 14px; box-shadow: 0 4px 16px rgba(15,23,42,.04);
}}
.kpi::before {{
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px; background: var(--accent);
}}
.kpi-label {{
  display: flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 600;
  letter-spacing: .06em; text-transform: uppercase; color: {MUTED};
}}
.kpi-label .ms {{ font-size: 16px; color: var(--accent); }}
.kpi-value {{
  font-size: 28px; font-weight: 700; color: {TEXT}; margin-top: 8px; line-height: 1.15;
  font-variant-numeric: tabular-nums; letter-spacing: -.02em;
}}
.kpi-badge {{
  display: inline-block; margin-top: 8px; padding: 2px 9px; border-radius: 999px;
  font-size: 11.5px; font-weight: 500; background: #F1F5F9; color: #475569;
}}

/* ---------- cards (st.container with key "card_...") ---------- */
[class*="st-key-card_"] {{
  background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 20px 24px; box-shadow: 0 4px 16px rgba(15,23,42,.04);
}}
.card-title {{
  display: flex; align-items: center; gap: 8px; font-size: 15px; font-weight: 600;
  color: {TEXT}; letter-spacing: -.01em;
}}
.card-title .ms {{ font-size: 20px; color: {ROYAL}; }}
.card-sub {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}

/* ---------- tabs, buttons, expanders ---------- */
/* sub-tabs as a segmented control */
.stTabs [role="tablist"] {{
  gap: 4px; padding: 4px; background: #E2E8F0; border-radius: 12px; width: fit-content;
  max-width: 100%; flex-wrap: wrap; border: none; margin-bottom: 6px;
}}
.stTabs [data-testid="stTab"] {{
  padding: 7px 14px; border-radius: 9px; transition: background .15s ease;
}}
.stTabs [data-testid="stTab"]:hover {{ background: rgba(255,255,255,.55); }}
.stTabs [data-testid="stTab"][data-selected="true"] {{
  background: {CARD}; box-shadow: 0 1px 3px rgba(15,23,42,.10);
}}
.stTabs [data-testid="stTab"] p {{
  display: flex; align-items: center; gap: 6px; font-weight: 500; font-size: 13.5px; color: #475569;
}}
.stTabs [data-testid="stTab"][data-selected="true"] p {{ color: {TEXT}; font-weight: 600; }}
.stTabs [data-testid="stTab"] span[role="img"] {{ font-size: 18px; }}
.stTabs [data-testid="stTab"][data-selected="true"] span[role="img"] {{ color: {ROYAL}; }}
[data-testid="stExpander"] details {{ border-radius: 10px; border-color: {BORDER}; }}

/* ---------- live analyzer ---------- */
.diag-badge {{
  display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: 999px;
  font-weight: 700; font-size: 14px; letter-spacing: .06em;
}}
.diag-badge .ms {{ font-size: 22px; }}
.diag-pos {{ background: #D1FAE5; color: #047857; }}  .diag-pos .ms {{ color: #047857; }}
.diag-neg {{ background: #FEE2E2; color: #B91C1C; }}  .diag-neg .ms {{ color: #B91C1C; }}
.diag-mix {{ background: #FEF3C7; color: #B45309; }}  .diag-mix .ms {{ color: #B45309; }}
.diag-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 16px 0 6px; }}
.diag-stat {{ background: #F8FAFC; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 14px; }}
.diag-stat .k {{ font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; }}
.diag-stat .v {{ font-size: 26px; font-weight: 700; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.gauge-wrap {{ margin: 14px 0 4px; }}
.gauge-head {{ display: flex; justify-content: space-between; font-size: 12px; color: {MUTED}; margin-bottom: 6px; }}
.gauge {{ position: relative; height: 14px; border-radius: 999px; background: #E2E8F0; overflow: hidden; }}
.gauge-fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }}
.gauge-band {{
  position: absolute; top: 0; bottom: 0; background: repeating-linear-gradient(
    45deg, rgba(245,158,11,.35) 0 4px, rgba(245,158,11,.15) 4px 8px);
}}
.gauge-marker {{ position: absolute; top: -3px; width: 3px; height: 20px; background: {TEXT}; border-radius: 2px; }}
.gauge-scale {{ display: flex; justify-content: space-between; font-size: 11px; color: #94A3B8; margin-top: 4px; }}
.se-pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.se-pill {{
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 999px;
  background: #FEF2F2; border: 1px solid #FECACA; color: #991B1B; font-size: 13px; font-weight: 600;
}}
.se-pill .ms {{ font-size: 16px; color: #DC2626; }}
.se-pill small {{ font-weight: 500; color: #B91C1C; opacity: .8; }}
.empty-state {{
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px;
  min-height: 260px; color: {MUTED}; text-align: center; font-size: 14px;
}}
.empty-state .ms {{ font-size: 40px; color: #CBD5E1; }}
.section-label {{
  font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: {MUTED}; margin: 18px 0 8px;
}}
</style>
"""


def inject_css():
    # Markdown ends an HTML block at a blank line, so the CSS must not contain any.
    st.markdown(re.sub(r"\n\s*\n", "\n", CSS), unsafe_allow_html=True)


def icon(name, cls="ms"):
    """A Material Symbols (Rounded) icon for our own HTML."""
    return f'<span class="{cls}" aria-hidden="true">{html.escape(name)}</span>'


def hero(category, title, description, icon_name):
    st.markdown(
        f'<div class="hero"><span class="hero-pill">{icon(icon_name)}{html.escape(category)}</span>'
        f'<div class="hero-title">{html.escape(title)}</div>'
        f'<p class="hero-desc">{html.escape(description)}</p></div>',
        unsafe_allow_html=True)


ACCENTS = {"blue": ROYAL, "emerald": EMERALD, "amber": AMBER, "red": RED, "sky": SKY}


def kpi_card(label, value, accent="blue", icon_name=None, badge=None):
    """HTML for one KPI card (use kpi_row to place several)."""
    color = ACCENTS.get(accent, accent)
    ic = icon(icon_name) if icon_name else ""
    b = f'<div class="kpi-badge">{html.escape(str(badge))}</div>' if badge else ""
    return (f'<div class="kpi" style="--accent:{color}">'
            f'<div class="kpi-label">{ic}{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(str(value))}</div>{b}</div>')


def kpi_row(cards):
    """cards: list of kpi_card(...) strings -> one responsive grid."""
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _safe_key(key):
    return "card_" + re.sub(r"[^A-Za-z0-9_-]", "_", str(key))


@contextmanager
def card(key, title=None, icon_name=None, subtitle=None):
    """A white SaaS card (st.container styled by CSS through its key)."""
    try:
        box = st.container(key=_safe_key(key))
    except TypeError:            # older Streamlit without container keys
        box = st.container(border=True)
    with box:
        if title:
            card_header(title, icon_name, subtitle)
        yield box


def card_header(title, icon_name=None, subtitle=None):
    ic = icon(icon_name) if icon_name else ""
    sub = f'<div class="card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{ic}{html.escape(title)}</div>{sub}',
                unsafe_allow_html=True)


def section_label(text):
    st.markdown(f'<div class="section-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def sidebar_brand():
    st.markdown(
        f'<div class="brand"><div class="brand-logo">{icon("ecg_heart")}</div>'
        '<div><div class="brand-title">MedPulse Analytics</div>'
        '<div class="brand-sub">CS323 Big Data • UCI Drug Reviews</div></div></div>'
        '<div class="nav-heading">Workspace</div>',
        unsafe_allow_html=True)


def sidebar_footer():
    st.markdown(
        '<div class="side-card"><div class="label">Team</div>'
        '<div class="team">Afia Aziz • Zumer Dhillun</div>'
        '<div class="ids">231561 • 231597</div>'
        '<div class="chips"><span class="chip">Spark 3.5</span><span class="chip">HDFS</span>'
        '<span class="chip">MLlib</span></div>'
        '<div class="disclaimer">Patient opinions from Drugs.com (2008–2017). '
        'Not medical advice and not evidence that one drug works better than another.</div></div>',
        unsafe_allow_html=True)


SENTIMENT_STYLE = {   # label from live_scorer -> (badge text, css class, icon, gauge colour)
    "Positive": ("POSITIVE", "diag-pos", "sentiment_satisfied", EMERALD),
    "Negative": ("NEGATIVE", "diag-neg", "sentiment_dissatisfied", RED),
}
UNCERTAIN_STYLE = ("UNCERTAIN", "diag-mix", "sentiment_neutral", AMBER)


def diagnosis_card(label, p_positive, rating, band):
    """Status badge + two stats + probability gauge with the 'uncertain' band."""
    text, cls, ic, color = SENTIMENT_STYLE.get(label, UNCERTAIN_STYLE)
    low, high = band
    st.markdown(
        f'<div class="diag-badge {cls}" data-label="{html.escape(label)}">{icon(ic)}{text}</div>'
        '<div class="diag-stats">'
        f'<div class="diag-stat"><div class="k">P(positive)</div><div class="v">{p_positive:.2f}</div></div>'
        f'<div class="diag-stat"><div class="k">Predicted rating (1–10)</div>'
        f'<div class="v">{rating:.1f}</div></div></div>'
        '<div class="gauge-wrap"><div class="gauge-head"><span>Negative</span>'
        f'<span>uncertain band {low:.2f}–{high:.2f}</span><span>Positive</span></div>'
        '<div class="gauge">'
        f'<div class="gauge-fill" style="width:{p_positive * 100:.1f}%;background:{color}"></div>'
        f'<div class="gauge-band" style="left:{low * 100:.1f}%;width:{(high - low) * 100:.1f}%"></div>'
        f'<div class="gauge-marker" style="left:calc({p_positive * 100:.1f}% - 1px)"></div></div>'
        '<div class="gauge-scale"><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span>'
        '<span>1</span></div></div>',
        unsafe_allow_html=True)


def side_effect_pills(found):
    """found: {category: [matched words]} from find_side_effects (user text -> escaped)."""
    pills = []
    for cat, words in found.items():
        w = ", ".join(words) if isinstance(words, (list, tuple, set)) else str(words)
        pills.append(f'<span class="se-pill">{icon("warning")}{html.escape(cat)}'
                     f'<small>· {html.escape(w)}</small></span>')
    st.markdown(f'<div class="se-pills">{"".join(pills)}</div>', unsafe_allow_html=True)


def empty_state(message, icon_name="edit_note"):
    st.markdown(f'<div class="empty-state">{icon(icon_name)}<div>{html.escape(message)}</div></div>',
                unsafe_allow_html=True)
