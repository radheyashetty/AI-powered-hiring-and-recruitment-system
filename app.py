import html
import json
import logging
import os
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)

import streamlit as st

from src.parser.pdf_reader import PDFReader
from src.parser.cleaner import TextCleaner
from src.parser.resume_parser import ResumeParser
# LinkedIn support is paused. Re-enable together with the commented blocks below.
# from src.parser.linkedin_extractor import LinkedInExtractor
from src.embeddings.minilm_embedder import MiniLMEmbedder
from src.models.growth_model import GrowthPotentialModel
from src.utils import auth_db as db

# Access code required to create an HR account (set HR_ACCESS_CODE in the environment).
HR_ACCESS_CODE = os.environ.get("HR_ACCESS_CODE")


@st.cache_resource(show_spinner="Loading MiniLM model...")
def get_embedder():
    return MiniLMEmbedder()


@st.cache_resource(show_spinner="Loading growth model...")
def get_growth_model():
    model = GrowthPotentialModel()
    if not model.load():
        model.train()
    return model


st.set_page_config(
    page_title="Talent screening",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="auto",
)
db.init_db()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        /* User Palette: Oatmeal, Pine Green, Soft Lilac, Cosmic Latte, Deep Burgundy */
        --oatmeal: #E8DCC6;
        --oatmeal-light: #FAF7F2;
        --oatmeal-subtle: #F3EDE2;
        --pine-green: #1F3B2E;
        --pine-green-hover: #2B503F;
        --soft-lilac: #CBB3E8;
        --soft-lilac-light: #F4EEFA;
        --soft-lilac-text: #4F356B;
        --cosmic-latte: #B7A89A;
        --cosmic-latte-border: #D8CEBE;
        --deep-burgundy: #722F37;
        --deep-burgundy-light: #FAEFF0;

        --bg-main: #FAF7F2;
        --surface: #FFFFFF;
        --surface-subtle: #F3EDE2;
        --border: #D8CEBE;
        --border-hover: #B7A89A;

        --text-primary: #1F3B2E;
        --text-body: #26201B;
        --text-secondary: #574F46;
        --text-muted: #80756B;

        --primary: #1F3B2E;
        --primary-hover: #2B503F;
        --primary-light: #EBF2ED;
        --primary-border: #B8D4C4;

        --success-bg: #EBF2ED;
        --success-text: #1F3B2E;
        --success-border: #B8D4C4;

        --warning-bg: #F7EFE1;
        --warning-text: #78521A;
        --warning-border: #DFC9A3;

        --danger-bg: #FAEFF0;
        --danger-text: #722F37;
        --danger-border: #E5C2C6;

        --info-bg: #F4EEFA;
        --info-text: #4F356B;
        --info-border: #CBB3E8;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background-color: var(--bg-main) !important;
        color: var(--text-body) !important;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 4rem !important;
        max-width: 1220px !important;
    }
    header[data-testid="stHeader"] { background: transparent !important; }
    #MainMenu, footer { visibility: hidden !important; }

    /* Sidebar: Deep Burgundy Theme */
    section[data-testid="stSidebar"] {
        background-color: var(--deep-burgundy) !important;
        border-right: 1.5px solid #542027 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background-color: var(--deep-burgundy) !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.8rem !important;
    }
    .side-title {
        font-size: 1.2rem;
        font-weight: 800;
        color: #FAF7F2 !important;
        letter-spacing: -0.01em;
        margin: 0 0 4px 0;
    }
    .side-sub {
        font-size: 0.85rem;
        color: var(--oatmeal) !important;
        opacity: 0.9;
        margin: 0 0 1.4rem 0;
    }
    .who {
        border: 1px solid rgba(232, 220, 198, 0.3) !important;
        border-radius: 8px !important;
        padding: 12px 14px !important;
        background: rgba(0, 0, 0, 0.18) !important;
        margin-bottom: 14px !important;
    }
    .who b {
        display: block;
        font-weight: 700;
        color: #FFFFFF !important;
        font-size: 0.95rem;
        margin-bottom: 2px;
    }
    .who span {
        color: var(--oatmeal) !important;
        font-size: 0.84rem;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] button {
        background: var(--oatmeal) !important;
        color: var(--deep-burgundy) !important;
        border: 1px solid var(--cosmic-latte) !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        transition: all 0.15s ease !important;
    }
    section[data-testid="stSidebar"] button p {
        color: var(--deep-burgundy) !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background: #FFFFFF !important;
        color: #4A1C22 !important;
        border-color: #FFFFFF !important;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.2) !important;
    }
    section[data-testid="stSidebar"] button:hover p {
        color: #4A1C22 !important;
    }
    section[data-testid="stSidebar"] svg, [data-testid="stSidebarCollapseButton"] svg {
        color: #FAF7F2 !important;
        fill: #FAF7F2 !important;
    }

    /* Inputs & Textareas */
    .stTextInput input, .stTextArea textarea {
        background-color: #FFFFFF !important;
        border: 1.5px solid var(--cosmic-latte) !important;
        border-radius: 8px !important;
        color: var(--text-body) !important;
        font-size: 0.92rem !important;
        padding: 9px 12px !important;
        box-shadow: 0 1px 2px rgba(31, 59, 46, 0.03) !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--pine-green) !important;
        box-shadow: 0 0 0 3px rgba(203, 179, 232, 0.4) !important;
        outline: none !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: var(--text-muted) !important;
    }

    [data-testid="stWidgetLabel"] p, label, .stTextInput label, .stTextArea label, .stSelectbox label {
        color: var(--pine-green) !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        margin-bottom: 4px !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: 1.5px dashed var(--cosmic-latte) !important;
        border-radius: 8px !important;
        padding: 18px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--pine-green) !important;
        background: var(--oatmeal-subtle) !important;
    }

    /* Buttons */
    button[kind="primary"], button[kind="primaryFormSubmit"] {
        background-color: var(--pine-green) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 0.55rem 1.25rem !important;
        box-shadow: 0 2px 4px rgba(31, 59, 46, 0.25) !important;
        transition: all 0.15s ease-in-out !important;
    }
    button[kind="primary"] p, button[kind="primaryFormSubmit"] p {
        color: #FFFFFF !important;
    }
    button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {
        background-color: var(--pine-green-hover) !important;
        box-shadow: 0 3px 6px rgba(31, 59, 46, 0.35) !important;
    }

    .stDownloadButton button, button[kind="secondary"] {
        border-radius: 8px !important;
        border: 1.5px solid var(--cosmic-latte) !important;
        background: #FFFFFF !important;
        color: var(--pine-green) !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.15s ease !important;
    }
    .stDownloadButton button:hover, button[kind="secondary"]:hover {
        background: var(--oatmeal-subtle) !important;
        border-color: var(--pine-green) !important;
        color: var(--pine-green) !important;
    }
    .stDownloadButton button p, button[kind="secondary"] p {
        color: inherit !important;
    }

    /* Form Cards */
    [data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1.5px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 24px 26px !important;
        box-shadow: 0 2px 4px rgba(31, 59, 46, 0.04), 0 1px 2px rgba(31, 59, 46, 0.03) !important;
    }

    /* Radio Segmented Control */
    div[data-testid="stRadio"] > div {
        background: var(--oatmeal) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 4px !important;
        gap: 6px !important;
    }
    div[data-testid="stRadio"] label {
        padding: 4px 12px !important;
        border-radius: 6px !important;
    }
    div[data-testid="stRadio"] label span, div[data-testid="stRadio"] p {
        color: var(--pine-green) !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        border-bottom: 2px solid var(--border) !important;
        margin-bottom: 1.2rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px !important;
        color: var(--text-muted) !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--pine-green) !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--pine-green) !important;
        height: 3px !important;
    }

    .page-title {
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 4px 0;
        color: var(--pine-green);
    }
    .page-sub {
        color: var(--text-secondary);
        font-size: 0.95rem;
        margin: 0 0 1.4rem 0;
        max-width: 65ch;
    }

    /* Metric Summary Band */
    .band {
        display: grid;
        grid-template-columns: 1.35fr 1fr 1fr 1fr 1fr;
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(31, 59, 46, 0.04);
        margin-bottom: 1.4rem;
    }
    .band > div {
        padding: 16px 20px;
        border-left: 1px solid var(--border);
    }
    .band > div:first-child {
        border-left: none;
        background: var(--oatmeal-subtle);
    }
    .band .k {
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--text-muted);
        margin-bottom: 6px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .band .v {
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
        color: var(--pine-green);
    }
    .band .v small {
        font-size: 0.95rem;
        color: var(--text-muted);
        font-weight: 500;
        margin-left: 2px;
    }
    .band .n {
        font-size: 0.8rem;
        color: var(--text-secondary);
        margin-top: 6px;
    }
    .rail {
        height: 6px;
        background: var(--oatmeal);
        border-radius: 9999px;
        margin-top: 10px;
        overflow: hidden;
    }
    .rail > span {
        display: block;
        height: 100%;
        background: var(--pine-green);
        border-radius: 9999px;
    }

    /* Verdict Badges */
    .verdict {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.88rem;
        font-weight: 700;
        padding: 5px 12px;
        border-radius: 6px;
    }
    .verdict.good { background: var(--success-bg); color: var(--success-text); border: 1px solid var(--success-border); }
    .verdict.info { background: var(--info-bg); color: var(--info-text); border: 1.5px solid var(--info-border); }
    .verdict.warn { background: var(--warning-bg); color: var(--warning-text); border: 1px solid var(--warning-border); }
    .verdict.bad { background: var(--danger-bg); color: var(--danger-text); border: 1.5px solid var(--danger-border); }

    @media (max-width: 900px) {
        .band { grid-template-columns: 1fr 1fr; }
        .band > div { border-left: none; border-top: 1px solid var(--border); }
    }

    /* Panels & Cards */
    .panel {
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(31, 59, 46, 0.03);
    }
    .h2 {
        font-size: 1.2rem;
        font-weight: 800;
        margin: 1.2rem 0 0.2rem 0;
        letter-spacing: -0.01em;
        color: var(--pine-green);
    }
    .h3 {
        font-size: 0.98rem;
        font-weight: 700;
        margin: 0 0 0.6rem 0;
        color: var(--pine-green);
    }
    .cap {
        color: var(--text-secondary);
        font-size: 0.88rem;
        margin-bottom: 0.8rem;
        max-width: 70ch;
        line-height: 1.5;
    }
    .empty-line { color: var(--text-muted); font-size: 0.9rem; font-style: italic; }

    /* Chips */
    .chip {
        display: inline-block;
        margin: 0 6px 6px 0;
        padding: 4px 10px;
        font-size: 0.82rem;
        font-weight: 600;
        border-radius: 6px;
        background: var(--oatmeal);
        color: var(--pine-green);
        border: 1px solid var(--cosmic-latte-border);
    }
    .chip.good { background: var(--success-bg); color: var(--success-text); border: 1px solid var(--success-border); }
    .chip.warn { background: var(--danger-bg); color: var(--deep-burgundy); border: 1px solid var(--danger-border); }
    .chip.quiet { background: transparent; color: var(--text-muted); border-style: dashed; }

    /* Progress Rows */
    .row {
        display: grid;
        grid-template-columns: 220px 1fr 70px;
        align-items: center;
        gap: 14px;
        padding: 8px 0;
    }
    .row + .row { border-top: 1px solid var(--border); }
    .row .lbl { font-size: 0.88rem; font-weight: 600; color: var(--text-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .row .val { font-size: 0.88rem; font-weight: 700; color: var(--pine-green); text-align: right; font-variant-numeric: tabular-nums; }
    .track { height: 7px; background: var(--oatmeal); border-radius: 9999px; overflow: hidden; }
    .track > span { display: block; height: 100%; border-radius: 9999px; background: var(--pine-green); }
    .track > span.neg { background: var(--deep-burgundy); }
    .track > span.pos { background: var(--pine-green); }

    /* Checklist */
    .check {
        display: grid;
        grid-template-columns: 24px 200px 1fr;
        gap: 10px;
        padding: 9px 0;
        align-items: baseline;
        font-size: 0.9rem;
    }
    .check + .check { border-top: 1px solid var(--border); }
    .check .mark { font-weight: 800; font-size: 1rem; }
    .check .mark.ok { color: var(--pine-green); }
    .check .mark.no { color: var(--deep-burgundy); }
    .check .tip { color: var(--text-secondary); }

    /* Growth Banner */
    .growth {
        display: flex;
        align-items: baseline;
        gap: 16px;
        flex-wrap: wrap;
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-left: 4.5px solid var(--pine-green);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(31, 59, 46, 0.04);
    }
    .growth .sc { font-size: 1.6rem; font-weight: 800; color: var(--pine-green); }
    .growth .t { color: var(--text-secondary); font-size: 0.92rem; }
    .growth .t b { color: var(--pine-green); }

    /* Comparison Matrix */
    .matrix { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }
    .matrix th, .matrix td { padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: left; }
    .matrix th { font-weight: 700; color: var(--pine-green); background: var(--oatmeal-subtle); }
    .matrix td.y { color: var(--pine-green); font-weight: 800; }
    .matrix td.n { color: var(--cosmic-latte); }
    .cmp-name { font-weight: 700; font-size: 1rem; margin-bottom: 6px; color: var(--pine-green); }
    .cmp-line { display: flex; justify-content: space-between; font-size: 0.86rem; margin-top: 10px; color: var(--text-secondary); }
    .cmp-line b { color: var(--pine-green); font-weight: 700; font-variant-numeric: tabular-nums; }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(31, 59, 46, 0.04);
    }
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1.5px solid var(--border) !important;
        border-radius: 8px !important;
        margin-bottom: 8px !important;
    }

    /* Login Page Hero */
    .hero { padding: 1.2rem 1rem 1.2rem 0; max-width: 500px; }
    .hero h1 {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0 0 0.8rem 0;
        color: var(--pine-green);
        line-height: 1.15;
    }
    .hero p {
        font-size: 1rem;
        color: var(--text-secondary);
        line-height: 1.55;
        margin-bottom: 1.4rem;
    }
    .hero .who-line {
        font-size: 0.92rem;
        color: var(--text-secondary);
        margin-bottom: 0.8rem;
        padding: 12px 15px;
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-left: 4px solid var(--pine-green);
        border-radius: 8px;
        line-height: 1.5;
        box-shadow: 0 1px 3px rgba(31, 59, 46, 0.03);
    }
    .hero .who-line b { color: var(--pine-green); font-weight: 700; }

    .auth-header { margin-bottom: 14px; }
    .auth-title { font-size: 1.5rem; font-weight: 800; color: var(--pine-green); margin: 0 0 4px 0; }
    .auth-subtitle { color: var(--text-secondary); font-size: 0.92rem; margin: 0; }

    /* Job Card Styling */
    .job-preview-card {
        background: #FFFFFF;
        border: 1.5px solid var(--border);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(31, 59, 46, 0.03);
    }
    .job-badge {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .job-badge.open { background: var(--success-bg); color: var(--pine-green); border: 1px solid var(--success-border); }
    .job-badge.closed { background: var(--oatmeal); color: var(--text-muted); border: 1px solid var(--border); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
DECISION_STYLE = {"strong_match": "good", "potential_match": "info", "needs_review": "warn", "weak_match": "bad"}


def esc(value):
    return html.escape(str(value))


def to_float(value, default=0.0):
    try:
        return float(str(value).replace("%", "").replace("+", "").strip())
    except (TypeError, ValueError):
        return default


def decision_label(decision):
    return str(decision or "not_scored").replace("_", " ").capitalize()


def chips(items, kind="", empty="None"):
    if not items:
        return f'<span class="empty-line">{esc(empty)}</span>'
    return "".join(f'<span class="chip {kind}">{esc(i)}</span>' for i in items)


def h2(title, caption=None):
    out = f'<div class="h2">{esc(title)}</div>'
    if caption:
        out += f'<div class="cap">{esc(caption)}</div>'
    st.markdown(out, unsafe_allow_html=True)


def bar_rows(pairs):
    if not pairs:
        return ""
    rows = []
    for label, val in pairs:
        width = max(0.0, min(100.0, val))
        rows.append(
            f'<div class="row"><div class="lbl" title="{esc(label)}">{esc(label)}</div>'
            f'<div class="track"><span style="width:{width:.1f}%"></span></div>'
            f'<div class="val">{val:.1f}%</div></div>'
        )
    return f'<div class="panel">{"".join(rows)}</div>'


def pct_value(num):
    return f"{num:.1f}<small>%</small>"


def band_cell(label, value, pct=None, note=""):
    rail = f'<div class="rail"><span style="width:{max(0, min(100, pct)):.1f}%"></span></div>' if pct is not None else ""
    note_html = f'<div class="n">{esc(note)}</div>' if note else ""
    return f'<div><div class="k">{esc(label)}</div><div class="v">{value}</div>{rail}{note_html}</div>'


def summary_band(decision, fit_score, sem_score, growth_score, matched, missing, show_growth=True):
    verdict = (
        f'<div><div class="k">Recommendation</div>'
        f'<span class="verdict {DECISION_STYLE.get(decision, "info")}">{esc(decision_label(decision))}</span></div>'
    )
    cells = [
        verdict,
        band_cell("Rule-based fit", pct_value(fit_score), fit_score),
        band_cell("Semantic match", pct_value(sem_score), sem_score),
        band_cell("Growth potential", pct_value(growth_score), growth_score) if show_growth else band_cell("Skills in job", str(matched + missing)),
        band_cell("Skills matched", str(matched), None, f"{missing} missing" if missing else "No gaps found"),
    ]
    st.markdown(f'<div class="band">{"".join(cells)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Resume analysis (same pipeline as before, now reusable)
# ---------------------------------------------------------------------------
def analyze_resume(pdf_bytes, github_url, job_description):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        tmp.write(pdf_bytes)
        tmp.close()
        raw_text = PDFReader(Path(tmp.name)).read()
        clean_text = TextCleaner().clean(raw_text)
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass

    jd = job_description.strip()
    candidate = ResumeParser().parse(
        clean_text,
        github_url=github_url.strip() if github_url else None,
        job_description=jd or None,
    )

    # LinkedIn extraction is paused until the extractor is finished.
    # linkedin_url = linkedin_input.strip() if linkedin_input else LinkedInExtractor.extract_url_from_text(clean_text)
    # linkedin_data = LinkedInExtractor.extract(linkedin_url, job_description=jd) if linkedin_url else None

    semantic_result = get_embedder().match_candidate_to_job(candidate, jd)
    growth_result = get_growth_model().predict(candidate)
    fit = candidate.get("fit", {})
    return {
        "candidate": candidate,
        "semantic_result": semantic_result,
        "growth_result": growth_result,
        "fit_score": to_float(fit.get("score", 0.0)),
        "decision": fit.get("decision", "not_scored"),
        "sem_score": to_float((semantic_result or {}).get("semantic_score", 0.0)),
        "growth_score": to_float(growth_result.get("growth_score", 0.0)),
        "trajectory": growth_result.get("trajectory", "Developing"),
    }


def resume_gaps(candidate):
    skills = candidate.get("skills", {}) or {}
    return [
        ("Programming languages", bool(skills.get("languages")), "List the languages you actually use, in a dedicated skills section."),
        ("Software and tools", bool(skills.get("software")), "Add the tools, frameworks and platforms you have worked with."),
        ("Education", bool(candidate.get("education")), "Include your degree, institution and year."),
        ("Work experience", bool(candidate.get("internships")), "Add internships or work, with what you built and the result."),
        ("Projects", bool(candidate.get("projects")), "Describe 2 to 3 projects with the technologies used."),
        ("Certifications", bool(candidate.get("certifications")), "Add relevant courses or certificates with issuer and date."),
        ("GitHub profile", bool((candidate.get("github") or {}).get("username")), "Link your GitHub so your code can be verified."),
    ]


def render_gap_report(candidate, fit):
    missing = fit.get("missing_skills", [])
    matched = fit.get("matched_skills", [])

    h2("What you are missing for this job", "Skills in the job description that your resume does not show.")
    if missing:
        st.markdown(
            f'<div class="panel">{chips(missing, "warn")}'
            f'<div class="cap" style="margin:10px 0 0 0">Add a project, certification or experience that shows each of these. '
            f'Only list a skill if you can speak to it.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.success("Your resume covers every skill in this job description.")

    gaps = resume_gaps(candidate)
    rows = "".join(
        f'<div class="check"><span class="mark {"ok" if ok else "no"}">{"✓" if ok else "×"}</span>'
        f'<span>{esc(name)}</span><span class="tip">{"Found in your resume." if ok else esc(tip)}</span></div>'
        for name, ok, tip in gaps
    )
    h2("Resume sections", "Sections the parser could and could not find.")
    st.markdown(f'<div class="panel">{rows}</div>', unsafe_allow_html=True)

    breakdown = fit.get("score_breakdown", {})
    if breakdown:
        pairs = sorted(((k.replace("_", " ").capitalize(), to_float(v)) for k, v in breakdown.items()), key=lambda p: p[1])
        h2("Where you score lowest", "Parts of the match score, weakest first.")
        st.markdown(bar_rows(pairs), unsafe_allow_html=True)

    st.markdown(
        f'<div class="panel"><div class="h3">Skills you already match</div>{chips(matched, "good", "No direct skill matches yet")}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------
def login_page():
    st.markdown(
        "<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'] { display: none; }</style>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(
            """
            <div class="hero">
                <h1>Talent screening</h1>
                <p>Check how your resume matches a role, or review and compare applicants for the roles you hire for.</p>
                <div class="who-line"><b>Students</b> &mdash; upload a resume and see exactly which skills and sections you are missing for a job.</div>
                <div class="who-line"><b>HR</b> &mdash; post job descriptions, score every resume against them and compare candidates side by side.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="auth-header">
                <div class="auth-title">Account Portal</div>
                <div class="auth-subtitle">Select your account role to sign in or create an account.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        role_label = st.radio("Access Level", ["Student", "HR"], horizontal=True)
        role = "student" if role_label == "Student" else "hr"
        tab_in, tab_new = st.tabs(["Sign in", "Create account"])

        with tab_in:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="e.g. jdoe")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                go = st.form_submit_button("Sign in to Portal", type="primary", width="stretch")
            if go:
                user = db.authenticate(username, password, role)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error(f"Wrong username or password for a {role_label} account.")

        with tab_new:
            with st.form("signup_form"):
                full_name = st.text_input("Full name", placeholder="e.g. Jane Doe")
                new_user = st.text_input("Choose a username", placeholder="e.g. jdoe")
                new_pass = st.text_input("Choose a password", type="password", help="At least 6 characters.", placeholder="At least 6 characters")
                confirm = st.text_input("Confirm password", type="password", placeholder="Re-enter password")
                code = st.text_input("HR access code", type="password", placeholder="Required for HR accounts") if role == "hr" else ""
                create = st.form_submit_button("Create Account", type="primary", width="stretch")
            if create:
                if new_pass != confirm:
                    st.error("The passwords do not match.")
                elif role == "hr" and not HR_ACCESS_CODE:
                    st.error("HR registration is disabled. Set HR_ACCESS_CODE on the server.")
                elif role == "hr" and code != HR_ACCESS_CODE:
                    st.error("The HR access code is incorrect.")
                else:
                    ok, msg = db.create_user(new_user, new_pass, role, full_name)
                    (st.success if ok else st.error)(f"{msg} You can sign in now." if ok else msg)


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------
def student_page(user):
    st.markdown('<h1 class="page-title">Candidate Portal</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Explore open job positions, test your resume fit with explainable AI scoring, and submit applications.</div>',
        unsafe_allow_html=True,
    )
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    tab_check, tab_apps = st.tabs(["Review Open Positions", "My Submitted Applications"])

    with tab_check:
        jobs = db.list_jobs(active_only=True)
        if not jobs:
            st.info("There are currently no active job openings. Check back soon or contact HR.")
        else:
            # Multi-job selection
            job_map = {j["id"]: j for j in jobs}

            st.markdown('<div class="h3">1. Select Target Job Opening</div>', unsafe_allow_html=True)
            selected_job_id = st.selectbox(
                "Choose from available job openings:",
                list(job_map.keys()),
                format_func=lambda jid: f"{job_map[jid]['title']}  ({job_map[jid]['applicants']} applicant{'s' if job_map[jid]['applicants'] != 1 else ''})",
                key="student_selected_job_id"
            )
            job = job_map[selected_job_id]

            # Selected Job Details Card
            st.markdown(
                f'''
                <div class="job-preview-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:700; font-size:1.1rem; color:#0F172A;">{esc(job["title"])}</span>
                        <span class="job-badge open">Active Opening</span>
                    </div>
                    <div style="color:#475569; font-size:0.9rem; line-height:1.5;">
                        {esc(job["description"][:280])}{"..." if len(job["description"]) > 280 else ""}
                    </div>
                </div>
                ''',
                unsafe_allow_html=True,
            )

            with st.expander("View Full Job Requirements & Details"):
                st.write(job["description"])

            # Check if student already applied for this job
            existing_subs = [s for s in db.list_submissions(job_id=job["id"], student_id=user["id"])]
            if existing_subs:
                prev_sub = existing_subs[0]
                st.info(f"You previously submitted an application for this role on {prev_sub['created_at'][:10]} (Score: {to_float(prev_sub['fit_score']):.1f}%). Submitting again will update your application.")

            st.write("")
            st.markdown('<div class="h3">2. Upload or Use Resume</div>', unsafe_allow_html=True)

            cached_resume = st.session_state.get("student_cached_resume")

            c1, c2 = st.columns([1.2, 1])
            with c1:
                uploaded_file = st.file_uploader(
                    "Upload Resume (PDF)",
                    type=["pdf"],
                    key="student_pdf_upload",
                    help="Upload your CV or resume in PDF format."
                )
                if uploaded_file is not None:
                    # Update cache if a new file was uploaded
                    st.session_state["student_cached_resume"] = {
                        "filename": uploaded_file.name,
                        "bytes": uploaded_file.getvalue(),
                    }
                    cached_resume = st.session_state["student_cached_resume"]

            with c2:
                github_input = st.text_input(
                    "GitHub Profile URL (optional)",
                    value=st.session_state.get("student_cached_github", ""),
                    placeholder="https://github.com/username",
                    help="Leave blank to automatically detect it from links in your resume."
                )
                if github_input:
                    st.session_state["student_cached_github"] = github_input.strip()

            if cached_resume:
                st.caption(f"Active resume loaded: **{cached_resume['filename']}** ({len(cached_resume['bytes'])} bytes). You can test this resume across multiple jobs below.")

            # Action button for the selected job
            analyze_label = f"Analyze Resume for: {job['title']}"
            if st.button(analyze_label, type="primary"):
                if not cached_resume:
                    st.error("Please upload your resume PDF first.")
                else:
                    with st.spinner(f"Analyzing resume against '{job['title']}' using MiniLM semantic embeddings..."):
                        try:
                            result = analyze_resume(
                                cached_resume["bytes"],
                                st.session_state.get("student_cached_github", ""),
                                job["description"]
                            )
                        except Exception as exc:
                            st.error(f"Error analyzing resume: {exc}")
                        else:
                            # Cache analysis results keyed by job ID so student can switch jobs freely
                            if "student_job_analyses" not in st.session_state:
                                st.session_state["student_job_analyses"] = {}
                            st.session_state["student_job_analyses"][job["id"]] = {
                                "filename": cached_resume["filename"],
                                "pdf": cached_resume["bytes"],
                                "github": st.session_state.get("student_cached_github", ""),
                                "result": result,
                            }
                            st.rerun()

            # Display review for the currently selected job if analyzed
            job_analyses = st.session_state.get("student_job_analyses", {})
            if job["id"] in job_analyses:
                analysis = job_analyses[job["id"]]
                result = analysis["result"]
                candidate = result["candidate"]
                fit = candidate.get("fit", {})

                st.write("")
                st.markdown(f'<div class="h2">Resume Review: {esc(job["title"])}</div>', unsafe_allow_html=True)

                summary_band(
                    result["decision"],
                    result["fit_score"],
                    result["sem_score"],
                    result["growth_score"],
                    len(fit.get("matched_skills", [])),
                    len(fit.get("missing_skills", [])),
                    show_growth=False,
                )

                render_gap_report(candidate, fit)

                st.write("")
                st.markdown('<div class="h3">Submit Application to Hiring Team</div>', unsafe_allow_html=True)
                st.caption("Submitting shares this analyzed resume and your match metrics with HR for this specific position.")

                if st.button(f"Submit Application for {job['title']}", type="primary"):
                    db.save_submission(
                        job["id"],
                        user["id"],
                        "student",
                        user["full_name"],
                        analysis["filename"],
                        analysis["pdf"],
                        analysis["github"],
                        result,
                    )
                    st.session_state["flash"] = f"Your application for '{job['title']}' was submitted successfully!"
                    st.rerun()

    with tab_apps:
        subs = db.list_submissions(student_id=user["id"])
        if not subs:
            st.info("You haven't submitted any applications yet. Pick an open job above and submit your resume.")
        else:
            st.markdown(f'<div class="page-sub">You have submitted <b>{len(subs)}</b> application(s).</div>', unsafe_allow_html=True)
            for sub in subs:
                fit = sub["candidate"].get("fit", {})
                exp_title = f"{sub['job_title']}  |  Fit: {to_float(sub['fit_score']):.1f}%  |  Semantic: {to_float(sub['semantic_score']):.1f}%  |  Applied: {sub['created_at'][:10]}"
                with st.expander(exp_title):
                    c_left, c_right = st.columns([3, 1])
                    with c_left:
                        st.markdown(
                            f'<span class="verdict {DECISION_STYLE.get(sub["decision"], "info")}">{esc(decision_label(sub["decision"]))}</span>',
                            unsafe_allow_html=True,
                        )
                    with c_right:
                        fname, pdf_data = db.get_resume_pdf(sub["id"])
                        if pdf_data:
                            st.download_button(
                                "Download Submitted PDF",
                                data=pdf_data,
                                file_name=fname or "resume.pdf",
                                mime="application/pdf",
                                key=f"dl_sub_{sub['id']}"
                            )

                    st.write("")
                    st.markdown(f'<div class="h3">Matched Skills for Role</div>{chips(fit.get("matched_skills", []), "good")}', unsafe_allow_html=True)
                    st.markdown(f'<div class="h3" style="margin-top:12px">Skill Gaps to Improve</div>{chips(fit.get("missing_skills", []), "warn", "No gaps identified")}', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HR
# ---------------------------------------------------------------------------
def cand_name(sub, blind):
    return f"Candidate {sub['id']:03d}" if blind else sub["label"]


# Preset job templates for rapid multi-job creation
JOB_TEMPLATES = {
    "Backend Engineer (Python / Cloud)": (
        "Backend Engineer",
        "We are looking for a Backend Engineer with strong proficiency in Python, FastAPI or Django, PostgreSQL, Docker, and AWS. "
        "Experience building scalable REST APIs, microservice architectures, and relational database schemas is required."
    ),
    "Machine Learning & AI Specialist": (
        "Machine Learning Engineer",
        "Looking for an ML/AI Engineer experienced in PyTorch or TensorFlow, NLP, transformer embeddings (e.g. MiniLM/BERT), "
        "vector databases, Scikit-learn, and deploying inference pipelines to production."
    ),
    "Cloud & DevOps Engineer": (
        "DevOps & Cloud Engineer",
        "Seeking a DevOps specialist skilled in Kubernetes, Docker, Terraform, CI/CD pipelines (GitHub Actions), "
        "AWS/GCP cloud infrastructure, monitoring, and Linux systems administration."
    ),
    "Full Stack Developer (React / Python)": (
        "Full Stack Developer",
        "Seeking a Full Stack Developer with experience in React, TypeScript, HTML/CSS, Python backend APIs, "
        "SQL databases, and Git version control."
    )
}


def hr_jobs_tab(user):
    h2("Create & Manage Job Openings", "Post multiple roles for students to apply to and review their resumes against.")

    # Quick template buttons
    st.markdown('<div class="h3" style="margin-top:4px;">Quick Starter Templates</div>', unsafe_allow_html=True)
    st.caption("Click a template to quickly fill the form and post diverse positions:")

    tcols = st.columns(4)
    for idx, (t_name, (t_title, t_desc)) in enumerate(JOB_TEMPLATES.items()):
        with tcols[idx]:
            if st.button(t_name.split(" ")[0] + " " + t_name.split(" ")[1], key=f"tpl_btn_{idx}"):
                st.session_state["job_form_title"] = t_title
                st.session_state["job_form_desc"] = t_desc
                st.rerun()

    with st.form("job_form", clear_on_submit=False):
        title = st.text_input(
            "Job Title",
            value=st.session_state.get("job_form_title", ""),
            placeholder="e.g. Senior Backend Engineer"
        )
        description = st.text_area(
            "Job Description & Requirements",
            value=st.session_state.get("job_form_desc", ""),
            height=140,
            placeholder="Describe the responsibilities and specify required technical skills (e.g. Python, Docker, Kubernetes, AWS)...",
        )
        posted = st.form_submit_button("Publish Job Opening", type="primary")

    if posted:
        if not title.strip() or not description.strip():
            st.error("Please enter both a title and a description.")
        else:
            db.create_job(title.strip(), description.strip(), user["id"])
            st.session_state["job_form_title"] = ""
            st.session_state["job_form_desc"] = ""
            st.session_state["flash"] = f"Published job: '{title.strip()}'."
            st.rerun()

    st.write("")
    h2("Your Job Postings")
    jobs = db.list_jobs()

    if not jobs:
        st.markdown('<div class="empty-line">No job postings created yet.</div>', unsafe_allow_html=True)
        if st.button("Load 3 Sample Job Openings", key="seed_jobs_btn"):
            for t_title, t_desc in [
                JOB_TEMPLATES["Backend Engineer (Python / Cloud)"],
                JOB_TEMPLATES["Machine Learning & AI Specialist"],
                JOB_TEMPLATES["Cloud & DevOps Engineer"],
            ]:
                db.create_job(t_title, t_desc, user["id"])
            st.session_state["flash"] = "Added 3 sample job openings!"
            st.rerun()
    else:
        for job in jobs:
            status = "Open" if job["active"] else "Closed"
            badge_class = "open" if job["active"] else "closed"
            app_count = job['applicants']

            with st.expander(f"{job['title']}  •  [{status}]  •  {app_count} applicant{'s' if app_count != 1 else ''}"):
                st.write(job["description"])
                b1, b2, _ = st.columns([1.2, 1, 3])
                with b1:
                    toggle_label = "Close Position" if job["active"] else "Reopen Position"
                    if st.button(toggle_label, key=f"toggle_{job['id']}"):
                        db.set_job_active(job["id"], not job["active"])
                        st.rerun()
                with b2:
                    if st.button("Delete Job", key=f"del_job_{job['id']}"):
                        db.delete_job(job["id"])
                        st.rerun()
                st.caption("Closing a job hides it from candidate applications. Deleting removes the job and all associated candidate submissions.")


def hr_applicants_tab(user):
    jobs = db.list_jobs()
    if not jobs:
        st.info("Post a job first, then resumes can be scored against it.")
        return
    c1, c2 = st.columns([3, 1])
    with c1:
        job_names = {j["id"]: j for j in jobs}
        job = job_names[st.selectbox("Job", list(job_names), format_func=lambda i: job_names[i]["title"], key="app_job")]
    with c2:
        blind = st.checkbox("Blind review", help="Hide names and show candidate numbers instead.", key="app_blind")

    with st.expander("Add resumes yourself"):
        up_key = f"hr_upload_{st.session_state.get('hr_upload_n', 0)}"
        files = st.file_uploader("Resumes (PDF)", type=["pdf"], accept_multiple_files=True, key=up_key)
        if st.button("Score resumes", disabled=not files):
            progress = st.progress(0.0)
            failed = []
            for i, f in enumerate(files):
                try:
                    pdf_bytes = f.getvalue()
                    result = analyze_resume(pdf_bytes, "", job["description"])
                    db.save_submission(job["id"], None, "hr_upload", f.name.rsplit(".", 1)[0], f.name, pdf_bytes, "", result)
                except Exception as exc:
                    failed.append(f"{f.name}: {exc}")
                progress.progress((i + 1) / len(files))
            st.session_state["hr_upload_n"] = st.session_state.get("hr_upload_n", 0) + 1
            added = len(files) - len(failed)
            st.session_state["flash"] = f"Scored {added} resume(s)." + (f" Failed: {'; '.join(failed)}" if failed else "")
            st.rerun()

    subs = db.list_submissions(job_id=job["id"])
    if not subs:
        st.info("No resumes for this job yet.")
        return

    sort_by = st.selectbox("Sort by", ["Fit", "Semantic", "Growth"], key="app_sort")
    key = {"Fit": "fit_score", "Semantic": "semantic_score", "Growth": "growth_score"}[sort_by]
    subs.sort(key=lambda s: to_float(s[key]), reverse=True)

    rows = []
    for s in subs:
        fit = s["candidate"].get("fit", {})
        rows.append({
            "Candidate": cand_name(s, blind),
            "Source": "Applied" if s["source"] == "student" else "HR upload",
            "Fit": to_float(s["fit_score"]),
            "Semantic": to_float(s["semantic_score"]),
            "Growth": to_float(s["growth_score"]),
            "Recommendation": decision_label(s["decision"]),
            "Matched": len(fit.get("matched_skills", [])),
            "Missing": len(fit.get("missing_skills", [])),
            "Submitted": s["created_at"][:10],
        })
    pct_col = lambda name: st.column_config.ProgressColumn(name, format="%.1f%%", min_value=0, max_value=100)
    st.dataframe(
        rows, width="stretch", hide_index=True,
        column_config={"Fit": pct_col("Fit"), "Semantic": pct_col("Semantic"), "Growth": pct_col("Growth")},
    )

    h2("Candidate details")
    by_id = {x["id"]: x for x in subs}
    sub = by_id[st.selectbox("Candidate", list(by_id), format_func=lambda i: cand_name(by_id[i], blind), key="app_detail")]
    cand = sub["candidate"]
    fit = cand.get("fit", {})
    summary_band(
        sub["decision"], to_float(sub["fit_score"]), to_float(sub["semantic_score"]), to_float(sub["growth_score"]),
        len(fit.get("matched_skills", [])), len(fit.get("missing_skills", [])),
    )
    st.write("")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f'<div class="panel"><div class="h3">Matched skills</div>{chips(fit.get("matched_skills", []), "good")}</div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="panel"><div class="h3">Missing skills</div>{chips(fit.get("missing_skills", []), "warn", "No gaps found")}</div>', unsafe_allow_html=True)

    skills = cand.get("skills", {}) or {}
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(f'<div class="panel"><div class="h3">Programming languages</div>{chips(skills.get("languages", []))}</div>', unsafe_allow_html=True)
    with s2:
        st.markdown(f'<div class="panel"><div class="h3">Software and tools</div>{chips(skills.get("software", []))}</div>', unsafe_allow_html=True)

    with st.expander("Education, experience and projects"):
        education = cand.get("education", [])
        if isinstance(education, list) and education:
            st.dataframe(education, width="stretch")
        for exp in cand.get("internships", []) or []:
            st.json(exp)
        for proj in cand.get("projects", []) or []:
            st.json(proj)
    with st.expander("GitHub evidence"):
        gh = cand.get("github", {}) or {}
        if gh.get("username"):
            st.markdown(f"[{gh['username']}]({gh.get('profile_url')})")
            st.markdown(chips(gh.get("skills", [])), unsafe_allow_html=True)
            if gh.get("repositories"):
                st.dataframe(gh["repositories"], width="stretch")
        else:
            st.caption("No GitHub account provided or found.")

    d1, d2, _ = st.columns([1, 1, 4])
    with d1:
        name, pdf = db.get_resume_pdf(sub["id"])
        if pdf:
            st.download_button("Download resume", pdf, file_name=name, mime="application/pdf")
    with d2:
        if st.button("Remove", key=f"rm_{sub['id']}"):
            db.delete_submission(sub["id"])
            st.rerun()


def hr_compare_tab(user):
    jobs = db.list_jobs()
    if not jobs:
        st.info("Post a job first.")
        return
    c1, c2 = st.columns([3, 1])
    with c1:
        job_names = {j["id"]: j for j in jobs}
        job = job_names[st.selectbox("Job", list(job_names), format_func=lambda i: job_names[i]["title"], key="cmp_job")]
    with c2:
        blind = st.checkbox("Blind review", key="cmp_blind", help="Hide names and show candidate numbers instead.")

    subs = db.list_submissions(job_id=job["id"])
    if len(subs) < 2:
        st.info("Compare needs at least two resumes for this job.")
        return
    subs.sort(key=lambda s: to_float(s["fit_score"]), reverse=True)

    by_id = {x["id"]: x for x in subs}
    chosen_ids = st.multiselect(
        "Candidates to compare (2 to 4)", list(by_id), default=list(by_id)[:2],
        format_func=lambda i: cand_name(by_id[i], blind), max_selections=4,
    )
    chosen = [by_id[i] for i in chosen_ids]
    if len(chosen) < 2:
        st.caption("Pick at least two candidates.")
        return

    cols = st.columns(len(chosen))
    for col, s in zip(cols, chosen):
        fit = s["candidate"].get("fit", {})
        metrics = [("Fit", to_float(s["fit_score"])), ("Semantic", to_float(s["semantic_score"])), ("Growth", to_float(s["growth_score"]))]
        lines = "".join(
            f'<div class="cmp-line"><span>{n}</span><b>{v:.1f}%</b></div><div class="rail" style="margin-top:6px"><span style="width:{v:.1f}%"></span></div>'
            for n, v in metrics
        )
        with col:
            st.markdown(
                f'<div class="panel"><div class="cmp-name">{esc(cand_name(s, blind))}</div>'
                f'<span class="verdict {DECISION_STYLE.get(s["decision"], "info")}" style="font-size:0.9rem">{esc(decision_label(s["decision"]))}</span>'
                f'{lines}'
                f'<div class="cmp-line"><span>Skills matched</span><b>{len(fit.get("matched_skills", []))} of {len(fit.get("matched_skills", [])) + len(fit.get("missing_skills", []))}</b></div></div>',
                unsafe_allow_html=True,
            )

    # Leaders per metric
    leaders = []
    for label, key in [("fit", "fit_score"), ("semantic match", "semantic_score"), ("growth potential", "growth_score")]:
        best = max(chosen, key=lambda s: to_float(s[key]))
        leaders.append(f"Highest {label}: <b>{esc(cand_name(best, blind))}</b> ({to_float(best[key]):.1f}%)")
    st.markdown(f'<div class="panel">{"<br>".join(leaders)}</div>', unsafe_allow_html=True)

    # Skills matrix
    all_skills = []
    for s in chosen:
        fit = s["candidate"].get("fit", {})
        for sk in fit.get("matched_skills", []) + fit.get("missing_skills", []):
            if sk not in all_skills:
                all_skills.append(sk)
    matched_sets = [set(s["candidate"].get("fit", {}).get("matched_skills", [])) for s in chosen]
    all_skills.sort(key=lambda sk: -sum(sk in m for m in matched_sets))
    if all_skills:
        h2("Skills coverage", "A tick means the skill was found in that candidate's profile.")
        head = "".join(f"<th>{esc(cand_name(s, blind))}</th>" for s in chosen)
        body = "".join(
            f"<tr><td>{esc(sk)}</td>" + "".join(
                f'<td class="y">✓</td>' if sk in m else '<td class="n">–</td>' for m in matched_sets
            ) + "</tr>"
            for sk in all_skills
        )
        st.markdown(f'<table class="matrix"><tr><th>Skill</th>{head}</tr>{body}</table>', unsafe_allow_html=True)

    # Score breakdown table
    keys = []
    for s in chosen:
        for k in s["candidate"].get("fit", {}).get("score_breakdown", {}):
            if k not in keys:
                keys.append(k)
    if keys:
        h2("Fit score breakdown")
        table = []
        for k in keys:
            row = {"Component": k.replace("_", " ").capitalize()}
            for s in chosen:
                row[cand_name(s, blind)] = to_float(s["candidate"].get("fit", {}).get("score_breakdown", {}).get(k))
            table.append(row)
        st.dataframe(table, width="stretch", hide_index=True)



def hr_leaderboard_tab(user):
    jobs = db.list_jobs()
    if not jobs:
        st.info("No jobs created yet. Post a job in the Jobs tab to see applicant rankings.")
        return

    c1, c2 = st.columns([3, 1])
    with c1:
        job_names = {j["id"]: j for j in jobs}
        selected_id = st.selectbox(
            "Select Job Opening for Leaderboard",
            list(job_names),
            format_func=lambda i: f"{job_names[i]['title']} ({job_names[i]['applicants']} applicant{'s' if job_names[i]['applicants'] != 1 else ''})",
            key="leaderboard_job_select"
        )
        job = job_names[selected_id]
    with c2:
        st.metric("Total Applicants", job["applicants"])

    subs = db.list_submissions(job_id=job["id"])
    if not subs:
        st.info(f"No candidates have applied for '{job['title']}' yet.")
        return

    # Rank applicants on who matches the job description more
    subs.sort(key=lambda s: (to_float(s["fit_score"]) * 0.6 + to_float(s["semantic_score"]) * 0.4), reverse=True)

    h2(f"Applicant Match Leaderboard: {job['title']}", "Candidates ranked by technical match and semantic alignment with the job description (names hidden as Candidate 001, Candidate 002, etc.).")

    medals = ["🥇 1st Place", "🥈 2nd Place", "🥉 3rd Place"]

    for idx, s in enumerate(subs, 1):
        anon_name = f"Candidate {s['id']:03d}"
        fit = s["candidate"].get("fit", {})
        fit_sc = to_float(s["fit_score"])
        sem_sc = to_float(s["semantic_score"])
        growth_sc = to_float(s["growth_score"])
        matched_skills = fit.get("matched_skills", [])
        missing_skills = fit.get("missing_skills", [])

        rank_badge = medals[idx - 1] if idx <= 3 else f"Rank #{idx}"

        with st.container():
            st.markdown(
                f'''
                <div class="panel" style="border-left: 5px solid {'#1F3B2E' if idx == 1 else '#B7A89A'}; margin-bottom: 12px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                        <div>
                            <span style="font-weight:800; font-size:1.1rem; color:#1F3B2E; margin-right:8px;">{rank_badge}</span>
                            <span style="font-weight:700; font-size:1.05rem; color:#1F3B2E;">{anon_name}</span>
                            <span class="verdict {DECISION_STYLE.get(s['decision'], 'info')}" style="margin-left:10px;">{esc(decision_label(s['decision']))}</span>
                        </div>
                        <div style="display:flex; gap:16px; font-variant-numeric:tabular-nums; font-size:0.92rem;">
                            <span>Overall Match: <b style="color:#1F3B2E; font-size:1.05rem;">{fit_sc:.1f}%</b></span>
                            <span>Semantic Fit: <b style="color:#1F3B2E;">{sem_sc:.1f}%</b></span>
                            <span>Growth: <b style="color:#1F3B2E;">{growth_sc:.1f}</b></span>
                        </div>
                    </div>
                    <div class="rail" style="margin: 10px 0 12px 0; height:6px;">
                        <span style="width:{min(100.0, max(0.0, fit_sc)):.1f}%;"></span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.86rem; flex-wrap:wrap; gap:8px;">
                        <div>
                            <span style="color:#574F46; font-weight:600; margin-right:6px;">Matched Skills ({len(matched_skills)}):</span>
                            {chips(matched_skills[:6], "good", "No exact skills matched")}
                            {f'<span class="empty-line">+{len(matched_skills)-6} more</span>' if len(matched_skills) > 6 else ''}
                        </div>
                        <div>
                            <span style="color:#722F37; font-weight:600;">Missing Gaps:</span> {len(missing_skills)}
                        </div>
                    </div>
                </div>
                ''',
                unsafe_allow_html=True,
            )
            with st.expander(f"View Match Details & Resume for {anon_name}"):
                summary_band(
                    s["decision"], fit_sc, sem_sc, growth_sc,
                    len(matched_skills), len(missing_skills),
                )
                c_m1, c_m2 = st.columns(2)
                with c_m1:
                    st.markdown(f'<div class="panel"><div class="h3">Matched skills</div>{chips(matched_skills, "good")}</div>', unsafe_allow_html=True)
                with c_m2:
                    st.markdown(f'<div class="panel"><div class="h3">Missing skills</div>{chips(missing_skills, "warn", "No gaps found")}</div>', unsafe_allow_html=True)

                projects = s["candidate"].get("projects", [])
                if projects:
                    st.markdown('<div class="h3" style="margin-top:10px;">Candidate Projects</div>', unsafe_allow_html=True)
                    for p in projects:
                        p_title = p.get("project_title") or "Project"
                        p_details = p.get("details") or ""
                        st.markdown(f"**{p_title}**  \n{p_details}")

                fname, pdf = db.get_resume_pdf(s["id"])
                if pdf:
                    st.download_button(
                        f"Download {anon_name} Resume (PDF)",
                        data=pdf,
                        file_name=f"{anon_name}_resume.pdf",
                        mime="application/pdf",
                        key=f"dl_lead_{s['id']}"
                    )

def hr_page(user):
    st.markdown('<h1 class="page-title">Hiring Dashboard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Post job openings, view the anonymous candidate match leaderboard, and inspect resumes.</div>',
        unsafe_allow_html=True,
    )
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    tab_jobs, tab_board, tab_apps, tab_cmp = st.tabs(["Jobs", "Leaderboard", "Applicants", "Compare"])
    with tab_jobs:
        hr_jobs_tab(user)
    with tab_board:
        hr_leaderboard_tab(user)
    with tab_apps:
        hr_applicants_tab(user)
    with tab_cmp:
        hr_compare_tab(user)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
user = st.session_state.get("user")
if not user:
    login_page()
else:
    with st.sidebar:
        st.markdown('<p class="side-title">Talent screening</p>', unsafe_allow_html=True)
        st.markdown('<p class="side-sub">Resume analysis and role fit</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="who"><b>{esc(user["full_name"])}</b><span>{"HR" if user["role"] == "hr" else "Student"} account</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Sign out", width="stretch"):
            st.session_state.clear()
            st.rerun()

    if user["role"] == "hr":
        hr_page(user)
    else:
        student_page(user)
