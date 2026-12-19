"""RubricGuard Streamlit app.

Orchestrates input collection, parse.extract_text() for uploaded files and
pipeline.run() for the check. Rendering lives in ui_components.py. This file
holds no prompts, LLM calls or evidence-matching logic.

Run from the project root:  streamlit run app.py
"""

from __future__ import annotations

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

from pathlib import Path
from typing import Any

import streamlit as st

from schemas import Report
from ui_components import FIX_KEY_PREFIX, banner_html, render_report

SAMPLE_PATH = Path("samples/cached_report.json")
UPLOAD_TYPES = ["pdf", "txt", "md", "py"]
UPLOAD_HELPER = (
    "Supported: .pdf (text-based only), .txt, .md, .py — "
    "for scanned PDFs, switch to Paste text."
)
INPUT_MODES = ["Upload file", "Paste text"]
REPORT_KEY = "report"
SOURCE_KEY = "report_source"
THEME_KEY = "theme_mode"
DEFAULT_THEME = "Light"
THEME_OPTIONS = ["Light", "Dark", "System"]
THEME_LABELS = {"Light": "☀️ Light", "Dark": "🌙 Dark", "System": "💻 System"}
THEME_BUTTON_KEYS = {"Light": "theme_light", "Dark": "theme_dark", "System": "theme_system"}

# Every value becomes a CSS custom property named --rg-<name>. Semantic status
# accents keep the same hue in both modes; only brightness changes for contrast.
LIGHT_PALETTE = {
    "bg": "#FFFFFF",
    "surface": "#F8FAFC",
    "card-bg": "#FFFFFF",
    "border": "#E2E8F0",
    "border-strong": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "primary": "#2563EB",
    "primary-hover": "#1D4ED8",
    "btn-sec-bg": "#F1F5F9",
    "input-bg": "#FFFFFF",
    "track": "#E2E8F0",
    "toggle-off": "#CBD5E1",
    "placeholder": "#64748B",
    "met": "#16A34A",
    "partial": "#D97706",
    "missing": "#DC2626",
    "info-bg": "#EFF6FF",
    "info-border": "#93C5FD",
    "info-text": "#1E3A8A",
    "success-bg": "#F0FDF4",
    "success-border": "#86EFAC",
    "success-text": "#14532D",
    "warning-bg": "#FFFBEB",
    "warning-border": "#FCD34D",
    "warning-text": "#78350F",
    "error-bg": "#FEF2F2",
    "error-border": "#FCA5A5",
    "error-text": "#7F1D1D",
    "pill-must-bg": "#FEE2E2",
    "pill-must-text": "#991B1B",
    "pill-should-bg": "#FFEDD5",
    "pill-should-text": "#9A3412",
    "pill-nice-bg": "#DBEAFE",
    "pill-nice-text": "#1E40AF",
    "pill-met-bg": "#DCFCE7",
    "pill-met-text": "#166534",
    "pill-partial-bg": "#FEF3C7",
    "pill-partial-text": "#92400E",
    "pill-missing-bg": "#FEE2E2",
    "pill-missing-text": "#991B1B",
    "pill-unverified-bg": "#FFE4E6",
    "pill-unverified-text": "#9F1239",
    "pill-cat-bg": "#F1F5F9",
    "pill-cat-text": "#334155",
}
DARK_PALETTE = {
    "bg": "#0F172A",
    "surface": "#1E293B",
    "card-bg": "#1E293B",
    "border": "#334155",
    "border-strong": "#475569",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "primary": "#3B82F6",
    "primary-hover": "#2563EB",
    "btn-sec-bg": "#1E293B",
    "input-bg": "#0F172A",
    "track": "#334155",
    "toggle-off": "#475569",
    "placeholder": "#94A3B8",
    "met": "#4ADE80",
    "partial": "#FBBF24",
    "missing": "#F87171",
    "info-bg": "rgba(59, 130, 246, 0.16)",
    "info-border": "rgba(96, 165, 250, 0.45)",
    "info-text": "#BFDBFE",
    "success-bg": "rgba(74, 222, 128, 0.14)",
    "success-border": "rgba(74, 222, 128, 0.45)",
    "success-text": "#BBF7D0",
    "warning-bg": "rgba(251, 191, 36, 0.14)",
    "warning-border": "rgba(251, 191, 36, 0.5)",
    "warning-text": "#FDE68A",
    "error-bg": "rgba(248, 113, 113, 0.14)",
    "error-border": "rgba(248, 113, 113, 0.5)",
    "error-text": "#FECACA",
    "pill-must-bg": "rgba(248, 113, 113, 0.2)",
    "pill-must-text": "#FCA5A5",
    "pill-should-bg": "rgba(251, 146, 60, 0.2)",
    "pill-should-text": "#FDBA74",
    "pill-nice-bg": "rgba(96, 165, 250, 0.2)",
    "pill-nice-text": "#93C5FD",
    "pill-met-bg": "rgba(74, 222, 128, 0.2)",
    "pill-met-text": "#86EFAC",
    "pill-partial-bg": "rgba(251, 191, 36, 0.2)",
    "pill-partial-text": "#FCD34D",
    "pill-missing-bg": "rgba(248, 113, 113, 0.2)",
    "pill-missing-text": "#FCA5A5",
    "pill-unverified-bg": "rgba(244, 63, 94, 0.22)",
    "pill-unverified-text": "#FDA4AF",
    "pill-cat-bg": "rgba(148, 163, 184, 0.2)",
    "pill-cat-text": "#CBD5E1",
}

# Uses only CSS variables, so it is shared by every theme mode.
_BASE_CSS = """
/* Canvas and text. Explicit so Streamlit's own dark theme never bleeds through. */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stHeader"], [data-testid="stBottomBlockContainer"] {
  background-color: var(--rg-bg) !important;
}
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {
  color: var(--rg-text);
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--rg-muted) !important;
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {
  color: var(--rg-text) !important;
}
/* Hide Streamlit's built-in toolbar: the three-dots menu (its theme options do
   not work with this app), the Deploy button and the empty toolbar. Our own
   Light / Dark / System switcher is the only theme control. */
[data-testid="stMainMenu"], #MainMenu, [data-testid="stToolbar"],
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stDeployButton {
  display: none !important;
}
.block-container {
  max-width: 980px;
  padding-top: 4rem;
  padding-bottom: 3rem;
}
/* Mobile only (<= 640px). Desktop rules above are unchanged. */
@media (max-width: 640px) {
  /* Streamlit's top bar is empty once the toolbar is hidden, so drop it and
     tighten the page padding. */
  [data-testid="stHeader"] { display: none !important; }
  .block-container {
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
  }
  .rg-brand-title { font-size: 1.6rem; }
  .rg-sub { font-size: 0.85rem; }
  .rg-badge { font-size: 0.72rem; }
  .stApp h3 { font-size: 1.15rem !important; margin-top: 0.4rem; margin-bottom: 0.25rem; }
  /* Header: the divider sits below the whole header block, theme row included. */
  .st-key-rg_header { margin-bottom: 0.9rem; padding-bottom: 0.9rem; }

  /* Theme switcher: one row of icon-only pills, right-aligned on its own row
     with clear space above and below it. */
  .st-key-rg_header [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 0.45rem !important;
    align-items: center !important;
    justify-content: flex-end !important;
    width: 100% !important;
    margin-top: 0.6rem !important;
  }
  .st-key-rg_header [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
  }
  [class*="st-key-theme_"] button {
    width: auto !important;
    min-width: 44px !important;
    min-height: 36px !important;
    padding: 0.35rem 0.7rem !important;
    border-radius: 9999px !important;
  }
  [class*="st-key-theme_"] button p {
    font-size: 0 !important;
    line-height: 0 !important;
    margin: 0 !important;
  }
  [class*="st-key-theme_"] button p::before {
    font-size: 1rem;
    line-height: 1;
  }
  .st-key-theme_light button p::before { content: "☀️"; }
  .st-key-theme_dark button p::before { content: "🌙"; }
  .st-key-theme_system button p::before { content: "💻"; }

  /* Metric cards: Met / Partial / Missing stay in one row. */
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) {
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 0.45rem !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) > [data-testid="stColumn"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    width: auto !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) [data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) [data-testid="stMetricLabel"] p {
    font-size: 0.8rem !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) [data-testid="stCaptionContainer"] p {
    font-size: 0.72rem !important;
    overflow-wrap: anywhere;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-metric_met) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
    padding: 0.65rem 0.5rem !important;
    gap: 0.2rem !important;
  }

  /* Prioritized fixes: checkbox and text stay on the same row. */
  [class*="st-key-fixrow_"] [data-testid="stHorizontalBlock"] {
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: flex-start !important;
    gap: 0.45rem !important;
  }
  [class*="st-key-fixrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
    flex: 0 0 28px !important;
    width: 28px !important;
    min-width: 28px !important;
  }
  [class*="st-key-fixrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
  }
  [class*="st-key-fixrow_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child [data-testid="stCheckbox"] {
    margin-top: -0.4rem;
  }
  .rg-fix-title, .rg-fix-text { overflow-wrap: anywhere; }

  /* Export: Download JSON and Download CSV side by side, Checklist full width. */
  .st-key-export_row [data-testid="stHorizontalBlock"] {
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 0.5rem !important;
  }
  .st-key-export_row [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 0 0 calc(50% - 0.25rem) !important;
    width: calc(50% - 0.25rem) !important;
    min-width: 0 !important;
  }
  .st-key-export_row [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {
    flex: 0 0 100% !important;
    width: 100% !important;
  }
  .st-key-export_row [data-testid="stDownloadButton"] button {
    padding: 0.45rem 0.6rem !important;
    font-size: 0.88rem !important;
    white-space: nowrap !important;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Cards, banners and buttons: tighter spacing, no horizontal overflow. */
  .rg-banner { font-size: 0.88rem; padding: 0.6rem 0.75rem; }
  [data-testid="stExpander"] summary { padding: 0.5rem 0.75rem; }
  .stButton > button, [data-testid="stDownloadButton"] > button {
    min-height: 44px;
  }
}

/* Header */
.st-key-rg_header {
  border-bottom: 1px solid var(--rg-border);
  padding-bottom: 0.9rem;
  margin-bottom: 1.2rem;
}
.rg-brand-title {
  font-size: 2rem;
  font-weight: 800;
  line-height: 1.1;
  color: var(--rg-text) !important;
}
.rg-sub { color: var(--rg-muted) !important; font-size: 0.95rem; margin-top: 0.2rem; }
.rg-badge {
  display: inline-block;
  margin-top: 0.5rem;
  padding: 0.2rem 0.7rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--rg-primary) !important;
  background: color-mix(in srgb, var(--rg-primary) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--rg-primary) 30%, transparent);
}

/* Theme pills: inactive pills here, the active pill is added per mode. */
[class*="st-key-theme_"] button {
  background-color: var(--rg-surface) !important;
  border: 1px solid var(--rg-border) !important;
  border-radius: 999px !important;
  color: var(--rg-text) !important;
  min-height: 2.1rem;
  padding: 0.2rem 0.6rem;
  font-weight: 500;
}
[class*="st-key-theme_"] button * { color: var(--rg-text) !important; }

/* Buttons */
.stButton > button, [data-testid="stDownloadButton"] > button {
  background-color: var(--rg-btn-sec-bg) !important;
  color: var(--rg-text) !important;
  border: 1px solid var(--rg-border-strong) !important;
  border-radius: 8px;
  font-weight: 500;
}
.stButton > button *, [data-testid="stDownloadButton"] > button * {
  color: var(--rg-text) !important;
}
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
  border-color: var(--rg-primary) !important;
  color: var(--rg-primary) !important;
}
.st-key-demo_button button {
  background-color: transparent !important;
}
.st-key-check_button button,
.st-key-check_button button p,
.st-key-check_button button span,
.st-key-check_button button div,
.st-key-check_button button * {
  color: #FFFFFF !important;
}
.st-key-check_button button {
  background-color: var(--rg-primary) !important;
  border: 1px solid var(--rg-primary) !important;
  font-weight: 600;
}
.st-key-check_button button:hover {
  background-color: var(--rg-primary-hover) !important;
  border-color: var(--rg-primary-hover) !important;
}

/* Input cards, uploader and text areas */
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: var(--rg-surface) !important;
  border-color: var(--rg-border) !important;
  border-radius: 12px;
}
[data-testid="stFileUploaderDropzone"] {
  background-color: var(--rg-surface) !important;
  border: 1.5px dashed var(--rg-border-strong) !important;
  border-radius: 10px;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p {
  color: var(--rg-muted) !important;
}
[data-testid="stFileUploaderDropzone"] svg { fill: var(--rg-muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
  background-color: var(--rg-btn-sec-bg) !important;
  color: var(--rg-text) !important;
  border: 1px solid var(--rg-border-strong) !important;
}
[data-testid="stFileUploaderDropzone"] button * {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--rg-text) !important;
}
[data-baseweb="textarea"], [data-baseweb="base-input"] {
  background-color: var(--rg-input-bg) !important;
  border: 1px solid var(--rg-border-strong) !important;
  border-radius: 8px !important;
}
[data-baseweb="textarea"]:focus-within {
  border-color: var(--rg-primary) !important;
  box-shadow: 0 0 0 1px var(--rg-primary) !important;
}
textarea {
  background-color: var(--rg-input-bg) !important;
  color: var(--rg-text) !important;
  caret-color: var(--rg-primary);
}
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="base-input"] {
  background-color: var(--rg-input-bg) !important;
  border: 1px solid var(--rg-border-strong) !important;
}
[data-testid="stTextArea"] textarea {
  background-color: var(--rg-input-bg) !important;
  color: var(--rg-text) !important;
}
textarea::placeholder, [data-testid="stTextArea"] textarea::placeholder {
  color: var(--rg-placeholder) !important;
  opacity: 1 !important;
}

/* Expanders: collapsed, hover and open headers all use the surface colour. */
[data-testid="stExpander"] {
  background-color: var(--rg-card-bg) !important;
  border: 1px solid var(--rg-border) !important;
  border-radius: 10px !important;
  overflow: hidden;
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] details > summary:hover,
[data-testid="stExpander"] details[open] > summary {
  background-color: var(--rg-surface) !important;
  color: var(--rg-text) !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary div {
  color: var(--rg-text) !important;
}
[data-testid="stExpander"] summary svg { fill: var(--rg-muted) !important; color: var(--rg-muted) !important; }
[data-testid="stExpanderDetails"] {
  background-color: var(--rg-card-bg) !important;
  color: var(--rg-text) !important;
}

/* Native Streamlit alerts (st.error, st.warning, st.info, st.success). The kind
   is on stAlertContent<Kind> inside the stAlertContainer box. Explicit colours
   on the box and its text keep Streamlit's dark theme from bleeding through. */
[data-testid="stAlertContainer"] {
  background-color: var(--rg-surface) !important;
  border: 1px solid var(--rg-border) !important;
  border-radius: 10px !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background-color: var(--rg-error-bg) !important;
  border-color: var(--rg-error-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background-color: var(--rg-warning-bg) !important;
  border-color: var(--rg-warning-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background-color: var(--rg-info-bg) !important;
  border-color: var(--rg-info-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background-color: var(--rg-success-bg) !important;
  border-color: var(--rg-success-border) !important;
}
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] li,
[data-testid="stAlertContainer"] span,
[data-testid="stAlertContainer"] strong,
[data-testid="stAlertContainer"] code {
  color: var(--rg-text) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) span {
  color: var(--rg-error-text) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) span {
  color: var(--rg-warning-text) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) span {
  color: var(--rg-info-text) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) span {
  color: var(--rg-success-text) !important;
}
[data-testid="stAlertContainer"] svg {
  fill: currentColor !important;
  color: var(--rg-text) !important;
}

/* Custom banners: demo notice and per-requirement verification callouts. */
.rg-banner {
  border: 1px solid;
  border-radius: 10px;
  padding: 0.7rem 0.9rem;
  margin: 0.5rem 0;
  font-size: 0.95rem;
  line-height: 1.45;
}
.rg-banner-info { background-color: var(--rg-info-bg); border-color: var(--rg-info-border); color: var(--rg-info-text) !important; }
.rg-banner-success { background-color: var(--rg-success-bg); border-color: var(--rg-success-border); color: var(--rg-success-text) !important; }
.rg-banner-warning { background-color: var(--rg-warning-bg); border-color: var(--rg-warning-border); color: var(--rg-warning-text) !important; }

/* Progress: track and filled bar. */
/* st.progress: the [role="progressbar"] frame is transparent. Its child
   stProgressBarTrack is the unfilled track, and that track's child is the fill,
   which Streamlit translates to the current percentage. */
[data-testid="stProgress"] > div:first-child,
[data-testid="stProgress"] p,
[data-testid="stProgress"] [role="progressbar"] {
  background-color: transparent !important;
}
[data-testid="stProgress"] p { color: var(--rg-text) !important; }
[data-testid="stProgress"] [data-testid="stProgressBarTrack"] {
  background-color: var(--rg-track) !important;
}
[data-testid="stProgress"] [data-testid="stProgressBarTrack"] > div {
  background-color: var(--rg-primary) !important;
}

/* st.radio as pill buttons. Real DOM (Streamlit 1.68):
   [role="radiogroup"] > div > label[data-testid="stRadioOption"]
   label > span (hidden input) + div (wrapper) > [circle div, text div].
   The circle is collapsed to zero size rather than display:none, so the input
   and :has(input:checked) stay live. */
html body [data-testid="stRadio"] [role="radiogroup"] {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 0.5rem !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] > div {
  margin: 0 !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"] {
  display: inline-flex !important;
  align-items: center;
  border-radius: 9999px !important;
  padding: 0.35rem 0.95rem !important;
  border: 1px solid var(--rg-border-strong) !important;
  background: var(--rg-btn-sec-bg) !important;
  color: var(--rg-text) !important;
  margin: 0 !important;
  cursor: pointer !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"]:not(:has(input:checked)):hover {
  border-color: var(--rg-primary) !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"] > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  gap: 0 !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"] > div > div:first-child {
  width: 0 !important;
  height: 0 !important;
  min-width: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  overflow: hidden !important;
  background: transparent !important;
  box-shadow: none !important;
  opacity: 0 !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"] p {
  color: var(--rg-text) !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked),
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: var(--rg-primary) !important;
  border-color: var(--rg-primary) !important;
  color: #FFFFFF !important;
}
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked) *,
html body [data-testid="stRadio"] [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] * {
  color: #FFFFFF !important;
}

/* st.checkbox. Real DOM: [data-testid="stCheckbox"] > label > span (hidden input),
   div (the box), div[data-testid="stWidgetLabel"] (text). The box is the label's
   div that is not the widget label. */
html body [data-testid="stCheckbox"]:not(:has([role="switch"])) label > div:not([data-testid="stWidgetLabel"]) {
  background: var(--rg-input-bg) !important;
  background-color: var(--rg-input-bg) !important;
  border: 2px solid var(--rg-border-strong) !important;
  border-radius: 4px !important;
  box-shadow: none !important;
}
html body [data-testid="stCheckbox"]:not(:has([role="switch"])) label:hover > div:not([data-testid="stWidgetLabel"]),
html body [data-testid="stCheckbox"]:not(:has([role="switch"])) label:focus-within > div:not([data-testid="stWidgetLabel"]) {
  background: var(--rg-input-bg) !important;
  background-color: var(--rg-input-bg) !important;
  border-color: var(--rg-primary) !important;
}
html body [data-testid="stCheckbox"]:not(:has([role="switch"])):has(input:checked) label > div:not([data-testid="stWidgetLabel"]) {
  background: var(--rg-primary) !important;
  background-color: var(--rg-primary) !important;
  border-color: var(--rg-primary) !important;
}
html body [data-testid="stCheckbox"]:not(:has([role="switch"])) label > div:not([data-testid="stWidgetLabel"]) svg,
html body [data-testid="stCheckbox"]:not(:has([role="switch"])) label > div:not([data-testid="stWidgetLabel"]) polyline {
  stroke: #FFFFFF !important;
  color: #FFFFFF !important;
  fill: none !important;
}

/* st.toggle (role="switch"). Real DOM: label > span (hidden input role=switch),
   div (track), div[data-testid="stWidgetLabel"]. The track's child div is the thumb.
   OFF is a visible grey track, ON is Royal Blue, and the thumb is white. */
html body [data-testid="stCheckbox"]:has([role="switch"]) label > div:not([data-testid="stWidgetLabel"]) {
  background: var(--rg-toggle-off) !important;
  background-color: var(--rg-toggle-off) !important;
  border: 1px solid var(--rg-border-strong) !important;
  border-radius: 9999px !important;
}
html body [data-testid="stCheckbox"]:has([role="switch"]):hover label > div:not([data-testid="stWidgetLabel"]) {
  background-color: var(--rg-toggle-off) !important;
}
html body [data-testid="stCheckbox"]:has([role="switch"]):has(input:checked) label > div:not([data-testid="stWidgetLabel"]) {
  background: var(--rg-primary) !important;
  background-color: var(--rg-primary) !important;
  border-color: var(--rg-primary) !important;
}
html body [data-testid="stCheckbox"]:has([role="switch"]) label > div:not([data-testid="stWidgetLabel"]) > div {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  border: none !important;
  border-radius: 9999px !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.25) !important;
}

/* Metric cards: coloured top accent per status. */
.st-key-metric_met, .st-key-metric_met [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlockBorderWrapper"].st-key-metric_met {
  border-top: 4px solid var(--rg-met) !important;
}
.st-key-metric_partial, .st-key-metric_partial [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlockBorderWrapper"].st-key-metric_partial {
  border-top: 4px solid var(--rg-partial) !important;
}
.st-key-metric_missing, .st-key-metric_missing [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlockBorderWrapper"].st-key-metric_missing {
  border-top: 4px solid var(--rg-missing) !important;
}

/* Semantic pills (used by the requirement list and fix rows). */
.rg-pill {
  display: inline-block;
  padding: 1px 9px;
  margin: 0 0.3rem 0.2rem 0;
  border-radius: 999px;
  border: 1px solid transparent;
  font-size: 0.74rem;
  font-weight: 600;
  line-height: 1.6;
  white-space: nowrap;
  vertical-align: middle;
}
.rg-pill-must { background-color: var(--rg-pill-must-bg); color: var(--rg-pill-must-text) !important; }
.rg-pill-should { background-color: var(--rg-pill-should-bg); color: var(--rg-pill-should-text) !important; }
.rg-pill-nice { background-color: var(--rg-pill-nice-bg); color: var(--rg-pill-nice-text) !important; }
.rg-pill-met { background-color: var(--rg-pill-met-bg); color: var(--rg-pill-met-text) !important; }
.rg-pill-partial { background-color: var(--rg-pill-partial-bg); color: var(--rg-pill-partial-text) !important; }
.rg-pill-missing { background-color: var(--rg-pill-missing-bg); color: var(--rg-pill-missing-text) !important; }
.rg-pill-unverified { background-color: var(--rg-pill-unverified-bg); color: var(--rg-pill-unverified-text) !important; border-color: var(--rg-pill-unverified-text); }
.rg-pill-cat { background-color: var(--rg-pill-cat-bg); color: var(--rg-pill-cat-text) !important; }

/* Interactive fix rows. */
.rg-fix-num {
  display: inline-block;
  min-width: 1.6rem;
  font-weight: 700;
  color: var(--rg-muted) !important;
}
.rg-fix-title { font-weight: 600; color: var(--rg-text) !important; margin-top: 0.2rem; }
.rg-fix-text { color: var(--rg-muted) !important; font-size: 0.93rem; margin-top: 0.15rem; }
.rg-fix-done .rg-fix-title { text-decoration: line-through; opacity: 0.55; }
.rg-fix-done .rg-fix-text { opacity: 0.55; }
"""


def _palette_block(selector: str, palette: dict[str, str], scheme: str) -> str:
    declarations = " ".join(f"--rg-{name}: {value};" for name, value in palette.items())
    return f"{selector} {{ color-scheme: {scheme}; {declarations} }}"


def _theme_variables(mode: str) -> str:
    """CSS variables for one theme mode.

    Light is the default. Dark is applied directly. System uses Light and then
    overrides with Dark inside prefers-color-scheme: dark, so it follows the device.
    """
    light = _palette_block(":root, .stApp", LIGHT_PALETTE, "light")
    dark = _palette_block(":root, .stApp", DARK_PALETTE, "dark")
    if mode == "Dark":
        return dark
    if mode == "System":
        return light + f" @media (prefers-color-scheme: dark) {{ {dark} }}"
    return light


def _active_pill_css(mode: str) -> str:
    """Royal Blue for the selected theme pill, white text on it."""
    key = THEME_BUTTON_KEYS[mode]
    return (
        f".st-key-{key} button {{ background-color: var(--rg-primary) !important; "
        "border-color: var(--rg-primary) !important; }"
        f" .st-key-{key} button, .st-key-{key} button * {{ color: #FFFFFF !important; }}"
    )


def _theme_css(mode: str) -> str:
    """Complete style block for the page: variables, base styles and the active pill."""
    return f"<style>{_theme_variables(mode)}\n{_BASE_CSS}\n{_active_pill_css(mode)}</style>"


def _current_theme() -> str:
    value = st.session_state.get(THEME_KEY, DEFAULT_THEME)
    return value if value in THEME_OPTIONS else DEFAULT_THEME


def _set_theme(mode: str) -> None:
    st.session_state[THEME_KEY] = mode


def _render_header() -> None:
    if THEME_KEY not in st.session_state:
        st.session_state[THEME_KEY] = DEFAULT_THEME

    with st.container(key="rg_header"):
        brand_col, switch_col = st.columns([5, 4], vertical_alignment="center")
        with brand_col:
            st.markdown(
                '<div class="rg-brand-title">RubricGuard</div>'
                '<div class="rg-sub">Check how well a submission covers its assignment brief.</div>'
                '<span class="rg-badge">Requirement coverage — not a final grade</span>',
                unsafe_allow_html=True,
            )
        with switch_col:
            for column, mode in zip(st.columns(3, gap="small"), THEME_OPTIONS):
                with column:
                    st.button(
                        THEME_LABELS[mode],
                        key=THEME_BUTTON_KEYS[mode],
                        on_click=_set_theme,
                        args=(mode,),
                        width="stretch",
                        help=f"{mode} theme",
                    )


def _has_content(value: Any) -> bool:
    """True when an uploaded file or non-blank pasted text was provided."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def text_stats(text: str | None) -> str:
    """Live word and character count shown under a paste box."""
    text = text or ""
    words = len(text.split())
    chars = len(text)
    word_label = "word" if words == 1 else "words"
    char_label = "character" if chars == 1 else "characters"
    return f"{words} {word_label} · {chars} {char_label}"


def _input_card(title: str, key: str) -> Any:
    """Render one bordered input card with an upload/paste toggle.

    Returns an UploadedFile, a string, or None.
    """
    label = title.lower()
    with st.container(border=True):
        st.subheader(title, anchor=False)
        mode = st.radio(
            "Input method",
            INPUT_MODES,
            horizontal=True,
            key=f"{key}_mode",
            label_visibility="collapsed",
        )
        if mode == "Upload file":
            uploaded = st.file_uploader(
                f"Upload {label}",
                type=UPLOAD_TYPES,
                key=f"{key}_file",
                label_visibility="collapsed",
            )
            st.caption(UPLOAD_HELPER)
            return uploaded
        text = st.text_area(
            f"Paste {label}",
            key=f"{key}_text",
            height=220,
            placeholder=f"Paste the {label} here...",
            label_visibility="collapsed",
        )
        st.caption(text_stats(text))
        return text


def _render_verification_explainer() -> None:
    with st.expander("How RubricGuard verifies quotes"):
        st.markdown(
            "**Step 1. Extract** a checklist of requirements from the assignment brief.\n\n"
            "**Step 2. Evaluate** the submission, citing a short quote as evidence for each requirement.\n\n"
            "**Step 3. Verify in Python.** Every quote is checked against the submission text. "
            "Claims whose quote cannot be found are downgraded and flagged as unverified."
        )


def _to_text(value: Any, parse_module: Any) -> str:
    """Convert pasted text or an uploaded file into plain text."""
    if isinstance(value, str):
        return value.strip()
    return parse_module.extract_text(value)


def _clear_report() -> None:
    """Dismiss whatever report is shown, live or demo, and reset its fix checkboxes."""
    st.session_state.pop(REPORT_KEY, None)
    st.session_state.pop(SOURCE_KEY, None)
    for key in [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(FIX_KEY_PREFIX)]:
        del st.session_state[key]


def _llm_error_type() -> type[Exception]:
    """The llm module's LLMError, or a placeholder until llm.py is merged.

    Resolved at check time so the app runs before llm.py exists and catches the
    real LLMError once it does.
    """
    try:
        from llm import LLMError
    except ImportError:
        class LLMError(Exception):
            pass
    return LLMError


def _run_check(brief: Any, submission: Any) -> None:
    """Validate inputs, then run extraction and the check, storing the report."""
    # Clear first, so a failed validation or error never leaves a stale report
    # (including a demo report) on screen.
    _clear_report()

    problems = []
    if not _has_content(brief):
        problems.append("Add an assignment brief: upload a file or paste its text.")
    if not _has_content(submission):
        problems.append("Add a student submission: upload a file or paste its text.")
    if problems:
        for problem in problems:
            st.error(problem)
        return

    try:
        import parse
        import pipeline
    except ImportError:
        st.error(
            "The checking engine is not available in this build yet. "
            "Try the demo instead."
        )
        return

    # Readable errors: ValueError from parse/pipeline, and LLMError from llm.py.
    readable_errors = (ValueError, _llm_error_type())

    with st.status("Starting check...", expanded=True) as status:
        try:
            uploads_present = not isinstance(brief, str) or not isinstance(submission, str)
            if uploads_present:
                status.update(label="Reading uploaded files...")
            brief_text = _to_text(brief, parse)
            submission_text = _to_text(submission, parse)

            status.update(label="Extracting rubric criteria and checking submission...")
            report = pipeline.run(brief_text, submission_text)
        except readable_errors as exc:
            # parse, pipeline and llm raise readable messages by contract.
            status.update(label="Could not check these inputs", state="error", expanded=True)
            st.error(str(exc))
            return
        except Exception:
            # Keep raw tracebacks and any API details out of the UI.
            status.update(label="Check failed", state="error", expanded=True)
            st.error(
                "Something went wrong while checking. Please try again, "
                "or use the demo."
            )
            return
        status.update(label="Done", state="complete", expanded=False)

    st.session_state[REPORT_KEY] = report
    st.session_state[SOURCE_KEY] = "live"


def _load_demo() -> None:
    """Load the cached sample report. Needs no API key and never calls the pipeline."""
    _clear_report()

    if not SAMPLE_PATH.is_file():
        st.markdown(
            banner_html("info", "The demo sample is not available yet. Run a check with your own files instead."),
            unsafe_allow_html=True,
        )
        return
    try:
        # utf-8-sig tolerates a byte-order mark, which Windows PowerShell adds.
        report = Report.model_validate_json(SAMPLE_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        st.error("The demo sample could not be read. Run a live check instead.")
        return

    st.session_state[REPORT_KEY] = report
    st.session_state[SOURCE_KEY] = "demo"


def main() -> None:
    st.set_page_config(page_title="RubricGuard", layout="centered")

    # Read the theme before drawing anything, so the CSS matches the choice.
    st.markdown(_theme_css(_current_theme()), unsafe_allow_html=True)
    _render_header()

    brief_col, submission_col = st.columns(2, gap="large")
    with brief_col:
        brief = _input_card("Assignment Brief", key="brief")
    with submission_col:
        submission = _input_card("Student Submission", key="submission")

    _render_verification_explainer()

    check_col, demo_col = st.columns(2)
    with check_col:
        if st.button(
            "Check my submission",
            type="primary",
            width="stretch",
            key="check_button",
        ):
            _run_check(brief, submission)
    with demo_col:
        if st.button("Load sample / demo", width="stretch", key="demo_button"):
            _load_demo()

    report = st.session_state.get(REPORT_KEY)
    if report is not None:
        if st.session_state.get(SOURCE_KEY) == "demo":
            st.markdown(
                banner_html("info", "Viewing cached demo report — no API key needed."),
                unsafe_allow_html=True,
            )
        render_report(report, on_clear=_clear_report)


if __name__ == "__main__":
    main()
