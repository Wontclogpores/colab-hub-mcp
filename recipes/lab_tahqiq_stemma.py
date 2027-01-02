"""Zone 3 Recipe (Turats — Meja I): Manuscript Collation, Taḥqīq Variant Classification, Stemma Codicum & Apparatus Criticus."""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arabic_text import (
    normalize_arabic_orthography,
    strip_tashkil,
)
from corpus_loader import (
    ANALYTIC_JSONL_EXCLUSIONS,
    ANALYTIC_PARQUET_EXCLUSIONS,
    GLOBAL_FILENAME_BLACKLIST,
)
try:
    from corpus_utils import clean_shamela_text
except ImportError:
    from runner.corpus_utils import clean_shamela_text
try:
    from plot_utils import (
        ar,
        configure_arabic_matplotlib,
        log_plot_failure,
        save_figure_safely,
    )
except ImportError:
    from runner.plot_utils import (
        ar,
        configure_arabic_matplotlib,
        log_plot_failure,
        save_figure_safely,
    )
from reporting import (
    MAX_SUMMARY_BYTES,
    render_report_pdf,
    truncate_utf8_bytes,
    write_summary_markdown,
)
from uv_env import (
    ensure_recipe_venv,
    ensure_vllm_venv,
    resolve_constraints_path,
    resolve_worker_script_path,
)

_LOGGER = logging.getLogger("colab_hub.lab_tahqiq_stemma")

RECIPE_META = {
    "name": "lab_tahqiq_stemma",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "cpu",
}

DEFAULT_ARABIC_SIGLA: Tuple[str, ...] = (
    "أ",
    "ب",
    "ج",
    "د",
    "هـ",
    "و",
    "ز",
    "ح",
    "ط",
    "ي",
    "ك",
    "ل",
    "م",
    "ن",
    "س",
)

MIN_WITNESSES = 2
MAX_WITNESSES = 15
DEFAULT_MAX_SECTIONS = 500
MAX_SECTIONS_LIMIT = 5000
VALID_APPARATUS_FORMATS = ("typst", "xelatex", "markdown")
DEFAULT_APPARATUS_FORMATS = ["typst", "markdown"]
WITNESS_FILE_EXTS = (".md", ".txt", ".jsonl")
WITNESS_DENYLIST_NAMES = frozenset(
    {
        "error_log.txt",
        "summary_for_gemini.md",
        "readme.md",
        "index_manifest.json",
        "manifest.json",
        "bootstrap_report.json",
        "_checkpoint.json",
    }
)
DEFAULT_PARAGRAPH_SIM_THRESHOLD = 0.45
DEFAULT_MIN_OVERLAP_THRESHOLD = 0.15
MAX_SUMMARY_SAMPLE_CHARS = 220

# Philological variant weights (Lachmannian shared-error signal strength)
VARIANT_WEIGHTS: Dict[str, float] = {
    "saqt": 3.0,
    "saqt:homoeoteleuton": 3.5,
    "ziyadah": 2.5,
    "ibdal_taqdim": 2.0,
    "tahrif": 1.5,
    "tashif": 1.0,
}

VARIANT_ARABIC_LABELS: Dict[str, str] = {
    "tashif": "تصحيف",
    "tahrif": "تحريف",
    "saqt": "سقط",
    "ziyadah": "زيادة",
    "ibdal_taqdim": "إبدال/تقديم",
}

# Arabic dotless skeleton (rasm) mapping:
# ب/ت/ث/ن/ي -> ٮ, ج/ح/خ -> ح, د/ذ -> د, ر/ز -> ر, س/ش -> س,
# ص/ض -> ص, ط/ظ -> ط, ع/غ -> ع, ف/ق -> ڡ, ه/ة -> ه, أ/إ/آ/ٱ/ا -> ا, و/ؤ -> و
_RASM_TABLE = str.maketrans(
    {
        "ب": "ٮ",
        "ت": "ٮ",
        "ث": "ٮ",
        "ن": "ٮ",
        "ي": "ٮ",
        "ى": "ٮ",
        "ئ": "ٮ",
        "ج": "ح",
        "ح": "ح",
        "خ": "ح",
        "د": "د",
        "ذ": "د",
        "ر": "ر",
        "ز": "ر",
        "س": "س",
        "ش": "س",
        "ص": "ص",
        "ض": "ص",
        "ط": "ط",
        "ظ": "ط",
        "ع": "ع",
        "غ": "ع",
        "ف": "ڡ",
        "ق": "ڡ",
        "ة": "ه",
        "ه": "ه",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
    }
)

_PUNCT_EDGE_RE = re.compile(
    r"^[\s\u060C\u061B\u061F\u066A-\u066D\u06D4\u00AB\u00BB\"'`~!@#$%^&*()\-_=+\[\]{};:,.<>/?\\|،؛؟«»…]+|"
    r"[\s\u060C\u061B\u061F\u066A-\u066D\u06D4\u00AB\u00BB\"'`~!@#$%^&*()\-_=+\[\]{};:,.<>/?\\|،؛؟«»…]+$"
)
_APPARATUS_LEMMA_PUNCT_EDGE_RE = re.compile(
    r"^[\s،.؛:؟!\"'«»()\[\]{}…\u201c\u201d\u2018\u2019\u060C\u061B\u061F\u06D4\-–—]+|"
    r"[\s،.؛:؟!\"'«»()\[\]{}…\u201c\u201d\u2018\u2019\u060C\u061B\u061F\u06D4\-–—]+$"
)
_APPARATUS_TRAILING_FOOTNOTE_RE = re.compile(r"[\(\[]\s*[\u0660-\u06690-9]+\s*[\)\]]?")
_WHITESPACE_RE = re.compile(r"\s+")
_SECTION_SPLIT_RE = re.compile(r"(?:\n\s*\n+|\n(?=#{1,6}\s)|\n---+\s*\n)")
_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u064A]")
_HTML_SUP_RE = re.compile(r"<sup\b[^>]*>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_ANY_TAG_RE = re.compile(r"<[^>]+>")
_YAML_FRONTMATTER_RE = re.compile(r"\A\s*---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_TURATH_PAGE_MARKER_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:---\s*)?"
    r"(?:"
    r"[\[\(]\s*ج\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[/،,\-]?\s*ص\s*[:：]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[\]\)]|"
    r"[\[\(]\s*ص\s*[:：]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[\]\)]|"
    r"[\[\(]\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*/\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[\]\)]|"
    r"(?:الصفحة|صفحة|ص)\s*[:：\-]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]+|"
    r"Page\s+\d+|PageV\d+P\d+"
    r")(?:\s*---)?\s*$",
    re.IGNORECASE,
)
_TURATH_INLINE_PAGE_MARKER_RE = re.compile(
    r"(?:"
    r"[\[\(]\s*ج\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[/،,\-]?\s*ص\s*[:：]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[\]\)]|"
    r"[\[\(]\s*ص\s*[:：]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]+\s*[\]\)]"
    r")"
)
_FOOTNOTE_DIVIDER_RE = re.compile(r"^\s*(?:[_ـ─═]{3,}|-{4,})\s*$")
_NUMBERED_FOOTNOTE_LINE_RE = re.compile(
    r"^\s*(?:[\(\[\{]\s*[0-9\u0660-\u0669\u06F0-\u06F9]{1,3}\s*[\)\]\}]|[0-9\u0660-\u0669\u06F0-\u06F9]{1,3}\s*[-–—/.])\s+\S"
)
_INLINE_FOOTNOTE_CALLOUT_RE = re.compile(
    r"(?:[\(\[]\s*[0-9\u0660-\u0669\u06F0-\u06F9]{1,3}\s*[\)\]]|(?<=[\u0621-\u065F\u0670])[\u0660-\u0669]+)"
)
_EDITOR_FOOTNOTE_CUE_RE = re.compile(
    r"(?:المحقق|التحقيق|تحقيق|شاكر|الأيوبي|الايوبي|هنداوي|هارون|في\s+الأصل|في\s+الاصل|في\s+نسخة|في\s+ط\b|"
    r"انظر\s*:|راجع\s*:|أخرجه|اخرجه|رواه|الهامش|حاشية|مطبوعة|الطبعة|المطبعة|كذا\s+في|سقط\s+من)"
)
_EDITION_TITLE_HEADING_RE = re.compile(r"^\s*#\s+\S")
_EDITION_EDITOR_TAG_TITLE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?[^\n]{2,110}\s+(?:ت|تحقيق|بتحقيق)\s+"
    r"(?:د\.?\s*|الدكتور\s+|الأستاذ\s+|الشيخ\s+)?"
    r"[\u0621-\u065F\u0670]+(?:\s+[\u0621-\u065F\u0670]+){0,3}\s*$"
)
_MODERN_APPARATUS_LINE_RE = re.compile(
    r"(?:"
    r"في\s+هامش\s+(?:المطبوعة|الأصل|الاصل|النسخة|المخطوط|ط\b|س\b|ج\b)|"
    r"في\s+المطبوعة(?:\s|:|،|\.|$)|"
    r"(?:^|[\s،.(«\-–—])(?:و)?في\s+(?:س|ج|ط|أ|ب|م|هـ|د|ك)\s*(?:[:،.]|زيادة|سقط|كذا|بدل|مكرر|ناقص|بياض|هنا|مثله|فقط|$)|"
    r"(?:سقط\s+من|زيادة\s+في|كذا\s+في)\s+(?:س|ج|ط|أ|ب|م|هـ|المطبوعة|الأصل|الاصل|النسخة|المخطوط)|"
    r"(?:انظر|راجع)\s+(?:الفقرة|فقرة|ص\b|صفحة|هامش|حاشية|التعليق|المقدمة|مقدمة\s+التحقيق|ما\s+سبق\s+ص)|"
    r"بتحقيقنا(?:\s|:|،|\.|$)|"
    r"(?:ب)?تحقيق\s+(?:د\.|الدكتور|الأستاذ|الاستاذ|الشيخ|أ\.|محمود\s+(?:محمد\s+)?شاكر|عبد\s+الحميد\s+هنداوي|ياسين\s+الأيوبي|ياسين\s+الايوبي|محمد\s+رشيد\s+رضا)|"
    r"(?:ياسين\s+الأيوبي|ياسين\s+الايوبي|محمود\s+محمد\s+شاكر|عبد\s+الحميد\s+هنداوي)|"
    r"(?:طرابلس\s*[-–—،,]?\s*لبنان|بيروت\s*[-–—،,]?\s*لبنان|القاهرة\s*[-–—،,]?\s*مصر)|"
    r"(?:الطبعة\s+(?:الأولى|الثانية|الثالثة|الرابعة|المنقحة)|دار\s+الكتب\s+العلمية|مطبعة\s+المدني|المكتبة\s+العصرية)"
    r")"
)
_STANDALONE_PAGE_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:---\s*)?(Page\s+\d+|PageV\d+P\d+)(?:\s*---)?\s*$",
    re.IGNORECASE,
)
_INLINE_PAGE_MARKER_RE = re.compile(
    r"\[?\b(Page\s+\d+|PageV\d+P\d+)\b\]?",
    re.IGNORECASE,
)
_PAGE_OR_NUMERIC_TOKEN_RE = re.compile(
    r"^(?:Page\s*\d+|p\.?\s*\d+|PageV\d+P\d+|\d+)$",
    re.IGNORECASE,
)
_LATIN_OR_URL_RE = re.compile(
    r"(https?://[^\s\])<>]+|www\.[^\s\])<>]+|[A-Za-z][A-Za-z0-9_./:@?&=%+-]*(?:\s+[A-Za-z0-9_./:@?&=%+-]+)*)"
)

# Optional vLLM OCR cleanup prompt & schema (reuses /tmp/venv_vllm worker from v1.7+)
OCR_CLEANUP_SYSTEM_PROMPT = (
    "أنت محقق نصوص عربية تراثية ومصحح مخرجات OCR للمخطوطات. "
    "صحّح فقط أخطاء التعرف الضوئي الواضحة (الحروف الملتصقة أو المشوهة أو الضوضاء المطبعية) "
    "دون تغيير صياغة المؤلف أو حذف كلمات أو إضافة شروح."
)
OCR_CLEANUP_USER_TEMPLATE = (
    "صحّح أخطاء OCR الواضحة في النص التالي وأرجعه بصيغة JSON مطابقة للمخطط:\n\n{text}"
)
OCR_CLEANUP_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "cleaned_text": {"type": "string"},
        "corrections_count": {"type": "integer", "minimum": 0},
    },
    "required": ["cleaned_text", "corrections_count"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Arabic Rasm, Orthography, & Edit Distance Helpers
# ---------------------------------------------------------------------------


def _strip_inline_markup_for_alignment(text: str) -> str:
    """Remove HTML tags (like <sup>...</sup> and <br>) before rasm or orthography comparison."""
    if not text:
        return ""
    cleaned = _HTML_SUP_RE.sub("", text)
    cleaned = _HTML_BR_RE.sub(" ", cleaned)
    return _HTML_ANY_TAG_RE.sub("", cleaned)


def _is_non_arabic_or_page_marker(text: str) -> bool:
    """Return True if text is empty, a page/numeric marker, or contains no Arabic letters."""
    stripped = _PUNCT_EDGE_RE.sub("", _strip_inline_markup_for_alignment(text or "")).strip()
    if not stripped:
        return True
    if _PAGE_OR_NUMERIC_TOKEN_RE.match(stripped):
        return True
    return not bool(_ARABIC_CHAR_RE.search(stripped))


def _strip_page_editor_footnotes(page_lines: List[str]) -> List[str]:
    """Remove Shamela/Turath editor footnote blocks separated by rules (___) or trailing numbered notes."""
    if not page_lines:
        return []

    kept: List[str] = []
    for idx, ln in enumerate(page_lines):
        if _FOOTNOTE_DIVIDER_RE.match(ln):
            tail = [t for t in page_lines[idx + 1 :] if t.strip()]
            is_underscore_rule = bool(re.search(r"[_ـ─═]{3,}", ln))
            tail_looks_like_fn = any(
                _NUMBERED_FOOTNOTE_LINE_RE.match(t) or _EDITOR_FOOTNOTE_CUE_RE.search(t)
                for t in tail[:5]
            )
            if is_underscore_rule or tail_looks_like_fn:
                break
        kept.append(ln)

    # Also strip trailing contiguous numbered editor footnote lines at the bottom of a page block
    trailing_fn_start = len(kept)
    fn_lines_seen = 0
    has_editor_cue_in_tail = False
    for idx in range(len(kept) - 1, -1, -1):
        ln_s = kept[idx].strip()
        if not ln_s:
            continue
        if _NUMBERED_FOOTNOTE_LINE_RE.match(ln_s):
            trailing_fn_start = idx
            fn_lines_seen += 1
            if _EDITOR_FOOTNOTE_CUE_RE.search(ln_s):
                has_editor_cue_in_tail = True
        else:
            break

    if fn_lines_seen > 0 and trailing_fn_start > 0:
        body_above = "\n".join(kept[:trailing_fn_start])
        has_inline_callout = bool(_INLINE_FOOTNOTE_CALLOUT_RE.search(body_above))
        if has_editor_cue_in_tail or fn_lines_seen >= 2 or has_inline_callout:
            kept = kept[:trailing_fn_start]

    cleaned_matan: List[str] = []
    for ln in kept:
        if not ln.strip():
            if cleaned_matan and cleaned_matan[-1] != "":
                cleaned_matan.append("")
            continue
        if _MODERN_APPARATUS_LINE_RE.search(ln):
            continue
        # Remove inline numeric footnote callouts like (1), (١), [2] while preserving Arabic-text brackets
        ln_clean = _INLINE_FOOTNOTE_CALLOUT_RE.sub("", ln)
        ln_clean = re.sub(r"[ \t]+", " ", ln_clean).strip()
        if ln_clean:
            cleaned_matan.append(ln_clean)
    while cleaned_matan and cleaned_matan[-1] == "":
        cleaned_matan.pop()
    return cleaned_matan


def clean_turath_witness_text(
    text: str,
    *,
    strip_frontmatter: bool = True,
    strip_page_markers: bool = True,
    strip_editor_footnotes: bool = True,
) -> Tuple[str, List[str]]:
    """Clean Turath/Shamela YAML frontmatter, [ج X / ص Y] page markers, and editor footnote blocks."""
    if not text:
        return "", []

    working = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_frontmatter:
        working = _YAML_FRONTMATTER_RE.sub("", working, count=1)

    page_markers: List[str] = []
    page_chunks: List[List[str]] = [[]]

    for raw_line in working.splitlines():
        if strip_editor_footnotes and (
            _EDITION_TITLE_HEADING_RE.match(raw_line) or _EDITION_EDITOR_TAG_TITLE_RE.match(raw_line)
        ):
            continue
        if strip_page_markers and _TURATH_PAGE_MARKER_LINE_RE.match(raw_line):
            marker = _MARKDOWN_HEADING_RE.sub("", raw_line).strip(" -")
            if marker and marker not in page_markers:
                page_markers.append(marker)
            if page_chunks[-1]:
                page_chunks.append([])
            continue

        line_val = raw_line
        if strip_page_markers:
            def _collect_turath_inline(m: re.Match[str]) -> str:
                mk = _WHITESPACE_RE.sub(" ", m.group(0)).strip()
                if mk and mk not in page_markers:
                    page_markers.append(mk)
                return " "

            line_val = _TURATH_INLINE_PAGE_MARKER_RE.sub(_collect_turath_inline, line_val)
        page_chunks[-1].append(line_val)

    cleaned_chunks: List[str] = []
    for chunk_lines in page_chunks:
        if not any(ln.strip() for ln in chunk_lines):
            continue
        if strip_editor_footnotes:
            # Split chunk into paragraphs only after excising bottom-of-page footnote block
            matan_lines = _strip_page_editor_footnotes(chunk_lines)
        else:
            matan_lines = [ln.strip() for ln in chunk_lines if ln.strip()]
        if matan_lines:
            cleaned_chunks.append("\n".join(matan_lines))

    return "\n\n".join(cleaned_chunks).strip(), page_markers


def preprocess_witness_markup(text: str) -> Tuple[str, List[str]]:
    """Clean Shamela noise, extract Page N & [ج/ص] markers to margin metadata, and normalize <br>/<sup> tags."""
    if not text:
        return "", []
    turath_cleaned, turath_markers = clean_turath_witness_text(
        text,
        strip_frontmatter=True,
        strip_page_markers=True,
        strip_editor_footnotes=True,
    )
    cleaned = clean_shamela_text(turath_cleaned)
    page_markers: List[str] = list(turath_markers)
    kept_lines: List[str] = []

    for line in cleaned.splitlines():
        m_line = _STANDALONE_PAGE_LINE_RE.match(line)
        if m_line:
            marker = _WHITESPACE_RE.sub(" ", m_line.group(1)).strip()
            if marker and marker not in page_markers:
                page_markers.append(marker)
            continue

        def _collect_inline(m: re.Match[str]) -> str:
            marker = _WHITESPACE_RE.sub(" ", m.group(1)).strip()
            if marker and marker not in page_markers:
                page_markers.append(marker)
            return " "

        line_clean = _INLINE_PAGE_MARKER_RE.sub(_collect_inline, line)
        line_clean = re.sub(r"\s*<br\s*/?>\s*", "<br> ", line_clean, flags=re.IGNORECASE)
        line_clean = re.sub(
            r"\s*<sup\b[^>]*>(.*?)</sup>",
            r"<sup>\1</sup>",
            line_clean,
            flags=re.IGNORECASE | re.DOTALL,
        )
        line_clean = re.sub(r"[ \t]+", " ", line_clean).strip()
        if line_clean:
            kept_lines.append(line_clean)

    return "\n".join(kept_lines), page_markers


def extract_rasm(text: str) -> str:
    """Convert Arabic text into its dotless skeletal rasm (kerangka huruf tanpa titik)."""
    if not text:
        return ""
    no_markup = _strip_inline_markup_for_alignment(text)
    stripped = strip_tashkil(no_markup, strip_tatwil=True)
    cleaned = _PUNCT_EDGE_RE.sub("", stripped)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned.translate(_RASM_TABLE)


def normalize_token_for_alignment(token: str, *, normalize_orthography: bool = True) -> str:
    """Return alignment comparison key for a token without mutating the original surface form."""
    if not token:
        return ""
    no_markup = _strip_inline_markup_for_alignment(token)
    core = _PUNCT_EDGE_RE.sub("", no_markup)
    if not core:
        return ""
    if not normalize_orthography:
        return core.strip()
    norm = normalize_arabic_orthography(
        core,
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=True,
        normalize_ta_marbuta=False,
        normalize_alif_maqsura=True,
        normalize_hamza=True,
        strip_punctuation=True,
        collapse_whitespace=True,
    )
    return norm.strip()


def tokenize_arabic_section(text: str, *, normalize_orthography: bool = True) -> List[Tuple[str, str]]:
    """Tokenize a section into `(raw_token, alignment_key)` pairs, keeping original surface forms."""
    if not text:
        return []
    tokens: List[Tuple[str, str]] = []
    for raw in _WHITESPACE_RE.split(text.strip()):
        if not raw:
            continue
        key = normalize_token_for_alignment(raw, normalize_orthography=normalize_orthography)
        if not key:
            continue
        tokens.append((raw, key))
    return tokens


def levenshtein_distance(a: str, b: str) -> int:
    """Exact Levenshtein edit distance using rapidfuzz when installed, else pure-Python DP."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        return int(Levenshtein.distance(a, b))
    except Exception:
        pass

    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


# ---------------------------------------------------------------------------
# Philological Variant Classification Engine (Deterministic)
# ---------------------------------------------------------------------------


def _detect_homoeoteleuton(
    omitted_norm_tokens: Sequence[str],
    context_before_norm: Sequence[str],
    context_after_norm: Sequence[str],
) -> bool:
    """Detect eye-skip (homoeoteleuton / intiqāl al-naẓar) on an omitted segment.

    Triggers when the boundary word of the omitted segment repeats the adjacent
    retained word (either `last(omitted) == last(before)` or `first(omitted) == first(after)`),
    or when the two boundary words share an identical suffix of >= 3 Arabic letters.
    """
    if not omitted_norm_tokens:
        return False

    first_om = omitted_norm_tokens[0]
    last_om = omitted_norm_tokens[-1]
    prev_tok = context_before_norm[-1] if context_before_norm else ""
    next_tok = context_after_norm[0] if context_after_norm else ""

    if prev_tok and last_om == prev_tok:
        return True
    if next_tok and first_om == next_tok:
        return True
    if prev_tok and next_tok and prev_tok == next_tok:
        return True

    # Homoeoteleuton with identical 3+ char ending (e.g., matching morphological/rhyme ending)
    if prev_tok and len(prev_tok) >= 4 and len(last_om) >= 4 and prev_tok[-3:] == last_om[-3:]:
        return True
    if next_tok and len(next_tok) >= 4 and len(first_om) >= 4 and next_tok[-3:] == first_om[-3:]:
        return True
    return False


def classify_variant(
    base_reading: str,
    witness_reading: str,
    *,
    normalize_orthography: bool = True,
    context_before: str = "",
    context_after: str = "",
) -> Dict[str, Any]:
    """Classify a single philological variant between base witness (al-umm) and a witness.

    Categories:
    - `identical`: normalized readings match.
    - `saqt` (سقط): omission of 1+ words in witness; sub_label `homoeoteleuton` if eye-skip detected.
    - `ziyadah` (زيادة): addition of 1+ words in witness.
    - `tashif` (تصحيف): identical dotless rasm, differs only in dots (iʿjām).
    - `tahrif` (تحريف): small rasm divergence (edit distance <= 2, comparable length).
    - `ibdal_taqdim` (إبدال/تقديم وتأخير): word transposition or lexical substitution.
    """
    base_toks = tokenize_arabic_section(base_reading, normalize_orthography=normalize_orthography)
    wit_toks = tokenize_arabic_section(witness_reading, normalize_orthography=normalize_orthography)
    base_norm = [k for _, k in base_toks]
    wit_norm = [k for _, k in wit_toks]

    rasm_base = extract_rasm(base_reading)
    rasm_wit = extract_rasm(witness_reading)

    if base_norm == wit_norm:
        return {
            "variant_type": "identical",
            "sub_label": "",
            "rasm_base": rasm_base,
            "rasm_witness": rasm_wit,
            "edit_distance": 0,
        }

    # Ignore non-Arabic/page metadata differences (e.g. "Page 50" vs "Page 51")
    if _is_non_arabic_or_page_marker(base_reading) and _is_non_arabic_or_page_marker(witness_reading):
        return {
            "variant_type": "identical",
            "sub_label": "ignored_metadata",
            "rasm_base": rasm_base,
            "rasm_witness": rasm_wit,
            "edit_distance": 0,
        }

    # 1. Saqt (omission)
    if base_norm and not wit_norm:
        before_norm = [k for _, k in tokenize_arabic_section(context_before, normalize_orthography=normalize_orthography)]
        after_norm = [k for _, k in tokenize_arabic_section(context_after, normalize_orthography=normalize_orthography)]
        is_homoeo = _detect_homoeoteleuton(base_norm, before_norm, after_norm)
        return {
            "variant_type": "saqt",
            "sub_label": "homoeoteleuton" if is_homoeo else "",
            "rasm_base": rasm_base,
            "rasm_witness": "",
            "edit_distance": len(rasm_base),
        }

    # 2. Ziyadah (addition)
    if wit_norm and not base_norm:
        return {
            "variant_type": "ziyadah",
            "sub_label": "",
            "rasm_base": "",
            "rasm_witness": rasm_wit,
            "edit_distance": len(rasm_wit),
        }

    # 3. Tashif (identical dotless rasm, different diacritical dots — never falls into taqdim_wa_takhir)
    if rasm_base and rasm_base == rasm_wit:
        return {
            "variant_type": "tashif",
            "sub_label": "ijam",
            "rasm_base": rasm_base,
            "rasm_witness": rasm_wit,
            "edit_distance": 0,
        }

    # 4. Taqdim wa-ta'khir (strict: >= 2 tokens and identical token multiset with different order)
    if len(base_norm) >= 2 and len(base_norm) == len(wit_norm) and Counter(base_norm) == Counter(wit_norm):
        return {
            "variant_type": "ibdal_taqdim",
            "sub_label": "taqdim_wa_takhir",
            "rasm_base": rasm_base,
            "rasm_witness": rasm_wit,
            "edit_distance": levenshtein_distance(rasm_base, rasm_wit),
        }

    # 5. Tahrif (small skeletal rasm divergence on Arabic words: edit distance <= 2, comparable length)
    dist = levenshtein_distance(rasm_base, rasm_wit)
    len_diff = abs(len(rasm_base) - len(rasm_wit))
    max_len = max(len(rasm_base), len(rasm_wit), 1)
    if (
        _ARABIC_CHAR_RE.search(base_reading)
        and _ARABIC_CHAR_RE.search(witness_reading)
        and len(base_norm) == len(wit_norm)
        and dist <= 2
        and len_diff <= 2
        and max_len >= 2
        and (dist < max_len)
    ):
        return {
            "variant_type": "tahrif",
            "sub_label": "rasm_shift",
            "rasm_base": rasm_base,
            "rasm_witness": rasm_wit,
            "edit_distance": dist,
        }

    # 6. Ibdal (lexical substitution)
    return {
        "variant_type": "ibdal_taqdim",
        "sub_label": "ibdal",
        "rasm_base": rasm_base,
        "rasm_witness": rasm_wit,
        "edit_distance": dist,
    }


# ---------------------------------------------------------------------------
# Witness Loading & Section Segmentation
# ---------------------------------------------------------------------------


def _is_denied_witness_file(path: Path, input_dir: Path) -> bool:
    """Reject system/log/analytic files so they are never loaded as phantom witnesses."""
    name_low = path.name.lower()
    if path.name.startswith(".") or path.name.startswith("_"):
        return True
    try:
        rel_parts = path.relative_to(input_dir).parts
        if any(part.startswith(".") or part.startswith("_") for part in rel_parts):
            return True
    except ValueError:
        pass
    if path.suffix.lower() == ".log":
        return True
    if (
        name_low in WITNESS_DENYLIST_NAMES
        or name_low in GLOBAL_FILENAME_BLACKLIST
        or name_low in ANALYTIC_PARQUET_EXCLUSIONS
        or name_low in ANALYTIC_JSONL_EXCLUSIONS
    ):
        return True
    return False


def _split_text_into_sections(
    text: str,
    max_sections: int,
    *,
    preprocess_markup: bool = True,
    clean_turath_paratext: bool = True,
) -> Tuple[List[str], List[List[str]]]:
    working_text = text or ""
    doc_page_markers: List[str] = []
    if clean_turath_paratext and working_text.strip():
        working_text, doc_page_markers = clean_turath_witness_text(
            working_text,
            strip_frontmatter=True,
            strip_page_markers=True,
            strip_editor_footnotes=True,
        )

    raw_parts = _SECTION_SPLIT_RE.split(working_text.strip()) if working_text.strip() else []
    sections: List[str] = []
    margin_pages: List[List[str]] = []
    for idx_part, part in enumerate(raw_parts):
        cleaned = part.strip()
        if not cleaned:
            continue
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if not lines:
            continue
        normalized_lines = [_MARKDOWN_HEADING_RE.sub("", ln).strip() for ln in lines]
        joined_raw = "\n".join(ln for ln in normalized_lines if ln)
        if not joined_raw:
            continue
        if preprocess_markup:
            joined_raw, page_markers = preprocess_witness_markup(joined_raw)
        else:
            page_markers = []
        if idx_part < len(doc_page_markers) and doc_page_markers[idx_part] not in page_markers:
            page_markers.insert(0, doc_page_markers[idx_part])
        joined = _WHITESPACE_RE.sub(" ", joined_raw).strip()
        if joined:
            sections.append(joined)
            margin_pages.append(page_markers)
        if len(sections) >= max_sections:
            break
    return sections, margin_pages


def _read_witness_file(
    path: Path,
    max_sections: int,
    *,
    preprocess_markup: bool = True,
    clean_turath_paratext: bool = True,
) -> Tuple[List[str], List[str], List[List[str]]]:
    """Read `.md`, `.txt`, or `.jsonl` (including Kraken/Surya OCR JSONL) into `(sections, citations, margin_pages)`."""
    ext = path.suffix.lower()
    if ext == ".jsonl":
        sections: List[str] = []
        citations: List[str] = []
        margin_pages: List[List[str]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                txt = (
                    rec.get("text")
                    or rec.get("markdown")
                    or rec.get("page_text")
                    or rec.get("content")
                    or rec.get("ocr_text")
                    or ""
                )
                if not isinstance(txt, str) or not txt.strip():
                    continue
                page_ref = rec.get("page") or rec.get("page_number") or rec.get("folio") or idx
                sub_secs, sub_pages = _split_text_into_sections(
                    txt,
                    max_sections - len(sections),
                    preprocess_markup=preprocess_markup,
                    clean_turath_paratext=clean_turath_paratext,
                )
                for s_idx, sec in enumerate(sub_secs, start=1):
                    sections.append(sec)
                    citations.append(f"p.{page_ref}" if len(sub_secs) == 1 else f"p.{page_ref}.{s_idx}")
                    margin_pages.append(sub_pages[s_idx - 1] if s_idx - 1 < len(sub_pages) else [])
                    if len(sections) >= max_sections:
                        break
                if len(sections) >= max_sections:
                    break
        return sections, citations, margin_pages

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    sections, margin_pages = _split_text_into_sections(
        raw_text,
        max_sections,
        preprocess_markup=preprocess_markup,
        clean_turath_paratext=clean_turath_paratext,
    )
    citations = [f"§{i + 1}" for i in range(len(sections))]
    return sections, citations, margin_pages


def load_witnesses(
    input_dir: Path,
    *,
    witness_labels: Optional[Dict[str, str]] = None,
    base_witness: Optional[str] = None,
    max_sections: int = DEFAULT_MAX_SECTIONS,
    preprocess_markup: bool = True,
    clean_turath_paratext: bool = True,
    report_progress: Any = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Discover 2..15 manuscript witness files, enforce whitelist/denylist, assign sigla, and select base witness."""
    labels_map = {str(k).strip(): str(v).strip() for k, v in (witness_labels or {}).items() if str(v).strip()}
    candidates: List[Path] = []
    if input_dir.exists():
        for p in sorted(input_dir.rglob("*")):
            if not p.is_file():
                continue
            if _is_denied_witness_file(p, input_dir):
                _LOGGER.warning("Ignoring denied system/log file: %s", p.name)
                continue
            if p.suffix.lower() not in WITNESS_FILE_EXTS:
                continue
            if labels_map:
                rel = str(p.relative_to(input_dir)).replace("\\", "/")
                is_whitelisted = (
                    p.name in labels_map
                    or rel in labels_map
                    or p.stem in labels_map
                )
                if not is_whitelisted:
                    msg = f"Mengabaikan file di luar whitelist witness_labels: {rel}"
                    _LOGGER.warning(msg)
                    if callable(report_progress):
                        try:
                            report_progress(None, msg, level="warn")
                        except Exception:
                            pass
                    continue
            candidates.append(p)

    if len(candidates) < MIN_WITNESSES:
        raise ValueError(
            f"lab_tahqiq_stemma memerlukan minimal {MIN_WITNESSES} saksi naskah (.md/.txt/.jsonl), "
            f"ditemukan {len(candidates)} di {input_dir}."
        )
    if len(candidates) > MAX_WITNESSES:
        raise ValueError(
            f"lab_tahqiq_stemma mendukung maksimal {MAX_WITNESSES} saksi naskah, "
            f"ditemukan {len(candidates)} file."
        )

    used_sigla: set[str] = set()
    witnesses: List[Dict[str, Any]] = []

    # First pass: resolve explicit witness_labels
    explicit_sigla: Dict[int, str] = {}
    for idx, p in enumerate(candidates):
        rel = str(p.relative_to(input_dir)).replace("\\", "/")
        sig = (
            labels_map.get(p.name)
            or labels_map.get(rel)
            or labels_map.get(p.stem)
        )
        if sig:
            explicit_sigla[idx] = sig
            used_sigla.add(sig)

    auto_pool = [s for s in DEFAULT_ARABIC_SIGLA if s not in used_sigla]
    auto_cursor = 0

    for idx, p in enumerate(candidates):
        if idx in explicit_sigla:
            siglum = explicit_sigla[idx]
        elif auto_cursor < len(auto_pool):
            siglum = auto_pool[auto_cursor]
            auto_cursor += 1
        else:
            siglum = f"ن{idx + 1}"
        used_sigla.add(siglum)

        sections, citations, margin_pages = _read_witness_file(
            p,
            max_sections=max_sections,
            preprocess_markup=preprocess_markup,
            clean_turath_paratext=clean_turath_paratext,
        )
        word_count = sum(len(_WHITESPACE_RE.split(s.strip())) for s in sections if s.strip())
        witnesses.append(
            {
                "siglum": siglum,
                "filename": p.name,
                "stem": p.stem,
                "relpath": str(p.relative_to(input_dir)).replace("\\", "/"),
                "path": str(p),
                "sections": sections,
                "citations": citations,
                "margin_pages": margin_pages,
                "word_count": word_count,
            }
        )

    # Resolve base_witness (al-umm)
    resolved_base: Optional[str] = None
    if base_witness and str(base_witness).strip():
        target = str(base_witness).strip()
        for w in witnesses:
            if target in (w["siglum"], w["filename"], w["stem"], w["relpath"]):
                resolved_base = w["siglum"]
                break
        if resolved_base is None:
            avail = [f"{w['siglum']} ({w['filename']})" for w in witnesses]
            raise ValueError(
                f"base_witness '{target}' tidak ditemukan di antara saksi naskah: {', '.join(avail)}."
            )
    else:
        # Default: longest witness by word_count (tie-broken by first in sorted order)
        best = max(enumerate(witnesses), key=lambda item: (item[1]["word_count"], -item[0]))[1]
        resolved_base = best["siglum"]

    return witnesses, resolved_base


# ---------------------------------------------------------------------------
# Deterministic Anchor-Based Multi-Sequence Alignment (MSA) Engine
# ---------------------------------------------------------------------------


def _anchor_align_pair(
    base_keys: Sequence[str],
    wit_keys: Sequence[str],
    *,
    anchor_threshold: int = 350,
) -> List[Tuple[str, int, int, int, int]]:
    """Anchor-based sequence alignment returning SequenceMatcher-compatible opcodes.

    For long sections (> anchor_threshold tokens), splits recursively on unique
    shared anchor tokens so alignment stays fast and deterministic across hundreds
    of pages without requiring Java CollateX.
    """
    n_b, n_w = len(base_keys), len(wit_keys)
    if n_b == 0 and n_w == 0:
        return []
    if n_b == 0:
        return [("insert", 0, 0, 0, n_w)]
    if n_w == 0:
        return [("delete", 0, n_b, 0, 0)]

    if max(n_b, n_w) <= anchor_threshold:
        sm = difflib.SequenceMatcher(None, base_keys, wit_keys, autojunk=False)
        return list(sm.get_opcodes())

    # Find unique shared anchors (tokens appearing exactly once in base and once in witness)
    b_counts = Counter(base_keys)
    w_counts = Counter(wit_keys)
    w_pos = {tok: idx for idx, tok in enumerate(wit_keys) if w_counts[tok] == 1}
    anchors: List[Tuple[int, int]] = []
    for b_idx, tok in enumerate(base_keys):
        if b_counts[tok] == 1 and tok in w_pos:
            anchors.append((b_idx, w_pos[tok]))

    if not anchors:
        sm = difflib.SequenceMatcher(None, base_keys, wit_keys, autojunk=False)
        return list(sm.get_opcodes())

    # Longest Increasing Subsequence (LIS) on witness positions to guarantee monotonic anchors
    dp_ends: List[int] = []
    dp_idx: List[int] = []
    parent = [-1] * len(anchors)
    import bisect

    for i, (_, w_i) in enumerate(anchors):
        pos = bisect.bisect_left(dp_ends, w_i)
        if pos == len(dp_ends):
            dp_ends.append(w_i)
            dp_idx.append(i)
        else:
            dp_ends[pos] = w_i
            dp_idx[pos] = i
        if pos > 0:
            parent[i] = dp_idx[pos - 1]

    lis: List[Tuple[int, int]] = []
    cur = dp_idx[-1]
    while cur != -1:
        lis.append(anchors[cur])
        cur = parent[cur]
    lis.reverse()

    # Pick anchor nearest the midpoint for balanced divide-and-conquer
    mid_b = n_b // 2
    pivot_b, pivot_w = min(lis, key=lambda pair: abs(pair[0] - mid_b))

    left_ops = _anchor_align_pair(base_keys[:pivot_b], wit_keys[:pivot_w], anchor_threshold=anchor_threshold)
    right_ops = _anchor_align_pair(
        base_keys[pivot_b + 1 :],
        wit_keys[pivot_w + 1 :],
        anchor_threshold=anchor_threshold,
    )

    merged: List[Tuple[str, int, int, int, int]] = list(left_ops)
    merged.append(("equal", pivot_b, pivot_b + 1, pivot_w, pivot_w + 1))
    for tag, i1, i2, j1, j2 in right_ops:
        merged.append((tag, i1 + pivot_b + 1, i2 + pivot_b + 1, j1 + pivot_w + 1, j2 + pivot_w + 1))

    # Coalesce adjacent equal opcodes
    compact: List[Tuple[str, int, int, int, int]] = []
    for op in merged:
        if compact and compact[-1][0] == "equal" and op[0] == "equal":
            prev = compact[-1]
            compact[-1] = ("equal", prev[1], op[2], prev[3], op[4])
        else:
            compact.append(op)
    return compact


def _paragraph_rasm_tokens(text: str) -> List[str]:
    toks = tokenize_arabic_section(text, normalize_orthography=True)
    return [extract_rasm(raw) for raw, _ in toks if extract_rasm(raw)]


def paragraph_rasm_similarity(
    para_a: str,
    para_b: str,
    *,
    tokens_a: Optional[Sequence[str]] = None,
    tokens_b: Optional[Sequence[str]] = None,
    counter_a: Optional[Counter[str]] = None,
    counter_b: Optional[Counter[str]] = None,
) -> float:
    """Compute skeletal rasm similarity between two paragraphs in [0.0, 1.0]."""
    ta = list(tokens_a) if tokens_a is not None else _paragraph_rasm_tokens(para_a)
    tb = list(tokens_b) if tokens_b is not None else _paragraph_rasm_tokens(para_b)
    if not ta or not tb:
        return 0.0
    ca = counter_a if counter_a is not None else Counter(ta)
    cb = counter_b if counter_b is not None else Counter(tb)
    overlap = sum((ca & cb).values())
    dice = (2.0 * overlap) / float(len(ta) + len(tb))
    if dice < 0.30:
        return dice
    return float(difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio())


def _needleman_wunsch_paragraphs(
    base_paras: Sequence[str],
    wit_paras: Sequence[str],
    *,
    threshold: float = DEFAULT_PARAGRAPH_SIM_THRESHOLD,
    gap_penalty: float = -0.20,
) -> List[Tuple[Optional[int], Optional[int]]]:
    """Align witness paragraphs to base paragraphs via Needleman-Wunsch using rasm similarity."""
    m, n = len(base_paras), len(wit_paras)
    if m == 0 and n == 0:
        return []
    if m == 0:
        return [(None, j) for j in range(n)]
    if n == 0:
        return [(i, None) for i in range(m)]

    base_toks = [_paragraph_rasm_tokens(p) for p in base_paras]
    wit_toks = [_paragraph_rasm_tokens(p) for p in wit_paras]
    base_cnts = [Counter(t) for t in base_toks]
    wit_cnts = [Counter(t) for t in wit_toks]

    dp = np.zeros((m + 1, n + 1), dtype=float)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)  # 1: diag, 2: up (del), 3: left (ins)
    for i in range(1, m + 1):
        dp[i, 0] = i * gap_penalty
        bt[i, 0] = 2
    for j in range(1, n + 1):
        dp[0, j] = j * gap_penalty
        bt[0, j] = 3

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sim = paragraph_rasm_similarity(
                base_paras[i - 1],
                wit_paras[j - 1],
                tokens_a=base_toks[i - 1],
                tokens_b=wit_toks[j - 1],
                counter_a=base_cnts[i - 1],
                counter_b=wit_cnts[j - 1],
            )
            match_score = sim if sim >= threshold else -1.0
            diag = dp[i - 1, j - 1] + match_score
            up = dp[i - 1, j] + gap_penalty
            left = dp[i, j - 1] + gap_penalty
            if diag >= up and diag >= left:
                dp[i, j] = diag
                bt[i, j] = 1
            elif up >= left:
                dp[i, j] = up
                bt[i, j] = 2
            else:
                dp[i, j] = left
                bt[i, j] = 3

    aligned: List[Tuple[Optional[int], Optional[int]]] = []
    i, j = m, n
    while i > 0 or j > 0:
        move = int(bt[i, j])
        if move == 1:
            sim = paragraph_rasm_similarity(
                base_paras[i - 1],
                wit_paras[j - 1],
                tokens_a=base_toks[i - 1],
                tokens_b=wit_toks[j - 1],
                counter_a=base_cnts[i - 1],
                counter_b=wit_cnts[j - 1],
            )
            if sim >= threshold:
                aligned.append((i - 1, j - 1))
            else:
                # Below threshold: treat as gap pair rather than misaligned drift
                aligned.append((None, j - 1))
                aligned.append((i - 1, None))
            i -= 1
            j -= 1
        elif move == 2:
            aligned.append((i - 1, None))
            i -= 1
        else:
            aligned.append((None, j - 1))
            j -= 1

    aligned.reverse()
    return aligned


def _compute_rasm_pair_overlap(rasm_a: Sequence[str], rasm_b: Sequence[str]) -> float:
    """Compute content overlap in [0.0, 1.0] using rasm 3-gram Dice + contiguous matching blocks."""
    na, nb = len(rasm_a), len(rasm_b)
    if na == 0 or nb == 0:
        return 0.0
    min_len = min(na, nb)

    if min_len >= 6:
        ng_a = Counter(tuple(rasm_a[i : i + 3]) for i in range(na - 2))
        ng_b = Counter(tuple(rasm_b[i : i + 3]) for i in range(nb - 2))
        ng_overlap = sum((ng_a & ng_b).values())
        ngram3_dice = (2.0 * ng_overlap) / float((na - 2) + (nb - 2))
    else:
        ca, cb = Counter(rasm_a), Counter(rasm_b)
        ngram3_dice = (2.0 * sum((ca & cb).values())) / float(na + nb)

    min_block = 3 if min_len >= 15 else (2 if min_len >= 4 else 1)
    sm = difflib.SequenceMatcher(None, rasm_a, rasm_b, autojunk=False)
    matched_tokens = sum(b.size for b in sm.get_matching_blocks() if b.size >= min_block)
    block_cov = (2.0 * matched_tokens) / float(na + nb)

    return round(min(1.0, max(ngram3_dice, block_cov)), 4)


def compute_pairwise_witness_overlap(
    witnesses: List[Dict[str, Any]],
    *,
    min_overlap_threshold: float = DEFAULT_MIN_OVERLAP_THRESHOLD,
) -> Dict[str, Any]:
    """Compute pairwise content overlap across all witnesses and flag low-overlap pairs."""
    rasm_by_sig: Dict[str, List[str]] = {
        w["siglum"]: _paragraph_rasm_tokens(" ".join(w.get("sections") or []))
        for w in witnesses
    }
    sigla = [w["siglum"] for w in witnesses]
    pair_scores: Dict[str, float] = {}
    pairs: List[Dict[str, Any]] = []
    low_overlap_pairs: List[Dict[str, Any]] = []

    for i in range(len(sigla)):
        for j in range(i + 1, len(sigla)):
            sa, sb = sigla[i], sigla[j]
            score = _compute_rasm_pair_overlap(rasm_by_sig[sa], rasm_by_sig[sb])
            pair_key = f"{sa}↔{sb}"
            pair_scores[pair_key] = score
            entry = {
                "witness_a": sa,
                "witness_b": sb,
                "pair": pair_key,
                "overlap_score": score,
                "below_threshold": score < min_overlap_threshold,
            }
            pairs.append(entry)
            if score < min_overlap_threshold:
                low_overlap_pairs.append(entry)

    min_ov = min((p["overlap_score"] for p in pairs), default=1.0)
    warnings: List[str] = []
    if low_overlap_pairs:
        detail = ", ".join(f"({p['witness_a']})↔({p['witness_b']})={p['overlap_score']:.4f}" for p in low_overlap_pairs)
        warnings.append(
            f"LOW_OVERLAP_WARNING: Overlap konten antar saksi di bawah ambang {min_overlap_threshold:.2f} "
            f"({detail}). Periksa apakah saksi berasal dari bagian/bab berbeda atau masih berisi mukadimah editor."
        )
    return {
        "min_overlap_threshold": float(min_overlap_threshold),
        "min_overlap": round(float(min_ov), 4),
        "pair_scores": pair_scores,
        "pairs": pairs,
        "low_overlap_pairs": low_overlap_pairs,
        "low_overlap_warning": bool(low_overlap_pairs),
        "warnings": warnings,
    }


def _find_monotonic_ngram_anchors(
    base_rasm: Sequence[str],
    wit_rasm: Sequence[str],
    ngram_size: int = 3,
) -> List[Tuple[int, int]]:
    """Find a monotonic chain of shared rasm n-gram anchor coordinates (base_idx, wit_idx)."""
    import bisect

    nb, nw = len(base_rasm), len(wit_rasm)
    if nb < ngram_size or nw < ngram_size:
        return []

    b_pos: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    w_pos: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i in range(nb - ngram_size + 1):
        b_pos[tuple(base_rasm[i : i + ngram_size])].append(i)
    for j in range(nw - ngram_size + 1):
        w_pos[tuple(wit_rasm[j : j + ngram_size])].append(j)

    raw_anchors: List[Tuple[int, int]] = []
    for ng, b_idxs in b_pos.items():
        if len(b_idxs) > 3:
            continue
        w_idxs = w_pos.get(ng)
        if not w_idxs or len(w_idxs) > 3:
            continue
        if len(b_idxs) == 1 and len(w_idxs) == 1:
            raw_anchors.append((b_idxs[0], w_idxs[0]))
        else:
            for bi in b_idxs:
                nearest_wj = min(w_idxs, key=lambda wj: abs((wj / max(1, nw)) - (bi / max(1, nb))))
                raw_anchors.append((bi, nearest_wj))

    if not raw_anchors:
        return []

    raw_anchors.sort(key=lambda pair: (pair[0], -pair[1]))
    # LIS on witness positions for strictly monotonic alignment
    dp_ends: List[int] = []
    dp_idx: List[int] = []
    parent = [-1] * len(raw_anchors)
    for idx, (_bi, wj) in enumerate(raw_anchors):
        pos = bisect.bisect_left(dp_ends, wj)
        if pos == len(dp_ends):
            dp_ends.append(wj)
            dp_idx.append(idx)
        else:
            dp_ends[pos] = wj
            dp_idx[pos] = idx
        if pos > 0:
            parent[idx] = dp_idx[pos - 1]

    chain: List[Tuple[int, int]] = []
    cur = dp_idx[-1]
    while cur != -1:
        chain.append(raw_anchors[cur])
        cur = parent[cur]
    chain.reverse()
    return chain


def anchor_witnesses_by_content(
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
    *,
    min_overlap_threshold: float = DEFAULT_MIN_OVERLAP_THRESHOLD,
    similarity_threshold: float = DEFAULT_PARAGRAPH_SIM_THRESHOLD,
) -> Dict[str, Any]:
    """Content-based anchoring: re-segment witnesses with shifted page splits onto base section boundaries."""
    by_sig = {w["siglum"]: w for w in witnesses}
    base_w = by_sig[base_siglum]
    base_secs: List[str] = list(base_w.get("sections") or [])
    if not base_secs:
        return {"anchored_witnesses": [], "applied": False}

    # Build base flattened tokens & section token boundaries
    base_raw_tokens: List[str] = []
    base_rasm: List[str] = []
    base_sec_bounds: List[Tuple[int, int]] = []
    for sec in base_secs:
        s_start = len(base_rasm)
        for raw, key in tokenize_arabic_section(sec, normalize_orthography=True):
            r = extract_rasm(raw) or key
            base_raw_tokens.append(raw)
            base_rasm.append(r)
        base_sec_bounds.append((s_start, len(base_rasm)))

    anchored_sigs: List[str] = []
    for w in witnesses:
        sig = w["siglum"]
        if sig == base_siglum:
            continue
        wit_secs: List[str] = list(w.get("sections") or [])
        if not wit_secs:
            continue

        wit_raw_tokens: List[str] = []
        wit_rasm: List[str] = []
        for sec in wit_secs:
            for raw, key in tokenize_arabic_section(sec, normalize_orthography=True):
                r = extract_rasm(raw) or key
                wit_raw_tokens.append(raw)
                wit_rasm.append(r)

        pair_ov = _compute_rasm_pair_overlap(base_rasm, wit_rasm)
        if pair_ov < min_overlap_threshold:
            continue

        # Check whether direct paragraph alignment already succeeds cleanly
        direct_pairs = _needleman_wunsch_paragraphs(base_secs, wit_secs, threshold=similarity_threshold)
        direct_matched = sum(1 for bi, wi in direct_pairs if bi is not None and wi is not None)
        direct_sim_sum = sum(
            paragraph_rasm_similarity(base_secs[bi], wit_secs[wi])
            for bi, wi in direct_pairs
            if bi is not None and wi is not None
        )
        if len(wit_secs) == len(base_secs) and direct_matched >= max(1, len(base_secs) // 2):
            # Already aligned 1-to-1 on section index order (e.g. genuine local divergence without shifted breaks)
            continue

        anchors = _find_monotonic_ngram_anchors(base_rasm, wit_rasm, ngram_size=3)
        if len(anchors) < 2:
            anchors = _find_monotonic_ngram_anchors(base_rasm, wit_rasm, ngram_size=2)
        if not anchors:
            continue

        # Map each base section boundary [b_start, b_end) to witness token index via linear interpolation on anchors
        def _map_base_pos_to_wit(b_pos: int) -> int:
            if b_pos <= anchors[0][0]:
                return max(0, anchors[0][1] - (anchors[0][0] - b_pos))
            if b_pos >= anchors[-1][0]:
                return min(len(wit_raw_tokens), anchors[-1][1] + (b_pos - anchors[-1][0]))
            for k in range(len(anchors) - 1):
                b0, w0 = anchors[k]
                b1, w1 = anchors[k + 1]
                if b0 <= b_pos <= b1:
                    if b1 == b0:
                        return w0
                    frac = (b_pos - b0) / float(b1 - b0)
                    return int(round(w0 + frac * (w1 - w0)))
            return len(wit_raw_tokens)

        candidate_secs: List[str] = []
        prev_w_end = _map_base_pos_to_wit(base_sec_bounds[0][0])
        for sec_i, (b_s, b_e) in enumerate(base_sec_bounds):
            w_s = prev_w_end
            w_e = _map_base_pos_to_wit(b_e)
            if w_e < w_s:
                w_e = w_s
            # Only emit section if witness has tokens in this anchored span
            seg_txt = " ".join(wit_raw_tokens[w_s:w_e]).strip()
            candidate_secs.append(seg_txt)
            prev_w_end = w_e

        cand_non_empty = [s for s in candidate_secs if s]
        if not cand_non_empty:
            continue

        anchored_sim_sum = sum(
            paragraph_rasm_similarity(base_secs[idx_s], candidate_secs[idx_s])
            for idx_s in range(len(base_secs))
            if candidate_secs[idx_s]
        )
        anchored_matched = sum(
            1
            for idx_s in range(len(base_secs))
            if candidate_secs[idx_s]
            and paragraph_rasm_similarity(base_secs[idx_s], candidate_secs[idx_s]) >= similarity_threshold
        )

        # Commit anchored re-segmentation only when it strictly improves macro alignment
        if anchored_matched > direct_matched or anchored_sim_sum > direct_sim_sum + 0.15:
            w["sections"] = cand_non_empty
            w["citations"] = [f"§{i + 1}" for i in range(len(cand_non_empty))]
            w["margin_pages"] = [[] for _ in cand_non_empty]
            w["word_count"] = sum(len(_WHITESPACE_RE.split(s)) for s in cand_non_empty)
            anchored_sigs.append(sig)

    return {"anchored_witnesses": anchored_sigs, "applied": bool(anchored_sigs)}


def align_paragraphs_macro(
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
    *,
    similarity_threshold: float = DEFAULT_PARAGRAPH_SIM_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Stage 1 (Macro-Alignment): Align paragraph sequences across all witnesses onto base slots."""
    by_sig = {w["siglum"]: w for w in witnesses}
    base_w = by_sig[base_siglum]
    base_secs: List[str] = list(base_w.get("sections", []))
    base_cites: List[str] = list(base_w.get("citations", []))
    base_pages: List[List[str]] = list(base_w.get("margin_pages", []))
    other_sigla = [w["siglum"] for w in witnesses if w["siglum"] != base_siglum]

    n_base = len(base_secs)
    base_slot_wit_idx: Dict[int, Dict[str, Optional[int]]] = {
        i: {s: None for s in other_sigla} for i in range(n_base)
    }
    insertions_before: Dict[int, List[Tuple[str, int, str]]] = defaultdict(list)

    for sig in other_sigla:
        wit_secs: List[str] = list(by_sig[sig].get("sections", []))
        pairs = _needleman_wunsch_paragraphs(
            base_secs,
            wit_secs,
            threshold=similarity_threshold,
        )
        pending_ins: List[Tuple[int, str]] = []
        for b_idx, w_idx in pairs:
            if b_idx is None and w_idx is not None:
                pending_ins.append((w_idx, wit_secs[w_idx]))
            elif b_idx is not None:
                for ins_w_idx, ins_txt in pending_ins:
                    insertions_before[b_idx].append((sig, ins_w_idx, ins_txt))
                pending_ins.clear()
                base_slot_wit_idx[b_idx][sig] = w_idx
        for ins_w_idx, ins_txt in pending_ins:
            insertions_before[n_base].append((sig, ins_w_idx, ins_txt))

    slots: List[Dict[str, Any]] = []

    def _emit_ziyadah_slots(anchor_pos: int) -> None:
        items = insertions_before.get(anchor_pos, [])
        if not items:
            return
        groups: List[Dict[str, Any]] = []
        for sig, w_idx, txt in items:
            placed = False
            for grp in groups:
                if sig not in grp["witness_texts"] and paragraph_rasm_similarity(grp["rep_text"], txt) >= similarity_threshold:
                    grp["witness_texts"][sig] = txt
                    grp["witness_indices"][sig] = w_idx
                    placed = True
                    break
            if not placed:
                groups.append(
                    {
                        "rep_text": txt,
                        "witness_texts": {sig: txt},
                        "witness_indices": {sig: w_idx},
                    }
                )
        for grp in groups:
            slots.append(
                {
                    "base_idx": None,
                    "base_text": "",
                    "citation": f"§{anchor_pos + 1}+",
                    "margin_pages": [],
                    "witness_texts": {s: grp["witness_texts"].get(s) for s in other_sigla},
                    "witness_indices": {s: grp["witness_indices"].get(s) for s in other_sigla},
                    "is_paragraph_ziyadah": True,
                }
            )

    for b_idx in range(n_base):
        _emit_ziyadah_slots(b_idx)
        wit_texts: Dict[str, Optional[str]] = {}
        wit_indices: Dict[str, Optional[int]] = {}
        slot_pages = list(base_pages[b_idx]) if b_idx < len(base_pages) else []
        for sig in other_sigla:
            w_idx = base_slot_wit_idx[b_idx][sig]
            wit_indices[sig] = w_idx
            if w_idx is not None:
                wit_secs = by_sig[sig].get("sections", [])
                wit_texts[sig] = wit_secs[w_idx] if w_idx < len(wit_secs) else None
                w_pages = by_sig[sig].get("margin_pages", [])
                if w_idx < len(w_pages):
                    for mp in w_pages[w_idx]:
                        if mp not in slot_pages:
                            slot_pages.append(mp)
            else:
                wit_texts[sig] = None
        slots.append(
            {
                "base_idx": b_idx,
                "base_text": base_secs[b_idx],
                "citation": base_cites[b_idx] if b_idx < len(base_cites) else f"§{b_idx + 1}",
                "margin_pages": slot_pages,
                "witness_texts": wit_texts,
                "witness_indices": wit_indices,
                "is_paragraph_ziyadah": False,
            }
        )
    _emit_ziyadah_slots(n_base)
    return slots


def _subalign_replace_by_rasm(
    base_slice: Sequence[Tuple[str, str]],
    wit_slice: Sequence[Tuple[str, str]],
    i_offset: int,
    j_offset: int,
) -> List[Tuple[str, int, int, int, int]]:
    """Stage 2 micro-refinement: split multi-word replace spans into 1-to-1 word alignments using rasm."""
    len_b = len(base_slice)
    len_w = len(wit_slice)
    if len_b == 0 and len_w == 0:
        return []
    if len_b == 0:
        return [("insert", i_offset, i_offset, j_offset, j_offset + len_w)]
    if len_w == 0:
        return [("delete", i_offset, i_offset + len_b, j_offset, j_offset)]
    if len_b == 1 and len_w == 1:
        return [("replace", i_offset, i_offset + 1, j_offset, j_offset + 1)]

    base_keys = [k for _, k in base_slice]
    wit_keys = [k for _, k in wit_slice]
    if len_b == len_w and len_b >= 2 and Counter(base_keys) == Counter(wit_keys):
        return [("replace", i_offset, i_offset + len_b, j_offset, j_offset + len_w)]

    rasm_b = [extract_rasm(raw) for raw, _ in base_slice]
    rasm_w = [extract_rasm(raw) for raw, _ in wit_slice]

    if max(len_b, len_w) > 120:
        sm = difflib.SequenceMatcher(None, rasm_b, rasm_w, autojunk=False)
        sm_ops = sm.get_opcodes()
        if len(sm_ops) == 1 and sm_ops[0][0] == "replace" and sm_ops[0][1] == 0 and sm_ops[0][2] == len_b and sm_ops[0][3] == 0 and sm_ops[0][4] == len_w:
            return [("replace", i_offset, i_offset + len_b, j_offset, j_offset + len_w)]
        out_ops: List[Tuple[str, int, int, int, int]] = []
        for tag, i1, i2, j1, j2 in sm_ops:
            if tag == "equal":
                for k in range(i2 - i1):
                    b_i = i_offset + i1 + k
                    w_j = j_offset + j1 + k
                    op_tag = "equal" if base_keys[i1 + k] == wit_keys[j1 + k] else "replace"
                    out_ops.append((op_tag, b_i, b_i + 1, w_j, w_j + 1))
            elif tag == "replace":
                out_ops.extend(
                    _subalign_replace_by_rasm(
                        base_slice[i1:i2],
                        wit_slice[j1:j2],
                        i_offset + i1,
                        j_offset + j1,
                    )
                )
            elif tag == "delete":
                out_ops.append(("delete", i_offset + i1, i_offset + i2, j_offset + j1, j_offset + j1))
            else:
                out_ops.append(("insert", i_offset + i1, i_offset + i1, j_offset + j1, j_offset + j2))
        return out_ops

    gap_pen = -0.8
    dp = np.zeros((len_b + 1, len_w + 1), dtype=float)
    bt = np.zeros((len_b + 1, len_w + 1), dtype=np.int8)
    for u in range(1, len_b + 1):
        dp[u, 0] = u * gap_pen
        bt[u, 0] = 2
    for v in range(1, len_w + 1):
        dp[0, v] = v * gap_pen
        bt[0, v] = 3

    for u in range(1, len_b + 1):
        rb = rasm_b[u - 1]
        kb = base_keys[u - 1]
        for v in range(1, len_w + 1):
            rw = rasm_w[v - 1]
            kw = wit_keys[v - 1]
            if kb == kw:
                sub_score = 3.0
            elif rb and rb == rw:
                sub_score = 2.5
            else:
                max_l = max(len(rb), len(rw), 1)
                if max_l >= 2 and levenshtein_distance(rb, rw) <= 2:
                    sub_score = 1.0
                else:
                    sub_score = -0.5

            diag = dp[u - 1, v - 1] + sub_score
            up = dp[u - 1, v] + gap_pen
            left = dp[u, v - 1] + gap_pen
            if diag >= up and diag >= left:
                dp[u, v] = diag
                bt[u, v] = 1
            elif up >= left:
                dp[u, v] = up
                bt[u, v] = 2
            else:
                dp[u, v] = left
                bt[u, v] = 3

    raw_ops: List[Tuple[str, int, int, int, int]] = []
    u, v = len_b, len_w
    while u > 0 or v > 0:
        move = int(bt[u, v])
        if move == 1:
            op_tag = "equal" if base_keys[u - 1] == wit_keys[v - 1] else "replace"
            raw_ops.append((op_tag, i_offset + u - 1, i_offset + u, j_offset + v - 1, j_offset + v))
            u -= 1
            v -= 1
        elif move == 2:
            raw_ops.append(("delete", i_offset + u - 1, i_offset + u, j_offset + v, j_offset + v))
            u -= 1
        else:
            raw_ops.append(("insert", i_offset + u, i_offset + u, j_offset + v - 1, j_offset + v))
            v -= 1
    raw_ops.reverse()

    coalesced: List[Tuple[str, int, int, int, int]] = []
    for op in raw_ops:
        if coalesced and op[0] in ("delete", "insert", "equal") and coalesced[-1][0] == op[0]:
            prev = coalesced[-1]
            coalesced[-1] = (op[0], prev[1], op[2], prev[3], op[4])
        else:
            coalesced.append(op)
    return coalesced


def _align_section_multi_witness(
    section_idx: int,
    base_siglum: str,
    base_tokens: List[Tuple[str, str]],
    other_witness_tokens: Dict[str, List[Tuple[str, str]]],
    *,
    normalize_orthography: bool = True,
    citation: str = "",
) -> List[Dict[str, Any]]:
    """Project all witness pairwise alignments onto the base token coordinate grid.

    Produces an ordered list of collation loci (both identical spans and variant loci)
    so critical editions and apparatus footnotes reconstruct the full text losslessly.
    """
    n_base = len(base_tokens)
    base_keys = [k for _, k in base_tokens]
    base_rasm_keys = [extract_rasm(raw) or k for raw, k in base_tokens]
    other_sigla = list(other_witness_tokens.keys())

    # Collect per-witness non-equal spans on base coordinates:
    # - insertions at boundary pos `k` (0 <= k <= n_base)
    # - deletions/replacements spanning `[i1, i2)` in base
    insertions_at: Dict[int, Dict[str, str]] = defaultdict(dict)
    edits_by_witness: Dict[str, List[Tuple[int, int, str]]] = {s: [] for s in other_sigla}
    raw_intervals: List[Tuple[int, int]] = []

    for sig in other_sigla:
        w_toks = other_witness_tokens[sig]
        w_keys = [k for _, k in w_toks]
        w_rasm_keys = [extract_rasm(raw) or k for raw, k in w_toks]
        opcodes = _anchor_align_pair(base_rasm_keys, w_rasm_keys)
        refined_ops: List[Tuple[str, int, int, int, int]] = []
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                # Surface tokens may differ in ijam dots (tashif) even when rasm keys match
                for k in range(i2 - i1):
                    bi = i1 + k
                    wj = j1 + k
                    if base_keys[bi] != w_keys[wj]:
                        refined_ops.append(("replace", bi, bi + 1, wj, wj + 1))
            elif tag == "replace" and ((i2 - i1) > 1 or (j2 - j1) > 1):
                refined_ops.extend(
                    _subalign_replace_by_rasm(
                        base_tokens[i1:i2],
                        w_toks[j1:j2],
                        i1,
                        j1,
                    )
                )
            else:
                refined_ops.append((tag, i1, i2, j1, j2))

        for tag, i1, i2, j1, j2 in refined_ops:
            if tag == "equal":
                continue
            wit_text = " ".join(raw for raw, _ in w_toks[j1:j2])
            if tag == "insert":
                insertions_at[i1][sig] = wit_text
            else:
                edits_by_witness[sig].append((i1, i2, wit_text))
                raw_intervals.append((i1, i2))

    # Isolate long saqt deletions (> 5 tokens) when they overlap smaller edits of other witnesses
    long_saqt_events: List[Tuple[int, int, str]] = []
    short_intervals: List[Tuple[int, int]] = []
    all_short_edits = [
        (e_s, e_e)
        for sig in other_sigla
        for e_s, e_e, e_txt in edits_by_witness[sig]
        if e_txt or (e_e - e_s) <= 5
    ]

    for sig in other_sigla:
        kept_edits: List[Tuple[int, int, str]] = []
        for e_s, e_e, e_txt in edits_by_witness[sig]:
            is_long_del = (not e_txt) and ((e_e - e_s) > 5)
            overlaps_other = is_long_del and any(
                o_s < e_e and o_e > e_s and not (o_s == e_s and o_e == e_e)
                for o_s, o_e in all_short_edits
            )
            if overlaps_other:
                long_saqt_events.append((e_s, e_e, sig))
            else:
                kept_edits.append((e_s, e_e, e_txt))
                short_intervals.append((e_s, e_e))
        edits_by_witness[sig] = kept_edits

    # Merge overlapping short base intervals across witnesses into disjoint variant windows
    merged_intervals: List[Tuple[int, int]] = []
    for start, end in sorted(short_intervals):
        if not merged_intervals or start >= merged_intervals[-1][1]:
            merged_intervals.append((start, end))
        else:
            prev_s, prev_e = merged_intervals[-1]
            merged_intervals[-1] = (prev_s, max(prev_e, end))

    # Build a lookup from witness -> map of merged interval -> (reconstructed reading, optional local edit sub-span)
    interval_readings: Dict[Tuple[int, int], Dict[str, str]] = {}
    interval_local_spans: Dict[Tuple[int, int], Dict[str, Tuple[int, int, str]]] = {}
    for iv_s, iv_e in merged_intervals:
        per_wit: Dict[str, str] = {}
        local_spans: Dict[str, Tuple[int, int, str]] = {}
        for sig in other_sigla:
            sig_edits = [e for e in edits_by_witness[sig] if e[0] < iv_e and e[1] > iv_s]
            if not sig_edits:
                per_wit[sig] = " ".join(raw for raw, _ in base_tokens[iv_s:iv_e])
                continue
            if len(sig_edits) == 1 and (sig_edits[0][0] > iv_s or sig_edits[0][1] < iv_e):
                local_spans[sig] = sig_edits[0]
            pieces: List[str] = []
            cursor = iv_s
            for e_s, e_e, e_txt in sorted(sig_edits):
                if cursor < e_s:
                    pieces.extend(raw for raw, _ in base_tokens[cursor:e_s])
                if e_txt:
                    pieces.append(e_txt)
                cursor = max(cursor, e_e)
            if cursor < iv_e:
                pieces.extend(raw for raw, _ in base_tokens[cursor:iv_e])
            per_wit[sig] = " ".join(pieces).strip()
        interval_readings[(iv_s, iv_e)] = per_wit
        interval_local_spans[(iv_s, iv_e)] = local_spans

    long_saqt_by_pos: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    for ls_s, ls_e, ls_sig in long_saqt_events:
        long_saqt_by_pos[ls_s].append((ls_s, ls_e, ls_sig))

    def _covering_long_saqt(tok_start: int, tok_end: int) -> set[str]:
        covered: set[str] = set()
        for ls_s, ls_e, ls_sig in long_saqt_events:
            if ls_s <= tok_start and tok_end <= ls_e:
                covered.add(ls_sig)
        return covered

    def _make_locus(
        tok_start: int,
        tok_end: int,
        base_reading: str,
        wit_readings: Dict[str, str],
        is_variant: bool,
        *,
        local_spans: Optional[Dict[str, Tuple[int, int, str]]] = None,
        render_base_in_text: bool = True,
    ) -> Dict[str, Any]:
        ctx_before = " ".join(raw for raw, _ in base_tokens[max(0, tok_start - 3) : tok_start])
        ctx_after = " ".join(raw for raw, _ in base_tokens[tok_end : min(n_base, tok_end + 3)])
        covered_sigs = _covering_long_saqt(tok_start, tok_end) if render_base_in_text else set()
        readings_all: Dict[str, str] = {base_siglum: base_reading}
        classifications: Dict[str, Dict[str, Any]] = {}
        for sig in other_sigla:
            w_read = wit_readings.get(sig, base_reading)
            readings_all[sig] = w_read
            if sig in covered_sigs:
                classifications[sig] = {
                    "variant_type": "identical",
                    "sub_label": "covered_by_long_saqt",
                    "rasm_base": extract_rasm(base_reading),
                    "rasm_witness": "",
                    "edit_distance": 0,
                }
                continue
            if is_variant:
                if local_spans and sig in local_spans:
                    e_s, e_e, e_txt = local_spans[sig]
                    sub_base = " ".join(raw for raw, _ in base_tokens[e_s:e_e])
                    sub_before = " ".join(raw for raw, _ in base_tokens[max(0, e_s - 3) : e_s])
                    sub_after = " ".join(raw for raw, _ in base_tokens[e_e : min(n_base, e_e + 3)])
                    classifications[sig] = classify_variant(
                        sub_base,
                        e_txt,
                        normalize_orthography=normalize_orthography,
                        context_before=sub_before,
                        context_after=sub_after,
                    )
                else:
                    classifications[sig] = classify_variant(
                        base_reading,
                        w_read,
                        normalize_orthography=normalize_orthography,
                        context_before=ctx_before,
                        context_after=ctx_after,
                    )
            else:
                classifications[sig] = {
                    "variant_type": "identical",
                    "sub_label": "",
                    "rasm_base": extract_rasm(base_reading),
                    "rasm_witness": extract_rasm(w_read),
                    "edit_distance": 0,
                }
        actual_variant = any(c["variant_type"] != "identical" for c in classifications.values())
        return {
            "section_idx": section_idx,
            "citation": citation or f"§{section_idx + 1}",
            "token_start": tok_start,
            "token_end": tok_end,
            "base_siglum": base_siglum,
            "base_reading": base_reading,
            "readings": readings_all,
            "classifications": classifications,
            "is_variant": actual_variant,
            "context_before": ctx_before,
            "context_after": ctx_after,
            "render_base_in_text": render_base_in_text,
        }

    # Walk base coordinates [0..n_base] emitting long saqt markers, insertions, equal spans, and variant windows in order
    loci: List[Dict[str, Any]] = []
    iv_map = {s: e for s, e in merged_intervals}
    pos = 0
    eq_start = 0

    def _flush_equal(up_to: int) -> None:
        nonlocal eq_start
        if eq_start < up_to:
            txt = " ".join(raw for raw, _ in base_tokens[eq_start:up_to])
            loci.append(
                _make_locus(
                    eq_start,
                    up_to,
                    txt,
                    {sig: txt for sig in other_sigla},
                    is_variant=False,
                )
            )
            eq_start = up_to

    while pos < n_base:
        if pos in long_saqt_by_pos:
            _flush_equal(pos)
            by_span: Dict[Tuple[int, int], set[str]] = defaultdict(set)
            for ls_s, ls_e, ls_sig in long_saqt_by_pos[pos]:
                by_span[(ls_s, ls_e)].add(ls_sig)
            for (ls_s, ls_e), saqt_sigs in sorted(by_span.items()):
                span_txt = " ".join(raw for raw, _ in base_tokens[ls_s:ls_e])
                ls_readings = {sig: ("" if sig in saqt_sigs else span_txt) for sig in other_sigla}
                loci.append(
                    _make_locus(
                        ls_s,
                        ls_e,
                        span_txt,
                        ls_readings,
                        is_variant=True,
                        render_base_in_text=False,
                    )
                )
        if pos in insertions_at:
            _flush_equal(pos)
            ins_readings = {sig: insertions_at[pos].get(sig, "") for sig in other_sigla}
            loci.append(_make_locus(pos, pos, "", ins_readings, is_variant=True))
        if pos in iv_map:
            _flush_equal(pos)
            iv_end = iv_map[pos]
            base_txt = " ".join(raw for raw, _ in base_tokens[pos:iv_end])
            loci.append(
                _make_locus(
                    pos,
                    iv_end,
                    base_txt,
                    interval_readings[(pos, iv_end)],
                    is_variant=True,
                    local_spans=interval_local_spans.get((pos, iv_end)),
                )
            )
            pos = iv_end
            eq_start = iv_end
        else:
            pos += 1

    _flush_equal(n_base)
    if n_base in insertions_at:
        ins_readings = {sig: insertions_at[n_base].get(sig, "") for sig in other_sigla}
        loci.append(_make_locus(n_base, n_base, "", ins_readings, is_variant=True))

    return loci


def collate_witnesses(
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
    *,
    normalize_orthography: bool = True,
    paragraph_similarity_threshold: float = DEFAULT_PARAGRAPH_SIM_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Run 2-stage (macro paragraph + micro word) multi-sequence collation across all witnesses."""
    other_sigla = [w["siglum"] for w in witnesses if w["siglum"] != base_siglum]
    aligned_slots = align_paragraphs_macro(
        witnesses,
        base_siglum,
        similarity_threshold=paragraph_similarity_threshold,
    )

    all_loci: List[Dict[str, Any]] = []
    locus_counter = 1

    for sec_idx, slot in enumerate(aligned_slots):
        citation = slot["citation"]
        margin_pages = slot.get("margin_pages", [])
        base_text = slot["base_text"]

        if slot.get("is_paragraph_ziyadah"):
            readings_all: Dict[str, str] = {base_siglum: ""}
            classifications: Dict[str, Dict[str, Any]] = {}
            for sig in other_sigla:
                w_txt = slot["witness_texts"].get(sig) or ""
                readings_all[sig] = w_txt
                classifications[sig] = classify_variant(
                    "",
                    w_txt,
                    normalize_orthography=normalize_orthography,
                )
            loc = {
                "section_idx": sec_idx,
                "citation": citation,
                "margin_pages": margin_pages,
                "token_start": 0,
                "token_end": 0,
                "base_siglum": base_siglum,
                "base_reading": "",
                "readings": readings_all,
                "classifications": classifications,
                "is_variant": any(c["variant_type"] != "identical" for c in classifications.values()),
                "context_before": "",
                "context_after": "",
                "render_base_in_text": True,
                "locus_id": f"L{locus_counter:05d}",
            }
            loc["apparatus_note"] = format_apparatus_note(loc) if loc["is_variant"] else ""
            locus_counter += 1
            all_loci.append(loc)
            continue

        base_toks = tokenize_arabic_section(base_text, normalize_orthography=normalize_orthography)
        present_sigla = [sig for sig in other_sigla if slot["witness_texts"].get(sig) is not None]
        saqt_para_sigla = [sig for sig in other_sigla if slot["witness_texts"].get(sig) is None]

        if saqt_para_sigla:
            para_readings: Dict[str, str] = {base_siglum: base_text}
            para_cls: Dict[str, Dict[str, Any]] = {}
            rasm_base_full = extract_rasm(base_text)
            for sig in other_sigla:
                if sig in saqt_para_sigla:
                    para_readings[sig] = ""
                    para_cls[sig] = {
                        "variant_type": "saqt",
                        "sub_label": "paragraph_saqt",
                        "rasm_base": rasm_base_full,
                        "rasm_witness": "",
                        "edit_distance": len(rasm_base_full),
                    }
                else:
                    para_readings[sig] = base_text
                    para_cls[sig] = {
                        "variant_type": "identical",
                        "sub_label": "",
                        "rasm_base": rasm_base_full,
                        "rasm_witness": rasm_base_full,
                        "edit_distance": 0,
                    }
            para_loc = {
                "section_idx": sec_idx,
                "citation": citation,
                "margin_pages": margin_pages,
                "token_start": 0,
                "token_end": len(base_toks),
                "base_siglum": base_siglum,
                "base_reading": base_text,
                "readings": para_readings,
                "classifications": para_cls,
                "is_variant": True,
                "is_paragraph_saqt": True,
                "context_before": "",
                "context_after": "",
                "render_base_in_text": (len(present_sigla) == 0),
                "locus_id": f"L{locus_counter:05d}",
            }
            para_loc["apparatus_note"] = format_apparatus_note(para_loc)
            locus_counter += 1
            all_loci.append(para_loc)

            if not present_sigla:
                continue

        other_toks: Dict[str, List[Tuple[str, str]]] = {
            sig: tokenize_arabic_section(
                slot["witness_texts"][sig] or "",
                normalize_orthography=normalize_orthography,
            )
            for sig in present_sigla
        }

        sec_loci = _align_section_multi_witness(
            sec_idx,
            base_siglum,
            base_toks,
            other_toks,
            normalize_orthography=normalize_orthography,
            citation=citation,
        )
        for loc in sec_loci:
            loc["margin_pages"] = margin_pages
            for sig in saqt_para_sigla:
                loc["readings"][sig] = ""
                loc["classifications"][sig] = {
                    "variant_type": "identical",
                    "sub_label": "covered_by_paragraph_saqt",
                    "rasm_base": extract_rasm(loc["base_reading"]),
                    "rasm_witness": "",
                    "edit_distance": 0,
                }
            loc["is_variant"] = any(c["variant_type"] != "identical" for c in loc["classifications"].values())
            loc["locus_id"] = f"L{locus_counter:05d}"
            loc["apparatus_note"] = format_apparatus_note(loc) if loc["is_variant"] else ""
            locus_counter += 1
            all_loci.append(loc)

    return all_loci


# ---------------------------------------------------------------------------
# Apparatus Criticus (Ḥāshiyat al-Taḥqīq) Formatter & Exporters
# ---------------------------------------------------------------------------


def _clean_apparatus_lemma(text: str) -> str:
    """Strip inline markup and edge Arabic/Latin punctuation/brackets from word tokens for apparatus lemmas."""
    if not text:
        return ""
    no_markup = _strip_inline_markup_for_alignment(text)
    cleaned_tokens: List[str] = []
    for raw_tok in _WHITESPACE_RE.split(no_markup.strip()):
        tok = _APPARATUS_TRAILING_FOOTNOTE_RE.sub("", raw_tok)
        tok = _APPARATUS_LEMMA_PUNCT_EDGE_RE.sub("", tok)
        if tok:
            cleaned_tokens.append(tok)
    return " ".join(cleaned_tokens)


def format_apparatus_note(locus: Dict[str, Any]) -> str:
    """Format a standard Arabic critical apparatus note (ḥāshiyat al-taḥqīq) with lemma.

    Examples:
    - `في (ب): «مفرح» بدل «مفرج» [تصحيف].`
    - `في (ب): «بنت» بدل «نبت» [تصحيف]، وفي (ج): «ثبت» بدل «نبت» [تصحيف].`
    - `في (د) سقط [انتقال نظر].`
    - `في (ب) سقط فقرة كاملة.`
    - `زاد في (ب): «رحمه الله».`
    """
    base_sig = locus["base_siglum"]
    base_lemma = _clean_apparatus_lemma(str(locus.get("base_reading") or ""))
    classifications: Dict[str, Dict[str, Any]] = locus["classifications"]
    readings: Dict[str, str] = locus["readings"]

    groups: List[Tuple[str, str, str, List[str]]] = []
    group_map: Dict[Tuple[str, str, str], List[str]] = {}
    for sig, cls in classifications.items():
        if sig == base_sig:
            continue
        vtype = cls["variant_type"]
        if vtype == "identical":
            continue
        sub = cls.get("sub_label", "")
        raw_read = _clean_apparatus_lemma(str(readings.get(sig, "")))
        key = (vtype, sub, raw_read)
        if key not in group_map:
            group_map[key] = []
            groups.append((vtype, sub, raw_read, group_map[key]))
        group_map[key].append(sig)

    parts: List[str] = []
    for idx, (vtype, sub, raw_read, sig_list) in enumerate(groups):
        sig_str = "، ".join(f"({s})" for s in sig_list)
        prefix = "وفي" if idx > 0 else "في"
        if vtype == "saqt":
            if sub == "paragraph_saqt":
                parts.append(f"{prefix} {sig_str} سقط فقرة كاملة")
            else:
                tag = " [انتقال نظر]" if sub == "homoeoteleuton" else ""
                parts.append(f"{prefix} {sig_str} سقط{tag}")
        elif vtype == "ziyadah":
            if not raw_read:
                continue
            z_prefix = "وزاد في" if idx > 0 else "زاد في"
            parts.append(f"{z_prefix} {sig_str}: «{raw_read}»")
        else:
            ar_tag = VARIANT_ARABIC_LABELS.get(vtype, "")
            tag_str = f" [{ar_tag}]" if ar_tag else ""
            if base_lemma:
                parts.append(f"{prefix} {sig_str}: «{raw_read}» بدل «{base_lemma}»{tag_str}")
            else:
                parts.append(f"{prefix} {sig_str}: «{raw_read}»{tag_str}")

    joined = "، ".join(parts)
    return f"{joined}." if joined and not joined.endswith(".") else joined


def _escape_typst(text: str) -> str:
    out = text.replace("\\", r"\\").replace("//", r"\/\/")
    for ch in ("#", "$", "@", "<", ">", "*", "_", "`", "[", "]"):
        out = out.replace(ch, f"\\{ch}")
    return out


def _format_text_for_typst(text: str) -> str:
    """Convert <br>/<sup> to Typst syntax and wrap Latin/URLs with `#text(dir: ltr)[...]`."""
    if not text:
        return ""
    tokens: List[str] = []
    # Split on <br>, <sup>...</sup>, and Latin/URL spans
    pattern = re.compile(
        r"(<br\s*/?>|<sup\b[^>]*>.*?</sup>|https?://[^\s\])<>]+|www\.[^\s\])<>]+|[A-Za-z][A-Za-z0-9_./:@?&=%+-]*(?:\s+[A-Za-z0-9_./:@?&=%+-]+)*)",
        re.IGNORECASE | re.DOTALL,
    )
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            tokens.append(_escape_typst(text[pos : m.start()]))
        tok = m.group(0)
        low = tok.lower()
        if low.startswith("<br"):
            tokens.append("#linebreak()")
        elif low.startswith("<sup"):
            inner_m = _HTML_SUP_RE.match(tok)
            inner = inner_m.group(1).strip() if inner_m else ""
            tokens.append(f"#super[{_escape_typst(inner)}]")
        else:
            tokens.append(f"#text(dir: ltr)[{_escape_typst(tok)}]")
        pos = m.end()
    if pos < len(text):
        tokens.append(_escape_typst(text[pos:]))
    return "".join(tokens)


def _format_text_for_markdown(text: str) -> str:
    if not text:
        return ""
    out = _HTML_BR_RE.sub("  \n", text)
    out = _HTML_SUP_RE.sub(r"^\1", out)
    return out


def _format_text_for_latex(text: str) -> str:
    if not text:
        return ""
    parts: List[str] = []
    pattern = re.compile(r"(<br\s*/?>|<sup\b[^>]*>.*?</sup>)", re.IGNORECASE | re.DOTALL)
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            parts.append(_escape_latex(text[pos : m.start()]))
        tok = m.group(0)
        if tok.lower().startswith("<br"):
            parts.append(r"\\ ")
        else:
            inner_m = _HTML_SUP_RE.match(tok)
            inner = inner_m.group(1).strip() if inner_m else ""
            parts.append(rf"\textsuperscript{{{_escape_latex(inner)}}}")
        pos = m.end()
    if pos < len(text):
        parts.append(_escape_latex(text[pos:]))
    return "".join(parts)


def _escape_latex(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def render_critical_edition_markdown(
    loci: List[Dict[str, Any]],
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
) -> str:
    """Render critical edition with Markdown footnotes (`[^n]`) and ḥāshiyat al-taḥqīq."""
    by_sec: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for loc in loci:
        by_sec[loc["section_idx"]].append(loc)

    lines: List[str] = [
        "# النشرة المحققة (Critical Edition — حاشية التحقيق)",
        "",
        "## رموز النسخ (Witness Sigla)",
        "",
        "| الرمز | اسم الملف | الدور | عدد الكلمات |",
        "| :---: | :--- | :---: | :---: |",
    ]
    for w in witnesses:
        role = "الأم (Base)" if w["siglum"] == base_siglum else "نسخة مقابلة"
        lines.append(f"| ({w['siglum']}) | `{w['filename']}` | {role} | {w['word_count']} |")
    lines.extend(["", "## المتن المحقق", ""])

    footnotes: List[str] = []
    fn_idx = 1

    for sec_idx in sorted(by_sec.keys()):
        sec_loci = by_sec[sec_idx]
        citation = sec_loci[0].get("citation", f"§{sec_idx + 1}") if sec_loci else f"§{sec_idx + 1}"
        margin_pages = sec_loci[0].get("margin_pages", []) if sec_loci else []
        chunks: List[str] = []
        for loc in sec_loci:
            base_txt = loc["base_reading"] if loc.get("render_base_in_text", True) else ""
            if loc["is_variant"] and loc.get("apparatus_note"):
                marker = f"[^{fn_idx}]"
                if base_txt:
                    chunks.append(f"{_format_text_for_markdown(base_txt)}{marker}")
                else:
                    chunks.append(marker)
                note_clean = loc["apparatus_note"].rstrip(".")
                footnotes.append(f"{marker}: ({citation}) {note_clean}.")
                fn_idx += 1
            elif base_txt:
                chunks.append(_format_text_for_markdown(base_txt))
        para = " ".join(chunks).strip()
        if para:
            hdr = f"### {citation}" + (f" ({', '.join(margin_pages)})" if margin_pages else "")
            lines.append(hdr)
            lines.append("")
            lines.append(para)
            lines.append("")

    if footnotes:
        lines.extend(["---", "", "## حاشية التحقيق", ""])
        lines.extend(footnotes)
        lines.append("")

    return "\n".join(lines)


def render_critical_edition_typst(
    loci: List[Dict[str, Any]],
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
) -> str:
    """Render publication-grade RTL Typst critical edition ready for `publish_document`."""
    by_sec: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for loc in loci:
        by_sec[loc["section_idx"]].append(loc)

    out: List[str] = [
        '#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")',
        '#set text(font: "Amiri", dir: rtl, lang: "ar", size: 12pt)',
        "#set par(justify: true, leading: 0.85em)",
        "#set heading(numbering: none)",
        '#set footnote.entry(separator: line(length: 35%, stroke: 0.5pt))',
        "",
        '#align(center)[#text(size: 18pt, weight: "bold")[النشرة المحققة — حاشية التحقيق]]',
        "#v(0.6em)",
        "= رموز النسخ",
        "",
    ]

    for w in witnesses:
        role = "الأم" if w["siglum"] == base_siglum else "نسخة مقابلة"
        out.append(
            f"- *({_escape_typst(w['siglum'])})*: #text(dir: ltr)[{_escape_typst(w['filename'])}] ({_escape_typst(role)}، {w['word_count']} كلمة)"
        )

    out.extend(["", "= المتن المحقق", ""])

    for sec_idx in sorted(by_sec.keys()):
        sec_loci = by_sec[sec_idx]
        citation = sec_loci[0].get("citation", f"§{sec_idx + 1}") if sec_loci else f"§{sec_idx + 1}"
        margin_pages = sec_loci[0].get("margin_pages", []) if sec_loci else []
        chunks: List[str] = []
        if margin_pages:
            chunks.append(f"#text(dir: ltr, size: 9pt, fill: luma(110))[[{_escape_typst(', '.join(margin_pages))}]]")
        for loc in sec_loci:
            base_txt = loc["base_reading"] if loc.get("render_base_in_text", True) else ""
            if loc["is_variant"] and loc.get("apparatus_note"):
                fn_note = _format_text_for_typst(loc["apparatus_note"])
                if base_txt:
                    chunks.append(f"{_format_text_for_typst(base_txt)}#footnote[{fn_note}]")
                else:
                    chunks.append(f"#footnote[{fn_note}]")
            elif base_txt:
                chunks.append(_format_text_for_typst(base_txt))
        para = " ".join(chunks).strip()
        if para:
            out.append(f"== {_format_text_for_typst(citation)}")
            out.append(para)
            out.append("")

    return "\n".join(out)


def render_critical_edition_xelatex(
    loci: List[Dict[str, Any]],
    witnesses: List[Dict[str, Any]],
    base_siglum: str,
) -> str:
    """Render XeLaTeX RTL critical edition with `\\footnote{...}` apparatus."""
    by_sec: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for loc in loci:
        by_sec[loc["section_idx"]].append(loc)

    out: List[str] = [
        r"\documentclass[12pt,a4paper]{article}",
        r"\usepackage{fontspec}",
        r"\usepackage{polyglossia}",
        r"\setmainlanguage{arabic}",
        r"\newfontfamily\arabicfont[Script=Arabic]{Amiri}",
        r"\usepackage[margin=2.2cm]{geometry}",
        r"\title{النشرة المحققة — حاشية التحقيق}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\section*{رموز النسخ}",
        r"\begin{itemize}",
    ]
    for w in witnesses:
        role = "الأم" if w["siglum"] == base_siglum else "نسخة مقابلة"
        out.append(
            rf"\item \textbf{{({_escape_latex(w['siglum'])})}}: \texttt{{{_escape_latex(w['filename'])}}} ({role})"
        )
    out.extend([r"\end{itemize}", r"\section*{المتن المحقق}"])

    for sec_idx in sorted(by_sec.keys()):
        sec_loci = by_sec[sec_idx]
        citation = sec_loci[0].get("citation", f"§{sec_idx + 1}") if sec_loci else f"§{sec_idx + 1}"
        chunks: List[str] = []
        for loc in sec_loci:
            base_txt = loc["base_reading"] if loc.get("render_base_in_text", True) else ""
            if loc["is_variant"] and loc.get("apparatus_note"):
                fn_note = _format_text_for_latex(loc["apparatus_note"])
                if base_txt:
                    chunks.append(rf"{_format_text_for_latex(base_txt)}\footnote{{{fn_note}}}")
                else:
                    chunks.append(rf"\footnote{{{fn_note}}}")
            elif base_txt:
                chunks.append(_format_text_for_latex(base_txt))
        para = " ".join(chunks).strip()
        if para:
            out.append(rf"\subsection*{{{_escape_latex(citation)}}}")
            out.append(para)
            out.append("")

    out.append(r"\end{document}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Stemma Codicum Reconstruction (Weighted Parsimony / Jaccard + NJ / UPGMA)
# ---------------------------------------------------------------------------


def _locus_weight(cls_info: Dict[str, Any]) -> float:
    vtype = cls_info.get("variant_type", "identical")
    if vtype == "identical":
        return 0.0
    sub = cls_info.get("sub_label", "")
    key = f"{vtype}:{sub}" if sub else vtype
    return VARIANT_WEIGHTS.get(key, VARIANT_WEIGHTS.get(vtype, 1.0))


def compute_stemma_distance_matrix(
    loci: List[Dict[str, Any]],
    sigla: Sequence[str],
    *,
    normalize_orthography: bool = True,
) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    """Build full-loci pairwise Hamming/agreement distance matrix and Lachmannian shared innovations.

    Computes `d(w1, w2) = diff_count / N_loci` across all comparable collated loci
    (excluding loci covered by paragraph/long saqt or ignored metadata), and counts
    `shared_innovations(w1, w2)` where `w1 == w2` and both differ from the base witness.
    """
    n = len(sigla)
    dist = np.zeros((n, n), dtype=float)
    shared_innovations: Dict[str, Dict[str, int]] = {s: {t: 0 for t in sigla} for s in sigla}

    if not loci or n < 2:
        return dist, shared_innovations

    _skip_sublabels = ("covered_by_paragraph_saqt", "covered_by_long_saqt", "ignored_metadata")

    for i in range(n):
        for j in range(i + 1, n):
            si, sj = sigla[i], sigla[j]
            comparable = 0
            diff_count = 0
            for loc in loci:
                cls_map = loc["classifications"]
                ci = cls_map.get(si, {})
                cj = cls_map.get(sj, {})
                if ci.get("sub_label") in _skip_sublabels or cj.get("sub_label") in _skip_sublabels:
                    continue

                span_len = max(1, int(loc.get("token_end", 0) or 0) - int(loc.get("token_start", 0) or 0))
                comparable += span_len
                ri = normalize_token_for_alignment(
                    loc["readings"].get(si, ""),
                    normalize_orthography=normalize_orthography,
                )
                rj = normalize_token_for_alignment(
                    loc["readings"].get(sj, ""),
                    normalize_orthography=normalize_orthography,
                )
                if ri != rj:
                    diff_count += span_len
                else:
                    base_sig = loc["base_siglum"]
                    if si != base_sig and sj != base_sig:
                        rb = normalize_token_for_alignment(
                            loc["readings"].get(base_sig, ""),
                            normalize_orthography=normalize_orthography,
                        )
                        if ri != rb:
                            shared_innovations[si][sj] += 1
                            shared_innovations[sj][si] += 1

            d_ij = (diff_count / comparable) if comparable > 0 else 0.0
            dist[i, j] = dist[j, i] = round(float(d_ij), 6)

    return dist, shared_innovations


def _build_upgma_tree(
    dist_matrix: np.ndarray,
    sigla: Sequence[str],
) -> Tuple[str, List[Dict[str, Any]], List[Tuple[str, str, float]]]:
    """Deterministic UPGMA hierarchical clustering returning (newick, nodes, edges)."""
    n = len(sigla)
    if n == 0:
        return ";", [], []
    if n == 1:
        s = sigla[0]
        return f"{s}:0.0000;", [{"id": s, "siglum": s, "is_internal": False}], []

    clusters: Dict[str, List[int]] = {sigla[i]: [i] for i in range(n)}
    heights: Dict[str, float] = {sigla[i]: 0.0 for i in range(n)}
    newick_repr: Dict[str, str] = {sigla[i]: sigla[i] for i in range(n)}
    nodes: List[Dict[str, Any]] = [
        {"id": sigla[i], "siglum": sigla[i], "is_internal": False} for i in range(n)
    ]
    edges: List[Tuple[str, str, float]] = []

    internal_idx = 1
    while len(clusters) > 1:
        keys = list(clusters.keys())
        best_pair = (keys[0], keys[1])
        best_d = float("inf")
        for a_i in range(len(keys)):
            for b_i in range(a_i + 1, len(keys)):
                ka, kb = keys[a_i], keys[b_i]
                idxs_a, idxs_b = clusters[ka], clusters[kb]
                d_val = float(np.mean([dist_matrix[ia, ib] for ia in idxs_a for ib in idxs_b]))
                if d_val < best_d:
                    best_d = d_val
                    best_pair = (ka, kb)

        ka, kb = best_pair
        new_h = max(best_d / 2.0, heights[ka], heights[kb])
        len_a = max(0.001, round(new_h - heights[ka], 4))
        len_b = max(0.001, round(new_h - heights[kb], 4))
        node_id = f"hyparchetype_{internal_idx}" if len(clusters) > 2 else "archetype"
        internal_idx += 1

        nodes.append({"id": node_id, "siglum": node_id, "is_internal": True})
        edges.append((node_id, ka, len_a))
        edges.append((node_id, kb, len_b))

        newick_repr[node_id] = f"({newick_repr[ka]}:{len_a:.4f},{newick_repr[kb]}:{len_b:.4f})"
        clusters[node_id] = clusters.pop(ka) + clusters.pop(kb)
        heights[node_id] = new_h

    root_id = next(iter(clusters.keys()))
    return f"{newick_repr[root_id]};", nodes, edges


def _build_neighbor_joining_tree(
    dist_matrix: np.ndarray,
    sigla: Sequence[str],
) -> Tuple[str, List[Dict[str, Any]], List[Tuple[str, str, float]]]:
    """Exact Saitou-Nei Neighbor-Joining for N >= 3 (falls back to UPGMA for N <= 2)."""
    n = len(sigla)
    if n <= 2:
        return _build_upgma_tree(dist_matrix, sigla)

    active: List[str] = list(sigla)
    d_map: Dict[Tuple[str, str], float] = {}
    for i in range(n):
        for j in range(n):
            d_map[(sigla[i], sigla[j])] = float(dist_matrix[i, j])

    nodes: List[Dict[str, Any]] = [
        {"id": s, "siglum": s, "is_internal": False} for s in sigla
    ]
    edges: List[Tuple[str, str, float]] = []
    newick_repr: Dict[str, str] = {s: s for s in sigla}
    internal_idx = 1

    while len(active) > 2:
        m = len(active)
        r_sum = {u: sum(d_map[(u, v)] for v in active if v != u) for u in active}
        best_q = float("inf")
        best_d_tie = float("inf")
        best_pair = (active[0], active[1])
        for i in range(m):
            for j in range(i + 1, m):
                u, v = active[i], active[j]
                d_uv_cand = d_map[(u, v)]
                q_uv = (m - 2) * d_uv_cand - r_sum[u] - r_sum[v]
                if (q_uv < best_q - 1e-12) or (abs(q_uv - best_q) <= 1e-12 and d_uv_cand < best_d_tie):
                    best_q = q_uv
                    best_d_tie = d_uv_cand
                    best_pair = (u, v)

        u, v = best_pair
        d_uv = d_map[(u, v)]
        len_u = 0.5 * d_uv + (r_sum[u] - r_sum[v]) / (2.0 * (m - 2))
        len_v = d_uv - len_u
        len_u = max(0.001, round(float(len_u), 4))
        len_v = max(0.001, round(float(len_v), 4))

        new_node = f"hyparchetype_{internal_idx}"
        internal_idx += 1
        nodes.append({"id": new_node, "siglum": new_node, "is_internal": True})
        edges.append((new_node, u, len_u))
        edges.append((new_node, v, len_v))
        newick_repr[new_node] = f"({newick_repr[u]}:{len_u:.4f},{newick_repr[v]}:{len_v:.4f})"

        remaining = [w for w in active if w not in (u, v)]
        d_map[(new_node, new_node)] = 0.0
        for w in remaining:
            d_nw = max(0.0, 0.5 * (d_map[(u, w)] + d_map[(v, w)] - d_uv))
            d_map[(new_node, w)] = d_nw
            d_map[(w, new_node)] = d_nw
        active = remaining + [new_node]

    # Join final 2 nodes under an explicit archetype root
    u, v = active[0], active[1]
    d_uv = max(0.002, d_map[(u, v)])
    half = max(0.001, round(d_uv / 2.0, 4))
    root_id = "archetype"
    nodes.append({"id": root_id, "siglum": root_id, "is_internal": True})
    edges.append((root_id, u, half))
    edges.append((root_id, v, half))
    newick = f"({newick_repr[u]}:{half:.4f},{newick_repr[v]}:{half:.4f});"
    return newick, nodes, edges


def write_stemma_graphml(
    path: Path,
    nodes: List[Dict[str, Any]],
    edges: List[Tuple[str, str, float]],
    base_siglum: str,
) -> None:
    """Write stemma codicum as GraphML (uses networkx when available, else stdlib XML)."""
    try:
        import networkx as nx  # type: ignore

        g = nx.DiGraph()
        for nd in nodes:
            g.add_node(
                nd["id"],
                siglum=str(nd["siglum"]),
                is_internal=bool(nd["is_internal"]),
                is_base=bool(nd["siglum"] == base_siglum),
            )
        for src, dst, weight in edges:
            g.add_edge(src, dst, weight=float(weight))
        nx.write_graphml(g, str(path))
        return
    except Exception:
        pass

    # Deterministic stdlib GraphML fallback
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")
    for k_id, k_for, k_name, k_type in (
        ("d0", "node", "siglum", "string"),
        ("d1", "node", "is_internal", "boolean"),
        ("d2", "node", "is_base", "boolean"),
        ("d3", "edge", "weight", "double"),
    ):
        ET.SubElement(
            root,
            f"{{{ns}}}key",
            {"id": k_id, "for": k_for, "attr.name": k_name, "attr.type": k_type},
        )
    graph_el = ET.SubElement(root, f"{{{ns}}}graph", {"id": "stemma_codicum", "edgedefault": "directed"})
    for nd in nodes:
        n_el = ET.SubElement(graph_el, f"{{{ns}}}node", {"id": str(nd["id"])})
        d0 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d0"})
        d0.text = str(nd["siglum"])
        d1 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d1"})
        d1.text = "true" if nd["is_internal"] else "false"
        d2 = ET.SubElement(n_el, f"{{{ns}}}data", {"key": "d2"})
        d2.text = "true" if nd["siglum"] == base_siglum else "false"
    for idx, (src, dst, weight) in enumerate(edges, start=1):
        e_el = ET.SubElement(
            graph_el,
            f"{{{ns}}}edge",
            {"id": f"e{idx}", "source": str(src), "target": str(dst)},
        )
        d3 = ET.SubElement(e_el, f"{{{ns}}}data", {"key": "d3"})
        d3.text = f"{float(weight):.4f}"

    tree = ET.ElementTree(root)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
# Optional vLLM OCR Cleanup (/tmp/venv_vllm)
# ---------------------------------------------------------------------------


def _run_optional_llm_ocr_cleanup(
    ctx: Any,
    witnesses: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Optionally clean noisy OCR sections via isolated /tmp/venv_vllm worker on L4/A100."""
    pages: List[Dict[str, Any]] = []
    for w in witnesses:
        for sec_idx, sec_txt in enumerate(w["sections"]):
            pages.append(
                {
                    "page_id": f"{w['siglum']}::{sec_idx}",
                    "text": sec_txt,
                }
            )
    if not pages:
        return {"enabled": True, "applied": False, "reason": "no_sections"}

    try:
        constraints_path = resolve_constraints_path("vllm.txt")
        venv_python = ensure_vllm_venv(
            constraints_path=constraints_path,
            drive_io=getattr(ctx, "drive_io", None) if getattr(ctx, "cache_hf_to_drive", True) else None,
        )
        worker_script = resolve_worker_script_path("vllm_batch_worker.py")
    except Exception as exc:
        return {"enabled": True, "applied": False, "reason": f"vllm_unavailable: {exc}"}

    out_dir = Path(ctx.output_dir)
    pages_path = out_dir / "_tahqiq_ocr_pages.json"
    raw_jsonl = out_dir / "_tahqiq_ocr_cleaned.jsonl"
    pages_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    model_id = str((ctx.params or {}).get("model_id") or "Qwen/Qwen3-14B-AWQ")
    worker_cfg = {
        "pages_path": str(pages_path),
        "output_jsonl": str(raw_jsonl),
        "checkpoint_state_path": str(out_dir / "_tahqiq_ocr_ckpt.json"),
        "model_id": model_id,
        "json_schema": OCR_CLEANUP_JSON_SCHEMA,
        "system_prompt": OCR_CLEANUP_SYSTEM_PROMPT,
        "user_prompt_template": OCR_CLEANUP_USER_TEMPLATE,
        "checkpoint_every": 25,
        "temperature": 0.0,
        "max_tokens": 1024,
        "max_retries": 1,
        "enable_thinking": False,
        "reject_language_leak": True,
        "hf_home": str(Path(ctx.cache_dir) / "hf_vllm"),
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix="_tahqiq_vllm.json", encoding="utf-8", delete=False) as tf:
        json.dump(worker_cfg, tf, ensure_ascii=False, indent=2)
        cfg_path = Path(tf.name)

    env = dict(os.environ)
    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    hf_home = Path(worker_cfg["hf_home"])
    hub_dir = hf_home / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_CACHE"] = str(hub_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    env.pop("TRANSFORMERS_CACHE", None)

    import signal

    proc: Optional[subprocess.Popen[str]] = None
    try:
        proc = subprocess.Popen(
            [str(venv_python), str(worker_script), str(cfg_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name == "posix"),
        )
        try:
            proc.communicate(timeout=3600)
        except subprocess.TimeoutExpired:
            if os.name == "posix" and hasattr(os, "killpg"):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
            else:
                proc.terminate()
            return {
                "enabled": True,
                "applied": False,
                "model_id": model_id,
                "reason": "worker_timeout",
            }
        if proc.returncode != 0 or not raw_jsonl.exists():
            return {
                "enabled": True,
                "applied": False,
                "model_id": model_id,
                "reason": f"worker_exit_{proc.returncode}",
            }

        cleaned_map: Dict[str, str] = {}
        total_corrections = 0
        for line in raw_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = rec.get("page_id")
            parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else rec
            cleaned_txt = parsed.get("cleaned_text") if isinstance(parsed, dict) else None
            if isinstance(pid, str) and isinstance(cleaned_txt, str) and cleaned_txt.strip():
                cleaned_map[pid] = cleaned_txt.strip()
                total_corrections += int(parsed.get("corrections_count") or 0)

        updated_sections = 0
        for w in witnesses:
            for sec_idx in range(len(w["sections"])):
                key = f"{w['siglum']}::{sec_idx}"
                if key in cleaned_map:
                    w["sections"][sec_idx] = cleaned_map[key]
                    updated_sections += 1

        return {
            "enabled": True,
            "applied": True,
            "model_id": model_id,
            "sections_cleaned": updated_sections,
            "corrections_count": total_corrections,
        }
    except Exception as exc:
        return {"enabled": True, "applied": False, "model_id": model_id, "reason": str(exc)}
    finally:
        if proc is not None and os.name == "posix" and hasattr(os, "killpg"):
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
        elif proc is not None and hasattr(proc, "poll") and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        cfg_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Parquet Writer & RTL-Safe Stemma Visualization (<= 256 KB)
# ---------------------------------------------------------------------------


def _write_parquet(rows: List[Dict[str, Any]], fallback_row: Dict[str, Any], path: Path) -> bool:
    data = rows if rows else [fallback_row]
    try:
        import polars as pl  # type: ignore

        pl.DataFrame(data).write_parquet(str(path))
        return True
    except Exception:
        pass
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        pq.write_table(pa.Table.from_pylist(data), str(path))
        return True
    except Exception:
        # JSONL fallback bytes if neither polars nor pyarrow is installed in minimal test env
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n",
            encoding="utf-8",
        )
        return False


def _truncate_summary_line(line: str, max_chars: int = MAX_SUMMARY_SAMPLE_CHARS) -> str:
    """Truncate a summary line to <= max_chars characters without cutting mid-word when possible."""
    if len(line) <= max_chars:
        return line
    if max_chars <= 3:
        return line[:max_chars]
    cut_limit = max_chars - 3
    prefix = line[:cut_limit]
    last_space = prefix.rfind(" ")
    if last_space > cut_limit // 2:
        prefix = prefix[:last_space]
    return prefix.rstrip(" ،؛:,.") + "..."


def _render_stemma_chart(
    nodes: List[Dict[str, Any]],
    edges: List[Tuple[str, str, float]],
    base_siglum: str,
    variant_counts_by_witness: Dict[str, Dict[str, int]],
    output_dir: Path,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Render 2-panel RTL-safe Stemma Codicum tree + variant distribution chart (<= 256 KB)."""
    chart_path = output_dir / "preview_chart.png"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        configure_arabic_matplotlib(cache_dir=cache_dir)

        fig, (ax_tree, ax_bar) = plt.subplots(1, 2, figsize=(13.0, 5.5), dpi=200)
        fig.patch.set_facecolor("#FAF8F5")

        # Left panel: Stemma Codicum phylogram layout (top-down rooted tree)
        children: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        all_dst = {dst for _, dst, _ in edges}
        all_ids = [nd["id"] for nd in nodes]
        roots = [nid for nid in all_ids if nid not in all_dst]
        root = roots[0] if roots else (all_ids[0] if all_ids else "archetype")
        for src, dst, w in edges:
            children[src].append((dst, w))

        # Assign x-coordinates to leaves, then center internal nodes with minimum vertical level spacing
        leaf_order: List[str] = []
        depth_y: Dict[str, float] = {}
        max_raw_w = max((w for _, _, w in edges), default=0.1)
        min_v_step = max(max_raw_w * 0.28, 0.10)

        def _dfs_layout(u: str, cur_d: float) -> None:
            depth_y[u] = cur_d
            if not children.get(u):
                leaf_order.append(u)
                return
            for v, w in children[u]:
                _dfs_layout(v, cur_d + max(w, min_v_step))

        _dfs_layout(root, 0.0)
        pos_x: Dict[str, float] = {leaf: float(i) for i, leaf in enumerate(leaf_order)}

        def _compute_x(u: str) -> float:
            if u in pos_x:
                return pos_x[u]
            xs = [_compute_x(v) for v, _ in children[u]]
            pos_x[u] = float(np.mean(xs)) if xs else 0.0
            return pos_x[u]

        _compute_x(root)
        max_d = max(depth_y.values()) if depth_y else 1.0
        pos_y = {u: max_d - d for u, d in depth_y.items()}

        ax_tree.set_facecolor("#FAF8F5")
        for src, dst, w in edges:
            x1, y1 = pos_x[src], pos_y[src]
            x2, y2 = pos_x[dst], pos_y[dst]
            # Orthogonal cladogram elbow
            ax_tree.plot([x1, x2], [y1, y1], color="#4A5568", lw=1.6)
            ax_tree.plot([x2, x2], [y1, y2], color="#4A5568", lw=1.6)
            if abs(y1 - y2) >= max_d * 0.09:
                ax_tree.text(
                    x2 + 0.06,
                    (y1 + y2) / 2.0,
                    ar(f"{w:.2f}"),
                    fontsize=8.5,
                    color="#718096",
                    ha="left",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.08", "facecolor": "#FAF8F5", "edgecolor": "none", "alpha": 0.85},
                )

        node_map = {nd["id"]: nd for nd in nodes}
        for nid, nd in node_map.items():
            x, y = pos_x.get(nid, 0.0), pos_y.get(nid, 0.0)
            if nd["is_internal"]:
                ax_tree.scatter([x], [y], s=55, color="#CBD5E0", edgecolors="#2D3748", zorder=4)
                lbl = ar("الأصل" if nid == "archetype" else nid.replace("hyparchetype_", "H"))
                if nid == "archetype":
                    ax_tree.text(
                        x,
                        y + max_d * 0.06,
                        lbl,
                        fontsize=10,
                        fontweight="bold",
                        ha="center",
                        va="bottom",
                        color="#2D3748",
                        zorder=6,
                    )
                else:
                    # Offset hyparchetype labels (H1, H2, ...) away from the incoming vertical branch
                    ax_tree.text(
                        x - 0.10,
                        y + max_d * 0.03,
                        lbl,
                        fontsize=9.5,
                        fontweight="bold",
                        ha="right",
                        va="bottom",
                        color="#2D3748",
                        zorder=6,
                        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FAF8F5", "edgecolor": "#CBD5E0", "alpha": 0.92},
                    )
            else:
                is_base = nd["siglum"] == base_siglum
                color = "#2B6CB0" if is_base else "#2F855A"
                ax_tree.scatter([x], [y], s=140, color=color, edgecolors="#1A202C", zorder=5)
                sig_lbl = ar(f"({nd['siglum']})" + (" [الأم]" if is_base else ""))
                ax_tree.text(
                    x,
                    y - max_d * 0.07,
                    sig_lbl,
                    fontsize=11,
                    fontweight="bold",
                    ha="center",
                    va="top",
                    color="#1A202C",
                )

        ax_tree.set_title(ar("شجرة النسخ"), fontsize=11, fontweight="bold")
        ax_tree.set_xlim(-0.85, max(len(leaf_order) - 0.15, 1.2))
        ax_tree.set_ylim(-max_d * 0.24, max_d * 1.24)
        ax_tree.axis("off")

        # Right panel: Stacked bar chart of variant types per witness
        ax_bar.set_facecolor("#FAF8F5")
        witness_sigs = list(variant_counts_by_witness.keys())
        vtypes = ["tashif", "tahrif", "saqt", "ziyadah", "ibdal_taqdim"]
        colors = {
            "tashif": "#4299E1",
            "tahrif": "#ED8936",
            "saqt": "#E53E3E",
            "ziyadah": "#38A169",
            "ibdal_taqdim": "#805AD5",
        }
        x_idx = np.arange(len(witness_sigs))
        bottom = np.zeros(len(witness_sigs), dtype=float)
        for vt in vtypes:
            vals = np.array([variant_counts_by_witness[s].get(vt, 0) for s in witness_sigs], dtype=float)
            ax_bar.bar(
                x_idx,
                vals,
                bottom=bottom,
                label=ar(VARIANT_ARABIC_LABELS[vt]),
                color=colors[vt],
                width=0.58,
            )
            bottom += vals

        ax_bar.set_xticks(x_idx)
        ax_bar.set_xticklabels([ar(f"({s})") for s in witness_sigs], fontsize=10.5)
        ax_bar.set_ylabel(ar("عدد الفروق"), fontsize=10)
        ax_bar.set_title(ar("توزيع الفروق الفيلولوجية"), fontsize=11, fontweight="bold")
        ax_bar.legend(fontsize=9.5, loc="upper right", frameon=True)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

        plt.tight_layout()
        saved = save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            max_bytes=200_000,
            dpi=200,
            pad_inches=0.25,
            stage="lab_tahqiq_stemma._render_stemma_chart",
        )
        plt.close(fig)
        return saved
    except Exception as exc:
        log_plot_failure("lab_tahqiq_stemma._render_stemma_chart", exc)
        # Minimal valid PNG fallback using Pillow when matplotlib is unavailable
        try:
            from PIL import Image, ImageDraw  # type: ignore

            img = Image.new("RGB", (640, 320), (250, 248, 245))
            draw = ImageDraw.Draw(img)
            draw.text((24, 24), "Stemma Codicum (Meja I - lab_tahqiq_stemma)", fill=(26, 32, 44))
            draw.text((24, 60), f"Witnesses: {len(variant_counts_by_witness)} | Base: {base_siglum}", fill=(45, 55, 72))
            img.save(chart_path, format="PNG", optimize=True)
            return chart_path
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Recipe Entry Point
# ---------------------------------------------------------------------------


def run(ctx: Any) -> None:
    """Execute Zone 3 Turats Meja I (lab_tahqiq_stemma)."""
    params = dict(getattr(ctx, "params", None) or {})
    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = Path(ctx.input_dir)

    base_witness_param = params.get("base_witness")
    witness_labels = params.get("witness_labels") if isinstance(params.get("witness_labels"), dict) else None
    normalize_orthography = bool(params.get("normalize_orthography", True))
    preprocess_markup = bool(params.get("preprocess_markup", True))
    clean_turath_paratext = preprocess_markup
    min_overlap_threshold = DEFAULT_MIN_OVERLAP_THRESHOLD
    enable_llm_ocr_cleanup = bool(params.get("enable_llm_ocr_cleanup", False))
    raw_formats = params.get("export_apparatus_format")
    if isinstance(raw_formats, list) and raw_formats:
        export_formats = [str(f).strip().lower() for f in raw_formats if str(f).strip().lower() in VALID_APPARATUS_FORMATS]
    else:
        export_formats = list(DEFAULT_APPARATUS_FORMATS)
    if not export_formats:
        export_formats = list(DEFAULT_APPARATUS_FORMATS)

    max_sections = int(params.get("max_sections") or DEFAULT_MAX_SECTIONS)
    max_sections = max(1, min(MAX_SECTIONS_LIMIT, max_sections))

    # Ensure isolated recipe venv on Colab when running outside minimal unit tests
    if os.environ.get("COLAB_HUB_ENSURE_VENV", "0") == "1":
        constraints_path = resolve_constraints_path("lab_tahqiq_stemma.txt")
        ensure_recipe_venv(
            "lab_tahqiq_stemma",
            packages=["scipy", "networkx", "rapidfuzz", "polars", "pyarrow", "matplotlib", "arabic-reshaper", "python-bidi", "adjustText", "fpdf2", "uharfbuzz"],
            constraints_path=constraints_path,
        )

    ctx.report_progress(10, "Memuat saksi naskah (nusakh) dan memetakan siglum...")
    witnesses, base_siglum = load_witnesses(
        in_dir,
        witness_labels=witness_labels,
        base_witness=base_witness_param,
        max_sections=max_sections,
        preprocess_markup=preprocess_markup,
        clean_turath_paratext=clean_turath_paratext,
        report_progress=ctx.report_progress,
    )

    ocr_cleanup_meta: Dict[str, Any] = {"enabled": enable_llm_ocr_cleanup, "applied": False}
    if enable_llm_ocr_cleanup:
        ctx.report_progress(25, "Menjalankan koreksi OCR kontekstual via /tmp/venv_vllm...")
        ocr_cleanup_meta = _run_optional_llm_ocr_cleanup(ctx, witnesses)

    overlap_report = compute_pairwise_witness_overlap(
        witnesses,
        min_overlap_threshold=min_overlap_threshold,
    )
    anchoring_report = anchor_witnesses_by_content(
        witnesses,
        base_siglum=base_siglum,
        min_overlap_threshold=min_overlap_threshold,
    )

    ctx.report_progress(45, f"Menjalankan kolasi multi-saksi terhadap naskah induk ({base_siglum})...")
    loci = collate_witnesses(
        witnesses,
        base_siglum=base_siglum,
        normalize_orthography=normalize_orthography,
    )

    variant_loci = [loc for loc in loci if loc["is_variant"]]
    sigla = [w["siglum"] for w in witnesses]

    # Summarize variant types per witness
    variant_counts_by_witness: Dict[str, Dict[str, int]] = {
        s: {"tashif": 0, "tahrif": 0, "saqt": 0, "homoeoteleuton": 0, "ziyadah": 0, "ibdal_taqdim": 0}
        for s in sigla
        if s != base_siglum
    }
    total_by_type: Counter[str] = Counter()
    homoeoteleuton_count = 0

    for loc in variant_loci:
        for sig, cls in loc["classifications"].items():
            if sig == base_siglum:
                continue
            vtype = cls["variant_type"]
            if vtype == "identical":
                continue
            variant_counts_by_witness[sig][vtype] = variant_counts_by_witness[sig].get(vtype, 0) + 1
            total_by_type[vtype] += 1
            if cls.get("sub_label") == "homoeoteleuton":
                variant_counts_by_witness[sig]["homoeoteleuton"] += 1
                homoeoteleuton_count += 1

    ctx.report_progress(65, "Merekonstruksi Stemma Codicum (Neighbor-Joining / UPGMA)...")
    dist_matrix, shared_innovations = compute_stemma_distance_matrix(
        loci,
        sigla,
        normalize_orthography=normalize_orthography,
    )
    algorithm = "neighbor_joining" if len(sigla) >= 3 else "upgma"
    newick_str, tree_nodes, tree_edges = (
        _build_neighbor_joining_tree(dist_matrix, sigla)
        if algorithm == "neighbor_joining"
        else _build_upgma_tree(dist_matrix, sigla)
    )
    upgma_newick, _, _ = _build_upgma_tree(dist_matrix, sigla)

    # Persist stemma artifacts
    (out_dir / "stemma.nwk").write_text(newick_str + "\n", encoding="utf-8")
    write_stemma_graphml(out_dir / "stemma.graphml", tree_nodes, tree_edges, base_siglum=base_siglum)

    dist_dict = {
        sigla[i]: {sigla[j]: float(dist_matrix[i, j]) for j in range(len(sigla))}
        for i in range(len(sigla))
    }
    stemma_metrics = {
        "recipe": "lab_tahqiq_stemma",
        "algorithm": algorithm,
        "base_witness": base_siglum,
        "witnesses": [
            {
                "siglum": w["siglum"],
                "filename": w["filename"],
                "word_count": w["word_count"],
                "sections_count": len(w["sections"]),
                "is_base": w["siglum"] == base_siglum,
            }
            for w in witnesses
        ],
        "normalize_orthography": normalize_orthography,
        "clean_turath_paratext": clean_turath_paratext,
        "content_anchoring": anchoring_report,
        "pairwise_overlap": overlap_report["pair_scores"],
        "pairwise_overlap_details": overlap_report["pairs"],
        "min_overlap": overlap_report["min_overlap"],
        "min_overlap_threshold": overlap_report["min_overlap_threshold"],
        "low_overlap_warning": overlap_report["low_overlap_warning"],
        "warnings": overlap_report["warnings"],
        "llm_ocr_cleanup": ocr_cleanup_meta,
        "total_loci": len(loci),
        "total_variant_loci": len(variant_loci),
        "variant_totals": dict(total_by_type),
        "homoeoteleuton_count": homoeoteleuton_count,
        "variant_counts_by_witness": variant_counts_by_witness,
        "distance_matrix": dist_dict,
        "shared_innovations": shared_innovations,
        "newick": newick_str,
        "upgma_newick": upgma_newick,
    }
    (out_dir / "stemma_metrics.json").write_text(
        json.dumps(stemma_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ctx.report_progress(78, "Menulis collation_table.parquet, variants.jsonl, dan draf ḥāshiyat al-taḥqīq...")

    # Write variants.jsonl
    with (out_dir / "variants.jsonl").open("w", encoding="utf-8") as vfh:
        for loc in variant_loci:
            record = {
                "locus_id": loc["locus_id"],
                "section_idx": loc["section_idx"],
                "citation": loc["citation"],
                "token_start": loc["token_start"],
                "token_end": loc["token_end"],
                "base_siglum": loc["base_siglum"],
                "base_reading": _clean_apparatus_lemma(str(loc["base_reading"] or "")),
                "readings": {
                    sig: _clean_apparatus_lemma(str(val or ""))
                    for sig, val in loc["readings"].items()
                },
                "classifications": loc["classifications"],
                "apparatus_note": loc["apparatus_note"],
            }
            vfh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Write collation_table.parquet
    collation_rows: List[Dict[str, Any]] = []
    for loc in loci:
        vtypes = sorted(
            {
                c["variant_type"]
                for s, c in loc["classifications"].items()
                if s != base_siglum and c["variant_type"] != "identical"
            }
        )
        collation_rows.append(
            {
                "locus_id": loc["locus_id"],
                "section_idx": int(loc["section_idx"]),
                "citation": loc["citation"],
                "token_start": int(loc["token_start"]),
                "token_end": int(loc["token_end"]),
                "base_siglum": loc["base_siglum"],
                "base_reading": loc["base_reading"],
                "is_variant": bool(loc["is_variant"]),
                "variant_types": ",".join(vtypes),
                "apparatus_note": loc["apparatus_note"],
                "readings_json": json.dumps(loc["readings"], ensure_ascii=False),
            }
        )
    collation_fallback = {
        "locus_id": "L00000",
        "section_idx": 0,
        "citation": "§1",
        "token_start": 0,
        "token_end": 0,
        "base_siglum": base_siglum,
        "base_reading": "",
        "is_variant": False,
        "variant_types": "",
        "apparatus_note": "",
        "readings_json": "{}",
    }
    _write_parquet(collation_rows, collation_fallback, out_dir / "collation_table.parquet")

    # Export critical edition apparatus in requested formats
    exported_files: List[str] = []
    if "markdown" in export_formats:
        md_content = render_critical_edition_markdown(loci, witnesses, base_siglum)
        (out_dir / "critical_edition.md").write_text(md_content, encoding="utf-8")
        exported_files.append("critical_edition.md")
    if "typst" in export_formats:
        typ_content = render_critical_edition_typst(loci, witnesses, base_siglum)
        (out_dir / "critical_edition.typ").write_text(typ_content, encoding="utf-8")
        exported_files.append("critical_edition.typ")
    if "xelatex" in export_formats:
        tex_content = render_critical_edition_xelatex(loci, witnesses, base_siglum)
        (out_dir / "critical_edition.tex").write_text(tex_content, encoding="utf-8")
        exported_files.append("critical_edition.tex")

    ctx.report_progress(90, "Merender preview_chart.png, report.pdf, dan SUMMARY_FOR_GEMINI.md...")
    chart_path = _render_stemma_chart(
        nodes=tree_nodes,
        edges=tree_edges,
        base_siglum=base_siglum,
        variant_counts_by_witness=variant_counts_by_witness,
        output_dir=out_dir,
        cache_dir=Path(ctx.cache_dir),
    )

    highlights: List[str] = [
        f"Kolasi {len(witnesses)} saksi naskah (induk: `({base_siglum})`) menghasilkan {len(variant_loci)} lokus varian dari {len(loci)} segmen.",
        f"Klasifikasi filologis: taṣḥīf={total_by_type.get('tashif', 0)}, taḥrīf={total_by_type.get('tahrif', 0)}, "
        f"saqṭ={total_by_type.get('saqt', 0)} (homoeoteleuton={homoeoteleuton_count}), "
        f"ziyādah={total_by_type.get('ziyadah', 0)}, ibdāl/taqdīm={total_by_type.get('ibdal_taqdim', 0)}.",
        f"Stemma Codicum ({algorithm}): `{newick_str}`",
        f"Format edisi kritis diekspor: {', '.join(exported_files)}.",
    ]
    if overlap_report["warnings"]:
        highlights = list(overlap_report["warnings"]) + highlights

    sample_apparatus = [
        _truncate_summary_line(f"- `{loc['locus_id']}` ({loc['citation']}): {loc['apparatus_note']}", MAX_SUMMARY_SAMPLE_CHARS)
        for loc in variant_loci[:20]
        if loc.get("apparatus_note")
    ]

    pdf_sections: List[Tuple[str, str]] = [
        ("Tahqiq & Stemma Codicum Summary", "\n".join(highlights)),
        (
            "Sample Hashiyat al-Tahqiq (Critical Apparatus)",
            "\n".join(sample_apparatus) or "No textual variants detected across witnesses.",
        ),
    ]
    render_report_pdf(
        out_dir,
        title="Meja I — Taḥqīq Collation & Stemma Codicum",
        sections=pdf_sections,
        image_paths=[chart_path] if chart_path else None,
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
    )

    summary_path = write_summary_markdown(
        out_dir,
        title="Meja I — Kolasi Manuskrip, Klasifikasi Varian Taḥqīq & Stemma Codicum",
        metadata={
            "base_witness": base_siglum,
            "witness_count": len(witnesses),
            "total_loci": len(loci),
            "total_variant_loci": len(variant_loci),
            "tashif": total_by_type.get("tashif", 0),
            "tahrif": total_by_type.get("tahrif", 0),
            "saqt": total_by_type.get("saqt", 0),
            "homoeoteleuton": homoeoteleuton_count,
            "ziyadah": total_by_type.get("ziyadah", 0),
            "ibdal_taqdim": total_by_type.get("ibdal_taqdim", 0),
            "stemma_algorithm": algorithm,
            "export_apparatus_format": export_formats,
            "normalize_orthography": normalize_orthography,
            "clean_turath_paratext": clean_turath_paratext,
            "min_overlap": overlap_report["min_overlap"],
            "low_overlap_warning": overlap_report["low_overlap_warning"],
            "llm_ocr_cleanup_applied": ocr_cleanup_meta.get("applied", False),
        },
        highlights=highlights,
        notes=[
            *(overlap_report["warnings"] or []),
            "File `critical_edition.typ` siap langsung diteruskan ke resep `publish_document` untuk kompilasi PDF cetak RTL.",
        ],
    )
    if sample_apparatus:
        cur_md = summary_path.read_text(encoding="utf-8")
        app_block = "\n## Sampel Ḥāshiyat al-Taḥqīq\n\n" + "\n".join(sample_apparatus) + "\n"
        capped = truncate_utf8_bytes(cur_md + app_block, MAX_SUMMARY_BYTES, "\n\n... (truncated to 64 KB cap)\n")
        summary_path.write_bytes(capped.encode("utf-8"))

    ctx.report_progress(96, "Meja I (lab_tahqiq_stemma) selesai.")
