"""Zone 3 Recipe (Turats — Meja E): Diachronic Lexicon, Word Sense Induction (UMAP + HDBSCAN), JSD/Cosine Drift & Awwal Isti'mal."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from corpus_loader import load_corpus_records
try:
    from corpus_utils import filter_frontmatter_pages, lookup_classical_book_metadata, strip_muhaqqiq_footnotes
except ImportError:
    from runner.corpus_utils import filter_frontmatter_pages, lookup_classical_book_metadata, strip_muhaqqiq_footnotes
from plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
from reporting import (
    render_report_pdf,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv
try:
    from drive_io import hf_model_bundle_name
except ImportError:
    from runner.drive_io import hf_model_bundle_name

RECIPE_META = {
    "name": "lab_diachronic_lexicon",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_GROUP_BY = ("century", "book", "region")
DEFAULT_GROUP_BY = "book"
VALID_CLUSTER_SELECTION_METHODS = ("auto", "eom", "leaf")
DEFAULT_CLUSTER_SELECTION_METHOD = "auto"
AUTO_LEAF_FALLBACK_MIN_OCCURRENCES = 40
CALIBRATED_KMEANS_MIN_OCCURRENCES = 20
CALIBRATED_KMEANS_MIN_SILHOUETTE = 0.08
DEFAULT_MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-ca"
DEFAULT_MIN_CLUSTER_SIZE = 5
DEFAULT_MAX_OCCURRENCES_PER_TERM = 1500
MIN_GROUP_SAMPLE_SIZE = 5
CORPUS_EXTS = (".jsonl", ".txt", ".md", ".markdown", ".ara1")

_LOGGER = logging.getLogger("colab_hub.diachronic")

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u064B-\u065F\u0670\u0640]+")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

_NOUN_POS = frozenset({"noun", "noun_num", "noun_quant"})
_PROPN_POS = frozenset({"noun_prop"})
_ADJ_POS = frozenset({"adj", "adj_comp"})
_NOMINAL_POS = _NOUN_POS | _PROPN_POS | _ADJ_POS
_VERBAL_POS = frozenset({"verb", "verb_pseudo"})
_FUNCTION_POS = frozenset({
    "prep", "conj", "conj_sub", "part", "part_neg", "part_verb", "part_fut",
    "part_interrog", "pron", "pron_dem", "pron_rel", "pron_interrog",
    "punc", "digit", "abbrev", "interj",
})
_IGNORED_CAMEL_ROOTS = frozenset({"NTWS", "PUNC", "O", "DIGIT", "FOREIGN", "NA", "UNK", "NOAN", "OOV"})
_CAMEL_ROOT_PLACEHOLDER_MAP = {
    "ق#ل": "قول", "#نن": "انن", "عل#": "علو", "#صل": "اصل", "ك#ن": "كون",
    "س#ر": "سير", "ج#ء": "جيء", "ر#ي": "راي", "ش#ء": "شيء", "#خذ": "اخذ",
    "#كل": "اكل", "#مر": "امر", "#من": "امن", "#تي": "اتي", "دع#": "دعو",
    "بن#": "بني", "هد#": "هدي", "رم#": "رمي", "قض#": "قضي", "رض#": "رضو",
    "سم#": "سمو", "نج#": "نجو",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text by stripping harakat/tatwil and unifying alif/ta-marbuta/ya variants."""
    s = _HARAKAT_TATWIL_RE.sub("", text or "")
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي")
    return s.strip()


def normalize_arabic_root_key(text: str) -> str:
    """Strict normalization for root/lemma comparison (also collapses ة->ه and strips punctuation)."""
    s = normalize_arabic(text).replace("ة", "ه").replace(".", "")
    return "".join(_ARABIC_LETTER_RE.findall(s))


def _canonicalize_masdar_to_triliteral(norm: str) -> Optional[str]:
    """Derive triliteral root from common 4-letter masdar forms like بيان -> بين, كلام -> كلم."""
    if len(norm) != 4:
        return None
    # Pattern فَعَال / فِعَال / فُعَال (long alif at index 2): بيان -> بين, صيام -> صيم, كلام -> كلم
    if norm[2] == "ا" and norm[0] != "ا":
        return norm[0] + norm[1] + norm[3]
    # Pattern فَعُول / فَعِيل (long و/ي at index 2): دخول -> دخل, جميل -> جمل
    if norm[2] in ("و", "ي") and norm[0] != "ا":
        return norm[0] + norm[1] + norm[3]
    # Pattern تفع/مفع/حيلة (ta marbuta collapsed to ه at end): حيلة -> حيله -> حيل
    if norm[3] == "ه" and norm[0] != "ا":
        return norm[:3]
    return None


def build_root_regex(term: str) -> re.Pattern[str]:
    """Build a word-level regex matching an Arabic lemma/root and its inflected derivations.

    Prevents false subsequence matches across distinct roots (e.g. 'بيان' / ب-ي-ن will NEVER
    match 'بنيان' / ب-ن-ي) while accurately capturing derived verb/noun templates ('نتبين', 'مبين').
    """
    norm = normalize_arabic_root_key(term)
    if not norm:
        return re.compile(r"(?!x)x")

    # Derive canonical triliteral root when a 4-letter masdar/noun like بيان or حيلة is supplied
    derived_tri = _canonicalize_masdar_to_triliteral(norm)
    root_for_pattern = derived_tri if derived_tri else norm

    # Handle doubled final radical roots (e.g. حبب -> matches حب، يحب، محبة، أحباب)
    variants: List[str] = []
    if len(root_for_pattern) == 3 and root_for_pattern[1] == root_for_pattern[2]:
        c1, c2 = re.escape(root_for_pattern[0]), re.escape(root_for_pattern[1])
        variants.append(rf"{c1}[اوي]?{c2}(?:[اوي]?{c2})?")
    elif len(root_for_pattern) == 3:
        c1, c2, c3 = (re.escape(ch) for ch in root_for_pattern)
        # Allow valid morphological infixes (ا/و/ي/ت) between C1-C2 (NEVER 'ن' so ب-ي-ن != ب-ن-ي)
        # Handle hollow roots (middle و/ي/ا) e.g. بين -> بان/بيان/تبين/نتبين/مبين
        if root_for_pattern[1] in ("ي", "و", "ا"):
            c2_pat = r"[اوياى]"
            variants.append(rf"{c1}[ات]?{c2_pat}[اوي]?{c3}")
        elif root_for_pattern[2] in ("ي", "و", "ا"):
            variants.append(rf"{c1}[اويت]?{c2}[اوي]?[اوياى]?")
        else:
            variants.append(rf"{c1}[اويت]?{c2}[اوي]?{c3}")
    elif len(root_for_pattern) == 4:
        radicals = [re.escape(ch) for ch in root_for_pattern]
        variants.append("[اوي]?".join(radicals))
    else:
        variants.append(re.escape(norm))

    if norm != root_for_pattern:
        variants.append(re.escape(norm))

    prefix = r"(?:[وفبكل]?(?:ال)?|[وفبكل]?(?:است|مست|مت|نت|يت|تت|ات|ان|ت|ي|ن|ا|م|س)?)"
    suffix = r"(?:ون|ين|ان|ات|هم|هن|كم|كن|ها|نا|تم|تن|وا|[هةيكتنان])*"
    pat = rf"^{prefix}(?:{'|'.join(variants)}){suffix}$"
    return re.compile(pat)


def extract_hijri_century(record: Dict[str, Any], filename: str) -> Optional[int]:
    """Extract Hijri century from metadata or OpenITI filename prefix (e.g. 0310Tabari -> 4)."""
    for key in ("century_h", "author_century_h", "century"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return (int(val) - 1) // 100 + 1

    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return (year_ah - 1) // 100 + 1
    return None


def extract_death_ah(record: Dict[str, Any], filename: str) -> Optional[int]:
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return year_ah
    ch = extract_hijri_century(record, filename)
    if ch is not None:
        return ch * 100
    return None


def _format_citation(rec: Dict[str, Any], book_title: str, fallback_id: str) -> str:
    if rec.get("citation"):
        return str(rec["citation"])
    vol = rec.get("vol") or rec.get("volume") or rec.get("juz") or rec.get("part")
    page = rec.get("page") or rec.get("page_num")
    if vol is not None and page is not None:
        return f"[{book_title}، ج {vol} / ص {page}]" if book_title else f"[ج {vol} / ص {page}]"
    if page is not None:
        return f"[{book_title}، ص {page}]" if book_title else f"[ص {page}]"
    return f"[{book_title}، {fallback_id}]" if book_title else f"[{fallback_id}]"


_CIT_VOL_RE = re.compile(r"ج\s*([0-9\u0660-\u0669]+)")
_CIT_PAGE_RE = re.compile(r"ص\s*([0-9\u0660-\u0669]+)")


def _truncate_word_boundary(text: str, max_chars: int = 220) -> str:
    """Truncate text at the last whitespace boundary before max_chars without severing Arabic words."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_chars:
        return s
    cut = s.rfind(" ", 0, max_chars)
    if cut <= 0:
        return s[:max_chars].rstrip() + "..."
    return s[:cut].rstrip() + "..."


def format_awwal_istimal_pdf_lines(term: str, aw: Dict[str, Any]) -> List[str]:
    """Format an Awwal Isti'mal entry as 2 BiDi-safe lines: LTR metadata header + pure RTL Arabic quote."""
    sid = aw.get("sense_id", 0)
    n = aw.get("cluster_size", 0)
    book_title = re.sub(r"\s+", " ", str(aw.get("first_book") or aw.get("first_group") or "كتاب")).strip()
    citation = str(aw.get("first_citation") or "")
    vol_val = aw.get("first_volume")
    page_val = aw.get("first_page")
    vol = str(vol_val).strip() if vol_val is not None and str(vol_val).strip() else ""
    page = str(page_val).strip() if page_val is not None and str(page_val).strip() else ""
    if not vol and citation:
        mv = _CIT_VOL_RE.search(citation)
        if mv:
            vol = mv.group(1)
    if not page and citation:
        mp = _CIT_PAGE_RE.search(citation)
        if mp:
            page = mp.group(1)
    header = f"- Term: {term} | Sense {sid} (n={n}) | {book_title} (j. {vol or '-'} / p. {page or '-'})"
    clean_ctx = _truncate_word_boundary(str(aw.get("first_context") or ""), 220)
    return [header, clean_ctx] if clean_ctx else [header]


def _parse_yaml_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def _normalize_camel_lemma(raw_lex: str) -> str:
    s = re.sub(r"_\d+$", "", str(raw_lex or "").strip())
    return normalize_arabic(s)


def _normalize_camel_root(raw_root: str) -> str:
    cleaned = _HARAKAT_TATWIL_RE.sub("", (raw_root or "").replace(".", "")).strip()
    if not cleaned or cleaned.upper() in _IGNORED_CAMEL_ROOTS:
        return ""
    if cleaned in _CAMEL_ROOT_PLACEHOLDER_MAP:
        return normalize_arabic(_CAMEL_ROOT_PLACEHOLDER_MAP[cleaned])
    if "#" in cleaned:
        cleaned = ("ا" + cleaned[1:].replace("#", "و")) if cleaned.startswith("#") else cleaned.replace("#", "و")
    return normalize_arabic(cleaned)


def _pos_group(pos: str) -> str:
    p = (pos or "").lower().strip()
    if p in _NOMINAL_POS:
        return "nominal"
    if p in _VERBAL_POS:
        return "verbal"
    if p in _FUNCTION_POS:
        return "function"
    return "other"


def _fine_pos_group(pos: str) -> str:
    p = (pos or "").lower().strip()
    if p in _NOUN_POS:
        return "noun"
    if p in _ADJ_POS:
        return "adj"
    if p in _PROPN_POS:
        return "propn"
    if p in _VERBAL_POS:
        return "verb"
    if p in _FUNCTION_POS:
        return "function"
    return "other"


def _resolve_chronological_metadata(
    record: Dict[str, Any],
    filename: str = "",
    extra_book_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve (death_ah, century_h) with OpenITI, optional Shamela manifest, and classical fallback."""
    dah: Optional[int] = None
    ch: Optional[int] = None

    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            dah = int(val)
            break
    for key in ("century_h", "author_century_h", "century"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            ch = int(val)
            break

    if filename and (dah is None or ch is None):
        m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
        if m:
            year_ah = int(m.group(1))
            if 1 <= year_ah <= 1500:
                if dah is None:
                    dah = year_ah
                if ch is None:
                    ch = (year_ah - 1) // 100 + 1

    bid = str(record.get("book_id") or "").strip()
    bid_clean = re.sub(r"^book[_\s\-]+", "", bid, flags=re.IGNORECASE).strip()

    if extra_book_meta and (dah is None or ch is None):
        for k in (bid, bid_clean):
            if k and k in extra_book_meta and isinstance(extra_book_meta[k], dict):
                em = extra_book_meta[k]
                if dah is None and isinstance(em.get("death_ah"), (int, float)) and em["death_ah"] > 0:
                    dah = int(em["death_ah"])
                if ch is None and isinstance(em.get("century_h"), (int, float)) and em["century_h"] > 0:
                    ch = int(em["century_h"])
                break

    if dah is None or ch is None:
        title = str(record.get("book_title") or record.get("title") or record.get("group_key") or "").strip()
        author = str(record.get("author") or "").strip()
        fb = lookup_classical_book_metadata(book_id=bid_clean or bid, title=title, author=author)
        if dah is None and fb.get("death_ah") is not None:
            dah = int(fb["death_ah"])
        if ch is None and fb.get("century_h") is not None:
            ch = int(fb["century_h"])

    if ch is None and dah is not None and 1 <= dah <= 1600:
        ch = ((dah - 1) // 100) + 1
    if dah is None and ch is not None and 1 <= ch <= 20:
        dah = ch * 100
    return dah, ch


def _is_nisbah_adjective_form(
    raw_tok: str,
    tok_lemma: str,
    target_term: str,
    tok_pos: str = "",
    target_fine_pos: Optional[set[str]] = None,
) -> bool:
    """Reject nisbah adjectives (e.g. البلاغي / بلاغية) when target is a non-nisbah noun/masdar (بلاغة)."""
    t_norm = normalize_arabic(target_term)
    if not t_norm or t_norm.endswith(("ي", "ية")):
        return False

    pos_low = (tok_pos or "").lower().strip()
    if pos_low in _ADJ_POS and target_fine_pos and "noun" in target_fine_pos and "adj" not in target_fine_pos:
        return True

    lem_norm = normalize_arabic(tok_lemma)
    if lem_norm and lem_norm != t_norm and lem_norm.endswith(("ي", "ية")):
        return True

    w_norm = normalize_arabic(raw_tok)
    has_al = False
    for pref in ("وال", "فال", "بال", "كال", "لل", "ال"):
        if w_norm.startswith(pref) and len(w_norm) - len(pref) >= 3:
            w_norm = w_norm[len(pref):]
            has_al = True
            break
    else:
        for pref in ("و", "ف", "ب", "ل", "ك"):
            if w_norm.startswith(pref) and len(w_norm) - 1 >= 3:
                cand = w_norm[1:]
                if cand.startswith("ال") and len(cand) >= 5:
                    w_norm = cand[2:]
                    has_al = True
                else:
                    w_norm = cand
                break

    base_stem = t_norm[:-1] if t_norm.endswith("ة") else t_norm
    for nis_suf in ("يات", "يون", "يين", "ية", "ي"):
        if w_norm.endswith(nis_suf) and len(w_norm) - len(nis_suf) >= 3:
            stem = w_norm[: -len(nis_suf)]
            if stem == base_stem and (nis_suf != "ي" or has_al or t_norm.endswith("ة")):
                return True
    return False


_TANWIN_RE = re.compile(r"[\u064B\u064C\u064D]")
_RADICAL_HA_FORM_RE = re.compile(
    r"^(?:[وفبكل])?(?:ت[\u0621-\u064A]{2}يها?|[\u0621-\u064A]{2}يها?)$"
)
_PRONOMINAL_ENCLITICS = ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ه", "ك")
_PRONOMINAL_ENCLITICS_WITH_YA = ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ه", "ك", "ي")


def _classify_token_definiteness(raw_tok: str, base_term: Optional[str] = None) -> str:
    """Classify an Arabic surface token as ma'rifah (definite) or nakirah (indefinite).

    Handles:
    - Definite proclitics (ال, وال, فال, بال, كال, لل, وبال, ...) -> marifah
    - Explicit tanwin (ً/ٌ/ٍ) without ال -> nakirah
    - Radical-ha stems (e.g., تشبيه / تشبيها / تشبيهاً / تشبيهٌ) -> nakirah,
      while true enclitics (تشبيهه / تشبيهها / تشبيههم / بلاغته) -> marifah
    """
    raw = str(raw_tok or "").strip()
    w_norm = normalize_arabic(raw)
    if not w_norm:
        return "nakirah"

    # Definite article with optional proclitics (ال, وال, فال, بال, كال, لل, وبال, فبال, ...)
    if re.match(r"^(?:[وف]?(?:[بكل]?ال|لل))[\u0621-\u064A]{2,}", w_norm):
        return "marifah"

    # Explicit tanwin (fathatan/dammatan/kasratan) on a non-AL noun is grammatically nakirah
    if _TANWIN_RE.search(raw):
        return "nakirah"

    # If base_term is known, compare against base lemma/construct stem to avoid false radical-ha matches
    if base_term:
        b_norm = normalize_arabic(base_term)
        if b_norm.startswith("ال") and len(b_norm) >= 4:
            b_norm = b_norm[2:]
        if b_norm:
            cand = w_norm
            if not cand.startswith(b_norm) and len(cand) >= len(b_norm) + 1 and cand[0] in ("و", "ف", "ب", "ك", "ل"):
                cand = cand[1:]
            # Bare indefinite lemma or unvocalized accusative tanwin-alif (e.g. تشبيه, تشبيها)
            if cand == b_norm or cand == f"{b_norm}ا":
                return "nakirah"
            b_stem = (b_norm[:-1] + "ت") if b_norm.endswith("ة") else b_norm
            if cand.startswith(b_stem):
                rem = cand[len(b_stem):]
                if rem in _PRONOMINAL_ENCLITICS_WITH_YA:
                    return "marifah"
                if rem in ("", "ا"):
                    return "nakirah"

    # Standalone heuristic when base_term is not provided:
    # Avoid misclassifying radical-ha masdars/adjectives (e.g. تشبيه / تشبيها / توجيه / فقيه) as enclitic ه/ها
    is_radical_ha_form = bool(_RADICAL_HA_FORM_RE.match(w_norm))
    for suf in _PRONOMINAL_ENCLITICS:
        if w_norm.endswith(suf) and len(w_norm) - len(suf) >= 3:
            if suf in ("ه", "ها") and is_radical_ha_form:
                continue
            return "marifah"
    return "nakirah"


def _normalize_target_surface_token(raw_tok: str) -> str:
    """Strip harakat/tatwil, definite proclitics (ال/و/ف/ب/ك/ل), pronominal enclitics, and trailing tanwin-alif."""
    w = normalize_arabic(raw_tok)
    for pref in ("وال", "فال", "بال", "كال", "لل", "ال"):
        if w.startswith(pref) and len(w) - len(pref) >= 2:
            w = w[len(pref):]
            break
    else:
        if len(w) >= 4 and w[0] in ("و", "ف", "ب", "ل", "ك"):
            cand = w[1:]
            w = cand[2:] if (cand.startswith("ال") and len(cand) >= 4) else cand
    is_radical_ha = bool(_RADICAL_HA_FORM_RE.match(w))
    for suf in _PRONOMINAL_ENCLITICS:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf in ("ه", "ها") and is_radical_ha:
                continue
            w = w[: -len(suf)]
            break
    if len(w) >= 4 and w.endswith("ا") and w[-2] not in ("ء", "ا", "و", "ي"):
        w = w[:-1]
    return w


def _strict_surface_lemma_match(raw_tok: str, target_term: str) -> bool:
    """Strict CPU fallback matcher when CAMeL Tools is unavailable: exact lemma/stem without nisbah leaks."""
    t_norm = normalize_arabic(target_term)
    if not t_norm:
        return False
    w_norm = normalize_arabic(raw_tok)
    if w_norm == t_norm:
        return True
    if _is_nisbah_adjective_form(raw_tok, "", target_term):
        return False

    # Strip common proclitics (و/ف/ب/ل/ك + optional ال), tracking whether ال was present
    cands: List[Tuple[str, bool]] = [(w_norm, False)]
    for pref in ("وال", "فال", "بال", "كال", "لل", "ال"):
        if w_norm.startswith(pref) and len(w_norm) - len(pref) >= 2:
            cands.append((w_norm[len(pref):], True))
            break
    else:
        for pref in ("و", "ف", "ب", "ل", "ك"):
            if w_norm.startswith(pref) and len(w_norm) - 1 >= 2:
                sub = w_norm[1:]
                if sub.startswith("ال") and len(sub) >= 4:
                    cands.append((sub[2:], True))
                else:
                    cands.append((sub, False))
                break

    expanded: set[str] = {c for c, _ in cands}
    for c, has_al in cands:
        suffixes = ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ات", "ون", "ين", "ان", "وا", "ه", "ك", "ا")
        if not has_al:
            suffixes = suffixes + ("ي",)
        for suf in suffixes:
            if c.endswith(suf) and len(c) - len(suf) >= 3:
                expanded.add(c[: -len(suf)])

    if t_norm in expanded:
        return True
    if t_norm.endswith("ة"):
        t_stem = t_norm[:-1]
        # Allow feminine construct (بلاغته/بلاغتي/بلاغتها) or sound feminine plural (بلاغات)
        if f"{t_stem}ات" in expanded:
            return True
        for c, has_al in cands:
            if c.startswith(t_stem + "ت"):
                rest = c[len(t_stem) + 1 :]
                if rest in ("", "هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ه", "ك") or (not has_al and rest == "ي"):
                    return True
    return False


def _load_inprocess_camel_tools() -> Tuple[Any, Any]:
    """Try loading CAMeL Tools MLEDisambiguator + MorphologicalAnalyzer in-process."""
    try:
        from camel_tools.disambig.mle import MLEDisambiguator  # type: ignore[import-not-found]
        from camel_tools.morphology.analyzer import Analyzer  # type: ignore[import-not-found]
        from camel_tools.morphology.database import MorphologyDB  # type: ignore[import-not-found]

        disambig = MLEDisambiguator.pretrained("calima-msa-r13")
        analyzer = Analyzer(MorphologyDB.builtin_db("calima-msa-r13"))
        return disambig, analyzer
    except Exception:
        return None, None


def resolve_target_morph_specs(
    target_terms: Sequence[str],
    *,
    analyzer: Any = None,
    disambiguator: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """Resolve target terms into exact (lemmas, pos_groups, roots, match_mode) specs via CAMeL Tools."""
    specs: Dict[str, Dict[str, Any]] = {}
    for term in target_terms:
        t_clean = str(term or "").strip()
        if not t_clean:
            continue
        is_dotted_root = "." in t_clean
        t_norm = normalize_arabic(t_clean.replace(".", ""))
        lemmas: set[str] = {t_norm} if not is_dotted_root else set()
        pos_groups: set[str] = set()
        fine_pos: set[str] = set()
        roots: set[str] = {t_norm} if is_dotted_root else set()

        if analyzer is not None and not is_dotted_root:
            try:
                analyses = analyzer.analyze(t_clean)
                content_analyses = [a for a in analyses if _pos_group(str(a.get("pos") or "")) in ("nominal", "verbal")]
                chosen = content_analyses or analyses
                for a in chosen:
                    lex = _normalize_camel_lemma(str(a.get("lex") or ""))
                    raw_pos = str(a.get("pos") or "")
                    pg = _pos_group(raw_pos)
                    fpg = _fine_pos_group(raw_pos)
                    rt = _normalize_camel_root(str(a.get("root") or ""))
                    if lex and pg != "function":
                        lemmas.add(lex)
                    if pg in ("nominal", "verbal"):
                        pos_groups.add(pg)
                    if fpg in ("noun", "adj", "propn", "verb"):
                        fine_pos.add(fpg)
                    if rt:
                        roots.add(rt)
            except Exception:
                pass

        if disambiguator is not None and not is_dotted_root and not pos_groups:
            try:
                d_out = disambiguator.disambiguate([t_clean])
                if d_out and d_out[0].analyses:
                    a = d_out[0].analyses[0].analysis
                    lex = _normalize_camel_lemma(str(a.get("lex") or ""))
                    raw_pos = str(a.get("pos") or "")
                    pg = _pos_group(raw_pos)
                    fpg = _fine_pos_group(raw_pos)
                    rt = _normalize_camel_root(str(a.get("root") or ""))
                    if lex and pg != "function":
                        lemmas.add(lex)
                    if pg in ("nominal", "verbal"):
                        pos_groups.add(pg)
                    if fpg in ("noun", "adj", "propn", "verb"):
                        fine_pos.add(fpg)
                    if rt:
                        roots.add(rt)
            except Exception:
                pass

        if not pos_groups:
            pos_groups = {"nominal", "verbal"}
        specs[t_clean] = {
            "match_mode": "root" if is_dotted_root else "lemma_pos",
            "lemmas": lemmas,
            "pos_groups": pos_groups,
            "fine_pos": fine_pos,
            "roots": roots,
        }
    return specs


def load_corpus_passages(
    input_dir: Path,
    max_passages: int = 12_000,
    *,
    skip_frontmatter: bool = True,
    extra_book_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Load Arabic corpus passages via shared runner/corpus_loader.py with strict precedence."""
    records = load_corpus_records(
        input_dir,
        max_pages=max_passages,
        min_chars=10,
        skip_frontmatter=skip_frontmatter,
    )
    passages: List[Dict[str, Any]] = []
    for rec in records:
        clean_text = strip_muhaqqiq_footnotes(str(rec["text"]))
        if not clean_text:
            continue
        dah, cent = _resolve_chronological_metadata(
            rec,
            filename=str(rec.get("source_file") or ""),
            extra_book_meta=extra_book_meta,
        )
        passages.append(
            {
                "page_id": rec["page_id"],
                "book_id": rec["book_id"],
                "book_title": rec["book_title"],
                "author": rec.get("author", ""),
                "source_file": rec["source_file"],
                "page": rec["page"],
                "volume": rec["volume"],
                "citation": rec["citation"] or f"[{rec['book_title']}، ص {rec['page'] or 1}]",
                "century_h": cent,
                "death_ah": dah,
                "region": "unknown",
                "text": clean_text[:3000],
            }
        )
    return passages


def resolve_group_key(passage: Dict[str, Any], group_by: str) -> str:
    if group_by == "century":
        ch = passage.get("century_h")
        return f"{int(ch)}H" if isinstance(ch, (int, float)) and ch > 0 else "unknown_century"
    if group_by == "region":
        return str(passage.get("region") or "unknown").strip() or "unknown"
    return str(passage.get("book_title") or passage.get("book_id") or "unknown_book").strip() or "unknown_book"


def find_term_occurrences(
    passages: Sequence[Dict[str, Any]],
    target_terms: Sequence[str],
    group_by: str = DEFAULT_GROUP_BY,
    max_occurrences_per_term: int = DEFAULT_MAX_OCCURRENCES_PER_TERM,
    root_analyzer: Optional[Callable[[str], Optional[str]]] = None,
    *,
    skip_frontmatter: bool = True,
    morph_disambiguator: Any = None,
    morph_analyzer: Any = None,
    precomputed_morph: Optional[Dict[int, List[Dict[str, str]]]] = None,
    normalize_target_surface: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Locate target term occurrences across passages using CAMeL Tools lemma+POS disambiguation."""
    cleaned_terms = [t.strip() for t in target_terms if isinstance(t, str) and t.strip()]
    filtered_passages = (
        filter_frontmatter_pages(passages, group_key="book_id")
        if skip_frontmatter
        else list(passages)
    )
    if morph_disambiguator is None and morph_analyzer is None and precomputed_morph is None and root_analyzer is None:
        morph_disambiguator, morph_analyzer = _load_inprocess_camel_tools()

    term_specs = resolve_target_morph_specs(
        cleaned_terms,
        analyzer=morph_analyzer,
        disambiguator=morph_disambiguator,
    )
    term_norms = {t: normalize_arabic_root_key(t) for t in cleaned_terms}
    raw_by_term_group: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: defaultdict(list) for t in cleaned_terms}

    global_seq = 0
    for p_idx, p in enumerate(filtered_passages):
        # Muhaqqiq footnotes / variant apparatus must never leak into context windows or embeddings
        text = strip_muhaqqiq_footnotes(str(p.get("text") or ""))
        if not text:
            continue
        group_key = resolve_group_key(p, group_by)
        word_matches = list(_ARABIC_WORD_RE.finditer(text))
        if not word_matches:
            continue

        disambig_tokens: Optional[List[Dict[str, str]]] = None
        if precomputed_morph is not None and p_idx in precomputed_morph:
            disambig_tokens = precomputed_morph[p_idx]
        elif morph_disambiguator is not None:
            try:
                raw_tokens = [m.group(0) for m in word_matches]
                d_out = morph_disambiguator.disambiguate(raw_tokens)
                disambig_tokens = []
                for dw in d_out:
                    if getattr(dw, "analyses", None):
                        a = dw.analyses[0].analysis
                        disambig_tokens.append(
                            {
                                "lemma": _normalize_camel_lemma(str(a.get("lex") or "")),
                                "pos": str(a.get("pos") or "unk").lower(),
                                "root": _normalize_camel_root(str(a.get("root") or "")),
                            }
                        )
                    else:
                        disambig_tokens.append({"lemma": "", "pos": "unk", "root": ""})
            except Exception:
                disambig_tokens = None

        for w_idx, m in enumerate(word_matches):
            raw_tok = m.group(0)
            norm_tok = normalize_arabic_root_key(raw_tok)
            if len(norm_tok) < 2:
                continue

            tok_morph = (
                disambig_tokens[w_idx]
                if disambig_tokens is not None and w_idx < len(disambig_tokens)
                else None
            )
            analyzed_root = None
            if root_analyzer is not None:
                try:
                    ar_val = root_analyzer(raw_tok)
                    analyzed_root = normalize_arabic_root_key(ar_val) if ar_val else None
                except Exception:
                    analyzed_root = None

            for term in cleaned_terms:
                t_norm = term_norms[term]
                spec = term_specs[term]
                matched = False

                if tok_morph is not None:
                    tok_pos = str(tok_morph.get("pos") or "").lower()
                    tok_pg = _pos_group(tok_pos)
                    tok_lemma = _normalize_camel_lemma(str(tok_morph.get("lemma") or ""))
                    tok_root = _normalize_camel_root(str(tok_morph.get("root") or ""))
                    if tok_pg == "function":
                        matched = False
                    elif spec["match_mode"] == "root":
                        matched = bool(tok_root and tok_root in spec["roots"] and tok_pg in ("nominal", "verbal"))
                    else:
                        lemma_ok = bool(tok_lemma and tok_lemma in spec["lemmas"])
                        pos_ok = tok_pg in spec["pos_groups"]
                        root_ok = (not spec["roots"]) or (not tok_root) or (tok_root in spec["roots"])
                        nisbah_blocked = _is_nisbah_adjective_form(
                            raw_tok,
                            tok_lemma,
                            term,
                            tok_pos=tok_pos,
                            target_fine_pos=spec.get("fine_pos"),
                        )
                        matched = lemma_ok and pos_ok and root_ok and not nisbah_blocked
                elif analyzed_root is not None:
                    matched = analyzed_root == t_norm
                else:
                    matched = _strict_surface_lemma_match(raw_tok, term)

                if not matched:
                    continue

                win_start = max(0, m.start() - 160)
                win_end = min(len(text), m.end() + 160)
                window_text = text[win_start:win_end]
                char_start_win = m.start() - win_start
                char_end_win = m.end() - win_start
                # `context_window` keeps the ORIGINAL quoted text (consistent with drift_metrics.json);
                # the normalized-target variant is used only for embedding/pooling.
                emb_window_text = window_text
                emb_start_win = char_start_win
                emb_end_win = char_end_win
                if normalize_target_surface:
                    surf_norm = _normalize_target_surface_token(raw_tok)
                    if surf_norm:
                        emb_window_text = window_text[:char_start_win] + surf_norm + window_text[char_end_win:]
                        emb_end_win = emb_start_win + len(surf_norm)
                definiteness = _classify_token_definiteness(raw_tok, base_term=term)
                kwic_start = max(0, m.start() - 100)
                kwic_end = min(len(text), m.end() + 100)
                if kwic_start > 0:
                    sp_l = text.find(" ", kwic_start, m.start())
                    if sp_l != -1:
                        kwic_start = sp_l + 1
                if kwic_end < len(text):
                    sp_r = text.rfind(" ", m.end(), kwic_end)
                    if sp_r != -1:
                        kwic_end = sp_r
                kwic_snippet = (
                    text[kwic_start : m.start()]
                    + f"**{raw_tok}**"
                    + text[m.end() : kwic_end]
                ).strip()
                raw_by_term_group[term][group_key].append(
                    {
                        "term": term,
                        "matched_token": raw_tok,
                        "definiteness": definiteness,
                        "char_start_in_window": char_start_win,
                        "char_end_in_window": char_end_win,
                        "context_window": window_text,
                        "embedding_context_window": emb_window_text,
                        "embedding_char_start_in_window": emb_start_win,
                        "embedding_char_end_in_window": emb_end_win,
                        "kwic_snippet": kwic_snippet,
                        "group_key": group_key,
                        "book_id": p.get("book_id", ""),
                        "book_title": p.get("book_title", ""),
                        "volume": p.get("volume"),
                        "page": p.get("page"),
                        "citation": p.get("citation", ""),
                        "century_h": p.get("century_h"),
                        "death_ah": p.get("death_ah"),
                        "region": p.get("region", "unknown"),
                        "seq_index": global_seq,
                    }
                )
                global_seq += 1

    # Stratified round-robin sampling across group_keys so later books are never starved
    occ_by_term: Dict[str, List[Dict[str, Any]]] = {}
    for term in cleaned_terms:
        g_map = raw_by_term_group[term]
        g_keys = sorted(g_map.keys())
        selected: List[Dict[str, Any]] = []
        if g_keys:
            cursors = {gk: 0 for gk in g_keys}
            while len(selected) < max_occurrences_per_term:
                progressed = False
                for gk in g_keys:
                    if len(selected) >= max_occurrences_per_term:
                        break
                    cur = cursors[gk]
                    if cur < len(g_map[gk]):
                        selected.append(g_map[gk][cur])
                        cursors[gk] = cur + 1
                        progressed = True
                if not progressed:
                    break
        selected.sort(key=lambda r: int(r.get("seq_index", 0)))
        occ_by_term[term] = selected

    return occ_by_term


def compute_jsd(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray, eps: float = 1e-12) -> float:
    """Compute base-2 Jensen-Shannon Divergence in [0.0, 1.0] between two discrete distributions."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    if pa.size == 0 or qa.size == 0 or pa.shape != qa.shape:
        return 0.0
    pa = np.clip(pa, 0.0, None)
    qa = np.clip(qa, 0.0, None)
    ps, qs = float(pa.sum()), float(qa.sum())
    if ps <= 0.0 or qs <= 0.0:
        return 0.0
    pa = pa / ps
    qa = qa / qs
    m = 0.5 * (pa + qa)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > eps
        if not np.any(mask):
            return 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))

    jsd = 0.5 * _kl(pa, m) + 0.5 * _kl(qa, m)
    return float(max(0.0, min(1.0, jsd)))


def compute_cosine_drift(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine drift = 1 - cosine_similarity(vec_a, vec_b), clamped to [0.0, 2.0]."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    cos_sim = float(np.dot(a, b) / (na * nb))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return float(max(0.0, min(2.0, 1.0 - cos_sim)))


def _pca_2d(embeddings: np.ndarray) -> np.ndarray:
    """Deterministic 2D projection via SVD/PCA fallback when UMAP is unavailable or N is small."""
    n = embeddings.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32)
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k = min(2, vt.shape[0])
    proj = x @ vt[:k].T
    if k < 2:
        proj = np.hstack([proj, np.zeros((n, 2 - k), dtype=np.float64)])
    return proj.astype(np.float32)


def _kmeans_fallback(coords: np.ndarray, k: int, max_iter: int = 25, init: str = "spaced") -> np.ndarray:
    """Pure-numpy deterministic K-means fallback when HDBSCAN is unavailable or marks all points noise.

    `init="spaced"` picks evenly spaced rows (legacy); `init="farthest"` uses order-independent
    farthest-point seeding (robust to corpus/book ordering).
    """
    n = coords.shape[0]
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int32)
    x = coords.astype(np.float64)
    if init == "farthest":
        first = int(np.argmax(np.linalg.norm(x - x.mean(axis=0, keepdims=True), axis=1)))
        chosen = [first]
        min_d = np.linalg.norm(x - x[first], axis=1)
        while len(chosen) < k:
            nxt = int(np.argmax(min_d))
            if min_d[nxt] <= 1e-12:
                break
            chosen.append(nxt)
            min_d = np.minimum(min_d, np.linalg.norm(x - x[nxt], axis=1))
        k = len(chosen)
        centers = x[chosen].copy()
    else:
        # Deterministic spaced initialization
        idx = np.linspace(0, n - 1, k, dtype=int)
        centers = coords[idx].astype(np.float64).copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            pts = x[labels == ci]
            if len(pts) > 0:
                centers[ci] = pts.mean(axis=0)
    return labels


def _merge_similar_sense_clusters(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cos_threshold: float = 0.85,
) -> np.ndarray:
    """Agglomeratively merge sense clusters whose embedding centroids have cosine similarity >= cos_threshold."""
    out = np.asarray(labels, dtype=np.int32).copy()
    embs = np.asarray(embeddings, dtype=np.float64)
    if out.size == 0 or embs.shape[0] != out.size:
        return out

    while True:
        cids = sorted({int(c) for c in out if int(c) >= 0})
        if len(cids) <= 1:
            break
        centroids: Dict[int, np.ndarray] = {}
        for cid in cids:
            vec = embs[out == cid].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            centroids[cid] = vec / norm if norm > 1e-12 else vec

        best_pair: Optional[Tuple[float, int, int]] = None
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                sim = float(np.dot(centroids[cids[i]], centroids[cids[j]]))
                if sim >= cos_threshold and (best_pair is None or sim > best_pair[0]):
                    best_pair = (sim, cids[i], cids[j])
        if best_pair is None:
            break
        _, keep_cid, drop_cid = best_pair
        out[out == drop_cid] = keep_cid

    # Relabel non-negative cluster IDs contiguously 0..K-1
    final_cids = sorted({int(c) for c in out if int(c) >= 0})
    remap = {old: new for new, old in enumerate(final_cids)}
    for idx in range(out.size):
        if out[idx] >= 0:
            out[idx] = remap[int(out[idx])]
    return out


def _cosine_silhouette(normed: np.ndarray, labels: np.ndarray) -> float:
    """Mean cosine silhouette on L2-normalized vectors (pure numpy; sklearn not required)."""
    ids = sorted({int(c) for c in labels if int(c) >= 0})
    if len(ids) < 2 or normed.shape[0] < 3:
        return -1.0
    dist = np.clip(1.0 - normed @ normed.T, 0.0, 2.0)
    lab = np.asarray(labels)
    scores: List[float] = []
    for i in range(normed.shape[0]):
        own = lab == lab[i]
        own_n = int(own.sum())
        if own_n <= 1:
            scores.append(0.0)
            continue
        a = float(dist[i, own].sum() / (own_n - 1))
        b = min(float(dist[i, lab == cid].mean()) for cid in ids if cid != int(lab[i]))
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(scores))


def _center_and_normalize(embs: np.ndarray) -> np.ndarray:
    """Mean-center and L2-normalize contextual embeddings (isotropy correction for BERT cones)."""
    arr = np.asarray(embs, dtype=np.float64)
    if arr.shape[0] <= 1:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms > 1e-8, norms, 1.0)
    centered = arr - arr.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if float(np.max(norms)) <= 1e-8:
        raw_norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(raw_norms > 1e-8, raw_norms, 1.0)
    return centered / np.where(norms > 1e-8, norms, 1.0)


def _calibrated_cosine_kmeans(
    embs: np.ndarray,
    eff_min: int,
    min_silhouette: float = CALIBRATED_KMEANS_MIN_SILHOUETTE,
) -> Tuple[Optional[Tuple[float, int, np.ndarray]], float]:
    """Calibrated cosine K-means (k=2..4) used when HDBSCAN (eom + leaf) still collapses to <= 1 sense.

    Mean-centers embeddings first to correct BERT anisotropy so distinct senses in a narrow cone
    remain separable, while uniform/single-sense blobs still fail `min_silhouette`.
    Always returns `(best, best_seen_silhouette)` with numeric `best_seen_silhouette` whenever
    any valid k-way partition is evaluated.
    """
    n = int(embs.shape[0])
    centered_normed = _center_and_normalize(embs)
    min_size = max(2, min(eff_min, n // 10))
    max_k = max(2, min(4, n // max(3, min(eff_min, 5))))
    best: Optional[Tuple[float, int, np.ndarray]] = None
    best_seen: Optional[float] = None
    for k in range(2, max_k + 1):
        cand = _kmeans_fallback(centered_normed, k=k, init="farthest")
        if len({int(c) for c in cand}) < 2:
            continue
        raw_sil = _cosine_silhouette(centered_normed, cand)
        if best_seen is None or raw_sil > best_seen:
            best_seen = raw_sil
        # Guard against splitting a tight single-sense blob (raw cosine > 0.985), while preserving
        # genuinely distinct senses inside an anisotropic BERT cone (raw cosine ~0.80..0.98).
        merged = _merge_similar_sense_clusters(embs, cand, cos_threshold=0.985)
        merged = _merge_similar_sense_clusters(centered_normed.astype(np.float32), merged, cos_threshold=0.90)
        ids = sorted({int(c) for c in merged if int(c) >= 0})
        if len(ids) < 2:
            continue
        if min(int(np.sum(merged == cid)) for cid in ids) < min_size:
            continue
        sil = _cosine_silhouette(centered_normed, merged)
        if best_seen is None or sil > best_seen:
            best_seen = sil
        if sil >= min_silhouette and (best is None or sil > best[0]):
            best = (sil, k, merged)
    return best, (0.0 if best_seen is None else float(best_seen))


def reduce_and_cluster_senses(
    embeddings: np.ndarray,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    use_umap: bool = True,
    use_hdbscan: bool = True,
    explicit_min_cluster_size: bool = False,
    cluster_selection_method: str = DEFAULT_CLUSTER_SELECTION_METHOD,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Reduce contextual token vectors to 2D (UMAP -> PCA fallback) and induce senses (HDBSCAN -> fallback).

    Small-sample guarantee:
    - If N == 0: returns empty arrays.
    - If N < max(4, min_cluster_size): skips UMAP/HDBSCAN, uses PCA 2D and assigns single cluster 0
      with `fallback_reason="small_sample"`.
    - `cluster_selection_method`: `"auto"` (default: try `"eom"` first; if `num_senses < 2` and `n >= 40`,
      automatically fallback to `"leaf"` and record `"hdbscan_method_used": "leaf_fallback"`), `"eom"`, or `"leaf"`.
    """
    req_method = str(cluster_selection_method or DEFAULT_CLUSTER_SELECTION_METHOD).lower().strip()
    if req_method not in VALID_CLUSTER_SELECTION_METHODS:
        raise ValueError(
            f"cluster_selection_method tidak valid: '{req_method}'. "
            f"Pilihan: {', '.join(VALID_CLUSTER_SELECTION_METHODS)}."
        )

    embs = np.asarray(embeddings, dtype=np.float32)
    n = embs.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32), {
            "reducer": "none",
            "clusterer": "none",
            "cluster_selection_method": req_method,
            "hdbscan_method_used": "none",
            "fallback_reason": "empty",
        }

    user_min = max(2, int(min_cluster_size))
    if explicit_min_cluster_size:
        eff_min = user_min
    else:
        adaptive_min = max(2, user_min, int(0.03 * n))
        if n < 50:
            adaptive_min = max(2, min(user_min, max(2, n // 6)))
        elif n >= 300:
            adaptive_min = max(adaptive_min, 12)
        eff_min = adaptive_min
    if n < max(4, eff_min):
        coords = _pca_2d(embs)
        labels = np.zeros(n, dtype=np.int32)
        return coords, labels, {
            "reducer": "pca_fallback",
            "clusterer": "single_cluster_fallback",
            "cluster_selection_method": req_method,
            "hdbscan_method_used": "none",
            "fallback_reason": "small_sample",
            "n_samples": n,
            "min_cluster_size": eff_min,
        }

    reducer_used = "pca_fallback"
    coords = None
    if use_umap:
        try:
            import umap  # type: ignore[import-not-found]

            n_neighbors = min(15, max(2, n // 3))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric="cosine",
                random_state=42,
            )
            coords = np.asarray(reducer.fit_transform(embs), dtype=np.float32)
            reducer_used = "umap"
        except Exception:
            coords = None
    if coords is None:
        coords = _pca_2d(embs)

    clusterer_used = "kmeans_fallback"
    cluster_selection_used = req_method if req_method in ("eom", "leaf") else "eom"
    hdbscan_method_used = "none"
    fallback_reason: Optional[str] = None
    labels: Optional[np.ndarray] = None

    if use_hdbscan:
        def _run_hdbscan_impl(cls_obj: Any, backend_name: str, mcs: int, method: str, eps: float) -> Tuple[Optional[np.ndarray], Optional[str], str]:
            try:
                kw: Dict[str, Any] = {
                    "min_cluster_size": mcs,
                    "cluster_selection_method": method,
                    "cluster_selection_epsilon": eps,
                }
                if backend_name == "hdbscan":
                    kw["metric"] = "euclidean"
                cl = cls_obj(**kw)
                raw = np.asarray(cl.fit_predict(coords), dtype=np.int32)
                nn = int(np.sum(raw >= 0))
                nc = len({int(x) for x in raw if int(x) >= 0})
                if nn > 0 and not (n < 50 and (nn / n < 0.6 or nc < 2)):
                    return raw, None, method
                return raw, ("hdbscan_small_sample_high_noise" if nn > 0 else "hdbscan_all_noise"), method
            except Exception:
                return None, "hdbscan_unavailable", method

        def _count_senses_after_merge(raw_arr: Optional[np.ndarray]) -> int:
            if raw_arr is None:
                return 0
            merged = _merge_similar_sense_clusters(embs, raw_arr, cos_threshold=0.90)
            return len({int(x) for x in merged if int(x) >= 0})

        hdb_cls: Any = None
        hdb_backend = ""
        try:
            import hdbscan  # type: ignore[import-not-found]

            hdb_cls = hdbscan.HDBSCAN
            hdb_backend = "hdbscan"
        except Exception:
            try:
                from sklearn.cluster import HDBSCAN as SkHDBSCAN  # type: ignore[import-not-found]

                hdb_cls = SkHDBSCAN
                hdb_backend = "sklearn_hdbscan"
            except Exception:
                fallback_reason = "hdbscan_unavailable"

        if hdb_cls is not None:
            init_method = "leaf" if req_method == "leaf" else "eom"
            if init_method == "leaf":
                init_eps = 0.0
            else:
                init_eps = 0.15 if n < 50 else (0.25 if (explicit_min_cluster_size and eff_min <= 5) else 0.18)
            raw_labels, f_reason, cluster_selection_used = _run_hdbscan_impl(
                hdb_cls, hdb_backend, eff_min, init_method, init_eps
            )
            hdbscan_method_used = init_method
            raw_valid_clusters = (
                len({int(x) for x in raw_labels if int(x) >= 0})
                if (f_reason is None and raw_labels is not None)
                else 0
            )
            n_clusters = _count_senses_after_merge(raw_labels) if f_reason is None else 0

            # In "auto" mode, fallback from "eom" -> "leaf" when valid clusters < 2 (or merged senses < 2) and n >= 40
            if req_method == "auto" and n >= AUTO_LEAF_FALLBACK_MIN_OCCURRENCES and (raw_valid_clusters < 2 or n_clusters < 2):
                leaf_candidates = [eff_min]
                if not explicit_min_cluster_size and user_min < eff_min:
                    leaf_candidates.append(user_min)
                best_leaf: Optional[Tuple[int, int, int, np.ndarray]] = None
                for cand_mcs in leaf_candidates:
                    leaf_labels, leaf_reason, _ = _run_hdbscan_impl(hdb_cls, hdb_backend, cand_mcs, "leaf", 0.0)
                    leaf_raw_clusters = (
                        len({int(x) for x in leaf_labels if int(x) >= 0})
                        if (leaf_reason is None and leaf_labels is not None)
                        else 0
                    )
                    leaf_clusters = _count_senses_after_merge(leaf_labels) if leaf_reason is None else 0
                    if leaf_reason is None and leaf_labels is not None:
                        if best_leaf is None or (leaf_clusters, leaf_raw_clusters) > (best_leaf[0], best_leaf[1]):
                            best_leaf = (leaf_clusters, leaf_raw_clusters, cand_mcs, leaf_labels)
                        if leaf_clusters >= 2:
                            break
                if best_leaf is not None:
                    _, _, cand_mcs, leaf_labels = best_leaf
                    raw_labels = leaf_labels
                    f_reason = None
                    eff_min = cand_mcs
                    cluster_selection_used = "leaf_fallback"
                    hdbscan_method_used = "leaf_fallback"
                    fallback_reason = "eom_single_cluster_collapse"

            if f_reason is None and raw_labels is not None:
                labels = raw_labels
                clusterer_used = hdb_backend
            else:
                fallback_reason = f_reason
                hdbscan_method_used = "none"

    if labels is None:
        if n < eff_min * 2:
            labels = np.zeros(n, dtype=np.int32)
            clusterer_used = "single_cluster_fallback"
            fallback_reason = fallback_reason or "insufficient_for_split"
        else:
            # Cosine-space K-means with silhouette check for small samples
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            normed = embs / np.where(norms > 1e-8, norms, 1.0)
            best_k_labels = None
            best_sil = -1.0
            max_k = max(2, min(5, n // max(2, eff_min)))
            for k in range(2, max_k + 1):
                cand = _kmeans_fallback(normed, k=k)
                if len(set(cand.tolist())) < 2:
                    continue
                try:
                    from sklearn.metrics import silhouette_score  # type: ignore[import-not-found]

                    sil = float(silhouette_score(normed, cand, metric="cosine"))
                except Exception:
                    sil = 0.2
                if sil > best_sil:
                    best_sil = sil
                    best_k_labels = cand
            if best_k_labels is not None and best_sil >= 0.10:
                labels = best_k_labels
                clusterer_used = "cosine_kmeans_silhouette"
            else:
                labels = np.zeros(n, dtype=np.int32)
                clusterer_used = "single_cluster_fallback"
                fallback_reason = fallback_reason or "low_silhouette_single_sense"

    labels = _merge_similar_sense_clusters(embs, labels, cos_threshold=0.90)

    calibrated_meta: Dict[str, Any] = {
        "calibrated_fallback": bool(
            clusterer_used == "cosine_kmeans_silhouette"
            and len({int(x) for x in labels if int(x) >= 0}) >= 2
        )
    }
    if (
        req_method == "auto"
        and n >= CALIBRATED_KMEANS_MIN_OCCURRENCES
        and clusterer_used in ("hdbscan", "sklearn_hdbscan", "single_cluster_fallback", "cosine_kmeans_silhouette")
        and len({int(x) for x in labels if int(x) >= 0}) <= 1
    ):
        best_cal, best_seen_sil = _calibrated_cosine_kmeans(embs, eff_min)
        if best_cal is not None:
            cal_sil, cal_k, cal_labels = best_cal
            labels = cal_labels
            clusterer_used = "cosine_kmeans_silhouette"
            fallback_reason = (
                "hdbscan_leaf_collapse_kmeans_fallback"
                if hdbscan_method_used == "leaf_fallback"
                else "hdbscan_eom_collapse_kmeans_fallback"
            )
            calibrated_meta = {"calibrated_fallback": True, "silhouette_score": round(float(cal_sil), 4), "kmeans_k": cal_k}
        else:
            fallback_reason = fallback_reason or "hdbscan_single_cluster_low_silhouette"
            calibrated_meta = {
                "calibrated_fallback": False,
                "silhouette_score": round(float(best_seen_sil), 4),
            }

    if "silhouette_score" not in calibrated_meta or calibrated_meta["silhouette_score"] is None:
        valid_ids = {int(x) for x in labels if int(x) >= 0}
        if len(valid_ids) >= 2:
            centered_normed = _center_and_normalize(embs)
            sil_val = _cosine_silhouette(centered_normed, labels)
            calibrated_meta["silhouette_score"] = round(float(sil_val), 4)
        else:
            calibrated_meta["silhouette_score"] = 0.0

    return coords, labels, {
        "reducer": reducer_used,
        "clusterer": clusterer_used,
        "cluster_selection_method": cluster_selection_used,
        "hdbscan_method_used": hdbscan_method_used,
        "fallback_reason": fallback_reason,
        "n_samples": n,
        "min_cluster_size": eff_min,
        "explicit_min_cluster_size": explicit_min_cluster_size,
        **calibrated_meta,
    }


def _group_sort_key(group_key: str, group_by: str) -> Tuple[int, str]:
    if group_by == "century":
        m = re.match(r"^(\d+)H$", group_key)
        if m:
            return (int(m.group(1)), group_key)
        return (9999, group_key)
    return (0, group_key)


def compute_term_drift_and_awwal_istimal(
    term: str,
    occurrences: Sequence[Dict[str, Any]],
    embeddings: np.ndarray,
    labels: np.ndarray,
    coords_2d: np.ndarray,
    group_by: str = DEFAULT_GROUP_BY,
    extra_book_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate sense clusters, compute inter-group JSD & Cosine Drift, and record awwal isti'mal."""
    n = len(occurrences)
    cluster_rows: List[Dict[str, Any]] = []
    if n == 0:
        return cluster_rows, {
            "term": term,
            "total_occurrences": 0,
            "num_senses": 0,
            "valid_pairs": 0,
            "groups": [],
            "pairwise_drift": [],
            "max_jsd": None,
            "mean_jsd": None,
            "max_cosine_drift": None,
            "cluster_morphology": [],
            "awwal_istimal": [],
        }

    unique_senses = sorted({int(x) for x in labels if int(x) >= 0})
    if not unique_senses:
        unique_senses = [-1]
    sense_to_idx = {sid: idx for idx, sid in enumerate(unique_senses)}

    by_group: Dict[str, List[int]] = defaultdict(list)
    by_sense: Dict[int, List[int]] = defaultdict(list)

    resolved_dates: List[Tuple[Optional[int], Optional[int]]] = []
    for i, occ in enumerate(occurrences):
        sid = int(labels[i])
        by_group[occ["group_key"]].append(i)
        by_sense[sid].append(i)
        occ_dah, occ_ch = _resolve_chronological_metadata(occ, extra_book_meta=extra_book_meta)
        resolved_dates.append((occ_dah, occ_ch))
        definiteness = str(occ.get("definiteness") or _classify_token_definiteness(str(occ.get("matched_token") or ""), base_term=term))
        cluster_rows.append(
            {
                "term": term,
                "sense_id": sid,
                "matched_token": occ["matched_token"],
                "definiteness": definiteness,
                "group_key": occ["group_key"],
                "book_id": occ["book_id"],
                "book_title": occ["book_title"],
                "citation": occ["citation"],
                "century_h": occ_ch,
                "death_ah": occ_dah,
                "region": occ.get("region", "unknown"),
                "umap_x": round(float(coords_2d[i, 0]), 5),
                "umap_y": round(float(coords_2d[i, 1]), 5),
                "context_window": occ["context_window"],
            }
        )

    group_min_date: Dict[str, Tuple[int, int]] = {}
    for g, idxs in by_group.items():
        deaths = [resolved_dates[i][0] for i in idxs if resolved_dates[i][0] is not None]
        cents = [resolved_dates[i][1] for i in idxs if resolved_dates[i][1] is not None]
        group_min_date[g] = (min(deaths) if deaths else 999999, min(cents) if cents else 9999)

    chronological_verified = all(
        group_min_date[g][0] < 999999 or group_min_date[g][1] < 9999 for g in by_group
    )
    missing_chrono_groups = [
        g for g in sorted(by_group.keys())
        if group_min_date[g][0] >= 999999 and group_min_date[g][1] >= 9999
    ]
    if group_by == "century":
        ordered_groups = sorted(by_group.keys(), key=lambda g: _group_sort_key(g, group_by))
    else:
        ordered_groups = sorted(
            by_group.keys(),
            key=lambda g: (group_min_date[g][0], group_min_date[g][1], g),
        )
    group_dists: Dict[str, np.ndarray] = {}
    group_centroids: Dict[str, np.ndarray] = {}
    group_summaries: List[Dict[str, Any]] = []

    for g in ordered_groups:
        idxs = by_group[g]
        dist = np.zeros(len(unique_senses), dtype=np.float64)
        clustered_n = 0
        noise_n = 0
        for i in idxs:
            sid = int(labels[i])
            if sid < 0:
                noise_n += 1
            else:
                clustered_n += 1
            if sid in sense_to_idx:
                dist[sense_to_idx[sid]] += 1.0
        if dist.sum() == 0.0:
            dist[:] = 1.0 / len(unique_senses)
        else:
            dist /= dist.sum()
        group_dists[g] = dist
        centroid = embeddings[idxs].mean(axis=0)
        group_centroids[g] = centroid
        g_death = group_min_date[g][0] if group_min_date[g][0] < 999999 else None
        g_cent = group_min_date[g][1] if group_min_date[g][1] < 9999 else None
        group_summaries.append(
            {
                "group_key": g,
                "count": len(idxs),
                "total_count": len(idxs),
                "clustered_count": clustered_n,
                "noise_count": noise_n,
                "low_sample_size": len(idxs) < MIN_GROUP_SAMPLE_SIZE,
                "death_ah": g_death,
                "century_h": g_cent,
                "sense_distribution": {str(sid): round(float(dist[sense_to_idx[sid]]), 4) for sid in unique_senses},
            }
        )

    pairwise_drift: List[Dict[str, Any]] = []
    if group_by == "century":
        # Consecutive chronological transitions
        pairs = [(ordered_groups[i - 1], ordered_groups[i]) for i in range(1, len(ordered_groups))]
    else:
        # Pairwise comparisons across books/regions (chronologically ordered, capped at 45 pairs)
        pairs = [
            (ordered_groups[i], ordered_groups[j])
            for i in range(len(ordered_groups))
            for j in range(i + 1, len(ordered_groups))
        ][:45]

    for g1, g2 in pairs:
        jsd = compute_jsd(group_dists[g1], group_dists[g2])
        cos_d = compute_cosine_drift(group_centroids[g1], group_centroids[g2])
        g1_has_chrono = group_min_date[g1][0] < 999999 or group_min_date[g1][1] < 9999
        g2_has_chrono = group_min_date[g2][0] < 999999 or group_min_date[g2][1] < 9999
        pair_chrono_ok = g1_has_chrono and g2_has_chrono
        pairwise_drift.append(
            {
                "from_group": g1,
                "to_group": g2,
                "comparison_type": "diachronic" if pair_chrono_ok else "unordered_comparison",
                "unordered_comparison": not pair_chrono_ok,
                "direction": f"{g1} -> {g2}" if pair_chrono_ok else f"{g1} <-> {g2}",
                "jsd": round(jsd, 6),
                "cosine_drift": round(cos_d, 6),
                "low_sample_size": len(by_group[g1]) < MIN_GROUP_SAMPLE_SIZE or len(by_group[g2]) < MIN_GROUP_SAMPLE_SIZE,
            }
        )

    # Awwal isti'mal (first attested occurrence) & ma'rifah/nakirah morphology per sense cluster
    awwal_istimal: List[Dict[str, Any]] = []
    cluster_morphology: List[Dict[str, Any]] = []
    for sid in sorted(by_sense.keys()):
        if sid < 0 and len(by_sense) > 1:
            continue
        idxs = by_sense[sid]
        earliest_idx = min(
            idxs,
            key=lambda i: (
                resolved_dates[i][0] if resolved_dates[i][0] is not None else 999999,
                resolved_dates[i][1] if resolved_dates[i][1] is not None else 9999,
                occurrences[i].get("seq_index", i),
            ),
        )
        eo = occurrences[earliest_idx]
        eo_dah, eo_ch = resolved_dates[earliest_idx]
        marifah_n = sum(
            1
            for i in idxs
            if (occurrences[i].get("definiteness") or _classify_token_definiteness(str(occurrences[i].get("matched_token") or ""), base_term=term)) == "marifah"
        )
        nakirah_n = len(idxs) - marifah_n
        marifah_ratio = round(marifah_n / max(1, len(idxs)), 4)
        nakirah_ratio = round(nakirah_n / max(1, len(idxs)), 4)
        morph_bias = len(idxs) >= MIN_GROUP_SAMPLE_SIZE and max(marifah_ratio, nakirah_ratio) >= 0.85
        cluster_morphology.append(
            {
                "sense_id": sid,
                "cluster_size": len(idxs),
                "marifah_count": marifah_n,
                "nakirah_count": nakirah_n,
                "marifah_ratio": marifah_ratio,
                "nakirah_ratio": nakirah_ratio,
                "morphological_bias_warning": morph_bias,
            }
        )
        top_tokens = [tok for tok, _ in Counter(occurrences[i]["matched_token"] for i in idxs).most_common(5)]
        kwic_ctx = eo.get("kwic_snippet")
        if not kwic_ctx:
            cw = str(eo.get("context_window") or "")
            s0 = int(eo.get("char_start_in_window") or 0)
            e0 = int(eo.get("char_end_in_window") or s0)
            tok = str(eo.get("matched_token") or "")
            if tok and 0 <= s0 < e0 <= len(cw):
                lo = max(0, s0 - 100)
                hi = min(len(cw), e0 + 100)
                kwic_ctx = cw[lo:s0] + f"**{cw[s0:e0]}**" + cw[e0:hi]
            else:
                kwic_ctx = cw[:240]
        awwal_istimal.append(
            {
                "sense_id": sid,
                "cluster_size": len(idxs),
                "top_surface_forms": top_tokens,
                "first_group": eo["group_key"],
                "first_book": eo["book_title"],
                "first_volume": eo.get("volume"),
                "first_page": eo.get("page"),
                "first_century_h": eo_ch,
                "first_death_ah": eo_dah,
                "first_citation": eo["citation"],
                "first_context": kwic_ctx[:260],
                "marifah_count": marifah_n,
                "nakirah_count": nakirah_n,
                "marifah_ratio": marifah_ratio,
                "nakirah_ratio": nakirah_ratio,
                "morphological_bias_warning": morph_bias,
            }
        )

    valid_pairs = [p for p in pairwise_drift if not p["low_sample_size"]]
    jsds = [p["jsd"] for p in valid_pairs]
    cos_ds = [p["cosine_drift"] for p in valid_pairs]
    chrono_warn = (
        None
        if chronological_verified
        else (
            "PERINGATAN KERAS: Metadata kronologis (death_ah/century_h) kosong pada grup: "
            + ", ".join(missing_chrono_groups[:10])
            + "; urutan grup tidak dijamin kronologis."
        )
    )
    return cluster_rows, {
        "term": term,
        "total_occurrences": n,
        "num_senses": len([s for s in unique_senses if s >= 0]),
        "valid_pairs": len(valid_pairs),
        "chronological_order_verified": chronological_verified,
        "chronological_warning": chrono_warn,
        "noise_count": int(np.sum(labels < 0)),
        "min_group_sample_size": MIN_GROUP_SAMPLE_SIZE,
        "excluded_low_sample_pairs": len(pairwise_drift) - len(valid_pairs),
        "groups": group_summaries,
        "pairwise_drift": pairwise_drift,
        "cluster_morphology": cluster_morphology,
        "max_jsd": round(max(jsds), 6) if jsds else None,
        "mean_jsd": round(float(np.mean(jsds)), 6) if jsds else None,
        "max_cosine_drift": round(max(cos_ds), 6) if cos_ds else None,
        "awwal_istimal": awwal_istimal,
    }


_CAMEL_MORPH_WORKER = r'''
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
camel_dir = Path(cfg["camel_cache_dir"])
os.environ["CAMEL_TOOLS_DATA"] = str(camel_dir)
camel_dir.mkdir(parents=True, exist_ok=True)

venv_camel_data = Path(sys.executable).parent / ("camel_data.exe" if os.name == "nt" else "camel_data")
camel_data_bin = str(venv_camel_data) if venv_camel_data.exists() else shutil.which("camel_data")
if camel_data_bin and not any(camel_dir.rglob("*")):
    try:
        subprocess.run([camel_data_bin, "-i", "morphology-db-msa-r13"], check=False)
        subprocess.run([camel_data_bin, "-i", "disambig-mle-calima-msa-r13"], check=False)
    except Exception:
        pass

from camel_tools.disambig.mle import MLEDisambiguator

disambig = MLEDisambiguator.pretrained("calima-msa-r13")
passages = json.loads(Path(cfg["passages_path"]).read_text(encoding="utf-8"))
_WORD_RE = re.compile(r"[\u0621-\u064A\u064B-\u065F\u0670\u0640]+")
_TASHKIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

def _norm(s):
    s = _TASHKIL_RE.sub("", s or "")
    s = re.sub(r"[إأآٱ]", "ا", s).replace("ى", "ي")
    return s.strip()

out_map = {}
for idx_str, text in passages.items():
    toks = [m.group(0) for m in _WORD_RE.finditer(text)]
    if not toks:
        continue
    d_out = disambig.disambiguate(toks)
    res = []
    for dw in d_out:
        if dw.analyses:
            a = dw.analyses[0].analysis
            lex = re.sub(r"_\d+$", "", str(a.get("lex") or ""))
            res.append({
                "lemma": _norm(lex),
                "pos": str(a.get("pos") or "unk").lower(),
                "root": _norm(str(a.get("root") or "").replace(".", "")),
            })
        else:
            res.append({"lemma": "", "pos": "unk", "root": ""})
    out_map[idx_str] = res

Path(cfg["out_json"]).write_text(json.dumps(out_map, ensure_ascii=False), encoding="utf-8")
'''


def _disambiguate_passages_camel_subprocess(
    passages: Sequence[Dict[str, Any]],
    camel_cache_dir: Path,
) -> Optional[Dict[int, List[Dict[str, str]]]]:
    """Run CAMeL Tools MLEDisambiguator in isolated recipe venv when not available in-process."""
    if not passages:
        return {}
    try:
        constraints = Path("/tmp/colab_hub/recipes/constraints/lab_morphology_semantics.txt")
        py_bin = ensure_recipe_venv(
            "lab_morphology_semantics",
            packages=["camel-tools"],
            constraints_path=constraints if constraints.exists() else None,
            system_site_packages=True,
        )
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            worker_py = tdir / "camel_morph_worker.py"
            worker_py.write_text(_CAMEL_MORPH_WORKER, encoding="utf-8")
            passages_path = tdir / "passages.json"
            passages_path.write_text(
                json.dumps({str(i): str(p.get("text") or "") for i, p in enumerate(passages)}, ensure_ascii=False),
                encoding="utf-8",
            )
            out_json = tdir / "morph_out.json"
            cfg_path = tdir / "cfg.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "camel_cache_dir": str(camel_cache_dir),
                        "passages_path": str(passages_path),
                        "out_json": str(out_json),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            res = subprocess.run([str(py_bin), str(worker_py), str(cfg_path)], capture_output=True, text=True, check=False)
            if res.returncode != 0 or not out_json.exists():
                return None
            raw = json.loads(out_json.read_text(encoding="utf-8"))
            return {int(k): v for k, v in raw.items()}
    except Exception:
        return None


_EXTRACT_WORKER = r'''
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf_cache = cfg.get("hf_cache_dir")
if hf_cache:
    os.environ["HF_HOME"] = hf_cache
    hub_dir = Path(hf_cache) / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ.pop("TRANSFORMERS_CACHE", None)

model_name = cfg["model_name"]
occurrences = json.loads(Path(cfg["occ_path"]).read_text(encoding="utf-8"))
batch_size = int(cfg.get("batch_size") or 32)

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
model.to(device)
model.eval()
if device == "cuda":
    model.half()

mask_target_surface = bool(cfg.get("mask_target_surface", True))
mask_tok = getattr(tokenizer, "mask_token", None) or "[MASK]"

all_vecs = []
for start in range(0, len(occurrences), batch_size):
    batch = occurrences[start : start + batch_size]
    texts = []
    eff_spans = []
    for o in batch:
        cw = str(o.get("embedding_context_window") or o["context_window"])
        cs = int(o.get("embedding_char_start_in_window", o["char_start_in_window"]))
        ce = int(o.get("embedding_char_end_in_window", o["char_end_in_window"]))
        if mask_target_surface and mask_tok and 0 <= cs < ce <= len(cw):
            cw = cw[:cs] + mask_tok + cw[ce:]
            ce = cs + len(mask_tok)
        texts.append(cw)
        eff_spans.append((cs, ce))
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets_batch = enc.pop("offset_mapping").tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        # Average last 4 transformer hidden layers
        last4 = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)  # (B, T, H)
        last4 = last4.float().cpu().numpy()

    for b_idx, (c_start, c_end) in enumerate(eff_spans):
        offsets = offsets_batch[b_idx]
        span_indices = [
            ti for ti, (s, e) in enumerate(offsets)
            if e > s and not (e <= c_start or s >= c_end)
        ]
        if span_indices:
            vec = last4[b_idx, span_indices, :].mean(axis=0)
        else:
            non_spec = [ti for ti, (s, e) in enumerate(offsets) if e > s]
            vec = last4[b_idx, non_spec, :].mean(axis=0) if non_spec else last4[b_idx, 0, :]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        all_vecs.append(vec.astype(np.float32))

arr = np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)
np.save(cfg["out_npy"], arr)
'''


def _extract_contextual_embeddings_gpu(
    occurrences: List[Dict[str, Any]],
    model_name: str,
    hf_cache_dir: Path,
    *,
    mask_target_surface: bool = True,
) -> np.ndarray:
    if not occurrences:
        return np.zeros((0, 768), dtype=np.float32)

    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_morphology_semantics.txt")
    py_bin = ensure_recipe_venv(
        "lab_morphology_semantics",
        packages=[
            "transformers",
            "umap-learn",
            "hdbscan",
            "scikit-learn",
            "polars",
            "pyarrow",
            "matplotlib",
            "arabic-reshaper",
            "python-bidi",
            "adjustText",
            "fpdf2",
            "uharfbuzz",
        ],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "diachronic_extract.py"
        worker_py.write_text(_EXTRACT_WORKER, encoding="utf-8")
        occ_path = tdir / "occurrences.json"
        occ_path.write_text(json.dumps(occurrences, ensure_ascii=False), encoding="utf-8")
        out_npy = tdir / "vecs.npy"
        cfg_path = tdir / "cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "hf_cache_dir": str(hf_cache_dir),
                    "occ_path": str(occ_path),
                    "out_npy": str(out_npy),
                    "batch_size": 32,
                    "mask_target_surface": bool(mask_target_surface),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        worker_env = dict(os.environ)
        hub_dir = Path(hf_cache_dir) / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        worker_env["HF_HOME"] = str(hf_cache_dir)
        worker_env["HF_HUB_CACHE"] = str(hub_dir)
        worker_env["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
        worker_env.pop("TRANSFORMERS_CACHE", None)
        res = subprocess.run([str(py_bin), str(worker_py), str(cfg_path)], env=worker_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-3000:]
            raise RuntimeError(f"Meja E CAMeLBERT extraction gagal (exit {res.returncode}):\n{tail}")
        return np.load(out_npy)


def _write_parquet(rows: List[Dict[str, Any]], path: Path) -> bool:
    safe_rows = rows or [
        {
            "term": "",
            "sense_id": -1,
            "matched_token": "",
            "group_key": "",
            "book_id": "",
            "book_title": "",
            "citation": "",
            "century_h": None,
            "death_ah": None,
            "region": "",
            "umap_x": 0.0,
            "umap_y": 0.0,
            "context_window": "",
        }
    ]
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(safe_rows).write_parquet(path)
        return True
    except Exception:
        pass
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pq.write_table(pa.Table.from_pylist(safe_rows), path)
        return True
    except Exception:
        path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
        return False


def _render_diachronic_chart(
    all_cluster_rows: List[Dict[str, Any]],
    term_metrics: List[Dict[str, Any]],
    output_dir: Path,
    *,
    cache_dir: Optional[Path] = None,
    report_progress: Any = None,
) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log_plot_failure("lab_diachronic_lexicon.import_matplotlib", exc, report_progress=report_progress)
        return None

    try:
        configure_arabic_matplotlib(cache_dir=cache_dir)

        def _umap_primary_key(m: Dict[str, Any]) -> Tuple[int, int, float, int]:
            ns = int(m.get("num_senses") or 0)
            if ns == 0:
                t_name = m.get("term")
                ns = len({int(r["sense_id"]) for r in all_cluster_rows if r.get("term") == t_name and int(r.get("sense_id", -1)) >= 0})
            has_multi = 1 if ns >= 2 else 0
            max_jsd_v = float(m["max_jsd"]) if m.get("max_jsd") is not None else -1.0
            total_occ_v = int(m.get("total_occurrences") or 0)
            return (has_multi, ns, max_jsd_v, total_occ_v)

        primary = max(term_metrics, key=_umap_primary_key, default=None)
        p_rows_pre = [r for r in all_cluster_rows if primary and r["term"] == primary["term"]] if primary else []
        non_noise_pre = sorted({int(r["sense_id"]) for r in p_rows_pre if int(r["sense_id"]) >= 0})
        many_senses = len(non_noise_pre) > 8
        fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8) if many_senses else (13.0, 5.6), dpi=200)

        # Left: UMAP scatter of the primary (most frequent) term's induced senses (discrete legend + gray noise -1)
        if primary and primary["total_occurrences"] > 0:
            p_term = primary["term"]
            p_rows = p_rows_pre
            cmap = plt.get_cmap("tab10")
            unique_sids = sorted({int(r["sense_id"]) for r in p_rows})
            non_noise_sids = [sid for sid in unique_sids if sid >= 0]
            sid_counts = {sid: sum(1 for r in p_rows if int(r["sense_id"]) == sid) for sid in non_noise_sids}
            if many_senses:
                top_sids = sorted(non_noise_sids, key=lambda s: (-sid_counts[s], s))[:8]
                top_sids_set = set(top_sids)
                other_sids = [s for s in non_noise_sids if s not in top_sids_set]
            else:
                top_sids = non_noise_sids
                other_sids = []
            sid_color_idx = {sid: idx for idx, sid in enumerate(top_sids)}

            if any(int(r["sense_id"]) < 0 for r in p_rows):
                sub_noise = [r for r in p_rows if int(r["sense_id"]) < 0]
                axes[0].scatter(
                    [r["umap_x"] for r in sub_noise],
                    [r["umap_y"] for r in sub_noise],
                    color="#9ca3af",
                    marker="x",
                    alpha=0.65,
                    s=28,
                    label=ar(f"Noise (-1, n={len(sub_noise)})"),
                )
            for sid in top_sids:
                sub = [r for r in p_rows if int(r["sense_id"]) == sid]
                c_idx = sid_color_idx[sid] % 10
                axes[0].scatter(
                    [r["umap_x"] for r in sub],
                    [r["umap_y"] for r in sub],
                    color=cmap(c_idx),
                    alpha=0.85,
                    s=30,
                    edgecolors="none",
                    label=ar(f"Sense {sid} (n={len(sub)})"),
                )
            if other_sids:
                other_set = set(other_sids)
                sub_other = [r for r in p_rows if int(r["sense_id"]) in other_set]
                axes[0].scatter(
                    [r["umap_x"] for r in sub_other],
                    [r["umap_y"] for r in sub_other],
                    color="#64748b",
                    alpha=0.65,
                    s=26,
                    edgecolors="none",
                    label=ar(f"Other senses ({len(other_sids)}, n={len(sub_other)})"),
                )
            axes[0].set_title(ar(f"UMAP Sense Clusters: {p_term}"), fontsize=11, fontweight="bold")
            axes[0].set_xlabel(ar("Dim 1"), fontsize=10)
            axes[0].set_ylabel(ar("Dim 2"), fontsize=10)
            if many_senses:
                axes[0].legend(
                    bbox_to_anchor=(1.02, 1.0),
                    loc="upper left",
                    borderaxespad=0.0,
                    fontsize=8.5,
                    frameon=True,
                    title=ar("Sense ID"),
                    title_fontsize=9,
                )
            else:
                axes[0].legend(loc="best", fontsize=10, frameon=True, title=ar("Sense ID"), title_fontsize=10)
        else:
            axes[0].text(0.5, 0.5, ar("No occurrences matched"), ha="center", va="center", fontsize=10)
            axes[0].set_title(ar("UMAP Sense Clusters"), fontsize=11, fontweight="bold")

        # Right: Paired horizontal bar chart of Max JSD & Max Cosine Drift per target term
        if term_metrics:
            labels = [ar(m["term"], max_len=28) for m in term_metrics]
            raw_jsds = [m.get("max_jsd") for m in term_metrics]
            raw_drifts = [m.get("max_cosine_drift") for m in term_metrics]
            jsd_vals = [float(v) if v is not None else 0.0 for v in raw_jsds][::-1]
            drift_vals = [float(v) if v is not None else 0.0 for v in raw_drifts][::-1]
            y = np.arange(len(labels), dtype=np.float32)
            bar_h = 0.36
            bars_jsd = axes[1].barh(
                y + bar_h / 2.0,
                jsd_vals,
                height=bar_h,
                color=["#2563eb" if v is not None else "#cbd5e1" for v in raw_jsds[::-1]],
                label=ar("Max JSD"),
            )
            bars_drift = axes[1].barh(
                y - bar_h / 2.0,
                drift_vals,
                height=bar_h,
                color=["#d97706" if v is not None else "#e2e8f0" for v in raw_drifts[::-1]],
                label=ar("Max Cosine Drift"),
            )
            if hasattr(axes[1], "set_yticks"):
                axes[1].set_yticks(y)
                axes[1].set_yticklabels(labels[::-1])
                axes[1].legend(loc="lower right", fontsize=9.5, frameon=True)
            max_metric = max(max(jsd_vals, default=0.0), max(drift_vals, default=0.0))
            x_upper = min(1.0, max(0.25, max_metric * 1.25))
            axes[1].set_xlim(0.0, x_upper)
            axes[1].set_xlabel(ar("Semantic Drift Magnitude (JSD / Cosine Drift)"), fontsize=10)
            axes[1].set_title(ar("Semantic Drift (JSD & Cosine) per Term"), fontsize=11, fontweight="bold")
            if hasattr(axes[1], "tick_params"):
                axes[1].tick_params(axis="both", labelsize=10)
            txt_pad = max(0.005, x_upper * 0.018)
            for bar, raw_v, val in zip(bars_jsd, raw_jsds[::-1], jsd_vals):
                txt_lbl = ar(f"{val:.3f}" if raw_v is not None else "N/A")
                axes[1].text(val + txt_pad, bar.get_y() + bar.get_height() / 2, txt_lbl, va="center", fontsize=8.5)
            for bar, raw_v, val in zip(bars_drift, raw_drifts[::-1], drift_vals):
                txt_lbl = ar(f"{val:.3f}" if raw_v is not None else "N/A")
                axes[1].text(val + txt_pad, bar.get_y() + bar.get_height() / 2, txt_lbl, va="center", fontsize=8.5)
        else:
            axes[1].set_title(ar("Semantic Drift (JSD & Cosine)"), fontsize=11, fontweight="bold")

        if any(not m.get("chronological_order_verified", True) for m in term_metrics):
            fig.suptitle(
                ar("WARNING: Unordered comparison — missing death ah / century h on one or more books"),
                color="#b91c1c",
                fontsize=10,
            )

        if many_senses:
            fig.tight_layout()
            fig.subplots_adjust(wspace=0.50)
        else:
            fig.tight_layout()
        return save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            dpi=200,
            pad_inches=0.25,
            stage="lab_diachronic_lexicon.savefig",
            report_progress=report_progress,
        )
    except Exception as exc:
        log_plot_failure("lab_diachronic_lexicon._render_diachronic_chart", exc, report_progress=report_progress)
        return None


def run(
    ctx: Any,
    extract_fn: Optional[Callable[[List[Dict[str, Any]], str, Path], np.ndarray]] = None,
    root_analyzer: Optional[Callable[[str], Optional[str]]] = None,
) -> None:
    raw_terms = ctx.params.get("target_terms")
    if not isinstance(raw_terms, list) or not [t for t in raw_terms if isinstance(t, str) and t.strip()]:
        raise ValueError("Parameter target_terms wajib berupa array berisi minimal 1 akar/lema Arab.")
    target_terms = [t.strip() for t in raw_terms if isinstance(t, str) and t.strip()][:30]

    group_by = str(ctx.params.get("group_by") or DEFAULT_GROUP_BY).lower().strip()
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"group_by tidak valid: '{group_by}'. Pilihan: {', '.join(VALID_GROUP_BY)}.")

    model_name = str(ctx.params.get("model_name") or DEFAULT_MODEL_NAME).strip()
    raw_min_cs = ctx.params.get("min_cluster_size")
    explicit_mcs = raw_min_cs is not None
    min_cluster_size = max(2, min(200, int(raw_min_cs if raw_min_cs is not None else DEFAULT_MIN_CLUSTER_SIZE)))
    cluster_selection_method = str(
        ctx.params.get("cluster_selection_method") or DEFAULT_CLUSTER_SELECTION_METHOD
    ).lower().strip()
    if cluster_selection_method not in VALID_CLUSTER_SELECTION_METHODS:
        raise ValueError(
            f"cluster_selection_method tidak valid: '{cluster_selection_method}'. "
            f"Pilihan: {', '.join(VALID_CLUSTER_SELECTION_METHODS)}."
        )
    max_occ = max(1, min(10_000, int(ctx.params.get("max_occurrences_per_term") or DEFAULT_MAX_OCCURRENCES_PER_TERM)))
    raw_skip_fm = ctx.params.get("skip_frontmatter")
    skip_frontmatter = True if raw_skip_fm is None else bool(raw_skip_fm)
    raw_norm_surf = ctx.params.get("normalize_target_surface")
    normalize_target_surface = True if raw_norm_surf is None else bool(raw_norm_surf)
    extra_book_meta = ctx.params.get("book_metadata") or ctx.params.get("shamela_metadata")
    if not isinstance(extra_book_meta, dict):
        extra_book_meta = None

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat korpus Arab untuk analisis diakronik Meja E...")
    passages = load_corpus_passages(
        Path(ctx.input_dir),
        skip_frontmatter=skip_frontmatter,
        extra_book_meta=extra_book_meta,
    )
    if not passages:
        raise FileNotFoundError("Tidak ada korpus teks (.jsonl/.parquet/.mARkdown/.txt/.md) ditemukan pada drive_input.")

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    camel_cache_dir = Path(ctx.cache_dir) / "camel"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    camel_cache_dir.mkdir(parents=True, exist_ok=True)

    hf_bundle = hf_model_bundle_name(model_name)
    hf_synced = False
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(18, f"Menyinkronkan cache {hf_bundle} & CAMeL dari Drive...")
        if hasattr(ctx.drive_io, "sync_hf_model_cache"):
            hf_synced = bool(ctx.drive_io.sync_hf_model_cache(model_name, hf_cache_dir))
        else:
            hf_synced = bool(ctx.drive_io.sync_cache_bundle(hf_bundle, hf_cache_dir))
        ctx.drive_io.sync_cache_bundle("camel_data_bert", camel_cache_dir)

    precomputed_morph = None
    inproc_disambig, inproc_analyzer = _load_inprocess_camel_tools()
    if inproc_disambig is None and extract_fn is None and root_analyzer is None:
        ctx.report_progress(24, "Menjalankan CAMeL Tools MLEDisambiguator untuk pencocokan lemma+POS presisi tinggi...")
        precomputed_morph = _disambiguate_passages_camel_subprocess(passages, camel_cache_dir)

    ctx.report_progress(28, f"Mencari kemunculan {len(target_terms)} akar/lema target (group_by={group_by})...")
    occ_by_term = find_term_occurrences(
        passages,
        target_terms=target_terms,
        group_by=group_by,
        max_occurrences_per_term=max_occ,
        root_analyzer=root_analyzer,
        skip_frontmatter=skip_frontmatter,
        morph_disambiguator=inproc_disambig,
        morph_analyzer=inproc_analyzer,
        precomputed_morph=precomputed_morph,
        normalize_target_surface=normalize_target_surface,
    )

    flat_occ: List[Dict[str, Any]] = []
    term_slices: Dict[str, Tuple[int, int]] = {}
    for term in target_terms:
        start = len(flat_occ)
        flat_occ.extend(occ_by_term[term])
        term_slices[term] = (start, len(flat_occ))

    ctx.report_progress(45, f"Ekstraksi contextual hidden states (4 layer terakhir) {model_name} untuk {len(flat_occ)} kemunculan...")
    if flat_occ:
        if extract_fn is not None:
            all_embeddings = extract_fn(flat_occ, model_name, hf_cache_dir)
        else:
            raw_mask_surf = ctx.params.get("mask_target_surface")
            mask_target_surface = normalize_target_surface if raw_mask_surf is None else bool(raw_mask_surf)
            all_embeddings = _extract_contextual_embeddings_gpu(
                flat_occ,
                model_name,
                hf_cache_dir,
                mask_target_surface=mask_target_surface,
            )
    else:
        all_embeddings = np.zeros((0, 768), dtype=np.float32)

    ctx.report_progress(70, "Menjalankan UMAP + HDBSCAN word sense induction & kalkulasi JSD/Cosine Drift...")
    all_cluster_rows: List[Dict[str, Any]] = []
    term_metrics: List[Dict[str, Any]] = []

    for term in target_terms:
        s_idx, e_idx = term_slices[term]
        t_occ = flat_occ[s_idx:e_idx]
        t_embs = all_embeddings[s_idx:e_idx] if e_idx > s_idx else np.zeros((0, 768), dtype=np.float32)
        coords_2d, labels, cluster_meta = reduce_and_cluster_senses(
            t_embs,
            min_cluster_size=min_cluster_size,
            explicit_min_cluster_size=explicit_mcs,
            cluster_selection_method=cluster_selection_method,
        )
        rows, metrics = compute_term_drift_and_awwal_istimal(
            term=term,
            occurrences=t_occ,
            embeddings=t_embs,
            labels=labels,
            coords_2d=coords_2d,
            group_by=group_by,
            extra_book_meta=extra_book_meta,
        )
        metrics["clustering_meta"] = cluster_meta
        metrics["hdbscan_method_used"] = cluster_meta.get("hdbscan_method_used")
        metrics["fallback_reason"] = cluster_meta.get("fallback_reason")
        metrics["clusterer"] = cluster_meta.get("clusterer")
        metrics["calibrated_fallback"] = bool(cluster_meta.get("calibrated_fallback", False))
        metrics["silhouette_score"] = cluster_meta.get("silhouette_score")
        all_cluster_rows.extend(rows)
        term_metrics.append(metrics)

    chronological_warnings = [
        f"{tm['term']}: {tm['chronological_warning']}"
        for tm in term_metrics
        if tm.get("chronological_warning")
    ]
    if not chronological_warnings and all(
        p.get("death_ah") is None and p.get("century_h") is None for p in passages
    ):
        chronological_warnings.append(
            "PERINGATAN KERAS: Seluruh korpus tidak memiliki metadata death_ah atau century_h; urutan diakronik tidak terverifikasi."
        )
    if chronological_warnings:
        for cw in chronological_warnings:
            _LOGGER.warning(cw)
            sys.stderr.write(f"[lab_diachronic_lexicon] {cw}\n")
        try:
            ctx.report_progress(75, chronological_warnings[0], level="warn")
        except TypeError:
            ctx.report_progress(75, chronological_warnings[0])

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_ok = _write_parquet(all_cluster_rows, out_dir / "sense_clusters.parquet")

    drift_payload = {
        "model_name": model_name,
        "group_by": group_by,
        "skip_frontmatter": skip_frontmatter,
        "normalize_target_surface": normalize_target_surface,
        "min_cluster_size": min_cluster_size,
        "cluster_selection_method": cluster_selection_method,
        "max_occurrences_per_term": max_occ,
        "passages_loaded": len(passages),
        "total_occurrences": len(flat_occ),
        "chronological_warnings": chronological_warnings,
        "parquet_native": parquet_ok,
        "terms": term_metrics,
    }
    (out_dir / "drift_metrics.json").write_text(
        json.dumps(drift_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ctx.report_progress(84, "Merender grafik klaster UMAP + JSD (savefig)...")
    t_chart = time.monotonic()
    chart_path = _render_diachronic_chart(
        all_cluster_rows,
        term_metrics,
        out_dir,
        cache_dir=Path(ctx.cache_dir),
        report_progress=ctx.report_progress,
    )
    chart_elapsed = time.monotonic() - t_chart
    if hasattr(ctx, "log_stage"):
        ctx.log_stage("chart_savefig", elapsed_s=chart_elapsed, cache_status="local_fonts")

    highlights: List[str] = [
        f"Analyzed {len(flat_occ)} occurrences across {len(target_terms)} target terms (group_by={group_by}, model={model_name}, skip_frontmatter={skip_frontmatter}).",
    ]
    for cw in chronological_warnings:
        highlights.append(f"WARNING: {cw}")
    def _fmt_metric(v: Any) -> str:
        return f"{float(v):.4f}" if v is not None else "N/A (low_sample_size)"

    awwal_lines: List[str] = []
    for tm in term_metrics:
        highlights.append(
            f"Term `{tm['term']}`: {tm['total_occurrences']} occ, {tm['num_senses']} induced senses, "
            f"max JSD={_fmt_metric(tm['max_jsd'])}, max Cosine Drift={_fmt_metric(tm['max_cosine_drift'])}."
        )
        for aw in tm["awwal_istimal"][:3]:
            awwal_lines.extend(format_awwal_istimal_pdf_lines(str(tm["term"]), aw))

    pdf_sections: List[Tuple[str, str]] = [
        ("Drift & Clustering Summary", "\n".join(highlights)),
        ("Awwal Isti'mal (First Attested Sense Uses)", "\n".join(awwal_lines) or "No matched occurrences."),
    ]
    if chronological_warnings:
        pdf_sections.insert(
            0,
            (
                "Chronological Verification Warning (unordered_comparison)",
                "\n".join(chronological_warnings),
            ),
        )

    ctx.report_progress(88, "Merender laporan PDF Meja E (font lokal, timeout 60s)...")
    t_pdf = time.monotonic()
    render_report_pdf(
        out_dir,
        title="Meja E — Diachronic Lexicon & Word Sense Induction",
        sections=pdf_sections,
        image_paths=[chart_path] if chart_path else None,
        image_captions={"preview_chart.png": "Figure 1: Meja E — UMAP Sense Clusters & Semantic Drift (JSD / Cosine)"},
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
        allow_font_download=False,
        timeout_sec=60.0,
        log_fn=lambda m: sys.stdout.write(f"[lab_diachronic_lexicon] {m}\n"),
    )
    pdf_elapsed = time.monotonic() - t_pdf
    if hasattr(ctx, "log_stage"):
        ctx.log_stage("pdf_render", elapsed_s=pdf_elapsed, cache_status="local_fonts")

    if not hf_synced and getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if hf_cache_dir.exists() and any(hf_cache_dir.rglob("*")):
            ctx.report_progress(93, f"Mengunggah cache {hf_bundle} ke Drive (.tar.zst)...")
            if hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
                ctx.drive_io.upload_hf_model_cache_atomic(model_name, hf_cache_dir)
            else:
                ctx.drive_io.upload_cache_bundle_atomic(hf_bundle, hf_cache_dir)

    write_summary_markdown(
        out_dir,
        title="Meja E — Diachronic Lexicon (Induksi Makna & Pergeseran Semantik)",
        metadata={
            "model_name": model_name,
            "group_by": group_by,
            "skip_frontmatter": skip_frontmatter,
            "target_terms": target_terms,
            "min_cluster_size": min_cluster_size,
            "max_occurrences_per_term": max_occ,
            "passages_loaded": len(passages),
            "total_occurrences": len(flat_occ),
        },
        highlights=highlights + awwal_lines[:6],
    )
    ctx.report_progress(96, "Meja E (lab_diachronic_lexicon) selesai.")
