"""Zone 3 Recipe (Turats): Classical Arabic Person/Isnad/Literary Geography Network Analysis."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from arabic_text import strip_tashkil
from corpus_loader import load_corpus_records
from reporting import (
    configure_matplotlib_arabic_font,
    format_arabic_label,
    render_report_pdf,
    save_preview_chart,
    shape_arabic_text,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_turats_network",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

DEFAULT_NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
DEFAULT_MIN_EDGE_WEIGHT = 1
DEFAULT_MAX_PASSAGES = 3000

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Classical literary geography gazetteer (normalized without harakat)
CLASSICAL_TURATS_LOCATIONS: Tuple[str, ...] = (
    "قرطبة",
    "بغداد",
    "دمشق",
    "نيسابور",
    "الكوفة",
    "البصرة",
    "القاهرة",
    "مكة",
    "المدينة",
    "إشبيلية",
    "غرناطة",
    "الأندلس",
    "خراسان",
    "الشام",
    "مصر",
    "حلب",
    "الموصل",
    "شيراز",
    "أصبهان",
    "سمرقند",
    "بخارى",
    "تونس",
    "القيروان",
    "فاس",
    "طليطلة",
    "بلنسية",
    "الري",
    "هراة",
    "الفسطاط",
    "اليمن",
    "الحجاز",
    "العراق",
    "بلخ",
    "فارس",
    "واسط",
    "الأهواز",
    "مرو",
    "طوس",
    "جرجان",
    "سجستان",
    "اليمامة",
    "نجد",
    "تهامة",
    "عمان",
    "البحرين",
    "فيروزاباذ",
    "إسفراين",
    "سامراء",
)
_CANONICAL_LOC_SET = frozenset(CLASSICAL_TURATS_LOCATIONS)
_LOC_ORTHOGRAPHY_ALIASES: Dict[str, str] = {
    "إسرافين": "إسفراين",
    "اسرافين": "إسفراين",
    "اسفراين": "إسفراين",
}

NASAB_LEFT_BLOCKLIST = frozenset(
    {
        "حدثنا",
        "حدثني",
        "أخبرنا",
        "أخبرني",
        "أخبرتني",
        "أنشدنا",
        "أنشدني",
        "قال",
        "قالت",
        "وقال",
        "فقال",
        "قول",
        "روى",
        "وروى",
        "فروى",
        "رواه",
        "يروي",
        "سمعت",
        "سمع",
        "ذكر",
        "وذكر",
        "فذكر",
        "ترجمته",
        "وترجمته",
        "وأما",
        "فأما",
        "أما",
        "اما",
        "غير",
        "يا",
        "لأبي",
        "يوالي",
        "فلان",
        "فلانة",
        "عن",
        "من",
        "إلى",
        "على",
        "في",
        "بن",
        "ابن",
        "كان",
        "وكان",
        "فكان",
        "يقول",
        "ويقول",
        "فيقول",
        "فسر",
        "وفسر",
        "حكى",
        "وحكى",
        "فحكى",
        "روي",
        "وروي",
        "فروي",
        "ذكره",
        "وذكره",
        "أشار",
        "نقل",
        "ونقل",
        "استشهد",
        "أنشد",
        "وأنشد",
        "أورد",
        "وأورد",
        "أخبر",
        "وأخبر",
        "حدث",
        "وحدث",
        "أستاذ",
        "استاذ",
        "ود",
        "سيرة",
        "تهذيب",
        "حماسة",
        "نسب",
        "رواية",
        "عبارة",
        "معاني",
        "حديث",
        "وفاة",
        "عزل",
        "كذب",
        "انكار",
        "إنكار",
        "بعد",
        "عند",
        "قدم",
        "شيخنا",
        "علة",
        "ثوب",
        "أبلغ",
        "ولا",
        "وفي",
        "ويزعم",
        "وقول",
        "ونسبه",
        "فأنا",
        "فانا",
    }
)
_LEADING_NASAB_STRIP = NASAB_LEFT_BLOCKLIST - frozenset({"بن", "ابن"})
_TRAILING_DANGLING_CONNECTORS = frozenset({"بن", "ابن", "بنت", "أبو", "أبي", "أبا", "عبد"})
_STANDALONE_REJECTED_PERSON_TOKENS = frozenset({"جني", "جنى", "الدين", "النجم"})
_COORDINATED_KUNYAH_NASAB_HEADS = frozenset({"أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "ابن", "بن"})
_COORDINATED_NARRATIVE_VERBS = frozenset({
    "ضرب", "قتل", "قال", "روى", "ذكر", "سمع", "أخذ", "جعل", "كان", "صار",
    "ذهب", "خرج", "دخل", "كتب", "قرأ", "أمر", "نهى", "بعث", "أرسل",
    "أتى", "جاء", "رأى", "علم", "عرف", "نزل", "بنى", "فتح", "هزم", "غزا",
    "مات", "توفي", "ولد", "بني",
})
_HAMZAH_NAME_TOKEN_MAP: Dict[str, str] = {
    "ابراهيم": "إبراهيم",
    "اسحاق": "إسحاق",
    "اسماعيل": "إسماعيل",
    "احمد": "أحمد",
    "ابو": "أبو",
    "ابي": "أبي",
    "ابا": "أبا",
    "الطاءي": "الطائي",
    "الطاعي": "الطائي",
    "امرء": "امرؤ",
    "محمدا": "محمد",
    "كعبا": "كعب",
    "زيدا": "زيد",
    "وزيدا": "زيد",
}

_DANGLING_PERSON_TOKENS = frozenset({"أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "بن", "ابن", "عبد", "عبيد", "أم", "بنت", "ذو"})

_THEOPHORIC_SECOND_PARTS = frozenset(
    {
        "الله",
        "الرحمن",
        "الرحيم",
        "الملك",
        "العزيز",
        "الكريم",
        "القادر",
        "الصمد",
        "الوهاب",
        "الرزاق",
        "الحميد",
        "المجيد",
        "الفتاح",
        "الغني",
        "اللطيف",
        "الواحد",
        "الحق",
        "السلام",
        "المطلب",
        "مناف",
        "شمس",
        "القيس",
    }
)

# Isnad transmission verbs
ISNAD_VERBS: Tuple[str, ...] = (
    "أنشدني",
    "أنشدنا",
    "حدثني",
    "حدثنا",
    "أخبرني",
    "أخبرنا",
    "أخبرتني",
    "روى",
    "يروي",
    "قال",
    "سمعت",
)

_ISNAD_VERB_PATTERN = "|".join(re.escape(v) for v in ISNAD_VERBS)
_AR_NAME_TOKEN = r"(?!(?:عن|قال|أنشدني|حدثني|أخبرني|في|من|إلى|على)(?:\s|$|[،.؛:؟!]))(?:أبو|أبي|أبا|ابن|بن|بنت|أم|ذو|عبد|[\u0621-\u064A]{2,})"
_ISNAD_RE = re.compile(
    rf"(?P<verb>{_ISNAD_VERB_PATTERN})\s+"
    rf"(?P<target>{_AR_NAME_TOKEN}(?:\s+{_AR_NAME_TOKEN}){{0,3}})"
    rf"(?:\s+(?:عن|قال|أنشدني|حدثني|أخبرني)\s+(?P<source>{_AR_NAME_TOKEN}(?:\s+{_AR_NAME_TOKEN}){{0,3}}))?"
)
_KUNYAH_NASAB_RE = re.compile(
    r"(?:^|(?<=[\s،.؛:؟!\(\)]))("
    r"(?:عبد|عبيد)\s+[\u0621-\u064A]{2,}(?:\s+(?:بن|ابن)\s+[\u0621-\u064A]{2,})?"
    r"|(?:أبو|أبي|أبا)\s+[\u0621-\u064A]{2,}(?:\s+(?:بن|ابن)\s+[\u0621-\u064A]{2,})?"
    r"|[\u0621-\u064A]{2,}\s+(?:بن|ابن)\s+[\u0621-\u064A]{2,}"
    r"|ابن\s+[\u0621-\u064A]{2,}"
    r")(?=$|[\s،.؛:؟!\(\)])"
)

_STOP_NAME_WORDS = frozenset(
    {
        "في", "من", "إلى", "على", "عن", "أن", "إن", "كان", "كانت", "كنت", "كنتم", "ما", "لا", "لم", "لن",
        "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين", "ثم", "أو", "بل", "قد", "لقد",
        "وهو", "وهي", "هو", "هي", "هم", "هن", "أنت", "أنتم", "أنا", "نحن",
        "بأن", "له", "لها", "لهم", "لنا", "لك", "لكم", "لي", "منه", "منها", "منهم", "منا", "عنه", "عنها",
        "إليه", "إليها", "عليه", "عليها", "فيه", "فيها", "به", "بها", "بهم", "معه", "هنا", "هناك",
        "إذا", "إذ", "لو", "لولا", "حتى", "كي", "مثل", "غير", "كل", "بعض", "أي", "أين", "كيف", "متى",
        "قال", "قالت", "وقال", "فقال", "يقول", "أقول", "تريد", "يريد", "هات", "فبادر", "فناجاني", "فأجاب", "فقلت", "فلما",
        "الخطب", "إبرة", "تماثلها", "طم",
        "رواه", "روى", "وروى", "لاسبيل", "سبيل", "أيضا", "ايضا", "يعمل", "تعمل", "عمل",
        "ذكر", "وذكر", "ترجمته", "وترجمته", "وأما", "فأما", "أما", "اما",
        "انجمت", "السماء", "المطر", "الكتاب", "الباب", "الفصل", "الحديث", "الشعر", "البيت",
        "غلام", "بني",
        "رسول", "عذولي", "مشهده", "مصرما", "وبزاة", "بفير", "زاباذ", "وزاباذ", "وفيروز",
        "عم", "أخت", "أخيه", "النبي", "إذاك",
    }
)
_PROTECTED_PERSON_INITIALS = frozenset(
    {
        "بشر", "بكر", "بلال", "بشار", "بدر", "بندار", "بشير",
        "وليد", "واصل", "وهب", "ورقة", "وكيع", "وداع", "وابضة", "وائل", "وهيب", "واقد", "وثيمة", "وحشي",
        "فراس", "فضيل", "فرزدق", "فضل", "فارس", "فرقد", "فاطمة", "فروة", "فيصل", "فهد",
        "لبيد", "ليث", "لقمان", "لقيط", "لؤي",
        "كعب", "كثير", "كليب", "كنانة", "كلثوم", "كريب",
    }
)
_COMMON_CLASSICAL_PERSON_STEMS = frozenset(
    {
        "محمد", "أحمد", "احمد", "علي", "عمر", "عثمان", "حسن", "حسين", "إبراهيم", "ابراهيم",
        "زيد", "عمرو", "خالد", "سعيد", "سعد", "مالك", "يوسف", "موسى", "عيسى", "داود", "سليمان",
        "ثعلب", "سيبويه", "جني", "جنى", "الطبري", "الطبرى", "الجاحظ", "المبرد", "الأصمعي", "الكسائي",
        "الفراء", "الخليل", "سفيان", "شعبة", "قتادة", "الزهري", "مجاهد", "عكرمة", "طاووس", "نافع",
        "أنس", "جابر", "عائشة", "معاوية", "هريرة", "عباس", "مسعود", "يعقوب", "إسحاق", "اسحاق",
    }
)
_ISNAD_NON_PERSON_VERB_RE = re.compile(r"^(?:ان|است|يت|تت|ين|تن)[\u0621-\u064A]{3,}$")
_PERSON_PROCLITIC_PREFIXES = ("ولل", "فلل", "وبال", "فبال", "فأبو", "وأبو", "لأبو", "فأبي", "وأبي", "لأبي", "فأبا", "وأبا", "لأبا")
_PRONOMINAL_SUFFIXES = ("نا", "هم", "كم", "هن", "كن")
DEFAULT_MIN_NER_SCORE = 0.72


def strip_diacritics(text: str) -> str:
    return _HARAKAT_TATWIL_RE.sub("", text or "")


def canonical_entity_key(name: str) -> str:
    """Orthographic merge key collapsing hamzah (أ/إ/آ/ٱ->ا), alif maqsurah (ى->ي), and ta marbutah (ة->ه)."""
    s = strip_diacritics(name)
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def _orthography_preference_score(name: str) -> Tuple[int, int, int]:
    """Prefer standard orthography when merging duplicates (ة > ه, أ/إ > bare ا, ي > ى)."""
    ta_marbuta = name.count("ة")
    hamza = sum(name.count(ch) for ch in ("أ", "إ", "آ"))
    ya_over_maqsurah = name.count("ي") - name.count("ى")
    return (ta_marbuta, hamza, ya_over_maqsurah)


def _strip_person_proclitic(
    tok: str,
    corpus_person_counts: Optional[Counter[str]] = None,
    *,
    followed_by_nasab: bool = False,
) -> str:
    """Strip leading proclitics (و/ف/ل/ب/ك) from Arabic person/kunyah tokens (e.g. لثعلب -> ثعلب, ومحمد -> محمد)."""
    if tok in _PROTECTED_PERSON_INITIALS or tok in _COMMON_CLASSICAL_PERSON_STEMS:
        return tok
    common_keys = {canonical_entity_key(s) for s in _COMMON_CLASSICAL_PERSON_STEMS}
    for pref in ("ول", "فل", "وب", "فب", "وك", "فك", "و", "ف", "ل", "ب", "ك"):
        if tok.startswith(pref):
            rest = tok[len(pref) :]
            if rest in ("أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "ابن", "عبد", "عبيد"):
                return rest
            if rest.startswith("ال") and len(rest) >= 5 and pref in ("و", "ف", "ل", "ب", "ك"):
                return rest
            if len(rest) >= 3 and (
                rest in _COMMON_CLASSICAL_PERSON_STEMS
                or rest in _PROTECTED_PERSON_INITIALS
                or canonical_entity_key(rest) in common_keys
                or (corpus_person_counts is not None and corpus_person_counts.get(rest, 0) >= 1)
            ):
                return rest
            if (
                followed_by_nasab
                and pref in ("ول", "فل", "و", "ف", "ل")
                and len(rest) >= 3
                and rest not in _STOP_NAME_WORDS
                and rest not in _DANGLING_PERSON_TOKENS
            ):
                return rest
    if tok.startswith("لل") and len(tok) >= 5:
        return "ال" + tok[2:]
    return tok


def _strip_person_pronominal_suffix(tok: str) -> str:
    """Strip attached pronominal suffixes (-نا/-هم/-كم) from personal names like زيدنا -> زيد."""
    for suf in _PRONOMINAL_SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            cand = tok[: -len(suf)]
            if cand not in _STOP_NAME_WORDS and cand not in _DANGLING_PERSON_TOKENS:
                return cand
    return tok


def _extract_kwic_excerpt(text: str, entity_name: str, radius: int = 75) -> str:
    """Extract a word-boundary-snapped KWIC snippet centered around `entity_name`."""
    clean_text = re.sub(r"\s+", " ", text or "").strip()
    if not clean_text:
        return ""
    if len(clean_text) <= radius * 2 + 20:
        return clean_text
    stripped_text = strip_tashkil(clean_text)
    target = strip_tashkil(entity_name).strip()
    pos = stripped_text.find(target) if target else -1
    if pos < 0 and target:
        first_tok = target.split()[0]
        pos = stripped_text.find(first_tok)
    if pos < 0:
        cut = clean_text.rfind(" ", 0, radius * 2)
        return (clean_text[: cut if cut > 40 else radius * 2]).strip() + "…"

    # Approximate character position in original vocalized string proportionally
    ratio = pos / max(1, len(stripped_text))
    orig_pos = int(ratio * len(clean_text))
    start = max(0, orig_pos - radius)
    end = min(len(clean_text), orig_pos + len(entity_name) + radius)
    if start > 0:
        sp = clean_text.find(" ", start)
        if 0 < sp < orig_pos:
            start = sp + 1
    if end < len(clean_text):
        sp = clean_text.rfind(" ", orig_pos, end)
        if sp > orig_pos:
            end = sp
    snippet = clean_text[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean_text) else ""
    return f"{prefix}{snippet}{suffix}"


def resolve_passage_entities(
    entities: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Merge sub-names into longer canonical names in the same passage (e.g. drop زيد when أبو زيد is present)."""
    persons = [name for name, etype in entities if etype == "PERSON"]
    person_set = set(persons)
    dropped: Set[str] = set()
    for p in persons:
        p_tokens = p.split()
        if len(p_tokens) == 1:
            for other in person_set:
                if other != p and len(other.split()) >= 2 and p in other.split():
                    dropped.add(p)
                    break
        elif len(p_tokens) == 2:
            for other in person_set:
                if other != p and len(other.split()) > 2 and p in other:
                    dropped.add(p)
                    break
    return [(n, t) for n, t in entities if not (t == "PERSON" and n in dropped)]


def _split_coordinated_entity(raw_text: str, etype: str) -> List[str]:
    """Split coordinated multi-entities (2-token and 3+ token spans) while protecting initial-waw names."""
    s = strip_diacritics(raw_text or "").replace("##", "")
    s = re.sub(r"[^\u0621-\u064A\s]", " ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if not s:
        return []
    tokens = s.split()
    if len(tokens) == 2:
        t0, t1 = tokens[0], tokens[1]
        joined = t0 + t1
        if joined in _CANONICAL_LOC_SET:
            return [joined]
        if t0.startswith(("ب", "و", "ف", "ل")) and len(t0) >= 2:
            stripped_joined = t0[1:] + t1
            if stripped_joined in _CANONICAL_LOC_SET:
                return [stripped_joined]
        if t0 == "عبد" and t1.startswith("و") and len(t1) >= 4:
            cand = t1[1:]
            if (
                t1 not in _THEOPHORIC_SECOND_PARTS
                and cand not in _THEOPHORIC_SECOND_PARTS
                and t1 not in _PROTECTED_PERSON_INITIALS
            ):
                return [cand] if len(cand) >= 3 else []

    if len(tokens) >= 2:
        for i in range(1, len(tokens)):
            ti = tokens[i]
            if not (ti.startswith("و") and (len(ti) >= 4 or ti == "وبن")):
                continue
            if ti in _PROTECTED_PERSON_INITIALS or ti in _CANONICAL_LOC_SET:
                continue
            if tokens[i - 1] in _TRAILING_DANGLING_CONNECTORS:
                continue
            rest = ti[1:]
            if rest in _PROTECTED_PERSON_INITIALS:
                continue
            if rest in _COORDINATED_KUNYAH_NASAB_HEADS or (ti.startswith("وال") and len(ti) >= 5):
                left_part = " ".join(tokens[:i]).strip()
                right_part = " ".join([rest] + tokens[i + 1 :]).strip()
                out: List[str] = []
                if left_part:
                    out.append(left_part)
                if right_part and right_part != raw_text:
                    out.extend(_split_coordinated_entity(right_part, etype))
                elif right_part:
                    out.append(right_part)
                return out
            if rest in _COORDINATED_NARRATIVE_VERBS:
                left_part = " ".join(tokens[:i]).strip()
                return [left_part] if left_part else []

        if len(tokens) == 2:
            t0, t1 = tokens[0], tokens[1]
            if t1.startswith("و") and len(t1) >= 4:
                cand = t1[1:]
                if (
                    t0 not in _DANGLING_PERSON_TOKENS
                    and len(t0) >= 3
                    and len(cand) >= 3
                    and t1 not in _PROTECTED_PERSON_INITIALS
                    and cand not in _PROTECTED_PERSON_INITIALS
                    and t1 not in _CANONICAL_LOC_SET
                ):
                    return [t0, cand]
    return [raw_text]


def normalize_arabic_entity(
    name: str,
    entity_type: str = "PERSON",
    corpus_loc_counts: Optional[Counter[str]] = None,
    corpus_person_counts: Optional[Counter[str]] = None,
) -> str:
    """Normalize Arabic kunyah/nasab PERSON & corpus-backed LOC entities for canonical graph nodes."""
    s = strip_diacritics(name)
    s = s.replace("##", "")
    s = re.sub(r"[^\u0621-\u064A\s]", " ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    s = re.sub(r"([\u0621-\u064A]{3,})بن(?=\s)", r"\1 بن", s)
    if not s:
        return ""
    tokens = s.split()
    # Reject full clauses mistakenly tagged by NER (e.g. 6+ word sentences)
    if len(tokens) > 5:
        return ""
    # Trim trailing stop words accidentally captured by regex/NER (preserve trailing nasab connectors
    # here so truncated fragments like "أبو بكر محمد بن قال" are caught and rejected cleanly).
    while tokens and tokens[-1] in _STOP_NAME_WORDS:
        tokens.pop()
    while tokens and tokens[0] in _STOP_NAME_WORDS:
        tokens.pop(0)
    if not tokens:
        return ""

    if entity_type == "PERSON":
        # Reject truncated spans ending with cut-off "الح" (e.g. "عبد الح", "أبو محمد عبد الح")
        if tokens[-1] == "الح":
            return ""
        # Strip leading isnad/narrative verbs & particles before proclitic stripping (e.g. "وقال ثعلب", "وكان بن جنى")
        while tokens and (tokens[0] in _LEADING_NASAB_STRIP or tokens[0] in _STOP_NAME_WORDS):
            tokens.pop(0)
        if not tokens:
            return ""
        followed_by_nasab = len(tokens) >= 3 and tokens[1] in ("بن", "ابن")
        tokens[0] = _strip_person_proclitic(
            tokens[0],
            corpus_person_counts=corpus_person_counts,
            followed_by_nasab=followed_by_nasab,
        )
        tokens[-1] = _strip_person_pronominal_suffix(tokens[-1])
        while tokens and (tokens[0] in _LEADING_NASAB_STRIP or tokens[0] in _STOP_NAME_WORDS):
            tokens.pop(0)
        while tokens and tokens[-1] in _STOP_NAME_WORDS:
            tokens.pop()
        if not tokens or tokens[-1] == "الح":
            return ""
        # Normalize common bare-alif & spelling/tanwin classical name tokens (ابراهيم -> إبراهيم, الطاءي -> الطائي, محمدا -> محمد)
        tokens = [_HAMZAH_NAME_TOKEN_MAP.get(tok, tok) for tok in tokens]
        for idx in range(1, len(tokens)):
            if tokens[idx] in ("افضل", "أفضل") and tokens[idx - 1] in ("أبو", "أبي", "أبا"):
                tokens[idx] = "الفضل"
        # Reject truncated nasab/kunyah fragments ending with a dangling connector (e.g. "أبو بكر محمد بن قال")
        if tokens[-1] in _TRAILING_DANGLING_CONNECTORS:
            return ""
        # Reject kunyah/nasab followed by stop word/particle or non-theophoric verb (e.g. "أبو إذا", "عبد يعمل")
        if len(tokens) >= 2 and tokens[0] in ("أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "بن", "ابن", "عبد"):
            if tokens[1] in _STOP_NAME_WORDS or len(tokens[1]) < 2:
                return ""
            if tokens[0] == "عبد" and tokens[1] not in _THEOPHORIC_SECOND_PARTS and tokens[1].startswith(("ي", "ت", "ن")) and len(tokens[1]) >= 4:
                return ""
        # Reject dangling single kunyah/nasab/theophoric tokens & standalone 'جني'/'جنى' fragments
        if len(tokens) == 1 and (
            tokens[0] in _DANGLING_PERSON_TOKENS
            or tokens[0] in _STANDALONE_REJECTED_PERSON_TOKENS
            or tokens[0] in _THEOPHORIC_SECOND_PARTS
            or tokens[0] in NASAB_LEFT_BLOCKLIST
            or tokens[0] in _STOP_NAME_WORDS
            or len(tokens[0]) < 3
        ):
            return ""
        # Reject broken theophoric fragments ("الله بن أحمد", "الملك بن مروان") if not merged with عبد
        if tokens[0] in _THEOPHORIC_SECOND_PARTS:
            return ""
        if tokens[0] in ("أبي", "أبا", "ابي", "ابا", "ابو"):
            tokens[0] = "أبو"
        elif tokens[0] == "بن":
            if len(tokens) < 2:
                return ""
            tokens[0] = "ابن"
        # Normalize internal 'ابن' -> 'بن' between two names
        for idx in range(1, len(tokens) - 1):
            if tokens[idx] == "ابن":
                tokens[idx] = "بن"
        # Cap overly long spans while guaranteeing zero trailing dangling connectors after truncation
        if len(tokens) > 4:
            tokens = tokens[:4]
            while tokens and (tokens[-1] in _TRAILING_DANGLING_CONNECTORS or tokens[-1] in _DANGLING_PERSON_TOKENS or tokens[-1] in _STOP_NAME_WORDS):
                tokens.pop()
            if len(tokens) < 2:
                return ""
        # Final guard: never emit any entity ending with a dangling nasab/kunyah connector or rejected 1-token fragment
        if (
            not tokens
            or tokens[-1] in _TRAILING_DANGLING_CONNECTORS
            or tokens[-1] in _DANGLING_PERSON_TOKENS
            or tokens[-1] in _STOP_NAME_WORDS
            or (
                len(tokens) == 1
                and (
                    tokens[0] in _DANGLING_PERSON_TOKENS
                    or tokens[0] in _STANDALONE_REJECTED_PERSON_TOKENS
                    or tokens[0] in _STOP_NAME_WORDS
                    or tokens[0] in NASAB_LEFT_BLOCKLIST
                )
            )
        ):
            return ""
        return " ".join(tokens)

    if entity_type == "LOC":
        loc = " ".join(tokens)
        if len(loc) < 3:
            return ""
        if loc in _LOC_ORTHOGRAPHY_ALIASES:
            return _LOC_ORTHOGRAPHY_ALIASES[loc]
        # Protect canonical city names starting with ب/ل/و/ف (e.g., بغداد, بخارى, بلخ, فاس)
        if loc in _CANONICAL_LOC_SET:
            return loc
        # Corpus-backed conditional proclitic stripping (بـ/لـ/و/فـ/كـ)
        if len(tokens) == 1 and len(loc) >= 4:
            for pref in ("وب", "ول", "وف", "ب", "ل", "و", "ف", "ك"):
                if loc.startswith(pref) and len(loc) - len(pref) >= 3:
                    cand = loc[len(pref) :]
                    if cand in _LOC_ORTHOGRAPHY_ALIASES:
                        return _LOC_ORTHOGRAPHY_ALIASES[cand]
                    if cand in _CANONICAL_LOC_SET or (
                        corpus_loc_counts is not None and corpus_loc_counts.get(cand, 0) >= 2
                    ):
                        return cand
                    if cand.startswith("ال") and len(cand) >= 5:
                        cand_no_al = cand[2:]
                        if cand_no_al in _CANONICAL_LOC_SET or (
                            corpus_loc_counts is not None and corpus_loc_counts.get(cand_no_al, 0) >= 2
                        ):
                            return cand_no_al
                        if pref in ("و", "ب", "وب"):
                            return cand
        return loc

    return " ".join(tokens)


def snap_ner_spans_to_word_boundaries(
    text: str,
    raw_ents: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Snap subword WordPiece NER spans to Arabic word boundaries and merge adjacent same-type spans.

    Prevents subword fragmentation (e.g. ببغداد -> بب + غداد, بقرطبة -> بقر + طبة,
    خراسان -> خر + اسان) and repairs split theophoric compounds (عبد + الله بن أحمد).
    """
    if not raw_ents:
        return []
    is_ar = lambda ch: "\u0621" <= ch <= "\u064a" or ch == "\u0671" or ("\u064b" <= ch <= "\u065f")
    n = len(text)

    # Sort spans with valid offsets; keep offset-less spans separately
    positioned: List[Tuple[int, int, str]] = []
    fallback: List[Dict[str, str]] = []
    for ent in raw_ents:
        etype = str(ent.get("type") or "PERSON").upper()
        start = ent.get("start")
        end = ent.get("end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= n:
            s, e = start, end
            while s > 0 and is_ar(text[s - 1]):
                s -= 1
            while e < n and is_ar(text[e]):
                e += 1
            positioned.append((s, e, etype))
        else:
            w = str(ent.get("text") or "").replace("##", "").strip()
            if w:
                fallback.append({"text": w, "type": etype})

    positioned.sort(key=lambda t: (t[0], t[1]))
    merged: List[Tuple[int, int, str]] = []
    for s, e, etype in positioned:
        if merged and merged[-1][2] == etype and s <= merged[-1][1] + 1:
            gap = text[merged[-1][1] : s]
            if not gap or gap.isspace():
                merged[-1] = (merged[-1][0], max(merged[-1][1], e), etype)
                continue
        merged.append((s, e, etype))

    snapped: List[Dict[str, str]] = []
    for s, e, etype in merged:
        span_text = text[s:e].strip()
        if etype == "PERSON":
            # Expand left for split theophoric prefix (عبد / عبيد before الله / الملك ...)
            first_tok = strip_diacritics(span_text).split()[0] if span_text.split() else ""
            if first_tok in _THEOPHORIC_SECOND_PARTS:
                left_ctx = text[max(0, s - 12) : s]
                m_abd = re.search(r"(?:^|\s)(عبد|عبيد)\s*$", strip_diacritics(left_ctx))
                if m_abd:
                    span_text = f"{m_abd.group(1)} {span_text}"
            # Expand right if ending with dangling token (أبو / أبي / بن / عبد)
            last_tok = strip_diacritics(span_text).split()[-1] if span_text.split() else ""
            if last_tok in _DANGLING_PERSON_TOKENS:
                right_ctx = text[e : min(n, e + 30)]
                m_right = re.match(r"^\s+([\u0621-\u064A\u064B-\u065F]{2,})", right_ctx)
                if m_right:
                    span_text = f"{span_text} {m_right.group(1)}"
        snapped.append({"text": span_text, "type": etype})

    return snapped + fallback


def _is_plausible_isnad_person(name: str) -> bool:
    if not name:
        return False
    toks = name.split()
    if not (1 <= len(toks) <= 5):
        return False
    for tok in toks:
        if tok in _STOP_NAME_WORDS or _ISNAD_NON_PERSON_VERB_RE.match(tok):
            return False
    return True


def extract_isnad_chains(
    text: str,
    valid_persons: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    """Extract classical Arabic isnad transmission pairs using أنشدني / حدثني / أخبرني / قال patterns.

    When `valid_persons` is supplied, both `from` and `to` endpoints MUST match verified PERSON
    entities (by orthographic canonical key) so free prose clauses (e.g. 'انجمت السماء -> المطر')
    never leak into `isnad_chains`.
    """
    clean = strip_diacritics(text)
    valid_key_map: Optional[Dict[str, str]] = None
    if valid_persons is not None:
        valid_key_map = {}
        for vp in valid_persons:
            k = canonical_entity_key(vp)
            if k and k not in valid_key_map:
                valid_key_map[k] = vp

    chains: List[Dict[str, str]] = []
    for m in _ISNAD_RE.finditer(clean):
        verb = m.group("verb")
        target = normalize_arabic_entity(m.group("target") or "", "PERSON")
        source = normalize_arabic_entity(m.group("source") or "", "PERSON")
        if not _is_plausible_isnad_person(target):
            target = ""
        if not _is_plausible_isnad_person(source):
            source = ""
        if valid_key_map is not None:
            t_canon = valid_key_map.get(canonical_entity_key(target)) if target else None
            s_canon = valid_key_map.get(canonical_entity_key(source)) if source else None
            if t_canon and s_canon and t_canon != s_canon:
                chains.append({"from": t_canon, "to": s_canon, "verb": verb})
            continue
        if target and source and target != source:
            chains.append({"from": target, "to": source, "verb": verb})
        elif target:
            chains.append({"from": target, "to": "", "verb": verb})
    return chains


def merge_orthographic_entity_variants(
    nodes_meta: Dict[str, Dict[str, Any]],
    edge_weights: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    """Merge orthographic entity duplicates (أ/إ/آ, ى/ي, ة/ه) into one canonical node per (type, key)."""
    groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for name, meta in nodes_meta.items():
        etype = str(meta.get("entity_type") or "PERSON")
        groups[(etype, canonical_entity_key(name))].append(name)

    remap: Dict[str, str] = {}
    merged_nodes: Dict[str, Dict[str, Any]] = {}
    for (etype, _ckey), variants in groups.items():
        canon = max(
            variants,
            key=lambda v: (
                int(nodes_meta[v].get("mentions", 0)),
                _orthography_preference_score(v),
                v,
            ),
        )
        for v in variants:
            remap[v] = canon
        agg = {
            "entity_type": etype,
            "mentions": sum(int(nodes_meta[v].get("mentions", 0)) for v in variants),
            "books": set().union(*(set(nodes_meta[v].get("books") or set()) for v in variants)),
            "citations": [],
        }
        seen_cits: Set[Tuple[str, str]] = set()
        for v in variants:
            for pair in nodes_meta[v].get("citations") or []:
                if pair not in seen_cits and len(agg["citations"]) < 10:
                    seen_cits.add(pair)
                    agg["citations"].append(pair)
        merged_nodes[canon] = agg

    merged_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (u, v), meta in edge_weights.items():
        cu = remap.get(u, u)
        cv = remap.get(v, v)
        if not cu or not cv or cu == cv:
            continue
        key = (cu, cv)
        if key not in merged_edges:
            merged_edges[key] = {
                "weight": int(meta.get("weight", 0)),
                "edge_kind": str(meta.get("edge_kind") or "cooccurrence"),
                "verbs": set(meta.get("verbs") or set()),
            }
        else:
            merged_edges[key]["weight"] += int(meta.get("weight", 0))
            if meta.get("edge_kind") == "isnad":
                merged_edges[key]["edge_kind"] = "isnad"
            merged_edges[key]["verbs"].update(meta.get("verbs") or set())
    return merged_nodes, merged_edges


def extract_rule_based_entities(text: str, include_locations: bool = True) -> List[Dict[str, str]]:
    """Deterministic Arabic kunyah/nasab PERSON & classical turats LOC extractor (augments CAMeLBERT NER)."""
    clean = strip_diacritics(text)
    found: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()

    for m in _KUNYAH_NASAB_RE.finditer(clean):
        canon = normalize_arabic_entity(m.group(1), "PERSON")
        if canon and len(canon) >= 4 and ("PERSON", canon) not in seen:
            seen.add(("PERSON", canon))
            found.append({"text": canon, "type": "PERSON"})

    if include_locations:
        for loc in CLASSICAL_TURATS_LOCATIONS:
            loc_plain = strip_diacritics(loc)
            if re.search(rf"(?:^|\s|[بلفوك]){re.escape(loc_plain)}(?:\s|$|[،.؛:؟!])", clean):
                if ("LOC", loc) not in seen:
                    seen.add(("LOC", loc))
                    found.append({"text": loc, "type": "LOC"})
    return found


def _format_citation(rec: Dict[str, Any], fallback_idx: int) -> str:
    book = str(rec.get("book_title") or rec.get("title") or rec.get("book_id") or "كتاب").strip()
    vol = rec.get("juz") or rec.get("vol") or rec.get("volume")
    page = rec.get("page") or rec.get("page_num") or rec.get("page_id")
    if vol is not None and page is not None:
        return f"[{book}، ج {vol} / ص {page}]"
    if page is not None:
        return f"[{book}، ص {page}]"
    if rec.get("citation"):
        return str(rec["citation"])
    return f"[{book}، #{fallback_idx}]"


def load_corpus_passages(input_dir: Path, max_passages: int = DEFAULT_MAX_PASSAGES) -> List[Dict[str, Any]]:
    """Load corpus passages via shared runner/corpus_loader.py with strict precedence."""
    records = load_corpus_records(input_dir, max_pages=max_passages, min_chars=8)
    passages: List[Dict[str, Any]] = []
    for rec in records:
        passages.append(
            {
                "page_id": rec["page_id"],
                "book_id": rec["book_id"],
                "book_title": rec["book_title"],
                "citation": rec["citation"] or f"[{rec['book_title']}، #{rec['page'] or 1}]",
                "text": str(rec["text"])[:2000],
            }
        )
    return passages


_NER_WORKER = r'''
import json
import os
import re
import sys
from pathlib import Path
import torch
from transformers import pipeline

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
os.environ["HF_HOME"] = cfg["hf_cache_dir"]
min_score = float(cfg.get("min_ner_score", 0.72))
_TASHKIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")

device = 0 if torch.cuda.is_available() else -1
ner = pipeline(
    "token-classification",
    model=cfg["ner_model"],
    aggregation_strategy="simple",
    device=device,
)

results = []
for text in cfg["texts"]:
    ents = []
    try:
        # Strip tashkil before MSA-trained CAMeLBERT NER with exact offset mapping back to original text
        raw_slice = text[:1600]
        clean_chars = []
        offsets = []
        for i, ch in enumerate(raw_slice):
            if _TASHKIL_RE.match(ch):
                continue
            clean_chars.append(ch)
            offsets.append(i)
        clean_text = "".join(clean_chars)[:1200]
        preds = ner(clean_text)
        for p in preds:
            score = float(p.get("score", 1.0))
            if score < min_score:
                continue
            grp = str(p.get("entity_group") or p.get("entity") or "").upper()
            word = str(p.get("word") or "").strip()
            ps = p.get("start")
            pe = p.get("end")
            if isinstance(ps, int) and isinstance(pe, int) and 0 <= ps < pe <= len(offsets):
                orig_s = offsets[ps]
                orig_e = offsets[pe - 1] + 1
            else:
                orig_s, orig_e = ps, pe
            if "PER" in grp:
                ents.append({"text": word, "type": "PERSON", "start": orig_s, "end": orig_e, "score": round(score, 4)})
            elif "LOC" in grp:
                ents.append({"text": word, "type": "LOC", "start": orig_s, "end": orig_e, "score": round(score, 4)})
    except Exception:
        pass
    results.append(ents)

Path(cfg["out_json"]).write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
'''


def _extract_entities_camel_ner(
    texts: List[str], ner_model: str, hf_cache_dir: Path
) -> List[List[Dict[str, str]]]:
    py_bin = ensure_recipe_venv(
        "lab_turats_network",
        packages=[
            "transformers",
            "networkx",
            "polars",
            "pyarrow",
            "matplotlib",
            "arabic-reshaper",
            "python-bidi",
            "fpdf2",
            "uharfbuzz",
        ],
        system_site_packages=True,
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "ner_worker.py"
        cfg_json = tdir / "cfg.json"
        out_json = tdir / "out.json"
        worker_py.write_text(_NER_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "texts": texts,
                    "ner_model": ner_model,
                    "hf_cache_dir": str(hf_cache_dir),
                    "out_json": str(out_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"lab_turats_network NER worker gagal:\n{tail}")
        return json.loads(out_json.read_text(encoding="utf-8"))


def build_network_metrics(
    nodes_meta: Dict[str, Dict[str, Any]],
    edge_weights: Dict[Tuple[str, str], Dict[str, Any]],
    min_edge_weight: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any]:
    """Build NetworkX DiGraph (or pure-Python fallback), computing PageRank, Betweenness, and communities."""
    filtered_edges = [
        {"source": u, "target": v, **meta}
        for (u, v), meta in edge_weights.items()
        if int(meta.get("weight", 0)) >= min_edge_weight and u != v
    ]

    try:
        import networkx as nx  # type: ignore[import-not-found]

        G = nx.DiGraph()
        pr_graph = nx.DiGraph()
        for nid, meta in nodes_meta.items():
            G.add_node(
                nid,
                entity_type=meta["entity_type"],
                mentions=int(meta["mentions"]),
            )
            pr_graph.add_node(nid)
        for e in filtered_edges:
            w = int(e["weight"])
            kind = str(e["edge_kind"])
            G.add_edge(
                e["source"],
                e["target"],
                weight=w,
                edge_kind=kind,
                verbs=",".join(sorted(e.get("verbs", set()))),
            )
            pr_graph.add_edge(e["source"], e["target"], weight=w)
            # Treat co-occurrence edges as symmetric/undirected for PageRank so last-mentioned nodes don't become sinks
            if kind == "cooccurrence":
                if pr_graph.has_edge(e["target"], e["source"]):
                    pr_graph[e["target"]][e["source"]]["weight"] += w
                else:
                    pr_graph.add_edge(e["target"], e["source"], weight=w)

        pr = nx.pagerank(pr_graph, weight="weight") if pr_graph.number_of_nodes() > 0 else {}
        bw = nx.betweenness_centrality(pr_graph, weight="weight", normalized=True) if pr_graph.number_of_nodes() > 1 else {n: 0.0 for n in pr_graph.nodes()}

        ug = G.to_undirected()
        comm_map: Dict[str, int] = {}
        if ug.number_of_nodes() > 0 and ug.number_of_edges() > 0:
            try:
                comms = list(nx.algorithms.community.greedy_modularity_communities(ug, weight="weight"))
            except Exception:
                comms = list(nx.connected_components(ug))
            for cid, members in enumerate(comms):
                for m in members:
                    comm_map[str(m)] = cid
        for n in G.nodes():
            comm_map.setdefault(str(n), 0)

        entity_rows: List[Dict[str, Any]] = []
        for nid, meta in nodes_meta.items():
            deg = int(G.degree(nid))
            G.nodes[nid]["pagerank"] = round(float(pr.get(nid, 0.0)), 6)
            G.nodes[nid]["betweenness"] = round(float(bw.get(nid, 0.0)), 6)
            G.nodes[nid]["community_id"] = int(comm_map.get(nid, 0))
            entity_rows.append(
                {
                    "entity_id": nid,
                    "canonical_name": nid,
                    "entity_type": meta["entity_type"],
                    "mentions": int(meta["mentions"]),
                    "degree": deg,
                    "pagerank": round(float(pr.get(nid, 0.0)), 6),
                    "betweenness": round(float(bw.get(nid, 0.0)), 6),
                    "community_id": int(comm_map.get(nid, 0)),
                    "books": ", ".join(sorted(meta["books"])[:5]),
                }
            )
        entity_rows.sort(key=lambda r: (r["pagerank"], r["mentions"]), reverse=True)
        return entity_rows, filtered_edges, G
    except ImportError:
        # Pure-Python power-iteration PageRank & connected-components fallback when networkx is absent
        nodes = list(nodes_meta.keys())
        n = len(nodes)
        adj: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        undirected: Dict[str, Set[str]] = defaultdict(set)
        deg_map: Counter[str] = Counter()
        for e in filtered_edges:
            u, v, w = e["source"], e["target"], int(e["weight"])
            adj[u].append((v, w))
            if str(e.get("edge_kind")) == "cooccurrence":
                adj[v].append((u, w))
            undirected[u].add(v)
            undirected[v].add(u)
            deg_map[u] += 1
            deg_map[v] += 1

        pr = {u: (1.0 / n if n > 0 else 0.0) for u in nodes}
        for _ in range(25):
            new_pr = {u: 0.15 / max(1, n) for u in nodes}
            for u in nodes:
                out_edges = adj.get(u) or []
                total_w = sum(w for _, w in out_edges)
                if total_w > 0:
                    for v, w in out_edges:
                        new_pr[v] += 0.85 * pr[u] * (w / total_w)
            pr = new_pr

        # Connected components as communities
        comm_map: Dict[str, int] = {}
        cid = 0
        for u in nodes:
            if u in comm_map:
                continue
            stack = [u]
            while stack:
                cur = stack.pop()
                if cur in comm_map:
                    continue
                comm_map[cur] = cid
                stack.extend(undirected.get(cur, set()) - set(comm_map.keys()))
            cid += 1

        max_deg = max(deg_map.values(), default=1)
        entity_rows = []
        for nid, meta in nodes_meta.items():
            deg = int(deg_map.get(nid, 0))
            entity_rows.append(
                {
                    "entity_id": nid,
                    "canonical_name": nid,
                    "entity_type": meta["entity_type"],
                    "mentions": int(meta["mentions"]),
                    "degree": deg,
                    "pagerank": round(float(pr.get(nid, 0.0)), 6),
                    "betweenness": round(deg / max(1, max_deg * 2), 6),
                    "community_id": int(comm_map.get(nid, 0)),
                    "books": ", ".join(sorted(meta["books"])[:5]),
                }
            )
        entity_rows.sort(key=lambda r: (r["pagerank"], r["mentions"]), reverse=True)
        return entity_rows, filtered_edges, None


def write_graphml_file(
    graph_obj: Any,
    entity_rows: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    if graph_obj is not None:
        try:
            import networkx as nx  # type: ignore[import-not-found]

            nx.write_graphml(graph_obj, str(out_path))
            return
        except Exception:
            pass

    # Pure-stdlib GraphML XML writer
    ns = "http://graphml.graphdrawing.org/xmlns"
    root = ET.Element("graphml", {"xmlns": ns})
    for kid, kfor, kname, ktype in (
        ("d0", "node", "entity_type", "string"),
        ("d1", "node", "mentions", "int"),
        ("d2", "node", "pagerank", "double"),
        ("d3", "node", "community_id", "int"),
        ("d4", "edge", "weight", "int"),
        ("d5", "edge", "edge_kind", "string"),
    ):
        ET.SubElement(root, "key", {"id": kid, "for": kfor, "attr.name": kname, "attr.type": ktype})
    graph_el = ET.SubElement(root, "graph", {"id": "turats_network", "edgedefault": "directed"})
    for row in entity_rows:
        n_el = ET.SubElement(graph_el, "node", {"id": row["entity_id"]})
        ET.SubElement(n_el, "data", {"key": "d0"}).text = str(row["entity_type"])
        ET.SubElement(n_el, "data", {"key": "d1"}).text = str(row["mentions"])
        ET.SubElement(n_el, "data", {"key": "d2"}).text = str(row["pagerank"])
        ET.SubElement(n_el, "data", {"key": "d3"}).text = str(row["community_id"])
    for idx, e in enumerate(edges):
        e_el = ET.SubElement(graph_el, "edge", {"id": f"e{idx}", "source": e["source"], "target": e["target"]})
        ET.SubElement(e_el, "data", {"key": "d4"}).text = str(e["weight"])
        ET.SubElement(e_el, "data", {"key": "d5"}).text = str(e["edge_kind"])
    ET.ElementTree(root).write(str(out_path), encoding="utf-8", xml_declaration=True)


def _safe_note_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip().strip(".")
    return (cleaned or "entity")[:80]


def export_obsidian_entity_notes(
    notes_dir: Path,
    entity_rows: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    nodes_meta: Dict[str, Dict[str, Any]],
    max_notes: int = 200,
) -> int:
    """Export Obsidian-ready Markdown notes with [[wikilinks]] for top entities."""
    notes_dir.mkdir(parents=True, exist_ok=True)
    outgoing: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    incoming: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in edges:
        outgoing[e["source"]].append(e)
        incoming[e["target"]].append(e)

    written = 0
    for row in entity_rows[:max_notes]:
        name = row["canonical_name"]
        meta = nodes_meta.get(name, {})
        fname = f"{_safe_note_filename(name)}.md"
        lines: List[str] = [
            "---",
            f'title: "{name}"',
            f'entity_type: "{row["entity_type"]}"',
            f'mentions: {row["mentions"]}',
            f'pagerank: {row["pagerank"]}',
            f'betweenness: {row["betweenness"]}',
            f'community_id: {row["community_id"]}',
            "tags: [turats, entity-network]",
            "---",
            "",
            f"# {name}",
            "",
            f"- **Jenis Entitas:** `{row['entity_type']}`",
            f"- **Kemunculan:** `{row['mentions']}` | **PageRank:** `{row['pagerank']}` | **Komunitas:** `{row['community_id']}`",
            "",
        ]

        out_edges = sorted(outgoing.get(name, []), key=lambda x: x["weight"], reverse=True)[:15]
        in_edges = sorted(incoming.get(name, []), key=lambda x: x["weight"], reverse=True)[:15]
        if out_edges or in_edges:
            lines.append("## Jejaring & Sanad (Wikilinks)")
            for e in out_edges:
                verbs = ", ".join(sorted(e.get("verbs", set()))) or e["edge_kind"]
                lines.append(f"- -> [[{e['target']}]] (`{verbs}`, weight={e['weight']})")
            for e in in_edges:
                verbs = ", ".join(sorted(e.get("verbs", set()))) or e["edge_kind"]
                lines.append(f"- <- [[{e['source']}]] (`{verbs}`, weight={e['weight']})")
            lines.append("")

        citations = list(meta.get("citations") or [])[:8]
        if citations:
            lines.append("## Kutipan Sumber")
            for cit, excerpt in citations:
                lines.append(f"- **{cit}**: {excerpt}")
            lines.append("")

        (notes_dir / fname).write_text("\n".join(lines), encoding="utf-8")
        written += 1
    return written


def bundle_obsidian_entity_notes_zip(
    notes_dir: Path,
    zip_path: Path,
    *,
    remove_source_dir: bool = True,
) -> int:
    """Pack all Markdown notes in `notes_dir` into a single deterministic ZIP archive before Drive upload.

    Removes the unpacked `notes_dir` once the archive is finalized so Drive uploads 1 file instead of
    hundreds of individual `.md` files. Returns the total count of bundled Markdown notes.
    """
    md_files = sorted(p for p in notes_dir.glob("*.md") if p.is_file()) if notes_dir.exists() else []
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for md_path in md_files:
            arcname = f"obsidian_entity_notes/{md_path.name}"
            zf.write(md_path, arcname=arcname)
    if remove_source_dir and notes_dir.exists():
        shutil.rmtree(notes_dir, ignore_errors=True)
    return len(md_files)


def _write_entities_parquet(entity_rows: List[Dict[str, Any]], parquet_path: Path) -> bool:
    rows = entity_rows or [
        {
            "entity_id": "",
            "canonical_name": "",
            "entity_type": "PERSON",
            "mentions": 0,
            "degree": 0,
            "pagerank": 0.0,
            "betweenness": 0.0,
            "community_id": 0,
            "books": "",
        }
    ]
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pq.write_table(pa.Table.from_pylist(rows), str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(rows).write_parquet(str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        pd.DataFrame(rows).to_parquet(str(parquet_path), index=False)
        return True
    except Exception:
        parquet_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
        return False


def _render_network_chart(
    entity_rows: List[Dict[str, Any]],
    output_dir: Path,
) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        configure_matplotlib_arabic_font()
        top_persons = [r for r in entity_rows if r["entity_type"] == "PERSON"][:10]
        top_locs = sorted(
            [r for r in entity_rows if r["entity_type"] == "LOC"],
            key=lambda r: (int(r.get("mentions", 0)), float(r.get("pagerank", 0.0))),
            reverse=True,
        )[:10]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        if top_persons:
            axes[0].barh(
                [format_arabic_label(r["canonical_name"]) for r in top_persons][::-1],
                [r["pagerank"] for r in top_persons][::-1],
                color="#2563eb",
            )
        axes[0].set_title(format_arabic_label("Top Figures by PageRank"))
        axes[0].set_xlabel("PageRank")

        if top_locs:
            axes[1].barh(
                [format_arabic_label(r["canonical_name"]) for r in top_locs][::-1],
                [r["mentions"] for r in top_locs][::-1],
                color="#0d9488",
            )
        axes[1].set_title(format_arabic_label("Top Literary Geography (LOC)"))
        axes[1].set_xlabel("Mentions")

        fig.tight_layout()
        return save_preview_chart(fig, output_dir, filename="preview_chart.png")
    except Exception:
        out_path = output_dir / "preview_chart.png"
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return out_path


def run(
    ctx: Any,
    *,
    ner_fn: Optional[Callable[[List[str], str, Path], List[List[Dict[str, str]]]]] = None,
) -> None:
    ner_model = str(ctx.params.get("ner_model") or DEFAULT_NER_MODEL).strip()
    min_edge_weight = max(1, int(ctx.params.get("min_edge_weight") or DEFAULT_MIN_EDGE_WEIGHT))
    max_passages = max(1, min(15_000, int(ctx.params.get("max_passages") or DEFAULT_MAX_PASSAGES)))
    include_locations = bool(ctx.params.get("include_locations", True))
    export_obsidian_notes = bool(ctx.params.get("export_obsidian_notes", True))

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat korpus untuk ekstraksi jejaring tokoh, sanad & geografi sastra...")
    passages = load_corpus_passages(ctx.input_dir, max_passages=max_passages)
    if not passages:
        raise FileNotFoundError("Tidak ada korpus (.jsonl / .md / .txt) ditemukan pada drive_input.")

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(18, "Menyinkronkan cache CAMeLBERT NER (.tar.zst) dari Google Drive...")
        ctx.drive_io.sync_cache_bundle("camel_ner_hf", hf_cache_dir)

    ctx.report_progress(35, f"Menjalankan ekstraksi NER ({ner_model}) + pola sanad & kunyah...")
    do_ner = ner_fn or _extract_entities_camel_ner
    ner_batches = do_ner([p["text"] for p in passages], ner_model, hf_cache_dir)

    nodes_meta: Dict[str, Dict[str, Any]] = {}
    edge_weights: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _register_node(name: str, etype: str, book: str, citation: str, excerpt: str) -> None:
        if not name:
            return
        if name not in nodes_meta:
            nodes_meta[name] = {
                "entity_type": etype,
                "mentions": 0,
                "books": set(),
                "citations": [],
            }
        meta = nodes_meta[name]
        meta["mentions"] += 1
        meta["books"].add(book)
        if len(meta["citations"]) < 10:
            pair = (citation, excerpt)
            if pair not in meta["citations"]:
                meta["citations"].append(pair)

    def _add_edge(u: str, v: str, kind: str, verb: str = "") -> None:
        if not u or not v or u == v:
            return
        key = (u, v)
        if key not in edge_weights:
            edge_weights[key] = {"weight": 0, "edge_kind": kind, "verbs": set()}
        edge_weights[key]["weight"] += 1
        if kind == "isnad":
            edge_weights[key]["edge_kind"] = "isnad"
        if verb:
            edge_weights[key]["verbs"].add(verb)

    # Pre-pass: count standalone LOC & PERSON occurrences across snapped NER + rule-based hits for conditional proclitic stripping
    corpus_loc_counts: Counter[str] = Counter()
    corpus_person_counts: Counter[str] = Counter()
    snapped_batches: List[List[Dict[str, str]]] = []
    for passage, ner_ents in zip(passages, ner_batches):
        snapped = snap_ner_spans_to_word_boundaries(passage["text"], ner_ents)
        snapped_batches.append(snapped)
        for ent in snapped:
            et = str(ent.get("type") or "").upper()
            tok = strip_diacritics(str(ent.get("text") or "")).strip()
            if not tok:
                continue
            if et == "LOC":
                corpus_loc_counts[tok] += 1
            elif et == "PERSON":
                corpus_person_counts[tok] += 1

    total_isnad_chains = 0
    for passage, ner_ents in zip(passages, snapped_batches):
        text = passage["text"]
        book = passage["book_title"]
        cit = passage["citation"]

        raw_passage_entities: List[Tuple[str, str]] = []
        seen_in_passage: Set[str] = set()

        combined_raw = list(ner_ents) + extract_rule_based_entities(text, include_locations=include_locations)
        for ent in combined_raw:
            etype = str(ent.get("type") or "PERSON").upper()
            if etype == "LOC" and not include_locations:
                continue
            for part_text in _split_coordinated_entity(str(ent.get("text") or ""), etype):
                canon = normalize_arabic_entity(
                    part_text,
                    etype,
                    corpus_loc_counts=corpus_loc_counts,
                    corpus_person_counts=corpus_person_counts,
                )
                if not canon or len(canon) < 2:
                    continue
                if canon not in seen_in_passage:
                    seen_in_passage.add(canon)
                    raw_passage_entities.append((canon, etype))

        # Span-merge sub-names (e.g. drop زيد when أبو زيد is present in same passage)
        passage_entities = resolve_passage_entities(raw_passage_entities)
        passage_verified_persons: Set[str] = set()
        for canon, etype in passage_entities:
            kwic = _extract_kwic_excerpt(text, canon)
            _register_node(canon, etype, book, cit, kwic)
            if etype == "PERSON":
                passage_verified_persons.add(canon)

        # Isnad directed transmission edges: require BOTH endpoints to be verified PERSON entities
        if len(passage_verified_persons) >= 2:
            for chain in extract_isnad_chains(text, valid_persons=passage_verified_persons):
                src = chain["from"]
                tgt = chain["to"]
                verb = chain["verb"]
                if src and tgt and src != tgt:
                    _add_edge(src, tgt, "isnad", verb=verb)
                    total_isnad_chains += 1

        # Co-occurrence edges within passage (capped to avoid dense noise)
        capped = passage_entities[:15]
        for i in range(len(capped)):
            for j in range(i + 1, len(capped)):
                u, _ = capped[i]
                v, _ = capped[j]
                _add_edge(u, v, "cooccurrence")

    # Merge orthographic variants (أ/إ/آ, ى/ي, ة/ه) into single canonical nodes before metrics & export
    nodes_meta, edge_weights = merge_orthographic_entity_variants(nodes_meta, edge_weights)

    min_mentions = max(1, int(ctx.params.get("min_mentions") or 1))
    drop_singletons = bool(ctx.params.get("drop_singletons", False))
    if min_mentions > 1:
        nodes_meta = {k: v for k, v in nodes_meta.items() if int(v.get("mentions", 0)) >= min_mentions}
        edge_weights = {
            (u, v): m for (u, v), m in edge_weights.items() if u in nodes_meta and v in nodes_meta
        }

    ctx.report_progress(70, "Menghitung PageRank, Betweenness Centrality, dan deteksi komunitas graf...")
    entity_rows, filtered_edges, graph_obj = build_network_metrics(
        nodes_meta,
        edge_weights,
        min_edge_weight=min_edge_weight,
    )
    if drop_singletons:
        entity_rows = [r for r in entity_rows if int(r.get("degree", 0)) > 0]

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_graphml_file(graph_obj, entity_rows, filtered_edges, out_dir / "network.graphml")
    _write_entities_parquet(entity_rows, out_dir / "entities.parquet")

    notes_written = 0
    notes_bundled = 0
    notes_zip_path = out_dir / "obsidian_entity_notes.zip"
    if export_obsidian_notes:
        notes_dir = out_dir / "obsidian_entity_notes"
        notes_written = export_obsidian_entity_notes(
            notes_dir,
            entity_rows,
            filtered_edges,
            nodes_meta,
        )
        notes_bundled = bundle_obsidian_entity_notes_zip(
            notes_dir,
            notes_zip_path,
            remove_source_dir=True,
        )

    chart_path = _render_network_chart(entity_rows, out_dir)
    person_count = sum(1 for r in entity_rows if r["entity_type"] == "PERSON")
    loc_count = sum(1 for r in entity_rows if r["entity_type"] == "LOC")
    communities = len({r["community_id"] for r in entity_rows}) if entity_rows else 0

    top_lines = [
        f"- {r['canonical_name']} ({r['entity_type']}) — PR={r['pagerank']:.4f}, mentions={r['mentions']}, comm={r['community_id']}"
        for r in entity_rows[:12]
    ]
    render_report_pdf(
        out_dir,
        title="Turats Entity, Isnad & Literary Geography Network",
        sections=[
            (
                "Graph Summary",
                f"Entities: {len(entity_rows)} (PERSON={person_count}, LOC={loc_count})\n"
                f"Edges: {len(filtered_edges)} (Isnad chains extracted={total_isnad_chains})\n"
                f"Communities detected: {communities} | Obsidian notes bundled: {notes_bundled} (obsidian_entity_notes.zip)",
            ),
            ("Top Central Entities (PageRank)", "\n".join(top_lines) or "No entities extracted."),
        ],
        image_paths=[chart_path] if chart_path else None,
        image_captions={"preview_chart.png": "Figure 1: Turats Entity, Isnad & Literary Geography Network"},
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
    )

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if hf_cache_dir.exists():
            ctx.drive_io.upload_cache_bundle_atomic("camel_ner_hf", hf_cache_dir)

    write_summary_markdown(
        out_dir,
        title="Turats Entity, Isnad & Literary Geography Network",
        metadata={
            "ner_model": ner_model,
            "passages_analyzed": len(passages),
            "entities_total": len(entity_rows),
            "persons": person_count,
            "locations": loc_count,
            "edges_total": len(filtered_edges),
            "isnad_chains": total_isnad_chains,
            "communities": communities,
            "obsidian_notes_written": notes_written,
            "obsidian_notes_bundled": notes_bundled,
            "obsidian_notes_archive": "obsidian_entity_notes.zip" if export_obsidian_notes else None,
        },
        highlights=[
            f"Built turats network with {len(entity_rows)} nodes ({person_count} PERSON, {loc_count} LOC) and {len(filtered_edges)} edges.",
            f"Extracted {total_isnad_chains} directed isnad chains and detected {communities} communities.",
            f"Bundled {notes_bundled} Obsidian entity notes into `obsidian_entity_notes.zip`.",
            *(top_lines[:5]),
        ],
    )
    ctx.report_progress(96, "lab_turats_network selesai.")
