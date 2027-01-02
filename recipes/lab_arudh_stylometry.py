"""Wave 2 Recipe (Zone 3 — Meja C): Arabic 'Arudh Scansion (16-Bahr Engine + Optional ByT5) & Authorship Stylometry."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from corpus_loader import load_corpus_records
from reporting import find_arabic_font, render_report_pdf, write_summary_markdown
from uv_env import ensure_recipe_venv, resolve_constraints_path, run_worker_subprocess

RECIPE_META = {
    "name": "lab_arudh_stylometry",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "cpu",
}

MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")

ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
ARABIC_WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
BIDI_CONTROL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\u200b\u200c\u200d\ufeff]")
DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")

# 16 classical Khalil-bin-Ahmad hemistich canonical binary patterns (1=harakah, 0=sukun)
CLASSICAL_BUHUR: List[Tuple[str, str]] = [
    ("الطويل", "110101101010110101101010"),
    ("المديد", "1011010101101011010"),
    ("البسيط", "10101101011010101101110"),
    ("الوافر", "1101110110111011010"),
    ("الكامل", "111011011101101110110"),
    ("الهزج", "11010101101010"),
    ("الرجز", "101011010101101010110"),
    ("الرمل", "101101010110101011010"),
    ("السريع", "1010110101011010110"),
    ("المنسرح", "101011010101011010110"),
    ("الخفيف", "101101010101101011010"),
    ("المضارع", "11010101011010"),
    ("المقتضب", "10101011010110"),
    ("المجتث", "10101101011010"),
    ("المتقارب", "11010110101101011010"),
    ("المتدارك", "10110101101011010110"),
]

# Canonical + standard zihafat/ilal hemistich templates for each of the 16 classical buhur
CLASSICAL_BUHUR_TEMPLATES: Dict[str, List[str]] = {
    "الطويل": [
        "110101101010110101101010",  # فعولن مفاعيلن فعولن مفاعيلن
        "11010110101011010110110",   # فعولن مفاعيلن فعولن مفاعلن (standard arudh/darb)
        "110111010101101110110",     # فعول مفاعيلن فعول مفاعلن (qabd)
        "1101110101011010110110",    # فعول مفاعيلن فعولن مفاعلن
        "1101011010101101110110",    # فعولن مفاعيلن فعول مفاعلن
        "1101011010101101011010",    # فعولن مفاعيلن فعولن فعولن (mahdhuf darb)
    ],
    "المديد": [
        "1011010101101011010",       # فاعلاتن فاعلن فاعلاتن
        "10110101011010110",         # فاعلاتن فاعلن فاعلن
    ],
    "البسيط": [
        "10101101011010101101110",   # مستفعلن فاعلن مستفعلن فعلن
        "10101101011010101101010",   # مستفعلن فاعلن مستفعلن فعْلن
        "110110111010101101110",     # متفعلن فعلن مستفعلن فعلن
        "1010110101101010110",       # مجزوء البسيط: مستفعلن فاعلن مستفعلن
        "101011011101010110",        # مجزوء البسيط (خبن)
    ],
    "الوافر": [
        "1101110110111011010",       # مفاعلتن مفاعلتن فعولن
        "1101010110101011010",       # مفاعلْتن مفاعلْتن فعولن (asb)
        "1101110110101011010",       # مفاعلتن مفاعلْتن فعولن
        "1101010110111011010",       # مفاعلْتن مفاعلتن فعولن
        "11011101101110",            # مجزوء الوافر: مفاعلتن مفاعلتن
        "11010101101110",            # مجزوء الوافر (عصب الأول)
        "11011101101010",            # مجزوء الوافر (عصب الثاني)
    ],
    "الكامل": [
        "111011011101101110110",     # متفاعلن متفاعلن متفاعلن
        "101011011101101110110",     # متْفاعلن متفاعلن متفاعلن (idmar)
        "111011010101101110110",
        "111011011101101010110",
        "101011010101101110110",
        "11101101110110111010",      # مقطوع
        "11101101110110",            # مجزوء الكامل: متفاعلن متفاعلن
        "10101101110110",            # مجزوء الكامل (إضمار الأول)
        "11101101010110",            # مجزوء الكامل (إضمار الثاني)
        "10101101010110",            # مجزوء الكامل (إضمار التفعيلتين)
        "1110110111011010",          # مجزوء الكامل المرفل
        "1110110111010",             # مجزوء الكامل المقطوع
    ],
    "الهزج": ["11010101101010"],
    "الرجز": [
        "101011010101101010110",     # مستفعلن x3
        "11011010101101010110",      # متفعلن مستفعلن مستفعلن
        "10101101010110",            # مجزوء الرجز: مستفعلن مستفعلن
        "1101101010110",             # مجزوء الرجز (خبن)
        "1010110110110",             # مجزوء الرجز (خبن الثاني)
        "10101101010110101010",      # مشطور الرجز (مقطوع)
    ],
    "الرمل": [
        "101101010110101011010",     # فاعلاتن فاعلاتن فاعلاتن
        "1011010101101010110",       # فاعلاتن فاعلاتن فاعلن (mahdhuf)
        "10110101011010",            # مجزوء الرمل: فاعلاتن فاعلاتن
        "1110101011010",             # مجزوء الرمل (خبن)
        "1011010111010",             # مجزوء الرمل (خبن الثاني)
    ],
    "السريع": [
        "1010110101011010110",       # مستفعلن مستفعلن فاعلن
        "101011010101101010",        # مستفعلن مستفعلن فعْلن
    ],
    "المنسرح": ["101011010101011010110"],
    "الخفيف": [
        "101101010101101011010",     # فاعلاتن مستفعلن فاعلاتن
        "111101010101101011010",     # فعلاتن مستفعلن فاعلاتن
        "10110101101101011010",      # فاعلاتن متفعلن فاعلاتن
        "10110101010110",            # مجزوء الخفيف: فاعلاتن مستفعلن
        "1110101010110",             # مجزوء الخفيف (خبن)
        "1011010110110",             # مجزوء الخفيف (خبن الثاني)
    ],
    "المضارع": ["11010101011010"],
    "المقتضب": ["10101011010110"],
    "المجتث": ["10101101011010"],
    "المتقارب": [
        "11010110101101011010",      # فعولن x4
        "1101011010110101101",       # فعولن x3 فعول
        "110101101011010110",        # فعولن x3 فعو
        "110101101011010",           # مجزوء المتقارب: فعولن x3
        "1101011010110",             # مجزوء المتقارب المحذوف
    ],
    "المتدارك": [
        "10110101101011010110",      # فاعلن x4
        "1110111011101110",          # فعلن x4 (khabab)
        "1010101010101010",          # فعْلن x4
    ],
}

# Curated Classical Arabic Huruf Ma'ani & function words for stylometry (Tahqiq al-Nisbah)
DEFAULT_HURUF_MAANI: List[str] = [
    "في", "من", "على", "إلى", "عن", "أن", "إن", "ما", "لا", "قد",
    "ثم", "بل", "لكن", "إذ", "إذا", "حيث", "لم", "لن", "ليس", "كان",
    "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين",
    "مع", "عند", "بين", "قبل", "بعد", "فوق", "تحت", "دون", "غير", "سوى",
    "أو", "أم", "حتى", "كي", "لكي", "لأن", "كما", "مثل", "كل", "بعض",
    "أي", "كيف", "متى", "أين", "هل", "ألا", "أما", "إما", "لولا", "لو",
    "إنما", "فإن", "وإن", "ولا", "وما", "وقد", "فقد", "ولم", "فلم", "ولكن",
    "منها", "منه", "فيه", "فيها", "عليه", "عليها", "إليه", "إليها", "بها", "به",
]

SHAMSIYYAH = set("تثدذرزسشصضطظلن")
HARAKAT = set("\u064E\u064F\u0650")  # fatha, damma, kasra
TANWIN = {"\u064B": "\u064Eنْ", "\u064C": "\u064Fنْ", "\u064D": "\u0650نْ"}
SHADDAH = "\u0651"
SUKUN = "\u0652"
MAD_LETTERS = set("اويى")
WEAK_ITHLAQ_LETTERS = set("اويى")

# Particles, prepositions, hamzat qath' nouns/verbs, and Divine names starting with ال
# that are NOT definite article (al-ta'rif) and must never undergo hamzah-washl reduction.
NON_AL_TARIF_WORDS = {
    "الى", "إلى", "الا", "إلا", "اليه", "إليه", "اليها", "إليها",
    "اليهم", "إليهم", "اليهن", "إليهن", "اليهما", "إليهما",
    "اليك", "إليك", "اليكم", "إليكم", "اليكما", "إليكما",
    "الينا", "إلينا", "الي", "إلي",
    "الوان", "ألوان", "الفاظ", "ألفاظ", "القاء", "إلقاء",
    "الحان", "ألحان", "الهام", "إلهام", "الله", "اللهم",
    "الف", "ألف", "الاف", "آلاف", "الم", "ألم", "الام", "آلام",
    "اله", "إله", "الهة", "آلهة", "اليس", "أليس", "الان", "الآن",
}

# Relative pronouns with double-lam in prosodic spelling (not eliding into dha/ta)
ISM_MAUSHUL_MAP: Dict[str, Tuple[str, str]] = {
    "الذي": ("أَلْلَذِي", "لْلَذِي"),
    "التي": ("أَلْلَتِي", "لْلَتِي"),
    "الذين": ("أَلْلَذِينَ", "لْلَذِينَ"),
}

# Classical Arabic words containing an unpronounced/hidden alif (alif mahdzufah)
# Note: "الله" and "اللهم" retain leading 'ا' so non-al-ta'rif checks remain valid.
ALIF_MAHDZUFAH_MAP: Dict[str, str] = {
    "الله": "الْلَاه",
    "اللهم": "الْلَاهُمْمَ",
    "إله": "إِلَاه",
    "اله": "إِلَاه",
    "إلهي": "إِلَاهِي",
    "لكن": "لَاكِنْ",
    "لكنه": "لَاكِنْنَهُ",
    "لكنها": "لَاكِنْنَهَا",
    "لكنهم": "لَاكِنْنَهُمْ",
    "هذا": "هَاذَا",
    "هذه": "هَاذِهِ",
    "هذان": "هَاذَانِ",
    "هذين": "هَاذَيْنِ",
    "هؤلاء": "هَاؤُلَاءِ",
    "ذلك": "ذَالِكَ",
    "ذلكم": "ذَالِكُمْ",
    "أولئك": "أُولَائِكَ",
    "اولئك": "أُولَائِكَ",
    "طه": "طَاهَا",
    "داود": "دَاوُود",
}

RARE_BUHUR = frozenset({"الهزج", "المضارع", "المقتضب"})
UNKNOWN_BAHR_LABEL = "غير محدد"
UNKNOWN_CONFIDENCE_THRESHOLD = 0.55

_VALID_INPUT_MODES = ("auto", "poetry_only", "mixed_prose")

_HEMI_SPLIT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*\*{3,}\s*"),
    re.compile(r"\s*\.{3,}\s*"),
    re.compile(r"\s*[—–]\s*"),
    re.compile(r"\s*\t+\s*"),
    re.compile(r"\s{4,}"),
    re.compile(r"(?:\s+-\s*|\s*-\s+)"),
    re.compile(r"(?:\s+\|\s*|\s*\|\s+)"),
)

_POETRY_CUE_RE = re.compile(
    r"(?:قال\s+الشاعر|وقال\s+الشاعر|قول\s+الشاعر|الشاعر\s*:|قال\s*:|وقال\s*:|قوله\s*:|قولهم\s*:|"
    r"وله\s+أيض(?:اً|ًا|ا)?|وله\s+ايض(?:اً|ًا|ا)?|وقال\s+أيض(?:اً|ًا|ا)?|وقال\s+ايض(?:اً|ًا|ا)?|وقال\s+آخر|وقال\s+اخر|"
    r"كقوله|كقول|ومنه\s+قول|أنشد|وأنشد|ينشد|البيت\s*:|الشاهد\s*:|في\s+شعره|قول\s+أبي|قال\s+أبو)"
)
_VERSE_LEADIN_ONLY_RE = re.compile(
    r"^\s*(?:و)?(?:له\s+أيض(?:اً|ًا|ا)?|له\s+ايض(?:اً|ًا|ا)?|قال\s+أيض(?:اً|ًا|ا)?|قال\s+ايض(?:اً|ًا|ا)?|"
    r"قال\s+آخر|قال\s+اخر|قال\s+بعضهم|قال\s+الشاعر|قول\s+الشاعر|قوله|كقوله|ومنه\s+قوله|"
    r"منه|من\s+شعره|من\s+قصيدة|أنشد|انشد|قال|البيت|الشاهد|أجاب|اجاب)"
    r"(?:\s+في\s+[\u0621-\u065F\u0670]+(?:\s+[\u0621-\u065F\u0670]+){0,3})?"
    r"\s*[:：؛.\-–—]*\s*(?:[\(\[]\s*[0-9\u0660-\u0669\u06F0-\u06F9]{1,3}\s*[\)\]])?\s*$"
)
_VERSE_INLINE_LEADIN_RE = re.compile(
    r"^\s*(?:و)?(?:"
    r"له\s+أيض(?:اً|ًا|ا)?|له\s+ايض(?:اً|ًا|ا)?|قال\s+أيض(?:اً|ًا|ا)?|قال\s+ايض(?:اً|ًا|ا)?|"
    r"قال\s+آخر|قال\s+اخر|قال\s+بعضهم|قال\s+الشاعر|قول\s+الشاعر|ومنه\s+قوله|"
    r"منه|من\s+شعره|من\s+قصيدة|كقوله|قوله|أنشد(?:نا)?|انشد(?:نا)?|قال|البيت|الشاهد"
    r")(?:\s+(?:[\u0621-\u065F\u0670]+\s+){0,3})?\s*[:：]\s*(.+)$"
)
_VERSE_TRAILING_APPARATUS_RE = re.compile(
    r"(?:[\s،.؛\-–—]+)(?:(?:في|وفي)\s+)?(?:"
    r"الفوات|الديوان|الأغاني|الاغاني|العقد|البيان|الحماسة|المفضليات|الأمالي|الامالي|"
    r"الوفيات|المعجم|التذكرة|اليتيمة|الذخيرة|الحلبة|نسخة|رواية|الأصل|الاصل|المطبوعة|الهامش"
    r")\s*[:：]\s*[\u0621-\u065F\u0670]+(?:\s+[\u0621-\u065F\u0670]+){0,6}\s*[.،؛]?\s*$"
)
_VERSE_TRAILING_PROSE_LEADIN_RE = re.compile(
    r"(?:[\s،.؛\-–—]+)(?:و)?(?:"
    r"منه|من\s+شعره|من\s+قصيدة|"
    r"له\s+أيض(?:اً|ًا|ا)?|له\s+ايض(?:اً|ًا|ا)?|له\s+في\s+[\u0621-\u065F\u0670]+|"
    r"قال\s+أيض(?:اً|ًا|ا)?|قال\s+ايض(?:اً|ًا|ا)?|قال\s+الشاعر|قال\s+آخر|قال\s+اخر|قال\s+بعضهم|قال|"
    r"قوله|كقوله|ومنه\s+قوله|أنشد(?:نا)?|انشد(?:نا)?|في\s+مثله|غيره"
    r")\s*[:：]\s*$"
)
_FOOTNOTE_BRACKET_RE = re.compile(r"[\(\[\{]\s*[0-9\u0660-\u0669\u06F0-\u06F9]{1,4}\s*[\)\]\}]")
_FOOTNOTE_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_FOOTNOTE_ATTACHED_RE = re.compile(r"(?<=[\u0621-\u065F\u0670])[0-9\u0660-\u0669\u06F0-\u06F9]{1,4}(?![0-9\u0660-\u0669\u06F0-\u06F9])")
_FOOTNOTE_BEFORE_HEMI_RE = re.compile(r"\s+[0-9\u0660-\u0669\u06F0-\u06F9]{1,4}(?=\s*(?:\*{3,}|[—–|]))")
_FOOTNOTE_TRAILING_RE = re.compile(r"(?:\s+[-–—]?\s*)[0-9\u0660-\u0669\u06F0-\u06F9]{1,4}\s*$")
_PROSE_START_RE = re.compile(
    r"^(?:[-–—•*\s\d\u0660-\u0669|]*)(?:باب|الباب|فصل|الفصل|المبحث|المسألة|القاعدة|انظر|راجع|حاشية|المصدر|صفحة|النتيجة|قال|حدثنا|حدثني|أخبرنا|أخبرني|روى|سمعت)\b"
)
_SHAMELA_METER_TAG_RE = re.compile(r"(?://\s*من\s+[^/\n]+//|\[\s*من\s+[^\]]+\])")
_OCR_TABLE_PIPE_RE = re.compile(r"\|[\d\u0660-\u0669]{2,}")

# Contextual Presentation Forms-B table (isolated, final, initial, medial) for fallback Arabic shaping
_ARABIC_FORMS_B: Dict[str, Tuple[str, str, Optional[str], Optional[str]]] = {
    "ء": ("\uFE80", "\uFE80", None, None),
    "آ": ("\uFE81", "\uFE82", None, None),
    "أ": ("\uFE83", "\uFE84", None, None),
    "ؤ": ("\uFE85", "\uFE86", None, None),
    "إ": ("\uFE87", "\uFE88", None, None),
    "ئ": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),
    "ا": ("\uFE8D", "\uFE8E", None, None),
    "ب": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),
    "ة": ("\uFE93", "\uFE94", None, None),
    "ت": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),
    "ث": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),
    "ج": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),
    "ح": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),
    "خ": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),
    "د": ("\uFEA9", "\uFEAA", None, None),
    "ذ": ("\uFEAB", "\uFEAC", None, None),
    "ر": ("\uFEAD", "\uFEAE", None, None),
    "ز": ("\uFEAF", "\uFEB0", None, None),
    "س": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),
    "ش": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),
    "ص": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),
    "ض": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),
    "ط": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),
    "ظ": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),
    "ع": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),
    "غ": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),
    "ف": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),
    "ق": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),
    "ك": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),
    "ل": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),
    "م": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),
    "ن": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),
    "ه": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),
    "و": ("\uFEED", "\uFEEE", None, None),
    "ى": ("\uFEEF", "\uFEF0", None, None),
    "ي": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),
}
_LAM_ALIF_LIGATURES: Dict[str, Tuple[str, str]] = {
    "آ": ("\uFEF5", "\uFEF6"),
    "أ": ("\uFEF7", "\uFEF8"),
    "إ": ("\uFEF9", "\uFEFA"),
    "ا": ("\uFEFB", "\uFEFC"),
}
_HAS_ARABIC_ANY_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_FIRST_STRONG_CHAR_RE = re.compile(r"[A-Za-z\u0600-\u06FF]")
_ARABIC_RUN_CHUNK_RE = re.compile(r"[\u0600-\u06FF]+(?:\s+[\u0600-\u06FF]+)*")
_MIRROR_PAIRS = str.maketrans("()[]{}<>«»", ")(][}{><»«")


def _pure_python_reshape_arabic(text: str) -> str:
    """Pure-Python contextual Arabic reshaper to Presentation Forms-B (fallback when arabic_reshaper is absent)."""
    chars = [ch for ch in unicodedata.normalize("NFC", text) if not ARABIC_DIACRITICS_RE.match(ch)]
    out: List[str] = []
    n = len(chars)
    i = 0
    prev_connects_after = False
    while i < n:
        ch = chars[i]
        if ch == "\u0640":
            out.append(ch)
            prev_connects_after = True
            i += 1
            continue
        if ch not in _ARABIC_FORMS_B:
            out.append(ch)
            prev_connects_after = False
            i += 1
            continue
        # Handle Lam-Alif ligatures
        if ch == "ل" and i + 1 < n and chars[i + 1] in _LAM_ALIF_LIGATURES:
            iso_lig, fin_lig = _LAM_ALIF_LIGATURES[chars[i + 1]]
            out.append(fin_lig if prev_connects_after else iso_lig)
            prev_connects_after = False
            i += 2
            continue

        iso, fin, ini, med = _ARABIC_FORMS_B[ch]
        can_connect_after = ini is not None
        nxt = chars[i + 1] if i + 1 < n else ""
        next_connects_before = (nxt in _ARABIC_FORMS_B) or (nxt == "\u0640")
        connect_left = can_connect_after and next_connects_before
        connect_right = prev_connects_after

        if connect_right and connect_left and med is not None:
            out.append(med)
        elif connect_right:
            out.append(fin)
        elif connect_left and ini is not None:
            out.append(ini)
        else:
            out.append(iso)

        prev_connects_after = connect_left
        i += 1
    return "".join(out)


def _pure_python_bidi_rtl(reshaped: str) -> str:
    """Visual RTL BiDi reordering preserving embedded LTR Latin/numeric tokens."""
    # Reverse whole string, mirror brackets, then un-reverse embedded ASCII/digit runs
    rev = reshaped[::-1].translate(_MIRROR_PAIRS)
    return re.sub(r"[A-Za-z0-9._:/+-]+", lambda m: m.group(0)[::-1], rev)


def _matplotlib_has_native_bidi() -> bool:
    """Return True when Matplotlib >= 3.11 native HarfBuzz/FriBidi text layout is active."""
    try:
        import matplotlib.ft2font as ft2  # type: ignore[import-not-found]

        return hasattr(ft2, "LayoutItem")
    except Exception:
        return False


def shape_arabic_for_chart(text: str, *, force: bool = False) -> str:
    """Reshape and apply BiDi visual ordering to Arabic text when native Matplotlib BiDi is absent."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    if not _HAS_ARABIC_ANY_RE.search(s):
        return s
    if re.search(r"[\uFB50-\uFDFF\uFE70-\uFEFF]", s):
        return s
    if not force and _matplotlib_has_native_bidi():
        return s

    try:
        import arabic_reshaper  # type: ignore[import-not-found]
        try:
            from bidi.algorithm import get_display  # type: ignore[import-not-found]
        except ImportError:
            from bidi import get_display  # type: ignore[import-not-found]

        def _shape_with_libs(line: str) -> str:
            if not _HAS_ARABIC_ANY_RE.search(line):
                return line
            first_strong = _FIRST_STRONG_CHAR_RE.search(line)
            if first_strong and first_strong.group(0).isascii():
                return _ARABIC_RUN_CHUNK_RE.sub(
                    lambda m: str(get_display(arabic_reshaper.reshape(m.group(0)))),
                    line,
                )
            return str(get_display(arabic_reshaper.reshape(line)))

        if "\n" in s:
            return "\n".join(_shape_with_libs(ln) for ln in s.splitlines())
        return _shape_with_libs(s)
    except Exception:
        def _shape_fallback(line: str) -> str:
            if not _HAS_ARABIC_ANY_RE.search(line):
                return line
            first_strong = _FIRST_STRONG_CHAR_RE.search(line)
            if first_strong and first_strong.group(0).isascii():
                return _ARABIC_RUN_CHUNK_RE.sub(
                    lambda m: _pure_python_bidi_rtl(_pure_python_reshape_arabic(m.group(0))),
                    line,
                )
            return _pure_python_bidi_rtl(_pure_python_reshape_arabic(line))

        if "\n" in s:
            return "\n".join(_shape_fallback(ln) for ln in s.splitlines())
        return _shape_fallback(s)


def resolve_verified_arabic_font(
    cache_dir: Optional[Path] = None,
    allow_download: bool = False,
) -> Optional[Path]:
    """Locate an Arabic font and verify it carries Arabic + Presentation Forms-B glyphs."""
    cand = find_arabic_font(cache_dir=cache_dir, allow_download=allow_download)
    if cand is None or not cand.is_file():
        return None
    try:
        from reporting import _get_font_cmap

        cmap = _get_font_cmap(cand)
        if cmap and (0x0627 not in cmap or 0xFE8D not in cmap):
            # Font lacks Arabic Presentation Forms-B glyphs; try allowing Amiri/Noto download if requested
            if allow_download:
                retry = find_arabic_font(cache_dir=cache_dir, allow_download=True)
                if retry is not None and retry.is_file():
                    return retry
    except Exception:
        pass
    return cand


def clean_verse_candidate(line: str) -> Tuple[Optional[str], bool]:
    """Strip prose lead-in phrases (e.g. 'وله أيضًا:', 'قال:') and footnote digits from a candidate verse.

    Returns `(cleaned_verse_or_none, had_prose_intro_break)`.
    """
    s = BIDI_CONTROL_RE.sub("", line or "").strip()
    if not s:
        return (None, False)
    s = re.sub(r"<sup\b[^>]*>.*?</sup>", " ", s, flags=re.IGNORECASE | re.DOTALL).strip()
    if _VERSE_LEADIN_ONLY_RE.match(s):
        return (None, True)

    had_intro = False
    m_in = _VERSE_INLINE_LEADIN_RE.match(s)
    if m_in:
        s = m_in.group(1).strip()
        had_intro = True

    s = _SHAMELA_METER_TAG_RE.sub(" ", s).strip()
    s = _FOOTNOTE_BRACKET_RE.sub(" ", s)
    s = _FOOTNOTE_SUPERSCRIPT_RE.sub("", s)
    s = _FOOTNOTE_ATTACHED_RE.sub("", s)
    s = _FOOTNOTE_BEFORE_HEMI_RE.sub("", s)
    s = _FOOTNOTE_TRAILING_RE.sub("", s)
    for _ in range(4):
        prev = s
        s = _VERSE_TRAILING_PROSE_LEADIN_RE.sub("", s).strip()
        s = _VERSE_TRAILING_APPARATUS_RE.sub("", s).strip()
        s = _FOOTNOTE_TRAILING_RE.sub("", s).strip()
        if s == prev:
            break
    s = re.sub(r"[\s:：؛\-–—]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return (None, had_intro)
    return (s, had_intro)


def normalize_verse_for_dedup(verse: str) -> str:
    """Produce a normalized Arabic-only key to detect duplicate verse candidates."""
    s = BIDI_CONTROL_RE.sub("", verse or "")
    s = ARABIC_DIACRITICS_RE.sub("", s).replace("\u0640", "")
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    words = ARABIC_WORD_RE.findall(s)
    return " ".join(words)


def deduplicate_verses(verses: List[str]) -> List[str]:
    """Remove duplicate verses (after orthographic normalization) while preserving first-seen order."""
    seen: set[str] = set()
    out: List[str] = []
    for v in verses:
        key = normalize_verse_for_dedup(v)
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def resolve_arudh_model_ref(ref: str) -> Tuple[str, str]:
    """Disambiguate Drive model references (drive:<name>, models/<name>) from HF repo IDs."""
    raw = ref.strip()
    if raw.startswith("drive:"):
        name = raw[len("drive:") :].strip()
        if not name or name in (".", "..") or ".." in name or not MODEL_NAME_RE.match(name):
            raise ValueError(f"Nama model Drive tidak valid: '{name}'")
        return ("drive", name)
    if raw.startswith("models/"):
        name = raw[len("models/") :].strip()
        if not name or name in (".", "..") or ".." in name or not MODEL_NAME_RE.match(name):
            raise ValueError(f"Nama model Drive tidak valid: '{name}'")
        return ("drive", name)
    if not raw or ".." in raw:
        raise ValueError(f"Referensi arudh_model tidak valid: '{raw}'")
    return ("hf", raw)


def _kitabah_arudhiyyah(text: str) -> str:
    """Apply core classical Arabic 'arudhi orthographic rules cleanly on Arabic-only text."""
    s = BIDI_CONTROL_RE.sub("", text or "")
    s = s.replace("\u0640", "")
    # Strip all non-Arabic characters (Latin, ASCII/Arabic-Hindi/Persian digits, punctuation, Markdown)
    s = re.sub(r"[^\u0621-\u063A\u0641-\u064A\u064B-\u0652\u0670\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    # Remove orphan diacritics/shaddah/sukun at word start (prevents la yubda'u bi-sakin violation)
    s = re.sub(r"(?:^|(?<=\s))[\u064B-\u065F\u0670]+", "", s)
    # Normalize harakah or tanwin before shaddah -> shaddah before harakah/tanwin so expansion order is exact
    s = re.sub(r"([\u064B-\u0650])\u0651", "\u0651\\1", s)
    # Expand alif maddah (آ -> أَا)
    s = s.replace("آ", "أَا")

    # Expand tanwin in strict phonological order:
    # 1) Ta marbutah + tanwin -> ت + harakah + نْ
    s = re.sub(r"ة\u064B", "ت\u064Eنْ", s)
    s = re.sub(r"ة\u064C", "ت\u064Fنْ", s)
    s = re.sub(r"ة\u064D", "ت\u0650نْ", s)
    # 2) Hamzah + tanwin manshub (with or without trailing alif) -> ءَنْ
    s = re.sub(r"ء(?:\u064B[\u0627\u0649]?|[\u0627\u0649]\u064B)", "ء\u064Eنْ", s)
    # 3) Orthographic alif/alif-maqsura + fathatain (اً / ًا / ىً / ًى) -> َ نْ (delete silent alif!)
    s = re.sub(r"(?:[\u0627\u0649]\u064B|\u064B[\u0627\u0649])", "\u064Eنْ", s)
    # 4) Remaining standalone tanwin marks
    for tw, repl in TANWIN.items():
        s = s.replace(tw, repl)

    words = [w for w in s.split(" ") if w]
    out_words: List[str] = []
    for idx, w in enumerate(words):
        bare = ARABIC_DIACRITICS_RE.sub("", w)
        if not bare:
            continue
        if bare in ISM_MAUSHUL_MAP:
            out_words.append(ISM_MAUSHUL_MAP[bare][0 if idx == 0 else 1])
            continue
        if bare in ALIF_MAHDZUFAH_MAP:
            out_words.append(ALIF_MAHDZUFAH_MAP[bare])
            continue
        if bare == "الرحمن":
            prefix = "أَ" if idx == 0 else ""
            out_words.append(prefix + "رْرَحْمَان")
            continue

        if bare.startswith("ال") and len(bare) > 2 and bare not in NON_AL_TARIF_WORDS:
            m = re.match(
                r"^ا[\u064B-\u0652\u0670]*ل[\u064B-\u0652\u0670]*([\u0621-\u063A\u0641-\u064A])(.*)$",
                w,
            )
            if m:
                nxt, rest = m.group(1), m.group(2)
                prefix = "أَ" if idx == 0 else ""
                if nxt in SHAMSIYYAH:
                    rest = rest.lstrip(SHADDAH)
                    w = prefix + nxt + SUKUN + nxt + rest
                else:
                    w = prefix + "لْ" + nxt + rest
        elif (
            len(bare) > 3
            and bare[0] in ("ب", "و", "ف", "ك")
            and bare[1:3] == "ال"
            and bare[1:] not in NON_AL_TARIF_WORDS
        ):
            # Proclitic (ب/و/ف/ك) + definite article ال: elide washl alif and assimilate shamsiyyah
            m_proc = re.match(
                r"^([بوفك][\u064E\u064F\u0650]?)ا[\u064B-\u0652\u0670]*ل[\u064B-\u0652\u0670]*([\u0621-\u063A\u0641-\u064A])(.*)$",
                w,
            )
            if m_proc:
                proc_part, nxt, rest = m_proc.group(1), m_proc.group(2), m_proc.group(3)
                if len(proc_part) == 1:
                    proc_part = proc_part + ("\u0650" if proc_part == "ب" else "\u064E")
                if nxt in SHAMSIYYAH:
                    rest = rest.lstrip(SHADDAH)
                    w = proc_part + nxt + SUKUN + nxt + rest
                else:
                    w = proc_part + "لْ" + nxt + rest
        elif bare.startswith("لل") and len(bare) > 3 and bare not in ("الله", "اللهم"):
            # Preposition li- + al- (vocalized or unvocalized, e.g. لِلشَّمْسِ / للأرامل)
            m_ll = re.match(
                r"^ل[\u064E\u064F\u0650]?ل[\u064B-\u0652\u0670]*([\u0621-\u063A\u0641-\u064A])(.*)$",
                w,
            )
            if m_ll:
                nxt, rest = m_ll.group(1), m_ll.group(2)
                if nxt in SHAMSIYYAH:
                    w = "لِ" + nxt + SUKUN + nxt + rest.lstrip(SHADDAH)
                else:
                    w = "لِلْ" + nxt + rest

        # Expand shaddah only on an immediately preceding Arabic consonant letter
        expanded: List[str] = []
        for ch in w:
            if ch == SHADDAH:
                if expanded and ARABIC_LETTER_RE.match(expanded[-1]):
                    prev = expanded[-1]
                    expanded.append(SUKUN)
                    expanded.append(prev)
            else:
                expanded.append(ch)
        out_words.append("".join(expanded))
    return " ".join(out_words)


def _arudhi_to_binary(kitabah: str) -> str:
    """Convert kitabah 'arudhiyyah into binary 1 (harakah) / 0 (sukun) prosodic string."""
    bits: List[str] = []
    words = [w for w in kitabah.split(" ") if w]
    last_consonant_had_harakah = False

    for w_idx, w in enumerate(words):
        # Iltiqa' al-sakinayn: elide trailing word-final long vowel (mad) before washl al-
        if w_idx > 0 and len(w) >= 2 and w[1] == SUKUN and bits and bits[-1] == "0":
            prev_bare = ARABIC_DIACRITICS_RE.sub("", words[w_idx - 1])
            if prev_bare and prev_bare[-1] in MAD_LETTERS:
                bits.pop()

        chars = list(w)
        i = 0
        letter_in_word = 0
        while i < len(chars):
            ch = chars[i]
            if not ARABIC_LETTER_RE.match(ch):
                i += 1
                continue
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt == SUKUN:
                # La yubda'u bi-sakin: first emitted prosodic unit can never be '0'
                bits.append("1" if not bits else "0")
                last_consonant_had_harakah = False
                i += 2
            elif nxt in HARAKAT:
                bits.append("1")
                last_consonant_had_harakah = True
                i += 2
            elif ch in MAD_LETTERS and letter_in_word > 0 and bits and bits[-1] == "1":
                bits.append("0")
                last_consonant_had_harakah = False
                i += 1
            else:
                is_final_char = w_idx == len(words) - 1 and i == len(chars) - 1
                bits.append("0" if (is_final_char and bits) else "1")
                last_consonant_had_harakah = False
                i += 1
            letter_in_word += 1

    # Hemistich-final explicit harakah undergoes prosodic ishba' (adds trailing sukun 0)
    if last_consonant_had_harakah:
        bits.append("0")

    result = "".join(bits)
    # Reject/collapse phonologically impossible triple-sukun ('000') runs
    while "000" in result:
        result = result.replace("000", "00")
    assert not result.startswith("0"), f"Prosodic pattern cannot start with sukun ('0'): {result}"
    assert "000" not in result, f"Prosodic pattern cannot contain illegal '000': {result}"
    return result


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _pattern_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    return max(0.0, 1.0 - (dist / max(len(a), len(b), 1)))


def _match_bahr(pattern: str) -> Tuple[str, float]:
    if not pattern:
        return (UNKNOWN_BAHR_LABEL, 0.0)
    best_name = CLASSICAL_BUHUR[0][0]
    best_score = 0.0
    best_adj = -1.0
    for name, templates in CLASSICAL_BUHUR_TEMPLATES.items():
        score = max(_pattern_similarity(pattern, canon) for canon in templates)
        # Tiny prior penalty on ultra-rare meters only to break near-ties with common majzu' meters
        adj = score - (0.005 if name in RARE_BUHUR else 0.0)
        if adj > best_adj:
            best_adj = adj
            best_score = score
            best_name = name
    return (best_name, round(best_score, 4))


def _match_bahr_pair(p_sadr: str, p_ajuz: str) -> Tuple[str, float]:
    if not p_sadr:
        return (UNKNOWN_BAHR_LABEL, 0.0)
    if not p_ajuz:
        return _match_bahr(p_sadr)
    best_name = CLASSICAL_BUHUR[0][0]
    best_score = 0.0
    best_adj = -1.0
    for name, templates in CLASSICAL_BUHUR_TEMPLATES.items():
        s_score = max(_pattern_similarity(p_sadr, canon) for canon in templates)
        a_score = max(_pattern_similarity(p_ajuz, canon) for canon in templates)
        comb = 0.5 * (s_score + a_score)
        adj = comb - (0.005 if name in RARE_BUHUR else 0.0)
        if adj > best_adj:
            best_adj = adj
            best_score = comb
            best_name = name
    return (best_name, round(best_score, 4))


def parse_byt5_arudh_output(raw: str) -> Dict[str, Any]:
    """Parse ByT5 output in any of 3 schemas: binary 1/0, 'bahr: X | pattern: Y', or Arabic kitabah."""
    txt = (raw or "").strip()
    m = re.search(r"bahr\s*:\s*([^|]+)\|\s*pattern\s*:\s*([01\s]+)", txt, re.IGNORECASE)
    if m:
        bahr = m.group(1).strip()
        pat = re.sub(r"\s+", "", m.group(2))
        _, conf = _match_bahr(pat)
        return {"bahr": bahr, "pattern": pat, "confidence": conf}

    stripped_bits = re.sub(r"\s+", "", txt)
    if stripped_bits and set(stripped_bits).issubset({"0", "1"}):
        bahr, conf = _match_bahr(stripped_bits)
        return {"bahr": bahr, "pattern": stripped_bits, "confidence": conf}

    kitabah = _kitabah_arudhiyyah(txt)
    pat = _arudhi_to_binary(kitabah)
    bahr, conf = _match_bahr(pat)
    return {"bahr": bahr, "pattern": pat, "confidence": conf, "kitabah_arudhiyyah": kitabah}


def _extract_rawi(text: str) -> str:
    """Extract the rhyming consonant (rawi) after stripping harakat, Shamela tags, and washl letters."""
    cleaned = _SHAMELA_METER_TAG_RE.sub(" ", text or "")
    cleaned = ARABIC_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\u0640", "")
    cleaned = re.sub(r"[\(\)\[\]\{\}«»]", " ", cleaned)
    words = ARABIC_WORD_RE.findall(cleaned)
    if not words:
        return ""
    last_word = words[-1]
    stripped_pronominal = False
    # Strip trailing pronominal washl suffixes (ها / هم / هن / كم / نا / وا) if base stem has >= 2 letters
    for suf in ("ها", "هم", "هن", "كم", "نا", "وا"):
        if last_word.endswith(suf) and len(last_word) - len(suf) >= 2:
            last_word = last_word[: -len(suf)]
            stripped_pronominal = True
            break
    letters = ARABIC_LETTER_RE.findall(last_word)
    if not letters:
        return ""
    if stripped_pronominal:
        return letters[-1]
    # Strip trailing washl letters: alif ithlaq (ا/ى), waw ithlaq (و), ya' mutakallim/ithlaq (ي), ha' dhamir (ه)
    if len(letters) >= 2 and letters[-1] in WEAK_ITHLAQ_LETTERS:
        if len(letters) >= 3 and letters[-1] in ("ا", "ي", "و") and letters[-2] == "ه" and letters[-3] not in WEAK_ITHLAQ_LETTERS:
            return letters[-3]
        if letters[-2] not in WEAK_ITHLAQ_LETTERS:
            return letters[-2]
    if len(letters) >= 2 and letters[-1] == "ه" and letters[-2] not in WEAK_ITHLAQ_LETTERS:
        return letters[-2]
    return letters[-1]


def _is_valid_hemistich_split(left: str, right: str) -> bool:
    left_words = ARABIC_WORD_RE.findall(left)
    right_words = ARABIC_WORD_RE.findall(right)
    if len(left_words) < 2 or len(right_words) < 2:
        return False
    left_len = len(ARABIC_LETTER_RE.findall(left))
    right_len = len(ARABIC_LETTER_RE.findall(right))
    if left_len < 6 or right_len < 6:
        return False
    ratio = left_len / right_len
    return 0.55 <= ratio <= 1.80


def split_hemistichs(line: str) -> Tuple[str, str, bool]:
    """Split a verse line into (sadr, ajuz, was_split) only when both halves form symmetric hemistichs."""
    stripped = (line or "").strip()
    if not stripped:
        return ("", "", False)

    midpoint = len(stripped) / 2.0
    for sep_re in _HEMI_SPLIT_PATTERNS:
        matches = list(sep_re.finditer(stripped))
        if not matches:
            continue
        matches.sort(key=lambda m: abs(((m.start() + m.end()) / 2.0) - midpoint))
        for m in matches:
            left = stripped[: m.start()].strip()
            right = stripped[m.end() :].strip()
            if _is_valid_hemistich_split(left, right):
                return (left, right, True)

    return (stripped, "", False)


def _compute_vocalized_ratio(text: str) -> float:
    letters = 0
    vocalized = 0
    chars = list(text or "")
    for i, ch in enumerate(chars):
        if ARABIC_LETTER_RE.match(ch):
            letters += 1
            if i + 1 < len(chars) and ARABIC_DIACRITICS_RE.match(chars[i + 1]):
                vocalized += 1
    if letters == 0:
        return 0.0
    return round(vocalized / letters, 4)


def _compute_discarded_ratio(raw_line: str) -> float:
    cleaned = re.sub(r"\*{3,}|[—–\-]", " ", raw_line or "")
    non_space = [c for c in cleaned if not c.isspace() and not ARABIC_DIACRITICS_RE.match(c)]
    if not non_space:
        return 0.0
    discarded = sum(1 for c in non_space if not ARABIC_LETTER_RE.match(c))
    return discarded / len(non_space)


def _infer_midpoint_split(text: str) -> Optional[Tuple[str, str, str, str, str, float]]:
    tokens = [t for t in (text or "").strip().split() if t]
    if len(tokens) < 4:
        return None
    best: Optional[Tuple[str, str, str, str, str, float]] = None
    for k in range(2, len(tokens) - 1):
        left = " ".join(tokens[:k])
        right = " ".join(tokens[k:])
        if not _is_valid_hemistich_split(left, right):
            continue
        k_s = _kitabah_arudhiyyah(left)
        k_a = _kitabah_arudhiyyah(right)
        p_s = _arudhi_to_binary(k_s)
        p_a = _arudhi_to_binary(k_a)
        if not (10 <= len(p_s) <= 32 and 10 <= len(p_a) <= 32):
            continue
        bahr, score = _match_bahr_pair(p_s, p_a)
        if best is None or score > best[5]:
            best = (left, right, p_s, p_a, bahr, score)
    return best


def scan_arabic_verse(line: str, allow_midpoint_infer: bool = True) -> Dict[str, Any]:
    """Scan a single Arabic poetic line (split into sadr + ajuz hemistichs) with calibrated confidence."""
    raw = _SHAMELA_METER_TAG_RE.sub(" ", (line or "")).strip()
    sadr, ajuz, was_split = split_hemistichs(raw)
    vocalized_ratio = _compute_vocalized_ratio(raw)
    discarded_ratio = _compute_discarded_ratio(raw)

    if was_split:
        evaluation_mode = "split_hemistich"
        k_sadr = _kitabah_arudhiyyah(sadr)
        k_ajuz = _kitabah_arudhiyyah(ajuz)
        p_sadr = _arudhi_to_binary(k_sadr)
        p_ajuz = _arudhi_to_binary(k_ajuz)
        bahr, raw_score = _match_bahr_pair(p_sadr, p_ajuz)
    else:
        k_sadr = _kitabah_arudhiyyah(sadr)
        p_sadr = _arudhi_to_binary(k_sadr)
        k_ajuz = ""
        p_ajuz = ""
        bahr, raw_score = _match_bahr(p_sadr)
        evaluation_mode = "single_hemistich"

        if allow_midpoint_infer and 36 <= len(p_sadr) <= 58:
            inferred = _infer_midpoint_split(sadr)
            if inferred is not None and inferred[5] > raw_score:
                sadr, ajuz, p_sadr, p_ajuz, bahr, raw_score = inferred
                k_sadr = _kitabah_arudhiyyah(sadr)
                k_ajuz = _kitabah_arudhiyyah(ajuz)
                evaluation_mode = "midpoint_inferred"

    voc_factor = 0.93 + 0.07 * vocalized_ratio
    if evaluation_mode == "split_hemistich":
        mode_factor = 1.0
    elif evaluation_mode == "midpoint_inferred":
        mode_factor = 0.95
    else:
        mode_factor = 0.85 + 0.07 * vocalized_ratio

    noise_penalty = 0.50 * discarded_ratio
    if evaluation_mode == "single_hemistich" and vocalized_ratio < 0.10:
        words = ARABIC_WORD_RE.findall(sadr)
        if len(words) >= 3 and (sum(len(w) <= 2 for w in words) / len(words)) >= 0.40:
            noise_penalty += 0.12

    calibrated_conf = round(max(0.0, min(1.0, raw_score * voc_factor * mode_factor - noise_penalty)), 4)
    scansion_reliability = "high_vocalized" if vocalized_ratio >= 0.35 else "low_unvocalized_heuristic"
    # Cap degenerate unvocalized binary strings (almost all '1's, e.g. '11111111111111110')
    pat_bits = (p_sadr + p_ajuz)
    zero_ratio = (pat_bits.count("0") / len(pat_bits)) if pat_bits else 0.0
    if vocalized_ratio < 0.35 and zero_ratio < 0.15 and calibrated_conf > 0.50:
        calibrated_conf = 0.50

    effective_bahr = bahr if calibrated_conf >= UNKNOWN_CONFIDENCE_THRESHOLD else UNKNOWN_BAHR_LABEL

    kitabah = f"{k_sadr} *** {k_ajuz}" if k_ajuz else k_sadr
    full_pat = f"{p_sadr} {p_ajuz}".strip()
    assert not p_sadr.startswith("0") and (not p_ajuz or not p_ajuz.startswith("0"))

    return {
        "original": raw,
        "sadr": sadr,
        "ajuz": ajuz,
        "kitabah_arudhiyyah": kitabah,
        "pattern": full_pat,
        "bahr": effective_bahr,
        "rawi": _extract_rawi(ajuz or sadr),
        "confidence": calibrated_conf,
        "vocalized_ratio": vocalized_ratio,
        "evaluation_mode": evaluation_mode,
        "scansion_reliability": scansion_reliability,
        "qasidah_voted": False,
    }


def apply_qasidah_voting(scanned: List[Dict[str, Any]], min_run: int = 3) -> List[Dict[str, Any]]:
    """Harmonize meter labels ONLY across contiguous same-qasidah blocks for low-confidence/ambiguous verses.

    Never overrides a verse whose local scan already achieved high confidence and clearly prefers
    a distinct meter over the surrounding consensus meter.
    """
    for v in scanned:
        v["qasidah_voted"] = bool(v.get("qasidah_voted", False))
    if len(scanned) < min_run:
        return scanned

    def _hemi_len(v: Dict[str, Any]) -> int:
        parts = str(v.get("pattern") or "").split()
        if not parts:
            return 0
        return sum(len(p) for p in parts) // len(parts)

    def _qafiyah_tail(v: Dict[str, Any]) -> str:
        pat = str(v.get("pattern") or "").replace(" ", "")
        return pat[-2:] if len(pat) >= 2 else pat

    n = len(scanned)
    i = 0
    while i < n:
        rawi_i = str(scanned[i].get("rawi") or "")
        len_i = _hemi_len(scanned[i])
        blk_i = scanned[i].get("block_id")
        tail_i = _qafiyah_tail(scanned[i])
        if not rawi_i or len_i == 0:
            i += 1
            continue
        j = i + 1
        while j < n:
            rawi_j = str(scanned[j].get("rawi") or "")
            len_j = _hemi_len(scanned[j])
            blk_j = scanned[j].get("block_id")
            if blk_i is not None and blk_j is not None and blk_j != blk_i:
                break
            li_prev = scanned[j - 1].get("line_idx")
            li_curr = scanned[j].get("line_idx")
            if isinstance(li_prev, int) and isinstance(li_curr, int) and (li_curr - li_prev) > 2:
                break
            tail_j = _qafiyah_tail(scanned[j])
            tail_ok = (not tail_i or not tail_j or tail_i == tail_j or tail_j.endswith("0") == tail_i.endswith("0"))
            if rawi_j == rawi_i and abs(len_j - len_i) <= 3 and tail_ok:
                j += 1
            else:
                break
        run_len = j - i
        if run_len >= min_run:
            # Sum similarity scores across every meter for all verses in this contiguous qasidah run
            meter_totals: Dict[str, float] = {name: 0.0 for name in CLASSICAL_BUHUR_TEMPLATES}
            verse_scores: List[Dict[str, float]] = []
            local_bahr_counts: Counter[str] = Counter()
            for k in range(i, j):
                cur_b = str(scanned[k].get("bahr") or "")
                if cur_b and cur_b != UNKNOWN_BAHR_LABEL:
                    local_bahr_counts[cur_b] += 1
                parts = str(scanned[k].get("pattern") or "").split()
                p_s = parts[0] if parts else ""
                p_a = parts[1] if len(parts) > 1 else ""
                v_map: Dict[str, float] = {}
                for name, templates in CLASSICAL_BUHUR_TEMPLATES.items():
                    s_sc = max(_pattern_similarity(p_s, t) for t in templates) if p_s else 0.0
                    a_sc = max(_pattern_similarity(p_a, t) for t in templates) if p_a else s_sc
                    comb = 0.5 * (s_sc + a_sc)
                    adj = comb - (0.005 if name in RARE_BUHUR else 0.0)
                    v_map[name] = comb
                    meter_totals[name] += adj
                verse_scores.append(v_map)
            consensus_bahr = max(meter_totals, key=lambda m: meter_totals[m])
            mean_consensus = sum(vm[consensus_bahr] for vm in verse_scores) / run_len
            consensus_votes = local_bahr_counts.get(consensus_bahr, 0)
            if mean_consensus >= 0.78 and consensus_votes >= 2 and (consensus_votes / run_len) >= 0.60:
                for offset, k in enumerate(range(i, j)):
                    cur_bahr = str(scanned[k].get("bahr") or "")
                    if cur_bahr == consensus_bahr:
                        continue
                    cur_score = verse_scores[offset].get(cur_bahr, 0.0)
                    cons_score = verse_scores[offset].get(consensus_bahr, 0.0)
                    local_conf = float(scanned[k].get("confidence") or 0.0)
                    margin = cur_score - cons_score

                    if cons_score < 0.75:
                        continue
                    if cur_bahr == UNKNOWN_BAHR_LABEL:
                        allow_override = True
                    elif (local_conf >= 0.78 or cur_score >= 0.84) and margin > 0.03:
                        # High-confidence local scan clearly distinct from consensus -> never override
                        allow_override = False
                    elif local_conf < 0.75 and margin <= 0.04 and cons_score >= 0.76:
                        allow_override = True
                    elif margin <= 0.02 and cons_score >= 0.82:
                        # Genuine meter-template tie (e.g. Majzu' al-Kamil vs Majzu' al-Rajaz)
                        allow_override = True
                    else:
                        allow_override = False

                    if allow_override:
                        scanned[k]["bahr_before_voting"] = cur_bahr
                        scanned[k]["bahr"] = consensus_bahr
                        scanned[k]["qasidah_voted"] = True
        i = j
    return scanned


def sanitize_line(line: str, preserve_hemistich_sep: bool = True) -> Optional[str]:
    """Filter Markdown headers, OCR cover/metadata noise, prose lead-ins, footnotes, and non-Arabic junk lines."""
    s = BIDI_CONTROL_RE.sub("", line or "").strip()
    if not s:
        return None
    if re.match(r"^#{1,6}\s+", s):
        return None
    if re.match(r"^[-*_=]{3,}\s*$", s):
        return None
    if re.match(r"^\|?[-:\s|]+\|?\s*$", s):
        return None
    if re.search(r"(?:tesseract_ara_ocr|ocr_engine|\.pdf\b|\.md\b|https?://)", s, re.IGNORECASE):
        return None
    if re.match(r"^[-*•]\s*\*\*[^*]+\*\*\s*[:：]", s):
        return None
    if re.match(r"^(?:صفحة|ص)\s*[\d\u0660-\u0669]+\s*$", s):
        return None
    if _OCR_TABLE_PIPE_RE.search(s):
        return None
    # Strip Shamela / editor meter annotations like `// من الطويل //` or `[من الطويل]`
    s = _SHAMELA_METER_TAG_RE.sub(" ", s).strip()

    # Strip blockquote markers, Markdown links, HTML tags, inline emphasis
    s = re.sub(r"^>\s*", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"<[^>]+>", " ", s)
    if preserve_hemistich_sep:
        s = s.replace("***", " \x00HEMI\x00 ")
    s = re.sub(r"[*_`~]+", "", s)
    if preserve_hemistich_sep:
        s = s.replace("\x00HEMI\x00", "***")

    # Strip prose lead-in phrases (e.g. 'وله أيضًا:', 'قال الشاعر:') and footnote digits when extracting verses
    if preserve_hemistich_sep:
        cleaned_v, _had_intro = clean_verse_candidate(s)
        if not cleaned_v:
            return None
        s = cleaned_v

    # Normalize standalone OCR zero-as-period (٠ surrounded by spaces or at end of Arabic text)
    s = re.sub(r"(?<![0-9\u0660-\u0669])٠(?![0-9\u0660-\u0669])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None

    base = ARABIC_DIACRITICS_RE.sub("", s.replace("***", " "))
    non_space = [c for c in base if not c.isspace()]
    if not non_space:
        return None

    arabic_letters = ARABIC_LETTER_RE.findall(base)
    arabic_words = ARABIC_WORD_RE.findall(base)
    if len(arabic_words) < 3:
        return None
    if (len(arabic_letters) / len(non_space)) < 0.65:
        return None

    digit_or_sym = [
        c for c in non_space
        if not ARABIC_LETTER_RE.match(c) and c not in ("،", "؛", "؟", ".")
    ]
    if (len(digit_or_sym) / len(non_space)) > 0.20:
        return None

    # Reject fragmented single-letter OCR noise (e.g. "ا ل ب ح ر 1")
    if (sum(len(w) == 1 for w in arabic_words) / len(arabic_words)) > 0.50 and sum(len(w) >= 2 for w in arabic_words) < 3:
        return None

    return s


def sanitize_document_for_stylometry(text: str) -> str:
    """Clean Markdown metadata, headers, and OCR noise lines prior to stylometric analysis."""
    stripped = _strip_md_metadata(text)
    clean_lines: List[str] = []
    for ln in stripped.splitlines():
        cleaned = sanitize_line(ln, preserve_hemistich_sep=False)
        if cleaned:
            clean_lines.append(cleaned)
    return "\n".join(clean_lines)


def detect_input_mode(raw_lines: List[str], sanitized_lines: List[str]) -> str:
    """Infer whether corpus is 'mixed_prose' or 'poetry_only' from structure and line lengths."""
    if not sanitized_lines:
        return "poetry_only"
    md_headings = sum(1 for ln in raw_lines if re.match(r"^\s*#{1,6}\s+", ln))
    prose_markers = sum(
        1 for ln in sanitized_lines
        if _PROSE_START_RE.match(ln) or re.search(r"[.؛]\s+\S", ln)
    )
    word_counts = [len(ARABIC_WORD_RE.findall(ln)) for ln in sanitized_lines]
    avg_words = sum(word_counts) / len(word_counts)
    long_line_ratio = sum(1 for wc in word_counts if wc > 18) / len(word_counts)
    split_ratio = sum(1 for ln in sanitized_lines if split_hemistichs(ln)[2]) / len(sanitized_lines)

    if avg_words > 16.0 or long_line_ratio >= 0.20:
        return "mixed_prose"
    if (md_headings >= 2 or prose_markers >= 2) and split_ratio < 0.40:
        return "mixed_prose"
    return "poetry_only"


def extract_candidate_verses(sanitized_lines: List[str]) -> List[str]:
    """Poetry Gate: select likely poetic verses/shawahid from sanitized mixed-prose lines."""
    candidates: List[str] = []
    cue_window = 0

    for ln in sanitized_lines:
        had_cue = cue_window > 0
        has_cue_here = bool(_POETRY_CUE_RE.search(ln))

        text_to_check = ln
        if has_cue_here:
            cue_window = 2
            # Handle inline lead-in like "قال الشاعر: <verse>"
            m_inline = re.search(r"[:：]\s*(.+)$", ln)
            if m_inline:
                after_colon = m_inline.group(1).strip()
                if len(ARABIC_WORD_RE.findall(after_colon)) >= 4:
                    text_to_check = after_colon
                    had_cue = True
                else:
                    continue
            else:
                continue
        else:
            cue_window = max(0, cue_window - 1)

        if _PROSE_START_RE.match(text_to_check):
            continue
        if _OCR_TABLE_PIPE_RE.search(text_to_check):
            continue

        sadr, ajuz, was_split = split_hemistichs(text_to_check)
        words = ARABIC_WORD_RE.findall(text_to_check)
        if not was_split and len(words) > 16:
            continue
        # Reject multi-sentence or period-terminated prose when no hemistich split is present
        if not was_split and (text_to_check.endswith(".") or re.search(r"[.؟!؛]", text_to_check)):
            continue

        k_s = _kitabah_arudhiyyah(sadr)
        p_s = _arudhi_to_binary(k_s)
        if was_split:
            k_a = _kitabah_arudhiyyah(ajuz)
            p_a = _arudhi_to_binary(k_a)
            total_beats = len(p_s) + len(p_a)
            if 20 <= total_beats <= 60 and 10 <= len(p_s) <= 32 and 10 <= len(p_a) <= 32:
                _, pair_score = _match_bahr_pair(p_s, p_a)
                min_pair = 0.58 if had_cue else 0.65
                if pair_score >= min_pair:
                    candidates.append(text_to_check)
                    cue_window = 0
        else:
            # In mixed_prose, disable midpoint_inferred unless explicit poetry cue + high confidence
            if not had_cue:
                continue
            total_beats = len(p_s)
            if not (20 <= total_beats <= 56):
                continue
            scanned = scan_arabic_verse(text_to_check, allow_midpoint_infer=False)
            if 4 <= len(words) <= 16 and scanned["confidence"] >= 0.80:
                candidates.append(text_to_check)
                cue_window = 0

    return deduplicate_verses(candidates)


def sample_evenly(items: List[str], max_items: int) -> List[str]:
    """Return evenly distributed items across the sequence when len(items) > max_items."""
    if max_items <= 0 or len(items) <= max_items:
        return list(items)
    if max_items == 1:
        return [items[0]]
    step = (len(items) - 1) / (max_items - 1)
    indices = [round(i * step) for i in range(max_items)]
    return [items[idx] for idx in indices]


def _tokenize_arabic(text: str) -> List[str]:
    clean = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return re.findall(r"[\u0621-\u064A]+", clean)


def compute_univariate_stylometry(
    doc_name: str,
    text: str,
    function_words: Optional[List[str]] = None,
    n_mfw: int = 100,
) -> Dict[str, Any]:
    """Compute univariate lexical & function-word stylometric profile for a single document."""
    tokens = _tokenize_arabic(text)
    total_tokens = len(tokens)
    counts = Counter(tokens)
    unique_tokens = len(counts)
    hapax_count = sum(1 for c in counts.values() if c == 1)

    sentences = [
        s for s in re.split(r"[.؟!؛\n]+", text or "")
        if _tokenize_arabic(s)
    ]
    sentence_count = len(sentences)
    avg_sentence_len = round(total_tokens / max(1, sentence_count), 2)

    fw_list = list(dict.fromkeys(function_words or DEFAULT_HURUF_MAANI))
    fw_entries = [
        {
            "word": w,
            "count": counts[w],
            "rel_per_1000": round(counts[w] * 1000.0 / max(1, total_tokens), 4),
        }
        for w in fw_list
        if counts[w] > 0
    ]
    fw_entries.sort(key=lambda x: (-x["count"], x["word"]))

    top_mfw = [
        {
            "word": w,
            "count": c,
            "rel_per_1000": round(c * 1000.0 / max(1, total_tokens), 4),
        }
        for w, c in counts.most_common(max(10, n_mfw))
    ]

    return {
        "document": doc_name,
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "type_token_ratio": round(unique_tokens / max(1, total_tokens), 4),
        "hapax_legomena_count": hapax_count,
        "hapax_legomena_ratio": round(hapax_count / max(1, total_tokens), 4),
        "sentence_count": sentence_count,
        "avg_sentence_length_words": avg_sentence_len,
        "top_function_words": fw_entries[: max(10, n_mfw)],
        "top_mfw": top_mfw,
    }


def compute_burrows_delta(
    docs: Dict[str, str],
    function_words: Optional[List[str]] = None,
    n_mfw: int = 100,
    metric: str = "cosine_delta",
    chunk_size: int = 2500,
) -> Dict[str, Any]:
    """Compute Würzburg Cosine Delta (default) or Classic Burrows' Delta with 2,500-word chunk median aggregation."""
    if len(docs) < 2:
        raise ValueError("Stylometry memerlukan minimal 2 dokumen untuk dibandingkan.")

    doc_names = list(docs.keys())
    tokenized = {name: _tokenize_arabic(txt) for name, txt in docs.items()}
    corpus_counts: Counter[str] = Counter()
    for toks in tokenized.values():
        corpus_counts.update(toks)

    fw_list = list(dict.fromkeys(function_words or DEFAULT_HURUF_MAANI))
    mfw = [w for w, _ in corpus_counts.most_common(max(10, n_mfw))]
    mfw_set = set(mfw)
    extra_fw = [w for w in fw_list if w not in mfw_set and corpus_counts[w] > 0]
    features = list(dict.fromkeys(mfw + extra_fw))
    features = [f for f in features if corpus_counts[f] > 0]
    if not features:
        features = list(corpus_counts.keys())[:20]

    # Build chunks (2500 words each; if shorter than chunk_size, keep whole doc as 1 chunk)
    doc_chunks: Dict[str, List[List[str]]] = {}
    all_chunk_freqs: List[Dict[str, float]] = []
    for name in doc_names:
        toks = tokenized[name]
        if len(toks) >= chunk_size * 2:
            chunks = [toks[i : i + chunk_size] for i in range(0, len(toks) - chunk_size // 2, chunk_size)]
        else:
            chunks = [toks]
        doc_chunks[name] = chunks
        for ch in chunks:
            tot = max(1, len(ch))
            c = Counter(ch)
            all_chunk_freqs.append({f: c[f] / tot for f in features})

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for f in features:
        vals = [cf[f] for cf in all_chunk_freqs]
        mu = sum(vals) / max(1, len(vals))
        var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals))
        means[f] = mu
        stds[f] = math.sqrt(var) if var > 1e-12 else 1.0

    chunk_zvecs: Dict[str, List[List[float]]] = {}
    for name in doc_names:
        zlist: List[List[float]] = []
        for ch in doc_chunks[name]:
            tot = max(1, len(ch))
            c = Counter(ch)
            zlist.append([(c[f] / tot - means[f]) / stds[f] for f in features])
        chunk_zvecs[name] = zlist

    def _pair_dist(va: List[float], vb: List[float]) -> float:
        if metric == "classic_delta":
            return sum(abs(x - y) for x, y in zip(va, vb)) / max(1, len(va))
        # Würzburg Cosine Delta: 1 - cosine_similarity(z_a, z_b)
        na = math.sqrt(sum(x * x for x in va))
        nb = math.sqrt(sum(y * y for y in vb))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        cos = sum(x * y for x, y in zip(va, vb)) / (na * nb)
        return max(0.0, min(2.0, 1.0 - cos))

    dist_matrix: Dict[str, Dict[str, float]] = {n: {} for n in doc_names}
    for a in doc_names:
        for b in doc_names:
            if a == b:
                dist_matrix[a][b] = 0.0
                continue
            pair_vals = sorted(_pair_dist(va, vb) for va in chunk_zvecs[a] for vb in chunk_zvecs[b])
            mid = len(pair_vals) // 2
            med = pair_vals[mid] if len(pair_vals) % 2 == 1 else 0.5 * (pair_vals[mid - 1] + pair_vals[mid])
            dist_matrix[a][b] = round(med, 4)

    total_chunks = len(all_chunk_freqs)
    metric_scope = (
        "chunk_level_zscore_cosine_delta"
        if total_chunks > len(doc_names)
        else "document_level_zscore_cosine_delta"
    )
    sorted_top_fw = sorted(
        [(w, corpus_counts[w]) for w in fw_list if corpus_counts[w] > 0],
        key=lambda item: (-item[1], item[0]),
    )[:15]

    result: Dict[str, Any] = {
        "documents": doc_names,
        "metric": metric,
        "metric_scope": metric_scope,
        "feature_count": len(features),
        "feature_composition": {
            "n_mfw_requested": int(n_mfw),
            "mfw_count": len([w for w in mfw if corpus_counts[w] > 0]),
            "extra_function_words_count": len(extra_fw),
            "total_features": len(features),
        },
        "total_chunks": total_chunks,
        "chunks_per_document": {n: len(doc_chunks[n]) for n in doc_names},
        "distance_matrix": dist_matrix,
        "top_function_words": sorted_top_fw,
    }
    if len(doc_names) == 2:
        if total_chunks > 2:
            result["two_document_note"] = (
                f"Z-scores were standardized across {total_chunks} chunks (2,500-word windows) "
                "rather than 2 whole-document vectors; hence chunk-level Cosine Delta can differ from 2.0."
            )
        else:
            result["two_document_note"] = (
                "Only 2 whole-document vectors were available; Z-score Cosine Delta for N=2 vectors is degenerately 2.0."
            )
    if len(doc_names) < 3:
        result["pca"] = {
            "status": "skipped",
            "reason": f"PCA requires >= 3 documents (found {len(doc_names)}).",
        }
    return result


def compute_intra_document_rolling_delta(
    doc_name: str,
    text: str,
    function_words: Optional[List[str]] = None,
    n_mfw: int = 100,
    min_words: int = 4000,
) -> Dict[str, Any]:
    """Split a long single document into K uniform segments and compute inter-segment Burrows' Delta."""
    tokens = _tokenize_arabic(text)
    if len(tokens) < min_words:
        return {
            "status": "skipped",
            "reason": f"Document has {len(tokens)} words; requires >= {min_words} words for intra-document rolling Delta",
            "total_tokens": len(tokens),
            "min_words_required": min_words,
        }

    k = min(10, max(5, len(tokens) // 4000))
    seg_docs: Dict[str, str] = {}
    base_size, rem = divmod(len(tokens), k)
    cursor = 0
    for i in range(k):
        size = base_size + (1 if i < rem else 0)
        seg_toks = tokens[cursor : cursor + size]
        cursor += size
        seg_docs[f"{doc_name}__seg_{i + 1:02d}"] = " ".join(seg_toks)

    delta_res = compute_burrows_delta(seg_docs, function_words=function_words, n_mfw=n_mfw)
    seg_names = delta_res["documents"]
    dm = delta_res["distance_matrix"]
    seg_means: Dict[str, float] = {}
    for seg in seg_names:
        others = [dm[seg][other] for other in seg_names if other != seg]
        seg_means[seg] = round(sum(others) / max(1, len(others)), 4)

    most_div_name = max(seg_means, key=lambda s: seg_means[s])
    return {
        "status": "computed",
        "segment_count": k,
        "words_per_segment": len(tokens) // k,
        "feature_count": delta_res["feature_count"],
        "segments": seg_names,
        "distance_matrix": dm,
        "segment_mean_delta": seg_means,
        "most_divergent_segment": {
            "segment": most_div_name,
            "mean_delta": seg_means[most_div_name],
        },
    }


_BYT5_WORKER = r'''
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])
model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_path"]).to(device)
prefix = cfg.get("prefix", "arudh: ")

preds = []
for hemi in cfg["hemistichs"]:
    inp = tokenizer(f"{prefix}{hemi}", return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out_ids = model.generate(**inp, max_new_tokens=96)
    preds.append(tokenizer.decode(out_ids[0], skip_special_tokens=True))

Path(cfg["preds_out"]).write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
'''


_PLOT_WORKER = r'''
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])
sys.path.insert(0, cfg["recipes_dir"])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import lab_arudh_stylometry as ar_mod
import plot_utils
import reporting

analysis = json.loads(Path(cfg["analysis_path"]).read_text(encoding="utf-8"))
output_dir = Path(cfg["output_dir"])
cache_dir = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
plot_utils.configure_arabic_matplotlib(cache_dir=cache_dir)

has_arudh = bool(analysis.get("arudh"))
stylo = analysis.get("stylometry") or {}
stylo_dm = stylo.get("distance_matrix") or (stylo.get("intra_document_rolling_delta") or {}).get("distance_matrix")
stylo_names = stylo.get("documents") or (stylo.get("intra_document_rolling_delta") or {}).get("segments") or []
stylo_fw = (stylo.get("univariate_profile") or {}).get("top_function_words") or []
has_stylo_plot = bool((stylo_dm and stylo_names) or stylo_fw)

ncols = 2 if (has_arudh and has_stylo_plot) else 1
fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.8))
if ncols == 1:
    axes = [axes]

ax_idx = 0
if has_arudh:
    ax = axes[ax_idx]
    ax_idx += 1
    counts = analysis["arudh"].get("bahr_counts") or {}
    if counts:
        labels = [plot_utils.ar(k) for k in counts.keys()]
        vals = list(counts.values())
        ax.barh(range(len(labels)), vals, color="#2563eb")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(plot_utils.ar("توزيع البحور العروضية"))
        ax.set_xlabel(plot_utils.ar("عدد الأبيات"))
    else:
        ax.text(0.5, 0.5, "No candidate verses detected", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

if has_stylo_plot:
    ax = axes[ax_idx]
    if stylo_dm and stylo_names:
        mat = np.array([[stylo_dm[a][b] for b in stylo_names] for a in stylo_names], dtype=float)
        im = ax.imshow(mat, cmap="viridis_r")
        ax.set_xticks(range(len(stylo_names)))
        ax.set_yticks(range(len(stylo_names)))
        short_names = [plot_utils.ar(n, max_len=18) for n in stylo_names]
        ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_names, fontsize=8.5)
        title = "Intra-Doc Rolling Burrows' Delta" if stylo.get("mode") == "single_document" else "Burrows' Delta Distance Matrix"
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    elif stylo_fw:
        top_items = stylo_fw[:12]
        labels = [plot_utils.ar(item["word"]) for item in top_items]
        vals = [item["rel_per_1000"] for item in top_items]
        ax.barh(range(len(labels)), vals, color="#0d9488")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(plot_utils.ar("أكثر حروف المعاني تكراراً"))
        ax.set_xlabel("Frequency / 1,000 words")

fig.tight_layout()
reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")

if cfg.get("render_pdf"):
    ar_mod._render_arudh_report_pdf(
        output_dir,
        title=cfg["pdf_title"],
        sections=cfg["pdf_sections"],
        chart_path=output_dir / "preview_chart.png" if (output_dir / "preview_chart.png").exists() else None,
        cache_dir=cache_dir,
        allow_font_download=True,
    )
'''


_LATIN_SPAN_FOR_PDF_RE = re.compile(
    r"(https?://[^\s\])<>]+|[A-Za-z][A-Za-z0-9_./:@?&=%+-]*(?:\s+[A-Za-z0-9][A-Za-z0-9_./:@?&=%+-]*)*)"
)


def _wrap_typst_ltr_runs(text: str) -> str:
    """Escape text for Typst and isolate Latin/ASCII runs inside RTL paragraphs."""
    def _esc(s: str) -> str:
        r = str(s).replace("\\", r"\\").replace("//", r"\/\/")
        for ch in ("#", "$", "@", "<", ">", "*", "_", "`", "[", "]"):
            r = r.replace(ch, f"\\{ch}")
        return r

    if not _HAS_ARABIC_ANY_RE.search(text or ""):
        return f"#text(dir: ltr)[{_esc(text)}]"
    out: List[str] = []
    pos = 0
    for m in _LATIN_SPAN_FOR_PDF_RE.finditer(text):
        if m.start() > pos:
            out.append(_esc(text[pos : m.start()]))
        out.append(f"#text(dir: ltr)[{_esc(m.group(0))}]")
        pos = m.end()
    if pos < len(text):
        out.append(_esc(text[pos:]))
    return "".join(out)


def _render_arudh_report_pdf(
    output_dir: Path,
    title: str,
    sections: List[Tuple[str, str]],
    chart_path: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    allow_font_download: bool = False,
) -> Path:
    """Render RTL-accurate PDF report via Typst, mixed-safe fpdf2, or Matplotlib PdfPages (plot_utils.ar)."""
    out_pdf = output_dir / "report.pdf"
    typst_bin = shutil.which("typst")
    if not typst_bin and cache_dir is not None:
        cached_typst = Path(cache_dir) / "typst_bin" / "typst"
        if cached_typst.is_file():
            typst_bin = str(cached_typst)

    font_path = resolve_verified_arabic_font(cache_dir=cache_dir, allow_download=allow_font_download)

    if typst_bin:
        try:
            typ_lines: List[str] = [
                '#set page(paper: "a4", margin: (x: 2.0cm, y: 2.2cm), numbering: "1")',
                '#set text(font: ("Amiri", "Noto Naskh Arabic", "Noto Sans Arabic", "Arial"), dir: rtl, lang: "ar", size: 11pt)',
                "#show raw: set text(dir: ltr)",
                "#set par(leading: 0.78em)",
                "",
                f'#align(center)[#text(size: 16pt, weight: "bold")[{_wrap_typst_ltr_runs(title)}]]',
                "#v(0.8em)",
            ]
            for heading, body in sections:
                typ_lines.append(f"== {_wrap_typst_ltr_runs(heading)}")
                for ln in (body or "").splitlines():
                    if not ln.strip():
                        typ_lines.append("")
                        continue
                    typ_lines.append(_wrap_typst_ltr_runs(ln))
                typ_lines.append("")
            if chart_path and chart_path.is_file():
                typ_lines.append(f'#align(center)[#image("{chart_path.name}", width: 95%)]')

            typ_file = output_dir / "_report_arudh.typ"
            typ_file.write_text("\n".join(typ_lines) + "\n", encoding="utf-8")
            cmd = [typst_bin, "compile"]
            if font_path is not None:
                cmd.extend(["--font-path", str(font_path.parent)])
            cmd.extend([str(typ_file), str(out_pdf)])
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=45)
            try:
                typ_file.unlink()
            except OSError:
                pass
            if res.returncode == 0 and out_pdf.is_file() and out_pdf.stat().st_size > 100:
                return out_pdf
        except Exception:
            pass

    # Path 2: Direct fpdf2 with strict separation of pure-Arabic HarfBuzz RTL vs mixed/LTR lines
    if font_path is not None and font_path.is_file():
        try:
            from fpdf import FPDF  # type: ignore[import-not-found]

            pdf = FPDF(format="A4")
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.set_margins(15, 15, 15)
            pdf.add_page()
            pdf.add_font("ArabicFont", fname=str(font_path))
            pdf.set_font("ArabicFont", size=11)
            has_hb = (
                importlib.util.find_spec("uharfbuzz") is not None
                and hasattr(pdf, "set_text_shaping")
            )

            def _write_fpdf_line(raw_line: str, line_h: float, font_size: float, *, center: bool = False) -> None:
                clean = re.sub(r"[`*_]+", "", str(raw_line or "")).strip()
                if not clean:
                    pdf.ln(line_h * 0.6)
                    return
                pdf.set_font("ArabicFont", size=font_size)
                has_ar = bool(_HAS_ARABIC_ANY_RE.search(clean))
                has_lat = bool(re.search(r"[A-Za-z]", clean))
                first_strong = _FIRST_STRONG_CHAR_RE.search(clean)
                rtl_lead = bool(first_strong and not first_strong.group(0).isascii())
                align = "C" if center else ("R" if (has_ar and (not has_lat or rtl_lead)) else "L")

                if has_ar and not has_lat:
                    if has_hb:
                        pdf.set_text_shaping(use_shaping_engine=True, direction="rtl", script="arab", language="ara")
                        rendered = clean
                    else:
                        rendered = shape_arabic_for_chart(clean, force=True)
                elif has_ar and has_lat:
                    # Disable HarfBuzz on mixed Arabic+Latin lines and apply explicit BiDi/shaping
                    # so neither Arabic words nor Latin tokens ever reverse.
                    if has_hb:
                        pdf.set_text_shaping(use_shaping_engine=False)
                    rendered = shape_arabic_for_chart(clean, force=True)
                else:
                    if has_hb:
                        pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")
                    rendered = clean

                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(pdf.epw, line_h, rendered, align=align, new_x="LMARGIN", new_y="NEXT")
                if has_hb:
                    pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")

            _write_fpdf_line(title, 8.5, 15, center=True)
            pdf.ln(3)
            for heading, body in sections:
                _write_fpdf_line(heading, 7.5, 12)
                pdf.ln(1)
                for ln in (body or "").splitlines():
                    _write_fpdf_line(ln, 5.5, 9.5)
                pdf.ln(3)
            if chart_path and chart_path.is_file():
                pdf.add_page()
                pdf.set_x(pdf.l_margin)
                pdf.image(str(chart_path), w=min(180.0, float(pdf.epw)))
            pdf.output(str(out_pdf))
            if out_pdf.is_file() and out_pdf.stat().st_size > 100:
                return out_pdf
        except Exception:
            pass

    # Path 3: Matplotlib PdfPages using plot_utils.ar() (guard against Matplotlib 3.11+ double-reversal)
    try:
        import matplotlib  # type: ignore[import-not-found]
        matplotlib.use("Agg")
        import matplotlib.image as mpimg  # type: ignore[import-not-found]
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore[import-not-found]

        try:
            import plot_utils  # type: ignore[import-not-found]
        except ImportError:
            from runner import plot_utils  # type: ignore[import-not-found]

        plot_utils.configure_arabic_matplotlib(cache_dir=cache_dir)
        matplotlib.rcParams["pdf.fonttype"] = 42

        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.50, 0.94, plot_utils.ar(title), fontsize=15, fontweight="bold", ha="center", va="top")
            y = 0.89
            for heading, body in sections:
                if y < 0.14:
                    pdf.savefig(fig)
                    plt.close(fig)
                    fig = plt.figure(figsize=(8.27, 11.69))
                    y = 0.94
                fig.text(0.08, y, plot_utils.ar(heading), fontsize=12, fontweight="bold", va="top")
                y -= 0.03
                for ln in (body or "").splitlines():
                    if y < 0.08:
                        pdf.savefig(fig)
                        plt.close(fig)
                        fig = plt.figure(figsize=(8.27, 11.69))
                        y = 0.94
                    clean_ln = re.sub(r"[`*_]+", "", ln).strip()
                    if not clean_ln:
                        y -= 0.015
                        continue
                    has_ar = bool(_HAS_ARABIC_ANY_RE.search(clean_ln))
                    first_s = _FIRST_STRONG_CHAR_RE.search(clean_ln)
                    rtl_lead = bool(has_ar and first_s and not first_s.group(0).isascii())
                    fig.text(
                        0.92 if rtl_lead else 0.08,
                        y,
                        plot_utils.ar(clean_ln),
                        fontsize=9.5,
                        ha="right" if rtl_lead else "left",
                        va="top",
                    )
                    y -= 0.022
                y -= 0.015
            pdf.savefig(fig)
            plt.close(fig)

            if chart_path and chart_path.is_file():
                fig_img = plt.figure(figsize=(8.27, 11.69))
                ax_img = fig_img.add_axes([0.05, 0.15, 0.90, 0.72])
                ax_img.imshow(mpimg.imread(str(chart_path)))
                ax_img.axis("off")
                pdf.savefig(fig_img)
                plt.close(fig_img)
        if out_pdf.is_file() and out_pdf.stat().st_size > 100:
            return out_pdf
    except Exception:
        pass

    return render_report_pdf(
        output_dir,
        title=title,
        sections=sections,
        image_paths=[chart_path] if chart_path and chart_path.exists() else [],
        rtl=True,
        cache_dir=cache_dir,
        allow_font_download=allow_font_download,
    )


def _strip_md_metadata(text: str) -> str:
    """Strip YAML frontmatter and Shamela citation headings before stylometric analysis."""
    cleaned = re.sub(r"^---\s*\n.*?\n---\s*\n?", "", text, count=1, flags=re.DOTALL)
    cleaned = re.sub(r"^##\s*\[ج[^\n]+\]\s*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _load_documents(input_dir: Path) -> Dict[str, str]:
    """Load per-book documents via shared runner/corpus_loader.py (prevents multi-ingestion)."""
    records = load_corpus_records(input_dir, min_chars=1, sanitize=False)
    grouped: Dict[str, List[str]] = {}
    for rec in records:
        bid = str(rec.get("book_id") or "")
        btitle = str(rec.get("book_title") or "")
        if btitle and btitle != bid:
            label = btitle
        elif bid.isdigit():
            label = f"book_{bid}"
        else:
            label = btitle or bid or "unknown"
        grouped.setdefault(label, []).append(str(rec.get("text") or ""))
    return {label: "\n".join(parts) for label, parts in grouped.items()}


def run(ctx: Any) -> None:
    task = str(ctx.params.get("task") or "both").lower()
    if task not in ("arudh", "stylometry", "both"):
        raise ValueError(f"Task tidak valid: '{task}'. Gunakan 'arudh', 'stylometry', atau 'both'.")

    input_mode = str(ctx.params.get("input_mode") or "auto").strip().lower()
    if input_mode not in _VALID_INPUT_MODES:
        raise ValueError(f"input_mode tidak valid: '{input_mode}'. Gunakan 'auto', 'poetry_only', atau 'mixed_prose'.")

    max_verses_raw = ctx.params.get("max_verses")
    max_verses = max(1, int(max_verses_raw)) if max_verses_raw is not None else 500

    arudh_model = str(ctx.params.get("arudh_model") or "").strip()
    prompt_prefix = str(ctx.params.get("arudh_prompt_prefix") or "arudh: ")
    poem_lines_param = list(ctx.params.get("poem_lines") or [])
    function_words = list(ctx.params.get("function_words") or DEFAULT_HURUF_MAANI)
    n_mfw = int(ctx.params.get("n_mfw") or 100)
    target_doc = str(ctx.params.get("target_doc") or "").strip()

    if ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    docs = _load_documents(ctx.input_dir)
    analysis: Dict[str, Any] = {"task": task}
    highlights: List[str] = []

    if task in ("arudh", "both"):
        raw_lines = [str(l).strip() for l in poem_lines_param if str(l).strip()]
        from_poem_lines = bool(raw_lines)
        if not raw_lines:
            for txt in docs.values():
                for ln in txt.splitlines():
                    if ln.strip():
                        raw_lines.append(ln.strip())
        if not raw_lines:
            raise FileNotFoundError("Tidak ada bait syair ditemukan pada poem_lines maupun drive_input.")

        lines_total = len(raw_lines)
        sanitized_entries: List[Tuple[str, int, int]] = []
        cur_block_id = 0
        for raw_idx, ln in enumerate(raw_lines):
            if re.match(r"^#{1,6}\s+", ln) or re.match(r"^[-*_=]{3,}\s*$", ln) or _VERSE_LEADIN_ONLY_RE.match(ln):
                cur_block_id += 1
                continue
            if _VERSE_INLINE_LEADIN_RE.match(ln):
                cur_block_id += 1
            cleaned = sanitize_line(ln, preserve_hemistich_sep=True)
            if cleaned is not None:
                sanitized_entries.append((cleaned, cur_block_id, raw_idx))
            else:
                cur_block_id += 1

        sanitized_lines = [e[0] for e in sanitized_entries]
        entry_meta_by_line: Dict[str, List[Tuple[int, int]]] = {}
        for txt_v, bid_v, lidx_v in sanitized_entries:
            entry_meta_by_line.setdefault(txt_v, []).append((bid_v, lidx_v))
        lines_after_sanitization = len(sanitized_lines)

        if from_poem_lines or input_mode == "poetry_only":
            effective_mode = "poetry_only"
        elif input_mode == "mixed_prose":
            effective_mode = "mixed_prose"
        else:
            effective_mode = detect_input_mode(raw_lines, sanitized_lines)

        if effective_mode == "mixed_prose":
            candidate_verses = extract_candidate_verses(sanitized_lines)
        else:
            candidate_verses = deduplicate_verses(sanitized_lines)

        candidate_count = len(candidate_verses)
        sampling_applied = candidate_count > max_verses
        selected_verses = sample_evenly(candidate_verses, max_verses)

        ctx.report_progress(25, f"Menjalankan taqti' 'arudhi untuk {len(selected_verses)} bait (mode={effective_mode})...")
        scanned = []
        for ln in selected_verses:
            sc = scan_arabic_verse(ln)
            meta_q = entry_meta_by_line.get(ln)
            if meta_q:
                bid_v, lidx_v = meta_q.pop(0)
                sc["block_id"] = bid_v
                sc["line_idx"] = lidx_v
            scanned.append(sc)
        scanned = apply_qasidah_voting(scanned)
        for sc in scanned:
            sc.pop("block_id", None)
            sc.pop("line_idx", None)
        backend_used = "deterministic_khalil_16bahr"

        if arudh_model and scanned:
            ref_kind, ref_target = resolve_arudh_model_ref(arudh_model)
            model_path = ref_target
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                if ref_kind == "drive" and ctx.drive_io:
                    ctx.report_progress(35, f"Mengunduh checkpoint ByT5 dari Drive:/Colab-Hub/models/{ref_target}/...")
                    local_model_dir = tdir / "drive_model"
                    ctx.drive_io.resolve_and_download_input(f"models/{ref_target}", local_model_dir)
                    model_path = str(local_model_dir)

                constraints = Path("/tmp/colab_hub/recipes/constraints/lab_arudh_stylometry.txt")
                py_bin = ensure_recipe_venv(
                    "lab_arudh_stylometry",
                    packages=["transformers", "sentencepiece"],
                    constraints_path=constraints if constraints.exists() else None,
                    system_site_packages=True,
                )
                worker_py = tdir / "byt5_worker.py"
                cfg_json = tdir / "byt5_cfg.json"
                preds_out = tdir / "preds.json"
                worker_py.write_text(_BYT5_WORKER, encoding="utf-8")
                cfg_json.write_text(
                    json.dumps(
                        {
                            "model_path": model_path,
                            "prefix": prompt_prefix,
                            "hemistichs": [h for v in scanned for h in (v["sadr"], v["ajuz"] or v["sadr"])],
                            "preds_out": str(preds_out),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                run_worker_subprocess(
                    [str(py_bin), str(worker_py), str(cfg_json)],
                    label="lab_arudh_stylometry byt5 worker",
                    stderr_tail_lines=40,
                )
                preds = json.loads(preds_out.read_text(encoding="utf-8"))
                for idx, v in enumerate(scanned):
                    p_sadr = parse_byt5_arudh_output(preds[idx * 2])
                    p_ajuz = parse_byt5_arudh_output(preds[idx * 2 + 1]) if v["ajuz"] else None
                    v["bahr"] = p_sadr["bahr"]
                    v["pattern"] = f"{p_sadr['pattern']} {p_ajuz['pattern']}".strip() if p_ajuz else p_sadr["pattern"]
                    v["confidence"] = p_sadr["confidence"]
                    v["byt5_raw"] = {"sadr": preds[idx * 2], "ajuz": preds[idx * 2 + 1] if v["ajuz"] else ""}
                backend_used = f"byt5:{arudh_model}"

        bahr_counts = Counter(v["bahr"] for v in scanned)
        if bahr_counts:
            dominant_bahr, dom_count = bahr_counts.most_common(1)[0]
        else:
            dominant_bahr, dom_count = ("غير محدد", 0)

        analysis["arudh"] = {
            "backend": backend_used,
            "input_mode_requested": input_mode,
            "input_mode_effective": effective_mode,
            "lines_total": lines_total,
            "lines_after_sanitization": lines_after_sanitization,
            "candidate_verses_detected": candidate_count,
            "verses_scanned": len(scanned),
            "sampling_applied": sampling_applied,
            "verse_count": len(scanned),
            "dominant_bahr": dominant_bahr,
            "bahr_counts": dict(bahr_counts),
            "verses": scanned,
        }
        highlights.append(
            f"'Arudh ({backend_used}, mode={effective_mode}): {len(scanned)}/{candidate_count} candidate verses scanned "
            f"(from {lines_after_sanitization}/{lines_total} sanitized lines); dominant meter = `{dominant_bahr}` ({dom_count}/{len(scanned)})."
        )

    stylometry_mode = "none"
    if task in ("stylometry", "both"):
        clean_docs = {name: sanitize_document_for_stylometry(txt) for name, txt in docs.items()}
        if len(clean_docs) >= 2:
            stylometry_mode = "multi_document"
            ctx.report_progress(60, f"Menghitung Burrows' Delta & huruf ma'ani pada {len(clean_docs)} dokumen...")
            stylo = compute_burrows_delta(clean_docs, function_words=function_words, n_mfw=n_mfw)
            stylo["mode"] = "multi_document"
            stylo["cross_document_delta"] = {"status": "computed"}
            if target_doc and target_doc in stylo["distance_matrix"]:
                ranking = sorted(
                    (
                        {"document": other, "delta": score}
                        for other, score in stylo["distance_matrix"][target_doc].items()
                        if other != target_doc
                    ),
                    key=lambda x: x["delta"],
                )
                stylo["target_ranking"] = ranking
                if ranking:
                    highlights.append(
                        f"Tahqiq al-nisbah for `{target_doc}`: closest match = `{ranking[0]['document']}` (Delta = {ranking[0]['delta']})."
                    )
            else:
                fc = stylo.get("feature_composition") or {}
                comp_note = (
                    f" ({fc.get('mfw_count', n_mfw)} MFW + {fc.get('extra_function_words_count', 0)} function words)"
                    if fc
                    else ""
                )
                pca_note = ""
                if (stylo.get("pca") or {}).get("status") == "skipped":
                    pca_note = f" PCA skipped: {stylo['pca']['reason']}"
                highlights.append(
                    f"Stylometry ({stylo.get('metric_scope', 'cosine_delta')}) computed across {len(clean_docs)} documents "
                    f"using {stylo['feature_count']} features{comp_note}.{pca_note}"
                )
            analysis["stylometry"] = stylo
        elif len(clean_docs) == 1:
            stylometry_mode = "single_document"
            doc_name, doc_text = next(iter(clean_docs.items()))
            ctx.report_progress(60, f"Menjalankan Single-Document Stylometry Profile & Rolling Delta pada `{doc_name}`...")
            uni = compute_univariate_stylometry(doc_name, doc_text, function_words=function_words, n_mfw=n_mfw)
            rolling = compute_intra_document_rolling_delta(doc_name, doc_text, function_words=function_words, n_mfw=n_mfw)
            cross_skipped = {
                "status": "skipped",
                "reason": "Requires >= 2 documents for inter-document Z-score standard deviation",
            }
            analysis["stylometry"] = {
                "mode": "single_document",
                "documents": [doc_name],
                "cross_document_delta": cross_skipped,
                "univariate_profile": uni,
                "intra_document_rolling_delta": rolling,
            }
            top_fw_str = ", ".join(f"{f['word']} ({f['count']})" for f in uni["top_function_words"][:5]) or "(none)"
            highlights.append(
                f"Stylometry (single-document fallback for `{doc_name}`): cross-document Delta skipped "
                f"({cross_skipped['reason']}). Tokens={uni['total_tokens']:,}, TTR={uni['type_token_ratio']}, "
                f"Hapax={uni['hapax_legomena_ratio']}, AvgSentence={uni['avg_sentence_length_words']} words; "
                f"top huruf ma'ani: {top_fw_str}."
            )
            if rolling["status"] == "computed":
                mdiv = rolling["most_divergent_segment"]
                highlights.append(
                    f"Intra-document rolling Burrows' Delta computed across {rolling['segment_count']} segments "
                    f"({rolling['feature_count']} features); most divergent = `{mdiv['segment']}` (mean Delta = {mdiv['mean_delta']})."
                )
            else:
                highlights.append(f"Intra-document rolling Burrows' Delta skipped: {rolling['reason']}.")
        else:
            if task == "stylometry":
                raise FileNotFoundError("Tidak ada dokumen ditemukan pada drive_input untuk analisis stylometry.")
            if poem_lines_param:
                stylometry_mode = "single_document"
                joined = "\n".join(str(l).strip() for l in poem_lines_param if str(l).strip())
                uni = compute_univariate_stylometry("poem_lines", joined, function_words=function_words, n_mfw=n_mfw)
                rolling = compute_intra_document_rolling_delta("poem_lines", joined, function_words=function_words, n_mfw=n_mfw)
                analysis["stylometry"] = {
                    "mode": "single_document",
                    "documents": ["poem_lines"],
                    "cross_document_delta": {
                        "status": "skipped",
                        "reason": "Requires >= 2 documents for inter-document Z-score standard deviation",
                    },
                    "univariate_profile": uni,
                    "intra_document_rolling_delta": rolling,
                }
                highlights.append(
                    f"Stylometry (single-document fallback on `poem_lines`): cross-document Delta skipped; "
                    f"Tokens={uni['total_tokens']:,}, TTR={uni['type_token_ratio']}."
                )
            else:
                stylometry_mode = "skipped"
                analysis["stylometry"] = {
                    "mode": "skipped",
                    "documents": [],
                    "cross_document_delta": {"status": "skipped", "reason": "No documents loaded"},
                }

    analysis_path = ctx.output_dir / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")

    sections = [("Key Findings", "\n".join(highlights))]
    if "arudh" in analysis:
        sample_v: List[str] = []
        for v in analysis["arudh"]["verses"][:12]:
            # Keep Arabic verse text on a pure-Arabic RTL line and binary scansion on a separate LTR line
            sample_v.append(f"• البحر: {v['bahr']} — {v['original'][:100]}")
            sample_v.append(f"  Scansion (conf={v['confidence']}): {v['pattern']}")
        sections.append(("'Arudh Scansion Sample", "\n".join(sample_v) or "(No candidate verses detected)"))
    if "stylometry" in analysis:
        st = analysis["stylometry"]
        if st.get("target_ranking"):
            rank_lines = [
                f"- {r['document']}: Delta = {r['delta']}"
                for r in st["target_ranking"][:10]
            ]
            sections.append(("Authorship Ranking (Burrows' Delta)", "\n".join(rank_lines)))
        elif st.get("univariate_profile"):
            uni = st["univariate_profile"]
            prof_lines = [
                f"- Mode: single_document (cross-document Delta skipped: {st['cross_document_delta']['reason']})",
                f"- Tokens: {uni['total_tokens']:,} | Unique: {uni['unique_tokens']:,} | TTR: {uni['type_token_ratio']} | Hapax: {uni['hapax_legomena_ratio']}",
                f"- Sentences: {uni['sentence_count']:,} | Avg length: {uni['avg_sentence_length_words']} words",
            ]
            for fw in uni.get("top_function_words", [])[:15]:
                prof_lines.append(f"- {fw['word']}: {fw['count']} ({fw['rel_per_1000']} per 1,000)")
            rolling = st.get("intra_document_rolling_delta") or {}
            if rolling.get("status") == "computed":
                mdiv = rolling["most_divergent_segment"]
                prof_lines.append(
                    f"- Rolling Delta ({rolling['segment_count']} segments): most divergent = {mdiv['segment']} (mean Delta = {mdiv['mean_delta']})"
                )
            sections.append(("Stylometry Profile (Single-Document Fallback)", "\n".join(prof_lines)))

    # Render preview_chart.png (and report.pdf in venv when running on Colab with DriveIO)
    chart_path: Optional[Path] = None
    plot_py_bin = os.sys.executable
    use_venv_pdf = False
    if ctx.drive_io is not None:
        try:
            constraints = resolve_constraints_path("lab_arudh_stylometry.txt")
            plot_py_bin = str(
                ensure_recipe_venv(
                    "lab_arudh_stylometry",
                    packages=[
                        "matplotlib",
                        "numpy",
                        "arabic-reshaper",
                        "python-bidi",
                        "fpdf2",
                        "uharfbuzz",
                    ],
                    constraints_path=constraints,
                    system_site_packages=True,
                )
            )
            use_venv_pdf = True
        except Exception:
            plot_py_bin = os.sys.executable

    try:
        with tempfile.TemporaryDirectory() as td:
            p_py = Path(td) / "plot.py"
            p_cfg = Path(td) / "plot_cfg.json"
            p_py.write_text(_PLOT_WORKER, encoding="utf-8")
            p_cfg.write_text(
                json.dumps(
                    {
                        "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
                        "recipes_dir": str(Path(__file__).resolve().parent),
                        "analysis_path": str(analysis_path),
                        "output_dir": str(ctx.output_dir),
                        "cache_dir": str(ctx.cache_dir) if getattr(ctx, "cache_dir", None) else "",
                        "render_pdf": use_venv_pdf,
                        "pdf_title": "تقرير العروض والأسلوبية — Meja C",
                        "pdf_sections": sections,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [plot_py_bin, str(p_py), str(p_cfg)],
                check=False,
                stderr=subprocess.DEVNULL if plot_py_bin == os.sys.executable else None,
            )
            if (ctx.output_dir / "preview_chart.png").exists():
                chart_path = ctx.output_dir / "preview_chart.png"
    except Exception:
        pass

    if not (ctx.output_dir / "report.pdf").exists():
        _render_arudh_report_pdf(
            ctx.output_dir,
            title="تقرير العروض والأسلوبية — Meja C",
            sections=sections,
            chart_path=chart_path,
            cache_dir=getattr(ctx, "cache_dir", None),
            allow_font_download=bool(ctx.drive_io is not None),
        )

    write_summary_markdown(
        ctx.output_dir,
        title="Meja C — 'Arudh Prosody & Authorship Stylometry",
        metadata={
            "task": task,
            "input_mode": input_mode,
            "arudh_model": arudh_model or "deterministic_khalil_16bahr",
            "documents_loaded": len(docs),
            "stylometry_mode": stylometry_mode,
            "target_doc": target_doc or "(none)",
        },
        highlights=highlights or ["Analisis Meja C selesai."],
    )
    ctx.report_progress(92, "Meja C selesai.")
