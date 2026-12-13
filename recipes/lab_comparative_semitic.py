"""Zone 3 Recipe (Turats — Meja H): Comparative Semitic Philology & Ibn Jinni's Ishtiqaaq Akbar Permutation Test."""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arabic_text import (
    normalize_arabic_orthography,
    normalize_for_lexical_matching,
    strip_tashkil,
)
from corpus_loader import ANALYTIC_PARQUET_EXCLUSIONS, GLOBAL_FILENAME_BLACKLIST, load_corpus_records
from reporting import (
    MAX_SUMMARY_BYTES,
    configure_matplotlib_arabic_font,
    format_arabic_label,
    render_report_pdf,
    save_preview_chart,
    shape_arabic_text,
    truncate_utf8_bytes,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv, resolve_constraints_path

RECIPE_META = {
    "name": "lab_comparative_semitic",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_MODES = ("cognate_alignment", "ishtiqaaq_akbar", "both")
DEFAULT_MODE = "both"
VALID_LANGUAGES = ("ar", "he", "syc", "gez", "akk", "uga")
DEFAULT_LANGUAGES = ["ar", "he", "syc", "gez", "akk"]
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_N_PERMUTATIONS = 1000
DEFAULT_MAX_CORPUS_ENTRIES = 5000

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u064B-\u065F\u0670\u0640]+")
_HEBREW_NIQQUD_RE = re.compile(r"[\u0591-\u05BF\u05C3-\u05C7]")
_SYRIAC_DIACRITIC_RE = re.compile(r"[\u0730-\u074A]")
_COGNATE_TABLE_EXTS = (".tsv", ".csv", ".parquet", ".jsonl")

# ---------------------------------------------------------------------------
# Proto-Semitic Sound Correspondence & Deterministic Articulatory Features
# ---------------------------------------------------------------------------

# Maps Proto-Semitic phoneme -> expected regular consonant reflex in each Semitic branch
PROTO_SEMITIC_CORRESPONDENCES: Dict[str, Dict[str, str]] = {
    "*b": {"ar": "ب", "he": "ב", "syc": "ܒ", "gez": "በ", "akk": "b", "uga": "b"},
    "*p": {"ar": "ف", "he": "פ", "syc": "ܦ", "gez": "ፈ", "akk": "p", "uga": "p"},
    "*m": {"ar": "م", "he": "מ", "syc": "ܡ", "gez": "መ", "akk": "m", "uga": "m"},
    "*w": {"ar": "و", "he": "ו", "syc": "ܘ", "gez": "ወ", "akk": "w", "uga": "w"},
    "*t": {"ar": "ت", "he": "ת", "syc": "ܬ", "gez": "ተ", "akk": "t", "uga": "t"},
    "*d": {"ar": "د", "he": "ד", "syc": "ܕ", "gez": "ደ", "akk": "d", "uga": "d"},
    "*tʼ": {"ar": "ط", "he": "ט", "syc": "ܛ", "gez": "ጠ", "akk": "ṭ", "uga": "ṭ"},
    "*n": {"ar": "ن", "he": "נ", "syc": "ܢ", "gez": "ነ", "akk": "n", "uga": "n"},
    "*l": {"ar": "ل", "he": "ל", "syc": "ܠ", "gez": "ለ", "akk": "l", "uga": "l"},
    "*r": {"ar": "ر", "he": "ר", "syc": "ܪ", "gez": "ረ", "akk": "r", "uga": "r"},
    "*θ": {"ar": "ث", "he": "שׁ", "syc": "ܬ", "gez": "ሰ", "akk": "š", "uga": "ṯ"},
    "*ð": {"ar": "ذ", "he": "ז", "syc": "ܕ", "gez": "ዘ", "akk": "z", "uga": "ḏ"},
    "*θʼ": {"ar": "ظ", "he": "צ", "syc": "ܛ", "gez": "ዘ", "akk": "ṣ", "uga": "ẓ"},
    "*s": {"ar": "س", "he": "ס", "syc": "ܣ", "gez": "ሰ", "akk": "s", "uga": "s"},
    "*z": {"ar": "ز", "he": "ז", "syc": "ܙ", "gez": "ዘ", "akk": "z", "uga": "z"},
    "*tsʼ": {"ar": "ص", "he": "צ", "syc": "ܨ", "gez": "ጸ", "akk": "ṣ", "uga": "ṣ"},
    "*ɬ": {"ar": "ش", "he": "שׂ", "syc": "ܣ", "gez": "ሠ", "akk": "š", "uga": "š"},
    "*ɬʼ": {"ar": "ض", "he": "צ", "syc": "ܥ", "gez": "ፀ", "akk": "ṣ", "uga": "ṣ"},
    "*ʃ": {"ar": "س", "he": "שׁ", "syc": "ܫ", "gez": "ሰ", "akk": "š", "uga": "š"},
    "*j": {"ar": "ي", "he": "י", "syc": "ܝ", "gez": "የ", "akk": "y", "uga": "y"},
    "*k": {"ar": "ك", "he": "כ", "syc": "ܟ", "gez": "ከ", "akk": "k", "uga": "k"},
    "*g": {"ar": "ج", "he": "ג", "syc": "ܓ", "gez": "ገ", "akk": "g", "uga": "g"},
    "*q": {"ar": "ق", "he": "ק", "syc": "ܩ", "gez": "ቀ", "akk": "q", "uga": "q"},
    "*x": {"ar": "خ", "he": "ח", "syc": "ܚ", "gez": "ኀ", "akk": "ḫ", "uga": "ḫ"},
    "*ɣ": {"ar": "غ", "he": "ע", "syc": "ܥ", "gez": "ዐ", "akk": "∅", "uga": "ġ"},
    "*ħ": {"ar": "ح", "he": "ח", "syc": "ܚ", "gez": "ሐ", "akk": "∅", "uga": "ḥ"},
    "*ʕ": {"ar": "ع", "he": "ע", "syc": "ܥ", "gez": "ዐ", "akk": "∅", "uga": "ʿ"},
    "*ʔ": {"ar": "ء", "he": "א", "syc": "ܐ", "gez": "አ", "akk": "ʾ", "uga": "ʾ"},
    "*h": {"ar": "ه", "he": "ה", "syc": "ܗ", "gez": "ሀ", "akk": "∅", "uga": "h"},
}

# Arabic letter -> primary Proto-Semitic antecedent (for forward root projection & rule lookup)
_ARABIC_TO_PS: Dict[str, str] = {
    "ب": "*b",
    "ف": "*p",
    "م": "*m",
    "و": "*w",
    "ت": "*t",
    "ة": "*t",
    "د": "*d",
    "ط": "*tʼ",
    "ن": "*n",
    "ل": "*l",
    "ر": "*r",
    "ث": "*θ",
    "ذ": "*ð",
    "ظ": "*θʼ",
    "س": "*ʃ",
    "ز": "*z",
    "ص": "*tsʼ",
    "ش": "*ɬ",
    "ض": "*ɬʼ",
    "ي": "*j",
    "ى": "*j",
    "ك": "*k",
    "ج": "*g",
    "ق": "*q",
    "خ": "*x",
    "غ": "*ɣ",
    "ح": "*ħ",
    "ع": "*ʕ",
    "ء": "*ʔ",
    "أ": "*ʔ",
    "إ": "*ʔ",
    "آ": "*ʔ",
    "ؤ": "*ʔ",
    "ئ": "*ʔ",
    "ا": "*ʔ",
    "ه": "*h",
}

# Surface consonant -> IPA representation per script/language
_ARABIC_TO_IPA: Dict[str, str] = {
    "ء": "ʔ",
    "أ": "ʔ",
    "إ": "ʔ",
    "آ": "ʔ",
    "ؤ": "ʔ",
    "ئ": "ʔ",
    "ا": "ʔ",
    "ب": "b",
    "ت": "t",
    "ث": "θ",
    "ج": "dʒ",
    "ح": "ħ",
    "خ": "x",
    "د": "d",
    "ذ": "ð",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "ʃ",
    "ص": "sˤ",
    "ض": "dˤ",
    "ط": "tˤ",
    "ظ": "ðˤ",
    "ع": "ʕ",
    "غ": "ʁ",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "ة": "t",
    "و": "w",
    "ي": "j",
    "ى": "j",
}

_HEBREW_TO_IPA: Dict[str, str] = {
    "א": "ʔ",
    "ב": "b",
    "ג": "ɡ",
    "ד": "d",
    "ה": "h",
    "ו": "w",
    "ז": "z",
    "ח": "ħ",
    "ט": "tˤ",
    "י": "j",
    "כ": "k",
    "ך": "k",
    "ל": "l",
    "מ": "m",
    "ם": "m",
    "נ": "n",
    "ן": "n",
    "ס": "s",
    "ע": "ʕ",
    "פ": "p",
    "ף": "p",
    "צ": "sˤ",
    "ץ": "sˤ",
    "ק": "q",
    "ר": "r",
    "שׁ": "ʃ",
    "שׂ": "s",
    "ש": "ʃ",
    "ת": "t",
}

_SYRIAC_TO_IPA: Dict[str, str] = {
    "ܐ": "ʔ",
    "ܒ": "b",
    "ܓ": "ɡ",
    "ܕ": "d",
    "ܗ": "h",
    "ܘ": "w",
    "ܙ": "z",
    "ܚ": "ħ",
    "ܛ": "tˤ",
    "ܝ": "j",
    "ܟ": "k",
    "ܠ": "l",
    "ܡ": "m",
    "ܢ": "n",
    "ܣ": "s",
    "ܥ": "ʕ",
    "ܦ": "p",
    "ܨ": "sˤ",
    "ܩ": "q",
    "ܪ": "r",
    "ܫ": "ʃ",
    "ܬ": "t",
}

# Ge'ez Ethiopic Fidäl block base codepoint -> IPA consonant
_GEEZ_BASE_RANGES: Tuple[Tuple[int, int, str], ...] = (
    (0x1200, 0x1207, "h"),   # ሀ
    (0x1208, 0x120F, "l"),   # ለ
    (0x1210, 0x1217, "ħ"),   # ሐ
    (0x1218, 0x121F, "m"),   # መ
    (0x1220, 0x1227, "ɬ"),   # ሠ
    (0x1228, 0x122F, "r"),   # ረ
    (0x1230, 0x1237, "s"),   # ሰ
    (0x1238, 0x123F, "ʃ"),   # ሸ
    (0x1240, 0x1247, "q"),   # ቀ (ejective kʼ / uvular)
    (0x1260, 0x1267, "b"),   # በ
    (0x1270, 0x1277, "t"),   # ተ
    (0x1280, 0x1287, "x"),   # ኀ
    (0x1290, 0x1297, "n"),   # ነ
    (0x12A0, 0x12A7, "ʔ"),   # አ
    (0x12A8, 0x12AF, "k"),   # ከ
    (0x12C8, 0x12CF, "w"),   # ወ
    (0x12D0, 0x12D7, "ʕ"),   # ዐ
    (0x12D8, 0x12DF, "z"),   # ዘ
    (0x12E8, 0x12EF, "j"),   # የ
    (0x12F0, 0x12F7, "d"),   # ደ
    (0x1308, 0x130F, "ɡ"),   # ገ
    (0x1320, 0x1327, "tʼ"),  # ጠ
    (0x1338, 0x133F, "sʼ"),  # ጸ
    (0x1340, 0x1347, "ɬʼ"),  # ፀ
    (0x1348, 0x134F, "f"),   # ፈ
    (0x1350, 0x1357, "p"),   # ፐ
)

_LATIN_SEMITIC_TO_IPA: Dict[str, str] = {
    "ʾ": "ʔ",
    "'": "ʔ",
    "ʔ": "ʔ",
    "ʿ": "ʕ",
    "`": "ʕ",
    "ʕ": "ʕ",
    "b": "b",
    "p": "p",
    "f": "f",
    "m": "m",
    "w": "w",
    "t": "t",
    "d": "d",
    "ṭ": "tˤ",
    "tˤ": "tˤ",
    "tʼ": "tʼ",
    "ṯ": "θ",
    "θ": "θ",
    "ḏ": "ð",
    "ð": "ð",
    "ẓ": "ðˤ",
    "ðˤ": "ðˤ",
    "n": "n",
    "l": "l",
    "r": "r",
    "s": "s",
    "z": "z",
    "š": "ʃ",
    "ʃ": "ʃ",
    "ś": "ɬ",
    "ɬ": "ɬ",
    "ṣ": "sˤ",
    "sˤ": "sˤ",
    "sʼ": "sʼ",
    "ḍ": "dˤ",
    "dˤ": "dˤ",
    "ɬʼ": "ɬʼ",
    "y": "j",
    "j": "j",
    "k": "k",
    "g": "ɡ",
    "ɡ": "ɡ",
    "ǧ": "dʒ",
    "dʒ": "dʒ",
    "q": "q",
    "ḫ": "x",
    "x": "x",
    "ġ": "ʁ",
    "ʁ": "ʁ",
    "ḥ": "ħ",
    "ħ": "ħ",
    "h": "h",
    "∅": "∅",
}

# Place scale [0.0..1.0], Manner scale [0.0..1.0], voicing, emphatic, sonorant, continuant, lateral, sibilant
_IPA_FEATURES: Dict[str, Tuple[float, float, float, float, float, float, float, float]] = {
    "p":  (0.05, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "b":  (0.05, 0.00, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "m":  (0.05, 0.70, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "w":  (0.08, 0.90, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "f":  (0.12, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "θ":  (0.20, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "ð":  (0.20, 0.35, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "ðˤ": (0.20, 0.35, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0),
    "t":  (0.28, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "d":  (0.28, 0.00, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "tˤ": (0.28, 0.00, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "tʼ": (0.28, 0.00, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "dˤ": (0.28, 0.00, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "s":  (0.30, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
    "z":  (0.30, 0.35, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0),
    "sˤ": (0.30, 0.35, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    "sʼ": (0.30, 0.35, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    "ɬ":  (0.32, 0.35, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5),
    "ɬʼ": (0.32, 0.35, 0.0, 1.0, 0.0, 1.0, 1.0, 0.5),
    "n":  (0.30, 0.70, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "l":  (0.32, 0.80, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0),
    "r":  (0.34, 0.82, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "ʃ":  (0.42, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
    "dʒ": (0.42, 0.18, 1.0, 0.0, 0.0, 0.0, 0.0, 0.7),
    "j":  (0.50, 0.90, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "k":  (0.62, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "ɡ":  (0.62, 0.00, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "x":  (0.72, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "ʁ":  (0.74, 0.35, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "q":  (0.75, 0.00, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "ħ":  (0.86, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "ʕ":  (0.86, 0.35, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "ʔ":  (0.98, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "h":  (0.98, 0.35, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "∅":  (1.00, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}

_FEATURE_WEIGHTS = np.array([1.6, 1.4, 0.8, 1.1, 0.9, 0.7, 0.6, 0.8], dtype=np.float64)

# Curated Comparative Semitic Cognate Lexicon (standard attested cognates across 6 languages)
CURATED_SEMITIC_LEXICON: Dict[str, Dict[str, str]] = {
    "قول": {"proto": "*qwl", "gloss": "to speak, voice", "ar": "قول", "he": "קול", "syc": "ܩܠܐ", "gez": "ቃል", "akk": "qālu", "uga": "ql"},
    "قلب": {"proto": "*qlb", "gloss": "heart, turn", "ar": "قلب", "he": "לבב", "syc": "ܠܒܐ", "gez": "ልብ", "akk": "libbu", "uga": "lb"},
    "رئة": {"proto": "*rʔy", "gloss": "lung, breath", "ar": "رئة", "he": "ראה", "syc": "ܪܐܬܐ", "gez": "ርእየ", "akk": "irtu", "uga": "rʾt"},
    "ودد": {"proto": "*wdd", "gloss": "love, affection", "ar": "ودد", "he": "ידד", "syc": "ܘܕܕ", "gez": "ወደደ", "akk": "dadū", "uga": "wdd"},
    "ثور": {"proto": "*θawr", "gloss": "bull, ox", "ar": "ثور", "he": "שׁור", "syc": "ܬܘܪܐ", "gez": "ሰውር", "akk": "šūru", "uga": "ṯr"},
    "ذهب": {"proto": "*ðahab", "gloss": "gold", "ar": "ذهب", "he": "זהב", "syc": "ܕܗܒܐ", "gez": "ዘሀብ", "akk": "šēbu", "uga": "ḏhb"},
    "ظل":  {"proto": "*θʼill", "gloss": "shadow, shade", "ar": "ظل", "he": "צל", "syc": "ܛܠܠܐ", "gez": "ጸላሎት", "akk": "ṣillu", "uga": "ẓl"},
    "أرض": {"proto": "*ʔarɬʼ", "gloss": "earth, land", "ar": "أرض", "he": "ארץ", "syc": "ܐܪܥܐ", "gez": "ምድር", "akk": "erṣetu", "uga": "ʾarṣ"},
    "شمس": {"proto": "*ʃamʃ", "gloss": "sun", "ar": "شمس", "he": "שׁמשׁ", "syc": "ܫܡܫܐ", "gez": "ሰምስ", "akk": "šamšu", "uga": "špš"},
    "بيت": {"proto": "*bayt", "gloss": "house", "ar": "بيت", "he": "בית", "syc": "ܒܝܬܐ", "gez": "ቤት", "akk": "bītu", "uga": "bt"},
    "كتب": {"proto": "*ktb", "gloss": "to write", "ar": "كتب", "he": "כתב", "syc": "ܟܬܒ", "gez": "ከተበ", "akk": "kitbu", "uga": "ktb"},
    "ملك": {"proto": "*mlk", "gloss": "king, rule", "ar": "ملك", "he": "מלך", "syc": "ܡܠܟܐ", "gez": "መለከ", "akk": "malku", "uga": "mlk"},
    "علم": {"proto": "*ʕlm", "gloss": "world, eternity, sign", "ar": "علم", "he": "עולם", "syc": "ܥܠܡܐ", "gez": "ዓለም", "akk": "elēmu", "uga": "ʿlm"},
    "سلام": {"proto": "*ʃlm", "gloss": "peace, wholeness", "ar": "سلم", "he": "שׁלם", "syc": "ܫܠܡܐ", "gez": "ሰላም", "akk": "šalāmu", "uga": "šlm"},
    "ماء": {"proto": "*may", "gloss": "water", "ar": "ماء", "he": "מים", "syc": "ܡܝܐ", "gez": "ማይ", "akk": "mū", "uga": "my"},
    "دم":  {"proto": "*dam", "gloss": "blood", "ar": "دم", "he": "דם", "syc": "ܕܡܐ", "gez": "ደም", "akk": "dāmu", "uga": "dm"},
    "يد":  {"proto": "*yad", "gloss": "hand", "ar": "يد", "he": "יד", "syc": "ܐܝܕܐ", "gez": "እድ", "akk": "idu", "uga": "yd"},
    "عين": {"proto": "*ʕayn", "gloss": "eye, spring", "ar": "عين", "he": "עין", "syc": "ܥܝܢܐ", "gez": "ዐይን", "akk": "īnu", "uga": "ʿn"},
    "أذن": {"proto": "*ʔuðn", "gloss": "ear", "ar": "أذن", "he": "אזן", "syc": "ܐܕܢܐ", "gez": "እዝን", "akk": "uznu", "uga": "ʾuḏn"},
    "رأس": {"proto": "*raʔʃ", "gloss": "head", "ar": "رأس", "he": "ראשׁ", "syc": "ܪܝܫܐ", "gez": "ርእስ", "akk": "rēšu", "uga": "rʾš"},
    "لسان": {"proto": "*liʃān", "gloss": "tongue", "ar": "لسن", "he": "לשׁון", "syc": "ܠܫܢܐ", "gez": "ልሳን", "akk": "lišānu", "uga": "lšn"},
    "سمع": {"proto": "*ʃmʕ", "gloss": "to hear", "ar": "سمع", "he": "שׁמע", "syc": "ܫܡܥ", "gez": "ሰምዐ", "akk": "šemû", "uga": "šmʿ"},
    "موت": {"proto": "*mwt", "gloss": "death", "ar": "موت", "he": "מות", "syc": "ܡܘܬܐ", "gez": "ሞት", "akk": "mūtu", "uga": "mt"},
    "قتل": {"proto": "*qtl", "gloss": "to kill", "ar": "قتل", "he": "קטל", "syc": "ܩܛܠ", "gez": "ቀተለ", "akk": "qatālu", "uga": "qtl"},
    "ثلاث": {"proto": "*θalāθ", "gloss": "three", "ar": "ثلث", "he": "שׁלושׁ", "syc": "ܬܠܬ", "gez": "ሠለስቱ", "akk": "šalāš", "uga": "ṯlṯ"},
    "ثمان": {"proto": "*θamān", "gloss": "eight", "ar": "ثمن", "he": "שׁמונה", "syc": "ܬܡܢܝܐ", "gez": "ሰማንቱ", "akk": "samāne", "uga": "ṯmn"},
    "ذبح": {"proto": "*ðbħ", "gloss": "to slaughter", "ar": "ذبح", "he": "זבח", "syc": "ܕܒܚ", "gez": "ዘብሐ", "akk": "zebû", "uga": "ḏbḥ"},
    "ذكر": {"proto": "*ðkr", "gloss": "to remember, male", "ar": "ذكر", "he": "זכר", "syc": "ܕܟܪ", "gez": "ዘከረ", "akk": "zakāru", "uga": "ḏkr"},
    "ضرب": {"proto": "*ɬʼrb", "gloss": "to strike", "ar": "ضرب", "he": "צרב", "syc": "ܥܪܒ", "gez": "ፀረበ", "akk": "ṣarābu", "uga": "ṣrb"},
    "فتح": {"proto": "*ptħ", "gloss": "to open", "ar": "فتح", "he": "פתח", "syc": "ܦܬܚ", "gez": "ፈትሐ", "akk": "petû", "uga": "ptḥ"},
    "شعر": {"proto": "*ɬʕr", "gloss": "hair, know", "ar": "شعر", "he": "שׂער", "syc": "ܣܥܪܐ", "gez": "ሠዕርት", "akk": "šārtu", "uga": "šʿr"},
    "نور": {"proto": "*nwr", "gloss": "light", "ar": "نور", "he": "נור", "syc": "ܢܘܪܐ", "gez": "ናር", "akk": "nūru", "uga": "nr"},
    "روح": {"proto": "*rwħ", "gloss": "wind, spirit", "ar": "روح", "he": "רוח", "syc": "ܪܘܚܐ", "gez": "ሮሕ", "akk": "rūḫu", "uga": "rḥ"},
    "نجم": {"proto": "*ngm", "gloss": "star", "ar": "نجم", "he": "נגה", "syc": "ܢܓܗܐ", "gez": "ነግህ", "akk": "nagû", "uga": "ngm"},
}

# Build reverse lookup: (lang, surface_token_or_ipa) -> set of Proto-Semitic phonemes
_SURFACE_TO_PS: Dict[Tuple[str, str], List[str]] = defaultdict(list)
for _ps, _reflexes in PROTO_SEMITIC_CORRESPONDENCES.items():
    for _lang, _surf in _reflexes.items():
        _SURFACE_TO_PS[(_lang, _surf)].append(_ps)

_PANPHON_FT: Optional[Any] = None
_PANPHON_TRIED = False


def _get_panphon_table() -> Optional[Any]:
    global _PANPHON_FT, _PANPHON_TRIED
    if _PANPHON_TRIED:
        return _PANPHON_FT
    _PANPHON_TRIED = True
    try:
        if importlib.util.find_spec("panphon") is not None:
            import panphon  # type: ignore[import-not-found]

            _PANPHON_FT = panphon.FeatureTable()
    except Exception:
        _PANPHON_FT = None
    return _PANPHON_FT


def _geez_char_to_ipa(ch: str) -> Optional[str]:
    cp = ord(ch)
    for lo, hi, ipa in _GEEZ_BASE_RANGES:
        if lo <= cp <= hi:
            return ipa
    return None


def tokenize_semitic_consonants(form: str, lang: str = "ar") -> List[str]:
    """Convert an attested Semitic word/root in native script or Latin transliteration into IPA consonants."""
    raw = str(form or "").strip()
    if not raw:
        return []
    lang_code = lang.lower().strip()

    if lang_code == "ar":
        cleaned = strip_tashkil(raw, strip_tatwil=True)
        tokens: List[str] = []
        for ch in cleaned:
            if ch in _ARABIC_TO_IPA:
                tokens.append(_ARABIC_TO_IPA[ch])
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        return tokens

    if lang_code == "he":
        # Preserve Shin dot (U+05C1) and Sin dot (U+05C2) before stripping other niqqud
        cleaned = _HEBREW_NIQQUD_RE.sub("", raw)
        tokens = []
        i = 0
        while i < len(cleaned):
            ch = cleaned[i]
            if ch == "ש" and i + 1 < len(cleaned) and cleaned[i + 1] in ("\u05C1", "\u05C2"):
                tokens.append("ʃ" if cleaned[i + 1] == "\u05C1" else "s")
                i += 2
                continue
            if ch in ("\u05C1", "\u05C2"):
                i += 1
                continue
            if ch in _HEBREW_TO_IPA:
                tokens.append(_HEBREW_TO_IPA[ch])
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
            i += 1
        return tokens

    if lang_code == "syc":
        cleaned = _SYRIAC_DIACRITIC_RE.sub("", raw)
        tokens = []
        for ch in cleaned:
            if ch in _SYRIAC_TO_IPA:
                tokens.append(_SYRIAC_TO_IPA[ch])
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        return tokens

    if lang_code == "gez":
        tokens = []
        for ch in raw:
            ipa = _geez_char_to_ipa(ch)
            if ipa is not None:
                tokens.append(ipa)
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        return tokens

    # Akkadian / Ugaritic / general transliteration (drop Latin vowels, keep Semitic consonants)
    tokens = []
    lower = raw.lower()
    i = 0
    digraphs = ("dʒ", "tˤ", "tʼ", "sˤ", "sʼ", "dˤ", "ðˤ", "ɬʼ")
    vowels = set("aeiouāēīōūâêîôûáéíóúàèìòù- .*_")
    while i < len(lower):
        if i + 2 <= len(lower) and lower[i : i + 2] in digraphs:
            tokens.append(_LATIN_SEMITIC_TO_IPA[lower[i : i + 2]])
            i += 2
            continue
        ch = lower[i]
        if ch in vowels:
            i += 1
            continue
        if ch in _LATIN_SEMITIC_TO_IPA:
            tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        elif ch in _ARABIC_TO_IPA:
            tokens.append(_ARABIC_TO_IPA[ch])
        i += 1
    return tokens


def _ipa_feature_vec(ipa: str) -> np.ndarray:
    if ipa in _IPA_FEATURES:
        return np.array(_IPA_FEATURES[ipa], dtype=np.float64)
    return np.array([0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def consonant_feature_distance(ipa_a: str, ipa_b: str) -> float:
    """Compute normalized articulatory feature distance in [0.0, 1.0] between two IPA consonants."""
    if ipa_a == ipa_b:
        return 0.0
    va = _ipa_feature_vec(ipa_a)
    vb = _ipa_feature_vec(ipa_b)
    det_dist = float(np.sum(_FEATURE_WEIGHTS * np.abs(va - vb)) / np.sum(_FEATURE_WEIGHTS))

    ft = _get_panphon_table()
    if ft is not None and ipa_a != "∅" and ipa_b != "∅":
        try:
            fa = ft.word_to_vector_list(ipa_a, numeric=True)
            fb = ft.word_to_vector_list(ipa_b, numeric=True)
            if fa and fb:
                pa = np.array(fa[0], dtype=np.float64)
                pb = np.array(fb[0], dtype=np.float64)
                pan_dist = float(np.mean(np.abs(pa - pb)) / 2.0)
                det_dist = 0.5 * det_dist + 0.5 * max(0.0, min(1.0, pan_dist))
        except Exception:
            pass
    return max(0.0, min(1.0, round(det_dist, 6)))


def _detect_ps_correspondence(lang_a: str, ipa_a: str, lang_b: str, ipa_b: str) -> Optional[str]:
    """Identify whether (lang_a: ipa_a) and (lang_b: ipa_b) share a Proto-Semitic antecedent."""
    # Convert IPA back to canonical reflex representation in each language to check PS table
    ps_a: set[str] = set()
    ps_b: set[str] = set()
    for ps, reflexes in PROTO_SEMITIC_CORRESPONDENCES.items():
        ra = reflexes.get(lang_a)
        rb = reflexes.get(lang_b)
        if ra:
            ipa_ra = tokenize_semitic_consonants(ra, lang_a)
            if ipa_a in ipa_ra or (ra == "∅" and ipa_a == "∅"):
                ps_a.add(ps)
        if rb:
            ipa_rb = tokenize_semitic_consonants(rb, lang_b)
            if ipa_b in ipa_rb or (rb == "∅" and ipa_b == "∅"):
                ps_b.add(ps)
    shared = sorted(ps_a & ps_b)
    if not shared:
        return None
    return shared[0]


def align_semitic_cognates(
    form_a: str,
    form_b: str,
    lang_a: str,
    lang_b: str,
    *,
    gap_penalty: float = 0.45,
) -> Dict[str, Any]:
    """Run Needleman-Wunsch weighted by articulatory feature distance + Proto-Semitic sound-law detection."""
    seq_a = tokenize_semitic_consonants(form_a, lang_a)
    seq_b = tokenize_semitic_consonants(form_b, lang_b)
    if not seq_a and not seq_b:
        return {
            "ipa_a": "",
            "ipa_b": "",
            "similarity": 1.0,
            "distance": 0.0,
            "aligned_pairs": [],
            "sound_laws": [],
        }
    if not seq_a or not seq_b:
        return {
            "ipa_a": ".".join(seq_a),
            "ipa_b": ".".join(seq_b),
            "similarity": 0.0,
            "distance": 1.0,
            "aligned_pairs": [],
            "sound_laws": [],
        }

    n, m = len(seq_a), len(seq_b)
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=diag, 1=up, 2=left
    for i in range(1, n + 1):
        dp[i, 0] = -i * gap_penalty
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = -j * gap_penalty
        bt[0, j] = 2

    weak_gutturals = {"ʔ", "h", "ħ", "ʕ", "ʁ", "w", "j"}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ca, cb = seq_a[i - 1], seq_b[j - 1]
            dist = consonant_feature_distance(ca, cb)
            ps_rule = _detect_ps_correspondence(lang_a, ca, lang_b, cb)
            # Regular Proto-Semitic sound correspondence receives full cognate alignment credit
            sub_score = (1.0 - 0.15 * dist) if ps_rule else (1.0 - 1.35 * dist)
            diag = dp[i - 1, j - 1] + sub_score
            gap_a = gap_penalty * (0.55 if ca in weak_gutturals else 1.0)
            gap_b = gap_penalty * (0.55 if cb in weak_gutturals else 1.0)
            up = dp[i - 1, j] - gap_a
            left = dp[i, j - 1] - gap_b
            best = max(diag, up, left)
            dp[i, j] = best
            if best == diag:
                bt[i, j] = 0
            elif best == up:
                bt[i, j] = 1
            else:
                bt[i, j] = 2

    aligned: List[Dict[str, Any]] = []
    sound_laws: List[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i, j]
        if i > 0 and j > 0 and move == 0:
            ca, cb = seq_a[i - 1], seq_b[j - 1]
            dist = consonant_feature_distance(ca, cb)
            ps_rule = _detect_ps_correspondence(lang_a, ca, lang_b, cb)
            if ps_rule and ca != cb:
                rule_label = f"PS {ps_rule}: {lang_a} /{ca}/ ↔ {lang_b} /{cb}/"
                if rule_label not in sound_laws:
                    sound_laws.append(rule_label)
            aligned.append({"a": ca, "b": cb, "feature_dist": dist, "ps_rule": ps_rule})
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            ca = seq_a[i - 1]
            ps_loss = _detect_ps_correspondence(lang_a, ca, lang_b, "∅")
            if ps_loss:
                rule_label = f"PS {ps_loss}: {lang_a} /{ca}/ ↔ {lang_b} ∅ (laryngeal/guttural loss)"
                if rule_label not in sound_laws:
                    sound_laws.append(rule_label)
            aligned.append({"a": ca, "b": "-", "feature_dist": gap_penalty, "ps_rule": ps_loss})
            i -= 1
        else:
            cb = seq_b[j - 1]
            ps_loss = _detect_ps_correspondence(lang_a, "∅", lang_b, cb)
            if ps_loss:
                rule_label = f"PS {ps_loss}: {lang_a} ∅ ↔ {lang_b} /{cb}/"
                if rule_label not in sound_laws:
                    sound_laws.append(rule_label)
            aligned.append({"a": "-", "b": cb, "feature_dist": gap_penalty, "ps_rule": ps_loss})
            j -= 1

    aligned.reverse()
    sound_laws.reverse()
    max_possible = float(max(n, m))
    raw_norm = dp[n, m] / max_possible if max_possible > 0 else 0.0
    similarity = max(0.0, min(1.0, round(float(raw_norm), 6)))
    distance = max(0.0, min(1.0, round(1.0 - similarity, 6)))
    return {
        "ipa_a": ".".join(seq_a),
        "ipa_b": ".".join(seq_b),
        "similarity": similarity,
        "distance": distance,
        "aligned_pairs": aligned,
        "sound_laws": sound_laws,
    }


def project_arabic_root_to_semitic(root: str, languages: Sequence[str]) -> Dict[str, Any]:
    """Lookup curated cognate lexicon or deterministically project Arabic root reflexes via Proto-Semitic."""
    norm_root = normalize_arabic_orthography(
        strip_tashkil(root, strip_tatwil=True),
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=False,
        normalize_alif_maqsura=True,
    )
    # Also check alif-normalized key in curated lexicon
    norm_key = normalize_arabic_orthography(
        norm_root,
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=True,
        normalize_ta_marbuta=False,
        normalize_alif_maqsura=True,
    )
    curated = CURATED_SEMITIC_LEXICON.get(norm_root) or CURATED_SEMITIC_LEXICON.get(norm_key)
    if curated:
        forms = {lang: curated.get(lang, "") for lang in languages if curated.get(lang)}
        if "ar" not in forms:
            forms["ar"] = curated.get("ar", norm_root)
        return {
            "root_id": norm_root,
            "arabic_root": curated.get("ar", norm_root),
            "proto_semitic": curated.get("proto", ""),
            "gloss": curated.get("gloss", ""),
            "source": "attested_lexicon",
            "forms": forms,
        }

    letters = _ARABIC_LETTER_RE.findall(norm_root)
    ps_chain = [_ARABIC_TO_PS.get(ch, f"*{ch}") for ch in letters]
    forms: Dict[str, str] = {}
    for lang in languages:
        projected_parts: List[str] = []
        for idx, ch in enumerate(letters):
            if lang == "ar":
                projected_parts.append(ch)
                continue
            ps = ps_chain[idx]
            reflex = PROTO_SEMITIC_CORRESPONDENCES.get(ps, {}).get(lang, "")
            if reflex and reflex != "∅":
                projected_parts.append(reflex)
        forms[lang] = "".join(projected_parts)
    return {
        "root_id": norm_root or root,
        "arabic_root": norm_root or root,
        "proto_semitic": "".join(p.lstrip("*") for p in ps_chain),
        "gloss": "",
        "source": "ps_projection",
        "forms": forms,
    }


_LANG_COL_ALIASES: Dict[str, str] = {
    "ar": "ar",
    "arabic": "ar",
    "arab": "ar",
    "he": "he",
    "heb": "he",
    "hebrew": "he",
    "syc": "syc",
    "syriac": "syc",
    "aramaic": "syc",
    "arc": "syc",
    "gez": "gez",
    "geez": "gez",
    "ge'ez": "gez",
    "ethiopic": "gez",
    "akk": "akk",
    "akkadian": "akk",
    "uga": "uga",
    "ugaritic": "uga",
}


def _normalize_cognate_row(raw: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    lower_map = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}
    forms: Dict[str, str] = {}
    for col, val in lower_map.items():
        if col in _LANG_COL_ALIASES and val is not None and str(val).strip():
            forms[_LANG_COL_ALIASES[col]] = str(val).strip()

    ar_root = str(
        forms.get("ar")
        or lower_map.get("root")
        or lower_map.get("arabic_root")
        or lower_map.get("ar_root")
        or ""
    ).strip()
    if ar_root and "ar" not in forms:
        forms["ar"] = ar_root

    if len(forms) < 2 and not ar_root:
        return None
    # Reject Shamela/OpenITI literary page records accidentally scanned as JSONL cognate table
    if ("page_id" in lower_map or "book_id" in lower_map) and ("text" in lower_map or "content" in lower_map) and len(forms) < 2:
        return None

    return {
        "root_id": str(lower_map.get("root_id") or ar_root or f"row_{idx}").strip(),
        "arabic_root": ar_root or str(lower_map.get("root_id") or f"row_{idx}").strip(),
        "proto_semitic": str(lower_map.get("proto_semitic") or lower_map.get("proto") or lower_map.get("ps") or "").strip(),
        "gloss": str(lower_map.get("gloss") or lower_map.get("meaning") or lower_map.get("definition") or "").strip(),
        "source": "drive_input_table",
        "forms": forms,
    }


def load_cognate_table(input_dir: Path) -> List[Dict[str, Any]]:
    """Load cognate rows from CSV/TSV (explicit sep='\\t' & quoted fields), Parquet, or JSONL in input_dir."""
    if not input_dir.exists():
        return []
    entries: List[Dict[str, Any]] = []
    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _COGNATE_TABLE_EXTS
        and p.name.lower() not in GLOBAL_FILENAME_BLACKLIST
        and p.name.lower() not in ANALYTIC_PARQUET_EXCLUSIONS
    )
    row_idx = 0
    for path in files:
        ext = path.suffix.lower()
        raw_rows: List[Dict[str, Any]] = []
        if ext in (".tsv", ".csv"):
            sep = "\t" if ext == ".tsv" else ","
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=sep, quotechar='"', doublequote=True)
                for r in reader:
                    if isinstance(r, dict):
                        raw_rows.append(r)
        elif ext == ".jsonl":
            with path.open("r", encoding="utf-8-sig") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            raw_rows.append(obj)
                    except json.JSONDecodeError:
                        continue
        elif ext == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]

                raw_rows.extend(pq.read_table(path).to_pylist())
            except Exception:
                try:
                    import polars as pl  # type: ignore[import-not-found]

                    raw_rows.extend(pl.read_parquet(path).to_dicts())
                except Exception:
                    raw_rows = []

        for r in raw_rows:
            row_idx += 1
            norm_row = _normalize_cognate_row(r, row_idx)
            if norm_row is not None:
                entries.append(norm_row)
    return entries


def run_cognate_alignment(
    cognate_entries: Sequence[Dict[str, Any]],
    languages: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Align every cognate entry across requested language pairs and summarize regular sound laws."""
    matrix_rows: List[Dict[str, Any]] = []
    entry_summaries: List[Dict[str, Any]] = []
    sound_law_counter: Counter[str] = Counter()
    pair_dists: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for entry in cognate_entries:
        forms = entry.get("forms") or {}
        avail_langs = [l for l in languages if forms.get(l)]
        entry_pairs: List[Dict[str, Any]] = []
        for i in range(len(avail_langs)):
            for j in range(i + 1, len(avail_langs)):
                la, lb = avail_langs[i], avail_langs[j]
                fa, fb = str(forms[la]), str(forms[lb])
                aln = align_semitic_cognates(fa, fb, la, lb)
                for rule in aln["sound_laws"]:
                    sound_law_counter[rule] += 1
                pair_dists[(la, lb)].append(aln["distance"])
                pair_dists[(lb, la)].append(aln["distance"])
                row = {
                    "root_id": entry["root_id"],
                    "arabic_root": entry["arabic_root"],
                    "proto_semitic": entry.get("proto_semitic", ""),
                    "gloss": entry.get("gloss", ""),
                    "source": entry.get("source", ""),
                    "lang_a": la,
                    "lang_b": lb,
                    "form_a": fa,
                    "form_b": fb,
                    "ipa_a": aln["ipa_a"],
                    "ipa_b": aln["ipa_b"],
                    "phonological_similarity": aln["similarity"],
                    "phonological_distance": aln["distance"],
                    "sound_laws_detected": "; ".join(aln["sound_laws"]),
                }
                matrix_rows.append(row)
                entry_pairs.append(
                    {
                        "pair": f"{la}-{lb}",
                        "similarity": aln["similarity"],
                        "distance": aln["distance"],
                        "sound_laws": aln["sound_laws"],
                    }
                )
        entry_summaries.append(
            {
                "root_id": entry["root_id"],
                "arabic_root": entry["arabic_root"],
                "proto_semitic": entry.get("proto_semitic", ""),
                "gloss": entry.get("gloss", ""),
                "source": entry.get("source", ""),
                "forms": {l: forms[l] for l in avail_langs},
                "mean_similarity": round(
                    float(np.mean([p["similarity"] for p in entry_pairs])), 6
                )
                if entry_pairs
                else 0.0,
                "pairs": entry_pairs,
            }
        )

    lang_dist_matrix: Dict[str, Dict[str, float]] = {}
    for la in languages:
        lang_dist_matrix[la] = {}
        for lb in languages:
            if la == lb:
                lang_dist_matrix[la][lb] = 0.0
            else:
                vals = pair_dists.get((la, lb))
                lang_dist_matrix[la][lb] = round(float(np.mean(vals)), 4) if vals else 0.5

    sims = [r["phonological_similarity"] for r in matrix_rows]
    summary = {
        "entries_count": len(cognate_entries),
        "pairs_count": len(matrix_rows),
        "mean_similarity": round(float(np.mean(sims)), 6) if sims else 0.0,
        "language_distance_matrix": lang_dist_matrix,
        "detected_sound_laws": [
            {"rule": rule, "count": cnt} for rule, cnt in sound_law_counter.most_common(40)
        ],
        "entries": entry_summaries,
    }
    return matrix_rows, summary


# ---------------------------------------------------------------------------
# Jalur B: Ibn Jinni's Ishtiqaaq Akbar (Permutations & Monte Carlo Cohesion)
# ---------------------------------------------------------------------------

def normalize_root_letters(root: str) -> str:
    """Extract normalized base Arabic letters for a root via runner/arabic_text.py."""
    stripped = strip_tashkil(str(root or ""), strip_tatwil=True)
    norm = normalize_arabic_orthography(
        stripped,
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=True,
        normalize_ta_marbuta=False,
        normalize_alif_maqsura=True,
    )
    return "".join(_ARABIC_LETTER_RE.findall(norm))


def generate_root_permutations(root: str) -> List[str]:
    """Generate all unique permutations of a 3-letter Arabic root (up to 6), keeping canonical root first."""
    letters = normalize_root_letters(root)
    if len(letters) != 3:
        return []
    seen: set[str] = {letters}
    perms: List[str] = [letters]
    for tup in itertools.permutations(letters, 3):
        cand = "".join(tup)
        if cand not in seen:
            seen.add(cand)
            perms.append(cand)
    return perms


def _build_permutation_regex(perm: str) -> re.Pattern[str]:
    """Build morphological Arabic word matcher for a 3-letter root permutation (strong, hollow, geminate)."""
    c1, c2, c3 = perm[0], perm[1], perm[2]
    variants: List[str] = []
    if c2 == c3:
        e1, e2 = re.escape(c1), re.escape(c2)
        variants.append(rf"{e1}[اوي]?{e2}(?:[اوي]?{e2})?")
    elif c2 in ("و", "ي", "ا"):
        e1, e3 = re.escape(c1), re.escape(c3)
        variants.append(rf"{e1}[ات]?[اوياي][اوي]?{e3}")
    elif c3 in ("و", "ي", "ا"):
        e1, e2 = re.escape(c1), re.escape(c2)
        variants.append(rf"{e1}[اويت]?{e2}[اوي]?[اوياي]?")
    else:
        e1, e2, e3 = re.escape(c1), re.escape(c2), re.escape(c3)
        variants.append(rf"{e1}[اويت]?{e2}[اوي]?{e3}")

    variants.append(re.escape(perm))
    prefix = r"(?:[وفبكل]?(?:ال)?|[وفبكل]?(?:است|مست|مت|نت|يت|تت|ات|ان|ت|ي|ن|ا|م|س)?)"
    suffix = r"(?:ون|ين|ان|ات|هم|هن|كم|كن|ها|نا|تم|تن|وا|[هةيكتنان])*"
    return re.compile(rf"^{prefix}(?:{'|'.join(variants)}){suffix}$")


def _extract_contexts_from_corpus(
    records: Sequence[Dict[str, Any]],
    target_roots: Sequence[str],
    max_contexts_per_perm: int = 35,
    max_background_contexts: int = 600,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, str]]]], Dict[str, int], Dict[str, List[str]]]:
    """Scan corpus records once to collect contexts per permutation and background stem groups."""
    root_perms: Dict[str, List[str]] = {}
    perm_regexes: Dict[str, re.Pattern[str]] = {}
    all_target_perms: set[str] = set()
    for root in target_roots:
        perms = generate_root_permutations(root)
        if perms:
            root_perms[root] = perms
            for p in perms:
                all_target_perms.add(p)
                if p not in perm_regexes:
                    perm_regexes[p] = _build_permutation_regex(p)

    perm_contexts: Dict[str, List[Dict[str, str]]] = {p: [] for p in all_target_perms}
    perm_total_counts: Dict[str, int] = {p: 0 for p in all_target_perms}
    background_groups: Dict[str, List[str]] = defaultdict(list)
    bg_total = 0

    for rec in records:
        raw_text = str(rec.get("text") or "").strip()
        if not raw_text:
            continue
        citation = str(rec.get("citation") or f"[{rec.get('book_title') or 'كتاب'}، ص {rec.get('page') or 1}]")
        for m in _ARABIC_WORD_RE.finditer(raw_text):
            raw_tok = m.group(0)
            norm_tok = normalize_for_lexical_matching(raw_tok)
            if len(norm_tok) < 2:
                continue
            lo = max(0, m.start() - 140)
            hi = min(len(raw_text), m.end() + 140)
            snippet = raw_text[lo:hi].strip()

            matched_any = False
            for p, rx in perm_regexes.items():
                if norm_tok == p or rx.match(norm_tok):
                    matched_any = True
                    perm_total_counts[p] += 1
                    if len(perm_contexts[p]) < max_contexts_per_perm:
                        perm_contexts[p].append(
                            {
                                "matched_token": raw_tok,
                                "citation": citation,
                                "snippet": snippet,
                            }
                        )

            if not matched_any and bg_total < max_background_contexts and len(norm_tok) >= 3:
                # Group background contexts by stripped 3-char stem signature for realistic null root clusters
                stem_key = norm_tok[:3]
                if len(background_groups[stem_key]) < 8:
                    background_groups[stem_key].append(snippet)
                    bg_total += 1

    grouped_by_root: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
    for root, perms in root_perms.items():
        grouped_by_root[root] = {p: perm_contexts[p] for p in perms}
    return grouped_by_root, perm_total_counts, background_groups


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.shape[0] == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _tfidf_fallback_embeddings(texts: List[str]) -> np.ndarray:
    """Deterministic TF-IDF L2-normalized embedding fallback for CPU smoke tests / offline CI."""
    if not texts:
        return np.zeros((0, 16), dtype=np.float32)
    norm_texts = [normalize_for_lexical_matching(t) or t for t in texts]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-not-found]

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=2048, norm="l2")
        mat = vec.fit_transform(norm_texts).toarray()
        return _l2_normalize_rows(mat)
    except Exception:
        # Pure-NumPy character trigram hashing fallback
        dim = 256
        mat = np.zeros((len(norm_texts), dim), dtype=np.float32)
        for row_i, txt in enumerate(norm_texts):
            compact = f" {txt} "
            if len(compact) < 3:
                mat[row_i, hash(compact) % dim] += 1.0
            else:
                for k in range(len(compact) - 2):
                    tri = compact[k : k + 3]
                    bucket = int.from_bytes(tri.encode("utf-8", errors="ignore")[:4].ljust(4, b"\x00"), "little") % dim
                    mat[row_i, bucket] += 1.0
        return _l2_normalize_rows(mat)


_BGE_EMBED_WORKER = r'''
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
os.environ["HF_HOME"] = cfg["hf_cache_dir"]
os.environ["SENTENCE_TRANSFORMERS_HOME"] = cfg["hf_cache_dir"]

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(cfg["model_name"], device=device)
if device == "cuda":
    try:
        model.half()
    except Exception:
        pass

texts = cfg["texts"]
vecs = None
for bs in (32, 16, 8, 4, 1):
    try:
        vecs = model.encode(
            texts,
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        break
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
            torch.cuda.empty_cache()
            continue
        raise
np.save(cfg["out_npy"], np.asarray(vecs, dtype=np.float32))
'''


def _has_cuda_device() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _embed_contexts(
    texts: List[str],
    model_name: str,
    hf_cache_dir: Path,
) -> Tuple[np.ndarray, str]:
    """Embed texts using GPU BAAI/bge-m3 in isolated uv venv, falling back to TF-IDF on CPU smoke runs."""
    if not texts:
        return np.zeros((0, 16), dtype=np.float32), "empty"
    if not _has_cuda_device():
        return _tfidf_fallback_embeddings(texts), "tfidf_cpu_fallback"

    constraints = resolve_constraints_path("lab_comparative_semitic.txt")
    py_bin = ensure_recipe_venv(
        "lab_comparative_semitic",
        packages=[
            "sentence-transformers",
            "transformers",
            "polars",
            "pyarrow",
            "scikit-learn",
            "scipy",
            "matplotlib",
            "arabic-reshaper",
            "python-bidi",
            "fpdf2",
            "uharfbuzz",
        ],
        constraints_path=constraints,
        system_site_packages=True,
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "bge_embed_worker.py"
        cfg_json = tdir / "cfg.json"
        out_npy = tdir / "vecs.npy"
        worker_py.write_text(_BGE_EMBED_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "texts": texts,
                    "model_name": model_name,
                    "hf_cache_dir": str(hf_cache_dir),
                    "out_npy": str(out_npy),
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
            raise RuntimeError(f"Meja H bge-m3 embed worker gagal (exit {res.returncode}):\n{tail}")
        return _l2_normalize_rows(np.load(out_npy)), f"bge_m3_gpu:{model_name}"


def mean_pairwise_cosine_similarity(centroids: np.ndarray) -> float:
    """Compute mean off-diagonal pairwise cosine similarity among L2-normalized cluster centroids."""
    mat = _l2_normalize_rows(centroids)
    m = mat.shape[0]
    if m < 2:
        return 0.0
    sim = mat @ mat.T
    iu = np.triu_indices(m, k=1)
    return float(np.mean(sim[iu]))


def run_monte_carlo_cohesion_test(
    cluster_centroids: np.ndarray,
    background_centroids: np.ndarray,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """Compare intra-cluster mean pairwise cosine cohesion against Monte Carlo random root clusters."""
    k = int(cluster_centroids.shape[0])
    if k < 2:
        return {
            "active_permutations": k,
            "cohesion_score": 0.0,
            "null_mean": 0.0,
            "null_std": 0.0,
            "z_score": 0.0,
            "cohens_d": 0.0,
            "p_value": 1.0,
            "significant_05": False,
            "significant_01": False,
            "null_samples": [],
        }

    obs_cohesion = mean_pairwise_cosine_similarity(cluster_centroids)
    bg = _l2_normalize_rows(background_centroids)
    if bg.shape[0] < k:
        # Insufficient distinct background stems: synthesize fallback pool from cluster + orthogonal jitter
        return {
            "active_permutations": k,
            "cohesion_score": round(obs_cohesion, 6),
            "null_mean": round(obs_cohesion, 6),
            "null_std": 0.0,
            "z_score": 0.0,
            "cohens_d": 0.0,
            "p_value": 1.0,
            "significant_05": False,
            "significant_01": False,
            "null_samples": [obs_cohesion],
        }

    rng = np.random.default_rng(seed)
    n_bg = bg.shape[0]
    sim_bg = bg @ bg.T
    null_scores = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        idx = rng.choice(n_bg, size=k, replace=False)
        sub = sim_bg[np.ix_(idx, idx)]
        iu = np.triu_indices(k, k=1)
        null_scores[b] = float(np.mean(sub[iu]))

    null_mean = float(np.mean(null_scores))
    null_std = float(np.std(null_scores, ddof=1)) if n_permutations > 1 else 0.0
    denom = max(null_std, 1e-9)
    z_score = (obs_cohesion - null_mean) / denom
    # Cohen's d = standardized difference between observed cluster cohesion and null mean
    cohens_d = (obs_cohesion - null_mean) / denom
    ge_count = int(np.sum(null_scores >= obs_cohesion))
    p_value = (1.0 + ge_count) / (1.0 + float(n_permutations))

    return {
        "active_permutations": k,
        "cohesion_score": round(obs_cohesion, 6),
        "null_mean": round(null_mean, 6),
        "null_std": round(null_std, 6),
        "z_score": round(z_score, 6),
        "cohens_d": round(cohens_d, 6),
        "p_value": round(p_value, 6),
        "significant_05": bool(p_value < 0.05),
        "significant_01": bool(p_value < 0.01),
        "null_samples": [round(float(x), 5) for x in null_scores[:500]],
    }


def _write_parquet(rows: List[Dict[str, Any]], fallback_row: Dict[str, Any], path: Path) -> bool:
    safe_rows = rows or [fallback_row]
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


def _render_semitic_chart(
    languages: Sequence[str],
    cognate_summary: Dict[str, Any],
    ishtiqaaq_roots: Sequence[Dict[str, Any]],
    output_dir: Path,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Render 2-panel RTL-safe preview_chart.png: (L) phonological distance heatmap, (R) Ishtiqaaq cohesion vs null."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except Exception:
        out_path = output_dir / "preview_chart.png"
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return out_path

    configure_matplotlib_arabic_font(cache_dir=cache_dir)
    fig, (ax_heat, ax_perm) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Left: Language-to-Language Phonological Distance Heatmap
    langs = list(languages) or ["ar", "he"]
    dist_map = cognate_summary.get("language_distance_matrix") or {}
    mat = np.zeros((len(langs), len(langs)), dtype=np.float32)
    for i, la in enumerate(langs):
        for j, lb in enumerate(langs):
            mat[i, j] = float((dist_map.get(la) or {}).get(lb, 0.0 if i == j else 0.5))

    im = ax_heat.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_heat.set_xticks(range(len(langs)))
    ax_heat.set_yticks(range(len(langs)))
    ax_heat.set_xticklabels([l.upper() for l in langs], fontsize=9)
    ax_heat.set_yticklabels([l.upper() for l in langs], fontsize=9)
    for i in range(len(langs)):
        for j in range(len(langs)):
            ax_heat.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="#111827")
    ax_heat.set_title(format_arabic_label("Semitic Phonological Distance Matrix"), fontsize=10)
    fig.colorbar(im, ax=ax_heat, label="Mean Feature Distance", fraction=0.046, pad=0.04)

    # Right: Ishtiqaaq Akbar Cohesion vs Monte Carlo Null Distribution
    valid_roots = [r for r in ishtiqaaq_roots if r.get("active_permutations", 0) >= 2 and r.get("null_samples")]
    if valid_roots:
        # Aggregate representative null distribution from first valid root + plot all observed roots
        null_vals = valid_roots[0]["null_samples"]
        ax_perm.hist(null_vals, bins=min(20, max(6, len(null_vals) // 10)), color="#94a3b8", alpha=0.75, edgecolor="white", label="Null Random Roots")
        colors = ["#dc2626", "#2563eb", "#059669", "#d97706", "#7c3aed"]
        for idx, r in enumerate(valid_roots[:6]):
            col = colors[idx % len(colors)]
            lbl = f"{format_arabic_label(r['root'])} (p={r['p_value']:.3f})"
            ax_perm.axvline(float(r["cohesion_score"]), color=col, linewidth=2.0, linestyle="--", label=lbl)
        ax_perm.set_xlabel("Mean Pairwise Cosine Cohesion")
        ax_perm.set_ylabel("Monte Carlo Count")
        ax_perm.set_title(format_arabic_label("Ishtiqaaq Akbar Cohesion vs Null"), fontsize=10)
        ax_perm.legend(fontsize=7.5, loc="upper left")
    elif ishtiqaaq_roots:
        roots_lbl = [format_arabic_label(r["root"]) for r in ishtiqaaq_roots[:10]]
        cohesions = [float(r.get("cohesion_score") or 0.0) for r in ishtiqaaq_roots[:10]]
        ax_perm.barh(roots_lbl[::-1], cohesions[::-1], color="#2563eb")
        ax_perm.set_xlabel("Cohesion Score")
        ax_perm.set_title(format_arabic_label("Ishtiqaaq Akbar Root Cohesion"), fontsize=10)
    else:
        ax_perm.text(0.5, 0.5, "Cognate Alignment Mode\n(Ishtiqaaq Akbar skipped)", ha="center", va="center")
        ax_perm.set_title("Ishtiqaaq Akbar Test", fontsize=10)

    fig.tight_layout()
    return save_preview_chart(fig, output_dir, filename="preview_chart.png", max_bytes=200_000)


def run(
    ctx: Any,
    *,
    embed_fn: Optional[Callable[[List[str], str, Path], np.ndarray]] = None,
) -> None:
    mode = str(ctx.params.get("mode") or DEFAULT_MODE).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"mode tidak valid: '{mode}'. Pilihan: {', '.join(VALID_MODES)}.")

    raw_roots = ctx.params.get("target_roots")
    target_roots: List[str] = []
    if raw_roots is not None:
        if not isinstance(raw_roots, list) or any(not isinstance(r, str) or not r.strip() for r in raw_roots):
            raise ValueError("target_roots harus berupa array string akar Arab non-kosong (1-50).")
        target_roots = [r.strip() for r in raw_roots][:50]

    raw_langs = ctx.params.get("languages")
    if raw_langs is not None:
        if not isinstance(raw_langs, list) or not raw_langs:
            raise ValueError("languages harus berupa array non-kosong.")
        languages = []
        for lang in raw_langs:
            lc = str(lang).strip().lower()
            if lc not in VALID_LANGUAGES:
                raise ValueError(f"Bahasa Semitik tidak valid: '{lc}'. Pilihan: {', '.join(VALID_LANGUAGES)}.")
            if lc not in languages:
                languages.append(lc)
    else:
        languages = list(DEFAULT_LANGUAGES)

    embedding_model = str(ctx.params.get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()
    n_permutations = max(
        100,
        min(
            5000,
            int(
                ctx.params.get("n_permutations")
                if ctx.params.get("n_permutations") is not None
                else DEFAULT_N_PERMUTATIONS
            ),
        ),
    )
    max_corpus_entries = max(
        100,
        min(
            50_000,
            int(
                ctx.params.get("max_corpus_entries")
                if ctx.params.get("max_corpus_entries") is not None
                else DEFAULT_MAX_CORPUS_ENTRIES
            ),
        ),
    )

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    input_dir = Path(ctx.input_dir)
    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    ctx.report_progress(8, "Memeriksa tabel kognat dan korpus Turats pada drive_input...")
    loaded_cognates = load_cognate_table(input_dir)
    if not target_roots and not loaded_cognates:
        raise ValueError(
            "Parameter target_roots (1-50 akar Arab) wajib diisi jika tidak ada tabel kognat CSV/TSV/Parquet/JSONL di drive_input."
        )
    if mode == "ishtiqaaq_akbar" and not target_roots:
        raise ValueError("Mode 'ishtiqaaq_akbar' memerlukan parameter target_roots (minimal 1 akar 3-huruf Arab).")

    # Jalur A: Cognate Alignment
    cognate_matrix_rows: List[Dict[str, Any]] = []
    cognate_summary: Dict[str, Any] = {
        "entries_count": 0,
        "pairs_count": 0,
        "mean_similarity": 0.0,
        "language_distance_matrix": {},
        "detected_sound_laws": [],
        "entries": [],
    }
    if mode in ("cognate_alignment", "both"):
        ctx.report_progress(22, "Jalur A: Menyelaraskan kognat Semitik & mendeteksi hukum korespondensi bunyi...")
        cognate_entries = list(loaded_cognates)
        existing_roots = {normalize_root_letters(e.get("arabic_root", "")) for e in cognate_entries}
        for root in target_roots:
            if normalize_root_letters(root) not in existing_roots:
                cognate_entries.append(project_arabic_root_to_semitic(root, languages))
        cognate_matrix_rows, cognate_summary = run_cognate_alignment(cognate_entries, languages)

    # Jalur B: Ishtiqaaq Akbar (Ibn Jinni)
    ishtiqaaq_rows: List[Dict[str, Any]] = []
    ishtiqaaq_roots_summary: List[Dict[str, Any]] = []
    corpus_records_loaded = 0
    embedding_backend = "not_run"

    if mode in ("ishtiqaaq_akbar", "both"):
        ctx.report_progress(42, "Jalur B: Memuat korpus leksikon/Turats untuk uji Ishtiqaaq Akbar...")
        corpus_records = load_corpus_records(input_dir, max_pages=max_corpus_entries, min_chars=10)
        corpus_records_loaded = len(corpus_records)

        if not corpus_records:
            if mode == "ishtiqaaq_akbar":
                raise FileNotFoundError(
                    "Tidak ada korpus teks (.jsonl/.parquet/.md/.txt/.ara1) ditemukan di drive_input untuk uji Ishtiqaaq Akbar."
                )
            embedding_backend = "skipped_no_corpus"
        elif not target_roots:
            embedding_backend = "skipped_no_target_roots"
        else:
            if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
                ctx.report_progress(50, "Menyinkronkan cache BAAI/bge-m3 (.tar.zst) dari Google Drive...")
                ctx.drive_io.sync_cache_bundle("lab_meja_a_hf", hf_cache_dir)

            ctx.report_progress(58, "Mengekstrak konteks permutasi akar (تقاليد الاشتقاق الأكبر)...")
            grouped_contexts, perm_counts, bg_groups = _extract_contexts_from_corpus(
                corpus_records, target_roots=target_roots
            )

            all_texts: List[str] = []
            perm_slices: Dict[Tuple[str, str], Tuple[int, int]] = {}
            for root in target_roots:
                for perm, ctx_list in grouped_contexts.get(root, {}).items():
                    s_idx = len(all_texts)
                    all_texts.extend(item["snippet"] for item in ctx_list)
                    perm_slices[(root, perm)] = (s_idx, len(all_texts))

            bg_slices: Dict[str, Tuple[int, int]] = {}
            for stem, snippets in bg_groups.items():
                s_idx = len(all_texts)
                all_texts.extend(snippets)
                bg_slices[stem] = (s_idx, len(all_texts))

            ctx.report_progress(70, f"Menghitung embedding konteks ({len(all_texts)} segmen)...")
            if embed_fn is not None:
                all_vecs = _l2_normalize_rows(embed_fn(all_texts, embedding_model, hf_cache_dir)) if all_texts else np.zeros((0, 16), dtype=np.float32)
                embedding_backend = "custom_embed_fn"
            else:
                all_vecs, embedding_backend = _embed_contexts(all_texts, embedding_model, hf_cache_dir)

            bg_centroid_list: List[np.ndarray] = []
            for s_idx, e_idx in bg_slices.values():
                if e_idx > s_idx:
                    c = all_vecs[s_idx:e_idx].mean(axis=0)
                    bg_centroid_list.append(c)
            bg_centroids = (
                _l2_normalize_rows(np.vstack(bg_centroid_list))
                if bg_centroid_list
                else np.zeros((0, all_vecs.shape[1] if all_vecs.ndim == 2 and all_vecs.size else 16), dtype=np.float32)
            )

            ctx.report_progress(82, f"Menjalankan uji permutasi Monte Carlo ({n_permutations} iterasi)...")
            for r_idx, root in enumerate(target_roots):
                perms = generate_root_permutations(root)
                if not perms:
                    ishtiqaaq_roots_summary.append(
                        {
                            "root": root,
                            "status": "skipped_non_triliteral",
                            "permutations_generated": 0,
                            "active_permutations": 0,
                            "cohesion_score": 0.0,
                            "z_score": 0.0,
                            "cohens_d": 0.0,
                            "p_value": 1.0,
                            "significant_05": False,
                            "permutations": [],
                        }
                    )
                    continue

                active_centroids: List[np.ndarray] = []
                perm_details: List[Dict[str, Any]] = []
                for perm in perms:
                    s_idx, e_idx = perm_slices.get((root, perm), (0, 0))
                    ctx_items = grouped_contexts.get(root, {}).get(perm, [])
                    occ_count = int(perm_counts.get(perm, 0))
                    rep_cit = ctx_items[0]["citation"] if ctx_items else ""
                    rep_snip = ctx_items[0]["snippet"][:220] if ctx_items else ""
                    if e_idx > s_idx:
                        centroid = all_vecs[s_idx:e_idx].mean(axis=0)
                        active_centroids.append(centroid)
                    perm_details.append(
                        {
                            "permutation": perm,
                            "occurrence_count": occ_count,
                            "contexts_embedded": e_idx - s_idx,
                            "representative_citation": rep_cit,
                            "representative_snippet": rep_snip,
                        }
                    )

                centroid_mat = (
                    _l2_normalize_rows(np.vstack(active_centroids))
                    if active_centroids
                    else np.zeros((0, bg_centroids.shape[1] if bg_centroids.size else 16), dtype=np.float32)
                )
                mc = run_monte_carlo_cohesion_test(
                    centroid_mat,
                    bg_centroids,
                    n_permutations=n_permutations,
                    seed=20261213 + r_idx,
                )

                for pd_item in perm_details:
                    ishtiqaaq_rows.append(
                        {
                            "root": root,
                            "permutation": pd_item["permutation"],
                            "occurrence_count": pd_item["occurrence_count"],
                            "cohesion_score": mc["cohesion_score"],
                            "null_mean": mc["null_mean"],
                            "null_std": mc["null_std"],
                            "z_score": mc["z_score"],
                            "cohens_d": mc["cohens_d"],
                            "p_value": mc["p_value"],
                            "significant_05": mc["significant_05"],
                            "representative_citation": pd_item["representative_citation"],
                            "representative_snippet": pd_item["representative_snippet"],
                        }
                    )

                best_cit = next((p["representative_citation"] for p in perm_details if p["representative_citation"]), "")
                ishtiqaaq_roots_summary.append(
                    {
                        "root": root,
                        "status": "evaluated",
                        "permutations_generated": len(perms),
                        "active_permutations": mc["active_permutations"],
                        "cohesion_score": mc["cohesion_score"],
                        "null_mean": mc["null_mean"],
                        "null_std": mc["null_std"],
                        "z_score": mc["z_score"],
                        "cohens_d": mc["cohens_d"],
                        "p_value": mc["p_value"],
                        "significant_05": mc["significant_05"],
                        "significant_01": mc["significant_01"],
                        "representative_citation": best_cit,
                        "null_samples": mc["null_samples"],
                        "permutations": perm_details,
                    }
                )

            if (
                embedding_backend.startswith("bge_m3_gpu:")
                and getattr(ctx, "cache_hf_to_drive", False)
                and getattr(ctx, "drive_io", None)
                and hf_cache_dir.exists()
                and any(hf_cache_dir.rglob("*"))
            ):
                ctx.drive_io.upload_cache_bundle_atomic("lab_meja_a_hf", hf_cache_dir)

    # Write outputs to /tmp/job_output/
    cognate_fallback = {
        "root_id": "",
        "arabic_root": "",
        "proto_semitic": "",
        "gloss": "",
        "source": "none",
        "lang_a": "",
        "lang_b": "",
        "form_a": "",
        "form_b": "",
        "ipa_a": "",
        "ipa_b": "",
        "phonological_similarity": 0.0,
        "phonological_distance": 0.0,
        "sound_laws_detected": "",
    }
    ishtiqaaq_fallback = {
        "root": "",
        "permutation": "",
        "occurrence_count": 0,
        "cohesion_score": 0.0,
        "null_mean": 0.0,
        "null_std": 0.0,
        "z_score": 0.0,
        "cohens_d": 0.0,
        "p_value": 1.0,
        "significant_05": False,
        "representative_citation": "",
        "representative_snippet": "",
    }
    cognate_pq_ok = _write_parquet(cognate_matrix_rows, cognate_fallback, out_dir / "cognate_matrix.parquet")
    ishtiqaaq_pq_ok = _write_parquet(ishtiqaaq_rows, ishtiqaaq_fallback, out_dir / "ishtiqaaq_stats.parquet")

    # Strip large null_samples array from persisted JSON summary if desired, keeping compact stats
    json_roots = [
        {k: v for k, v in r.items() if k != "null_samples"}
        for r in ishtiqaaq_roots_summary
    ]
    analysis_payload = {
        "recipe": "lab_comparative_semitic",
        "mode": mode,
        "languages": languages,
        "target_roots": target_roots,
        "embedding_model": embedding_model,
        "embedding_backend": embedding_backend,
        "n_permutations": n_permutations,
        "max_corpus_entries": max_corpus_entries,
        "corpus_records_loaded": corpus_records_loaded,
        "parquet_native": {"cognate_matrix": cognate_pq_ok, "ishtiqaaq_stats": ishtiqaaq_pq_ok},
        "cognate_alignment": cognate_summary,
        "ishtiqaaq_akbar": {
            "roots_tested": len(json_roots),
            "significant_roots_p05": sum(1 for r in json_roots if r.get("significant_05")),
            "roots": json_roots,
        },
    }
    (out_dir / "semitic_analysis.json").write_text(
        json.dumps(analysis_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ctx.report_progress(90, "Merender preview_chart.png, report.pdf, dan SUMMARY_FOR_GEMINI.md...")
    chart_path = _render_semitic_chart(
        languages=languages,
        cognate_summary=cognate_summary,
        ishtiqaaq_roots=ishtiqaaq_roots_summary,
        output_dir=out_dir,
        cache_dir=Path(ctx.cache_dir),
    )

    highlights: List[str] = [
        f"Mode `{mode}` across languages `{', '.join(languages)}` (cognate entries={cognate_summary['entries_count']}, corpus records={corpus_records_loaded}, backend=`{embedding_backend}`).",
    ]
    top_laws = cognate_summary.get("detected_sound_laws") or []
    if top_laws:
        highlights.append(
            "Top Proto-Semitic sound laws: "
            + "; ".join(f"{item['rule']} (×{item['count']})" for item in top_laws[:5])
        )

    pval_table_lines: List[str] = []
    if json_roots:
        pval_table_lines.append("| Root | Active Perms | Cohesion | Z-score | Cohen's d | p-value | Sig (p<0.05) | Citation |")
        pval_table_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for r in json_roots:
            sig = "YES" if r.get("significant_05") else "no"
            cit = r.get("representative_citation") or "-"
            pval_table_lines.append(
                f"| `{r['root']}` | {r['active_permutations']} | {r['cohesion_score']:.4f} | "
                f"{r['z_score']:.3f} | {r['cohens_d']:.3f} | {r['p_value']:.4f} | {sig} | {cit} |"
            )
            highlights.append(
                f"Ishtiqāq Akbar `{r['root']}`: active_perms={r['active_permutations']}, cohesion={r['cohesion_score']:.4f}, z={r['z_score']:.3f}, p={r['p_value']:.4f} ({sig})."
            )

    pdf_sections: List[Tuple[str, str]] = [
        ("Comparative Semitic Summary", "\n".join(highlights)),
        (
            "Proto-Semitic Sound Correspondences",
            "\n".join(f"- {item['rule']} (count={item['count']})" for item in top_laws[:15])
            or "No cross-language consonant shifts detected.",
        ),
        (
            "Ishtiqaaq Akbar Permutation Statistics (Ibn Jinni)",
            "\n".join(pval_table_lines) or f"Ishtiqaaq Akbar status: {embedding_backend}",
        ),
    ]
    render_report_pdf(
        out_dir,
        title="Meja H — Comparative Semitic Philology & Ishtiqaaq Akbar",
        sections=pdf_sections,
        image_paths=[chart_path] if chart_path else None,
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
    )

    notes = [f"Ishtiqaaq Akbar backend: `{embedding_backend}`."]
    if top_laws:
        notes.append(f"Detected {len(top_laws)} distinct Proto-Semitic sound correspondence patterns.")
    summary_path = write_summary_markdown(
        out_dir,
        title="Meja H — Filologi Semitik Komparatif & Uji Statistik Ishtiqāq Akbar",
        metadata={
            "mode": mode,
            "languages": languages,
            "target_roots": target_roots,
            "embedding_model": embedding_model,
            "embedding_backend": embedding_backend,
            "n_permutations": n_permutations,
            "max_corpus_entries": max_corpus_entries,
            "cognate_entries": cognate_summary["entries_count"],
            "cognate_pairs": cognate_summary["pairs_count"],
            "mean_phonological_similarity": cognate_summary["mean_similarity"],
            "corpus_records_loaded": corpus_records_loaded,
        },
        highlights=highlights,
        notes=notes,
    )
    if pval_table_lines:
        cur_md = summary_path.read_text(encoding="utf-8")
        table_block = "\n## Ishtiqāq Akbar Statistical Table (Ibn Jinnī)\n\n" + "\n".join(pval_table_lines) + "\n"
        capped = truncate_utf8_bytes(cur_md + table_block, MAX_SUMMARY_BYTES, "\n\n... (truncated to 64 KB cap)\n")
        summary_path.write_bytes(capped.encode("utf-8"))
    ctx.report_progress(96, "Meja H (lab_comparative_semitic) selesai.")
