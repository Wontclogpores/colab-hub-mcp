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
import time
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
try:
    from drive_io import hf_model_bundle_name
except ImportError:
    from runner.drive_io import hf_model_bundle_name
from reporting import (
    MAX_SUMMARY_BYTES,
    find_arabic_font,
    render_report_pdf,
    truncate_utf8_bytes,
    write_summary_markdown,
)
try:
    import plot_utils as _arabic_plot_utils  # type: ignore
except ImportError:
    from runner import plot_utils as _arabic_plot_utils  # type: ignore
from uv_env import ensure_recipe_venv, resolve_constraints_path

RECIPE_META = {
    "name": "lab_comparative_semitic",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

VALID_MODES = ("cognate_alignment", "ishtiqaaq_akbar", "both")
DEFAULT_MODE = "both"
VALID_LANGUAGES = ("ar", "he", "syc", "gez", "akk", "uga")
DEFAULT_LANGUAGES = ["ar", "he", "syc", "gez", "akk"]
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_EMBEDDING_DIM = 1024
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

VALID_COGNATE_STATUSES: Tuple[str, ...] = ("inherited", "loanword", "unattested")

# Curated Comparative Semitic Cognate Lexicon (standard attested cognates across 6 languages)
CURATED_SEMITIC_LEXICON: Dict[str, Dict[str, Any]] = {
    "قول": {
        "proto": "*qwl",
        "gloss": "to speak, voice",
        "ar": "قول", "he": "קול", "syc": "ܩܠܐ", "gez": "ቃል", "akk": "qālu", "uga": "ql",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "قلب": {
        "proto": "*qlb",
        "gloss": "to turn, invert; heart (Arabic semantic innovation)",
        "ar": "قلب", "he": None, "syc": None, "gez": None, "akk": None, "uga": None,
        "cognate_status": {"ar": "inherited", "he": "unattested", "syc": "unattested", "gez": "unattested", "akk": "unattested", "uga": "unattested"},
    },
    "كرم": {
        "proto": "*karm",
        "gloss": "vineyard; noble, generous (Arabic semantic extension)",
        "ar": "كرم", "he": "כרם", "syc": "ܟܪܡܐ", "gez": None, "akk": None, "uga": "krm",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "unattested", "akk": "unattested", "uga": "inherited"},
    },
    "نطق": {
        "proto": "*nṭq",
        "gloss": "to speak, articulate (Arabic semantic innovation)",
        "ar": "نطق", "he": None, "syc": None, "gez": None, "akk": None, "uga": None,
        "cognate_status": {"ar": "inherited", "he": "unattested", "syc": "unattested", "gez": "unattested", "akk": "unattested", "uga": "unattested"},
    },
    "لبب": {
        "proto": "*libb",
        "gloss": "heart, core",
        "ar": "لبب", "he": "לבב", "syc": "ܠܒܐ", "gez": "ልብ", "akk": "libbu", "uga": "lb",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "رئة": {
        "proto": "*rʔy",
        "gloss": "lung, breath",
        "ar": "رئة", "he": "ראה", "syc": "ܪܐܬܐ", "gez": "ርእየ", "akk": "irtu", "uga": "rʾt",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ودد": {
        "proto": "*wdd",
        "gloss": "love, affection",
        "ar": "ودد", "he": "ידד", "syc": "ܘܕܕ", "gez": "ወደደ", "akk": "dadū", "uga": "wdd",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ثور": {
        "proto": "*θawr",
        "gloss": "bull, ox",
        "ar": "ثور", "he": "שׁור", "syc": "ܬܘܪܐ", "gez": "ሰውር", "akk": "šūru", "uga": "ṯr",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ذهب": {
        "proto": "*ðahab",
        "gloss": "gold",
        "ar": "ذهب", "he": "זהב", "syc": "ܕܗܒܐ", "gez": "ዘሀብ", "akk": None, "uga": "ḏhb",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "unattested", "uga": "inherited"},
    },
    "ظل": {
        "proto": "*θʼill",
        "gloss": "shadow, shade",
        "ar": "ظل", "he": "צל", "syc": "ܛܠܠܐ", "gez": "ጸላሎት", "akk": "ṣillu", "uga": "ẓl",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "أرض": {
        "proto": "*ʔarɬʼ",
        "gloss": "earth, land",
        "ar": "أرض", "he": "ארץ", "syc": "ܐܪܥܐ", "gez": None, "akk": "erṣetu", "uga": "ʾarṣ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "unattested", "akk": "inherited", "uga": "inherited"},
    },
    "شمس": {
        "proto": "*ʃamʃ",
        "gloss": "sun",
        "ar": "شمس", "he": "שׁמשׁ", "syc": "ܫܡܫܐ", "gez": "ሰምስ", "akk": "šamšu", "uga": "špš",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "loanword", "akk": "inherited", "uga": "inherited"},
    },
    "بيت": {
        "proto": "*bayt",
        "gloss": "house",
        "ar": "بيت", "he": "בית", "syc": "ܒܝܬܐ", "gez": "ቤት", "akk": "bītu", "uga": "bt",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "كتب": {
        "proto": "*ktb",
        "gloss": "to write",
        "ar": "كتب", "he": "כתב", "syc": "ܟܬܒ", "gez": "ከተበ", "akk": None, "uga": "ktb",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "loanword", "akk": "unattested", "uga": "inherited"},
    },
    "ملك": {
        "proto": "*mlk",
        "gloss": "king, rule",
        "ar": "ملك", "he": "מלך", "syc": "ܡܠܟܐ", "gez": "መለከ", "akk": "malku", "uga": "mlk",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "علم": {
        "proto": "*ʕlm",
        "gloss": "world, eternity, sign",
        "ar": "علم", "he": "עולם", "syc": "ܥܠܡܐ", "gez": "ዓለም", "akk": None, "uga": "ʿlm",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "loanword", "akk": "unattested", "uga": "inherited"},
    },
    "غرب": {
        "proto": "*ɣrb",
        "gloss": "evening, west, to set",
        "ar": "غرب", "he": "ערב", "syc": "ܥܪܒܐ", "gez": "ዐረበ", "akk": "erēbu", "uga": "ġrb",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "سلام": {
        "proto": "*ʃlm",
        "gloss": "peace, wholeness",
        "ar": "سلم", "he": "שׁלם", "syc": "ܫܠܡܐ", "gez": "ሰላም", "akk": "šalāmu", "uga": "šlm",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ماء": {
        "proto": "*may",
        "gloss": "water",
        "ar": "ماء", "he": "מים", "syc": "ܡܝܐ", "gez": "ማይ", "akk": "mū", "uga": "my",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "دم": {
        "proto": "*dam",
        "gloss": "blood",
        "ar": "دم", "he": "דם", "syc": "ܕܡܐ", "gez": "ደም", "akk": "dāmu", "uga": "dm",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "يد": {
        "proto": "*yad",
        "gloss": "hand",
        "ar": "يد", "he": "יד", "syc": "ܐܝܕܐ", "gez": "እድ", "akk": "idu", "uga": "yd",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "عين": {
        "proto": "*ʕayn",
        "gloss": "eye, spring",
        "ar": "عين", "he": "עין", "syc": "ܥܝܢܐ", "gez": "ዐይን", "akk": "īnu", "uga": "ʿn",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "أذن": {
        "proto": "*ʔuðn",
        "gloss": "ear",
        "ar": "أذن", "he": "אזן", "syc": "ܐܕܢܐ", "gez": "እዝን", "akk": "uznu", "uga": "ʾuḏn",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "رأس": {
        "proto": "*raʔʃ",
        "gloss": "head",
        "ar": "رأس", "he": "ראשׁ", "syc": "ܪܝܫܐ", "gez": "ርእስ", "akk": "rēšu", "uga": "rʾš",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "لسان": {
        "proto": "*liʃān",
        "gloss": "tongue",
        "ar": "لسن", "he": "לשׁון", "syc": "ܠܫܢܐ", "gez": "ልሳን", "akk": "lišānu", "uga": "lšn",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "سمع": {
        "proto": "*ʃmʕ",
        "gloss": "to hear",
        "ar": "سمع", "he": "שׁמע", "syc": "ܫܡܥ", "gez": "ሰምዐ", "akk": "šemû", "uga": "šmʿ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "موت": {
        "proto": "*mwt",
        "gloss": "death",
        "ar": "موت", "he": "מות", "syc": "ܡܘܬܐ", "gez": "ሞት", "akk": "mūtu", "uga": "mt",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "قتل": {
        "proto": "*qtl",
        "gloss": "to kill",
        "ar": "قتل", "he": "קטל", "syc": "ܩܛܠ", "gez": "ቀተለ", "akk": "qatālu", "uga": "qtl",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ثلاث": {
        "proto": "*θalāθ",
        "gloss": "three",
        "ar": "ثلث", "he": "שׁלושׁ", "syc": "ܬܠܬ", "gez": "ሠለስቱ", "akk": "šalāš", "uga": "ṯlṯ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ثمان": {
        "proto": "*θamān",
        "gloss": "eight",
        "ar": "ثمن", "he": "שׁמונה", "syc": "ܬܡܢܝܐ", "gez": "ሰማንቱ", "akk": "samāne", "uga": "ṯmn",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ذبح": {
        "proto": "*ðbħ",
        "gloss": "to slaughter",
        "ar": "ذبح", "he": "זבח", "syc": "ܕܒܚ", "gez": "ዘብሐ", "akk": "zebû", "uga": "ḏbḥ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ذكر": {
        "proto": "*ðkr",
        "gloss": "to remember, male",
        "ar": "ذكر", "he": "זכר", "syc": "ܕܟܪ", "gez": "ዘከረ", "akk": "zakāru", "uga": "ḏkr",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "ضرب": {
        "proto": "*ɬʼrb",
        "gloss": "to strike",
        "ar": "ضرب", "he": "צרב", "syc": "ܥܪܒ", "gez": "ፀረበ", "akk": "ṣarābu", "uga": "ṣrb",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "فتح": {
        "proto": "*ptħ",
        "gloss": "to open",
        "ar": "فتح", "he": "פתח", "syc": "ܦܬܚ", "gez": "ፈትሐ", "akk": "petû", "uga": "ptḥ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "شعر": {
        "proto": "*ɬʕr",
        "gloss": "hair, know",
        "ar": "شعر", "he": "שׂער", "syc": "ܣܥܪܐ", "gez": "ሠዕርት", "akk": "šārtu", "uga": "šʿr",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "نور": {
        "proto": "*nwr",
        "gloss": "light",
        "ar": "نور", "he": "נור", "syc": "ܢܘܪܐ", "gez": "ናር", "akk": "nūru", "uga": "nr",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "روح": {
        "proto": "*rwħ",
        "gloss": "wind, spirit",
        "ar": "روح", "he": "רוח", "syc": "ܪܘܚܐ", "gez": "ሮሕ", "akk": "rūḫu", "uga": "rḥ",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
    "نجم": {
        "proto": "*ngm",
        "gloss": "star",
        "ar": "نجم", "he": "נגה", "syc": "ܢܓܗܐ", "gez": "ነግህ", "akk": "nagû", "uga": "ngm",
        "cognate_status": {"ar": "inherited", "he": "inherited", "syc": "inherited", "gez": "inherited", "akk": "inherited", "uga": "inherited"},
    },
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


def tokenize_semitic_consonants(
    form: str,
    lang: str = "ar",
    *,
    strip_affixes: bool = True,
) -> List[str]:
    """Convert an attested Semitic word/root in native script or Latin transliteration into IPA consonants.

    When `strip_affixes=True` (default), extracts the pure consonantal root skeleton
    by stripping nominal/emphatic state suffixes (-ā/-tā/-u/-tu/-ot) and internal
    matres lectionis before articulatory feature distance computation.
    """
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
        if strip_affixes and len(tokens) >= 3:
            if cleaned.endswith("ة") and tokens[-1] == "t":
                tokens = tokens[:-1]
            # Strip internal long-vowel matres lectionis (ا / و / ي) on >3 consonant nominal citations
            if len(tokens) > 3:
                core = [tokens[0]] + [t for t in tokens[1:] if t not in ("ʔ", "w", "j")]
                if len(core) == 3:
                    tokens = core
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
        if strip_affixes and len(tokens) >= 3:
            if cleaned == "מים":
                return ["m", "j"]
            if len(tokens) >= 4 and (cleaned.endswith("ים") or cleaned.endswith("ות")):
                tokens = tokens[:-2]
            if len(tokens) > 3 and cleaned.endswith("ה") and tokens[-1] == "h":
                tokens = tokens[:-1]
            if len(tokens) > 3:
                # Strip internal matres lectionis (ו / י), preserving initial radical
                stripped_matres = [tokens[0]]
                for tok in tokens[1:]:
                    if tok in ("w", "j") and len(stripped_matres) + (len(tokens) - len(stripped_matres)) > 3:
                        continue
                    stripped_matres.append(tok)
                if len(stripped_matres) >= 3:
                    tokens = stripped_matres[:3] if len(stripped_matres) > 3 and all(t in ("w", "j") for t in stripped_matres[3:]) else stripped_matres
        return tokens

    if lang_code == "syc":
        cleaned = _SYRIAC_DIACRITIC_RE.sub("", raw)
        tokens = []
        for ch in cleaned:
            if ch in _SYRIAC_TO_IPA:
                tokens.append(_SYRIAC_TO_IPA[ch])
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        if strip_affixes and len(tokens) >= 3:
            # Strip Syriac emphatic feminine suffix -tā (ܬܐ) or emphatic state -ā (ܐ)
            if cleaned.endswith("ܬܐ") and len(tokens) >= 4:
                tokens = tokens[:-2]
            elif cleaned.endswith("ܐ") and tokens[-1] == "ʔ" and len(tokens) >= 3:
                tokens = tokens[:-1]
            if len(tokens) > 3:
                core = [tokens[0]] + [t for t in tokens[1:] if t not in ("w", "j")]
                if len(core) >= 3:
                    tokens = core
        return tokens

    if lang_code == "gez":
        tokens = []
        for ch in raw:
            ipa = _geez_char_to_ipa(ch)
            if ipa is not None:
                tokens.append(ipa)
            elif ch in _LATIN_SEMITIC_TO_IPA:
                tokens.append(_LATIN_SEMITIC_TO_IPA[ch])
        if strip_affixes and len(tokens) > 3 and tokens[-1] == "t":
            tokens = tokens[:-1]
        return tokens

    # Akkadian / Ugaritic / general transliteration (drop Latin vowels, keep Semitic consonants)
    tokens = []
    lower = raw.lower()
    if strip_affixes and lang_code == "akk":
        # Strip mimation (-um/-am/-im) and feminine nominal suffix (-etu/-atu/-itu/-tu) when >= 2 stem consonants precede
        no_m = re.sub(r"([aeiouāēīōū])m$", r"\1", lower)
        fem_m = re.match(r"^(.*?)(?:[aei]?tu|t[aeiu]?)$", no_m)
        if fem_m:
            stem_part = fem_m.group(1)
            stem_cons = [c for c in stem_part if c not in set("aeiouāēīōūâêîôûáéíóúàèìòù- .*_")]
            if len(stem_cons) >= 2:
                lower = stem_part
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


def extract_consonantal_root_skeleton(form: str, lang: str = "ar") -> List[str]:
    """Extract the pure consonantal root skeleton (stripping matres lectionis & -ā/-u/-tu affixes)."""
    return tokenize_semitic_consonants(form, lang, strip_affixes=True)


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


_PS_REFLEX_IPA: Dict[Tuple[str, str], List[str]] = {}
for _ps, _reflexes in PROTO_SEMITIC_CORRESPONDENCES.items():
    for _lang, _surf in _reflexes.items():
        if _surf == "∅":
            _PS_REFLEX_IPA[(_ps, _lang)] = ["∅"]
        else:
            _PS_REFLEX_IPA[(_ps, _lang)] = tokenize_semitic_consonants(_surf, _lang, strip_affixes=False)

_PS_PRIORITY_ORDER: Tuple[str, ...] = (
    "*ʕ", "*ɣ", "*ħ", "*x", "*s", "*ʃ", "*ɬ", "*z", "*ð",
    "*tsʼ", "*θʼ", "*ɬʼ", "*t", "*θ", "*d", "*b", "*p", "*m",
    "*w", "*n", "*l", "*r", "*j", "*k", "*g", "*q", "*tʼ", "*ʔ", "*h",
)
_PS_PRIORITY_RANK: Dict[str, int] = {ps: idx for idx, ps in enumerate(_PS_PRIORITY_ORDER)}


def _detect_ps_correspondence(
    lang_a: str,
    ipa_a: str,
    lang_b: str,
    ipa_b: str,
    *,
    anchor_ar_ipa: Optional[Sequence[str]] = None,
    pos_idx: Optional[int] = None,
) -> Optional[str]:
    """Identify shared Proto-Semitic antecedent, disambiguating mergers (e.g. *ʕ vs *ɣ) via Arabic anchor."""
    ps_a = {ps for ps in PROTO_SEMITIC_CORRESPONDENCES if ipa_a in _PS_REFLEX_IPA.get((ps, lang_a), ())}
    ps_b = {ps for ps in PROTO_SEMITIC_CORRESPONDENCES if ipa_b in _PS_REFLEX_IPA.get((ps, lang_b), ())}
    shared = ps_a & ps_b
    if not shared:
        return None
    if len(shared) == 1:
        return next(iter(shared))

    if anchor_ar_ipa:
        if pos_idx is not None and 0 <= pos_idx < len(anchor_ar_ipa):
            ar_tok = anchor_ar_ipa[pos_idx]
            ar_ps = {ps for ps in shared if ar_tok in _PS_REFLEX_IPA.get((ps, "ar"), ())}
            if len(ar_ps) == 1:
                return next(iter(ar_ps))
            if ar_ps:
                shared = ar_ps
        all_ar_ps = {
            ps
            for ps in shared
            if any(ar_tok in _PS_REFLEX_IPA.get((ps, "ar"), ()) for ar_tok in anchor_ar_ipa)
        }
        if len(all_ar_ps) == 1:
            return next(iter(all_ar_ps))
        if all_ar_ps:
            shared = all_ar_ps

    return min(shared, key=lambda ps: (_PS_PRIORITY_RANK.get(ps, 999), ps))


def align_semitic_cognates(
    form_a: str,
    form_b: str,
    lang_a: str,
    lang_b: str,
    *,
    gap_penalty: float = 0.45,
    anchor_ar: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Needleman-Wunsch weighted by articulatory feature distance + Proto-Semitic sound-law detection."""
    seq_a = extract_consonantal_root_skeleton(form_a, lang_a)
    seq_b = extract_consonantal_root_skeleton(form_b, lang_b)
    anchor_ar_ipa: Optional[List[str]] = None
    if anchor_ar:
        anchor_ar_ipa = extract_consonantal_root_skeleton(anchor_ar, "ar")
    elif lang_a.lower().strip() == "ar":
        anchor_ar_ipa = seq_a
    elif lang_b.lower().strip() == "ar":
        anchor_ar_ipa = seq_b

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
            ps_rule = _detect_ps_correspondence(
                lang_a, ca, lang_b, cb, anchor_ar_ipa=anchor_ar_ipa, pos_idx=min(i - 1, j - 1)
            )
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
            ps_rule = _detect_ps_correspondence(
                lang_a, ca, lang_b, cb, anchor_ar_ipa=anchor_ar_ipa, pos_idx=min(i - 1, j - 1)
            )
            if ps_rule and ca != cb:
                rule_label = f"PS {ps_rule}: {lang_a} /{ca}/ ↔ {lang_b} /{cb}/"
                if rule_label not in sound_laws:
                    sound_laws.append(rule_label)
            aligned.append({"a": ca, "b": cb, "feature_dist": dist, "ps_rule": ps_rule})
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            ca = seq_a[i - 1]
            ps_loss = _detect_ps_correspondence(
                lang_a, ca, lang_b, "∅", anchor_ar_ipa=anchor_ar_ipa, pos_idx=i - 1
            )
            if ps_loss:
                rule_label = f"PS {ps_loss}: {lang_a} /{ca}/ ↔ {lang_b} ∅ (laryngeal/guttural loss)"
                if rule_label not in sound_laws:
                    sound_laws.append(rule_label)
            aligned.append({"a": ca, "b": "-", "feature_dist": gap_penalty, "ps_rule": ps_loss})
            i -= 1
        else:
            cb = seq_b[j - 1]
            ps_loss = _detect_ps_correspondence(
                lang_a, "∅", lang_b, cb, anchor_ar_ipa=anchor_ar_ipa, pos_idx=j - 1
            )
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
    curated_key = "لبب" if norm_key in ("لب", "لبب") else norm_key
    curated = (
        CURATED_SEMITIC_LEXICON.get(norm_root)
        or CURATED_SEMITIC_LEXICON.get(norm_key)
        or CURATED_SEMITIC_LEXICON.get(curated_key)
    )
    if curated:
        forms: Dict[str, Optional[str]] = {lang: curated.get(lang) for lang in languages}
        if "ar" in languages and not forms.get("ar"):
            forms["ar"] = curated.get("ar", norm_root)
        raw_status = curated.get("cognate_status") or {}
        cognate_status = {
            lang: str(raw_status.get(lang) or ("inherited" if forms.get(lang) else "unattested"))
            for lang in languages
        }
        return {
            "root_id": norm_root,
            "arabic_root": curated.get("ar", norm_root),
            "proto_semitic": curated.get("proto", ""),
            "gloss": curated.get("gloss", ""),
            "source": "attested_lexicon",
            "forms": forms,
            "cognate_status": cognate_status,
        }

    letters = _ARABIC_LETTER_RE.findall(norm_root)
    ps_chain = [_ARABIC_TO_PS.get(ch, f"*{ch}") for ch in letters]
    forms = {}
    cognate_status = {}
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
        val = "".join(projected_parts) or None
        forms[lang] = val
        cognate_status[lang] = "inherited" if val else "unattested"
    return {
        "root_id": norm_root or root,
        "arabic_root": norm_root or root,
        "proto_semitic": "".join(p.lstrip("*") for p in ps_chain),
        "gloss": "",
        "source": "ps_projection",
        "forms": forms,
        "cognate_status": cognate_status,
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
    forms: Dict[str, Optional[str]] = {}
    for col, val in lower_map.items():
        if col in _LANG_COL_ALIASES:
            lc = _LANG_COL_ALIASES[col]
            sval = str(val).strip() if val is not None else ""
            if sval and sval.lower() not in ("null", "none", "nan", "-"):
                forms[lc] = sval
            elif lc not in forms:
                forms[lc] = None

    ar_root = str(
        forms.get("ar")
        or lower_map.get("root")
        or lower_map.get("arabic_root")
        or lower_map.get("ar_root")
        or ""
    ).strip()
    if ar_root and not forms.get("ar"):
        forms["ar"] = ar_root

    non_null_forms = {k: v for k, v in forms.items() if v}
    if len(non_null_forms) < 2 and not ar_root:
        return None
    # Reject Shamela/OpenITI literary page records accidentally scanned as JSONL cognate table
    if ("page_id" in lower_map or "book_id" in lower_map) and ("text" in lower_map or "content" in lower_map) and len(non_null_forms) < 2:
        return None

    raw_status = lower_map.get("cognate_status")
    status_map: Dict[str, str] = {}
    if isinstance(raw_status, str) and raw_status.strip().startswith("{"):
        try:
            raw_status = json.loads(raw_status)
        except Exception:
            raw_status = None
    if isinstance(raw_status, dict):
        for k, v in raw_status.items():
            lc = _LANG_COL_ALIASES.get(str(k).strip().lower(), str(k).strip().lower())
            sv = str(v).strip().lower()
            if sv in VALID_COGNATE_STATUSES:
                status_map[lc] = sv
    for lc, val in forms.items():
        if lc not in status_map:
            status_map[lc] = "inherited" if val else "unattested"

    return {
        "root_id": str(lower_map.get("root_id") or ar_root or f"row_{idx}").strip(),
        "arabic_root": ar_root or str(lower_map.get("root_id") or f"row_{idx}").strip(),
        "proto_semitic": str(lower_map.get("proto_semitic") or lower_map.get("proto") or lower_map.get("ps") or "").strip(),
        "gloss": str(lower_map.get("gloss") or lower_map.get("meaning") or lower_map.get("definition") or "").strip(),
        "source": "drive_input_table",
        "forms": forms,
        "cognate_status": status_map,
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
        entry_status = entry.get("cognate_status") or {}
        is_projected = str(entry.get("source") or "").strip().lower() == "ps_projection"
        anchor_ar = str(forms.get("ar") or entry.get("arabic_root") or "").strip() or None
        avail_langs = [
            l for l in languages
            if forms.get(l) and entry_status.get(l) != "unattested"
        ]
        entry_pairs: List[Dict[str, Any]] = []
        for i in range(len(avail_langs)):
            for j in range(i + 1, len(avail_langs)):
                la, lb = avail_langs[i], avail_langs[j]
                fa, fb = str(forms[la]), str(forms[lb])
                aln = align_semitic_cognates(fa, fb, la, lb, anchor_ar=anchor_ar)
                if not is_projected:
                    for rule in aln["sound_laws"]:
                        sound_law_counter[rule] += 1
                st_a = str(entry_status.get(la) or "inherited")
                st_b = str(entry_status.get(lb) or "inherited")
                if not is_projected and st_a != "loanword" and st_b != "loanword":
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
                    "cognate_status_a": st_a,
                    "cognate_status_b": st_b,
                    "ipa_a": aln["ipa_a"],
                    "ipa_b": aln["ipa_b"],
                    "phonological_similarity": aln["similarity"],
                    "phonological_distance": aln["distance"],
                    "sound_laws_detected": "" if is_projected else "; ".join(aln["sound_laws"]),
                }
                matrix_rows.append(row)
                entry_pairs.append(
                    {
                        "pair": f"{la}-{lb}",
                        "similarity": aln["similarity"],
                        "distance": aln["distance"],
                        "sound_laws": [] if is_projected else aln["sound_laws"],
                    }
                )
        entry_summaries.append(
            {
                "root_id": entry["root_id"],
                "arabic_root": entry["arabic_root"],
                "proto_semitic": entry.get("proto_semitic", ""),
                "gloss": entry.get("gloss", ""),
                "source": entry.get("source", ""),
                "forms": {l: forms.get(l) for l in languages},
                "cognate_status": {
                    l: str(entry_status.get(l) or ("inherited" if forms.get(l) else "unattested"))
                    for l in languages
                },
                "mean_similarity": (
                    round(float(np.mean([p["similarity"] for p in entry_pairs])), 6)
                    if (entry_pairs and not is_projected)
                    else None
                ),
                "pairs": entry_pairs,
            }
        )

    lang_dist_matrix: Dict[str, Dict[str, Optional[float]]] = {}
    for la in languages:
        lang_dist_matrix[la] = {}
        for lb in languages:
            if la == lb:
                lang_dist_matrix[la][lb] = 0.0
            else:
                vals = pair_dists.get((la, lb))
                lang_dist_matrix[la][lb] = round(float(np.mean(vals)), 4) if vals else None

    attested_sims = [
        r["phonological_similarity"]
        for r in matrix_rows
        if str(r.get("source") or "").strip().lower() != "ps_projection"
    ]
    projected_count = sum(
        1 for e in cognate_entries if str(e.get("source") or "").strip().lower() == "ps_projection"
    )
    summary = {
        "entries_count": len(cognate_entries),
        "attested_entries_count": len(cognate_entries) - projected_count,
        "projected_entries_count": projected_count,
        "pairs_count": len(matrix_rows),
        "mean_similarity": round(float(np.mean(attested_sims)), 6) if attested_sims else None,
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


DEFAULT_MIN_CONTEXTS_PER_PERM = 5

_ARABIC_STOPWORDS: frozenset[str] = frozenset({
    "في", "من", "الي", "علي", "عن", "مع", "عند", "بين", "بعد", "فوق", "تحت",
    "امام", "خلف", "حول", "ضد", "نحو", "مثل", "غير", "سوي", "كل", "بعض", "اي", "ايه",
    "ان", "انا", "انت", "انتم", "انتن", "هو", "هي", "هم", "هن", "نحن", "ايا", "اياك",
    "هذا", "هذه", "هؤلاء", "ذلك", "تلك", "اولئك", "الذي", "التي", "الذين", "اللاتي",
    "ما", "ماذا", "من", "متي", "اين", "كيف", "كم", "هل", "قد", "لقد", "لم", "لن", "لا",
    "ما", "ان", "لو", "لولا", "اما", "او", "ام", "ثم", "حتي", "بل", "لكن", "و", "ف",
    "كان", "كانت", "كانوا", "يكون", "تكون", "ليس", "ليست", "صار", "اصبح", "ظل", "بات",
})

_HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT: Dict[str, str] = {
    # قول (hollow waw)
    "قال": "قول", "قالت": "قول", "قالا": "قول", "قالوا": "قول", "قلن": "قول",
    "قلت": "قول", "قلتم": "قول", "قلتن": "قول", "قلنا": "قول",
    "قيل": "قول", "قيلت": "قول",
    "يقول": "قول", "تقول": "قول", "نقول": "قول", "اقول": "قول",
    "يقولون": "قول", "تقولون": "قول", "يقلن": "قول", "تقلن": "قول",
    "قل": "قول", "قولا": "قول", "قولوا": "قول", "قولي": "قول",
    "قائل": "قول", "قائله": "قول", "قائلون": "قول", "قائلين": "قول",
    "مقول": "قول", "مقوله": "قول", "مقال": "قول", "مقاله": "قول",
    "قول": "قول", "اقوال": "قول", "اقاويل": "قول", "تقول": "قول",
    # قلو (defective waw: to fry / hate)
    "قلا": "قلو", "قلي": "قلو", "يقلي": "قلو", "تقلي": "قلو", "مقلي": "قلو", "قليه": "قلو",
    # وقل (mountain goat / climb) — do NOT include "وقل" (و + قَلَّ from قلل), "وقول", or "وقلة"
    "اوقل": "وقل", "موقل": "وقل",
    # قلل / عمم (geminate nouns that otherwise collide with proclitic + permutation)
    "قلة": "قلل", "وقلة": "قلل", "فقلة": "قلل", "بقلة": "قلل", "لقلة": "قلل", "القلة": "قلل",
    "عم": "عمم", "العم": "عمم", "وعم": "عمم", "فعم": "عمم",
    # ودد / دود
    "ود": "ودد", "وده": "ودد", "ودا": "ودد", "يود": "ودد", "يوده": "ودد",
    "موده": "ودد", "تودد": "ودد", "وداد": "ودد", "وديد": "ودد",
    "دود": "دود", "دوده": "دود", "ديدان": "دود", "ادود": "دود", "مدود": "دود",
    # كون / سير / بيع / خوف / نوم
    "كان": "كون", "كانت": "كون", "كانوا": "كون", "كنت": "كون", "يكون": "كون", "تكون": "كون",
    "سار": "سير", "يسير": "سير", "تسير": "سير", "مسير": "سير", "سيره": "سير",
    "باع": "بيع", "يبيع": "بيع", "مبيع": "بيع", "بيعه": "بيع",
    "خاف": "خوف", "يخاف": "خوف", "خوف": "خوف", "مخيف": "خوف",
    "نام": "نوم", "ينام": "نوم", "نوم": "نوم", "منام": "نوم",
    # رئة / رأي
    "رئه": "رأي", "رئته": "رأي", "رئتان": "رأي", "راي": "رأي", "يري": "رأي", "رؤيه": "رأي",
}

_BASE_TRILITERAL_ROOTS: Tuple[str, ...] = (
    # Curated comparative Semitic roots & their Ishtiqaaq Akbar permutations
    "قول", "قلو", "وقل", "ولق", "لقو", "لوق",
    "قلب", "قبل", "لقب", "لبق", "بقل", "بلق",
    "كتب", "كبت", "بتك", "بكت", "تبك", "تكب",
    "علم", "عمل", "لمع", "لعم", "معل", "ملع",
    "سمع", "سعم", "مسع", "معس", "عسم", "عمس",
    "سلم", "سمل", "لسم", "لمس", "مسل", "ملس",
    "قتل", "قلت", "تقل", "تلق", "لقت", "لتق",
    "كلم", "كمل", "لكم", "لمك", "مكل", "ملك",
    "جبر", "جرب", "بجر", "برج", "رجب", "ربج",
    "ودد", "دود", "لبب", "بلل",
    "رأي", "ثور", "ذهب", "ظلل", "ارض", "شمس", "بيت", "غرب", "دمو", "يدي",
    "عين", "اذن", "راس", "لسن", "موت", "ثلث", "ثمن", "ذبح", "ذكر", "ضرب",
    "فتح", "شعر", "نور", "روح", "نجم",
    # Common Classical Arabic / Turats lexicon roots
    "قمر", "بحر", "جبل", "شجر", "حجر", "فضض", "سيف", "رمح", "فرس", "طير",
    "سمو", "ليل", "نهر", "حكم", "عدل", "صدق", "كذب", "حقو", "بطل", "فعل",
    "صنع", "خلق", "رزق", "عبد", "حمد", "شكر", "صبر", "غفر", "رحم", "نصر",
    "هدي", "ضلل", "رشد", "فهم", "عقل", "جهل", "حفظ", "نسي", "قرا", "تلو",
    "درس", "فقه", "حدث", "خبر", "روي", "سند", "متن", "جمع", "فرق", "قسم",
    "وصل", "فصل", "بدا", "ختم", "دخل", "خرج", "نزل", "صعد", "ركب", "مشي",
    "جري", "وقف", "قعد", "جلس", "رجع", "عاد", "ذهب", "اتي", "جاء", "اخذ",
    "ترك", "وهب", "منع", "اعط", "عطي", "سال", "جوب", "امر", "نهي", "طوع",
    "عصي", "صلح", "فسد", "حسن", "قبح", "كبر", "صغر", "كثر", "قلل", "طول",
    "لقي", "بقي", "عمم", "تمم", "خصص", "حقق", "شدد", "مدد", "ردد", "دلل",
    "حلل", "ظنن", "عدد", "حدد", "جدد", "سبب", "ضدد", "سرر", "برر", "ضرر",
    "قصر", "عرض", "عمق", "قرب", "بعد", "سبق", "لحق", "بلغ", "نقص", "زيد",
    "نفع", "ضرر", "شفي", "مرض", "حيي", "ولد", "زوج", "اهل", "بني", "عمر",
    "خرب", "سكن", "وطن", "بلد", "مصر", "دار", "باب", "نار", "ترب", "هوي",
    "لغو", "نطق", "لفظ", "حرف", "نحو", "صرف", "عرب", "عجم", "شعر", "نثر",
    "مدح", "ذمم", "هجو", "رثي", "وصف", "شبه", "مثل", "قيس", "نظر", "بصر",
    "سمع", "ذوق", "شمم", "مسس", "ضوء", "ظلم", "برد", "حرث", "زرع", "حصد",
    "طعم", "شرب", "لبس", "كسا", "نوم", "يقظ", "حلم", "فرح", "حزن", "غضب",
    "رضي", "خوف", "امن", "رجو", "ياس", "توب", "دعو", "صلو", "زكو", "صوم",
    "حجج", "جهد", "غزو", "سير", "ملأ", "فرغ", "ثقل", "خفف", "شدد", "لين",
    "صلب", "سهل", "صعب", "ظهر", "بطن", "خفي", "بدل", "غير", "حول", "نقل",
    "رفع", "وضع", "نصب", "خفض", "جزم", "وقف", "وصل", "همز", "ميل", "دغم",
)

CLASSICAL_TRILITERAL_ROOTS: frozenset[str] = frozenset(
    normalize_root_letters(r) for r in _BASE_TRILITERAL_ROOTS if len(normalize_root_letters(r)) == 3
)

_CAMEL_DISAMBIG: Optional[Any] = None
_CAMEL_TRIED = False


def _get_camel_root_extractor() -> Optional[Any]:
    """Lazily load CAMeL Tools MLE disambiguator if installed with data; otherwise return None."""
    global _CAMEL_DISAMBIG, _CAMEL_TRIED
    if _CAMEL_TRIED:
        return _CAMEL_DISAMBIG
    _CAMEL_TRIED = True
    try:
        if importlib.util.find_spec("camel_tools") is not None:
            from camel_tools.disambig.mle import MLEDisambiguator  # type: ignore[import-not-found]

            _CAMEL_DISAMBIG = MLEDisambiguator.pretrained("calima-msa-r13")
    except Exception:
        _CAMEL_DISAMBIG = None
    return _CAMEL_DISAMBIG


def _normalize_camel_root_str(raw_root: str) -> str:
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640.]", "", str(raw_root or "")).strip()
    if not cleaned or cleaned.upper() in ("NTWS", "PUNC", "O", "DIGIT", "FOREIGN", "NA", "UNK", "NOAN"):
        return ""
    if "#" in cleaned:
        cleaned = ("أ" + cleaned[1:].replace("#", "و")) if cleaned.startswith("#") else cleaned.replace("#", "و")
    return normalize_root_letters(cleaned)


def _strip_affixes_and_match_wazn(
    norm_tok: str,
    valid_roots: frozenset[str],
    *,
    raw_tok: str = "",
) -> Optional[str]:
    """Extract a 3-letter Arabic root from a normalized token via layered proclitic stripping + classical awzan."""
    if norm_tok in _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT:
        return _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT[norm_tok]

    # Mandatory proclitic strip when raw token has proclitic + hamza-alif (e.g. وألقى -> ألقى -> القي -> لقي)
    raw_no_h = strip_tashkil(raw_tok, strip_tatwil=True).strip() if raw_tok else ""
    core_tok = norm_tok
    if len(raw_no_h) >= 4 and raw_no_h[0] in ("و", "ف", "ب", "ل", "ك") and raw_no_h[1] in ("أ", "إ", "آ"):
        core_tok = norm_tok[1:]

    # Mandatory layered definite-article proclitics: once stripped (when remaining >= 3, or == 2 geminate root like العم -> عم -> عمم),
    # never match the unstripped 'ال...' form so 'ل' of 'ال' can never leak into a root (لمع/لعم/لبق).
    definite_proclitics = (
        "وبال", "فبال", "وكال", "فكال",
        "وال", "فال", "بال", "كال", "ولل", "فلل",
        "لل", "ال",
    )
    stripped_definite = False
    for dpre in definite_proclitics:
        if core_tok.startswith(dpre):
            rem = core_tok[len(dpre):]
            if len(rem) >= 3 or (
                len(rem) == 2 and ((rem[0] + rem[1] + rem[1]) in valid_roots or rem in _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT)
            ):
                core_tok = rem
                stripped_definite = True
                break

    if core_tok in _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT:
        return _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT[core_tok]

    single_proclitics = (
        ("وس", 2), ("فس", 2), ("ول", 2), ("فل", 2), ("وب", 2), ("فب", 2), ("وك", 2), ("فك", 2),
        ("و", 1), ("ف", 1), ("ب", 1), ("ل", 1), ("ك", 2), ("س", 2),
    )
    enclitics = (
        "تها", "تهم", "تهن", "تكم", "تكن", "تنا", "ته", "تك",
        "اتها", "اتهم", "اته", "اتك", "وها", "وهم", "وه", "وني", "يني",
        "تما", "هما", "تم", "تن", "هم", "هن", "كم", "كن", "ها", "نا", "ني",
        "ون", "ين", "ان", "ات", "وا", "تا", "ت", "ة", "ه", "ك", "ي", "ا",
    )

    best_score = -1
    best_root: Optional[str] = None

    def _consider(cand: str, score: int) -> None:
        nonlocal best_score, best_root
        if len(cand) != 3:
            return
        if score > best_score:
            best_score = score
            best_root = cand

    _waw_roots_prefer_triliteral = frozenset({"وجد", "وعد", "ودد", "وسد", "وقد"})
    stem_cands: List[Tuple[str, int]] = [(core_tok, 0)]
    if not stripped_definite:
        # Guard: و + 2-consonant mudha'af verb (e.g. وقل -> قلل, ومد -> مدد) must prefer geminate root
        # over both و-initial permutation (وقل) and hollow imperative (قل -> قول)
        if (
            len(core_tok) == 3
            and core_tok[0] == "و"
            and core_tok not in _waw_roots_prefer_triliteral
            and (core_tok[1] + core_tok[2] + core_tok[2]) in valid_roots
        ):
            _consider(core_tok[1] + core_tok[2] + core_tok[2], 96)
        for pre, p_pen in single_proclitics:
            if core_tok.startswith(pre) and len(core_tok) - len(pre) >= 3:
                s_pre = core_tok[len(pre):]
                stem_cands.append((s_pre, p_pen))
                for suf in enclitics:
                    if s_pre.endswith(suf) and len(s_pre) - len(suf) >= 2:
                        stem_cands.append((s_pre[: -len(suf)], p_pen + 1))
    for suf in enclitics:
        if core_tok.endswith(suf) and len(core_tok) - len(suf) >= 2:
            stem_cands.append((core_tok[: -len(suf)], 1))

    for stem, penalty in stem_cands:
        # 1) Exact hollow/irregular stem match (e.g. 'قيل' from 'وقيل', 'قال' from 'وقال', 'قول' from 'بقوله')
        if stem in _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT:
            irreg_root = _HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT[stem]
            _consider(irreg_root, 95 - penalty)
            continue

        n = len(stem)
        if n == 2:
            gem = stem[0] + stem[1] + stem[1]
            if gem in valid_roots:
                _consider(gem, 94 - penalty)
        elif n == 3:
            if stem in valid_roots:
                _consider(stem, (92 if penalty <= 2 else 84) - penalty)
            if stem[1] == "ا":
                for mid in ("و", "ي"):
                    h = stem[0] + mid + stem[2]
                    if h in valid_roots:
                        _consider(h, 82 - penalty)
            if stem[2] in ("ا", "ي"):
                for end in ("و", "ي"):
                    d = stem[:2] + end
                    if d in valid_roots:
                        _consider(d, 78 - penalty)
            if stem[0] not in ("ا", "و", "ي") and stem[1] != "ا" and penalty <= 2:
                _consider(stem, 20 - penalty)

        elif n == 4:
            # Pattern checks -> candidate roots
            cands_4: List[Tuple[str, int]] = []
            # فاعل (hollow فائ/ي ع -> ف و/ي ع, or sound/defective فاعل like باقي -> بقي)
            if stem[1] == "ا":
                if stem[2] in ("ئ", "ي", "و"):
                    cands_4.append((stem[0] + "و" + stem[3], 6))
                    cands_4.append((stem[0] + "ي" + stem[3], 6))
                cands_4.append((stem[0] + stem[2] + stem[3], 9 if stem[0] not in ("و", "ف", "ب", "ل") else 4))
            # م + C1 + ا + C3 (مقال -> قول)
            if stem[0] == "م" and stem[2] == "ا":
                cands_4.append((stem[1] + "و" + stem[3], 6))
                cands_4.append((stem[1] + "ي" + stem[3], 6))
            # يفعل / تفعل / نفعل / أفعل / مفعل / تفعل
            if stem[0] in ("ي", "ت", "ن", "ا", "م"):
                cands_4.append((stem[1:], 7))
            # فعال / فعول / فعيل (including defective masdar فعاء like بقاء -> بقي, دعاء -> دعو)
            if stem[2:] == "اء":
                cands_4.append((stem[0] + stem[1] + "ي", 10))
                cands_4.append((stem[0] + stem[1] + "و", 10))
            if stem[2] in ("ا", "و", "ي"):
                cands_4.append((stem[0] + stem[1] + stem[3], 8 if stem[0] not in ("و", "ف", "ب", "ل") else 2))
            for r_cand, w_bonus in cands_4:
                if r_cand in valid_roots:
                    _consider(r_cand, 76 + w_bonus - penalty)
                elif penalty <= 1 and len(r_cand) == 3:
                    _consider(r_cand, 15 + w_bonus - penalty)

        elif n == 5:
            cands_5: List[Tuple[str, int]] = []
            if stem[0] == "م" and stem[3] == "و":  # مفعول
                cands_5.append((stem[1] + stem[2] + stem[4], 7))
            if stem[0] == "ت" and stem[3] == "ي":  # تفعيل
                cands_5.append((stem[1] + stem[2] + stem[4], 7))
            if stem[:2] in ("ان", "ين", "تن", "نن", "من"):  # انفعل / ينفعل / منفعل
                cands_5.append((stem[2:], 7))
            if stem[:2] in ("يت", "تت", "نت", "ات", "مت"):  # يتفعل / متفعل
                cands_5.append((stem[2:], 6))
            if stem[0] in ("ا", "ي", "ت", "ن", "م") and stem[2] == "ت":  # افتعل / يفتعل / مفتعل
                cands_5.append((stem[1] + stem[3] + stem[4], 7))
            if stem[0] == "ا" and stem[3] == "ا":  # إفعال / أفعال
                cands_5.append((stem[1] + stem[2] + stem[4], 6))
            if stem[0] in ("ت", "ي", "ن", "م", "ا") and stem[2] == "ا":  # تفاعل / مفاعل / يفاعل
                cands_5.append((stem[1] + stem[3] + stem[4], 6))
            if stem[0] in ("ا", "م") and stem[3] in ("و", "ي"):  # أفعول / مفعيل
                cands_5.append((stem[1] + stem[2] + stem[4], 6))
            if stem[0] == "م" and stem[3] == "ا":  # مفعال
                cands_5.append((stem[1] + stem[2] + stem[4], 6))
            if stem[1] == "و" and stem[2] == "ا":  # فواعل
                cands_5.append((stem[0] + stem[3] + stem[4], 5))
            if stem[2] == "ا" and stem[3] in ("ئ", "ي"):  # فعائل
                cands_5.append((stem[0] + stem[1] + stem[4], 5))
            if stem[3:] in ("اء", "ان"):  # فعلاء / فعلان (علماء / غضبان)
                # Guard: proclitic + defective masdar C1C2اء (e.g. لبقاء = لِ + بقاء -> بقي) must NOT match فعلاء (لبق)
                is_proclitic_defective_masdar = (
                    stem[3:] == "اء"
                    and stem[0] in ("ل", "ب", "ك", "و", "ف")
                    and (
                        (stem[1] + stem[2] + "ي") in valid_roots
                        or (stem[1] + stem[2] + "و") in valid_roots
                    )
                )
                if not is_proclitic_defective_masdar:
                    cands_5.append((stem[:3], 6))
            for r_cand, w_bonus in cands_5:
                if r_cand in valid_roots:
                    _consider(r_cand, 74 + w_bonus - penalty)
                elif penalty <= 1 and len(r_cand) == 3:
                    _consider(r_cand, 14 + w_bonus - penalty)

        elif n == 6:
            cands_6: List[Tuple[str, int]] = []
            if stem[0] in ("ا", "م", "ي", "ت", "ن") and stem[1:3] == "ست":  # استفعل / مستفعل
                if len(stem[3:]) == 3:
                    cands_6.append((stem[3:], 7))
                elif len(stem) == 6 and stem[4] == "ا":  # استقال -> قول
                    cands_6.append((stem[3] + "و" + stem[5], 7))
                    cands_6.append((stem[3] + "ي" + stem[5], 7))
            if stem.startswith("ان") and stem[4] == "ا":  # انفعال
                cands_6.append((stem[2] + stem[3] + stem[5], 6))
            if stem[0] == "ا" and stem[2] == "ت" and stem[4] == "ا":  # افتعال
                cands_6.append((stem[1] + stem[3] + stem[5], 6))
            if stem[:2] in ("مت", "يت", "تت", "نت", "ات") and stem[3] == "ا":  # متفاعل / يتفاعل
                cands_6.append((stem[2] + stem[4] + stem[5], 6))
            if stem[0] in ("ت", "م") and stem[2] == "ا" and stem[4] == "ي":  # تفاعيل / مفاعيل (تقاليب / مكاتيب)
                cands_6.append((stem[1] + stem[3] + stem[5], 7))
            for r_cand, w_bonus in cands_6:
                if r_cand in valid_roots:
                    _consider(r_cand, 72 + w_bonus - penalty)
                elif penalty <= 1 and len(r_cand) == 3:
                    _consider(r_cand, 12 + w_bonus - penalty)

        elif n == 7 and stem.startswith("است") and stem[5] == "ا":  # استفعال
            r_cand = stem[3] + stem[4] + stem[6]
            if r_cand in valid_roots:
                _consider(r_cand, 78 - penalty)

    return best_root


def extract_arabic_root(
    token: str,
    *,
    extra_valid_roots: Optional[set[str]] = None,
    use_camel: bool = True,
) -> Optional[str]:
    """Extract a single canonical 3-letter Arabic root using CAMeL Tools (if available) or a validated morphological stemmer."""
    norm_tok = normalize_root_letters(token)
    if len(norm_tok) < 2 or norm_tok in _ARABIC_STOPWORDS:
        return None

    if use_camel:
        disambig = _get_camel_root_extractor()
        if disambig is not None:
            try:
                res = disambig.disambiguate([strip_tashkil(str(token), strip_tatwil=True)])
                if res and res[0].analyses:
                    a = res[0].analyses[0].analysis
                    pos = str(a.get("pos") or "").lower()
                    if pos not in ("prep", "conj", "conj_sub", "part", "part_neg", "pron", "pron_dem", "pron_rel", "punc"):
                        r_norm = _normalize_camel_root_str(str(a.get("root") or ""))
                        if len(r_norm) == 3:
                            return r_norm
            except Exception:
                pass

    valid_roots = CLASSICAL_TRILITERAL_ROOTS | frozenset(extra_valid_roots or ())
    return _strip_affixes_and_match_wazn(norm_tok, valid_roots, raw_tok=str(token))


def _extract_contexts_from_corpus(
    records: Sequence[Dict[str, Any]],
    target_roots: Sequence[str],
    max_contexts_per_perm: int = 35,
    max_background_contexts: int = 600,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, str]]]], Dict[str, int], Dict[str, List[str]]]:
    """Scan corpus records once using morphological root extraction and per-root cross-permutation passage_id deduplication."""
    root_perms: Dict[str, List[str]] = {}
    perm_to_roots: Dict[str, List[str]] = defaultdict(list)
    all_target_perms: set[str] = set()
    for root in target_roots:
        perms = generate_root_permutations(root)
        if perms:
            root_perms[root] = perms
            all_target_perms.update(perms)
            for p in perms:
                perm_to_roots[p].append(root)

    grouped_by_root: Dict[str, Dict[str, List[Dict[str, str]]]] = {
        root: {p: [] for p in perms} for root, perms in root_perms.items()
    }
    perm_total_counts: Dict[str, int] = {p: 0 for p in all_target_perms}
    assigned_passage_ids_by_root: Dict[str, set[str]] = {root: set() for root in root_perms}
    background_groups: Dict[str, List[str]] = defaultdict(list)
    secondary_bg_groups: Dict[str, List[str]] = defaultdict(list)
    bg_seen_passages: set[str] = set()
    bg_total = 0

    token_root_cache: Dict[str, Optional[str]] = {}

    for rec_idx, rec in enumerate(records):
        raw_text = str(rec.get("text") or "").strip()
        if not raw_text:
            continue
        passage_id = str(rec.get("page_id") or f"rec_{rec_idx}")
        citation = str(rec.get("citation") or f"[{rec.get('book_title') or 'كتاب'}، ص {rec.get('page') or 1}]")

        perm_hits: Counter[str] = Counter()
        perm_first_info: Dict[str, Tuple[int, str, str]] = {}
        bg_root_hits: Counter[str] = Counter()
        bg_first_snip: Dict[str, str] = {}

        for m in _ARABIC_WORD_RE.finditer(raw_text):
            raw_tok = m.group(0)
            norm_tok = normalize_root_letters(raw_tok)
            if len(norm_tok) < 2 or norm_tok in _ARABIC_STOPWORDS:
                continue
            if norm_tok in token_root_cache:
                extracted_root = token_root_cache[norm_tok]
            else:
                extracted_root = extract_arabic_root(raw_tok, extra_valid_roots=all_target_perms)
                token_root_cache[norm_tok] = extracted_root
            if not extracted_root:
                continue

            lo = max(0, m.start() - 140)
            hi = min(len(raw_text), m.end() + 140)
            snippet = raw_text[lo:hi].strip()

            if extracted_root in all_target_perms:
                perm_hits[extracted_root] += 1
                if extracted_root not in perm_first_info:
                    perm_first_info[extracted_root] = (m.start(), raw_tok, snippet)
            else:
                bg_root_hits[extracted_root] += 1
                if extracted_root not in bg_first_snip:
                    bg_first_snip[extracted_root] = snippet

        if perm_hits:
            for p_hit, cnt in perm_hits.items():
                perm_total_counts[p_hit] += int(cnt)
            # Per-root strict cross-permutation passage_id deduplication:
            # a passage enters AT MOST ONE permutation per target root, so frequent roots (e.g. قول)
            # never starve co-occurring roots (e.g. قلب/علم).
            for root, perms in root_perms.items():
                if passage_id in assigned_passage_ids_by_root[root]:
                    continue
                root_perm_hits = {p: perm_hits[p] for p in perms if p in perm_hits}
                if not root_perm_hits:
                    continue
                chosen_perm = min(
                    root_perm_hits.keys(),
                    key=lambda p: (
                        len(grouped_by_root[root][p]) >= max_contexts_per_perm,
                        len(grouped_by_root[root][p]) >= DEFAULT_MIN_CONTEXTS_PER_PERM,
                        len(grouped_by_root[root][p]),
                        -root_perm_hits[p],
                        perm_first_info[p][0],
                    ),
                )
                assigned_passage_ids_by_root[root].add(passage_id)
                if len(grouped_by_root[root][chosen_perm]) < max_contexts_per_perm:
                    _, rep_tok, rep_snip = perm_first_info[chosen_perm]
                    grouped_by_root[root][chosen_perm].append(
                        {
                            "passage_id": passage_id,
                            "matched_token": rep_tok,
                            "citation": citation,
                            "snippet": rep_snip,
                        }
                    )
            if bg_root_hits and passage_id not in bg_seen_passages:
                chosen_bg = max(bg_root_hits.keys(), key=lambda r: bg_root_hits[r])
                if len(secondary_bg_groups[chosen_bg]) < 8:
                    secondary_bg_groups[chosen_bg].append(bg_first_snip[chosen_bg])
        elif bg_root_hits and bg_total < max_background_contexts and passage_id not in bg_seen_passages:
            chosen_bg = max(bg_root_hits.keys(), key=lambda r: bg_root_hits[r])
            if len(background_groups[chosen_bg]) < 8:
                bg_seen_passages.add(passage_id)
                background_groups[chosen_bg].append(bg_first_snip[chosen_bg])
                bg_total += 1

    if bg_total < 10 and secondary_bg_groups:
        for bg_r, snips in secondary_bg_groups.items():
            for snip in snips:
                if bg_total >= max_background_contexts:
                    break
                if len(background_groups[bg_r]) < 8:
                    background_groups[bg_r].append(snip)
                    bg_total += 1
            if bg_total >= max_background_contexts:
                break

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
import gc
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf_root = Path(cfg["hf_cache_dir"])
hub_dir = hf_root / "hub"
hub_dir.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(hf_root)
os.environ["HF_HUB_CACHE"] = str(hub_dir)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(hf_root)
os.environ.pop("TRANSFORMERS_CACHE", None)

t_load0 = time.perf_counter()
device = "cuda" if torch.cuda.is_available() else "cpu"
truncate_dim = int(cfg.get("truncate_dim") or 1024)
st_kwargs = {
    "device": device,
    "truncate_dim": truncate_dim,
    "tokenizer_kwargs": {"padding_side": "left"},
}
if device == "cuda":
    st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
model = SentenceTransformer(cfg["model_name"], **st_kwargs)
t_model_load_s = time.perf_counter() - t_load0


def _encode_batch(texts):
    if not texts:
        return np.zeros((0, truncate_dim), dtype=np.float32)
    for bs in (32, 16, 8, 4, 1):
        try:
            vecs = model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(vecs, dtype=np.float32)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                torch.cuda.empty_cache()
                continue
            raise
    return np.zeros((0, truncate_dim), dtype=np.float32)


try:
    t0 = time.perf_counter()
    e_target = _encode_batch(cfg["target_texts"])
    t_embed_target_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    e_bg = _encode_batch(cfg["bg_texts"])
    t_embed_bg_s = time.perf_counter() - t1
finally:
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

if e_target.shape[0] > 0 and e_bg.shape[0] == 0:
    e_bg = np.zeros((0, e_target.shape[1]), dtype=np.float32)
elif e_bg.shape[0] > 0 and e_target.shape[0] == 0:
    e_target = np.zeros((0, e_bg.shape[1]), dtype=np.float32)

np.save(cfg["target_npy"], e_target)
np.save(cfg["bg_npy"], e_bg)
Path(cfg["meta_json"]).write_text(
    json.dumps(
        {
            "t_model_load_s": round(float(t_model_load_s), 4),
            "t_embed_target_s": round(float(t_embed_target_s), 4),
            "t_embed_bg_s": round(float(t_embed_bg_s), 4),
            "embedding_device": device,
        }
    ),
    encoding="utf-8",
)

del model
if device == "cuda":
    torch.cuda.empty_cache()
'''


def _has_cuda_device() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _configure_blas_threads(ctx: Any) -> None:
    """Cap BLAS/OMP threads to 2 on T4 / 2-vCPU runtimes to avoid thread thrashing."""
    gpu_profile = str(
        getattr(ctx, "gpu_profile", None) or (getattr(ctx, "params", None) or {}).get("gpu_profile") or ""
    ).strip().lower()
    cpu_cnt = os.cpu_count()
    if gpu_profile == "t4" or (cpu_cnt is not None and cpu_cnt <= 2):
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def _select_background_pool_texts(
    corpus_records: Sequence[Dict[str, Any]],
    bg_groups: Dict[str, List[str]],
    max_bg: int = 500,
    seed: int = 20261213,
    exclude_passage_ids: Optional[set[str]] = None,
) -> List[str]:
    """Build null background text pool up to min(max_bg, len(corpus_records)) non-target segments."""
    cap = min(max_bg, len(corpus_records))
    if cap <= 0:
        return []
    pool: List[str] = []
    seen: set[str] = set()
    for snippets in bg_groups.values():
        for s in snippets:
            clean = s.strip()
            if clean and clean not in seen:
                seen.add(clean)
                pool.append(clean)
                if len(pool) >= cap:
                    return pool
    excluded = exclude_passage_ids or set()
    if len(pool) < cap:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(corpus_records))
        for idx in indices:
            rec = corpus_records[int(idx)]
            pid = str(rec.get("page_id") or f"rec_{int(idx)}")
            if pid in excluded:
                continue
            txt = str(rec.get("text") or "").strip()[:400]
            if txt and txt not in seen:
                seen.add(txt)
                pool.append(txt)
                if len(pool) >= cap:
                    break
    return pool


def _embed_target_and_bg(
    target_texts: List[str],
    bg_texts: List[str],
    model_name: str,
    hf_cache_dir: Path,
    embed_fn: Optional[Callable[[List[str], str, Path], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, str, str, float, float, float]:
    """Single-pass batch encode for E_target and E_bg, returning (E_target, E_bg, backend, device, t_model_load, t_target, t_bg)."""
    n_target = len(target_texts)
    n_bg = len(bg_texts)
    if n_target == 0 and n_bg == 0:
        empty = np.zeros((0, 16), dtype=np.float32)
        return empty, empty, "empty", "none", 0.0, 0.0, 0.0

    if embed_fn is not None:
        t0 = time.perf_counter()
        combined = _l2_normalize_rows(embed_fn(target_texts + bg_texts, model_name, hf_cache_dir))
        total_t = time.perf_counter() - t0
        dim = combined.shape[1] if combined.ndim == 2 and combined.size else 16
        e_target = combined[:n_target] if n_target > 0 else np.zeros((0, dim), dtype=np.float32)
        e_bg = combined[n_target:] if n_bg > 0 else np.zeros((0, dim), dtype=np.float32)
        frac_t = (n_target / max(1, n_target + n_bg)) * total_t
        return e_target, e_bg, "custom_embed_fn", "custom", 0.0, round(frac_t, 4), round(total_t - frac_t, 4)

    if not _has_cuda_device():
        t0 = time.perf_counter()
        combined = _tfidf_fallback_embeddings(target_texts + bg_texts)
        total_t = time.perf_counter() - t0
        dim = combined.shape[1] if combined.ndim == 2 and combined.size else 16
        e_target = combined[:n_target] if n_target > 0 else np.zeros((0, dim), dtype=np.float32)
        e_bg = combined[n_target:] if n_bg > 0 else np.zeros((0, dim), dtype=np.float32)
        frac_t = (n_target / max(1, n_target + n_bg)) * total_t
        return e_target, e_bg, "tfidf_cpu_fallback", "cpu", 0.0, round(frac_t, 4), round(total_t - frac_t, 4)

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
            "adjustText",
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
        target_npy = tdir / "target.npy"
        bg_npy = tdir / "bg.npy"
        meta_json = tdir / "meta.json"
        worker_py.write_text(_BGE_EMBED_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "target_texts": target_texts,
                    "bg_texts": bg_texts,
                    "model_name": model_name,
                    "hf_cache_dir": str(hf_cache_dir),
                    "target_npy": str(target_npy),
                    "bg_npy": str(bg_npy),
                    "meta_json": str(meta_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            capture_output=True,
            text=True,
            env=dict(os.environ),
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"Meja H bge-m3 embed worker gagal (exit {res.returncode}):\n{tail}")
        e_target = _l2_normalize_rows(np.load(target_npy))
        e_bg = _l2_normalize_rows(np.load(bg_npy))
        meta = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.exists() else {}
        return (
            e_target,
            e_bg,
            f"bge_m3_gpu:{model_name}",
            str(meta.get("embedding_device") or "cuda"),
            float(meta.get("t_model_load_s") or 0.0),
            float(meta.get("t_embed_target_s") or 0.0),
            float(meta.get("t_embed_bg_s") or 0.0),
        )


def mean_pairwise_cosine_similarity(centroids: np.ndarray) -> float:
    """Compute mean off-diagonal pairwise cosine similarity among L2-normalized cluster centroids."""
    mat = _l2_normalize_rows(centroids)
    m = mat.shape[0]
    if m < 2:
        return 0.0
    sim = mat @ mat.T
    iu = np.triu_indices(m, k=1)
    return float(np.mean(sim[iu]))


def _compute_cosine_similarity_matrix(mat: np.ndarray) -> np.ndarray:
    """Precompute pairwise cosine similarity matrix S = E @ E.T once (GPU if available, else BLAS)."""
    normed = _l2_normalize_rows(mat)
    if normed.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if _has_cuda_device() and normed.shape[0] >= 256:
        try:
            import torch  # type: ignore[import-not-found]

            t = torch.from_numpy(normed).cuda()
            sim = (t @ t.T).cpu().numpy()
            return np.asarray(sim, dtype=np.float64)
        except Exception:
            pass
    return np.asarray(normed @ normed.T, dtype=np.float64)


def run_monte_carlo_cohesion_test(
    cluster_centroids: np.ndarray,
    background_centroids: np.ndarray,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    seed: int = 20261213,
    precomputed_sim_bg: Optional[np.ndarray] = None,
    timeout_sec: float = 60.0,
    root_label: str = "",
) -> Dict[str, Any]:
    """Compare intra-cluster mean pairwise cosine cohesion against vectorized NumPy Monte Carlo null sampling."""
    t_mc0 = time.perf_counter()
    k = int(cluster_centroids.shape[0])
    if k < 2:
        return {
            "status": "insufficient_data",
            "active_permutations": k,
            "cohesion_score": None,
            "null_mean": None,
            "null_std": None,
            "z_score": None,
            "cohens_d": None,
            "p_value": None,
            "significant_05": False,
            "significant_01": False,
            "null_samples": [],
            "elapsed_ms": round((time.perf_counter() - t_mc0) * 1000.0, 3),
        }

    c_mat = _l2_normalize_rows(cluster_centroids)
    sim_obs = np.einsum("kd,jd->kj", c_mat, c_mat)
    tri_i, tri_j = np.triu_indices(k, k=1)
    obs_pairs = sim_obs[tri_i, tri_j].astype(np.float64, copy=False)
    obs_cohesion = float(np.mean(obs_pairs))

    bg = _l2_normalize_rows(background_centroids)
    n_bg = bg.shape[0]
    if n_bg < k:
        return {
            "status": "insufficient_data",
            "active_permutations": k,
            "cohesion_score": round(obs_cohesion, 6),
            "null_mean": None,
            "null_std": None,
            "z_score": None,
            "cohens_d": None,
            "p_value": None,
            "significant_05": False,
            "significant_01": False,
            "null_samples": [],
            "elapsed_ms": round((time.perf_counter() - t_mc0) * 1000.0, 3),
        }

    rng = np.random.default_rng(seed)
    if n_bg <= 1000:
        idx = np.argpartition(
            rng.random((n_permutations, n_bg), dtype=np.float32), kth=k - 1, axis=1
        )[:, :k]
    else:
        idx = rng.integers(0, n_bg, size=(n_permutations, k))
        dup_mask = np.any(np.diff(np.sort(idx, axis=1), axis=1) == 0, axis=1)
        while np.any(dup_mask):
            bad_rows = np.flatnonzero(dup_mask)
            for row_i in bad_rows:
                idx[row_i] = rng.choice(n_bg, size=k, replace=False)
            dup_mask = np.any(np.diff(np.sort(idx, axis=1), axis=1) == 0, axis=1)

    chunk_size = 1000
    null_score_chunks: List[np.ndarray] = []
    pair_sum = 0.0
    pair_sq_sum = 0.0
    n_bg_pairs = 0
    for start in range(0, n_permutations, chunk_size):
        if (time.perf_counter() - t_mc0) > float(timeout_sec):
            raise TimeoutError(
                f"Monte Carlo soft timeout (>{timeout_sec:.1f}s) terlampaui untuk akar '{root_label or '?'}'."
            )
        idx_chunk = idx[start : start + chunk_size]
        samples = bg[idx_chunk]  # (B, k, D), float32
        sim_batch = np.einsum("bkd,bjd->bkj", samples, samples)
        pair_sims = sim_batch[:, tri_i, tri_j]  # (B, k*(k-1)//2)
        null_score_chunks.append(pair_sims.mean(axis=1))
        flat_pairs = pair_sims.astype(np.float64, copy=False).ravel()
        pair_sum += float(np.sum(flat_pairs))
        pair_sq_sum += float(np.dot(flat_pairs, flat_pairs))
        n_bg_pairs += int(flat_pairs.size)

    if (time.perf_counter() - t_mc0) > float(timeout_sec):
        raise TimeoutError(
            f"Monte Carlo soft timeout (>{timeout_sec:.1f}s) terlampaui untuk akar '{root_label or '?'}'."
        )

    null_scores = (
        np.concatenate(null_score_chunks) if len(null_score_chunks) > 1 else null_score_chunks[0]
    )
    null_mean = float(np.mean(null_scores))
    null_std = float(np.std(null_scores, ddof=1)) if n_permutations > 1 else 0.0
    z_score = (obs_cohesion - null_mean) / max(null_std, 1e-9)

    bg_pair_mean = pair_sum / max(1, n_bg_pairs)
    bg_pair_var = (
        max(0.0, (pair_sq_sum - (pair_sum * pair_sum) / n_bg_pairs) / float(n_bg_pairs - 1))
        if n_bg_pairs > 1
        else 0.0
    )
    n_obs_pairs = int(obs_pairs.size)
    if n_obs_pairs > 1 and n_bg_pairs > 1:
        obs_pair_var = float(np.var(obs_pairs, ddof=1))
        pooled_var = (
            (n_obs_pairs - 1) * obs_pair_var + (n_bg_pairs - 1) * bg_pair_var
        ) / float(n_obs_pairs + n_bg_pairs - 2)
        pooled_sd = math.sqrt(max(pooled_var, 0.0))
    else:
        pooled_sd = math.sqrt(max(bg_pair_var, 0.0))
    cohens_d = (obs_cohesion - bg_pair_mean) / max(pooled_sd, 1e-9)

    ge_count = int(np.sum(null_scores >= obs_cohesion))
    p_value = (1.0 + ge_count) / (1.0 + float(n_permutations))

    return {
        "status": "evaluated",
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
        "elapsed_ms": round((time.perf_counter() - t_mc0) * 1000.0, 3),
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
        from matplotlib.font_manager import FontProperties  # type: ignore[import-not-found]
    except Exception:
        out_path = output_dir / "preview_chart.png"
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return out_path

    _arabic_plot_utils.configure_arabic_matplotlib(cache_dir=cache_dir)
    is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists())
    arabic_font_path = find_arabic_font(cache_dir=cache_dir, allow_download=is_colab)
    arabic_fp = FontProperties(fname=str(arabic_font_path)) if arabic_font_path is not None else None
    ar_kw: Dict[str, Any] = {"fontproperties": arabic_fp} if arabic_fp is not None else {}

    fig, (ax_heat, ax_perm) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)

    # Left: Language-to-Language Phonological Distance Heatmap
    langs = list(languages) or ["ar", "he"]
    dist_map = cognate_summary.get("language_distance_matrix") or {}
    mat = np.full((len(langs), len(langs)), np.nan, dtype=np.float32)
    for i, la in enumerate(langs):
        for j, lb in enumerate(langs):
            raw_val = (dist_map.get(la) or {}).get(lb, 0.0 if i == j else None)
            if raw_val is not None:
                mat[i, j] = float(raw_val)

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#e2e8f0")
    im = ax_heat.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax_heat.set_xticks(range(len(langs)))
    ax_heat.set_yticks(range(len(langs)))
    ax_heat.set_xticklabels([_arabic_plot_utils.ar(l.upper()) for l in langs], fontsize=10)
    ax_heat.set_yticklabels([_arabic_plot_utils.ar(l.upper()) for l in langs], fontsize=10)
    for i in range(len(langs)):
        for j in range(len(langs)):
            if np.isnan(mat[i, j]):
                ax_heat.text(j, i, _arabic_plot_utils.ar("N/A"), ha="center", va="center", fontsize=10, color="#475569")
            else:
                txt_col = "#FFFFFF" if mat[i, j] > 0.55 else "#111827"
                ax_heat.text(j, i, _arabic_plot_utils.ar(f"{mat[i, j]:.2f}"), ha="center", va="center", fontsize=10, color=txt_col)
    ax_heat.set_title(_arabic_plot_utils.ar("Semitic Phonological Distance Matrix"), fontsize=11, fontweight="bold", **ar_kw)
    fig.colorbar(im, ax=ax_heat, label=_arabic_plot_utils.ar("Mean Feature Distance"), fraction=0.046, pad=0.04)

    # Right: Ishtiqaaq Akbar Cohesion vs Monte Carlo Null Distribution
    valid_roots = [
        r for r in ishtiqaaq_roots
        if r.get("active_permutations", 0) >= 2
        and r.get("cohesion_score") is not None
        and r.get("p_value") is not None
        and r.get("null_samples")
    ]
    scored_roots = [r for r in ishtiqaaq_roots if r.get("cohesion_score") is not None]
    if valid_roots:
        null_vals = valid_roots[0]["null_samples"]
        ax_perm.hist(null_vals, bins=min(20, max(6, len(null_vals) // 10)), color="#94a3b8", alpha=0.75, edgecolor="white", label=_arabic_plot_utils.ar("Null Random Roots"))
        colors = ["#dc2626", "#2563eb", "#059669", "#d97706", "#7c3aed"]
        for idx, r in enumerate(valid_roots[:6]):
            col = colors[idx % len(colors)]
            lbl = _arabic_plot_utils.ar(f"{r['root']} (p={r['p_value']:.3f})")
            ax_perm.axvline(float(r["cohesion_score"]), color=col, linewidth=2.0, linestyle="--", label=lbl)
        ax_perm.set_xlabel(_arabic_plot_utils.ar("Mean Pairwise Cosine Cohesion"), fontsize=10)
        ax_perm.set_ylabel(_arabic_plot_utils.ar("Monte Carlo Count"), fontsize=10)
        ax_perm.set_title(_arabic_plot_utils.ar("Ishtiqaaq Akbar Cohesion vs Null"), fontsize=11, fontweight="bold", **ar_kw)
        ax_perm.legend(
            fontsize=9.5,
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0.0,
            frameon=True,
            prop=arabic_fp,
        )
    elif scored_roots:
        roots_lbl = [_arabic_plot_utils.ar(r["root"]) for r in scored_roots[:10]]
        cohesions = [float(r["cohesion_score"]) for r in scored_roots[:10]]
        ax_perm.barh(roots_lbl[::-1], cohesions[::-1], color="#2563eb")
        ax_perm.set_yticklabels(roots_lbl[::-1], fontsize=10, **ar_kw)
        ax_perm.set_xlabel(_arabic_plot_utils.ar("Cohesion Score"), fontsize=10)
        ax_perm.set_title(_arabic_plot_utils.ar("Ishtiqaaq Akbar Root Cohesion"), fontsize=11, fontweight="bold", **ar_kw)
    elif ishtiqaaq_roots:
        root_names = _arabic_plot_utils.ar(" | ".join(str(r["root"]) for r in ishtiqaaq_roots[:6]))
        ax_perm.text(
            0.5,
            0.55,
            _arabic_plot_utils.ar("Insufficient active permutations\n(< 2 active permutations per root)"),
            ha="center",
            va="center",
            fontsize=10,
            color="#475569",
        )
        ax_perm.text(0.5, 0.32, root_names, ha="center", va="center", fontsize=10.5, color="#1e293b", **ar_kw)
        ax_perm.set_xticks([])
        ax_perm.set_yticks([])
        ax_perm.set_title(_arabic_plot_utils.ar("Ishtiqaaq Akbar Test"), fontsize=11, fontweight="bold", **ar_kw)
    else:
        ax_perm.text(0.5, 0.5, _arabic_plot_utils.ar("Cognate Alignment Mode\n(Ishtiqaaq Akbar skipped)"), ha="center", va="center", fontsize=10)
        ax_perm.set_xticks([])
        ax_perm.set_yticks([])
        ax_perm.set_title(_arabic_plot_utils.ar("Ishtiqaaq Akbar Test"), fontsize=11, fontweight="bold")

    fig.tight_layout()
    return _arabic_plot_utils.save_figure_safely(
        fig,
        output_dir,
        filename="preview_chart.png",
        max_bytes=200_000,
        dpi=200,
        pad_inches=0.25,
        stage="lab_comparative_semitic.savefig",
    )


def run(
    ctx: Any,
    *,
    embed_fn: Optional[Callable[[List[str], str, Path], np.ndarray]] = None,
    root_timeout_sec: float = 60.0,
) -> None:
    _configure_blas_threads(ctx)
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

    t_cache_sync_s = 0.0
    t_model_load_s = 0.0
    t_embed_target_s = 0.0
    t_embed_bg_s = 0.0
    t_monte_carlo_s = 0.0
    embedding_device = "none"

    ckpt: Dict[str, Any] = dict(getattr(ctx, "checkpoint", None) or {})
    if not ckpt and (out_dir / "_checkpoint.json").exists():
        try:
            ckpt = json.loads((out_dir / "_checkpoint.json").read_text(encoding="utf-8"))
        except Exception:
            ckpt = {}
    resumed_from_ckpt = (
        ckpt.get("stage") == "embeddings_ready"
        and ckpt.get("mode") == mode
        and ckpt.get("languages") == languages
        and ckpt.get("target_roots") == target_roots
        and ckpt.get("embedding_model") == embedding_model
    )

    if resumed_from_ckpt:
        npz_path = out_dir / "embeddings_cache.npz"
        if not npz_path.exists() and getattr(ctx, "drive_io", None) and hasattr(ctx.drive_io, "download_job_artifact"):
            ctx.drive_io.download_job_artifact("embeddings_cache.npz", npz_path)
        if not npz_path.exists():
            resumed_from_ckpt = False

    if resumed_from_ckpt:
        ctx.report_progress(78, "Melanjutkan dari checkpoint Jalur A & embeddings_cache.npz...")
        loaded_cognates = []
        cognate_matrix_rows = list(ckpt.get("cognate_matrix_rows") or [])
        cognate_summary = dict(ckpt.get("cognate_summary") or {
            "entries_count": 0,
            "pairs_count": 0,
            "mean_similarity": None,
            "language_distance_matrix": {},
            "detected_sound_laws": [],
            "entries": [],
        })
    else:
        ctx.report_progress(8, "Memeriksa tabel kognat dan korpus Turats pada drive_input...")
        loaded_cognates = load_cognate_table(input_dir)
        if not target_roots and not loaded_cognates:
            raise ValueError(
                "Parameter target_roots (1-50 akar Arab) wajib diisi jika tidak ada tabel kognat CSV/TSV/Parquet/JSONL di drive_input."
            )
    if mode == "ishtiqaaq_akbar" and not target_roots:
        raise ValueError("Mode 'ishtiqaaq_akbar' memerlukan parameter target_roots (minimal 1 akar 3-huruf Arab).")

    if not resumed_from_ckpt:
        # Jalur A: Cognate Alignment
        cognate_matrix_rows = []
        cognate_summary = {
            "entries_count": 0,
            "pairs_count": 0,
            "mean_similarity": None,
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
    corpus_records_loaded = int(ckpt.get("corpus_records_loaded") or 0) if resumed_from_ckpt else 0
    embedding_backend = str(ckpt.get("embedding_backend") or "not_run") if resumed_from_ckpt else "not_run"
    min_contexts_per_perm = DEFAULT_MIN_CONTEXTS_PER_PERM
    root_extractor_name = (
        str(ckpt.get("root_extractor") or "classical_morph_stemmer")
        if resumed_from_ckpt
        else ("camel_tools" if _get_camel_root_extractor() is not None else "classical_morph_stemmer")
    )

    if mode in ("ishtiqaaq_akbar", "both"):
        e_target: Optional[np.ndarray] = None
        e_bg: Optional[np.ndarray] = None
        grouped_contexts: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
        perm_counts: Dict[str, int] = {}
        perm_slices: Dict[Tuple[str, str], Tuple[int, int]] = {}

        if resumed_from_ckpt:
            with np.load(out_dir / "embeddings_cache.npz") as npz_data:
                e_target = _l2_normalize_rows(npz_data["e_target"])
                e_bg = _l2_normalize_rows(npz_data["e_bg"])
            grouped_contexts = dict(ckpt.get("grouped_contexts") or {})
            perm_counts = {str(k): int(v) for k, v in (ckpt.get("perm_counts") or {}).items()}
            perm_slices = {
                (str(item["root"]), str(item["perm"])): (int(item["start"]), int(item["end"]))
                for item in (ckpt.get("perm_slices") or [])
            }
            embedding_device = str(ckpt.get("embedding_device") or "unknown")
            t_cache_sync_s = float(ckpt.get("t_cache_sync_s") or 0.0)
            t_model_load_s = float(ckpt.get("t_model_load_s") or 0.0)
            t_embed_target_s = float(ckpt.get("t_embed_target_s") or 0.0)
            t_embed_bg_s = float(ckpt.get("t_embed_bg_s") or 0.0)
        else:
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
                hf_bundle = hf_model_bundle_name(embedding_model)
                hf_synced = False
                if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
                    ctx.report_progress(50, f"Menyinkronkan cache {hf_bundle} (.tar.zst) dari Google Drive...")
                    t_cs0 = time.perf_counter()
                    if hasattr(ctx.drive_io, "sync_hf_model_cache"):
                        hf_synced = bool(ctx.drive_io.sync_hf_model_cache(embedding_model, hf_cache_dir))
                    else:
                        hf_synced = bool(ctx.drive_io.sync_cache_bundle(hf_bundle, hf_cache_dir))
                    t_cache_sync_s = round(time.perf_counter() - t_cs0, 4)

                ctx.report_progress(58, "Mengekstrak konteks permutasi akar (تقاليب الاشتقاق الأكبر)...")
                grouped_contexts, perm_counts, bg_groups = _extract_contexts_from_corpus(
                    corpus_records, target_roots=target_roots
                )

                target_texts: List[str] = []
                target_passage_ids: set[str] = set()
                for root in target_roots:
                    for perm, ctx_list in grouped_contexts.get(root, {}).items():
                        s_idx = len(target_texts)
                        for item in ctx_list:
                            target_texts.append(item["snippet"])
                            if item.get("passage_id"):
                                target_passage_ids.add(str(item["passage_id"]))
                        perm_slices[(root, perm)] = (s_idx, len(target_texts))

                bg_texts = _select_background_pool_texts(
                    corpus_records,
                    bg_groups,
                    max_bg=500,
                    exclude_passage_ids=target_passage_ids,
                )

                ctx.report_progress(
                    70,
                    f"Menghitung GPU batch embedding ({len(target_texts)} segmen akar + {len(bg_texts)} segmen background)...",
                )
                e_target, e_bg, embedding_backend, embedding_device, t_model_load_s, t_embed_target_s, t_embed_bg_s = (
                    _embed_target_and_bg(
                        target_texts=target_texts,
                        bg_texts=bg_texts,
                        model_name=embedding_model,
                        hf_cache_dir=hf_cache_dir,
                        embed_fn=embed_fn,
                    )
                )

                if (
                    not hf_synced
                    and embedding_backend.startswith("bge_m3_gpu:")
                    and getattr(ctx, "cache_hf_to_drive", False)
                    and getattr(ctx, "drive_io", None)
                    and hf_cache_dir.exists()
                    and any(hf_cache_dir.rglob("*"))
                ):
                    if hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
                        ctx.drive_io.upload_hf_model_cache_atomic(embedding_model, hf_cache_dir)
                    else:
                        ctx.drive_io.upload_cache_bundle_atomic(hf_bundle, hf_cache_dir)

                # Save embeddings_cache.npz + _checkpoint.json right after Jalur A + embedding phase
                npz_path = out_dir / "embeddings_cache.npz"
                np.savez_compressed(npz_path, e_target=e_target, e_bg=e_bg)
                if getattr(ctx, "drive_io", None) and hasattr(ctx.drive_io, "upload_job_artifact"):
                    try:
                        ctx.drive_io.upload_job_artifact(npz_path, name="embeddings_cache.npz")
                    except Exception:
                        pass
                ckpt_payload: Dict[str, Any] = {
                    "stage": "embeddings_ready",
                    "mode": mode,
                    "languages": languages,
                    "target_roots": target_roots,
                    "embedding_model": embedding_model,
                    "embedding_backend": embedding_backend,
                    "embedding_device": embedding_device,
                    "root_extractor": root_extractor_name,
                    "corpus_records_loaded": corpus_records_loaded,
                    "t_cache_sync_s": t_cache_sync_s,
                    "t_model_load_s": t_model_load_s,
                    "t_embed_target_s": t_embed_target_s,
                    "t_embed_bg_s": t_embed_bg_s,
                    "cognate_matrix_rows": cognate_matrix_rows,
                    "cognate_summary": cognate_summary,
                    "grouped_contexts": grouped_contexts,
                    "perm_counts": perm_counts,
                    "perm_slices": [
                        {"root": r_k, "perm": p_k, "start": s_i, "end": e_i}
                        for (r_k, p_k), (s_i, e_i) in perm_slices.items()
                    ],
                }
                try:
                    (out_dir / "_checkpoint.json").write_text(
                        json.dumps(ckpt_payload, ensure_ascii=False), encoding="utf-8"
                    )
                except OSError:
                    pass
                if callable(getattr(ctx, "save_checkpoint", None)):
                    ctx.save_checkpoint(ckpt_payload)

        if e_target is not None and e_bg is not None:
            dim = e_target.shape[1] if e_target.ndim == 2 and e_target.size else (e_bg.shape[1] if e_bg.ndim == 2 and e_bg.size else 16)
            ctx.report_progress(
                82,
                f"Background pool siap (E_bg: {e_bg.shape[0]} segmen, dim={dim}) — menjalankan Monte Carlo tervektorisasi ({n_permutations} iterasi)...",
            )

            # Precompute L2-normalized permutation centroids ONCE before Monte Carlo loop
            precomputed_roots: List[Tuple[str, List[str], List[Dict[str, Any]], np.ndarray]] = []
            for root in target_roots:
                perms = generate_root_permutations(root)
                if not perms:
                    precomputed_roots.append((root, [], [], np.zeros((0, dim), dtype=np.float32)))
                    continue
                active_centroids: List[np.ndarray] = []
                perm_details: List[Dict[str, Any]] = []
                for perm in perms:
                    s_idx, e_idx = perm_slices.get((root, perm), (0, 0))
                    n_ctx = e_idx - s_idx
                    ctx_items = grouped_contexts.get(root, {}).get(perm, [])
                    occ_count = int(perm_counts.get(perm, 0))
                    rep_cit = ctx_items[0]["citation"] if ctx_items else ""
                    rep_snip = ctx_items[0]["snippet"][:220] if ctx_items else ""
                    included = n_ctx >= min_contexts_per_perm
                    if included:
                        active_centroids.append(e_target[s_idx:e_idx].mean(axis=0))
                    perm_details.append(
                        {
                            "permutation": perm,
                            "occurrence_count": occ_count,
                            "contexts_embedded": n_ctx,
                            "included_in_cohesion": included,
                            "representative_citation": rep_cit,
                            "representative_snippet": rep_snip,
                        }
                    )
                centroid_mat = (
                    _l2_normalize_rows(np.vstack(active_centroids))
                    if active_centroids
                    else np.zeros((0, dim), dtype=np.float32)
                )
                precomputed_roots.append((root, perms, perm_details, centroid_mat))

            t_mc_all0 = time.perf_counter()
            n_roots = len(precomputed_roots)
            for r_idx, (root, perms, perm_details, centroid_mat) in enumerate(precomputed_roots):
                pct = 94 if n_roots <= 1 else 85 + int(round(9.0 * r_idx / (n_roots - 1)))
                if not perms:
                    ishtiqaaq_roots_summary.append(
                        {
                            "root": root,
                            "status": "skipped_non_triliteral",
                            "permutations_generated": 0,
                            "active_permutations": 0,
                            "cohesion_score": None,
                            "null_mean": None,
                            "null_std": None,
                            "z_score": None,
                            "cohens_d": None,
                            "p_value": None,
                            "significant_05": False,
                            "elapsed_ms": 0.0,
                            "permutations": [],
                        }
                    )
                    ctx.report_progress(pct, f"Monte Carlo akar '{root}' dilewati (non-triliteral, 0.0 ms).")
                    continue

                mc = run_monte_carlo_cohesion_test(
                    centroid_mat,
                    e_bg,
                    n_permutations=n_permutations,
                    seed=20261213 + r_idx,
                    timeout_sec=root_timeout_sec,
                    root_label=root,
                )
                root_status = str(
                    mc.get("status")
                    or ("insufficient_data" if mc["active_permutations"] < 2 else "evaluated")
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
                        "status": root_status,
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
                        "elapsed_ms": mc["elapsed_ms"],
                        "representative_citation": best_cit,
                        "null_samples": mc["null_samples"],
                        "permutations": perm_details,
                    }
                )
                p_str = f"p={mc['p_value']:.4f}" if mc["p_value"] is not None else "status=insufficient_data"
                ctx.report_progress(
                    pct,
                    f"Monte Carlo akar {r_idx + 1}/{n_roots} '{root}' selesai ({mc['elapsed_ms']:.1f} ms, {p_str}).",
                )
            t_monte_carlo_s = round(time.perf_counter() - t_mc_all0, 4)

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
        "cognate_status_a": "",
        "cognate_status_b": "",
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
        "embedding_device": embedding_device,
        "t_cache_sync_s": t_cache_sync_s,
        "t_model_load_s": t_model_load_s,
        "t_embed_target_s": t_embed_target_s,
        "t_embed_bg_s": t_embed_bg_s,
        "t_monte_carlo_s": t_monte_carlo_s,
        "timings": {
            "t_cache_sync_s": t_cache_sync_s,
            "t_model_load_s": t_model_load_s,
            "t_embed_target_s": t_embed_target_s,
            "t_embed_bg_s": t_embed_bg_s,
            "t_monte_carlo_s": t_monte_carlo_s,
        },
        "root_extractor": root_extractor_name,
        "min_contexts_per_perm": min_contexts_per_perm,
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

    ctx.report_progress(95, "Merender preview_chart.png, report.pdf, dan SUMMARY_FOR_GEMINI.md...")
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
            sig = "YES" if r.get("significant_05") else ("N/A" if r.get("status") != "evaluated" else "no")
            cit = r.get("representative_citation") or "-"
            coh_s = f"{r['cohesion_score']:.4f}" if r.get("cohesion_score") is not None else "N/A"
            z_s = f"{r['z_score']:.3f}" if r.get("z_score") is not None else "N/A"
            d_s = f"{r['cohens_d']:.3f}" if r.get("cohens_d") is not None else "N/A"
            p_s = f"{r['p_value']:.4f}" if r.get("p_value") is not None else "N/A"
            pval_table_lines.append(
                f"| `{r['root']}` | {r['active_permutations']} | {coh_s} | "
                f"{z_s} | {d_s} | {p_s} | {sig} | {cit} |"
            )
            highlights.append(
                f"Ishtiqāq Akbar `{r['root']}`: status={r.get('status')}, active_perms={r['active_permutations']}, "
                f"cohesion={coh_s}, z={z_s}, p={p_s} ({sig})."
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
    ctx.report_progress(98, "Meja H (lab_comparative_semitic) selesai.")
