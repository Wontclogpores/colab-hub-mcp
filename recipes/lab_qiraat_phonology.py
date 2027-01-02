"""Zone 3 Recipe (Turats — Meja J): Qirāʾāt Acoustic Phonology & Classical Lahajāt Cartography."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import wave
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arabic_text import normalize_arabic_orthography, strip_tashkil
from corpus_loader import load_corpus_records, sanitize_turats_text
try:
    from plot_utils import (
        adjust_map_labels,
        apply_text_halo,
        ar,
        configure_arabic_matplotlib,
        log_plot_failure,
        save_figure_safely,
    )
except ImportError:
    from runner.plot_utils import (
        adjust_map_labels,
        apply_text_halo,
        ar,
        configure_arabic_matplotlib,
        log_plot_failure,
        save_figure_safely,
    )
from reporting import (
    configure_matplotlib_arabic_font,
    format_arabic_label,
    render_report_pdf,
    save_preview_chart,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv, resolve_constraints_path, run_worker_subprocess

try:
    from lab_acoustic_phonetics import AUDIO_EXTS as _MEJA_B_AUDIO_EXTS
    from lab_acoustic_phonetics import format_textgrid
except Exception:  # pragma: no cover - defensive fallback if loaded in isolation
    _MEJA_B_AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus")

    def format_textgrid(
        duration_sec: float,
        interval_tiers: Dict[str, List[Tuple[float, float, str]]],
        point_tiers: Optional[Dict[str, List[Tuple[float, str]]]] = None,
    ) -> str:
        dur = max(0.001, float(duration_sec))
        p_tiers = point_tiers or {}
        lines = [
            'File type = "ooTextFile"',
            'Object class = "TextGrid"',
            "",
            "xmin = 0.000000",
            f"xmax = {dur:.6f}",
            "tiers? <exists>",
            f"size = {len(interval_tiers) + len(p_tiers)}",
            "item []:",
        ]
        idx = 1
        for tname, raw_ints in interval_tiers.items():
            cleaned = [(max(0.0, float(s)), min(dur, float(e)), str(lbl)) for s, e, lbl in raw_ints if e > s]
            if not cleaned:
                cleaned = [(0.0, dur, "")]
            lines.extend(
                [
                    f"    item [{idx}]:",
                    '        class = "IntervalTier"',
                    f'        name = "{tname}"',
                    "        xmin = 0.000000",
                    f"        xmax = {dur:.6f}",
                    f"        intervals: size = {len(cleaned)}",
                ]
            )
            for i, (s, e, lbl) in enumerate(cleaned, start=1):
                lines.extend(
                    [
                        f"        intervals [{i}]:",
                        f"            xmin = {s:.6f}",
                        f"            xmax = {e:.6f}",
                        f'            text = "{lbl}"',
                    ]
                )
            idx += 1
        return "\n".join(lines) + "\n"


RECIPE_META = {
    "name": "lab_qiraat_phonology",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
VALID_MODES = ("audio_qiraat", "text_lahajat", "both")
VALID_PHENOMENA = ("imalah", "madd", "idgham", "tashil")
DEFAULT_PHENOMENA = ["imalah", "madd"]
DEFAULT_TRIBES: List[str] = [
    "حجاز",
    "تميم",
    "هذيل",
    "طيئ",
    "أسد",
    "قيس",
    "ربيعة",
    "يمن",
    "أزد",
    "بكر",
    "عقيل",
    "قريش",
    "كنانة",
    "ثقيف",
    "خزاعة",
    "كلب",
    "قضاعة",
    "عبد القيس",
    "غطفان",
    "هوازن",
    "سليم",
    "أهل العالية",
    "أهل مكة",
    "أهل المدينة",
    "أهل الحرمين",
    "تغلب",
    "ضبة",
    "أهل البادية",
]
DEFAULT_MAX_PASSAGES = 5000
MIN_MAX_PASSAGES = 100
MAX_MAX_PASSAGES = 50000

CANONICAL_MADD_HARAKAT: Tuple[int, ...] = (1, 2, 4, 5, 6)
MADD_CLASS_LABELS: Dict[int, Tuple[str, str]] = {
    1: ("harakah", "حركة (قصير)"),
    2: ("qasr_2", "مد طبيعي / قصر (2)"),
    4: ("tawassut_4", "توسط (4)"),
    5: ("fuwayq_5", "فويق التوسط (5)"),
    6: ("ishba_6", "إشباع / مد لازم (6)"),
}

RIWAYAH_STEM_HINTS: Dict[str, str] = {
    "hafs": "حفص",
    "warsh": "ورش",
    "kisai": "الكسائي",
    "kisaei": "الكسائي",
    "hamzah": "حمزة",
    "hamza": "حمزة",
    "qalun": "قالون",
    "qaloon": "قالون",
    "abu_amr": "أبو عمرو",
    "abuamr": "أبو عمرو",
    "shubah": "شعبة",
    "shuba": "شعبة",
    "khalaf": "خلف",
    "susi": "السوسي",
    "duri": "الدوري",
    "ibn_kathir": "ابن كثير",
    "ibn_amir": "ابن عامر",
}

# Classical Arabian Peninsula tribal approximate coordinates (lon, lat) & region
CLASSICAL_TRIBE_GEO: Dict[str, Dict[str, Any]] = {
    "حجاز": {
        "lon": 39.8,
        "lat": 22.8,
        "region": "West Arabia (Ḥijāz)",
        "aliases": ["حجاز", "الحجاز", "حجازي", "حجازيون", "حجازيين", "الحجازيون", "الحجازيين", "الحجازية", "اهل الحجاز", "بنو الحجاز"],
    },
    "تميم": {
        "lon": 45.8,
        "lat": 25.8,
        "region": "Central-East Najd & Yamāmah",
        "aliases": ["تميم", "بني تميم", "بنو تميم", "التميميون", "التميميين", "تميميون", "تميميين", "تميمية", "التميمية"],
    },
    "هذيل": {
        "lon": 40.5,
        "lat": 21.3,
        "region": "Sarāt / East of Makkah",
        "aliases": ["هذيل", "الهذليون", "الهذليين", "هذليون", "هذليين", "الهذلية", "هذلية", "بني هذيل", "بنو هذيل"],
    },
    "طيئ": {
        "lon": 41.7,
        "lat": 27.5,
        "region": "Jabalay Ṭayyiʾ (Ḥāʾil)",
        "aliases": ["طيئ", "طيء", "الطائيون", "الطائيين", "طائيون", "الطائية", "طائية", "بني طيئ", "بنو طيئ"],
    },
    "أسد": {
        "lon": 43.6,
        "lat": 26.8,
        "region": "North-Central Najd (Qaṣīm)",
        "aliases": ["أسد", "اسد", "بني اسد", "بنو اسد", "الاسديون", "الاسديين", "اسديون", "اسديين", "الاسدية"],
    },
    "قيس": {
        "lon": 42.2,
        "lat": 23.8,
        "region": "Upper Najd (Qays ʿAylān)",
        "aliases": ["قيس", "قيس عيلان", "القيسيون", "القيسيين", "قيسيون", "قيسيين", "القيسية", "قيسية", "بني قيس", "بنو قيس"],
    },
    "ربيعة": {
        "lon": 47.5,
        "lat": 26.5,
        "region": "East Arabia & Baḥrayn",
        "aliases": ["ربيعة", "بني ربيعة", "بنو ربيعة", "الربعيون", "الربعيين", "الربعية"],
    },
    "يمن": {
        "lon": 44.2,
        "lat": 15.4,
        "region": "South Arabia (Yemen / Ḥimyar)",
        "aliases": ["يمن", "اليمن", "اهل اليمن", "اليمانيون", "اليمانيين", "حمير", "الحميرية"],
    },
    "أزد": {
        "lon": 42.5,
        "lat": 18.6,
        "region": "ʿAsīr Sarāh & Oman",
        "aliases": ["أزد", "ازد", "الازد", "الازديون", "الازديين", "الازدية", "ازد شنوءة", "شنوءة"],
    },
    "بكر": {
        "lon": 46.8,
        "lat": 28.2,
        "region": "Northeast Arabia (Yamāmah–Baṣrah)",
        "aliases": ["بكر", "بكر بن وائل", "بني بكر", "بنو بكر", "البكريون", "البكريين", "البكرية", "شيبان", "بني شيبان"],
    },
    "عقيل": {
        "lon": 43.0,
        "lat": 24.4,
        "region": "Najd & Yamāmah (Banū ʿUqayl)",
        "aliases": ["عقيل", "بني عقيل", "بنو عقيل", "العقيليون", "العقيليين", "العقيلية"],
    },
    "قريش": {
        "lon": 39.82,
        "lat": 21.42,
        "region": "Makkah (Quraysh)",
        "aliases": ["قريش", "القرشيون", "القرشيين", "القرشية", "بني قريش"],
    },
    "كنانة": {
        "lon": 39.4,
        "lat": 21.8,
        "region": "Tihāmah & Coastal Ḥijāz",
        "aliases": ["كنانة", "بني كنانة", "بنو كنانة", "الكنانيون", "الكنانيين", "الكنانية"],
    },
    "ثقيف": {
        "lon": 40.42,
        "lat": 21.27,
        "region": "Ṭāʾif (Thaqīf)",
        "aliases": ["ثقيف", "الثقفيون", "الثقفيين", "الثقفية", "بني ثقيف"],
    },
    "خزاعة": {
        "lon": 39.55,
        "lat": 21.65,
        "region": "Makkah Environs (Khuzāʿah)",
        "aliases": ["خزاعة", "الخزاعيون", "الخزاعيين", "الخزاعية", "بني خزاعة"],
    },
    "كلب": {
        "lon": 38.5,
        "lat": 29.8,
        "region": "Dūmat al-Jandal & North Arabia",
        "aliases": ["كلب", "بني كلب", "بنو كلب", "الكلبيون", "الكلبيين", "الكلبية"],
    },
    "قضاعة": {
        "lon": 37.2,
        "lat": 28.0,
        "region": "Northwest Arabia (Quḍāʿah)",
        "aliases": ["قضاعة", "القضاعيون", "القضاعيين", "القضاعية"],
    },
    "عبد القيس": {
        "lon": 49.6,
        "lat": 25.4,
        "region": "Al-Aḥsāʾ & Baḥrayn (ʿAbd al-Qays)",
        "aliases": ["عبد القيس", "بني عبد القيس", "بنو عبد القيس"],
    },
    "غطفان": {
        "lon": 41.2,
        "lat": 25.2,
        "region": "North-Central Najd (Ghaṭafān)",
        "aliases": ["غطفان", "الغطفانيون", "الغطفانيين", "الغطفانية"],
    },
    "هوازن": {
        "lon": 41.0,
        "lat": 21.8,
        "region": "East of Ṭāʾif (Hawāzin)",
        "aliases": ["هوازن", "الهوازنيون", "الهوازنية"],
    },
    "سليم": {
        "lon": 40.6,
        "lat": 23.2,
        "region": "Ḥarrat Banī Sulaym (Ḥijāz–Najd)",
        "aliases": ["سليم", "بني سليم", "بنو سليم", "السلميون", "السلميين"],
    },
    "أهل العالية": {
        "lon": 41.5,
        "lat": 23.6,
        "region": "Upper Najd (ʿĀliyat Najd)",
        "aliases": ["أهل العالية", "اهل العالية", "لغة العالية", "لهجة العالية", "عالية نجد"],
    },
    "أهل مكة": {
        "lon": 39.85,
        "lat": 21.4,
        "region": "Makkah al-Mukarramah",
        "aliases": ["أهل مكة", "اهل مكة", "المكيون", "المكيين"],
    },
    "أهل المدينة": {
        "lon": 39.61,
        "lat": 24.47,
        "region": "al-Madīnah al-Munawwarah",
        "aliases": ["أهل المدينة", "اهل المدينة", "المدنيون", "المدنيين", "الأنصار", "الانصار"],
    },
    "أهل الحرمين": {
        "lon": 39.7,
        "lat": 22.9,
        "region": "Makkah & Madīnah (al-Ḥaramayn)",
        "aliases": ["أهل الحرمين", "اهل الحرمين"],
    },
    "تغلب": {
        "lon": 44.0,
        "lat": 30.5,
        "region": "Jazīrah & Lower Euphrates (Taghlib)",
        "aliases": ["تغلب", "بني تغلب", "بنو تغلب", "التغلبيون", "التغلبيين"],
    },
    "ضبة": {
        "lon": 45.2,
        "lat": 26.2,
        "region": "Central Najd (Ḍabbah)",
        "aliases": ["ضبة", "بني ضبة", "بنو ضبة", "الضبيون"],
    },
    "أهل البادية": {
        "lon": 42.8,
        "lat": 24.9,
        "region": "Interior Bedouin Dialects",
        "aliases": ["أهل البادية", "اهل البادية", "لغة البادية", "لهجة البادية"],
    },
}

# Simplified schematic coastline polygon of the Arabian Peninsula (lon, lat)
ARABIA_COASTLINE: List[Tuple[float, float]] = [
    (34.9, 29.5),  # Gulf of Aqaba
    (36.2, 26.5),  # Northern Red Sea
    (38.4, 24.0),  # Yanbu
    (39.2, 21.5),  # Jeddah
    (41.2, 18.2),  # Qunfudhah / Asir coast
    (43.3, 12.7),  # Bab al-Mandab
    (45.0, 12.8),  # Aden
    (49.5, 14.8),  # Hadramawt
    (54.0, 17.0),  # Dhofar
    (59.8, 22.5),  # Ras al-Hadd (Oman)
    (56.4, 26.2),  # Strait of Hormuz
    (54.4, 24.4),  # Abu Dhabi
    (51.5, 25.3),  # Qatar
    (50.1, 26.4),  # Qatif / Bahrain
    (48.0, 29.4),  # Kuwait / Basrah head
    (44.5, 31.2),  # Euphrates desert fringe
    (39.0, 31.8),  # Northern Syrian desert fringe
    (35.8, 30.2),  # Ma'an / Tabuk
    (34.9, 29.5),  # Close loop
]

# Classical Arabic dialectological phenomena definitions (normalized patterns)
LAHAJAT_PHENOMENA_SPECS: Dict[str, Dict[str, Any]] = {
    "imalah": {
        "arabic": "إمالة",
        "patterns": [
            r"امال[ةه]",
            r"[يت]ميل(?:ون|ان)?",
            r"امال(?:وا|ت)?",
            r"ممال[ةه]?",
            r"تقليل",
            r"بين بين",
        ],
    },
    "hamz_tahqiq_tashil": {
        "arabic": "تحقيق/تسهيل الهمز",
        "patterns": [
            r"(?<![\u0621-\u064A])(?:ال|ب|لل|و|ف)?همز[ةه]?(?![\u0621-\u064A])",
            r"تحقيق\s+الهمز[ةه]?",
            r"تسهيل\s+الهمز[ةه]?",
            r"تخفيف\s+الهمز[ةه]?",
            r"ترك\s+الهمز[ةه]?",
            r"سكون\s+الهمز[ةه]?",
            r"تليين\s+الهمز[ةه]?",
            r"ابدال\s+الهمز[ةه]?",
            r"(?:لا\s+)?[يت]همز(?:ون|وا|ها|ه)?",
            r"همز(?:وا|ها|ه)?",
            r"مهموز[ةه]?",
            r"اشتر[ءؤ]وا",
            r"استهز[ءؤ]وا",
            r"مستهز[ءؤ]ون",
        ],
    },
    "ananah": {
        "arabic": "عنعنة",
        "patterns": [
            r"عنعن[ةه]",
            r"يعنعن(?:ون)?",
            r"(?:قلب|ابدال|جعل) الهمز[ةه]? عينا",
            r"يجعلون الهمز[ةه]? عينا",
            r"عين(?:ا)? مكان الهمز",
        ],
    },
    "kaskasah": {
        "arabic": "كسكسة",
        "patterns": [
            r"كسكس[ةه]",
            r"يكسكس(?:ون)?",
            r"كاف المؤنث سينا",
            r"الحاق السين",
            r"ابدال الكاف سينا",
        ],
    },
    "kashkashah": {
        "arabic": "كشكشة",
        "patterns": [
            r"كشكش[ةه]",
            r"يكشكش(?:ون)?",
            r"كاف المؤنث شينا",
            r"الحاق الشين",
            r"شين(?:ا)? مكان الكاف",
            r"ابدال الكاف شينا",
            r"يجعلون مكان الكاف شينا",
        ],
    },
    "tamtamaniyyah": {
        "arabic": "طمطمانية",
        "patterns": [
            r"طمطماني[ةه]",
            r"لام التعريف ميما",
            r"ابدال اللام ميما",
            r"ليس من امبر",
            r"امصيام",
        ],
    },
    "fakhfakhah": {
        "arabic": "فخفخة",
        "patterns": [
            r"فخفخ[ةه]",
            r"فحفح[ةه]",
            r"(?:قلب|ابدال|جعل) الحاء عينا",
            r"عتى (?:بدل|مكان|في) حتى",
        ],
    },
    "istibdal": {
        "arabic": "استبدال/إبدال",
        "patterns": [
            r"استبدال",
            r"ابدال",
            r"[يت]بدل(?:ون|وا)?",
            r"[يت]قلب(?:ون|وا)?",
            r"عجعج[ةه]",
            r"شنشن[ةه]",
            r"استنطاء",
            r"وتم",
        ],
    },
    "idgham": {
        "arabic": "إدغام",
        "patterns": [
            r"ادغام",
            r"[يت]دغم(?:ون|وا|ها|ه)?",
            r"ادغم(?:وا|ت)?",
            r"مدغم[ةه]?",
            r"فك\s+(?:ال)?ادغام",
            r"اظهار",
            r"تشديد",
            r"[يت]شدد(?:ون|وا|ها|ه)?",
            r"شدد(?:وا|ت)?",
            r"مشدد[ةه]?",
        ],
    },
    "itba_harakat": {
        "arabic": "إتباع الحركات",
        "patterns": [
            r"(?<![\u0621-\u064A])(?:ال|ب)?اتباع(?:ا)?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])(?:[يت]تبع(?:ون|وا|ها|ه)?|اتبع(?:وا|ت|ها|ه)?)\s+(?:ال)?(?:كسر[ةه]?|ضم[ةه]?|فتح[ةه]?|حرك[ةه]?|\S+\s+(?:ال)?(?:كسر[ةه]?|ضم[ةه]?|فتح[ةه]?))",
            r"(?<![\u0621-\u064A])(?:كسر|ضم|فتح)(?:وا|ت)?\s+\S+(?:\s+\S+)?\s+(?:ل|لاتباع|تبعا\s+ل|لمجاور[ةه])(?:كسر[ةه]?|ضم[ةه]?|فتح[ةه]?|حرك[ةه]?)",
            r"تجانس\s+الحركات",
        ],
    },
    "iskan_takhfif": {
        "arabic": "إسكان وتخفيف/تثقيل",
        "patterns": [
            r"(?<![\u0621-\u064A])(?:اسكان|تسكين)(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])(?:[وبلف])?سكون(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])[يت]سكن(?:ون|وا)?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])ساكن[ةه]?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])(?:ال|ب|لل)?تخفيف(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])مخفف[ةه]?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])[يت]خفف(?:ون|وا)?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])(?:ال|ب|لل)?تثقيل(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])مثقل[ةه]?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])[يت]ثقل(?:ون|وا)?(?![\u0621-\u064A])",
            r"(?<![\u0621-\u064A])(?:ال)?تحريك(?![\u0621-\u064A])",
        ],
    },
}

MAX_CUE_PROXIMITY_WORDS = 8

_AR_BOUND_L = r"(?<![\u0621-\u064A])"
_AR_BOUND_R = r"(?![\u0621-\u064A])"

ATTRIBUTION_CUE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("في لغة", r"في\s+لغ[ةه]"),
    ("لغة", rf"{_AR_BOUND_L}(?:[وفبل])?لغ[ةه]{_AR_BOUND_R}"),
    ("لغات", rf"{_AR_BOUND_L}(?:[وفبل])?لغات{_AR_BOUND_R}"),
    ("لهجة", rf"{_AR_BOUND_L}(?:[وفبل])?لهج(?:[ةه]|ات){_AR_BOUND_R}"),
    ("في كلام", rf"في\s+كلام|{_AR_BOUND_L}كلامه[ما]?{_AR_BOUND_R}"),
    ("تقول/يقولون", rf"{_AR_BOUND_L}(?:[وف])?(?:تقول|يقولون|يقولوا){_AR_BOUND_R}"),
    ("يقرؤون/قراءة", rf"{_AR_BOUND_L}(?:[وفبل])?(?:قراء[ةه]|قراءات|يقر[اأؤء]ون|قر[اأ](?:وا)?|تقر[اأ]){_AR_BOUND_R}"),
    ("تميل/يميلون", rf"{_AR_BOUND_L}(?:[وف])?(?:تميل|يميلون|يميلوا|امال|امالوا|امال[ةه]){_AR_BOUND_R}"),
    ("تهمز/يهمزون", rf"{_AR_BOUND_L}(?:لا\s+يهمزون|(?:[وف])?(?:تهمز|يهمزون|يهمزوا|يهمز|يحققون|يسهلون|تسهل|تسهيل)){_AR_BOUND_R}"),
    ("تبدل/تقلب", rf"{_AR_BOUND_L}(?:[وف])?(?:تبدل|يبدلون|يبدلوا|يبدل|تقلب|يقلبون|يقلبوا|يقلب|تجعل|يجعلون|ابدال){_AR_BOUND_R}"),
    ("تدغم/يدغمون", rf"{_AR_BOUND_L}(?:[وف])?(?:تدغم|يدغمون|يدغموا|يدغم|ادغام|يظهرون|يكسرون|يكسر|يسكنون|يسكن|يفتحون|يفتح|يضمون|يضم|يشددون|يشدد|يخففون|يخفف|يثقلون|يثقل|يختارون|اتباع){_AR_BOUND_R}"),
)

# Secondary prepositional cue ('عند') valid ONLY when paired with an explicit phonological phenomenon in the same clause
_SECONDARY_IND_CUE_RE = re.compile(rf"{_AR_BOUND_L}(?:[وف])?عند{_AR_BOUND_R}")

# Canonical Qira'at 7/10/14 Imams, Rawis, and major Al-Muhtasab Qurra'
CLASSICAL_QURRA_SPECS: Dict[str, Dict[str, Any]] = {
    "نافع": {"aliases": ["نافع", "نافع المدني"], "ambiguous_aliases": ["نافع"]},
    "ابن كثير": {"aliases": ["ابن كثير", "ابن كثير المكي"], "ambiguous": False},
    "أبو عمرو": {
        "aliases": ["ابو عمرو", "ابي عمرو", "ابا عمرو", "ابو عمرو بن العلاء", "ابي عمرو بن العلاء", "ابو عمرو البصري"],
        "ambiguous_aliases": ["ابو عمرو", "ابي عمرو", "ابا عمرو"],
    },
    "ابن عامر": {"aliases": ["ابن عامر", "ابن عامر الشامي"], "ambiguous": False},
    "عاصم": {"aliases": ["عاصم", "عاصم بن ابي النجود", "عاصم الكوفي"], "ambiguous": True},
    "حمزة": {"aliases": ["حمزة", "حمزة الزيات", "حمزة الكوفي"], "ambiguous": False},
    "الكسائي": {"aliases": ["الكسائي", "علي بن حمزة الكسائي"], "ambiguous": False},
    "أبو جعفر": {"aliases": ["ابو جعفر", "ابي جعفر", "ابا جعفر", "ابو جعفر المدني"], "ambiguous": False},
    "يعقوب": {"aliases": ["يعقوب", "يعقوب الحضرمي"], "ambiguous": True},
    "خلف": {"aliases": ["خلف", "خلف البزار", "خلف العاشر"], "ambiguous": True},
    "الحسن البصري": {"aliases": ["الحسن البصري", "الحسن"], "ambiguous_aliases": ["الحسن"]},
    "ابن محيصن": {"aliases": ["ابن محيصن"], "ambiguous": False},
    "يحيى اليزيدي": {"aliases": ["يحيى اليزيدي", "اليزيدي"], "ambiguous": False},
    "الأعمش": {"aliases": ["الاعمش"], "ambiguous": False},
    "قالون": {"aliases": ["قالون"], "ambiguous": False},
    "ورش": {"aliases": ["ورش"], "ambiguous": False},
    "البزي": {"aliases": ["البزي"], "ambiguous": False},
    "قنبل": {"aliases": ["قنبل"], "ambiguous": False},
    "الدوري": {"aliases": ["الدوري"], "ambiguous": False},
    "السوسي": {"aliases": ["السوسي"], "ambiguous": False},
    "هشام": {"aliases": ["هشام", "هشام بن عمار"], "ambiguous_aliases": ["هشام"]},
    "ابن ذكوان": {"aliases": ["ابن ذكوان"], "ambiguous": False},
    "شعبة": {"aliases": ["شعبة", "ابو بكر بن عياش"], "ambiguous_aliases": ["شعبة"]},
    "حفص": {"aliases": ["حفص", "حفص بن سليمان"], "ambiguous_aliases": ["حفص"]},
    "خلاد": {"aliases": ["خلاد"], "ambiguous": False},
    "أبو الحارث": {"aliases": ["ابو الحارث", "ابي الحارث"], "ambiguous": False},
    "ابن وردان": {"aliases": ["ابن وردان"], "ambiguous": False},
    "ابن جماز": {"aliases": ["ابن جماز"], "ambiguous": False},
    "رويس": {"aliases": ["رويس"], "ambiguous": False},
    "روح": {"aliases": ["روح", "روح بن عبد المؤمن"], "ambiguous_aliases": ["روح"]},
    "إسحاق الوراق": {"aliases": ["اسحاق الوراق"], "ambiguous": False},
    "إدريس الحداد": {"aliases": ["ادريس الحداد"], "ambiguous": False},
    "ابن مجاهد": {"aliases": ["ابن مجاهد"], "ambiguous": False},
    "زيد بن علي": {"aliases": ["زيد بن علي"], "ambiguous": False},
    "ابن مسعود": {"aliases": ["ابن مسعود", "عبد الله بن مسعود"], "ambiguous": False},
    "أبي بن كعب": {"aliases": ["ابي بن كعب"], "ambiguous": False},
    "ابن عباس": {"aliases": ["ابن عباس"], "ambiguous": False},
    "مجاهد": {"aliases": ["مجاهد"], "ambiguous": True},
    "قتادة": {"aliases": ["قتادة"], "ambiguous": False},
    "عكرمة": {"aliases": ["عكرمة"], "ambiguous": False},
    "أبو السمال": {"aliases": ["ابو السمال", "ابي السمال"], "ambiguous": False},
    "ابن أبي عبلة": {"aliases": ["ابن ابي عبلة"], "ambiguous": False},
    "طلحة بن مصرف": {"aliases": ["طلحة بن مصرف", "طلحة"], "ambiguous_aliases": ["طلحة"]},
    "عيسى بن عمر": {"aliases": ["عيسى بن عمر", "عيسى الثقفي"], "ambiguous": False},
    "أبو حيوة": {"aliases": ["ابو حيوة", "ابي حيوة"], "ambiguous": False},
    "الزهري": {"aliases": ["الزهري"], "ambiguous": False},
    "الأشهب العقيلي": {"aliases": ["الاشهب العقيلي"], "ambiguous": False},
    "المفضل": {"aliases": ["المفضل", "المفضل الضبي"], "ambiguous_aliases": ["المفضل"]},
}

_QIRAAT_ATTR_CUE_RE = re.compile(
    rf"{_AR_BOUND_L}(?:[وفب])?(?:قرا|قراء[ةه]|قراءات|يقر[اأؤء](?:ون)?|تقرا|روي|روى|رواي[ةه]|"
    r"القراء|مقرئ|امال(?:وا|ت|[ةه])?|يميل|ادغام|ادغم|يدغم|تسهيل|سهل|همز[ةه]?|ورش|قالون|اختار|مذهب)"
    rf"{_AR_BOUND_R}"
)
_ABU_AMR_NON_QARI_RE = re.compile(
    rf"{_AR_BOUND_L}(?:[وفبل])?(?:ابو|ابي|ابا)\s+عمرو\s+(?:الشيباني|الزاهد|الاوزاعي|بن\s+الصلاح|بن\s+الحاجب|الجرمي|الداني|الكندي|التغلبي|المعافري){_AR_BOUND_R}"
)
_NAFI_ADJECTIVE_PRE_RE = re.compile(
    rf"{_AR_BOUND_L}(?:علم|كتاب|باب|فصل|بحث|شيء|عمل|دواء|امر|قول|كلام|مختصر|شرح|درس|فن|طعام|شراب|مطر|غيث|ماء|خبر|راي|نصح|وهو|هو|هذا|ذلك|غير|ليس)\s+نافع{_AR_BOUND_R}"
)
_NAFI_TANWIN_RAW_RE = re.compile(r"نَ?افِع[\u064B\u064C\u064D]")
_NAFI_STRICT_QIRAAT_VERB_RE = re.compile(
    rf"{_AR_BOUND_L}(?:[وفب])?(?:قرا|قراء[ةه]|قراءات|يقر[اأؤء](?:ون)?|تقرا|رواي[ةه]|ورش|قالون|امال[ةه]?|المدني){_AR_BOUND_R}"
)

_EXPLICIT_EXCLUDED_TRIBE_TOKENS = frozenset(
    {"فيمن", "وفيمن", "ففيمن", "يمانيه", "اليمانيه", "بيمانيه", "ويمانيه", "فاسد", "فاسده", "ببكر"}
)


# ---------------------------------------------------------------------------
# Acoustic Phonology Utilities (Bark Scale, Imālah & Madd Metrics)
# ---------------------------------------------------------------------------


def hz_to_bark(freq_hz: float) -> float:
    """Convert frequency in Hz to Bark critical-band rate (Traunmüller 1990)."""
    f = max(0.0, float(freq_hz))
    if f <= 0.0:
        return 0.0
    z = (26.81 * f) / (1960.0 + f) - 0.53
    if z < 2.0:
        z += 0.15 * (2.0 - z)
    elif z > 20.1:
        z += 0.22 * (z - 20.1)
    return round(float(z), 4)


def infer_riwayah_label(filename: str, riwayah_labels: Optional[Dict[str, str]] = None) -> str:
    """Resolve Arabic riwāyah label from explicit map or filename hints."""
    p = Path(filename)
    labels = riwayah_labels or {}
    for key in (filename, p.name, p.stem):
        if key in labels and str(labels[key]).strip():
            return str(labels[key]).strip()
    stem_low = p.stem.lower()
    for hint, ar in RIWAYAH_STEM_HINTS.items():
        if hint in stem_low:
            return ar
    return p.stem


def classify_imalah_degree(
    f1_hz: float,
    f2_hz: float,
    *,
    ref_f1_hz: Optional[float] = None,
    ref_f2_hz: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify vowel realization into fatḥ, taqlīl (imālah ṣughrā), or imālah kubrā.

    Uses both relative shift from a fatḥ reference (when provided) and canonical
    Arabic F1/F2 vowel-space thresholds:
      - fatḥ (فتح): high F1 (>= 620 Hz), central-low F2 (<= 1500 Hz)
      - taqlīl / imālah ṣughrā (تقليل): lowered F1 & raised F2
      - imālah kubrā (إمالة كبرى): strong F1 lowering (< 480 Hz) & F2 fronting (>= 1750 Hz)
    """
    f1 = float(f1_hz)
    f2 = float(f2_hz)
    f1_bark = hz_to_bark(f1)
    f2_bark = hz_to_bark(f2)

    if ref_f1_hz is not None and ref_f2_hz is not None and ref_f1_hz > 0 and ref_f2_hz > 0:
        df1_hz = f1 - float(ref_f1_hz)
        df2_hz = f2 - float(ref_f2_hz)
        df1_bark = f1_bark - hz_to_bark(float(ref_f1_hz))
        df2_bark = f2_bark - hz_to_bark(float(ref_f2_hz))
        # Positive imalah shift when F1 drops and F2 rises
        shift_bark = math.hypot(max(0.0, -df1_bark), max(0.0, df2_bark))
        if (df1_hz <= -220.0 and df2_hz >= 550.0) or shift_bark >= 2.8:
            cls = "imalah_kubra"
            ar_label = "إمالة كبرى"
        elif (df1_hz <= -70.0 and df2_hz >= 140.0) or shift_bark >= 0.9:
            cls = "taqlil"
            ar_label = "تقليل (إمالة صغرى)"
        else:
            cls = "fath"
            ar_label = "فتح محض"
    else:
        df1_hz = 0.0
        df2_hz = 0.0
        df1_bark = 0.0
        df2_bark = 0.0
        shift_bark = 0.0
        if f1 > 0 and f1 < 480.0 and f2 >= 1750.0:
            cls = "imalah_kubra"
            ar_label = "إمالة كبرى"
        elif f1 > 0 and ((f1 < 610.0 and f2 >= 1480.0) or (f2 - f1 >= 950.0 and f1 < 640.0)):
            cls = "taqlil"
            ar_label = "تقليل (إمالة صغرى)"
        else:
            cls = "fath"
            ar_label = "فتح محض"

    return {
        "imalah_class": cls,
        "imalah_arabic": ar_label,
        "f1_hz": round(f1, 1),
        "f2_hz": round(f2, 1),
        "f1_bark": round(f1_bark, 3),
        "f2_bark": round(f2_bark, 3),
        "f2_minus_f1_hz": round(f2 - f1, 1),
        "f2_minus_f1_bark": round(f2_bark - f1_bark, 3),
        "delta_f1_hz": round(df1_hz, 1),
        "delta_f2_hz": round(df2_hz, 1),
        "delta_f1_bark": round(df1_bark, 3),
        "delta_f2_bark": round(df2_bark, 3),
        "bark_shift_distance": round(shift_bark, 3),
    }


def estimate_reference_harakah_ms(
    segment_durations_ms: Sequence[float],
    explicit_reference_ms: Optional[float] = None,
) -> float:
    """Estimate single-harakah reference duration (ms) for tempo normalization.

    If `explicit_reference_ms` is given, returns it directly. Otherwise computes
    the median of short vocalic segments (filtering out long madd nuclei) so
    recitation speed (ḥadr / tadwīr / taḥqīq) is normalized per qāriʾ.
    """
    if explicit_reference_ms is not None and float(explicit_reference_ms) > 0:
        return round(float(explicit_reference_ms), 2)

    valid = sorted(float(d) for d in segment_durations_ms if float(d) >= 25.0)
    if not valid:
        return 100.0

    # Short vocalic nuclei are typically <= 190 ms; if all segments are longer,
    # fall back to lower quartile / minimum cluster.
    short_segs = [d for d in valid if d <= 190.0]
    if short_segs:
        ref = float(np.median(short_segs))
    else:
        lower_half = valid[: max(1, len(valid) // 2)]
        ref = float(np.median(lower_half))
    return round(max(40.0, min(250.0, ref)), 2)


def classify_tempo_style(reference_harakah_ms: float) -> Tuple[str, str]:
    """Infer classical recitation tempo category from reference harakah duration."""
    ms = float(reference_harakah_ms)
    if ms < 95.0:
        return ("hadr", "حدر")
    if ms <= 145.0:
        return ("tadwir", "تدوير")
    return ("tahqiq", "تحقيق")


def classify_madd_harakat(duration_ms: float, reference_harakah_ms: float) -> Dict[str, Any]:
    """Normalize segment duration into harakat units and snap to canonical 1/2/4/5/6 targets."""
    ref = max(20.0, float(reference_harakah_ms))
    ratio = float(duration_ms) / ref
    nearest = min(CANONICAL_MADD_HARAKAT, key=lambda c: abs(ratio - float(c)))
    code, ar_label = MADD_CLASS_LABELS[nearest]
    return {
        "duration_ms": round(float(duration_ms), 1),
        "reference_harakah_ms": round(ref, 2),
        "harakat_ratio": round(ratio, 2),
        "canonical_harakat": int(nearest),
        "madd_class": code,
        "madd_arabic": ar_label,
        "deviation_harakat": round(ratio - float(nearest), 2),
    }


def compute_imalah_shifts(file_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare F1/F2 centroids across riwāyāt against the fatḥ reference (Hafs or highest F1).

    Prefers imālah-focused vowel centroids (`imalah_f1_mean_hz` / `imalah_f2_mean_hz`,
    filtered to long non-/u/ vocalic targets) when available so short non-imālah
    syllables do not dilute the file-level imālah shift; falls back seamlessly to
    whole-file `f1_mean_hz` / `f2_mean_hz`.
    """
    if not file_summaries:
        return {"reference_riwayah": "", "reference_f1_hz": 0.0, "reference_f2_hz": 0.0, "comparisons": []}

    def _get_f1(it: Dict[str, Any]) -> float:
        v = float(it.get("imalah_f1_mean_hz") or 0.0)
        return v if v > 0 else float(it.get("f1_mean_hz") or 0.0)

    def _get_f2(it: Dict[str, Any]) -> float:
        v = float(it.get("imalah_f2_mean_hz") or 0.0)
        return v if v > 0 else float(it.get("f2_mean_hz") or 0.0)

    used_focused = any(float(it.get("imalah_f1_mean_hz") or 0.0) > 0 for it in file_summaries)

    # Prefer Hafs as fatḥ baseline if present; otherwise pick the riwāyah with highest F1 (most open /a/)
    ref_item = None
    for item in file_summaries:
        lbl = str(item.get("riwayah") or "")
        if "حفص" in lbl or "hafs" in str(item.get("file") or "").lower():
            ref_item = item
            break
    if ref_item is None:
        ref_item = max(file_summaries, key=_get_f1)

    ref_f1 = _get_f1(ref_item)
    ref_f2 = _get_f2(ref_item)

    comparisons: List[Dict[str, Any]] = []
    for item in file_summaries:
        res = classify_imalah_degree(
            _get_f1(item),
            _get_f2(item),
            ref_f1_hz=ref_f1 if len(file_summaries) > 1 else None,
            ref_f2_hz=ref_f2 if len(file_summaries) > 1 else None,
        )
        # Update file summary with comparative imālah classification
        item["imalah_class"] = res["imalah_class"]
        item["imalah_arabic"] = res["imalah_arabic"]
        item["delta_f1_hz"] = res["delta_f1_hz"]
        item["delta_f2_hz"] = res["delta_f2_hz"]
        item["delta_f1_bark"] = res["delta_f1_bark"]
        item["delta_f2_bark"] = res["delta_f2_bark"]
        item["bark_shift_distance"] = res["bark_shift_distance"]
        comparisons.append(
            {
                "file": item["file"],
                "riwayah": item["riwayah"],
                **res,
            }
        )

    return {
        "reference_riwayah": ref_item["riwayah"],
        "reference_file": ref_item["file"],
        "reference_f1_hz": round(ref_f1, 1),
        "reference_f2_hz": round(ref_f2, 1),
        "imalah_focus_mode": "long_non_u_targets" if used_focused else "all_segments",
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy LPC & Energy Fallback + Parselmouth/Praat Primary Extractor
# ---------------------------------------------------------------------------


def _read_wav_mono_float(wav_path: Path) -> Tuple[np.ndarray, int]:
    """Read PCM WAV file into mono float64 array in [-1, 1] using stdlib wave."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, int(sr)


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker equations via Levinson-Durbin recursion for LPC coefficients."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    if r[0] <= 1e-12:
        return a
    e = float(r[0])
    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * float(r[i - j])
        k = -acc / max(e, 1e-12)
        k = max(-0.999, min(0.999, k))
        a_new = a.copy()
        a_new[i] = k
        for j in range(1, i):
            a_new[j] = a[j] + k * a[i - j]
        a = a_new
        e *= max(1e-6, 1.0 - k * k)
    return a


def _estimate_formants_lpc_frame(
    frame: np.ndarray,
    sr: int,
    max_formant_hz: float = 5500.0,
) -> Tuple[float, float, float]:
    """Estimate (F1, F2, F3) in Hz for a voiced frame using LPC roots + FFT fallback."""
    if len(frame) < 64:
        return (0.0, 0.0, 0.0)
    # Pre-emphasis + Hamming window
    sig = frame - float(np.mean(frame))
    pre = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])
    win = pre * np.hamming(len(pre))
    if float(np.sum(win * win)) < 1e-10:
        return (0.0, 0.0, 0.0)

    # LPC order tuned to sample rate (standard 2 + sr/1200 -> 12-14 at 16 kHz)
    order = max(8, min(14, int(round(2 + sr / 1500.0))))
    acf_full = np.correlate(win, win, mode="full")
    acf = acf_full[len(win) - 1 : len(win) + order]
    a = _levinson_durbin(acf, order)
    try:
        roots = np.roots(a)
    except Exception:
        roots = np.array([])

    candidates: List[Tuple[float, float]] = []
    nyq = min(float(max_formant_hz), sr * 0.48)
    for rt in roots:
        if np.imag(rt) <= 1e-6:
            continue
        mag = float(np.abs(rt))
        if mag <= 0.65 or mag >= 1.0:
            continue
        freq = float(np.arctan2(np.imag(rt), np.real(rt)) * (sr / (2.0 * math.pi)))
        bw = float(-0.5 * (sr / (2.0 * math.pi)) * math.log(max(mag, 1e-6)))
        if 180.0 <= freq <= nyq and bw <= 450.0:
            candidates.append((freq, bw))

    candidates.sort(key=lambda x: x[0])
    freqs = [c[0] for c in candidates]

    # Merge overly close spurious poles (< 150 Hz apart) by keeping sharper bandwidth
    merged_pairs: List[Tuple[float, float]] = []
    for f, bw in candidates:
        if not merged_pairs or (f - merged_pairs[-1][0]) >= 150.0:
            merged_pairs.append((f, bw))
        elif bw < merged_pairs[-1][1]:
            merged_pairs[-1] = (f, bw)

    # If > 3 poles found, prefer the 3 sharpest (lowest bandwidth) then sort by frequency
    if len(merged_pairs) > 3:
        sharpest = sorted(merged_pairs, key=lambda x: x[1])[:3]
        sharpest.sort(key=lambda x: x[0])
        merged = [p[0] for p in sharpest]
    else:
        merged = [p[0] for p in merged_pairs]

    if len(merged) >= 2:
        f1 = merged[0]
        f2 = merged[1]
        f3 = merged[2] if len(merged) >= 3 else 0.0
        return (f1, f2, f3)

    # Fallback: FFT spectral peaks in canonical Arabic F1/F2/F3 bands
    nfft = 2048
    spec = np.abs(np.fft.rfft(win, n=nfft))
    freqs_fft = np.fft.rfftfreq(nfft, d=1.0 / sr)

    def _band_peak(lo: float, hi: float) -> float:
        mask = (freqs_fft >= lo) & (freqs_fft <= min(hi, nyq))
        if not np.any(mask):
            return 0.0
        sub_spec = spec[mask]
        sub_freqs = freqs_fft[mask]
        return float(sub_freqs[int(np.argmax(sub_spec))])

    f1 = freqs[0] if freqs else _band_peak(200.0, 950.0)
    f2 = _band_peak(max(f1 + 150.0, 950.0), 2800.0)
    f3 = _band_peak(max(f2 + 200.0, 2200.0), min(4000.0, nyq))
    return (f1, f2, f3)


def _estimate_f0_autocorr(frame: np.ndarray, sr: int, f0_min: float, f0_max: float) -> float:
    """Simple autocorrelation pitch estimator in Hz."""
    sig = frame - float(np.mean(frame))
    energy = float(np.dot(sig, sig))
    if energy < 1e-9:
        return 0.0
    min_lag = max(1, int(sr / max(f0_max, 50.0)))
    max_lag = min(len(sig) - 1, int(sr / max(f0_min, 30.0)))
    if max_lag <= min_lag:
        return 0.0
    acf = np.correlate(sig, sig, mode="full")[len(sig) - 1 :]
    seg = acf[min_lag : max_lag + 1]
    if len(seg) == 0:
        return 0.0
    best_idx = int(np.argmax(seg))
    if seg[best_idx] / max(acf[0], 1e-12) < 0.25:
        return 0.0
    return float(sr) / float(min_lag + best_idx)


def _segment_voiced_rms(y: np.ndarray, sr: int, frame_ms: float = 15.0, hop_ms: float = 5.0) -> List[Tuple[float, float]]:
    """Detect active voiced/vocalic intervals via RMS energy thresholding."""
    frame_len = max(16, int(sr * frame_ms / 1000.0))
    hop_len = max(8, int(sr * hop_ms / 1000.0))
    if len(y) < frame_len:
        return [(0.0, len(y) / float(sr))] if len(y) > 0 else []

    n_frames = 1 + (len(y) - frame_len) // hop_len
    rms = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop_len
        seg = y[s : s + frame_len]
        rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)

    peak = float(np.max(rms))
    if peak < 1e-5:
        return []
    thresh = peak * 0.12
    active = rms >= thresh

    intervals: List[Tuple[float, float]] = []
    in_seg = False
    seg_start = 0
    half_frame = frame_len * 0.5
    for i, flag in enumerate(active):
        if flag and not in_seg:
            seg_start = i
            in_seg = True
        elif not flag and in_seg:
            t0 = max(0.0, (seg_start * hop_len + half_frame) / float(sr))
            t1 = min(len(y) / float(sr), ((i - 1) * hop_len + half_frame) / float(sr))
            if (t1 - t0) >= 0.025:
                intervals.append((t0, t1))
            in_seg = False
    if in_seg:
        t0 = max(0.0, (seg_start * hop_len + half_frame) / float(sr))
        t1 = min(len(y) / float(sr), ((n_frames - 1) * hop_len + half_frame) / float(sr))
        if (t1 - t0) >= 0.025:
            intervals.append((t0, t1))

    # Merge tiny gaps (< 18 ms)
    merged: List[Tuple[float, float]] = []
    for t0, t1 in intervals:
        if merged and (t0 - merged[-1][1]) < 0.018:
            merged[-1] = (merged[-1][0], t1)
        else:
            merged.append((t0, t1))
    return merged


def _detect_idgham_tashil_heuristics(
    segments: List[Dict[str, Any]],
    duration_sec: float,
    target_phenomena: Sequence[str],
) -> Dict[str, Any]:
    """Compute acoustic heuristics for idghām (nasal/prolonged transitions) and tashīl (glottal-gap absence)."""
    info: Dict[str, Any] = {}
    if "idgham" in target_phenomena:
        # Nasal/geminate idghām typically exhibits lower F1 (< 450 Hz) with sustained transition (>= 120 ms)
        idgham_cands = [
            s["segment_id"]
            for s in segments
            if s.get("duration_ms", 0.0) >= 120.0 and 0.0 < s.get("f1_hz", 999.0) <= 450.0
        ]
        info["idgham_candidate_count"] = len(idgham_cands)
        info["idgham_segments"] = idgham_cands[:20]

    if "tashil" in target_phenomena:
        # Tashīl al-hamz avoids a full glottal closure silent gap (< 35 ms inter-nucleus gap with smooth F1/F2 glide)
        tashil_transitions = 0
        for i in range(1, len(segments)):
            gap_ms = (float(segments[i]["start_sec"]) - float(segments[i - 1]["end_sec"])) * 1000.0
            if 0.0 <= gap_ms <= 35.0:
                tashil_transitions += 1
        info["tashil_smooth_glide_count"] = tashil_transitions
        info["duration_sec"] = round(duration_sec, 3)

    return info


_CTC_SIL_TOKENS = frozenset({"", "sil", "<sil>", "|", "[pad]", "<pad>", "<s>", "</s>", "<unk>", "[unk]"})
# Note: in MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr vocab.json, uppercase E/EE is ayn (ع), NOT a vowel!
_CTC_PHONEME_VOWEL_RE = re.compile(r"^(?:aa|ii|uu|AA|II|UU|ee|oo|a|i|u|A|I|U|e|o)$")


def _classify_vowel_type(label: str) -> str:
    """Classify a phoneme or syllable label into its primary Arabic vocalic nucleus type."""
    lbl = str(label or "").strip()
    if not lbl or lbl.startswith("seg_"):
        return "unknown"
    if "aa" in lbl or "AA" in lbl or "ا" in lbl or "ى" in lbl:
        return "long_a"
    if "ii" in lbl or "II" in lbl or "ي" in lbl:
        return "long_i"
    if "uu" in lbl or "UU" in lbl or "و" in lbl:
        return "long_u"
    if "ee" in lbl or "oo" in lbl or "e" in lbl or "o" in lbl:
        return "mid_vowel"
    if "a" in lbl or "A" in lbl:
        return "short_a"
    if "i" in lbl or "I" in lbl:
        return "short_i"
    if "u" in lbl or "U" in lbl:
        return "short_u"
    return "unknown"


def _is_imalah_candidate(seg: Dict[str, Any]) -> bool:
    """Return True if a segment is a valid vocalic target for file-level imālah aggregation.

    Excludes back-rounded /u/ vowels and short non-madd syllables when long/madd
    candidates exist, preventing ~80+ short neutral syllables from diluting the
    imālah shift of alif maqṣūrah / long-vowel endings.
    """
    if float(seg.get("f1_hz") or 0.0) <= 0 or float(seg.get("f2_hz") or 0.0) <= 0:
        return False
    vtype = str(seg.get("vowel_type") or _classify_vowel_type(str(seg.get("label") or "")))
    if vtype in {"long_u", "short_u"}:
        return False
    if vtype in {"long_a", "long_i", "mid_vowel"}:
        return True
    return int(seg.get("canonical_harakat") or 1) >= 2


def _parse_ctc_chunks(
    chunks: Sequence[Dict[str, Any]],
    raw_text: str = "",
    gap_split_sec: float = 0.15,
    min_vowel_sec: float = 0.015,
    max_vowel_sustain_sec: float = 1.2,
) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float, str]], str]:
    """Parse CTC char/phoneme chunks into (analysis_segments, phrase_segments, clean_transcript).

    Splits phrases on silence/delimiter tokens ('sil', '|', whitespace) and
    inter-token silence gaps >= gap_split_sec. For phoneme-level vowel tokens
    (a/i/u/aa/ii/uu/A/I/U/AA/II/UU from w2v-bert-2.0-arabic-phoneme-asr), extends
    each CTC spike across trailing blank frames up to the next token/silence
    boundary (capped at max_vowel_sustain_sec) so Praat formants, imālah, and
    madd harakat ratios are measured on true sustained vowel nuclei rather than
    20ms spikes or whole consonant+vowel syllables.
    """
    norm_chunks: List[Tuple[float, float, str, bool]] = []
    for ch in chunks or []:
        ts = ch.get("timestamp")
        raw_lbl = str(ch.get("text") or "")
        lbl = raw_lbl.strip()
        if not ts or ts[0] is None or ts[1] is None:
            continue
        t0, t1 = float(ts[0]), float(ts[1])
        if t1 <= t0:
            continue
        is_sep = (lbl.lower() in _CTC_SIL_TOKENS) or (raw_lbl != "" and raw_lbl.strip() == "")
        norm_chunks.append((t0, t1, lbl, is_sep))

    phrase_segments: List[Tuple[float, float, str]] = []
    vowel_segments: List[Tuple[float, float, str]] = []
    cur_toks: List[str] = []
    cur_start: Optional[float] = None
    cur_end: Optional[float] = None

    for idx, (t0, t1, lbl, is_sep) in enumerate(norm_chunks):
        if is_sep:
            if cur_toks and cur_start is not None and cur_end is not None:
                phrase_segments.append((cur_start, cur_end, "".join(cur_toks)))
                cur_toks, cur_start, cur_end = [], None, None
            continue
        if cur_end is not None and (t0 - cur_end) >= gap_split_sec and cur_toks:
            phrase_segments.append((cur_start, cur_end, "".join(cur_toks)))
            cur_toks, cur_start, cur_end = [], None, None
        if cur_start is None:
            cur_start = t0
        cur_end = t1
        cur_toks.append(lbl)

        if _CTC_PHONEME_VOWEL_RE.match(lbl):
            eff_end = t1
            if idx + 1 < len(norm_chunks):
                next_t0 = norm_chunks[idx + 1][0]
                if next_t0 > t1:
                    if (next_t0 - t1) <= max_vowel_sustain_sec:
                        eff_end = next_t0
                    else:
                        eff_end = min(next_t0, t1 + gap_split_sec)
            if (
                vowel_segments
                and vowel_segments[-1][2].lower() == lbl.lower()
                and (t0 - vowel_segments[-1][1]) < 0.04
            ):
                prev_s, _, prev_l = vowel_segments[-1]
                merged_l = prev_l if len(prev_l) >= 2 else (lbl if len(lbl) >= 2 else prev_l * 2)
                vowel_segments[-1] = (prev_s, eff_end, merged_l)
            else:
                vowel_segments.append((t0, eff_end, lbl))

    if cur_toks and cur_start is not None and cur_end is not None:
        phrase_segments.append((cur_start, cur_end, "".join(cur_toks)))

    vowel_segments = [(s, e, l) for (s, e, l) in vowel_segments if (e - s) >= min_vowel_sec]
    clean_transcript = " | ".join(p[2] for p in phrase_segments) if phrase_segments else raw_text.strip()
    if len(vowel_segments) >= 3:
        return vowel_segments, phrase_segments, clean_transcript
    return phrase_segments, phrase_segments, clean_transcript


def analyze_wav_acoustics(
    wav_path: Path,
    *,
    orig_name: Optional[str] = None,
    riwayah: Optional[str] = None,
    f0_min: float = 75.0,
    f0_max: float = 500.0,
    max_formant_hz: float = 5500.0,
    reference_harakah_ms: Optional[float] = None,
    target_phenomena: Sequence[str] = DEFAULT_PHENOMENA,
    asr_pipe: Any = None,
) -> Dict[str, Any]:
    """Analyze a single WAV audio file for F0, F1/F2/F3 formants, imālah, and madd ratios.

    Uses Parselmouth (Praat) + Librosa when available; otherwise falls back to
    the deterministic NumPy LPC + RMS acoustic engine (CI-safe).
    """
    display_name = orig_name or wav_path.name
    riw_label = riwayah or infer_riwayah_label(display_name)
    has_parselmouth = importlib.util.find_spec("parselmouth") is not None
    has_librosa = importlib.util.find_spec("librosa") is not None

    segments_raw: List[Tuple[float, float, str]] = []
    phrase_segments: List[Tuple[float, float, str]] = []
    f0_vals: List[float] = []
    seg_records: List[Dict[str, Any]] = []
    backend = "numpy_lpc"
    transcript = ""

    if has_parselmouth:
        import parselmouth  # type: ignore

        backend = "parselmouth"
        snd = parselmouth.Sound(str(wav_path))
        dur = float(snd.get_total_duration())
        pitch = snd.to_pitch(pitch_floor=float(f0_min), pitch_ceiling=float(f0_max))
        formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=float(max_formant_hz))
        intensity = snd.to_intensity()

        pf = pitch.selected_array["frequency"]
        f0_vals = [float(v) for v in pf if v > 0]

        if asr_pipe is not None:
            try:
                try:
                    asr_out = asr_pipe(str(wav_path), return_timestamps="char")
                except Exception:
                    asr_out = asr_pipe(str(wav_path), return_timestamps="word")
                raw_text = str(asr_out.get("text") or "").strip()
                segments_raw, phrase_segments, transcript = _parse_ctc_chunks(
                    asr_out.get("chunks") or [],
                    raw_text=raw_text,
                )
            except Exception:
                segments_raw = []
                phrase_segments = []

        if not segments_raw:
            if has_librosa:
                import librosa  # type: ignore

                y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
                voiced_ints = librosa.effects.split(y, top_db=28)
                for idx_s, (s_i, e_i) in enumerate(voiced_ints):
                    t0, t1 = float(s_i) / sr, float(e_i) / sr
                    if (t1 - t0) >= 0.025:
                        segments_raw.append((t0, t1, f"seg_{idx_s + 1}"))
            else:
                # Praat intensity-based segmentation
                ts_grid = np.linspace(0.01, max(0.02, dur - 0.01), num=max(20, int(dur * 100)))
                vals = np.array([float(intensity.get_value(float(t)) or 0.0) for t in ts_grid])
                thresh = float(np.max(vals)) - 22.0 if len(vals) else 0.0
                in_seg = False
                t_start = 0.0
                for t_val, iv in zip(ts_grid, vals):
                    if iv >= thresh and not in_seg:
                        t_start = float(t_val)
                        in_seg = True
                    elif iv < thresh and in_seg:
                        if (float(t_val) - t_start) >= 0.025:
                            segments_raw.append((t_start, float(t_val), f"seg_{len(segments_raw) + 1}"))
                        in_seg = False
                if in_seg and (dur - t_start) >= 0.025:
                    segments_raw.append((t_start, dur, f"seg_{len(segments_raw) + 1}"))

        if not segments_raw and dur > 0.02:
            segments_raw = [(0.0, dur, "seg_1")]

        for idx_s, (t0, t1, lbl) in enumerate(segments_raw, start=1):
            # Sample interior 60% of segment for stable vowel steady-state formants
            margin = (t1 - t0) * 0.2
            probe_times = np.linspace(t0 + margin, max(t0 + margin + 0.005, t1 - margin), num=7)
            s_f1, s_f2, s_f3, s_f0 = [], [], [], []
            for pt in probe_times:
                v1 = formant.get_value_at_time(1, float(pt))
                v2 = formant.get_value_at_time(2, float(pt))
                v3 = formant.get_value_at_time(3, float(pt))
                vp = pitch.get_value_at_time(float(pt))
                if not np.isnan(v1) and not np.isnan(v2):
                    s_f1.append(float(v1))
                    s_f2.append(float(v2))
                    if not np.isnan(v3):
                        s_f3.append(float(v3))
                if not np.isnan(vp) and vp > 0:
                    s_f0.append(float(vp))
            seg_records.append(
                {
                    "segment_id": f"{Path(display_name).stem}_s{idx_s:03d}",
                    "label": lbl,
                    "start_sec": round(t0, 4),
                    "end_sec": round(t1, 4),
                    "duration_ms": round((t1 - t0) * 1000.0, 1),
                    "f0_hz": round(float(np.median(s_f0)), 1) if s_f0 else 0.0,
                    "f1_hz": round(float(np.median(s_f1)), 1) if s_f1 else 0.0,
                    "f2_hz": round(float(np.median(s_f2)), 1) if s_f2 else 0.0,
                    "f3_hz": round(float(np.median(s_f3)), 1) if s_f3 else 0.0,
                }
            )
    else:
        y, sr = _read_wav_mono_float(wav_path)
        dur = len(y) / float(sr) if sr > 0 else 0.0
        voiced_ints = _segment_voiced_rms(y, sr)
        if not voiced_ints and dur > 0.02:
            voiced_ints = [(0.0, dur)]
        segments_raw = [(t0, t1, f"seg_{i + 1}") for i, (t0, t1) in enumerate(voiced_ints)]

        for idx_s, (t0, t1, lbl) in enumerate(segments_raw, start=1):
            s_idx = max(0, int(t0 * sr))
            e_idx = min(len(y), int(t1 * sr))
            chunk = y[s_idx:e_idx]
            if len(chunk) < 64:
                continue
            # Analyze 3-5 interior windows across steady-state portion
            margin = int(len(chunk) * 0.15)
            core = chunk[margin : len(chunk) - margin] if len(chunk) > 2 * margin + 128 else chunk
            win_len = min(len(core), max(256, int(sr * 0.032)))
            starts = np.linspace(0, max(0, len(core) - win_len), num=5, dtype=int)
            s_f1, s_f2, s_f3, s_f0 = [], [], [], []
            for st in starts:
                fr = core[st : st + win_len]
                f1, f2, f3 = _estimate_formants_lpc_frame(fr, sr, max_formant_hz=max_formant_hz)
                if f1 > 0 and f2 > 0:
                    s_f1.append(f1)
                    s_f2.append(f2)
                    if f3 > 0:
                        s_f3.append(f3)
                f0_est = _estimate_f0_autocorr(fr, sr, f0_min, f0_max)
                if f0_est > 0:
                    s_f0.append(f0_est)
                    f0_vals.append(f0_est)
            seg_records.append(
                {
                    "segment_id": f"{Path(display_name).stem}_s{idx_s:03d}",
                    "label": lbl,
                    "start_sec": round(t0, 4),
                    "end_sec": round(t1, 4),
                    "duration_ms": round((t1 - t0) * 1000.0, 1),
                    "f0_hz": round(float(np.median(s_f0)), 1) if s_f0 else 0.0,
                    "f1_hz": round(float(np.median(s_f1)), 1) if s_f1 else 0.0,
                    "f2_hz": round(float(np.median(s_f2)), 1) if s_f2 else 0.0,
                    "f3_hz": round(float(np.median(s_f3)), 1) if s_f3 else 0.0,
                }
            )

    # Tempo normalization (reference_harakah_ms) & Madd + Imālah per segment
    seg_durs = [s["duration_ms"] for s in seg_records]
    ref_harakah = estimate_reference_harakah_ms(seg_durs, explicit_reference_ms=reference_harakah_ms)
    tempo_code, tempo_ar = classify_tempo_style(ref_harakah)

    enriched_segments: List[Dict[str, Any]] = []
    for seg in seg_records:
        madd_info = classify_madd_harakat(seg["duration_ms"], ref_harakah)
        imalah_info = classify_imalah_degree(seg["f1_hz"], seg["f2_hz"])
        vtype = _classify_vowel_type(seg["label"])
        enriched = {
            "file": display_name,
            "riwayah": riw_label,
            **seg,
            "vowel_type": vtype,
            "f1_bark": imalah_info["f1_bark"],
            "f2_bark": imalah_info["f2_bark"],
            "imalah_class": imalah_info["imalah_class"],
            "imalah_arabic": imalah_info["imalah_arabic"],
            "reference_harakah_ms": madd_info["reference_harakah_ms"],
            "harakat_ratio": madd_info["harakat_ratio"],
            "canonical_harakat": madd_info["canonical_harakat"],
            "madd_class": madd_info["madd_class"],
            "madd_arabic": madd_info["madd_arabic"],
            "deviation_harakat": madd_info["deviation_harakat"],
        }
        enriched["is_imalah_candidate"] = _is_imalah_candidate(enriched)
        enriched_segments.append(enriched)

    valid_f1 = [s["f1_hz"] for s in enriched_segments if s["f1_hz"] > 0]
    valid_f2 = [s["f2_hz"] for s in enriched_segments if s["f2_hz"] > 0]
    valid_f3 = [s["f3_hz"] for s in enriched_segments if s["f3_hz"] > 0]

    f1_mean = float(np.median(valid_f1)) if valid_f1 else 0.0
    f2_mean = float(np.median(valid_f2)) if valid_f2 else 0.0
    f3_mean = float(np.median(valid_f3)) if valid_f3 else 0.0
    f0_mean = float(np.mean(f0_vals)) if f0_vals else 0.0

    # Imālah-focused subset (long non-/u/ vocalic targets) to avoid dilution from short neutral syllables
    imalah_candidates = [s for s in enriched_segments if s["is_imalah_candidate"]]
    if len(imalah_candidates) < 2:
        imalah_candidates = [s for s in enriched_segments if s["f1_hz"] > 0 and s["f2_hz"] > 0]
    imalah_f1_mean = float(np.median([s["f1_hz"] for s in imalah_candidates])) if imalah_candidates else f1_mean
    imalah_f2_mean = float(np.median([s["f2_hz"] for s in imalah_candidates])) if imalah_candidates else f2_mean
    imalah_seg_dist = Counter(s["imalah_class"] for s in imalah_candidates)
    imalah_shifted = int(imalah_seg_dist.get("taqlil", 0)) + int(imalah_seg_dist.get("imalah_kubra", 0))
    imalah_rate_pct = round(100.0 * imalah_shifted / max(1, len(imalah_candidates)), 1)

    madd_dist = Counter(s["canonical_harakat"] for s in enriched_segments)
    max_ratio = max((s["harakat_ratio"] for s in enriched_segments), default=0.0)
    extra_phenomena = _detect_idgham_tashil_heuristics(enriched_segments, dur, target_phenomena)
    file_imalah = classify_imalah_degree(imalah_f1_mean, imalah_f2_mean)

    file_summary = {
        "file": display_name,
        "riwayah": riw_label,
        "backend": backend,
        "duration_sec": round(dur, 3),
        "segment_count": len(enriched_segments),
        "f0_mean_hz": round(f0_mean, 1),
        "f1_mean_hz": round(f1_mean, 1),
        "f2_mean_hz": round(f2_mean, 1),
        "f3_mean_hz": round(f3_mean, 1),
        "imalah_target_count": len(imalah_candidates),
        "imalah_f1_mean_hz": round(imalah_f1_mean, 1),
        "imalah_f2_mean_hz": round(imalah_f2_mean, 1),
        "imalah_segment_counts": {
            "fath": int(imalah_seg_dist.get("fath", 0)),
            "taqlil": int(imalah_seg_dist.get("taqlil", 0)),
            "imalah_kubra": int(imalah_seg_dist.get("imalah_kubra", 0)),
        },
        "imalah_rate_pct": imalah_rate_pct,
        "f1_bark": hz_to_bark(imalah_f1_mean),
        "f2_bark": hz_to_bark(imalah_f2_mean),
        "imalah_class": file_imalah["imalah_class"],
        "imalah_arabic": file_imalah["imalah_arabic"],
        "reference_harakah_ms": ref_harakah,
        "tempo_style": tempo_code,
        "tempo_arabic": tempo_ar,
        "max_harakat_ratio": round(max_ratio, 2),
        "madd_counts": {str(k): int(madd_dist.get(k, 0)) for k in CANONICAL_MADD_HARAKAT},
        "transcript_preview": transcript[:160],
        **extra_phenomena,
    }

    # Build TextGrid tiers
    tg_tiers: Dict[str, List[Tuple[float, float, str]]] = {
        "segments": [(s["start_sec"], s["end_sec"], s["label"]) for s in enriched_segments],
        "imalah_class": [(s["start_sec"], s["end_sec"], s["imalah_class"]) for s in enriched_segments],
        "madd_harakat": [
            (s["start_sec"], s["end_sec"], f"{s['harakat_ratio']:.1f}h ({s['canonical_harakat']})")
            for s in enriched_segments
        ],
    }
    if phrase_segments:
        tg_tiers["phrases"] = phrase_segments
    tg_text = format_textgrid(
        duration_sec=dur,
        interval_tiers=tg_tiers,
    )

    return {
        "file_summary": file_summary,
        "segments": enriched_segments,
        "textgrid": tg_text,
    }


def _analyze_audio_batch(
    wav_items: List[Dict[str, str]],
    output_dir: Path,
    *,
    riwayah_labels: Optional[Dict[str, str]] = None,
    f0_min: float = 75.0,
    f0_max: float = 500.0,
    max_formant_hz: float = 5500.0,
    reference_harakah_ms: Optional[float] = None,
    target_phenomena: Sequence[str] = DEFAULT_PHENOMENA,
    use_asr: bool = False,
    asr_model: str = "MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr",
) -> Dict[str, Any]:
    """Run acoustic analysis across a batch of WAV files, write TextGrids & Parquet."""
    asr_pipe = None
    if use_asr and importlib.util.find_spec("transformers") is not None:
        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore

            device = 0 if torch.cuda.is_available() else -1
            asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=asr_model,
                device=device,
                chunk_length_s=30,
            )
        except Exception:
            asr_pipe = None

    file_summaries: List[Dict[str, Any]] = []
    all_segments: List[Dict[str, Any]] = []
    textgrid_files: List[str] = []

    for item in wav_items:
        orig_name = item["orig_name"]
        wav_path = Path(item["wav_path"])
        riw = infer_riwayah_label(orig_name, riwayah_labels)
        res = analyze_wav_acoustics(
            wav_path,
            orig_name=orig_name,
            riwayah=riw,
            f0_min=f0_min,
            f0_max=f0_max,
            max_formant_hz=max_formant_hz,
            reference_harakah_ms=reference_harakah_ms,
            target_phenomena=target_phenomena,
            asr_pipe=asr_pipe,
        )
        file_summaries.append(res["file_summary"])
        all_segments.extend(res["segments"])
        tg_name = f"{Path(orig_name).stem}.TextGrid"
        (output_dir / tg_name).write_text(res["textgrid"], encoding="utf-8")
        textgrid_files.append(tg_name)

    imalah_comparison = compute_imalah_shifts(file_summaries)

    # Write qiraat_acoustics.parquet
    fallback_seg = {
        "file": "",
        "riwayah": "",
        "segment_id": "",
        "label": "",
        "start_sec": 0.0,
        "end_sec": 0.0,
        "duration_ms": 0.0,
        "f0_hz": 0.0,
        "f1_hz": 0.0,
        "f2_hz": 0.0,
        "f3_hz": 0.0,
        "vowel_type": "unknown",
        "is_imalah_candidate": False,
        "f1_bark": 0.0,
        "f2_bark": 0.0,
        "imalah_class": "fath",
        "imalah_arabic": "فتح محض",
        "reference_harakah_ms": 100.0,
        "harakat_ratio": 0.0,
        "canonical_harakat": 1,
        "madd_class": "harakah",
        "madd_arabic": "حركة (قصير)",
        "deviation_harakat": 0.0,
    }
    _write_parquet(all_segments, fallback_seg, output_dir / "qiraat_acoustics.parquet")

    return {
        "files_analyzed": len(file_summaries),
        "total_segments": len(all_segments),
        "textgrid_files": textgrid_files,
        "file_summaries": file_summaries,
        "imalah_comparison": imalah_comparison,
        "segments_preview": all_segments[:50],
    }


def _run_audio_worker(cfg_path: str) -> None:  # pragma: no cover - invoked inside Colab uv venv
    """Subprocess entrypoint for running audio analysis inside the Colab uv venv."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    res = _analyze_audio_batch(
        wav_items=cfg["wav_items"],
        output_dir=Path(cfg["output_dir"]),
        riwayah_labels=cfg.get("riwayah_labels"),
        f0_min=float(cfg.get("f0_min", 75.0)),
        f0_max=float(cfg.get("f0_max", 500.0)),
        max_formant_hz=float(cfg.get("max_formant_hz", 5500.0)),
        reference_harakah_ms=cfg.get("reference_harakah_ms"),
        target_phenomena=cfg.get("target_phenomena") or DEFAULT_PHENOMENA,
        use_asr=bool(cfg.get("use_asr", True)),
        asr_model=str(cfg.get("asr_model") or "MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr"),
    )
    Path(cfg["result_json"]).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Path B: Classical Lahajāt Dialect Attribution Extractor & Matrix Builder
# ---------------------------------------------------------------------------


def _norm_ar_match(text: str) -> str:
    """Normalize Arabic text for robust dialect/phenomenon regex matching."""
    return normalize_arabic_orthography(
        text,
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=True,
        normalize_ta_marbuta=True,
        normalize_alif_maqsura=True,
        normalize_hamza=False,
        strip_punctuation=False,
        collapse_whitespace=True,
    )


_NEGATIVE_SPAN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # Kunyah & famous poet/scholar personal names
    re.compile(rf"{_AR_BOUND_L}(?:اب[ويا]|ابي)\s+بكر{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}امر[ؤوايئ]\s+القيس{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}(?:اب[ويا]|ابي)\s+(?:قيس|اسد|تميم|عقيل|سليم|كنان[ةه]|هذيل|ثقيف|غطفان|ربيع[ةه]|كلب){_AR_BOUND_R}"),
    # Personal nasab + nisbah (e.g. ابن عمرو الأسدي, منهال بن عمرو الأسدي)
    re.compile(
        rf"{_AR_BOUND_L}(?:اب|و|ف|ل|ب)?بن\s+(?:\S+\s+){{0,2}}"
        r"(?:الاسدي|البكري|التميمي|الهذلي|القيسي|القرشي|الثقفي|العقيلي|الطائي|الازدي|اليماني|الكناني|السلمي|الكلبي|القضاعي|الهوازني|الغطفاني|الخزاعي|الربعي|الشيباني|الحجازي|المكي|المدني)"
        rf"{_AR_BOUND_R}"
    ),
    # Personal nasab where father is a tribe homonym (e.g. عبيد بن عقيل), excluding بني/بنو/قبيلة/أهل
    re.compile(
        rf"{_AR_BOUND_L}(?!بني\b|بنو\b|قبيل[ةه]\b|بطن\b|اهل\b)\S+\s+بن\s+"
        r"(?:عقيل|قيس|اسد|تميم|بكر|سليم|كلب|هذيل|ثقيف|كنان[ةه]|ربيع[ةه]|شيبان)"
        rf"{_AR_BOUND_R}"
    ),
    # Personal nasab where given name is a tribe homonym followed by بن <father> (preserving بكر بن وائل)
    re.compile(rf"{_AR_BOUND_L}(?:ربيع[ةه]|قيس|اسد|سليم|عقيل|كلب|كنان[ةه]|تميم)\s+بن\s+\S+"),
    # Singular definite nisbah after transmission/poetry verbs (e.g. قال الهذلي, قرأ الأشهب العقيلي)
    re.compile(
        rf"{_AR_BOUND_L}(?:قال|انشد|قرا|روي|حدثنا|اخبرنا|ذكر|عن)\s+(?:\S+\s+){{0,2}}"
        r"(?:الهذلي|الاسدي|العقيلي|الثقفي|التميمي|القيسي|القرشي|البكري|الطائي|الازدي)"
        rf"{_AR_BOUND_R}"
    ),
    # Biographical / geographical nisbah & genealogical clauses (never dialect attributions)
    re.compile(
        rf"{_AR_BOUND_L}(?:[وف])?(?:نسبت[هة]|نسب[هة]|ينسب|تنتسب|منسوب[ةه]?|انتسب)\s+الي\b[^،؛.\n]{{0,120}}"
    ),
    re.compile(
        rf"{_AR_BOUND_L}(?:[وف])?(?:ولد|مولد[هة]|توفي|مات|دفن|اقام|سكن|نزل|نشا|اصل[هة]\s+من|موطن[هة]|بلد[هة]|رحل\s+الي|قدم\s+من)\b[^،؛.\n]{{0,90}}"
    ),
    re.compile(
        rf"{_AR_BOUND_L}(?:الرتب|المكان[ةه]|الدرج[ةه]|المنزل[ةه]|الهم[ةه]|الهمم|الطبق[ةه]|الاسانيد|المراتب|المقامات|الاخلاق|الصف[ةه]|الصفات)\s+العالي[ةه]{_AR_BOUND_R}"
    ),
    # Non-tribal adjective & grammatical proper-noun example collocations
    re.compile(rf"{_AR_BOUND_L}(?:قلب|لفظ|حرف|صحيح)\s+سليم{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}(?:هذا|هذه|رايت|مررت\s+ب|جاء|قام|ضرب|اكرمت|سلمت\s+علي)\s*(?:ب)?بكر{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}مررت\s+ببكر{_AR_BOUND_R}"),
    # Explicit lexical false-positive guards (فيمن, يمانية / سيف يماني)
    re.compile(rf"{_AR_BOUND_L}(?:[وف])?فيمن{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}(?:[وفب])?(?:ال)?يماني[ةه]{_AR_BOUND_R}"),
    re.compile(rf"{_AR_BOUND_L}(?:سيف|سيوف|برد|برود|ثياب|ثوب)\s+(?:ال)?يماني[ةه]?{_AR_BOUND_R}"),
    # Phonological/morphological example clauses (e.g. نحو: شيبان وقيس عيلان, مثل: بكر وقيس)
    re.compile(rf"{_AR_BOUND_L}(?:نحو|مثل|كمثل)\s*:?\s*(?!لغ[ةه]\b|لهج[ةه]\b)[^،؛.\n؟!()«»]{{1,100}}"),
    # Negated attribution clauses (e.g. لا نعلم أنها رويت عن تميم / لم يرو عن أهل الحجاز)
    re.compile(
        rf"{_AR_BOUND_L}(?:[وف])?لا\s+نعلم\b[^،؛.\n]*?(?:رويت|روي|تروي|يروي|ترو|يرو|نقلت|نقل|ثبتت|ثبت|قرا|قرئت|حكيت|حكي)\s+عن\b(?:(?!\s+(?:بل|لكن|وانما)\b)[^،؛.\n])*"
    ),
    re.compile(
        rf"{_AR_BOUND_L}(?:[وف])?(?:لم|لا|ما)\s+(?:يرو|ترو|يروي|تروي|روي|رويت|يثبت|تثبت|يصح|تصح|يحك|تحك|ينقل|تنقل)\s+(?:عن|في\s+لغ[ةه])\b(?:(?!\s+(?:بل|لكن|وانما)\b)[^،؛.\n])*"
    ),
    re.compile(
        rf"{_AR_BOUND_L}(?:[وف])?(?:ليس|ليست)\s+(?:من|في)\s+لغ[ةه]\b(?:(?!\s+(?:بل|لكن|وانما)\b)[^،؛.\n])*"
    ),
)


def _mask_negative_spans(norm_sent: str) -> List[Tuple[int, int]]:
    """Return character intervals in normalized sentence that represent personal names or example lists."""
    spans: List[Tuple[int, int]] = []
    for rx in _NEGATIVE_SPAN_PATTERNS:
        for m in rx.finditer(norm_sent):
            spans.append((m.start(), m.end()))
    return spans


def _overlaps_any(start: int, end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    for s0, e0 in spans:
        if start < e0 and end > s0:
            return True
    return False


def _compile_tribe_matchers(tribes_filter: Sequence[str]) -> List[Tuple[str, re.Pattern[str]]]:
    """Compile strict Arabic word-boundary regex matchers for each classical tribe."""
    matchers: List[Tuple[str, re.Pattern[str]]] = []
    seen = set()
    for raw_tribe in tribes_filter:
        tribe = str(raw_tribe).strip()
        if not tribe or tribe in seen:
            continue
        seen.add(tribe)
        geo = CLASSICAL_TRIBE_GEO.get(tribe)
        aliases = list(geo["aliases"]) if geo else [tribe]
        if tribe not in aliases:
            aliases.insert(0, tribe)
        norm_forms = sorted({_norm_ar_match(a) for a in aliases if a.strip()}, key=len, reverse=True)
        # Allow (و/ف/ب/ل) ONLY on multi-word or ال-prefixed aliases; bare single-word tribe names only allow و
        # (prevents فيمن->يمن, فاسد->اسد, ببكر->بكر).
        prefixed_forms = [f for f in norm_forms if (" " in f or f.startswith("ال"))]
        bare_forms = [f for f in norm_forms if not (" " in f or f.startswith("ال"))]
        alts: List[str] = []
        if prefixed_forms:
            alts.append(r"(?:[وفبل])?(?:" + "|".join(re.escape(f) for f in prefixed_forms) + r")")
        if bare_forms:
            alts.append(r"(?:و)?(?:" + "|".join(re.escape(f) for f in bare_forms) + r")")
        pat = rf"{_AR_BOUND_L}(?P<tribe>{'|'.join(alts)}){_AR_BOUND_R}"
        matchers.append((tribe, re.compile(pat)))
    return matchers


def _compile_qurra_matchers() -> List[Tuple[str, re.Pattern[str], set[str]]]:
    """Compile strict Arabic word-boundary regex matchers for classical Qurra' & Rawis."""
    out: List[Tuple[str, re.Pattern[str], set[str]]] = []
    for canon, spec in CLASSICAL_QURRA_SPECS.items():
        aliases = [_norm_ar_match(a) for a in spec.get("aliases", []) if a.strip()]
        aliases = sorted(set(aliases), key=len, reverse=True)
        if not aliases:
            continue
        ambiguous_all = bool(spec.get("ambiguous", False))
        ambig_set = {_norm_ar_match(a) for a in spec.get("ambiguous_aliases", [])}
        if ambiguous_all:
            ambig_set.update(aliases)
        neg_lb = r"(?<!ابن\s)(?<!بن\s)" if canon == "مجاهد" else ""
        pat = rf"{_AR_BOUND_L}(?:[وفبل])?{neg_lb}(?P<qari>{'|'.join(re.escape(a) for a in aliases)}){_AR_BOUND_R}"
        out.append((canon, re.compile(pat), ambig_set))
    return out


_QURRA_MATCHERS = _compile_qurra_matchers()


def extract_qurra_from_sentence(norm_sent: str, raw_sent: str = "") -> List[str]:
    """Extract canonical Qurra' names from a normalized Arabic sentence with disambiguation & context gating."""
    if not norm_sent:
        return []
    word_spans = [(wm.start(), wm.end()) for wm in re.finditer(r"\S+", norm_sent)]
    if not word_spans:
        return []
    cue_ranges = [
        _char_span_to_word_range(word_spans, cm.start(), cm.end())
        for cm in _QIRAAT_ATTR_CUE_RE.finditer(norm_sent)
    ]
    abu_amr_excl_spans = [(m.start(), m.end()) for m in _ABU_AMR_NON_QARI_RE.finditer(norm_sent)]
    nafi_adj_spans = [(m.start(), m.end()) for m in _NAFI_ADJECTIVE_PRE_RE.finditer(norm_sent)]
    raw_has_nafi_tanwin = bool(_NAFI_TANWIN_RAW_RE.search(raw_sent or ""))
    has_strict_nafi_cue = bool(_NAFI_STRICT_QIRAAT_VERB_RE.search(norm_sent))

    found: List[str] = []
    for canon, rx, ambig_set in _QURRA_MATCHERS:
        for m in rx.finditer(norm_sent):
            ms, me = m.start("qari"), m.end("qari")
            q_txt = _norm_ar_match(m.group("qari"))
            if canon == "أبو عمرو" and _overlaps_any(ms, me, abu_amr_excl_spans):
                continue
            if canon == "نافع":
                if _overlaps_any(ms, me, nafi_adj_spans):
                    continue
                if raw_has_nafi_tanwin and not has_strict_nafi_cue:
                    continue
            if q_txt in ambig_set:
                q_wrange = _char_span_to_word_range(word_spans, ms, me)
                if not any(_word_range_distance(q_wrange, cr) <= 6 for cr in cue_ranges):
                    continue
            if canon not in found:
                found.append(canon)
            break
    return found


def _compile_verbal_attribution_patterns(tribes_filter: Sequence[str]) -> Tuple[re.Pattern[str], re.Pattern[str]]:
    """Compile classical verbal dialect patterns: (و/ف)?(بعض)? [KABILA] (تقول/يقولون/قرأ/تميل/تهمز/تبدل/تدغم)."""
    all_aliases: List[str] = []
    for raw_tribe in tribes_filter:
        tribe = str(raw_tribe).strip()
        geo = CLASSICAL_TRIBE_GEO.get(tribe)
        aliases = list(geo["aliases"]) if geo else [tribe]
        if tribe not in aliases:
            aliases.append(tribe)
        all_aliases.extend(_norm_ar_match(a) for a in aliases if a.strip())
    unique_forms = sorted(set(all_aliases), key=len, reverse=True)
    tribe_alt = "|".join(re.escape(f) for f in unique_forms) if unique_forms else r"\S+"
    verbs = (
        r"(?:تقول|يقولون|يقولوا|قر[اأ]|يقر[اأؤء]ون|تميل|يميلون|"
        r"تهمز|يهمزون|تبدل|يبدلون|تدغم|يدغمون|تقلب|يقلبون|تسهل|يسهلون|"
        r"يحققون|يكسرون|يسكنون|يفتحون|يضمون|يختارون)"
    )
    inv_verbs = rf"(?:يقول|{verbs})"
    fwd = re.compile(
        rf"(?:^|[\s،؛:()«»\"'ـ])(?:[وف])?(?:(?:بعض|عام[ةه]|اكثر|بن[يو]|اهل)\s+)?(?:{tribe_alt})\s+(?:لا\s+)?(?P<cue>{verbs})\b"
    )
    inv = re.compile(
        rf"(?:^|[\s،؛:()«»\"'ـ])(?:[وف])?(?P<cue>{inv_verbs})\s+(?:{tribe_alt})\b"
    )
    return fwd, inv


def _compile_phenomena_matchers() -> List[Tuple[str, str, re.Pattern[str]]]:
    compiled: List[Tuple[str, str, re.Pattern[str]]] = []
    for key, spec in LAHAJAT_PHENOMENA_SPECS.items():
        combined = "|".join(f"(?:{p})" for p in spec["patterns"])
        compiled.append((key, str(spec["arabic"]), re.compile(combined)))
    return compiled


def _split_arabic_sentences(text: str) -> List[str]:
    """Split classical Arabic passage into clause/sentence windows preserving verbatim text."""
    if not text:
        return []
    parts = re.split(r"(?<=[.؟!؛\n])\s+|(?<=،)\s+(?=(?:وفي|والمعنى|وقال|وحكى|وأما|وهي))", text)
    out = [p.strip() for p in parts if p and len(p.strip()) >= 12]
    return out if out else [text.strip()]


def _char_span_to_word_range(
    word_spans: Sequence[Tuple[int, int]],
    start: int,
    end: int,
) -> Tuple[int, int]:
    """Map a character interval [start, end) to inclusive word-index range (w_lo, w_hi)."""
    w_lo = len(word_spans)
    w_hi = -1
    for idx, (ws, we) in enumerate(word_spans):
        if ws < end and we > start:
            if idx < w_lo:
                w_lo = idx
            if idx > w_hi:
                w_hi = idx
    if w_hi < w_lo:
        # Fallback to nearest word
        for idx, (ws, _we) in enumerate(word_spans):
            if ws >= start:
                return idx, idx
        last = max(0, len(word_spans) - 1)
        return last, last
    return w_lo, w_hi


def _word_range_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Return word gap between two inclusive word-index ranges (0 if overlapping, 1 if adjacent)."""
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0


def extract_lahajat_from_passages(
    passages: Sequence[Dict[str, Any]],
    *,
    tribes_filter: Optional[Sequence[str]] = None,
    max_passages: int = DEFAULT_MAX_PASSAGES,
    max_cue_distance_words: int = MAX_CUE_PROXIMITY_WORDS,
) -> Dict[str, Any]:
    """Scan classical Arabic passages for tribal dialect attributions with proximity window & negative filtering."""
    tribes = list(tribes_filter) if tribes_filter else list(DEFAULT_TRIBES)
    tribe_matchers = _compile_tribe_matchers(tribes)
    phenom_matchers = _compile_phenomena_matchers()
    cue_matchers = [(lbl, re.compile(pat)) for lbl, pat in ATTRIBUTION_CUE_PATTERNS]
    verbal_fwd_rx, verbal_inv_rx = _compile_verbal_attribution_patterns(tribes)

    extractions: List[Dict[str, Any]] = []
    tribe_totals: Counter[str] = Counter()
    phenom_totals: Counter[str] = Counter()
    qurra_totals: Counter[str] = Counter()
    qurra_phenomena: Dict[str, Counter[str]] = defaultdict(Counter)
    matrix_counts: Dict[str, Counter[str]] = {t: Counter() for t in tribes}

    scanned = 0
    for rec in passages[:max_passages]:
        raw_text = str(rec.get("text") or "")
        cleaned = sanitize_turats_text(raw_text)
        if not cleaned:
            continue
        scanned += 1
        book_title = str(rec.get("book_title") or rec.get("book_id") or "كتاب غير معنون")
        citation = str(rec.get("citation") or "").strip()
        if not citation:
            vol = rec.get("volume")
            pg = rec.get("page") or rec.get("page_num") or rec.get("page_id")
            if vol is not None and pg is not None:
                citation = f"[{book_title}، ج {vol} / ص {pg}]"
            elif pg is not None:
                citation = f"[{book_title}، ص {pg}]"
            else:
                citation = f"[{book_title}]"
        passage_id = str(rec.get("page_id") or f"p_{scanned}")
        prev_qurra: List[str] = []

        for sent in _split_arabic_sentences(cleaned):
            norm_sent = _norm_ar_match(sent)
            neg_spans = _mask_negative_spans(norm_sent)
            word_spans = [(wm.start(), wm.end()) for wm in re.finditer(r"\S+", norm_sent)]
            if not word_spans:
                continue

            sent_qurra = extract_qurra_from_sentence(norm_sent, raw_sent=sent)
            matched_phenoms = [key for key, _ar, rx in phenom_matchers if rx.search(norm_sent)]
            if sent_qurra:
                for q in sent_qurra:
                    qurra_totals[q] += 1
                    for p in matched_phenoms:
                        qurra_phenomena[q][p] += 1

            # Collect valid tribe occurrences (excluding negative spans and explicit excluded tokens)
            tribe_hits: List[Tuple[str, Tuple[int, int]]] = []
            for t, rx in tribe_matchers:
                for tm in rx.finditer(norm_sent):
                    ts, te = tm.start("tribe"), tm.end("tribe")
                    if _overlaps_any(ts, te, neg_spans):
                        continue
                    wr = _char_span_to_word_range(word_spans, ts, te)
                    full_tok = re.sub(r"[^\u0621-\u064A]", "", norm_sent[word_spans[wr[0]][0] : word_spans[wr[1]][1]])
                    if full_tok in _EXPLICIT_EXCLUDED_TRIBE_TOKENS:
                        continue
                    tribe_hits.append((t, wr))
            if not tribe_hits:
                if sent_qurra and _QIRAAT_ATTR_CUE_RE.search(norm_sent):
                    prev_qurra = sent_qurra
                else:
                    prev_qurra = []
                continue

            # Collect explicit linguistic/dialectal/qira'at attribution cues (excluding negative spans)
            cue_hits: List[Tuple[str, Tuple[int, int]]] = []
            for lbl, rx in cue_matchers:
                for cm in rx.finditer(norm_sent):
                    if not _overlaps_any(cm.start(), cm.end(), neg_spans):
                        cue_hits.append((lbl, _char_span_to_word_range(word_spans, cm.start(), cm.end())))
            for vrx in (verbal_fwd_rx, verbal_inv_rx):
                for vm in vrx.finditer(norm_sent):
                    cs, ce = vm.start("cue"), vm.end("cue")
                    if not _overlaps_any(cs, ce, neg_spans):
                        cue_hits.append(("نمط فعلي كلاسيكي", _char_span_to_word_range(word_spans, cs, ce)))

            # Secondary cue 'عند' is accepted ONLY when an explicit phonological phenomenon appears in the clause
            if matched_phenoms:
                for cm in _SECONDARY_IND_CUE_RE.finditer(norm_sent):
                    if not _overlaps_any(cm.start(), cm.end(), neg_spans):
                        cue_hits.append(("عند (بسياق صوتي)", _char_span_to_word_range(word_spans, cm.start(), cm.end())))

            distinct_tribes_in_sent = {t for t, _ in tribe_hits}
            if (
                len(distinct_tribes_in_sent) >= 2
                and (matched_phenoms or cue_hits)
                and re.search(rf"{_AR_BOUND_L}(?:بخلاف|واما|اما){_AR_BOUND_R}", norm_sent)
            ):
                for t, wr in tribe_hits:
                    cue_hits.append(("مقابلة لهجية", wr))

            if not cue_hits:
                prev_qurra = sent_qurra if (sent_qurra and _QIRAAT_ATTR_CUE_RE.search(norm_sent)) else []
                continue

            # Enforce proximity window <= max_cue_distance_words between tribe mention and attribution cue
            matched_tribes: List[str] = []
            matched_cues: List[str] = []
            for t, t_wrange in tribe_hits:
                near_cues = [
                    lbl
                    for lbl, c_wrange in cue_hits
                    if _word_range_distance(t_wrange, c_wrange) <= max_cue_distance_words
                ]
                if near_cues:
                    if t not in matched_tribes:
                        matched_tribes.append(t)
                    for lbl in near_cues:
                        if lbl not in matched_cues:
                            matched_cues.append(lbl)

            # Hard gate: reject extraction if no tribe within proximity window or attribution_cues is empty
            if not matched_tribes or not matched_cues:
                prev_qurra = sent_qurra if (sent_qurra and _QIRAAT_ATTR_CUE_RE.search(norm_sent)) else []
                continue

            if not matched_phenoms:
                matched_phenoms = ["general_lughah"]

            ext_qurra = sent_qurra if sent_qurra else list(prev_qurra)
            excerpt = sent if len(sent) <= 420 else sent[:417].rstrip() + "..."
            extractions.append(
                {
                    "passage_id": passage_id,
                    "book_title": book_title,
                    "citation": citation,
                    "tribes": matched_tribes,
                    "qurra": ext_qurra,
                    "phenomena": matched_phenoms,
                    "phenomena_arabic": [
                        LAHAJAT_PHENOMENA_SPECS[p]["arabic"] if p in LAHAJAT_PHENOMENA_SPECS else "لغة عامة"
                        for p in matched_phenoms
                    ],
                    "attribution_cues": matched_cues,
                    "excerpt": excerpt,
                }
            )
            for t in matched_tribes:
                tribe_totals[t] += 1
                for p in matched_phenoms:
                    phenom_totals[p] += 1
                    matrix_counts[t][p] += 1
            prev_qurra = sent_qurra if (sent_qurra and _QIRAAT_ATTR_CUE_RE.search(norm_sent)) else []

    # Build tribe x phenomenon matrix rows
    phenom_keys = list(LAHAJAT_PHENOMENA_SPECS.keys()) + ["general_lughah"]
    matrix_rows: List[Dict[str, Any]] = []
    for t in tribes:
        geo = CLASSICAL_TRIBE_GEO.get(t, {"lon": 43.0, "lat": 23.0, "region": "Arabian Peninsula"})
        counts = matrix_counts.get(t, Counter())
        dom_p = ""
        if counts:
            non_gen = [(k, v) for k, v in counts.items() if k != "general_lughah"]
            if non_gen:
                dom_p = max(non_gen, key=lambda kv: kv[1])[0]
            else:
                dom_p = max(counts.items(), key=lambda kv: kv[1])[0]
        row: Dict[str, Any] = {
            "tribe": t,
            "region": str(geo["region"]),
            "lon": float(geo["lon"]),
            "lat": float(geo["lat"]),
            "total_mentions": int(tribe_totals.get(t, 0)),
            "dominant_phenomenon": dom_p,
        }
        for pk in phenom_keys:
            row[pk] = int(counts.get(pk, 0))
        matrix_rows.append(row)

    return {
        "passages_scanned": scanned,
        "extractions_count": len(extractions),
        "unique_extractions": len(extractions),
        "total_tribe_mentions": int(sum(tribe_totals.values())),
        "tribes_detected": sum(1 for t in tribes if tribe_totals.get(t, 0) > 0),
        "qurra_detected": sum(1 for c in qurra_totals.values() if c > 0),
        "tribe_totals": dict(tribe_totals),
        "qurra_totals": dict(qurra_totals),
        "qurra_phenomena": {q: dict(cnts) for q, cnts in qurra_phenomena.items() if cnts},
        "phenomena_totals": dict(phenom_totals),
        "extractions": extractions,
        "matrix_rows": matrix_rows,
    }


# ---------------------------------------------------------------------------
# Parquet Writer & RTL-Safe Visualizations (<= 256 KB)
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
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n",
            encoding="utf-8",
        )
        return False


def _write_minimal_png(path: Path, width: int = 320, height: int = 180) -> Path:
    """Write a valid minimal RGB PNG without external dependencies (CI fallback)."""
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type None
        for x in range(width):
            if y < 28:
                raw_rows.extend((30, 58, 95))
            else:
                raw_rows.extend((250, 248, 245))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)
    return path


def _plot_vowel_space_ax(ax: Any, audio_res: Dict[str, Any]) -> None:
    """Plot inverted F1/F2 Arabic vowel space highlighting fatḥ -> taqlīl -> imālah kubrā."""
    ax.set_facecolor("#FAF8F5")
    summaries = audio_res.get("file_summaries") or []
    palette = ["#1D4ED8", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#059669"]

    ref_info = audio_res.get("imalah_comparison") or {}
    ref_f1 = float(ref_info.get("reference_f1_hz") or 0.0)
    ref_f2 = float(ref_info.get("reference_f2_hz") or 0.0)

    for idx, item in enumerate(summaries):
        f1 = float(item.get("imalah_f1_mean_hz") or item.get("f1_mean_hz") or 0.0)
        f2 = float(item.get("imalah_f2_mean_hz") or item.get("f2_mean_hz") or 0.0)
        if f1 <= 0 or f2 <= 0:
            continue
        color = palette[idx % len(palette)]
        lbl = ar(f"{item['riwayah']} ({item['imalah_class']})")
        ax.scatter([f2], [f1], s=130, color=color, edgecolors="#1A202C", zorder=5, label=lbl)
        ann = ax.annotate(
            ar(item["riwayah"]),
            (f2, f1),
            xytext=(6, -6),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="#1A202C",
        )
        apply_text_halo(ann, linewidth=2.5, foreground="white")
        if ref_f1 > 0 and ref_f2 > 0 and (abs(f1 - ref_f1) > 25 or abs(f2 - ref_f2) > 40):
            ax.annotate(
                "",
                xy=(f2, f1),
                xytext=(ref_f2, ref_f1),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.3, "ls": "--"},
            )

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel(ar("F2 (Hz — IPA inverted)"), fontsize=10)
    ax.set_ylabel(ar("F1 (Hz — IPA inverted)"), fontsize=10)
    ax.set_title(ar("فضاء الصوائت F1/F2 — الإمالة والتقليل والفتح"), fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    if summaries:
        ax.legend(fontsize=9.5, loc="lower left", frameon=True)


def _plot_madd_ratios_ax(ax: Any, audio_res: Dict[str, Any]) -> None:
    """Plot normalized madd duration ratios (harakat) with canonical 2/4/5/6 lines."""
    ax.set_facecolor("#FAF8F5")
    summaries = audio_res.get("file_summaries") or []
    labels = [ar(s["riwayah"]) for s in summaries]
    max_ratios = [float(s.get("max_harakat_ratio") or 0.0) for s in summaries]
    x = np.arange(len(labels))
    ax.bar(x, max_ratios, color="#0D9488", width=0.55, edgecolor="#134E4A")
    for target_h, col in ((2, "#64748B"), (4, "#D97706"), (5, "#EA580C"), (6, "#DC2626")):
        ax.axhline(target_h, color=col, linestyle="--", linewidth=1.0, alpha=0.75, label=ar(f"{target_h}h"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ar("Normalized Harakat (dur / ref)"), fontsize=10)
    ax.set_title(ar("نسب المد المعيارية بالحركات (2/4/5/6)"), fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(7.0, (max(max_ratios) if max_ratios else 6.0) + 0.8))
    ax.legend(fontsize=9.5, loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def _get_synced_lahajat_rows(text_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return active tribes (total_mentions > 0) for synchronized map & heatmap, falling back to first 6 if empty."""
    all_rows = list(text_res.get("matrix_rows") or [])
    active = [r for r in all_rows if int(r.get("total_mentions") or 0) > 0]
    return active if active else all_rows[:6]


def _compute_repelled_label_positions(
    points: Sequence[Tuple[float, float]],
    labels: Sequence[str],
    *,
    xlim: Tuple[float, float] = (33.5, 61.0),
    ylim: Tuple[float, float] = (11.5, 33.5),
    iterations: int = 45,
) -> List[Tuple[float, float]]:
    """Compute deterministic non-overlapping map label coordinates with radial fan-out + box repulsion.

    Specifically spreads dense clusters such as the Hijaz/Najd corridor even when adjustText is unavailable.
    """
    n = len(points)
    if n == 0:
        return []

    # Estimate label width/height in map degrees
    box_w = [max(2.1, min(5.4, 0.28 * max(4, len(lbl)))) for lbl in labels]
    box_h = [1.15 for _ in labels]

    # Initial radial fan-out for dense neighbor clusters (points within 2.5 degrees of another)
    pos = [[float(px), float(py) + 0.55] for px, py in points]
    for i, (xi, yi) in enumerate(points):
        neighbors = [
            j
            for j, (xj, yj) in enumerate(points)
            if j != i and math.hypot(xi - xj, yi - yj) < 2.6
        ]
        if neighbors:
            cx = (xi + sum(points[j][0] for j in neighbors)) / float(len(neighbors) + 1)
            cy = (yi + sum(points[j][1] for j in neighbors)) / float(len(neighbors) + 1)
            dx = xi - cx
            dy = yi - cy
            if abs(dx) < 1e-4 and abs(dy) < 1e-4:
                angle = (2.0 * math.pi * i) / float(max(1, n))
            else:
                angle = math.atan2(dy, dx) + (0.18 * (i % 5 - 2))
            radius = 1.45 + 0.25 * (i % 3)
            pos[i][0] = xi + radius * math.cos(angle)
            pos[i][1] = yi + radius * math.sin(angle)

    x_lo, x_hi = xlim[0] + 1.8, xlim[1] - 1.8
    y_lo, y_hi = ylim[0] + 1.4, ylim[1] - 1.2

    for _ in range(iterations):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                min_dx = 0.5 * (box_w[i] + box_w[j]) + 0.25
                min_dy = 0.5 * (box_h[i] + box_h[j]) + 0.18
                ov_x = min_dx - abs(dx)
                ov_y = min_dy - abs(dy)
                if ov_x > 0.0 and ov_y > 0.0:
                    moved = True
                    # Push apart preferentially along the axis of smaller overlap (or deterministic angle)
                    if ov_y <= ov_x:
                        sign_y = 1.0 if dy >= 0 else -1.0
                        if abs(dy) < 1e-5:
                            sign_y = 1.0 if (i % 2 == 0) else -1.0
                        push = 0.55 * ov_y
                        pos[i][1] += sign_y * push
                        pos[j][1] -= sign_y * push
                        # Add slight horizontal shear to avoid vertical stacking
                        shear = 0.18 * ov_y * (1.0 if dx >= 0 else -1.0)
                        pos[i][0] += shear
                        pos[j][0] -= shear
                    else:
                        sign_x = 1.0 if dx >= 0 else -1.0
                        if abs(dx) < 1e-5:
                            sign_x = 1.0 if (i % 2 == 0) else -1.0
                        push = 0.55 * ov_x
                        pos[i][0] += sign_x * push
                        pos[j][0] -= sign_x * push
            # Gentle spring tether toward own marker + clamp to map bounds
            tx, ty = points[i]
            dist = math.hypot(pos[i][0] - tx, pos[i][1] - ty)
            if dist > 4.2:
                scale = 4.2 / dist
                pos[i][0] = tx + (pos[i][0] - tx) * scale
                pos[i][1] = ty + (pos[i][1] - ty) * scale
            pos[i][0] = max(x_lo, min(x_hi, pos[i][0]))
            pos[i][1] = max(y_lo, min(y_hi, pos[i][1]))
        if not moved:
            break

    return [(round(p[0], 3), round(p[1], 3)) for p in pos]


def _plot_arabia_lahajat_map_ax(ax: Any, text_res: Dict[str, Any]) -> None:
    """Plot schematic classical Arabian Peninsula dialect map using deterministic repulsion + adjustText."""
    from matplotlib.lines import Line2D  # type: ignore

    ax.set_facecolor("#EBF5FB")
    coast_lon = [pt[0] for pt in ARABIA_COASTLINE]
    coast_lat = [pt[1] for pt in ARABIA_COASTLINE]
    ax.fill(coast_lon, coast_lat, facecolor="#FBF5E6", edgecolor="#8D6E63", linewidth=1.3, zorder=1)

    phenom_colors = {
        "imalah": "#1D4ED8",
        "hamz_tahqiq_tashil": "#0D9488",
        "ananah": "#D97706",
        "kaskasah": "#7C3AED",
        "kashkashah": "#DB2777",
        "tamtamaniyyah": "#DC2626",
        "fakhfakhah": "#059669",
        "istibdal": "#EA580C",
        "idgham": "#4F46E5",
        "itba_harakat": "#0891B2",
        "iskan_takhfif": "#9333EA",
        "general_lughah": "#64748B",
    }
    phenom_ar_labels = {
        **{k: str(v["arabic"]) for k, v in LAHAJAT_PHENOMENA_SPECS.items()},
        "general_lughah": "لغة عامة",
    }

    rows = _get_synced_lahajat_rows(text_res)
    max_m = max((int(r.get("total_mentions") or 0) for r in rows), default=1)
    seen_doms: List[str] = []
    points: List[Tuple[float, float]] = []
    raw_labels: List[str] = []
    counts_list: List[int] = []
    xs: List[float] = []
    ys: List[float] = []
    for r in rows:
        lon = float(r.get("lon") or 43.0)
        lat = float(r.get("lat") or 23.0)
        cnt = int(r.get("total_mentions") or 0)
        dom = str(r.get("dominant_phenomenon") or "general_lughah")
        if dom not in seen_doms and cnt > 0:
            seen_doms.append(dom)
        col = phenom_colors.get(dom, "#64748B")
        size = 55.0 + (260.0 * (cnt / max(1, max_m))) if cnt > 0 else 32.0
        alpha = 0.88 if cnt > 0 else 0.4
        ax.scatter([lon], [lat], s=size, color=col, alpha=alpha, edgecolors="#1A202C", linewidth=0.9, zorder=4)
        points.append((lon, lat))
        xs.append(lon)
        ys.append(lat)
        counts_list.append(cnt)
        raw_labels.append(f"{r['tribe']} ({cnt})" if cnt > 0 else str(r["tribe"]))

    label_coords = _compute_repelled_label_positions(points, raw_labels, xlim=(33.5, 61.0), ylim=(11.5, 33.5))
    label_texts: List[Any] = []
    for (lon, lat), (lx, ly), raw_lbl, cnt in zip(points, label_coords, raw_labels, counts_list):
        if math.hypot(lx - lon, ly - lat) > 0.75:
            ax.plot([lon, lx], [lat, ly], color="#64748B", linewidth=0.7, linestyle="-", alpha=0.75, zorder=3)
        txt = ax.text(
            lx,
            ly,
            ar(raw_lbl),
            fontsize=9.5,
            ha="center",
            va="center",
            fontweight="bold" if cnt > 0 else "normal",
            color="#0F172A",
            zorder=6,
        )
        apply_text_halo(txt, linewidth=3.0, foreground="white")
        label_texts.append(txt)

    ax.set_xlim(33.5, 61.0)
    ax.set_ylim(11.5, 33.5)

    # Optional adjustText fine pass when installed
    adjust_map_labels(
        ax,
        label_texts,
        x=xs,
        y=ys,
        arrowprops={"arrowstyle": "-", "color": "#555", "lw": 0.7},
    )

    # Color legend for dominant phenomena
    if seen_doms:
        color_handles = [
            Line2D(
                [0], [0],
                marker="o",
                color="w",
                label=ar(phenom_ar_labels.get(d, d)),
                markerfacecolor=phenom_colors.get(d, "#64748B"),
                markeredgecolor="#1A202C",
                markersize=7.5,
            )
            for d in seen_doms[:6]
        ]
        color_leg = ax.legend(
            handles=color_handles,
            title=ar("الظاهرة الغالبة"),
            fontsize=9.5,
            title_fontsize=10,
            loc="lower left",
            frameon=True,
            framealpha=0.92,
        )
        ax.add_artist(color_leg)

    # Bubble-size legend for mention counts
    size_ticks = sorted({1, max(1, max_m // 2), max(1, max_m)})
    size_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            label=ar(f"{t}"),
            markerfacecolor="#94A3B8",
            markeredgecolor="#1A202C",
            markersize=math.sqrt(55.0 + (260.0 * (t / max(1, max_m)))) * 0.62,
        )
        for t in size_ticks
    ]
    ax.legend(
        handles=size_handles,
        title=ar("Mentions"),
        fontsize=9.5,
        title_fontsize=10,
        loc="lower right",
        frameon=True,
        framealpha=0.92,
    )

    ax.set_xlabel(ar("Longitude (°E)"), fontsize=10)
    ax.set_ylabel(ar("Latitude (°N)"), fontsize=10)
    ax.set_title(ar("خريطة اللهجات العربية الكلاسيكية (الجزيرة العربية)"), fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)


def _plot_lahajat_heatmap_ax(ax: Any, text_res: Dict[str, Any]) -> None:
    """Plot tribe x phonological phenomenon frequency heatmap, hiding all-zero phenomenon columns."""
    rows = _get_synced_lahajat_rows(text_res)
    all_pkeys = list(LAHAJAT_PHENOMENA_SPECS.keys()) + ["general_lughah"]
    raw_ar_map = {pk: str(LAHAJAT_PHENOMENA_SPECS[pk]["arabic"]) for pk in LAHAJAT_PHENOMENA_SPECS}
    raw_ar_map["general_lughah"] = "لغة عامة"

    full_mat = (
        np.array([[int(r.get(pk) or 0) for pk in all_pkeys] for r in rows], dtype=float)
        if rows
        else np.zeros((1, len(all_pkeys)))
    )
    col_sums = full_mat.sum(axis=0) if full_mat.size else np.zeros(len(all_pkeys))
    nonzero_idx = [j for j, s in enumerate(col_sums) if s > 0]
    zero_idx = [j for j, s in enumerate(col_sums) if s <= 0]

    if nonzero_idx:
        shown_pkeys = [all_pkeys[j] for j in nonzero_idx]
        mat = full_mat[:, nonzero_idx]
    else:
        shown_pkeys = all_pkeys
        mat = full_mat
        zero_idx = []

    xlabels = [ar(raw_ar_map[pk]) for pk in shown_pkeys]
    vmax = float(np.max(mat)) if mat.size else 0.0
    ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(1.0, vmax))
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([ar(str(r["tribe"])) for r in rows], fontsize=10)
    ax.set_xticks(np.arange(len(shown_pkeys)))
    ax.set_xticklabels(xlabels, rotation=28, ha="right", fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = int(mat[i, j])
            if v > 0:
                txt_col = "#FFFFFF" if (vmax > 0 and v > 0.5 * vmax) else "#1A202C"
                ax.text(j, i, ar(str(v)), ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col)
    if zero_idx:
        zero_names = "، ".join(raw_ar_map[all_pkeys[j]] for j in zero_idx)
        ax.set_xlabel(
            ar(f"ظواهر غير مرصودة (0): {zero_names}", max_len=90),
            fontsize=9.5,
            color="#475569",
            labelpad=8,
        )
    ax.set_title(ar("مصفوفة القبائل × الظواهر الصوتية"), fontsize=11, fontweight="bold")


def render_phonology_chart(
    mode: str,
    audio_res: Optional[Dict[str, Any]],
    text_res: Optional[Dict[str, Any]],
    output_dir: Path,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Render RTL-safe preview_chart.png (<= 256 KB) for audio_qiraat, text_lahajat, or both."""
    chart_path = output_dir / "preview_chart.png"
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        configure_arabic_matplotlib(cache_dir=cache_dir)

        if mode == "both" and audio_res and text_res:
            fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), dpi=200)
            _plot_vowel_space_ax(axes[0, 0], audio_res)
            _plot_madd_ratios_ax(axes[0, 1], audio_res)
            _plot_arabia_lahajat_map_ax(axes[1, 0], text_res)
            _plot_lahajat_heatmap_ax(axes[1, 1], text_res)
        elif mode == "text_lahajat" and text_res:
            fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=200)
            _plot_arabia_lahajat_map_ax(axes[0], text_res)
            _plot_lahajat_heatmap_ax(axes[1], text_res)
        elif audio_res:
            fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), dpi=200)
            _plot_vowel_space_ax(axes[0], audio_res)
            _plot_madd_ratios_ax(axes[1], audio_res)
        else:
            return _write_minimal_png(chart_path)

        fig.tight_layout()
        saved = save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            max_bytes=250_000,
            dpi=200,
            pad_inches=0.25,
            stage="lab_qiraat_phonology.render_phonology_chart",
        )
        plt.close(fig)
        return saved or _write_minimal_png(chart_path)
    except Exception as exc:
        log_plot_failure("lab_qiraat_phonology.render_phonology_chart", exc)
        return _write_minimal_png(chart_path)


# ---------------------------------------------------------------------------
# Recipe Entry Point
# ---------------------------------------------------------------------------


def run(ctx: Any) -> None:
    """Execute Zone 3 Turats Meja J (lab_qiraat_phonology)."""
    params = dict(getattr(ctx, "params", None) or {})
    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dir = Path(ctx.input_dir)
    cache_dir = Path(getattr(ctx, "cache_dir", out_dir / "_cache"))

    mode = str(params.get("mode") or "audio_qiraat").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"mode tidak valid: '{mode}'. Pilihan: {', '.join(VALID_MODES)}.")

    riwayah_labels = params.get("riwayah_labels")
    if riwayah_labels is not None and not isinstance(riwayah_labels, dict):
        raise ValueError("riwayah_labels harus berupa objek JSON {filename: label}.")

    raw_phenomena = params.get("target_phenomena")
    target_phenomena = list(raw_phenomena) if isinstance(raw_phenomena, list) and raw_phenomena else list(DEFAULT_PHENOMENA)
    f0_min = float(params.get("f0_min", 75.0))
    f0_max = float(params.get("f0_max", 500.0))
    max_formant_hz = float(params.get("max_formant_hz", 5500.0))
    ref_harakah_raw = params.get("reference_harakah_ms")
    reference_harakah_ms = float(ref_harakah_raw) if ref_harakah_raw is not None else None
    asr_model = str(params.get("asr_model") or "MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr").strip()

    raw_tribes = params.get("tribes_filter")
    tribes_filter = [str(t).strip() for t in raw_tribes if str(t).strip()] if isinstance(raw_tribes, list) and raw_tribes else list(DEFAULT_TRIBES)
    max_passages = int(params.get("max_passages", DEFAULT_MAX_PASSAGES))
    max_passages = max(MIN_MAX_PASSAGES, min(MAX_MAX_PASSAGES, max_passages))

    tokens = getattr(ctx, "tokens", None) or {}
    if tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(tokens["hf_token"])

    audio_res: Optional[Dict[str, Any]] = None
    text_res: Optional[Dict[str, Any]] = None

    # ---- Path A: Audio Qirāʾāt Acoustic Phonology ----
    if mode in ("audio_qiraat", "both"):
        audio_files = sorted(
            p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not audio_files:
            raise FileNotFoundError(
                "Tidak ada file audio (.wav/.mp3/.m4a/.ogg/.flac) ditemukan pada drive_input untuk mode audio_qiraat."
            )

        ctx.report_progress(15, f"Menyiapkan {len(audio_files)} file audio qirāʾāt untuk analisis akustik...")
        if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
            ctx.drive_io.sync_cache_bundle("lab_meja_b_hf", cache_dir / "hf")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            wav_dir = tdir / "wavs"
            wav_dir.mkdir()
            wav_items: List[Dict[str, str]] = []

            for idx, src in enumerate(audio_files):
                dst_wav = wav_dir / f"{idx:03d}_{src.stem}.wav"
                if src.suffix.lower() == ".wav":
                    dst_wav.write_bytes(src.read_bytes())
                else:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst_wav)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                wav_items.append({"orig_name": src.name, "wav_path": str(dst_wav)})

            # On Colab (/tmp/colab_hub exists) when parselmouth isn't in the base env,
            # reuse shared audio venv with identical pinned constraints to Meja B.
            use_colab_venv = (
                importlib.util.find_spec("parselmouth") is None
                and Path("/tmp/colab_hub").exists()
                and "PYTEST_CURRENT_TEST" not in os.environ
            )
            if use_colab_venv:  # pragma: no cover - Colab runtime path
                ctx.report_progress(25, "Menyiapkan venv uv audio Meja J (berbagi pustaka Praat/Librosa dengan Meja B)...")
                constraints = resolve_constraints_path("lab_qiraat_phonology.txt")
                if constraints is None:
                    constraints = resolve_constraints_path("lab_acoustic_phonetics.txt")
                py_bin = ensure_recipe_venv(
                    "lab_acoustic_phonetics",
                    packages=[
                        "praat-parselmouth",
                        "librosa",
                        "soundfile",
                        "scipy",
                        "numpy",
                        "matplotlib",
                        "pyarrow",
                        "transformers",
                        "arabic-reshaper",
                        "python-bidi",
                        "adjustText",
                        "fpdf2",
                        "uharfbuzz",
                    ],
                    constraints_path=constraints,
                    system_site_packages=True,
                )
                cfg_json = tdir / "audio_cfg.json"
                res_json = tdir / "audio_res.json"
                cfg_json.write_text(
                    json.dumps(
                        {
                            "wav_items": wav_items,
                            "output_dir": str(out_dir),
                            "riwayah_labels": riwayah_labels,
                            "f0_min": f0_min,
                            "f0_max": f0_max,
                            "max_formant_hz": max_formant_hz,
                            "reference_harakah_ms": reference_harakah_ms,
                            "target_phenomena": target_phenomena,
                            "use_asr": True,
                            "asr_model": asr_model,
                            "result_json": str(res_json),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                ctx.report_progress(45, "Menjalankan ekstraksi forman F1/F2/F3, imālah, madd, & TextGrid...")
                runner_dir = str(Path(__file__).resolve().parents[1] / "runner")
                recipes_dir = str(Path(__file__).resolve().parent)
                cmd_code = (
                    f"import sys; sys.path[:0]=[{runner_dir!r},{recipes_dir!r}]; "
                    f"import lab_qiraat_phonology as m; m._run_audio_worker(sys.argv[1])"
                )
                run_worker_subprocess(
                    [str(py_bin), "-c", cmd_code, str(cfg_json)],
                    label="lab_qiraat_phonology audio worker",
                    stderr_tail_lines=40,
                )
                audio_res = json.loads(res_json.read_text(encoding="utf-8"))
            else:
                ctx.report_progress(45, "Menjalankan ekstraksi forman F1/F2/F3, imālah, madd, & TextGrid...")
                audio_res = _analyze_audio_batch(
                    wav_items=wav_items,
                    output_dir=out_dir,
                    riwayah_labels=riwayah_labels,
                    f0_min=f0_min,
                    f0_max=f0_max,
                    max_formant_hz=max_formant_hz,
                    reference_harakah_ms=reference_harakah_ms,
                    target_phenomena=target_phenomena,
                    use_asr=False,
                )

        if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None) and (cache_dir / "hf").exists():
            ctx.drive_io.upload_cache_bundle_atomic("lab_meja_b_hf", cache_dir / "hf")

    # ---- Path B: Text Lahajāt Classical Dialect Cartography ----
    if mode in ("text_lahajat", "both"):
        ctx.report_progress(60, "Memindai korpus gramatika/qirāʾāt untuk atribusi lahajāt kabilah klasik...")
        passages = load_corpus_records(input_dir, max_pages=max_passages, sanitize=True)
        if not passages:
            raise FileNotFoundError(
                "Tidak ada korpus teks (corpus.jsonl / book_*.md / *.txt) ditemukan pada drive_input untuk mode text_lahajat."
            )
        text_res = extract_lahajat_from_passages(
            passages,
            tribes_filter=tribes_filter,
            max_passages=max_passages,
        )

        with (out_dir / "lahajat_extractions.jsonl").open("w", encoding="utf-8") as fh:
            for ext in text_res["extractions"]:
                fh.write(json.dumps(ext, ensure_ascii=False) + "\n")

        fallback_mat = {
            "tribe": tribes_filter[0] if tribes_filter else "حجاز",
            "region": "Arabian Peninsula",
            "lon": 39.8,
            "lat": 22.8,
            "total_mentions": 0,
            "dominant_phenomenon": "",
            **{pk: 0 for pk in LAHAJAT_PHENOMENA_SPECS},
            "general_lughah": 0,
        }
        _write_parquet(text_res["matrix_rows"], fallback_mat, out_dir / "lahajat_matrix.parquet")

    # ---- Unified Summary, Chart, PDF & SUMMARY_FOR_GEMINI.md ----
    ctx.report_progress(80, "Menyusun phonology_summary.json, preview_chart.png, dan report.pdf...")
    summary_payload: Dict[str, Any] = {
        "recipe": "lab_qiraat_phonology",
        "mode": mode,
        "target_phenomena": target_phenomena,
        "f0_range_hz": [f0_min, f0_max],
        "max_formant_hz": max_formant_hz,
        "reference_harakah_ms": reference_harakah_ms,
        "audio_qiraat": audio_res,
        "text_lahajat": (
            {
                "passages_scanned": text_res["passages_scanned"],
                "extractions_count": text_res["extractions_count"],
                "unique_extractions": text_res["unique_extractions"],
                "total_tribe_mentions": text_res["total_tribe_mentions"],
                "tribes_detected": text_res["tribes_detected"],
                "qurra_detected": text_res["qurra_detected"],
                "tribe_totals": text_res["tribe_totals"],
                "qurra_totals": text_res["qurra_totals"],
                "qurra_phenomena": text_res["qurra_phenomena"],
                "phenomena_totals": text_res["phenomena_totals"],
                "matrix_rows": text_res["matrix_rows"],
                "sample_extractions": text_res["extractions"][:15],
            }
            if text_res
            else None
        ),
    }
    (out_dir / "phonology_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chart_path = render_phonology_chart(mode, audio_res, text_res, out_dir, cache_dir=cache_dir)

    highlights: List[str] = []
    pdf_sections: List[Tuple[str, str]] = []

    if audio_res:
        comp = audio_res.get("imalah_comparison") or {}
        highlights.append(
            f"Audio Qirāʾāt: {audio_res['files_analyzed']} file ({audio_res['total_segments']} segmen); "
            f"referensi fatḥ = {comp.get('reference_riwayah', '-')} "
            f"(F1={comp.get('reference_f1_hz', 0)} Hz, F2={comp.get('reference_f2_hz', 0)} Hz)."
        )
        audio_lines = []
        for fs in audio_res["file_summaries"]:
            line = (
                f"- {fs['riwayah']} ({fs['file']}): F1={fs['f1_mean_hz']} Hz, F2={fs['f2_mean_hz']} Hz, "
                f"kelas={fs['imalah_class']} (ΔF1={fs.get('delta_f1_hz', 0)} Hz, ΔF2={fs.get('delta_f2_hz', 0)} Hz, "
                f"ΔBark={fs.get('bark_shift_distance', 0)}), ref_harakah={fs['reference_harakah_ms']} ms ({fs['tempo_style']}), "
                f"max_madd={fs['max_harakat_ratio']} harakat."
            )
            audio_lines.append(line)
        highlights.extend(audio_lines[:5])
        pdf_sections.append(("Qirāʾāt Acoustic Measurements (Imālah & Madd)", "\n".join(audio_lines[:25])))

    if text_res:
        top_tribes = sorted(text_res["tribe_totals"].items(), key=lambda kv: kv[1], reverse=True)[:5]
        top_tribes_str = ", ".join(f"{t}={c}" for t, c in top_tribes) or "tidak ada"
        highlights.append(
            f"Lahajāt Klasik: {text_res['unique_extractions']} ekstraksi unik "
            f"({text_res['total_tribe_mentions']} penyebutan kabilah) dari {text_res['passages_scanned']} "
            f"halaman/pasal ({text_res['tribes_detected']} kabilah aktif, {text_res['qurra_detected']} qurra'; teratas: {top_tribes_str})."
        )
        cite_lines = [
            f"- {e['citation']} [{', '.join(e['tribes'])} | {', '.join(e['phenomena'])}]: {e['excerpt'][:180]}"
            for e in text_res["extractions"][:15]
        ]
        pdf_sections.append(
            (
                "Classical Lahajāt Attributions & Citations",
                "\n".join(cite_lines) if cite_lines else "Tidak ada atribusi lahajāt yang cocok.",
            )
        )

    render_report_pdf(
        out_dir,
        title="Meja J — Qirāʾāt Acoustic Phonology & Classical Lahajāt Report",
        sections=[("Key Findings", "\n".join(highlights)), *pdf_sections],
        image_paths=[chart_path] if chart_path and chart_path.exists() else [],
        rtl=False,
    )

    write_summary_markdown(
        out_dir,
        title="Meja J — Qirāʾāt Acoustic Phonology & Classical Lahajāt (lab_qiraat_phonology)",
        metadata={
            "mode": mode,
            "target_phenomena": ", ".join(target_phenomena),
            "audio_files": audio_res["files_analyzed"] if audio_res else 0,
            "lahajat_extractions": text_res["extractions_count"] if text_res else 0,
            "unique_extractions": text_res["unique_extractions"] if text_res else 0,
            "total_tribe_mentions": text_res["total_tribe_mentions"] if text_res else 0,
            "tribes_detected": text_res["tribes_detected"] if text_res else 0,
            "qurra_detected": text_res["qurra_detected"] if text_res else 0,
        },
        highlights=highlights or ["Analisis fonologi qirāʾāt & lahajāt selesai."],
    )
    ctx.report_progress(95, "Meja J (lab_qiraat_phonology) selesai.")
