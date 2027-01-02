"""Zone 3 Recipe (Turats — Meja F): Hybrid Balaghah, Badi' & Majaz Rhetoric Laboratory.

Two-layer hybrid architecture:
  Layer (a) Deterministic-phonological (fast, CPU-testable):
    - Saj' (السجع) density via fashilah clause-end rhyme chains
    - Jinas Tamm & Jinas Naqis / Qalb (الجناس التام والناقص) via consonantal edit distance & root matching
    - Tibaq (Ijab & Salb) and Muqabalah (الطباق والمقابلة) via classical Arabic antonym lexicon & semantic axis projection
    - Matbu' vs Masnu' stylistic balance index (مطبوع مقابل مصنوع)
  Layer (b) Optional Neural Majaz Stage (`enable_majaz_llm`, default true on L4/A100):
    - Calls isolated `/tmp/venv_vllm` worker (`runner/workers/vllm_batch_worker.py`) with strict JSON schema
      to annotate Isti'arah (استعارة), Tasybih (تشبيه), and Kinayah (كناية) with scholarly explanations.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from corpus_loader import load_corpus_records
try:
    from corpus_utils import stratified_sample_pages, strip_turats_editorial_apparatus
except ImportError:
    from runner.corpus_utils import stratified_sample_pages, strip_turats_editorial_apparatus
try:
    from plot_utils import ar, configure_arabic_matplotlib, save_figure_safely
except ImportError:
    from runner.plot_utils import ar, configure_arabic_matplotlib, save_figure_safely
from reporting import (
    ensure_arabic_shaping_libs,
    find_arabic_font,
    format_arabic_label,
    render_report_pdf,
    save_preview_chart,
    shape_arabic_text,
    write_summary_markdown,
)
from uv_env import (
    ensure_vllm_venv,
    resolve_constraints_path,
    resolve_worker_script_path,
)

_WORKERS_DIR = Path(__file__).resolve().parents[1] / "runner" / "workers"
if str(_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKERS_DIR))
_COLAB_WORKERS_DIR = Path("/tmp/colab_hub/runner/workers")
if _COLAB_WORKERS_DIR.exists() and str(_COLAB_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_COLAB_WORKERS_DIR))

from vllm_batch_worker import (  # noqa: E402
    CHECKPOINT_EVERY_PAGES,
    detect_gpu_vram_gb,
    select_vllm_model_profile,
)

RECIPE_META = {
    "name": "lab_balaghah_rhetoric",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

VALID_GROUP_BY: Tuple[str, ...] = ("chapter", "book", "author", "century")
DEFAULT_GROUP_BY = "chapter"
DEFAULT_MAX_PAGES = 500
DEFAULT_MIN_SAJ_RUN = 2
CORPUS_EXTS = (".jsonl", ".parquet", ".txt", ".md", ".markdown", ".ara1")

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0671]+")
_CLAUSE_SPLIT_RE = re.compile(r"[،؛\.\!\؟\?\:\n]+")
_SENT_SPLIT_RE = re.compile(r"[\.\!\؟\?\؛\n]+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Common Arabic function words excluded from Jinas detection to avoid noise
_ARABIC_STOPWORDS = frozenset(
    {
        "في", "من", "الي", "علي", "عن", "مع", "ان", "انما", "وانما", "فانما", "كانما", "لكنما",
        "او", "واو", "ام", "وام", "بل", "وبل", "ثم", "وثم", "فثم",
        "قد", "لقد", "ولقد", "فلقد", "كان", "كانت", "كانوا", "كنت", "كنا", "كنتم",
        "يكون", "تكون", "اكون", "نكون", "يكونوا", "فكان", "وكان",
        "يكن", "تكن", "اكن", "نكن", "ليكن", "فليكن", "ولم", "فلم", "فلن", "ولن", "الم",
        "لكن", "ولكن", "فلكن", "لكنه", "لكنها", "لكنهم", "لكني", "لكنك",
        "الا", "والا", "فالا", "لئلا", "كيلا", "اما", "واما", "فاما",
        "مما", "فيما", "عما", "بما", "عمن", "ممن", "فيمن", "فمن", "ومن", "لمن", "بمن",
        "كلما", "مهما", "حيثما", "اينما", "كيفما", "ايا", "ايها", "ايتها",
        "قال", "قالت", "قالوا", "قلت", "قلنا", "يقول", "تقول", "اقول", "نقول",
        "فقال", "وقال", "فقالت", "وقالت", "فقلت", "وقلت", "يقال", "ويقال", "فيقال", "قيل", "وقيل", "فقيل",
        "روي", "وروي", "ذكر", "وذكر", "راجع",
        "هذا", "هذه", "وهذا", "فهذا", "وهذه", "فهذه", "هذان", "هذين", "هاتان", "هاتين",
        "هؤلاء", "وهؤلاء", "فهؤلاء", "اولئك", "واولئك", "فاولئك", "ذاك", "ذلكم", "تلكم",
        "ذلك", "تلك", "وذلك", "فذلك", "وتلك", "فتلك",
        "الذي", "التي", "الذين", "والذي", "والتي", "فالذي", "فالتي",
        "اللاتي", "اللواتي", "اللذان", "اللذين", "اللتان", "اللتين",
        "هو", "هي", "هم", "هن", "هما", "وهما", "فهما", "وهن", "فهن",
        "انا", "انت", "انتم", "انتما", "انتن", "وانت", "فانت", "وانا", "فانا", "نحن", "ونحن", "فنحن",
        "وهو", "وهي", "وهم", "فهو", "فهي", "فهم",
        "اياك", "اياه", "اياها", "اياهم", "ايانا",
        "فان", "وان", "انه", "انها", "انهم", "انك", "اني", "انني", "فاني", "واني",
        "فانه", "وانه", "لانه", "لانها", "لانهم", "بانه", "بانها", "بانهم",
        "كانه", "كانها", "كانهم", "منذ", "مذ", "رب", "ربما", "سوف", "لعل", "ليت",
        "وما", "فما", "ولا", "فلا", "كما", "وكما", "فكما", "لما", "ولما", "فلما",
        "اذا", "واذا", "فاذا", "اذ", "واذ", "فاذ", "حيث", "وحيث", "فحيث", "بين", "وبين", "فبين",
        "عند", "عندي", "عندك", "عنده", "عندها", "عندهم", "عندهما", "لديهما",
        "بعد", "وبعد", "فبعد", "قبل", "وقبل", "فقبل", "غير", "وغير", "فغير",
        "كل", "وكل", "فكل", "لكل", "بكل", "فلكل", "ولكل", "كلها", "كلهم",
        "بعض", "وبعض", "فبعض", "بعضها", "بعضهم", "اي", "واي", "فاي", "وفي", "ففي",
        "ليس", "ليست", "وليس", "فليس", "حتي", "نحو", "مثل", "مثلا", "فقد", "وقد",
        "عليك", "عليه", "عليها", "عليهم", "عليهما", "اليه", "اليها", "اليهم", "اليهما", "اليك",
        "منه", "منها", "منهم", "منهما", "منك", "مني", "عنه", "عنها", "عنهم", "عنهما", "عنك", "عني",
        "فيه", "فيها", "فيهم", "فيهما", "فيك", "له", "لها", "لهم", "لهما", "لك", "لي",
        "به", "بها", "بهم", "بهما", "بك", "بي", "لدي", "لديه", "لديها",
        "معه", "معها", "معهم", "معهما", "كذلك", "وكذلك", "فكذلك", "هكذا", "وهكذا", "فهكذا",
        "متي", "فمتي", "اين", "واين", "فاين", "كيف", "وكيف", "فكيف", "لماذا", "ماذا", "هل", "وهل", "فهل",
        "نعم", "كلا", "بلي", "اجل", "حاشا", "خلا", "عدا", "سوي", "دون", "فوق", "تحت", "امام", "وراء", "خلف", "حول", "خلال", "اثناء",
        "الخ", "والخ", "ابو", "ابي", "ابا", "بن", "ابن", "بنت", "ذو", "ذي", "ذا",
        "اخو", "اخي", "اخا", "ايضا", "وايضا", "فقط", "اه", "انتهي", "انظر", "يعني", "اعني",
        "تعالي", "رحمه", "رضي", "صلي", "وسلم",
    }
)

# Curated Classical Arabic homonym stems eligible for Jinas Tamm when contrasting in definite/indefinite form
_CLASSICAL_HOMONYM_STEMS = frozenset(
    {
        "ساعة", "ساعه", "يحيي", "يحي", "مغرب", "شام", "خال",
        "جوار",
    }
)

_NEGATION_PARTICLES = frozenset({
    "لا", "لم", "لن", "ليس", "ليست", "غير", "بلا", "دون",
    "ولا", "فلا", "ولم", "فلم", "الم", "ألم", "ولن", "فلن",
    "وليس", "فليس", "وليست", "فليست", "وغير", "فغير", "وبلا", "فبلا", "ودون", "فدون",
})
_MA_NEGATION_PARTICLES = frozenset({"ما", "وما", "فما"})
_PROPER_NAME_EXCLUDE = frozenset({
    "سبكي", "السبكي", "جاحظ", "الجاحظ", "جرجاني", "الجرجاني",
    "قزويني", "القزويني", "سكاكي", "السكاكي", "سيبويه", "زمخشري", "الزمخشري",
    "تفتازاني", "التفتازاني", "مبرد", "المبرد", "اصمعي", "الأصمعي", "الاصمعي",
    "خليل", "الخليل", "اخفش", "الأخفش", "الاخفش", "فراء", "الفراء",
})
_ATTRIBUTION_PREFIX_WORDS = frozenset({"بن", "ابن", "ابو", "ابي", "الشيخ", "الامام", "العلامة", "قال"})
_CLAUSE_INITIAL_PARTICLES = frozenset({"و", "ف", "ثم", "بل", "لكن", "ولكن"})
_HIGH_HOMOGRAPH_ANTONYM_PAIRS = frozenset(
    {
        frozenset({"ذكر", "انثي"}),
        frozenset({"قديم", "حديث"}),
    }
)
_POETRY_LINE_RE = re.compile(
    r"(?:\.{3,}|\*{3,}|\t{2,}|={3,}|//\s*من\s+|[\u0621-\u064A][ \t]{4,}[\u0621-\u064A]|(?:^|\s)[«\"](?:[^»\"\n]{6,40})[ \t]{2,}(?:[^»\"\n]{6,40})[»\"])"
)
_POETRY_INTRO_LINE_RE = re.compile(
    r"(?:قال\s+الشاعر|أنشد|انشد|وقال\s+آخر|وقال\s+اخر|وقوله|من\s+(?:الطويل|البسيط|الكامل|الوافر|الرجز|الرمل|الخفيف|المتقارب|السريع|المنسرح|المجتث|الهزج|المديد))\s*[:\uFF1A]?\s*$"
)
_SAJ_INFLECTIONAL_1CHAR = frozenset({"ا", "ي", "و", "ه", "ت", "ن", "م", "ك"})
_SAJ_PRONOMINAL_2CHAR = frozenset({"ها", "هم", "هن", "كم", "نا", "تم", "تن", "ون", "ين", "كما", "هما", "تما"})
_SAJ_FUNCTION_ENDINGS = frozenset({
    "له", "لها", "لهم", "لهما", "لهن", "لنا", "لك", "لكم", "لكن",
    "به", "بها", "بهم", "بهما", "بهن", "بنا", "بك", "بكم", "بكن",
    "فيه", "فيها", "فيهم", "فيهما", "فيهن", "فينا", "فيك", "فيكم",
    "منه", "منها", "منهم", "منهما", "منهن", "منا", "منك", "منكم",
    "عنه", "عنها", "عنهم", "عنهما", "عنهن", "عنا", "عنك", "عنكم",
    "اليه", "اليها", "اليهم", "اليهما", "اليهن", "الينا", "اليك", "اليكم",
    "عليه", "عليها", "عليهم", "عليهما", "عليهن", "علينا", "عليك", "عليكم",
    "معه", "معها", "معهم", "معهما", "معهن", "معنا",
    "عنده", "عندها", "عندهم", "عندهما", "لديه", "لديها", "لديهم", "لديهما",
})
_SAJ_QUOTE_INTRO_VERBS = frozenset({
    "قال", "قالت", "قالوا", "قلت", "قلنا",
    "يقول", "تقول", "اقول", "نقول", "يقولون", "تقولون",
    "يقال", "قيل", "روي", "حكي", "انشد", "فذكر", "ذكر",
    "قوله", "مثاله", "ومثاله", "نحوه", "ونحوه",
})
_SAJ_HEADING_LINE_RE = re.compile(
    r"^\s*(?:باب|فصل|مسألة|مسالة|المسألة|تنبيه|خاتمة|مقدمة|فائدة)\b"
)
_SAJ_NUMBERED_LIST_RE = re.compile(r"^\s*[\d\u0660-\u0669]{1,3}\s*[\-\.\)]\s+")
_SAJ_QUOTE_COMMA_RE = re.compile(
    r"(?<![\u0621-\u064A])"
    r"((?:[وف][\u064B-\u065F\u0670]*)?"
    r"(?:قَالَ|قَالَتْ|قَالُوا|قُلْتُ|قُلْنَا|يَقُولُ|تَقُولُ|أَقُولُ|نَقُولُ|يُقَالُ|قِيلَ|رَوَى|حَكَى|"
    r"قال|قالت|قالوا|قلت|قلنا|يقول|تقول|اقول|نقول|أقول|يقال|قيل|روى|روي|حكى|حكي))"
    r"[،:]+"
)
_SAJ_PRONOMINAL_TA_SUFFIXES: Tuple[str, ...] = (
    "تهما", "تكما", "تهم", "تهن", "تكم", "تكن", "تها", "تنا", "ته", "تك",
    "هما", "كما", "هم", "هن", "كم", "كن", "ها", "نا", "ه", "ك",
)
_EDITORIAL_FOOTNOTE_LINE_RE = re.compile(
    r"^\s*(?:[\(\[]?\s*[\d\u0660-\u0669]{1,3}\s*[\)\]\-\.]\s*)?"
    r"(?:راجع|انظر|ينظر|قارن|الهامش|الحاشية|تخريج)\b"
)
_EDITORIAL_SEPARATOR_RE = re.compile(r"^[\s_=ـ\-]{5,}$")
_EDITORIAL_NUMBERED_REF_RE = re.compile(
    r"^\s*[\(\[]?\s*[\d\u0660-\u0669]{1,3}\s*[\)\]\-\.]\s*.*[\d\u0660-\u0669]+\s*/\s*[\d\u0660-\u0669]+"
)
_INLINE_EDITORIAL_PAREN_RE = re.compile(
    r"[\(\[]\s*(?:[\d\u0660-\u0669]{1,3}\s*[\)\]\-\.]\s*)?"
    r"(?:راجع|انظر|ينظر|قارن|الهامش|الحاشية|تخريج)\s+[^\)\]]{1,120}[\)\]]"
)
_INLINE_EDITORIAL_REF_RE = re.compile(
    r"(?:^|(?<=[\s.،؛:]))(?:[\(\[]\s*[\d\u0660-\u0669]{1,3}\s*[\)\]]\s*)?"
    r"(?:راجع|انظر|ينظر|قارن)\s+[^\n.؛!؟]{0,40}[\d\u0660-\u0669]+(?:\s*/\s*[\d\u0660-\u0669]+)?[^\n.؛!؟]{0,60}"
)
_ISNAD_OPENERS = frozenset({"حدثنا", "حدثني", "اخبرنا", "اخبرني", "انبانا", "روي", "سمعت", "عن"})
_MUDHARAAH_PREFIXES = frozenset({"ي", "ت", "ن", "ا"})

# Classical Arabic antonym pairs grouped by semantic axis (normalized orthographic stems)
# Format: (axis_name, positive_pole_stems, negative_pole_stems)
CLASSICAL_ANTONYM_AXES: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("light_dark", ("نور", "انوار", "ضياء", "اشراق", "فجر", "صبح", "نهار", "شمس", "ابيض", "بياض"), ("ظلم", "ظلام", "ظلمات", "ليل", "ليالي", "دجي", "غسق", "اسود", "سواد")),
    ("life_death", ("حي", "حياة", "احياء", "احيا", "يحيي", "عاش", "يعيش"), ("موت", "ميت", "اموات", "امات", "يميت", "فناء", "هلاك")),
    ("good_evil", ("خير", "خيرات", "طيب", "طيبات", "صالح", "صالحات", "معروف", "بر", "احسان", "فضيلة", "فضل"), ("شر", "شرور", "خبيث", "خبائث", "فاسد", "منكر", "اثم", "سوء", "رذيلة", "فساد")),
    ("truth_falsehood", ("حق", "صدق", "صادق", "صواب", "يقين", "هدي", "هداية", "رشاد", "ايمان", "مؤمن"), ("باطل", "كذب", "كاذب", "خطا", "شك", "ضلال", "ضلالة", "غي", "كفر", "كافر")),
    ("knowledge_ignorance", ("علم", "عالم", "علماء", "يعلم", "معرفة", "فهم", "حكمة", "عقل", "بصيرة"), ("جهل", "جاهل", "جهلاء", "يجهل", "غفلة", "عمي", "سفه", "حمق")),
    ("joy_sorrow", ("فرح", "سرور", "سعادة", "ضحك", "يضحك", "اضحك", "بشر", "نعيم", "راحة"), ("حزن", "غم", "شقاء", "بكاء", "بكي", "يبكي", "يبك", "ابكي", "كابة", "عذاب", "تعب")),
    ("rich_poor", ("غني", "اغنياء", "ثراء", "يسار"), ("فقر", "فقير", "فقراء", "فاقة")),
    ("many_few", ("كثرة", "كثير", "كثيرا", "زيادة"), ("قلة", "قليل", "قليلا", "نقص")),
    ("profit_loss", ("ربح", "نفع", "فائدة"), ("خسارة", "ضر", "ضرر")),
    ("high_low", ("سماء", "علو", "عالي", "اعلي", "رفعة", "صعود"), ("ارض", "سفل", "سافل", "اسفل", "ضعة", "هبوط")),
    ("honor_humiliation", ("عز", "عزة", "شرف"), ("ذل", "ذلة", "هوان")),
    ("big_small", ("كبير", "عظيم", "كبر"), ("صغير", "حقير", "صغر")),
    ("open_hidden", ("ظاهر", "علان", "علانية", "جهر", "بادي", "مكشوف", "شهادة"), ("باطن", "سر", "اسرار", "خفي", "خفاء", "مكتوم", "غيب")),
    ("near_far", ("قريب", "قرب", "دنو", "وصل", "وصال", "اقبال"), ("بعيد", "ابعد", "تباعد", "تبتعد", "ناي", "هجر", "ادبار")),
    ("gather_scatter", ("اجتماع", "جمع"), ("فصل", "فراق", "تفريق")),
    ("enter_exit", ("دخول",), ("خروج",)),
    ("start_end", ("اول", "بداية", "مبدا", "قديم", "تقديم", "سابق"), ("اخر", "نهاية", "ختام", "حديث", "تاخير", "لاحق")),
    ("awake_sleep", ("يقظة", "ايقاظ", "يقظان", "سهر", "قيام", "حركة"), ("نوم", "رقود", "راقد", "نائم", "سبات", "قعود", "سكون")),
    ("give_withhold", ("اعطي", "عطاء", "كرم", "جود", "انفاق", "سخاء"), ("منع", "يمنع", "بخل", "امساك", "شح")),
    ("lawful_unlawful", ("احل", "يحل", "حلال"), ("حرم", "يحرم", "حرام")),
    ("peace_war", ("سلم", "سلام", "امن", "امان"), ("حرب", "قتال", "خوف", "فزع")),
    ("love_hate", ("محبة", "حب", "ود", "مودة", "صديق"), ("بغض", "ابغض", "كره", "عداوة", "عدو")),
    ("hope_despair", ("رجاء", "امل"), ("ياس", "قنوط")),
    ("justice_injustice", ("عدل", "انصاف", "قسط"), ("ظلم", "جور")),
    ("gentleness_violence", ("رفق", "لين", "لطف"), ("عنف", "قسوة", "غلظة")),
    ("ease_hardship", ("يسر", "سهل", "سهولة", "رخاء", "سعة", "فرج"), ("عسر", "صعب", "صعوبة", "شدة", "ضيق", "كرب")),
    ("strength_weakness", ("قوة", "قوي", "اقوياء"), ("ضعف", "ضعيف", "ضعفاء")),
    ("health_illness", ("صحة", "صحيح", "عافية"), ("مرض", "مريض", "سقم", "سقيم", "داء")),
    ("youth_oldage", ("شباب", "شاب", "فتوة"), ("شيب", "شيخوخة", "هرم")),
    ("reward_punish", ("جنة", "ثواب", "اجر"), ("نار", "عقاب", "وزر")),
    ("praise_blame", ("مدح", "حمد", "ثناء"), ("ذم", "هجاء")),
    ("obedience_sin", ("طاعة", "تقوي"), ("معصية", "ذنب")),
    ("world_hereafter", ("دنيا",), ("اخرة",)),
    ("male_female", ("ذكر",), ("انثي",)),
)

_ANTONYM_BLOCKLIST = frozenset(
    {
        "سلمي", "السلمي", "تعالي", "وتعالي", "فتعالي",
        "وجود", "الوجود", "بوجود", "لوجود", "كوجود", "ووجود", "فوجود",
        "موجود", "الموجود", "موجودات", "ايجاد",
        "تاول", "التاول", "يتاول", "نتاول", "اتاول", "متاول", "تاويل", "التاويل",
    }
)
_WAW_INITIAL_ROOT_WORDS = frozenset(
    {
        "وجود", "وضوح", "وصول", "وقوع", "وقوف", "ولادة", "وفاة", "وصف", "وضع",
        "وعد", "وعيد", "وفاء", "وقاية", "وهم", "وحشة", "وحدة", "وزن", "وسع",
        "وسيلة", "وصية", "وطن", "ولي", "ولاية",
    }
)


def _build_antonym_lookup() -> Tuple[Dict[str, Tuple[str, int]], Dict[str, str]]:
    """Build stem -> (axis, pole_sign: +1/-1) and exact stem normalization lookup."""
    axis_map: Dict[str, Tuple[str, int]] = {}
    canonical: Dict[str, str] = {}
    for axis, pos_stems, neg_stems in CLASSICAL_ANTONYM_AXES:
        for s in pos_stems:
            axis_map[s] = (axis, 1)
            canonical[s] = s
        for s in neg_stems:
            axis_map[s] = (axis, -1)
            canonical[s] = s
    return axis_map, canonical


_ANTONYM_AXIS_MAP, _ANTONYM_CANON = _build_antonym_lookup()


# ---------------------------------------------------------------------------
# Arabic Phonological & Morphological Normalization Helpers
# ---------------------------------------------------------------------------

def normalize_arabic(text: str) -> str:
    """Strip harakat/tatwil and unify hamza/alif/ya forms."""
    s = _HARAKAT_TATWIL_RE.sub("", text or "")
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي")
    return s.strip()


def normalize_shamela_poetry_spacing(text: str) -> str:
    """Insert missing spaces between glued Shamela poetry hemistichs (syatr) while preserving line breaks."""
    if not text:
        return ""
    out_lines: List[str] = []
    for ln in text.splitlines():
        s = ln
        # 1. Tanwin only occurs at word end: split if directly followed by an Arabic letter
        s = re.sub(r"([\u064B-\u064D])([\u0621-\u064A\u0671])", r"\1 \2", s)
        # 2. Ta marbutah (ة) only occurs at word end: split if directly followed by an Arabic letter
        s = re.sub(r"(ة[\u064B-\u065F\u0670]*)([\u0621-\u064A\u0671])", r"\1 \2", s)
        # 3. Glued hemistich ending in long alif (ا) or vowelized letter before conjunction + new word
        #    e.g. أَطْيَبَهَاوَالْكُوسُ -> أَطْيَبَهَا وَالْكُوسُ, بَانَاوَقَطَّعُوا -> بَانَا وَقَطَّعُوا
        s = re.sub(
            r"([\u0621-\u064A][\u064B-\u065F\u0670]*ا)(و[\u064E]?ال[\u0652]?|ف[\u064E]?ال[\u0652]?)",
            r"\1 \2",
            s,
        )
        s = re.sub(
            r"((?:[\u0621-\u064A][\u064B-\u065F\u0670]*){3,})(وَ(?:ال|لَ|قَ|مَا|إِ|أَ|هَ|كُ|فِي|مِن|عَلَ|لَا|[\u0621-\u064A][\u064E-\u0652][\u0621-\u064A][\u0651]))",
            r"\1 \2",
            s,
        )
        # 4. Vocalized word ending in kasrah/dhammah/fathah directly before وَ + stem (e.g. مَأْنُوسِوَلَسْتُ)
        s = re.sub(
            r"((?:[\u0621-\u064A][\u064B-\u065F\u0670]*){2,}[\u0621-\u064A][\u064E-\u0650])(وَ(?:ال|لَ|قَ|مَا|إِ|أَ|لَسْت|لَيْس))",
            r"\1 \2",
            s,
        )
        out_lines.append(s)
    return "\n".join(out_lines)


def _strip_editorial_footnotes(text: str) -> str:
    """Strip muhaqqiq editorial apparatus and footnotes via canonical `strip_turats_editorial_apparatus`."""
    if not text:
        return ""
    cleaned, _, _ = strip_turats_editorial_apparatus(text)
    cleaned = _INLINE_EDITORIAL_PAREN_RE.sub(" ", cleaned)
    cleaned = _INLINE_EDITORIAL_REF_RE.sub(" ", cleaned)
    return cleaned.strip()


def _extract_centered_context(text: str, span_start: int, span_end: int, radius: int = 120) -> str:
    """Extract a +-radius char window centered on [span_start, span_end] so target phrases stay visible."""
    if not text:
        return ""
    n = len(text)
    s0 = max(0, min(span_start, n))
    e0 = max(s0, min(span_end, n))
    lo = max(0, s0 - radius)
    hi = min(n, e0 + radius)
    if lo > 0:
        sp = text.find(" ", lo, min(s0, lo + 25))
        if sp != -1:
            lo = sp + 1
    if hi < n:
        sp = text.rfind(" ", max(e0, hi - 25), hi)
        if sp != -1:
            hi = sp
    snippet = text[lo:hi].strip()
    if lo > 0:
        snippet = "..." + snippet
    if hi < n:
        snippet = snippet + "..."
    return snippet


def strip_light_affixes(token: str) -> str:
    """Lightly strip Arabic definite article and single-letter proclitics/enclitics for lexical matching."""
    w = normalize_arabic(token)
    if len(w) <= 2 or w in _ANTONYM_BLOCKLIST or w in _WAW_INITIAL_ROOT_WORDS:
        return w
    stripped_al = False
    # Strip conjunction/preposition proclitics before 'ال' or stem
    for pref in ("وال", "فال", "بال", "كال", "لل", "فل", "ول"):
        if w.startswith(pref) and len(w) - len(pref) >= 3:
            w = w[len(pref) :]
            stripped_al = True
            break
    else:
        if w.startswith("ال") and len(w) >= 5:
            w = w[2:]
            stripped_al = True
        elif len(w) >= 4 and w[0] in ("و", "ف", "ب", "ل", "ك") and w not in _ANTONYM_AXIS_MAP:
            cand = w[1:]
            if cand in _ANTONYM_AXIS_MAP or (cand.startswith("ال") and len(cand) >= 5):
                if cand.startswith("ال") and len(cand) >= 5:
                    w = cand[2:]
                    stripped_al = True
                else:
                    w = cand

    # Strip common possessive/object pronominal suffixes if stem remains >= 3
    if w not in _ANTONYM_AXIS_MAP:
        for suf in ("هم", "هن", "كم", "كن", "نا", "ها", "ون", "ين", "ان", "وا", "تم", "تن"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                cand = w[: -len(suf)]
                if cand in _ANTONYM_AXIS_MAP or len(cand) >= 3:
                    w = cand
                    break
        allowed_single_sufs = ("ه", "ك", "ا", "ت") if stripped_al else ("ه", "ك", "ي", "ا", "ت")
        if w not in _ANTONYM_AXIS_MAP and len(w) >= 4 and w[-1] in allowed_single_sufs:
            cand = w[:-1]
            if cand in _ANTONYM_AXIS_MAP:
                w = cand

    return w


def tokenize_arabic_words(text: str) -> List[str]:
    return [m.group(0) for m in _ARABIC_WORD_RE.finditer(normalize_arabic(text))]


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


# ---------------------------------------------------------------------------
# Layer (a): Deterministic-Phonological Badi' Detectors (CPU-Ready)
# ---------------------------------------------------------------------------

def extract_fashilah_rhyme(word: str) -> str:
    """Extract phonological clause-final rhyme signature (rawiyy + optional preceding mad) preserving ة vs ه."""
    w = normalize_arabic(word)
    if len(w) < 2:
        return ""
    # Strip trailing tanwin-alif (e.g., قليلا -> قليل) while keeping -اء/-ا stems and pronominal -ها/-نا/-ما/-هما/-كما
    if (
        len(w) >= 4
        and w.endswith("ا")
        and w[-2] not in ("ء", "ا", "و", "ي", "ه", "ن", "م")
    ):
        w = w[:-1]
    if len(w) >= 3 and w[-2] in ("ا", "و", "ي"):
        return w[-2:]
    return w[-2:] if len(w) >= 2 else w


def _is_isnad_or_name_chain_clause(clause: str) -> bool:
    """Return True if clause is a genealogical name chain / isnad (e.g. 'حدثنا ... بن ... بن ...')."""
    words = tokenize_arabic_words(clause)
    if not words:
        return False
    ibn_count = sum(1 for w in words if w in ("بن", "ابن"))
    if ibn_count >= 2:
        return True
    if ibn_count >= 1 and (words[0] in _ISNAD_OPENERS or any(w in ("بن", "ابن") for w in words[-3:])):
        return True
    return False


def _strip_saj_wordform(word: str) -> str:
    w = normalize_arabic(word)
    if len(w) >= 4 and w[0] == "ل" and not w.startswith("لا"):
        w = w[1:]
    if (
        len(w) >= 4
        and w.endswith("ا")
        and w[-2] not in ("ء", "ا", "و", "ي", "ه", "ن", "م")
    ):
        w = w[:-1]
    return w


def _filter_prose_lines_for_saj(text: str) -> str:
    """Exclude poetry verse lines, short chapter headings, and numbered list items before prose Saj' analysis."""
    prose_lines: List[str] = []
    expect_verse_lines = 0
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            expect_verse_lines = 0
            continue
        if _POETRY_LINE_RE.search(s):
            continue
        if _SAJ_NUMBERED_LIST_RE.match(s):
            continue
        if _SAJ_HEADING_LINE_RE.match(s) and len(tokenize_arabic_words(s)) <= 8:
            continue
        if _POETRY_INTRO_LINE_RE.search(s):
            expect_verse_lines = 2
            continue
        if expect_verse_lines > 0:
            w_cnt = len(tokenize_arabic_words(s))
            if 2 <= w_cnt <= 14 and not re.search(r"[.؟!]", s[:-1]):
                expect_verse_lines -= 1
                continue
            expect_verse_lines = 0
        prose_lines.append(s)
    return "\n".join(prose_lines)


def _strip_saj_pronominal_clitic(word: str) -> str:
    """Strip trailing attached pronominal clitics (كما/هما/تما/هم/هن/كم/كن/ها/نا/ه/ك) to inspect stem fashilah."""
    w = _strip_saj_wordform(word)
    for suf in ("كما", "هما", "تما", "تهم", "تهن", "تها", "تكم", "تكن", "تنا", "هم", "هن", "كم", "كن", "ها", "نا", "تم", "تن"):
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            return w[: -len(suf)]
    return w


def _has_preclitic_2char_rhyme(w1: str, w2: str) -> bool:
    """Require at least 2 matching ending characters on the pre-clitic stem when both words share a pronominal clitic."""
    s1 = _strip_saj_pronominal_clitic(w1)
    s2 = _strip_saj_pronominal_clitic(w2)
    if s1 != _strip_saj_wordform(w1) and s2 != _strip_saj_wordform(w2):
        return len(s1) >= 2 and len(s2) >= 2 and s1[-2:] == s2[-2:]
    return True


def _is_pure_pronominal_or_ta_rhyme(w1: str, w2: str) -> bool:
    """Return True if two words rhyme only on shared pronominal/ta-marbutah suffix without valid distinct rawi."""
    for suf in _SAJ_PRONOMINAL_TA_SUFFIXES:
        if w1.endswith(suf) and w2.endswith(suf):
            b1 = w1[: -len(suf)]
            b2 = w2[: -len(suf)]
            if len(b1) >= 2 and len(b2) >= 2:
                if b1[-1] != b2[-1]:
                    return True
                if suf == "ه":
                    # Reject same-root pronominal -ه pairs (e.g. يفهمه / فهمه)
                    if _is_same_root_inflection_or_plural(b1, b2):
                        return True
                    # Reject -ه preceded by weak vowel (ي/و/ا) when preceding consonant differs (e.g. يليه / يؤديه)
                    if b1[-1] in ("ي", "و", "ا") and (
                        len(b1) < 3 or len(b2) < 3 or b1[-2] != b2[-2]
                    ):
                        return True
                return False
            return True
    return False


def detect_saj(text: str, min_run: int = DEFAULT_MIN_SAJ_RUN) -> Dict[str, Any]:
    """Detect Saj' (rhymed prose fawashil) density and extract rhyming clause chains."""
    prose_text = _filter_prose_lines_for_saj(
        _strip_editorial_footnotes(normalize_shamela_poetry_spacing(text))
    )
    prose_text = _SAJ_QUOTE_COMMA_RE.sub(r"\1 ", prose_text)

    clauses: List[Tuple[str, str, str, int, int]] = []  # (clause_text, last_word_norm, rhyme_key, start_off, end_off)
    pos = 0
    for sep_m in _CLAUSE_SPLIT_RE.finditer(prose_text):
        seg = prose_text[pos : sep_m.start()].strip()
        seg_start = pos
        seg_end = sep_m.start()
        pos = sep_m.end()
        if not seg:
            continue
        words = tokenize_arabic_words(seg)
        if len(words) < 2:
            continue
        if _is_isnad_or_name_chain_clause(seg):
            clauses.append((seg, words[-1], "", seg_start, seg_end))
            continue
        last_w = words[-1]
        sep_str = sep_m.group(0)
        if ":" in sep_str or last_w in _SAJ_FUNCTION_ENDINGS or last_w in _SAJ_QUOTE_INTRO_VERBS:
            clauses.append((seg, last_w, "", seg_start, seg_end))
            continue
        rhyme = extract_fashilah_rhyme(last_w)
        clauses.append((seg, last_w, rhyme, seg_start, seg_end))
    if pos < len(prose_text):
        seg = prose_text[pos:].strip()
        if seg:
            words = tokenize_arabic_words(seg)
            if len(words) >= 2:
                if _is_isnad_or_name_chain_clause(seg) or words[-1] in _SAJ_FUNCTION_ENDINGS or words[-1] in _SAJ_QUOTE_INTRO_VERBS:
                    clauses.append((seg, words[-1], "", pos, len(prose_text)))
                else:
                    clauses.append((seg, words[-1], extract_fashilah_rhyme(words[-1]), pos, len(prose_text)))

    total_clauses = sum(1 for _, _, r, _, _ in clauses if r)
    if total_clauses < 2:
        return {"total_clauses": total_clauses, "rhymed_clauses": 0, "saj_density": 0.0, "chains": []}

    chains: List[Dict[str, Any]] = []
    rhymed_indices: set[int] = set()
    req_run = max(2, int(min_run))
    n_clauses = len(clauses)

    i = 0
    while i < n_clauses:
        rhyme_i = clauses[i][2]
        if not rhyme_i:
            i += 1
            continue
        j = i + 1
        word_i = clauses[i][1]
        norm_i = _strip_saj_wordform(_strip_jinas_proclitics(word_i))
        while j < n_clauses:
            rhyme_j = clauses[j][2]
            word_j = clauses[j][1]
            word_prev = clauses[j - 1][1]
            if not rhyme_j:
                break
            norm_j = _strip_saj_wordform(_strip_jinas_proclitics(word_j))
            norm_prev = _strip_saj_wordform(_strip_jinas_proclitics(word_prev))
            # Reject identical normalized ending word (e.g. الماء / والماء, له / له)
            if norm_j == norm_prev or norm_j == norm_i:
                break
            if _is_pure_pronominal_or_ta_rhyme(word_i, word_j) or _is_pure_pronominal_or_ta_rhyme(word_prev, word_j):
                break
            # Strict 2-char fashilah match: rawi + preceding mad/consonant must match,
            # excluding pure pronominal 2-char suffix pairs (e.g. عليهم / منهم).
            exact_2 = (
                len(rhyme_i) >= 2
                and rhyme_j == rhyme_i
                and not (
                    rhyme_i in _SAJ_PRONOMINAL_2CHAR
                    and word_i.endswith(rhyme_i)
                    and word_j.endswith(rhyme_j)
                )
                and _has_preclitic_2char_rhyme(word_i, word_j)
                and _has_preclitic_2char_rhyme(word_prev, word_j)
            )
            if exact_2:
                j += 1
            else:
                break
        run_len = j - i
        if run_len >= req_run:
            distinct_endings = {_strip_saj_wordform(_strip_jinas_proclitics(clauses[k][1])) for k in range(i, j)}
            if len(distinct_endings) >= 2:
                for k in range(i, j):
                    rhymed_indices.add(k)
                chain_clauses = [clauses[k][0] for k in range(i, j)]
                span_lo = clauses[i][3]
                span_hi = clauses[j - 1][4]
                if span_hi - span_lo <= 260:
                    ctx_str = _extract_centered_context(prose_text, span_lo, span_hi, radius=60)
                else:
                    ctx_str = " ... ".join(
                        cl if len(cl) <= 90 else "..." + cl[-85:]
                        for cl in chain_clauses
                    )[:260]
                chains.append(
                    {
                        "rhyme": rhyme_i,
                        "length": run_len,
                        "end_words": [clauses[k][1] for k in range(i, j)],
                        "clauses": [c[-120:] if len(c) > 120 else c for c in chain_clauses],
                        "context": ctx_str,
                    }
                )
        i = j if run_len >= req_run else i + 1

    density = round(len(rhymed_indices) / max(1, total_clauses), 4)
    return {
        "total_clauses": total_clauses,
        "rhymed_clauses": len(rhymed_indices),
        "saj_density": density,
        "chains": chains,
    }


def _strip_jinas_proclitics(w: str) -> str:
    """Strip only leading Arabic proclitics (و، ف، ب، ك، ل، ال) without aggressive suffix over-stemming."""
    s = w
    for pref in ("وال", "فال", "بال", "كال", "لل", "فل", "ول", "وب", "فب"):
        if s.startswith(pref):
            cand = s[len(pref) :]
            if len(cand) >= 3 or cand in _ARABIC_STOPWORDS:
                s = cand
                break
    else:
        if s.startswith("ال") and (len(s) >= 5 or s[2:] in _ARABIC_STOPWORDS):
            s = s[2:]
        elif len(s) >= 4 and s[0] in ("و", "ف", "ب", "ل", "ك"):
            cand = s[1:]
            if cand in _ARABIC_STOPWORDS or (cand.startswith("ال") and len(cand) >= 5):
                s = cand[2:] if cand.startswith("ال") and len(cand) >= 5 else cand
            elif s[0] in ("و", "ف") and len(cand) >= 3:
                s = cand
        elif len(s) == 3 and s[0] in ("و", "ف", "ب", "ل", "ك") and s[1:] in _ARABIC_STOPWORDS:
            s = s[1:]

    if s.startswith("ال") and len(s) >= 5:
        s = s[2:]
    elif len(s) >= 3 and s[0] in ("ب", "ل", "ك") and s[1:] in _ARABIC_STOPWORDS:
        s = s[1:]
    return s


def _has_letter_aligned_vowel_conflict(raw_w1: str, raw_w2: str) -> bool:
    """Return True only when two identical-skeleton words have an explicit conflicting internal vowel on the same letter."""
    def _letter_vowels(rw: str) -> List[Tuple[str, frozenset[str]]]:
        s = re.sub(r"^(?:[وفبلك][\u064B-\u065F\u0670]*)?(?:ال[\u064B-\u065F\u0670]*)?", "", rw)
        s = s.replace("\u0640", "")
        slots: List[Tuple[str, set[str]]] = []
        for ch in s:
            if "\u064b" <= ch <= "\u065f" or ch == "\u0670":
                if slots and ch in ("\u064e", "\u064f", "\u0650"):
                    slots[-1][1].add(ch)
            else:
                base = re.sub(r"[إأآٱ]", "ا", ch).replace("ى", "ي")
                slots.append((base, set()))
        return [(b, frozenset(v)) for b, v in slots]

    lv1 = _letter_vowels(raw_w1)
    lv2 = _letter_vowels(raw_w2)
    if len(lv1) < 2 or len(lv1) != len(lv2):
        return False
    if [b for b, _ in lv1] != [b for b, _ in lv2]:
        return False
    # Ignore the final base letter (i'rab position); require BOTH words to carry conflicting vowels on the same letter
    # Reject mudhara'ah prefix voice contrast (يتصور/يتصور) and non-first-radical partial-harakat typos (لقي/لقي)
    if len(lv1) >= 4 and lv1[0][0] in ("ي", "ت", "ن", "ا") and lv1[0][1] != lv2[0][1]:
        if lv1[0][1] and lv2[0][1]:
            return False
    v0_1, v0_2 = lv1[0][1], lv2[0][1]
    if v0_1 and v0_2 and v0_1 != v0_2:
        # Reject Form I active/masdar vs passive voice (فَعَل/فَعْل vs فُعِل, e.g. ضَرْبَ / ضُرِبَ)
        if v0_1 == {"\u064e"} and v0_2 == {"\u064f"} and len(lv1) >= 3 and lv2[1][1] == {"\u0650"}:
            return False
        if v0_2 == {"\u064e"} and v0_1 == {"\u064f"} and len(lv1) >= 3 and lv1[1][1] == {"\u0650"}:
            return False
        return True
    return False


def _consonant_count_with_hamza(raw_word: str) -> int:
    """Count consonantal letters (excluding long vowels ا/و/ي and ة, keeping hamza and ه)."""
    s = _HARAKAT_TATWIL_RE.sub("", raw_word or "")
    s = re.sub(r"^(?:[وفبلك])?(?:ال)?", "", s)
    return sum(1 for ch in s if ch not in ("ا", "و", "ي", "ى", "ة"))


def _strip_article_only(w: str) -> str:
    """Strip common Arabic proclitics (و، ف، ب، ل، ك، ال) and pronominal/verbal inflectional suffixes for Jinas."""
    s = _strip_jinas_proclitics(w)
    if s in _ARABIC_STOPWORDS:
        return s

    # Strip pronominal & verbal inflectional suffixes (excluding 'ان' to avoid collapsing noun stems)
    for suf in ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "وا", "تم", "تن", "ون", "ين", "ني"):
        if s.endswith(suf) and len(s) - len(suf) >= 3:
            s = s[: -len(suf)]
            break
    if len(s) >= 4 and s[-1] in ("ه", "ك", "ي", "ا", "ت") and s not in _CLASSICAL_HOMONYM_STEMS:
        if s[-1] == "ا" and s[-2] not in ("ء", "ا", "و", "ي"):
            s = s[:-1]
        elif s[-1] in ("ه", "ك") and len(s) >= 4:
            s = s[:-1]

    return s


def _internal_harakat_signature(raw_word: str) -> str:
    """Extract internal (non-final) harakat signature to distinguish true jinas muharraf (بِرّ/بُرّ) from final i'rab."""
    # Strip definite article prefix in raw form if present
    rw = re.sub(r"^(?:[وفبلك][\u064B-\u065F\u0670]*)?ال[\u064B-\u065F\u0670]*", "", raw_word)
    # Remove trailing harakat/tanwin attached to the final base letter (case ending / i'rab)
    rw = re.sub(r"[\u064B-\u065F\u0670]+$", "", rw)
    # Also remove any trailing single-letter pronominal/feminine suffix and its harakat
    harakat_chars = re.findall(r"[\u064E-\u0650\u0652]", rw)
    return "".join(harakat_chars)


def _is_fragment_near_ellipsis(sent: str, start: int, end: int) -> bool:
    """Return True if token span is immediately adjacent to ellipsis/truncation markers (e.g. 'الإر...')."""
    before = sent[max(0, start - 3) : start]
    after = sent[end : min(len(sent), end + 3)]
    return ("..." in before or "..." in after or "…" in before or "…" in after or ".." in before or ".." in after)


_RAW_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0671\u064B-\u065F\u0670]+")


_IGNORED_CAMEL_ROOTS = frozenset({"NTWS", "PUNC", "O", "DIGIT", "FOREIGN", "NA", "UNK", "NOAN", "OOV"})


def _load_jinas_camel_analyzer() -> Optional[Callable[[Sequence[str]], List[Dict[str, str]]]]:
    """Try loading CAMeL Tools MLEDisambiguator for Jinas lemma/root disambiguation."""
    try:
        from camel_tools.disambig.mle import MLEDisambiguator  # type: ignore[import-not-found]

        disambig = MLEDisambiguator.pretrained("calima-msa-r13")

        def _analyze(tokens: Sequence[str]) -> List[Dict[str, str]]:
            out: List[Dict[str, str]] = []
            for dw in disambig.disambiguate(list(tokens)):
                if getattr(dw, "analyses", None):
                    a = dw.analyses[0].analysis
                    lex = normalize_arabic(re.sub(r"_\d+$", "", str(a.get("lex") or "")))
                    rt_raw = _HARAKAT_TATWIL_RE.sub("", str(a.get("root") or "").replace(".", "")).strip()
                    rt = "" if (not rt_raw or rt_raw.upper() in _IGNORED_CAMEL_ROOTS) else normalize_arabic(rt_raw)
                    out.append({"lemma": lex, "root": rt})
                else:
                    out.append({"lemma": "", "root": ""})
            return out

        return _analyze
    except Exception:
        return None


def _consonant_skeleton(stem: str) -> str:
    """Extract consonantal skeleton preserving initial alif/hamza and medial ه while stripping internal ا/و/ي and ة."""
    if not stem:
        return ""
    chars = [stem[0]]
    for idx in range(1, len(stem)):
        ch = stem[idx]
        if ch not in ("ا", "و", "ي", "ة"):
            chars.append(ch)
    return "".join(chars)


def _extract_jinas_morph_stem(word: str) -> str:
    """Extract morphological/consonantal stem for Jinas isytiqaq filtering."""
    norm_w = normalize_arabic(word)
    s = _strip_jinas_proclitics(norm_w) if len(norm_w) >= 4 else norm_w
    if len(s) >= 4 and s[0] == "ل" and not s.startswith("لا"):
        s = s[1:]
    for suf in (
        "تما", "هما", "كما", "تهم", "تهن", "تها", "تكم", "تكن", "تنا", "ته", "تك",
        "تم", "تن", "هم", "هن", "كم", "كن", "ها", "نا", "ني", "ون", "ين", "ان", "ات", "وا", "تا",
    ):
        if s.endswith(suf) and len(s) - len(suf) >= 3:
            s = s[: -len(suf)]
            break
    for pre in ("است", "يست", "تست", "نست", "مست"):
        if s.startswith(pre) and len(s) - len(pre) >= 3:
            s = s[len(pre) :]
            break
    else:
        for pre in ("يت", "تت", "نت", "مت", "ات", "ين", "تن", "نن", "من", "ان"):
            if s.startswith(pre) and len(s) - len(pre) >= 3:
                s = s[len(pre) :]
                break
        else:
            if len(s) == 5 and s[0] in ("ا", "ي", "ت", "ن", "م") and s[2] == "ت":
                s = s[1] + s[3] + s[4]
            elif len(s) in (4, 5) and s[1] == "ا" and (len(s) == 4 or s[-1] in ("ة", "ه", "ك", "ي", "ت", "ا")):
                # Active participle فاعل / فاعلة (e.g. ماثل / ماثلة from الماثلة -> مثل)
                s = s[0] + s[2] + s[3]
            elif len(s) >= 4 and s[0] in ("ي", "ت", "ا", "ن", "م"):
                s = s[1:]
    for suf1 in ("ة", "ه", "ك", "ي", "ت", "ا"):
        if s.endswith(suf1) and len(s) - 1 >= 3:
            s = s[:-1]
            break
    if len(s) >= 4:
        sk = s[0] + "".join(ch for ch in s[1:] if ch not in ("ا", "و", "ي", "ئ", "ى", "ة"))
        if len(sk) >= 3:
            s = sk
    return s


def _is_same_root_inflection_or_plural(s1: str, s2: str) -> bool:
    """Return True if s1 and s2 are morphological inflections/plurals/derivations of the same 3-letter root."""
    if not s1 or not s2:
        return False
    if s1 == s2:
        return True
    ms1 = _extract_jinas_morph_stem(s1)
    ms2 = _extract_jinas_morph_stem(s2)
    if len(ms1) >= 3 and ms1 == ms2:
        return True
    # Participial/derived prefix مـ (متفعّل/مفعّل/مفاعل) & mudhara'ah prefix (يتفعّل/تتفعّل/نتفعّل vs تفعّل, e.g. تاثر / متاثر / يتاثر)
    for a, b in ((s1, s2), (s2, s1)):
        if len(a) >= 4 and a[0] in ("م", "ي", "ت", "ن", "ا"):
            a_no_pre = a[1:]
            if len(a_no_pre) >= 3:
                if a_no_pre == b:
                    return True
                am_stem = _extract_jinas_morph_stem(a_no_pre)
                b_stem = _extract_jinas_morph_stem(b)
                if len(am_stem) >= 3 and am_stem == b_stem:
                    return True
                am_b = a_no_pre[:-1] if len(a_no_pre) >= 4 and a_no_pre[-1] in ("ة", "ه", "ا", "ي", "ت") else a_no_pre
                b_b = b[:-1] if len(b) >= 4 and b[-1] in ("ة", "ه", "ا", "ي", "ت") else b
                if am_b == b_b:
                    return True
                am_sk = _consonant_skeleton(am_b)
                b_sk = _consonant_skeleton(b_b)
                if len(am_sk) >= 3 and am_sk == b_sk:
                    return True
    # Mudhara'ah prefix alternation (e.g. تجد / يجد, تقول / يقول)
    if (
        len(s1) == len(s2)
        and len(s1) >= 3
        and s1[1:] == s2[1:]
        and s1[0] in _MUDHARAAH_PREFIXES
        and s2[0] in _MUDHARAAH_PREFIXES
    ):
        return True
    # Verbal prefix vs suffix conjugation (e.g. تسمع / سمعت)
    for a, b in ((s1, s2), (s2, s1)):
        if len(a) >= 4 and a[0] in _MUDHARAAH_PREFIXES:
            for suf in ("تم", "تن", "نا", "وا", "ت"):
                if b.endswith(suf) and len(b) - len(suf) >= 3 and a[1:] == b[: -len(suf)]:
                    return True
    # Strip trailing ة/ه/ا/ي/ت/ء/ؤ/ئ variants (catches hamza-seat derivations like تلالا / التلالؤ)
    b1 = s1[:-1] if len(s1) >= 4 and s1[-1] in ("ة", "ه", "ا", "ي", "ت", "ء", "ؤ", "ئ") else s1
    b2 = s2[:-1] if len(s2) >= 4 and s2[-1] in ("ة", "ه", "ا", "ي", "ت", "ء", "ؤ", "ئ") else s2
    if b1 == b2:
        return True
    # Same consonantal skeleton (e.g. الاصول/الاصل -> اصل == اصل, الشاعر/الشعر, كتاب/كتبه)
    sk1 = _consonant_skeleton(b1)
    sk2 = _consonant_skeleton(b2)
    if len(sk1) >= 3 and sk1 == sk2:
        return True
    return False


_MAKHRAJ_GROUPS: Tuple[frozenset[str], ...] = (
    frozenset({"ا", "ء", "ؤ", "ئ", "ه"}),        # Glottal (أقصى الحلق)
    frozenset({"ع", "ح"}),                        # Pharyngeal (وسط الحلق)
    frozenset({"غ", "خ", "ق", "ك"}),              # Uvular / Velar
    frozenset({"ج", "ش", "ي"}),                   # Palatal
    frozenset({"س", "ص", "ز"}),                   # Sibilants (صفير)
    frozenset({"ت", "د", "ط"}),                   # Alveolar stops
    frozenset({"ث", "ذ", "ظ"}),                   # Interdentals
    frozenset({"ض", "ظ", "د"}),                   # Emphatic coronal/lateral
    frozenset({"ل", "ن", "ر"}),                   # Liquids / Nasals
    frozenset({"ب", "م", "ف", "و"}),              # Labials
)


def _are_phonetically_close_makhraj(c1: str, c2: str) -> bool:
    """Return True if two Arabic letters share an articulatory makhraj group (jinas mudari' proximity)."""
    if c1 == c2:
        return True
    return any(c1 in grp and c2 in grp for grp in _MAKHRAJ_GROUPS)


def _strip_qalb_affixes(w: str) -> str:
    """Strip proclitics (و/ف/ب/ك/ل/ال) and pronominal suffixes (ها/هم/هن/كم/كن/نا/ه/ك) before Jinas Qalb anagram check."""
    s = w
    for pref in ("وال", "فال", "بال", "كال", "لل", "فل", "ول", "وب", "فب", "وك", "فك"):
        if s.startswith(pref) and len(s) - len(pref) >= 3:
            s = s[len(pref) :]
            break
    else:
        if s.startswith("ال") and len(s) >= 5:
            s = s[2:]
        elif len(s) >= 4 and s[0] in ("و", "ف", "ب", "ل", "ك"):
            s = s[1:]
    if s.startswith("ال") and len(s) >= 5:
        s = s[2:]
    for suf in ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها"):
        if s.endswith(suf) and len(s) - len(suf) >= 3:
            s = s[: -len(suf)]
            break
    else:
        if len(s) >= 4 and s[-1] in ("ه", "ك"):
            s = s[:-1]
    return s


def detect_jinas(
    text: str,
    window_size: int = 12,
    *,
    morph_analyzer: Optional[Callable[[Sequence[str]], List[Dict[str, str]]]] = None,
    verified_semantic_diff: Optional[Callable[[str, str, str], bool]] = None,
) -> Dict[str, Any]:
    """Detect Jinas Tamm, Jinas Naqis, and Jinas Qalb while enforcing distinct lemmas/roots via CAMeL Tools."""
    clean_text = _strip_editorial_footnotes(normalize_shamela_poetry_spacing(text or ""))
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(clean_text) if s.strip()]
    tamm_hits: List[Dict[str, Any]] = []
    naqis_hits: List[Dict[str, Any]] = []
    lexical_repetition_count = 0
    seen_pairs: set[Tuple[str, str, str]] = set()
    if morph_analyzer is None:
        morph_analyzer = _load_jinas_camel_analyzer()

    for sent in sentences:
        matches = list(_RAW_ARABIC_WORD_RE.finditer(sent))
        raw_words: List[str] = []
        words: List[str] = []
        spans: List[Tuple[int, int]] = []
        for m in matches:
            if _is_fragment_near_ellipsis(sent, m.start(), m.end()):
                continue
            rw = m.group(0)
            nw = normalize_arabic(rw)
            raw_words.append(rw)
            words.append(nw)
            spans.append((m.start(), m.end()))
        if len(words) < 2:
            continue

        morph_info: Optional[List[Dict[str, str]]] = None
        if morph_analyzer is not None:
            try:
                res_m = morph_analyzer(raw_words)
                if len(res_m) == len(raw_words):
                    morph_info = res_m
            except Exception:
                morph_info = None

        for idx, w1 in enumerate(words):
            p1 = _strip_jinas_proclitics(w1)
            s1 = _strip_article_only(w1)
            if len(w1) < 3 or len(p1) < 3 or len(s1) < 3:
                continue
            if w1 in _ARABIC_STOPWORDS or p1 in _ARABIC_STOPWORDS or s1 in _ARABIC_STOPWORDS:
                continue
            raw_w1 = raw_words[idx]
            m1 = morph_info[idx] if morph_info is not None else None
            st1, en1 = spans[idx]

            end_j = min(len(words), idx + window_size + 1)
            for jdx in range(idx + 1, end_j):
                w2 = words[jdx]
                p2 = _strip_jinas_proclitics(w2)
                s2 = _strip_article_only(w2)
                if len(w2) < 3 or len(p2) < 3 or len(s2) < 3:
                    continue
                if w2 in _ARABIC_STOPWORDS or p2 in _ARABIC_STOPWORDS or s2 in _ARABIC_STOPWORDS:
                    continue
                raw_w2 = raw_words[jdx]
                m2 = morph_info[jdx] if morph_info is not None else None
                st2, en2 = spans[jdx]

                pair_key = (min(p1, p2), max(p1, p2), sent[:40])
                if pair_key in seen_pairs:
                    continue

                ctx_window = _extract_centered_context(sent, min(st1, st2), max(en1, en2), radius=120)

                # 1. Jinas Tamm: identical fully-normalized surface form (strip_diacritics + أ/إ/آ->ا + ى->ي)
                #    is REJECTED as lexical repetition (closes لَقِيَ/لَقَي and إِلَهَ/إَلَهٍ).
                #    For proclitic/article-stripped matches with distinct normalized forms (e.g. الساعة / ساعة),
                #    accept only curated Classical Arabic homonyms or verified contextual semantic diff.
                if p1 == p2 or s1 == s2:
                    has_ctx_diff = bool(verified_semantic_diff and verified_semantic_diff(raw_w1, raw_w2, ctx_window))
                    if w1 == w2 and not has_ctx_diff:
                        lexical_repetition_count += 1
                        continue
                    has_internal_harakat_contrast = _has_letter_aligned_vowel_conflict(raw_w1, raw_w2)
                    def _is_definite_word(tok: str) -> bool:
                        return bool(
                            (tok.startswith(("وال", "فال", "بال", "كال", "ولل", "فلل")) and len(tok) >= 6)
                            or (tok.startswith(("ال", "لل")) and len(tok) >= 5)
                        )
                    is_def1 = _is_definite_word(w1)
                    is_def2 = _is_definite_word(w2)
                    same_camel_lemma_root = False
                    if m1 is not None and m2 is not None:
                        lem1 = normalize_arabic(str(m1.get("lemma") or ""))
                        lem2 = normalize_arabic(str(m2.get("lemma") or ""))
                        rt1 = normalize_arabic(str(m1.get("root") or ""))
                        rt2 = normalize_arabic(str(m2.get("root") or ""))
                        if (lem1 and lem2 and lem1 == lem2) or (rt1 and rt2 and rt1 == rt2):
                            same_camel_lemma_root = True
                    # Definite vs indefinite contrast ONLY (rejects prepositional-only pairs like للمنايا/المنايا or للساعة/الساعة)
                    is_known_homonym = (
                        p1 == p2
                        and p1 in _CLASSICAL_HOMONYM_STEMS
                        and is_def1 != is_def2
                        and not same_camel_lemma_root
                    )
                    if not has_internal_harakat_contrast and not is_known_homonym and not has_ctx_diff:
                        lexical_repetition_count += 1
                        continue
                    seen_pairs.add(pair_key)
                    tamm_hits.append(
                        {
                            "subtype": "jinas_tamm",
                            "word_a": raw_w1 if has_internal_harakat_contrast else w1,
                            "word_b": raw_w2 if has_internal_harakat_contrast else w2,
                            "edit_distance": 0,
                            "context": ctx_window,
                        }
                    )
                    continue

                # Enforce distinct lemma & root via CAMeL Tools + deterministic isytiqaq guard
                if m1 is not None and m2 is not None:
                    lem1 = normalize_arabic(str(m1.get("lemma") or ""))
                    lem2 = normalize_arabic(str(m2.get("lemma") or ""))
                    rt1 = normalize_arabic(str(m1.get("root") or ""))
                    rt2 = normalize_arabic(str(m2.get("root") or ""))
                    if lem1 and lem2 and lem1 == lem2:
                        continue
                    if rt1 and rt2 and rt1 == rt2:
                        continue
                if _is_same_root_inflection_or_plural(p1, p2) or _is_same_root_inflection_or_plural(s1, s2):
                    if not (verified_semantic_diff and verified_semantic_diff(raw_w1, raw_w2, ctx_window)):
                        continue
                ms1 = _extract_jinas_morph_stem(raw_w1)
                ms2 = _extract_jinas_morph_stem(raw_w2)
                if len(ms1) >= 3 and ms1 == ms2:
                    if not (verified_semantic_diff and verified_semantic_diff(raw_w1, raw_w2, ctx_window)):
                        continue

                # Require >= 3 consonantal letters on both light stems before Qalb / Naqis Levenshtein
                if _consonant_count_with_hamza(raw_w1) < 3 or _consonant_count_with_hamza(raw_w2) < 3:
                    continue

                # 2. Jinas Qalb (anagram of >= 4 letters after stripping proclitics & suffixes, e.g. صفائح / صحائف)
                q1 = _strip_qalb_affixes(w1)
                q2 = _strip_qalb_affixes(w2)
                if (
                    len(q1) == len(q2)
                    and len(q1) >= 4
                    and sorted(q1) == sorted(q2)
                    and q1 != q2
                    and not _is_same_root_inflection_or_plural(q1, q2)
                ):
                    seen_pairs.add(pair_key)
                    naqis_hits.append(
                        {
                            "subtype": "jinas_qalb",
                            "word_a": w1,
                            "word_b": w2,
                            "edit_distance": _levenshtein_distance(q1, q2),
                            "context": ctx_window,
                        }
                    )
                    continue

                # 3. Jinas Naqis: consonantal Levenshtein distance = 1 on light proclitic-stripped stems (len >= 3)
                if abs(len(p1) - len(p2)) <= 1:
                    dist = _levenshtein_distance(p1, p2)
                    if dist == 1 and min(len(p1), len(p2)) >= 3:
                        if (
                            len(p1) == len(p2)
                            and len(p1) >= 3
                            and p1[1:] == p2[1:]
                            and p1[0] in _MUDHARAAH_PREFIXES
                            and p2[0] in _MUDHARAAH_PREFIXES
                        ):
                            continue
                        if (p1[1:] == p2 and p1[0] in ("و", "ف", "ب", "ل", "ك")) or (
                            p2[1:] == p1 and p2[0] in ("و", "ف", "ب", "ل", "ك")
                        ):
                            continue
                        if (
                            len(p1) == len(p2)
                            and p1[1:] == p2[1:]
                            and p1[0] in ("و", "ف", "ب", "ل", "ك")
                            and p2[0] in ("و", "ف", "ب", "ل", "ك")
                        ):
                            continue
                        if (p1[:-1] == p2 and p1[-1] in ("ة", "ه", "ا", "ي", "ت")) or (
                            p2[:-1] == p1 and p2[-1] in ("ة", "ه", "ا", "ي", "ت")
                        ):
                            continue
                        # Reject phonetically distant 1-letter substitutions (e.g. ضرب/العرب, اهل/الابل, اقل/العقل)
                        if len(p1) == len(p2):
                            diffs = [(c1, c2) for c1, c2 in zip(p1, p2) if c1 != c2]
                            if len(diffs) == 1 and not _are_phonetically_close_makhraj(diffs[0][0], diffs[0][1]):
                                continue
                        seen_pairs.add(pair_key)
                        naqis_hits.append(
                            {
                                "subtype": "jinas_naqis",
                                "word_a": w1,
                                "word_b": w2,
                                "edit_distance": dist,
                                "context": ctx_window,
                            }
                        )

    return {
        "jinas_tamm_count": len(tamm_hits),
        "jinas_naqis_count": len(naqis_hits),
        "jinas_total": len(tamm_hits) + len(naqis_hits),
        "lexical_repetition_count": lexical_repetition_count,
        "tamm_examples": tamm_hits,
        "naqis_examples": naqis_hits,
    }


def _match_antonym_axis(word: str) -> Optional[Tuple[str, int, str]]:
    """Map an Arabic token to (axis_name, pole_sign, matched_stem) via direct + stem lookup."""
    w_norm = normalize_arabic(word)
    if w_norm in _ANTONYM_BLOCKLIST:
        return None
    if w_norm in _ANTONYM_AXIS_MAP:
        ax, pole = _ANTONYM_AXIS_MAP[w_norm]
        return ax, pole, w_norm

    stem = strip_light_affixes(w_norm)
    if stem in _ANTONYM_BLOCKLIST:
        return None
    if stem in _ANTONYM_AXIS_MAP:
        ax, pole = _ANTONYM_AXIS_MAP[stem]
        return ax, pole, stem

    # Check common Arabic verbal/nominal prefixes (ي/ت/ن/ا/م) on 3-letter roots in lexicon
    # Exclude nominal/superlative stems like "اول" so Form V "تأوّل" (interpret) never matches "أوّل" (first).
    if len(stem) >= 4 and stem[0] in ("ي", "ت", "ن", "ا", "م"):
        cand = stem[1:]
        if cand != "اول" and cand in _ANTONYM_AXIS_MAP and cand not in _ANTONYM_BLOCKLIST:
            ax, pole = _ANTONYM_AXIS_MAP[cand]
            return ax, pole, cand
    return None


def detect_tibaq_and_muqabalah(text: str, max_window_words: int = 24) -> Dict[str, Any]:
    """Detect Tibaq Ijab (antonym pairs), Tibaq Salb (negation contrast), and Muqabalah (2+ paired contrasts)."""
    clean_text = _strip_editorial_footnotes(text or "")
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(clean_text) if s.strip()]
    tibaq_hits: List[Dict[str, Any]] = []
    muqabalah_hits: List[Dict[str, Any]] = []
    axis_activation: Counter[str] = Counter()
    seen_pairs: set[Tuple[str, str, str, str]] = set()

    for sent in sentences:
        raw_matches = list(_RAW_ARABIC_WORD_RE.finditer(sent))
        words = [normalize_arabic(m.group(0)) for m in raw_matches]
        spans = [(m.start(), m.end()) for m in raw_matches]
        if len(words) < 2:
            continue

        # 1. Tibaq Ijab via classical antonym lexicon within local window (<= max_window_words)
        pos_by_axis: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
        neg_by_axis: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
        for idx, w in enumerate(words):
            m = _match_antonym_axis(w)
            if m is None:
                continue
            ax, pole, stem = m
            if pole > 0:
                pos_by_axis[ax].append((idx, w, stem))
            else:
                neg_by_axis[ax].append((idx, w, stem))

        sent_pairs: List[Tuple[int, int, frozenset[int], Dict[str, Any]]] = []
        for ax in set(pos_by_axis.keys()) & set(neg_by_axis.keys()):
            best_pair: Optional[Tuple[int, Tuple[int, str, str], Tuple[int, str, str]]] = None
            for p_item in pos_by_axis[ax]:
                for n_item in neg_by_axis[ax]:
                    dist = abs(p_item[0] - n_item[0])
                    max_allowed = (
                        8
                        if frozenset({p_item[2], n_item[2]}) in _HIGH_HOMOGRAPH_ANTONYM_PAIRS
                        else max_window_words
                    )
                    if dist <= max_allowed:
                        if best_pair is None or dist < best_pair[0]:
                            best_pair = (dist, p_item, n_item)
            if best_pair is None:
                continue
            _dist, p_item, n_item = best_pair
            dedup_key = ("tibaq_ijab", ax, min(p_item[1], n_item[1]), max(p_item[1], n_item[1]))
            if dedup_key in seen_pairs:
                continue
            seen_pairs.add(dedup_key)
            axis_activation[ax] += 1
            s_a, e_a = spans[p_item[0]]
            s_b, e_b = spans[n_item[0]]
            pair_info = {
                "subtype": "tibaq_ijab",
                "axis": ax,
                "word_a": p_item[1],
                "word_b": n_item[1],
                "context": _extract_centered_context(sent, min(s_a, s_b), max(e_a, e_b), radius=120),
            }
            sent_pairs.append(
                (min(p_item[0], n_item[0]), max(p_item[0], n_item[0]), frozenset({p_item[0], n_item[0]}), pair_info)
            )
            tibaq_hits.append(pair_info)

        # 2. Tibaq Salb: same lexical stem appears both affirmed and negated within local window.
        # Exclude ambiguous mawshulah `ما` ("قال ما قال") and scholar/proper names.
        affirmed: Dict[str, Tuple[int, str]] = {}
        negated: Dict[str, Tuple[int, str]] = {}
        for idx, w in enumerate(words):
            if w in _NEGATION_PARTICLES or w in _MA_NEGATION_PARTICLES:
                continue
            if w in _PROPER_NAME_EXCLUDE:
                continue
            stem = strip_light_affixes(w)
            if len(stem) < 3 or stem in _ARABIC_STOPWORDS or stem in _PROPER_NAME_EXCLUDE:
                continue
            prev_w = words[idx - 1] if idx > 0 else ""
            if prev_w in _ATTRIBUTION_PREFIX_WORDS:
                continue
            is_neg = prev_w in _NEGATION_PARTICLES
            if not is_neg and prev_w in _MA_NEGATION_PARTICLES:
                prev2 = words[idx - 2] if idx > 1 else ""
                # Only treat `ما`/`وما`/`فما` as negation if clause-initial or preceded by conjunction (not `verb ما verb` mawshulah)
                if idx == 1 or prev_w in ("وما", "فما") or prev2 in _CLAUSE_INITIAL_PARTICLES:
                    is_neg = True
            if is_neg:
                negated.setdefault(stem, (idx, f"{prev_w} {w}"))
            else:
                affirmed.setdefault(stem, (idx, w))

        for stem in set(affirmed.keys()) & set(negated.keys()):
            a_idx, a_w = affirmed[stem]
            n_idx, n_w = negated[stem]
            if abs(a_idx - n_idx) > max_window_words:
                continue
            dedup_key = ("tibaq_salb", stem, a_w, n_w)
            if dedup_key in seen_pairs:
                continue
            seen_pairs.add(dedup_key)
            s_a, e_a = spans[a_idx]
            s_b, e_b = spans[max(0, n_idx - 1)][0], spans[n_idx][1]
            pair_info = {
                "subtype": "tibaq_salb",
                "axis": "polarity_negation",
                "word_a": a_w,
                "word_b": n_w,
                "context": _extract_centered_context(sent, min(s_a, s_b), max(e_a, e_b), radius=120),
            }
            sent_pairs.append(
                (
                    min(a_idx, n_idx),
                    max(a_idx, n_idx),
                    frozenset({a_idx, n_idx, max(0, n_idx - 1)}),
                    pair_info,
                )
            )
            tibaq_hits.append(pair_info)

        # 3. Muqabalah: 2 or more pairwise-disjoint antonym/contrast pairs within the same local window
        if len(sent_pairs) >= 2:
            sent_pairs.sort(key=lambda t: (t[0], t[1]))
            disjoint_pairs: List[Tuple[int, int, frozenset[int], Dict[str, Any]]] = []
            used_toks: set[int] = set()
            for entry in sent_pairs:
                if entry[2].isdisjoint(used_toks):
                    disjoint_pairs.append(entry)
                    used_toks.update(entry[2])
            if len(disjoint_pairs) >= 2:
                lo_span = disjoint_pairs[0][0]
                hi_span = max(t[1] for t in disjoint_pairs)
                if hi_span - lo_span <= max_window_words:
                    muq_start = spans[lo_span][0]
                    muq_end = spans[hi_span][1]
                    muqabalah_hits.append(
                        {
                            "subtype": "muqabalah",
                            "pair_count": len(disjoint_pairs),
                            "pairs": [(t[3]["word_a"], t[3]["word_b"]) for t in disjoint_pairs],
                            "context": _extract_centered_context(sent, muq_start, muq_end, radius=120),
                        }
                    )

    return {
        "tibaq_count": len(tibaq_hits),
        "muqabalah_count": len(muqabalah_hits),
        "axis_distribution": dict(axis_activation),
        "tibaq_examples": tibaq_hits,
        "muqabalah_examples": muqabalah_hits,
    }


def compute_matbu_masnu_scores(
    saj_density: float,
    jinas_per_100w: float,
    tibaq_per_100w: float,
    majaz_per_100w: float = 0.0,
) -> Dict[str, Any]:
    """Compute Masnu' (ornate artifice) vs Matbu' (natural spontaneity) stylistic scores."""
    saj_c = min(1.0, max(0.0, float(saj_density)))
    jinas_c = min(1.0, max(0.0, float(jinas_per_100w) / 3.5))
    tibaq_c = min(1.0, max(0.0, float(tibaq_per_100w) / 3.5))
    majaz_c = min(1.0, max(0.0, float(majaz_per_100w) / 4.0))

    if majaz_per_100w > 0:
        masnu = 0.40 * saj_c + 0.25 * jinas_c + 0.20 * tibaq_c + 0.15 * majaz_c
    else:
        masnu = 0.45 * saj_c + 0.30 * jinas_c + 0.25 * tibaq_c

    masnu = round(min(1.0, max(0.0, masnu)), 4)
    matbu = round(1.0 - masnu, 4)
    if masnu >= 0.55:
        style_label = "masnu"
    elif masnu >= 0.25:
        style_label = "mutawassit"
    else:
        style_label = "matbu"
    return {
        "masnu_score": masnu,
        "matbu_score": matbu,
        "style_label": style_label,
    }


def analyze_passage_badi(
    text: str,
    min_saj_run: int = DEFAULT_MIN_SAJ_RUN,
    *,
    morph_analyzer: Optional[Callable[[Sequence[str]], List[Dict[str, str]]]] = None,
) -> Dict[str, Any]:
    """Run all Layer (a) deterministic-phonological Badi' detectors on a single passage."""
    words = tokenize_arabic_words(text)
    word_count = len(words)
    saj = detect_saj(text, min_run=min_saj_run)
    jinas = detect_jinas(text, morph_analyzer=morph_analyzer)
    tibaq = detect_tibaq_and_muqabalah(text)

    scale = 100.0 / max(1, word_count)
    jinas_per_100w = round(jinas["jinas_total"] * scale, 4)
    tibaq_per_100w = round((tibaq["tibaq_count"] + tibaq["muqabalah_count"]) * scale, 4)
    style = compute_matbu_masnu_scores(
        saj_density=saj["saj_density"],
        jinas_per_100w=jinas_per_100w,
        tibaq_per_100w=tibaq_per_100w,
    )
    return {
        "word_count": word_count,
        "saj": saj,
        "jinas": jinas,
        "tibaq": tibaq,
        "jinas_per_100w": jinas_per_100w,
        "tibaq_per_100w": tibaq_per_100w,
        **style,
    }


# ---------------------------------------------------------------------------
# Layer (b): Neural Majaz Schema & Subprocess Invocation (/tmp/venv_vllm)
# ---------------------------------------------------------------------------

MAJAZ_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "has_majaz": {"type": "boolean"},
        "items": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "majaz_type": {
                        "type": "string",
                        "enum": ["istiarah", "tasybih", "kinayah"],
                    },
                    "subtype": {"type": "string"},
                    "phrase": {"type": "string"},
                    "tenor_mushabbah": {"type": "string"},
                    "vehicle_mushabbah_bih": {"type": "string"},
                    "explanation": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["majaz_type", "phrase", "explanation"],
            },
        },
    },
    "required": ["has_majaz", "items"],
    "additionalProperties": False,
}

MAJAZ_SYSTEM_PROMPT = (
    "أنت عالم متخصص في علم البيان والبلاغة العربية وفق منهج الخطيب القزويني (تلخيص المفتاح والإيضاح).\n"
    "التعريفات التشغيلية الصارمة لأقسام علم البيان الثلاثة المطلوبة فقط:\n"
    "- tasybih (التشبيه): الدلالة على مشاركة أمر لآخر في معنى مع حضور الطرفين (المشبه والمشبه به) معاً في العبارة، سواء ذُكرت أداة التشبيه (تشبيه مرسل) أو حُذفت (تشبيه بليغ مثل «نور اليقين»).\n"
    "- istiarah (الاستعارة): لفظ استُعمل في غير ما وُضع له لعلاقة المشابهة مع قرينة مانعة من إرادة المعنى الحقيقي، ويشترط فيها حذف أحد طرفي التشبيه. يجب التمييز الدقيق بين أنواعها الثلاثة وعدم جعل «استعارة مكنية» تصنيفاً افتراضياً:\n"
    "  * استعارة مكنية: حُذف فيها المشبه به ورُمز له بشيء من لوازمه (مثل «وإذا المنية أنشبت أظفارها»).\n"
    "  * استعارة تصريحية: صُرّح فيها بلفظ المشبه به وحُذف المشبه (مثل «رأيت بحراً يعظ الناس» عن العالم).\n"
    "  * استعارة تمثيلية: تركيب شُبّهت فيه هيئة منتزعة من متعدد بهيئة أخرى (مثل «أراك تقدّم رجلاً وتؤخّر أخرى»).\n"
    "- kinayah (الكناية): لفظ أُريد به لازم معناه مع جواز إرادة المعنى الأصلي الحقيقي (مثل «كثير الرماد» عن الكرم)، ولا يجوز أن يكون شرحها قائماً على التشبيه أو الاستعارة.\n\n"
    "قواعد صارمة يجب الالتزام بها حرفياً:\n"
    "1. اكتب جميع الشروحات والحقول باللغة العربية الفصحى فقط. يُمنع منعاً باتاً استخدام أي أحرف صينية أو سيريلية أو إنجليزية أو فارسية (مثل پ چ ژ گ أو كلمات فارسية مثل آب، است، سرد، نبيذ) أو تعليقات جانبية.\n"
    "2. قاعدة حاسمة للتفريق بين التشبيه والاستعارة والكناية: إذا حضر المشبه والمشبه به معاً في العبارة (سواء بأداة تشبيه مثل: كـ، مثل، كأن، شبه، نظير، أو بدون أداة كالتشبيه البليغ)، فالتصنيف الواجب هو tasybih حتماً وليس istiarah أبداً. وإذا ذكرتَ في الشرح «دون أداة» فنوع التشبيه هو «تشبيه بليغ» وليس «تشبيه مرسل». ويجب أن يتطابق majaz_type و subtype مع explanation تطابقاً تاماً دون أي تناقض.\n"
    "3. لا تستخرج أي صنف خارج الفئات الثلاث (istiarah, tasybih, kinayah) ولا تصنّف العبارة الواحدة في أكثر من نوع؛ استخرج بحد أقصى 6 مواضع مجازية هي الأوضح والأقوى في الصفحة. ارفض تماماً (امتنع عن الاستخراج) كل «مجاز مرسل» (علاقته غير المشابهة كالمحلية والسببية، مثل «واسأل القرية»، «جلّت يده») وكل «مجاز عقلي» (إسناد الفعل إلى غير فاعله الحقيقي، مثل «يطؤهم الطريق»)، ولا تُقحمهما أبداً في istiarah.\n"
    "4. ارفض رفضاً قاطعاً ولا تستخرج: (أ) أمثلة النحو الصرفية والقياسية الجافة مثل «زيد قائم»، «زيد منطلق»، «هو زيد عالم»، «أفضل من عمرو»، (ب) الحواشي والإحالات الببليوغرافية الحديثة مثل «الأزهر»، «عدد ربيع الأول»، «هـ»، «المرجع المذكور» وأرقام الصفحات، (ج) النثر التنظيري والتعريفات اللغوية/البلاغية المجردة مثل «النجم واحد وجمع»، (د) نثر التقديم أو التحقيق أو الإسناد وتراجم المؤلفين وسنوات وفياتهم مثل «فابن قتيبة المتوفى سنة ٢٧٦»، (هـ) الأمثلة التي يبطلها المؤلف ويردّها مثل «ليس بشيء» أو «وهذا فاسد»، (و) النصوص غير العربية أو الفارسية مثل «دور باد» أو «ميل زنكي بمستي» أو «صرفا أو عقارا بايخست».\n"
    "5. إذا خلت الصفحة من مجاز بياني صريح وواضح، أو إذا شككت هل المعنى مجازي حقاً أم حقيقي/حرفي، فأرجع فوراً {\"has_majaz\": false, \"items\": []}. يُمنع منعاً باتاً إقحام العبارات الحرفية أو الجمل التقريرية والتقسيمات النثرية (مثل «والثاني واش يسعى...» أو «القرب ممنوع») في الاستعارة المكنية، كما يُمنع اختراع مشبه به مبهم أو صوري مثل «الشيء المحذوف» أو «شيء محذوف» أو «الشخص الذي...»؛ ويُمنع منعاً باتاً نسخ أو استعارة مشبه به من الأمثلة التوضيحية أدناه ما لم توجد في نص الصفحة قرينة لفظية صريحة تدل عليه؛ إن لم يوجد مشبه به حسي أو معنوي محدد بالاسم (كالنار، البحر، السيف، النور) فلا تستخرج العبارة أصلاً.\n"
    "6. انقل العبارة في حقل phrase حرفياً كما وردت في النص الأصلي دون تحريف أو اختصار، واكتب في explanation شرحاً بلاغياً وافياً (جملة كاملة لا تقل عن 15 حرفاً) يوافق majaz_type و subtype تماماً.\n\n"
    "أمثلة توضيحية إيجابية (للاسترشاد بالبنية فقط — يُمنع نسخ مشبّهها به في نصوص أخرى بلا قرينة):\n"
    "- تشبيه مرسل: «ماء صافٍ كقضيب البلّور» -> majaz_type: \"tasybih\", subtype: \"تشبيه مرسل\", tenor_mushabbah: \"الماء الصافي\", vehicle_mushabbah_bih: \"قضيب البلور\", explanation: \"تشبيه مرسل صُرّح فيه بأداة التشبيه الكاف تشبيهاً لصفاء الماء بالبلور.\"\n"
    "- تشبيه بليغ: «العلم نور» -> majaz_type: \"tasybih\", subtype: \"تشبيه بليغ\", tenor_mushabbah: \"العلم\", vehicle_mushabbah_bih: \"النور\", explanation: \"تشبيه بليغ حُذفت فيه أداة التشبيه ووجه الشبه للمبالغة في اتحاد الطرفين.\"\n"
    "- استعارة مكنية (مثال ١): «نطقت الحال بالشكوى» -> majaz_type: \"istiarah\", subtype: \"استعارة مكنية\", tenor_mushabbah: \"الحال\", vehicle_mushabbah_bih: \"الإنسان المتكلم (محذوف)\", explanation: \"استعارة مكنية شُبّهت فيها الحال بالإنسان وحُذف المشبه به ورُمز له بشيء من لوازمه وهو النطق.\"\n"
    "- استعارة مكنية (مثال ٢): «ألقى الدهر عصاه» -> majaz_type: \"istiarah\", subtype: \"استعارة مكنية\", tenor_mushabbah: \"الدهر\", vehicle_mushabbah_bih: \"المسافر المقيم (محذوف)\", explanation: \"استعارة مكنية شُبّه فيها الدهر بالمسافر وحُذف المشبه به ورُمز له بقرينة إلقاء العصا.\"\n"
    "- استعارة تصريحية: «رأيت بحراً يفيض علماً» -> majaz_type: \"istiarah\", subtype: \"استعارة تصريحية\", tenor_mushabbah: \"العالم\", vehicle_mushabbah_bih: \"البحر\", explanation: \"استعارة تصريحية صُرّح فيها بلفظ المشبه به البحر وحُذف المشبه وهو العالم.\"\n"
    "- كناية (مثال ١): «فلان كثير الرماد» -> majaz_type: \"kinayah\", subtype: \"كناية عن صفة\", tenor_mushabbah: \"كثرة الرماد\", vehicle_mushabbah_bih: \"الكرم والجود\", explanation: \"كناية عن صفة الكرم؛ لأن كثرة الرماد تستلزم كثرة إيقاد النار لإطعام الضيوف دون تشبيه.\"\n"
    "- كناية (مثال ٢): «طويل النجاد رفيع العماد» -> majaz_type: \"kinayah\", subtype: \"كناية عن صفة\", tenor_mushabbah: \"طول النجاد\", vehicle_mushabbah_bih: \"طول القامة والشجاعة\", explanation: \"كناية عن صفة طول القامة والسيادة مع جواز إرادة المعنى الأصلي الحقيقي لا تشبيه فيه.\"\n"
    "- كناية (مثال ٣): «نؤوم الضحى» -> majaz_type: \"kinayah\", subtype: \"كناية عن صفة\", tenor_mushabbah: \"النوم وقت الضحى\", vehicle_mushabbah_bih: \"الترف والنعمة\", explanation: \"كناية عن الترف والغنى ووجود من يكفيها الخدمة مع جواز إرادة المعنى الحقيقي.\"\n\n"
    "أمثلة سلبية واجب إرجاع {\"has_majaz\": false, \"items\": []} لها (يُمنع استخراجها مجازاً):\n"
    "- مثال نحوي قياسي: «زيد منطلق، وهو زيد عالم، وأفضل من عمرو.» -> {\"has_majaz\": false, \"items\": []}\n"
    "- إحالة ببليوغرافية أو حاشية: «مجلة الأزهر، عدد ربيع الأول ١٣٦٠ هـ، المرجع المذكور ص ٤٥.» -> {\"has_majaz\": false, \"items\": []}\n"
    "- نثر تنظيري بلاغي: «الاستعارة هي استعمال اللفظ في غير ما وُضع له لعلاقة المشابهة.» -> {\"has_majaz\": false, \"items\": []}\n"
    "- جملة حرفية أو تقديم محقق: «أنشد قول ابن لنكك في دمامة الجاحظ.» -> {\"has_majaz\": false, \"items\": []}\n"
    "- نص فارسي أو غير عربي: «آب است» أو «دور باد» أو «ميل زنكي بمستي» -> {\"has_majaz\": false, \"items\": []}\n"
    "- مجاز مرسل أو مجاز عقلي (خارج الفئات الثلاث): «واسأل القرية» أو «جلّت يده» أو «يطؤهم الطريق» -> {\"has_majaz\": false, \"items\": []}\n"
    "- سلسلة إسناد أو أسماء: «حدثنا محمد بن إسحاق عن عبد الله بن عباس قال.» -> {\"has_majaz\": false, \"items\": []}"
)

MAJAZ_USER_TEMPLATE = (
    "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
    "النص:\n{text}\n\n"
    "استخرج الاستعارات (مكنية/تصريحية/تمثيلية) والتشبيهات والكنايات الواضحة والقوية فقط بصيغة JSON بالعربية الفصحى. "
    "إن لم توجد صور بيانية صريحة فأرجع قائمة فارغة []، ولا تخترع استعارة لعبارة حرفية أو بمشبه به مبهم مثل «الشيء المحذوف»."
)

_CYRILLIC_LEAK_RE = re.compile(r"[\u0400-\u04FF]")
_CJK_LEAK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")
_PERSIAN_CHARS_RE = re.compile(r"[پچژگ]")
_PERSIAN_WORD_MARKERS_RE = re.compile(
    r"(?<![\u0621-\u064A\u0671\u067E\u0686\u0698\u06AF])"
    r"(?:آب|است|سرد|نبيذ)"
    r"(?![\u0621-\u064A\u0671\u067E\u0686\u0698\u06AF])"
)
_ENGLISH_LEAK_RE = re.compile(r"[\u0621-\u064A][A-Za-z]{2,}|[A-Za-z]{2,}[\u0621-\u064A]|[A-Za-z]{4,}")
_ALLOWED_MAJAZ_LATIN = frozenset({"istiarah", "tasybih", "kinayah"})
_VALID_MAJAZ_TYPES = frozenset({"istiarah", "tasybih", "kinayah"})
_PREDATOR_VEHICLE_RE = re.compile(r"(?:^|\s)(?:ال)?(?:سبع|اسد|وحش)(?:\s|$|\()")
_PREDATOR_QARINAH_RE = re.compile(
    r"(?:اظفار|ظفر|مخالب|مخلب|انياب|ناب|زئير|افترس|يفترس|فريسة|سبع|اسد|منية|المنية|وحش|هزبر|ليث)"
)
_KINAYAH_NEGATED_TASYBIH_RE = re.compile(
    r"(?:لا|ليس|ليست|دون|بدون|بلا|غير|وليس|وليست)\s+(?:في[هها]\s+)?(?:تشبيه|تشبيها|استعارة)"
)
_EDITORIAL_PHRASE_PREFIX_RE = re.compile(
    r"^\s*(?:باب\s+في|فصل\s+في|مسألة\s+في|أنشد\s+قول|انشد\s+قول|قال\s+المؤلف)\b"
)
_NAHWU_GENERIC_EXAMPLE_RE = re.compile(
    r"(?:^|\s)(?:(?:هو\s+)?زيد\s+(?:قائم|منطلق|عالم|كريم|شجاع|اخوك|ضارب|افضل)|"
    r"افضل\s+من\s+عمرو|ضرب\s+زيد\s+عمرا|قام\s+زيد|ان\s+زيدا\s+قائم)(?=$|\s|[،؛\.])"
)
_MODERN_BIBLIO_FOOTNOTE_RE = re.compile(
    r"(?:الازهر|عدد\s+ربيع\s+الاول|المرجع\s+المذكور|المصدر\s+السابق|المرجع\s+السابق|"
    r"طبعة\s+دار|مطبعة\s+|[٠-٩0-9]{3,4}\s*هـ|(?:^|\s)ص\s*[:\.\-]?\s*[٠-٩0-9]+)"
)
_METALANGUAGE_DEF_RE = re.compile(
    r"^\s*(?:اعلم\s+ان|المراد\s+ب|ينقسم\s+(?:المجاز|التشبيه|الاستعارة|الكناية)|"
    r"(?:الاستعارة|التشبيه|الكناية|المجاز)\s+(?:هي|هو|في\s+اللغة|في\s+الاصطلاح|عبارة\s+عن))\b"
)
_ANALYTICAL_METADESC_PHRASE_RE = re.compile(
    r"^\s*(?:تشبيه\s+\S+(?:\s+\S+){0,8}\s+ب\s*\S+|"
    r"جعل\s+ما\s+ليس\s+ب\s*\S+)"
)
_DELETED_ADAT_EXPL_RE = re.compile(
    r"حذف(?:ت)?\s+(?:فيه\s+|فيها\s+|منه\s+|منها\s+)?(?:اداة\s+التشبيه|الاداة)"
)
_PLACEHOLDER_VEHICLE_ANY_RE = re.compile(
    r"(?:(?:ال)?شيء\s+(?:ال)?محذوف|(?:ال)?امر\s+(?:ال)?محذوف|"
    r"بشيء\s+محذوف|(?:ال)?مشبه\s+به\s+(?:ال)?محذوف)"
)
_PLACEHOLDER_VEHICLE_VAGUE_RE = re.compile(
    r"^\s*(?:ال)?(?:شيء|شخص|انسان|امر)\s+(?:الذي|التي|يمكن|يقوم|يفعل)\b"
)


def _majaz_dedup_key(phrase: str) -> str:
    """Normalize a Majaz phrase for deduplication, collapsing a leading conjunction و/ف on the first word."""
    toks = tokenize_arabic_words(phrase)
    if not toks:
        return phrase.strip()
    first = toks[0]
    if len(first) >= 4 and first[0] in ("و", "ف") and first not in _WAW_INITIAL_ROOT_WORDS:
        toks[0] = first[1:]
    return " ".join(toks)


def _has_language_leak(text: str) -> bool:
    """Return True if text contains Cyrillic, CJK, Persian letters/markers, or non-enum English fragments."""
    if not text:
        return False
    no_h = _HARAKAT_TATWIL_RE.sub("", text)
    if (
        _CYRILLIC_LEAK_RE.search(text)
        or _CJK_LEAK_RE.search(text)
        or _PERSIAN_CHARS_RE.search(text)
        or _PERSIAN_WORD_MARKERS_RE.search(no_h)
    ):
        return True
    for m in _ENGLISH_LEAK_RE.finditer(text):
        if m.group(0).lower() not in _ALLOWED_MAJAZ_LATIN:
            return True
    return False


def _phrase_exists_in_page(phrase: str, page_text: str) -> bool:
    """Verify LLM-extracted phrase is an exact substring of source page text after harakat/punctuation normalization."""
    norm_phrase = " ".join(tokenize_arabic_words(phrase))
    if not norm_phrase:
        return False
    norm_page = " ".join(tokenize_arabic_words(page_text))
    if not norm_page:
        return False
    return norm_phrase in norm_page


def _extract_sentence_context(phrase: str, page_text: str, radius: int = 80) -> str:
    """Extract a +-radius char snippet around `phrase` from `page_text` as context fallback."""
    clean_page = re.sub(r"\s+", " ", (page_text or "")).strip()
    if not clean_page:
        return ""
    raw_phrase = (phrase or "").strip()
    if raw_phrase and raw_phrase in clean_page:
        idx = clean_page.find(raw_phrase)
        start = max(0, idx - radius)
        end = min(len(clean_page), idx + len(raw_phrase) + radius)
        return clean_page[start:end].strip()

    # Fallback: locate first normalized Arabic word of phrase in page
    p_words = tokenize_arabic_words(raw_phrase)
    if p_words:
        target = p_words[0]
        for m in _RAW_ARABIC_WORD_RE.finditer(clean_page):
            if normalize_arabic(m.group(0)) == target:
                start = max(0, m.start() - radius)
                end = min(len(clean_page), m.end() + radius)
                return clean_page[start:end].strip()
    return clean_page[: min(len(clean_page), radius * 2)].strip()


def _build_majaz_context(item: Dict[str, Any], page_text: str) -> str:
    """Build non-empty context string from tenor/vehicle fields, falling back to source sentence snippet."""
    tenor = str(
        item.get("tenor_mushabbah")
        or item.get("musyabbah")
        or item.get("mushabbah")
        or item.get("source")
        or ""
    ).strip()
    vehicle = str(
        item.get("vehicle_mushabbah_bih")
        or item.get("musyabbah_bih")
        or item.get("mushabbah_bih")
        or item.get("target")
        or ""
    ).strip()
    if tenor and vehicle:
        return f"{tenor} -> {vehicle}"
    if tenor or vehicle:
        pair_part = tenor or vehicle
        snippet = _extract_sentence_context(str(item.get("phrase") or ""), page_text, radius=60)
        return f"{pair_part} | {snippet}" if snippet else pair_part
    snippet = _extract_sentence_context(str(item.get("phrase") or ""), page_text, radius=80)
    return snippet or str(item.get("phrase") or "").strip()


def _both_parties_explicit_in_phrase(phrase: str, tenor: str, vehicle: str) -> bool:
    """Return True if both mushabbah and mushabbah_bih appear explicitly in `phrase` (so it is tasybih, not istiarah)."""
    p_toks = {_strip_article_only(t) for t in tokenize_arabic_words(phrase)}
    t_toks = {_strip_article_only(t) for t in tokenize_arabic_words(tenor) if t not in _ARABIC_STOPWORDS}
    v_toks = {_strip_article_only(t) for t in tokenize_arabic_words(vehicle) if t not in _ARABIC_STOPWORDS}
    if not t_toks or not v_toks:
        return False
    return bool(p_toks & t_toks) and bool(p_toks & v_toks)


_TASYBIH_ADAT_WORDS = frozenset({"مثل", "شبه", "نظير", "مثيل", "شبيه", "كمثل", "بمثل", "كما"})
_TASYBIH_KAF_NON_ADAT = frozenset({
    "كان", "كانت", "كانوا", "كانه", "كانها", "كانهم", "كتاب", "كتابه", "كتب", "كلام", "كلامه",
    "كثير", "كثيرا", "كثيرة", "كبير", "كبيرا", "كبيرة", "كبر", "كبري", "كبار", "كبد", "كبت", "كبش",
    "كريم", "كريما", "كريمة", "كشف", "كشفت", "كشفه", "كشفها", "كشفوا", "كشفا",
    "كذلك", "كناية", "كيف", "كل", "كله", "كلها", "كلهم",
    "كلما", "كف", "كفي", "كانتا", "كون", "كونه", "كلمة", "كلمات", "كلا", "كلاهما", "كاد", "كادت",
    "كفاية", "كمال",
})
_KAANNA_RAW_RE = re.compile(r"(?:^|[\s،؛:«\"'(])(?:[وف])?كأن(?:ه|ها|هم|هن|هما|ك|كم|كن|ي|نا|ما)?(?=$|[\s،؛:»\"')\.])")
_FOREIGN_QUOTE_CONTEXT_MARKERS = ("بالفارسية", "الفارسية", "كلام العجم", "بالعجمية")


_TASYBIH_EXEMPLIFICATION_RE = re.compile(
    r"(?:^|[\s،؛:«\"'(])(?:و|ف|ب)?مثل(?:ه|ها|هم|ا)?(?=\s+(?:قولهم|قوله|قولك|قولنا|ذلك|هذا|هذه|ما\s+قال|ان\s+تقول)|[\s،؛\.»\"')]|$)"
)
_VOCALIZED_KAF_ADAT_RE = re.compile(r"(?:^|[\s،؛:«\"'(])(?:[وف][\u064E]?)?ك\u064E[\u0621-\u064A]{3,}")


def _has_explicit_tasybih_adat(phrase: str) -> bool:
    """Return True if phrase contains an explicit Arabic simile particle (كأن، كما، مثل، شبه، نظير، كالـ، كَـ)."""
    if not phrase:
        return False
    raw_no_h = _HARAKAT_TATWIL_RE.sub("", phrase)
    if _KAANNA_RAW_RE.search(raw_no_h):
        return True
    if _VOCALIZED_KAF_ADAT_RE.search(phrase):
        return True
    # Strip non-simile exemplification phrases (مثل قولهم / ومثله / مثلاً / مثل ذلك) before checking مثل
    scrubbed_norm = _TASYBIH_EXEMPLIFICATION_RE.sub(" ", normalize_arabic(phrase))
    toks = tokenize_arabic_words(scrubbed_norm)
    for idx, w in enumerate(toks):
        if w in _TASYBIH_ADAT_WORDS or (len(w) >= 4 and w[0] in ("و", "ف") and w[1:] in _TASYBIH_ADAT_WORDS):
            return True
        if (w.startswith("كال") and len(w) >= 5) or (w.startswith(("وكال", "فكال")) and len(w) >= 6):
            return True
        # Bare proclitic كـ + indefinite mudhaf followed by definite الـ (e.g. كقضيب البلور، كشدق الأعلم، كبعر الكبش)
        if (
            w.startswith("ك")
            and len(w) >= 4
            and w not in _TASYBIH_KAF_NON_ADAT
            and w not in _ARABIC_STOPWORDS
            and not w.startswith(("كت", "كل", "كث", "كر", "كن", "كو", "كي", "كف", "كم", "كس"))
            and idx + 1 < len(toks)
            and toks[idx + 1].startswith("ال")
            and len(toks[idx + 1]) >= 4
        ):
            return True
    return False


def _item_has_language_leak(item: Dict[str, Any]) -> bool:
    """Check ALL string fields of a Majaz item for Cyrillic, CJK, Persian letters/markers, or non-enum Latin leaks."""
    for key, val in item.items():
        if key in ("majaz_type", "device"):
            continue
        if not isinstance(val, str) or not val:
            continue
        if key == "subtype":
            # Allow transliterated subtype labels (e.g. makniyyah/baligh) while still blocking Cyrillic/CJK/Persian
            no_h = _HARAKAT_TATWIL_RE.sub("", val)
            if (
                _CYRILLIC_LEAK_RE.search(val)
                or _CJK_LEAK_RE.search(val)
                or _PERSIAN_CHARS_RE.search(val)
                or _PERSIAN_WORD_MARKERS_RE.search(no_h)
            ):
                return True
            continue
        if _has_language_leak(val):
            return True
    return False


def postprocess_majaz_items(
    items: Sequence[Dict[str, Any]],
    page_text: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter language leaks/hallucinations, enforce device-vs-explanation consistency, and deduplicate phrases."""
    counts = {
        "language_leak_filtered_count": 0,
        "phrase_mismatch_filtered_count": 0,
        "reclassified_to_tasybih_count": 0,
        "deduped_phrase_count": 0,
        "persian_or_short_filtered_count": 0,
        "device_explanation_reclassified_count": 0,
        "device_explanation_dropped_count": 0,
        "non_majaz_filtered_count": 0,
    }
    by_norm_phrase: Dict[str, Dict[str, Any]] = {}
    ordered_keys: List[str] = []
    page_text_norm = normalize_arabic(page_text) if page_text else ""
    page_has_foreign_marker = any(m in page_text_norm for m in _FOREIGN_QUOTE_CONTEXT_MARKERS)

    for raw in items:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        phrase = str(item.get("phrase") or item.get("quote") or "").strip()
        explanation = str(item.get("explanation") or "").strip()
        if _item_has_language_leak(item):
            counts["language_leak_filtered_count"] += 1
            continue
        item_ctx_norm = normalize_arabic(f"{phrase} {explanation} {item.get('context') or ''}")
        if page_has_foreign_marker or any(m in item_ctx_norm for m in _FOREIGN_QUOTE_CONTEXT_MARKERS):
            counts["persian_or_short_filtered_count"] += 1
            continue
        if _EDITORIAL_PHRASE_PREFIX_RE.search(phrase):
            counts["persian_or_short_filtered_count"] += 1
            continue
        phrase_norm = normalize_arabic(phrase)
        if (
            _NAHWU_GENERIC_EXAMPLE_RE.search(phrase_norm)
            or _MODERN_BIBLIO_FOOTNOTE_RE.search(phrase_norm)
            or _METALANGUAGE_DEF_RE.search(phrase_norm)
            or _ANALYTICAL_METADESC_PHRASE_RE.search(phrase_norm)
        ):
            counts["non_majaz_filtered_count"] += 1
            continue
        meaningful_words = [
            w for w in tokenize_arabic_words(phrase)
            if len(w) >= 2 and w not in _ARABIC_STOPWORDS
        ]
        if len(meaningful_words) < 2:
            counts["persian_or_short_filtered_count"] += 1
            continue
        if page_text and not _phrase_exists_in_page(phrase, page_text):
            counts["phrase_mismatch_filtered_count"] += 1
            continue
        if len(explanation) < 15:
            counts["persian_or_short_filtered_count"] += 1
            continue

        mtype = str(item.get("majaz_type") or item.get("device") or "istiarah").strip().lower()
        if mtype not in _VALID_MAJAZ_TYPES:
            counts["device_explanation_dropped_count"] += 1
            continue
        item["majaz_type"] = mtype
        tenor = str(item.get("tenor_mushabbah") or "").strip()
        vehicle = str(item.get("vehicle_mushabbah_bih") or "").strip()
        expl_norm = normalize_arabic(explanation)
        vehicle_norm = normalize_arabic(vehicle)
        if _PLACEHOLDER_VEHICLE_ANY_RE.search(vehicle_norm) or _PLACEHOLDER_VEHICLE_ANY_RE.search(expl_norm):
            counts["non_majaz_filtered_count"] += 1
            continue
        if mtype in ("istiarah", "tasybih") and _PLACEHOLDER_VEHICLE_VAGUE_RE.search(vehicle_norm):
            counts["non_majaz_filtered_count"] += 1
            continue
        # Anti-anchoring guard: reject hallucinated "السبع" / "الأسد" vehicle when neither phrase nor page carries predator qarinah
        if _PREDATOR_VEHICLE_RE.search(vehicle_norm):
            qarinah_scope = f"{phrase_norm} {page_text_norm}" if page_text_norm else phrase_norm
            if not _PREDATOR_QARINAH_RE.search(qarinah_scope):
                counts["non_majaz_filtered_count"] += 1
                continue
        sub_norm = normalize_arabic(str(item.get("subtype") or ""))
        has_istiarah_kw = "استعارة" in expl_norm or "استعار" in expl_norm
        has_explicit_istiarah_sub = any(
            kw in expl_norm for kw in ("استعارة مكنية", "استعارة تصريحية", "استعارة تمثيلية")
        )
        has_tasybih_kw = "تشبيه" in expl_norm
        has_kinayah_kw = "كناية" in expl_norm or "كنى" in expl_norm or "لازم" in expl_norm
        has_deleted_adat_expl = bool(_DELETED_ADAT_EXPL_RE.search(expl_norm))
        has_no_adat_kw = has_deleted_adat_expl or any(
            kw in expl_norm
            for kw in (
                "دون اداة",
                "بدون اداة",
                "دون الحاجة لاداة",
                "بغير اداة",
                "حذف الاداة",
                "حذفت الاداة",
                "حذفت اداة التشبيه",
                "حذفت فيه اداة التشبيه",
                "تشبيه بليغ",
            )
        )
        has_adat = _has_explicit_tasybih_adat(phrase)

        if mtype == "istiarah":
            if has_tasybih_kw and not has_istiarah_kw:
                item["majaz_type"] = "tasybih"
                mtype = "tasybih"
                item["subtype"] = "تشبيه بليغ" if has_no_adat_kw else ("تشبيه مرسل" if has_adat else "تشبيه بليغ")
                counts["reclassified_to_tasybih_count"] += 1
                counts["device_explanation_reclassified_count"] += 1
            elif has_adat:
                if has_istiarah_kw and not has_tasybih_kw:
                    # Explicit simile particle contradicts explanation that only claims istiarah -> drop
                    counts["device_explanation_dropped_count"] += 1
                    continue
                item["majaz_type"] = "tasybih"
                mtype = "tasybih"
                item["subtype"] = "تشبيه بليغ" if has_no_adat_kw else "تشبيه مرسل"
                counts["reclassified_to_tasybih_count"] += 1
        elif mtype == "tasybih":
            if has_explicit_istiarah_sub:
                # Contradictory tasybih + istiarah subtype: drop if self-contradictory (also mentions تشبيه)
                # or has explicit simile particle / both parties; otherwise reclassify cleanly to istiarah.
                if (
                    has_tasybih_kw
                    or has_adat
                    or (tenor and vehicle and _both_parties_explicit_in_phrase(phrase, tenor, vehicle))
                ):
                    counts["device_explanation_dropped_count"] += 1
                    continue
                item["majaz_type"] = "istiarah"
                mtype = "istiarah"
                if "مكنية" in expl_norm:
                    item["subtype"] = "استعارة مكنية"
                elif "تصريحية" in expl_norm:
                    item["subtype"] = "استعارة تصريحية"
                elif "تمثيلية" in expl_norm:
                    item["subtype"] = "استعارة تمثيلية"
                counts["device_explanation_reclassified_count"] += 1
            elif has_istiarah_kw and not has_tasybih_kw:
                counts["device_explanation_dropped_count"] += 1
                continue
            elif "مرسل" in sub_norm and has_deleted_adat_expl:
                # Deterministic contradiction: subtype claims مرسل while explanation states أداة التشبيه was omitted -> drop
                counts["device_explanation_dropped_count"] += 1
                continue
            elif "بليغ" in sub_norm and has_adat:
                if has_deleted_adat_expl or has_no_adat_kw:
                    # Deterministic contradiction: explicit adat in phrase vs explanation claiming omitted adat -> drop
                    counts["device_explanation_dropped_count"] += 1
                    continue
                item["subtype"] = "تشبيه مرسل"
                counts["device_explanation_reclassified_count"] += 1
            elif "مرسل" in sub_norm and has_no_adat_kw:
                item["subtype"] = "تشبيه بليغ"
                counts["device_explanation_reclassified_count"] += 1
            elif has_adat and not has_no_adat_kw:
                cur_sub = str(item.get("subtype") or "").strip()
                if not cur_sub or "بليغ" in cur_sub or "استعارة" in cur_sub:
                    item["subtype"] = "تشبيه مرسل"
        elif mtype == "kinayah":
            expl_without_neg = _KINAYAH_NEGATED_TASYBIH_RE.sub(" ", expl_norm)
            has_pos_tasybih_kw = "تشبيه" in expl_without_neg
            has_pos_istiarah_kw = "استعارة" in expl_without_neg or "استعار" in expl_without_neg
            if (
                "حيث شبه" in expl_without_neg
                or "شبه فيها" in expl_without_neg
                or has_pos_tasybih_kw
                or (not has_kinayah_kw and has_pos_istiarah_kw)
            ):
                counts["device_explanation_dropped_count"] += 1
                continue

        # Final device-vs-explanation consistency gate: never emit contradictory items
        final_sub_norm = normalize_arabic(str(item.get("subtype") or ""))
        if mtype == "tasybih" and (
            has_explicit_istiarah_sub
            or (has_istiarah_kw and not has_tasybih_kw)
            or (has_adat and has_deleted_adat_expl)
            or ("مرسل" in final_sub_norm and has_deleted_adat_expl)
            or ("بليغ" in final_sub_norm and has_adat)
        ):
            counts["device_explanation_dropped_count"] += 1
            continue
        if mtype == "istiarah" and has_tasybih_kw and not has_istiarah_kw:
            counts["device_explanation_dropped_count"] += 1
            continue

        norm_key = _majaz_dedup_key(phrase) or phrase
        if norm_key in by_norm_phrase:
            counts["deduped_phrase_count"] += 1
            prev = by_norm_phrase[norm_key]
            try:
                new_c = float(item.get("confidence") or 0.0)
            except (TypeError, ValueError):
                new_c = 0.0
            try:
                old_c = float(prev.get("confidence") or 0.0)
            except (TypeError, ValueError):
                old_c = 0.0
            if new_c > old_c:
                by_norm_phrase[norm_key] = item
            continue

        by_norm_phrase[norm_key] = item
        ordered_keys.append(norm_key)

    # Reject same-page substring duplicates (e.g. "كشدق الأعلم" inside "تمكو فريصته كشدق الأعلم")
    final_keys: List[str] = []
    for k in ordered_keys:
        padded_k = f" {k} "
        is_sub = any(
            other != k and len(other) > len(k) and padded_k in f" {other} "
            for other in ordered_keys
        )
        if is_sub:
            counts["deduped_phrase_count"] += 1
            continue
        final_keys.append(k)

    return [by_norm_phrase[k] for k in final_keys], counts


def _run_majaz_vllm_stage(
    ctx: Any,
    pages: List[Dict[str, Any]],
    requested_model_id: Optional[str],
    vram_gb: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any], Dict[str, Any]]:
    """Run Layer (b) vLLM batch worker in /tmp/venv_vllm and map validated Majaz items by page_id."""
    profile = select_vllm_model_profile(vram_gb=vram_gb, requested_model_id=requested_model_id)
    constraints_path = resolve_constraints_path("vllm.txt")
    venv_python = ensure_vllm_venv(
        constraints_path=constraints_path,
        drive_io=getattr(ctx, "drive_io", None) if getattr(ctx, "cache_hf_to_drive", True) else None,
    )
    worker_script = resolve_worker_script_path("vllm_batch_worker.py")

    majaz_jsonl = ctx.output_dir / "majaz_vllm_checkpoint.jsonl"
    majaz_ckpt_name = f"{getattr(ctx, 'job_id', 'job')}_majaz_ckpt.jsonl"
    drive_io = getattr(ctx, "drive_io", None)
    if (
        not (majaz_jsonl.exists() and majaz_jsonl.stat().st_size > 0)
        and drive_io is not None
        and hasattr(drive_io, "list_files")
        and hasattr(drive_io, "download_file")
    ):
        folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
        for fkey in ("checkpoints", "outputs", "job_output"):
            pid_folder = folder_ids.get(fkey)
            if not pid_folder:
                continue
            try:
                matches = drive_io.list_files(pid_folder, name_equals=majaz_ckpt_name, page_size=5)
                if matches:
                    drive_io.download_file(str(matches[0]["id"]), majaz_jsonl)
                    break
            except Exception:
                continue
    pages_path = ctx.output_dir / "_balaghah_pages_input.json"
    pages_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    worker_cfg: Dict[str, Any] = {
        "pages_path": str(pages_path),
        "output_jsonl": str(majaz_jsonl),
        "checkpoint_state_path": str(ctx.output_dir / "majaz_vllm_checkpoint.json"),
        "model_id": profile["model_id"],
        "json_schema": MAJAZ_JSON_SCHEMA,
        "system_prompt": MAJAZ_SYSTEM_PROMPT,
        "user_prompt_template": MAJAZ_USER_TEMPLATE,
        "checkpoint_every": CHECKPOINT_EVERY_PAGES,
        "temperature": 0.0,
        "max_tokens": 1536,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.4,
        "max_retries": 1,
        "enable_thinking": False,
        "reject_language_leak": True,
        "heartbeat_interval_sec": 45,
        "hf_home": str(ctx.cache_dir / "hf_vllm"),
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix="_majaz_cfg.json", encoding="utf-8", delete=False) as tf:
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

    stderr_lines: List[str] = []
    proc: Optional[subprocess.Popen[str]] = None
    try:
        proc = subprocess.Popen(
            [str(venv_python), str(worker_script), str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            start_new_session=(os.name == "posix"),
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("@@COLAB_HUB_EVENT "):
                try:
                    ev = json.loads(line[len("@@COLAB_HUB_EVENT ") :])
                except Exception:
                    continue
                ev_type = ev.get("type")
                if ev_type in ("loading_model", "heartbeat", "sampling_config"):
                    stage_lbl = str(ev.get("stage") or ev_type)
                    elapsed = ev.get("elapsed_sec")
                    elapsed_msg = f" ({elapsed}s)" if elapsed is not None else ""
                    ctx.report_progress(42, f"vLLM Majaz [{stage_lbl}]{elapsed_msg}: {profile['model_id']}")
                    continue
                if ev_type == "checkpoint":
                    done_n = int(ev.get("completed_pages") or 0)
                    tot_n = max(1, int(ev.get("total_pages") or len(pages)))
                    pct = 45 + int((done_n / tot_n) * 35)
                    ctx.report_progress(min(80, pct), f"Lapis Neural Majaz: {done_n}/{tot_n} halaman selesai.")
                    if hasattr(ctx, "save_checkpoint"):
                        try:
                            ctx.save_checkpoint(
                                {
                                    "recipe": RECIPE_META["name"],
                                    "stage": "majaz_vllm",
                                    "completed_pages": done_n,
                                    "total_pages": tot_n,
                                    "model_id": profile["model_id"],
                                }
                            )
                        except Exception:
                            pass
                    if drive_io is not None and majaz_jsonl.exists() and hasattr(drive_io, "upload_file_resumable"):
                        folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
                        parent_id = folder_ids.get("checkpoints") or folder_ids.get("outputs")
                        if parent_id:
                            try:
                                drive_io.upload_file_resumable(
                                    majaz_jsonl,
                                    parent_id=parent_id,
                                    name=majaz_ckpt_name,
                                    mime_type="application/x-ndjson",
                                )
                            except Exception:
                                pass
            elif line:
                stderr_lines.append(line)
                if len(stderr_lines) > 80:
                    stderr_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"vllm_batch_worker (Majaz) gagal (exit {rc}): " + "\n".join(stderr_lines[-20:]))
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
        try:
            cfg_path.unlink(missing_ok=True)
            pages_path.unlink(missing_ok=True)
        except Exception:
            pass

    page_text_map: Dict[str, str] = {str(p.get("page_id") or ""): str(p.get("text") or "") for p in pages}
    page_citation_map: Dict[str, str] = {str(p.get("page_id") or ""): str(p.get("citation") or "") for p in pages}

    majaz_by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    valid_json_count = 0
    invalid_json_count = 0
    failed_pages: List[str] = []
    raw_items_count = 0
    kept_items_count = 0
    language_leak_filtered_count = 0
    phrase_mismatch_filtered_count = 0
    persian_or_short_filtered_count = 0
    device_explanation_dropped_count = 0
    non_majaz_filtered_count = 0
    reclassified_to_tasybih_count = 0
    device_explanation_reclassified_count = 0
    deduped_phrase_count = 0

    if majaz_jsonl.exists():
        with majaz_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                pid = str(rec.get("page_id") or "")
                if rec.get("schema_error") is not None:
                    invalid_json_count += 1
                    cit = str(rec.get("citation") or page_citation_map.get(pid) or pid)
                    failed_pages.append(cit)
                    continue
                valid_json_count += 1
                parsed = rec.get("parsed")
                p_text = page_text_map.get(pid, "")
                if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                    raw_items_count += sum(1 for x in parsed["items"] if isinstance(x, dict))
                    cleaned_items, pp_counts = postprocess_majaz_items(parsed["items"], page_text=p_text)
                    language_leak_filtered_count += pp_counts["language_leak_filtered_count"]
                    phrase_mismatch_filtered_count += pp_counts["phrase_mismatch_filtered_count"]
                    persian_or_short_filtered_count += pp_counts["persian_or_short_filtered_count"]
                    device_explanation_dropped_count += pp_counts["device_explanation_dropped_count"]
                    non_majaz_filtered_count += pp_counts["non_majaz_filtered_count"]
                    reclassified_to_tasybih_count += pp_counts["reclassified_to_tasybih_count"]
                    device_explanation_reclassified_count += pp_counts["device_explanation_reclassified_count"]
                    deduped_phrase_count += pp_counts["deduped_phrase_count"]
                    kept_items_count += len(cleaned_items)
                    majaz_by_page[pid].extend(cleaned_items)

    total_dropped_count = (
        language_leak_filtered_count
        + phrase_mismatch_filtered_count
        + persian_or_short_filtered_count
        + device_explanation_dropped_count
        + non_majaz_filtered_count
        + deduped_phrase_count
    )
    vllm_stats: Dict[str, Any] = {
        "valid_json_count": valid_json_count,
        "invalid_json_count": invalid_json_count,
        "failed_pages": failed_pages,
        "raw_items_count": raw_items_count,
        "kept_items_count": kept_items_count,
        "total_dropped_count": total_dropped_count,
        "language_leak_filtered_count": language_leak_filtered_count,
        "phrase_mismatch_filtered_count": phrase_mismatch_filtered_count,
        "persian_or_short_filtered_count": persian_or_short_filtered_count,
        "device_explanation_dropped_count": device_explanation_dropped_count,
        "non_majaz_filtered_count": non_majaz_filtered_count,
        "reclassified_to_tasybih_count": reclassified_to_tasybih_count,
        "device_explanation_reclassified_count": device_explanation_reclassified_count,
        "deduped_phrase_count": deduped_phrase_count,
    }
    return majaz_by_page, profile, vllm_stats


# ---------------------------------------------------------------------------
# Corpus Loader, Chart Renderer & End-to-End Pipeline
# ---------------------------------------------------------------------------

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


def _extract_century(rec: Dict[str, Any], filename: str) -> Optional[int]:
    for key in ("century_h", "author_century_h", "century"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return (int(val) - 1) // 100 + 1
    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return (year_ah - 1) // 100 + 1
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


def load_balaghah_pages(input_dir: Path, max_pages: int = DEFAULT_MAX_PAGES) -> List[Dict[str, Any]]:
    """Load pages via shared corpus_loader with stratified sampling across all books."""
    limit = max(1, int(max_pages))
    records = load_corpus_records(input_dir, max_pages=None, min_chars=10)
    records = stratified_sample_pages(records, limit, group_key="book_id")
    pages: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        out = dict(rec)
        if not out.get("chapter"):
            out["chapter"] = f"{out.get('book_title') or 'unknown'} #{(idx - 1) // 10 + 1}"
        out["text"] = _strip_editorial_footnotes(normalize_shamela_poetry_spacing(str(out.get("text") or "")))[:2400]
        pages.append(out)
    return pages


def _resolve_group_key(page: Dict[str, Any], group_by: str) -> str:
    if group_by == "author":
        return str(page.get("author") or page.get("book_title") or "unknown")
    if group_by == "century":
        c = page.get("century_h")
        return f"{int(c)}H" if isinstance(c, int) and c > 0 else "unknown_century"
    if group_by == "book":
        return str(page.get("book_title") or "unknown")
    return str(page.get("chapter") or page.get("book_title") or "unknown")


def render_balaghah_preview_chart(
    profile_rows: List[Dict[str, Any]],
    output_dir: Path,
    cache_dir: Optional[Path] = None,
    enable_majaz_llm: bool = True,
) -> Path:
    """Render 2-panel chart: Badi' density heatmap per chapter/group + Matbu' vs Masnu' score bars."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        from matplotlib.font_manager import FontProperties  # type: ignore[import-not-found]
    except Exception:
        # Minimal 1x1 PNG fallback when matplotlib is absent in lightweight CI environments
        out_path = output_dir / "preview_chart.png"
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
            b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xe2&\x05\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return out_path

    # Ensure arabic-reshaper & python-bidi are available in Colab/Linux runtime before shaping labels
    is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists())
    ensure_arabic_shaping_libs(auto_install=is_colab)
    configure_arabic_matplotlib(cache_dir=cache_dir)
    arabic_font_path = find_arabic_font(cache_dir=cache_dir, allow_download=True)
    arabic_fp = FontProperties(fname=str(arabic_font_path)) if arabic_font_path is not None else None
    ytick_kw: Dict[str, Any] = {"fontproperties": arabic_fp} if arabic_fp is not None else {}

    top_rows = profile_rows[:18]
    labels = [ar(str(r["group_key"]), max_len=32) for r in top_rows]
    if enable_majaz_llm:
        metrics_cols = ["saj_density", "jinas_per_100w", "tibaq_per_100w", "majaz_per_100w"]
        col_titles = ["Saj'\nDensity", "Jinas\n/100w", "Tibaq\n/100w", "Majaz\n/100w"]
        bar_colors = ["#2563eb", "#0d9488", "#d97706", "#dc2626"]
        panel1_title = "Badi' & Majaz Density"
    else:
        metrics_cols = ["saj_density", "jinas_per_100w", "tibaq_per_100w"]
        col_titles = ["Saj'\nDensity", "Jinas\n/100w", "Tibaq\n/100w"]
        bar_colors = ["#2563eb", "#0d9488", "#d97706"]
        panel1_title = "Badi' Density"

    matrix = np.zeros((max(1, len(top_rows)), len(metrics_cols)), dtype=np.float32)
    for i, r in enumerate(top_rows):
        for j, k in enumerate(metrics_cols):
            matrix[i, j] = float(r.get(k) or 0.0)

    use_sharey = len(top_rows) >= 2
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.0, max(5.2, 0.5 * max(4, len(top_rows)) + 2.4)),
        dpi=200,
        sharey=use_sharey,
        constrained_layout=True,
    )
    col_titles_ar = [ar(t) for t in col_titles]
    if len(top_rows) == 1:
        # Single group -> absolute bar chart instead of normalized heatmap (avoids all-1.0 saturated red cells)
        vals = [float(matrix[0, j]) for j in range(len(metrics_cols))]
        bars = ax1.bar(range(len(col_titles_ar)), vals, color=bar_colors, alpha=0.88)
        ax1.set_xticks(range(len(col_titles_ar)))
        ax1.set_xticklabels(col_titles_ar, fontsize=10)
        ax1.set_ylim(0.0, max(1.0, max(vals, default=0.5) * 1.2))
        ax1.set_ylabel(ar("Absolute Metric Value"), fontsize=10)
        ax1.set_title(ar(f"{panel1_title}: {top_rows[0]['group_key']}", max_len=44), fontsize=11, fontweight="bold")
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(0.02, max(vals, default=1.0) * 0.02),
                ar(f"{val:.2f}"),
                ha="center",
                va="bottom",
                fontsize=10,
            )
    elif len(top_rows) >= 2:
        # Normalize each column to [0, 1] for heatmap visibility while annotating raw values
        col_max = np.maximum(matrix.max(axis=0, keepdims=True), 1e-6)
        norm_matrix = matrix / col_max
        im = ax1.imshow(norm_matrix, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax1.set_xticks(range(len(col_titles_ar)))
        ax1.set_xticklabels(col_titles_ar, fontsize=10)
        ax1.set_yticks(range(len(labels)))
        ax1.set_yticklabels(labels, fontsize=10, **ytick_kw)
        ax1.set_title(ar(f"{panel1_title} Heatmap"), fontsize=11, fontweight="bold")
        for i in range(len(top_rows)):
            for j in range(len(metrics_cols)):
                val = matrix[i, j]
                txt = ar(f"{val:.2f}")
                ax1.text(j, i, txt, ha="center", va="center", fontsize=10, color="#111111" if norm_matrix[i, j] < 0.65 else "#ffffff")
        fig.colorbar(im, ax=ax1, orientation="horizontal", fraction=0.05, pad=0.14, label=ar("Relative Intensity"))
    else:
        ax1.text(0.5, 0.5, ar("No groups"), ha="center", va="center", fontsize=10)
        ax1.set_title(ar("Badi' & Majaz Density"), fontsize=11, fontweight="bold")

    y_pos = np.arange(len(top_rows))
    matbu_vals = [float(r.get("matbu_score") or 0.0) for r in top_rows]
    masnu_vals = [float(r.get("masnu_score") or 0.0) for r in top_rows]
    ax2.barh(y_pos, matbu_vals, color="#2E7D32", alpha=0.85, label=ar("Matbu' (Natural)"))
    ax2.barh(y_pos, masnu_vals, left=matbu_vals, color="#C62828", alpha=0.85, label=ar("Masnu' (Ornate)"))
    ax2.set_yticks(y_pos)
    if use_sharey:
        ax2.tick_params(axis="y", labelleft=False)
    else:
        ax2.set_yticklabels(labels, fontsize=10, **ytick_kw)
    if len(top_rows) < 2:
        ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel(ar("Stylistic Proportion (0.0 - 1.0)"), fontsize=10)
    ax2.set_title(ar("Matbu' vs Masnu' Stylistic Index"), fontsize=11, fontweight="bold", pad=28)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        borderaxespad=0.3,
        fontsize=9.5,
    )

    return (
        save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            dpi=200,
            pad_inches=0.25,
            stage="lab_balaghah_rhetoric.savefig",
        )
        or save_preview_chart(fig, output_dir, filename="preview_chart.png", dpi=200, pad_inches=0.25)
    )


def _format_device_tag(device: str, subtype: str) -> str:
    dev = (device or "").strip()
    sub = (subtype or "").strip()
    return f"[{dev}/{sub}]" if sub else f"[{dev}]"


def _select_stratified_samples(
    examples: List[Dict[str, Any]],
    max_total: int = 12,
) -> List[Dict[str, Any]]:
    """Select balanced samples across all group_keys and rhetorical device categories."""
    if not examples or max_total <= 0:
        return []

    device_order = ("saj", "jinas", "tibaq", "muqabalah", "istiarah", "tasybih", "kinayah")

    def _quality_key(ex: Dict[str, Any]) -> Tuple[int, int, int]:
        expl = str(ex.get("explanation") or "")
        phrase = str(ex.get("phrase") or "")
        ctx_str = str(ex.get("context") or "").strip()
        clean_lang = 0 if (_has_language_leak(expl) or _has_language_leak(phrase)) else 1
        has_ctx = 1 if (ctx_str and ctx_str != "->") else 0
        has_expl = 1 if len(expl.strip()) >= 8 else 0
        return (clean_lang, has_ctx, has_expl)

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    groups_seen: List[str] = []
    devices_seen: List[str] = []
    for ex in examples:
        gk = str(ex.get("group_key") or "unknown")
        dev = str(ex.get("device") or "other")
        if gk not in groups_seen:
            groups_seen.append(gk)
        if dev not in devices_seen:
            devices_seen.append(dev)
        buckets[(gk, dev)].append(ex)

    for key in buckets:
        buckets[key].sort(key=_quality_key, reverse=True)

    ordered_devices = [d for d in device_order if d in devices_seen] + [d for d in devices_seen if d not in device_order]

    selected: List[Dict[str, Any]] = []
    selected_ids: set[int] = set()
    cursors: Dict[Tuple[str, str], int] = defaultdict(int)

    # Round-robin: iterate over devices, cycling through groups so every group & device is represented
    round_num = 0
    while len(selected) < max_total:
        added_this_round = False
        for dev in ordered_devices:
            if len(selected) >= max_total:
                break
            # Rotate group order per device/round for diversity
            rot = (round_num + ordered_devices.index(dev)) % max(1, len(groups_seen))
            rotated_groups = groups_seen[rot:] + groups_seen[:rot]
            for gk in rotated_groups:
                if len(selected) >= max_total:
                    break
                b_list = buckets.get((gk, dev))
                if not b_list:
                    continue
                c_idx = cursors[(gk, dev)]
                if c_idx < len(b_list):
                    cand = b_list[c_idx]
                    cursors[(gk, dev)] = c_idx + 1
                    if id(cand) not in selected_ids:
                        selected.append(cand)
                        selected_ids.add(id(cand))
                        added_this_round = True
        if not added_this_round:
            break
        round_num += 1

    return selected


def _write_rhetoric_parquet(rows: List[Dict[str, Any]], out_path: Path) -> bool:
    safe_rows = rows or [
        {
            "group_key": "",
            "pages_count": 0,
            "word_count": 0,
            "saj_density": 0.0,
            "jinas_tamm_count": 0,
            "jinas_naqis_count": 0,
            "jinas_per_100w": 0.0,
            "tibaq_count": 0,
            "muqabalah_count": 0,
            "tibaq_per_100w": 0.0,
            "istiarah_count": 0,
            "tasybih_count": 0,
            "kinayah_count": 0,
            "majaz_mursal_count": 0,
            "majaz_total": 0,
            "majaz_per_100w": 0.0,
            "masnu_score": 0.0,
            "matbu_score": 1.0,
            "style_label": "matbu",
        }
    ]
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(safe_rows).write_parquet(out_path)
        return True
    except Exception:
        pass
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        keys = list(safe_rows[0].keys())
        cols = {k: [r.get(k) for r in safe_rows] for k in keys}
        pq.write_table(pa.Table.from_pydict(cols), out_path)
        return True
    except Exception:
        out_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
        return False


def run(ctx: Any) -> None:
    raw_enable_majaz = ctx.params.get("enable_majaz_llm")
    requested_model_id = ctx.params.get("model_id")
    group_by = str(ctx.params.get("group_by") or DEFAULT_GROUP_BY).strip().lower()
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"group_by '{group_by}' tidak valid. Pilihan: {', '.join(VALID_GROUP_BY)}.")
    max_pages = int(ctx.params.get("max_pages") or DEFAULT_MAX_PAGES)
    min_saj_run = max(2, int(ctx.params.get("min_saj_run") or DEFAULT_MIN_SAJ_RUN))

    ctx.report_progress(5, "Memuat korpus Arab untuk Meja F (Balaghah, Badi' & Majaz)...")
    pages = load_balaghah_pages(ctx.input_dir, max_pages=max_pages)
    if not pages:
        raise ValueError(
            "Tidak ditemukan halaman/teks Arab yang valid di input_dir "
            f"(ekstensi didukung: {', '.join(CORPUS_EXTS)})."
        )

    vram_gb = detect_gpu_vram_gb()
    if raw_enable_majaz is None:
        enable_majaz_llm = vram_gb >= 20.0
    else:
        enable_majaz_llm = bool(raw_enable_majaz)

    ctx.report_progress(15, f"Lapis (a) Deterministik-fonologis: memindai {len(pages)} halaman (saj', jinas, tibaq/muqabalah)...")
    page_badi: Dict[str, Dict[str, Any]] = {}
    for p in pages:
        page_badi[p["page_id"]] = analyze_passage_badi(p["text"], min_saj_run=min_saj_run)

    majaz_by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    vllm_profile: Optional[Dict[str, Any]] = None
    vllm_stats: Dict[str, Any] = {
        "valid_json_count": 0,
        "invalid_json_count": 0,
        "failed_pages": [],
        "language_leak_filtered_count": 0,
        "phrase_mismatch_filtered_count": 0,
    }
    if enable_majaz_llm:
        ctx.report_progress(40, "Lapis (b) Neural Majaz: menjalankan vLLM di /tmp/venv_vllm untuk isti'arah, tasybih & kinayah...")
        majaz_by_page, vllm_profile, vllm_stats = _run_majaz_vllm_stage(
            ctx=ctx,
            pages=pages,
            requested_model_id=str(requested_model_id).strip() if requested_model_id else None,
            vram_gb=vram_gb,
        )
    else:
        ctx.report_progress(60, "Lapis (b) Neural Majaz dinonaktifkan; menyusun profil deterministik-fonologis...")

    # Aggregate per group_by & collect cited examples
    grouped_pages: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in pages:
        grouped_pages[_resolve_group_key(p, group_by)].append(p)

    profile_rows: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []

    for g_key in sorted(grouped_pages.keys()):
        g_pages = grouped_pages[g_key]
        total_words = 0
        total_clauses = 0
        rhymed_clauses = 0
        jinas_tamm = 0
        jinas_naqis = 0
        tibaq_cnt = 0
        muqabalah_cnt = 0
        majaz_counts: Counter[str] = Counter()

        for p in g_pages:
            pid = p["page_id"]
            b = page_badi[pid]
            total_words += b["word_count"]
            total_clauses += b["saj"]["total_clauses"]
            rhymed_clauses += b["saj"]["rhymed_clauses"]
            jinas_tamm += b["jinas"]["jinas_tamm_count"]
            jinas_naqis += b["jinas"]["jinas_naqis_count"]
            tibaq_cnt += b["tibaq"]["tibaq_count"]
            muqabalah_cnt += b["tibaq"]["muqabalah_count"]

            for ch in b["saj"]["chains"][:5]:
                examples.append(
                    {
                        "layer": "deterministic",
                        "device": "saj",
                        "subtype": f"rhyme_{ch['rhyme']}",
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": " / ".join(ch["end_words"]),
                        "context": ch.get("context") or (" ، ".join(ch["clauses"])[:220]),
                        "explanation": f"Rantai {ch['length']} fashilah berima akhir '{ch['rhyme']}'.",
                    }
                )
            for jh in (b["jinas"]["tamm_examples"] + b["jinas"]["naqis_examples"])[:6]:
                examples.append(
                    {
                        "layer": "deterministic",
                        "device": "jinas",
                        "subtype": jh["subtype"],
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": f"{jh['word_a']} / {jh['word_b']}",
                        "context": jh["context"],
                        "explanation": f"{jh['subtype']} (edit_distance={jh['edit_distance']}).",
                    }
                )
            for th in b["tibaq"]["tibaq_examples"][:6]:
                examples.append(
                    {
                        "layer": "deterministic",
                        "device": "tibaq",
                        "subtype": th["subtype"],
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": f"{th['word_a']} <-> {th['word_b']}",
                        "context": th["context"],
                        "explanation": f"Kontras sumbu semantik '{th['axis']}'.",
                    }
                )
            for mh in b["tibaq"]["muqabalah_examples"][:4]:
                examples.append(
                    {
                        "layer": "deterministic",
                        "device": "muqabalah",
                        "subtype": "muqabalah",
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": " ; ".join(f"{a}<->{b}" for a, b in mh["pairs"]),
                        "context": mh["context"],
                        "explanation": f"Muqabalah dengan {mh['pair_count']} pasangan kontras.",
                    }
                )
            for mj in majaz_by_page.get(pid, []):
                mtype = str(mj.get("majaz_type") or "istiarah").lower()
                majaz_counts[mtype] += 1
                examples.append(
                    {
                        "layer": "neural_vllm",
                        "device": mtype,
                        "subtype": str(mj.get("subtype") or "").strip(),
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": str(mj.get("phrase") or "").strip(),
                        "context": _build_majaz_context(mj, p["text"]),
                        "explanation": str(mj.get("explanation") or "").strip(),
                    }
                )

        saj_density = round(rhymed_clauses / max(1, total_clauses), 4)
        scale = 100.0 / max(1, total_words)
        jinas_per_100w = round((jinas_tamm + jinas_naqis) * scale, 4)
        tibaq_per_100w = round((tibaq_cnt + muqabalah_cnt) * scale, 4)
        majaz_total = sum(majaz_counts.values())
        majaz_per_100w = round(majaz_total * scale, 4)
        style = compute_matbu_masnu_scores(
            saj_density=saj_density,
            jinas_per_100w=jinas_per_100w,
            tibaq_per_100w=tibaq_per_100w,
            majaz_per_100w=majaz_per_100w,
        )

        profile_rows.append(
            {
                "group_key": g_key,
                "pages_count": len(g_pages),
                "word_count": total_words,
                "saj_density": saj_density,
                "jinas_tamm_count": jinas_tamm,
                "jinas_naqis_count": jinas_naqis,
                "jinas_per_100w": jinas_per_100w,
                "tibaq_count": tibaq_cnt,
                "muqabalah_count": muqabalah_cnt,
                "tibaq_per_100w": tibaq_per_100w,
                "istiarah_count": majaz_counts["istiarah"],
                "tasybih_count": majaz_counts["tasybih"],
                "kinayah_count": majaz_counts["kinayah"],
                "majaz_mursal_count": 0,
                "majaz_total": majaz_total,
                "majaz_per_100w": majaz_per_100w,
                "masnu_score": style["masnu_score"],
                "matbu_score": style["matbu_score"],
                "style_label": style["style_label"],
            }
        )

    # Final deduplication of rhetoric_examples.jsonl across devices/pages
    deduped_examples: List[Dict[str, Any]] = []
    seen_example_keys: set[Tuple[str, str, str, str]] = set()
    for ex in examples:
        ex_key = (
            str(ex.get("device") or ""),
            str(ex.get("subtype") or ""),
            str(ex.get("citation") or ""),
            normalize_arabic(str(ex.get("phrase") or "")),
        )
        if ex_key in seen_example_keys:
            continue
        seen_example_keys.add(ex_key)
        deduped_examples.append(ex)
    examples = deduped_examples

    ctx.report_progress(85, "Menulis rhetoric_profile.parquet, rhetoric_examples.jsonl, chart & report.pdf...")
    _write_rhetoric_parquet(profile_rows, ctx.output_dir / "rhetoric_profile.parquet")

    examples_path = ctx.output_dir / "rhetoric_examples.jsonl"
    with examples_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    render_balaghah_preview_chart(
        profile_rows,
        ctx.output_dir,
        cache_dir=ctx.cache_dir,
        enable_majaz_llm=enable_majaz_llm,
    )

    avg_saj = round(float(np.mean([r["saj_density"] for r in profile_rows])) if profile_rows else 0.0, 4)
    avg_masnu = round(float(np.mean([r["masnu_score"] for r in profile_rows])) if profile_rows else 0.0, 4)
    avg_matbu = round(1.0 - avg_masnu, 4)
    total_jinas = sum(r["jinas_tamm_count"] + r["jinas_naqis_count"] for r in profile_rows)
    total_tibaq = sum(r["tibaq_count"] for r in profile_rows)
    total_muqabalah = sum(r["muqabalah_count"] for r in profile_rows)
    total_majaz = sum(r["majaz_total"] for r in profile_rows)

    group_items = [
        f"{r['group_key']}: saj'={r['saj_density']:.2f}, jinas={r['jinas_tamm_count']+r['jinas_naqis_count']}, "
        f"tibaq={r['tibaq_count']}, majaz={r['majaz_total']}, gaya={r['style_label']} (matbu'={r['matbu_score']:.2f} vs masnu'={r['masnu_score']:.2f})"
        for r in profile_rows[:12]
    ]
    stratified_pdf_samples = _select_stratified_samples(examples, max_total=12)
    stratified_md_samples = _select_stratified_samples(examples, max_total=10)
    sample_pdf_items = [
        f"{_format_device_tag(ex['device'], ex.get('subtype', ''))} {ex['citation']}: {ex['phrase']} — {ex['explanation']}"
        for ex in stratified_pdf_samples
    ]
    sample_md_items = [
        f"{_format_device_tag(ex['device'], ex.get('subtype', ''))} {ex['citation']}: {ex['phrase']} — {ex['explanation']}"
        for ex in stratified_md_samples
    ]

    summary_lines = [
        f"Total Halaman: {len(pages)} | Grup ({group_by}): {len(profile_rows)}",
        f"Rata-rata Kepadatan Saj': {avg_saj:.3f} | Jinas: {total_jinas} | Tibaq: {total_tibaq} | Muqabalah: {total_muqabalah}",
        f"Lapis Neural Majaz: {'Aktif (' + str((vllm_profile or {}).get('model_id', '')) + ')' if enable_majaz_llm else 'Nonaktif (Deterministik saja)'} | Total Majaz: {total_majaz}",
        f"Rata-rata Gaya: Matbu'={avg_matbu:.2f} vs Masnu'={avg_masnu:.2f}",
    ]
    if enable_majaz_llm and vllm_stats["invalid_json_count"] > 0:
        failed_preview = ", ".join(vllm_stats["failed_pages"][:10])
        suffix = f" (+{len(vllm_stats['failed_pages']) - 10} lainnya)" if len(vllm_stats["failed_pages"]) > 10 else ""
        summary_lines.append(
            f"Peringatan Parsing JSON vLLM: {vllm_stats['invalid_json_count']} halaman gagal parse ({failed_preview}{suffix})."
        )

    sections = [
        ("Ringkasan Laboratorium Balaghah (Meja F)", "\n".join(summary_lines)),
        ("Profil Badi' per Grup", "\n".join([f"- {it}" for it in group_items] or ["- Tidak ada grup."])),
        ("Sampel Temuan Balaghah", "\n".join([f"- {it}" for it in sample_pdf_items] or ["- Tidak ada contoh."])),
    ]

    render_report_pdf(
        output_dir=ctx.output_dir,
        title="Meja F — Laboratorium Balaghah, Badi' & Deteksi Majaz",
        sections=sections,
        image_paths=[ctx.output_dir / "preview_chart.png"],
        image_captions={
            "preview_chart.png": "Gambar 1. Peta Kepadatan Badi' & Indeks Gaya Matbu' vs Masnu'",
        },
        rtl=True,
        cache_dir=ctx.cache_dir,
    )

    notes_list = [
        "rhetoric_profile.parquet — profil badi' & skor matbu'/masnu' per grup",
        "rhetoric_examples.jsonl — daftar kutipan saj', jinas, tibaq, muqabalah & majaz",
        "preview_chart.png — heatmap kepadatan badi' & perbandingan matbu' vs masnu'",
        "report.pdf — laporan visual",
    ]
    if enable_majaz_llm and vllm_stats["invalid_json_count"] > 0:
        failed_preview = ", ".join(vllm_stats["failed_pages"][:15])
        notes_list.append(
            f"PERINGATAN: {vllm_stats['invalid_json_count']} halaman gagal parsing JSON vLLM setelah retry: {failed_preview}"
        )

    write_summary_markdown(
        output_dir=ctx.output_dir,
        title="Meja F — Laboratorium Balaghah, Badi' & Deteksi Majaz",
        metadata={
            "total_pages": len(pages),
            "group_by": group_by,
            "groups_count": len(profile_rows),
            "avg_saj_density": avg_saj,
            "total_jinas": total_jinas,
            "total_tibaq": total_tibaq,
            "total_muqabalah": total_muqabalah,
            "enable_majaz_llm": enable_majaz_llm,
            "majaz_model_id": str((vllm_profile or {}).get("model_id", "")),
            "total_majaz": total_majaz,
            "vllm_valid_json_pages": vllm_stats["valid_json_count"],
            "vllm_invalid_json_pages": vllm_stats["invalid_json_count"],
            "vllm_raw_items_count": vllm_stats.get("raw_items_count", 0),
            "vllm_kept_items_count": vllm_stats.get("kept_items_count", 0),
            "vllm_total_dropped_count": vllm_stats.get("total_dropped_count", 0),
            "vllm_language_leak_filtered": vllm_stats["language_leak_filtered_count"],
            "vllm_phrase_mismatch_filtered": vllm_stats["phrase_mismatch_filtered_count"],
            "vllm_persian_or_short_filtered": vllm_stats.get("persian_or_short_filtered_count", 0),
            "vllm_device_explanation_dropped": vllm_stats.get("device_explanation_dropped_count", 0),
            "vllm_non_majaz_filtered": vllm_stats.get("non_majaz_filtered_count", 0),
            "vllm_deduped_phrase_filtered": vllm_stats.get("deduped_phrase_count", 0),
            "avg_matbu_score": avg_matbu,
            "avg_masnu_score": avg_masnu,
        },
        highlights=(group_items or ["Tidak ada data."]) + (sample_md_items or []),
        notes=notes_list,
    )
    ctx.report_progress(100, f"Meja F selesai: {len(examples)} temuan balaghah dari {len(pages)} halaman.")
