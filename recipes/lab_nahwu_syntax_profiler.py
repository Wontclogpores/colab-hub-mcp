"""Zone 3 Recipe (Turats — Meja G): Arabic Nahwu Syntax Profiler & Construction Extractor via Stanza Arabic UD (PADT)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arabic_text import strip_tashkil
from corpus_loader import load_corpus_records
try:
    from corpus_utils import clean_shamela_text, strip_muhaqqiq_footnotes
except ImportError:
    from runner.corpus_utils import clean_shamela_text, strip_muhaqqiq_footnotes
try:
    from plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
except ImportError:
    from runner.plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
from reporting import (
    render_report_pdf,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_nahwu_syntax_profiler",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_GROUP_BY = ("book", "author", "century")
VALID_CONSTRUCTIONS = ("syart", "hal", "istithna", "taqdim")
DEFAULT_GROUP_BY = "book"
DEFAULT_MAX_SENTENCES_PER_BOOK = 3000
TRACKED_UD_RELS = ("nsubj", "obj", "obl", "advcl", "acl")
CORPUS_EXTS = (".jsonl", ".txt", ".md", ".markdown", ".ara1")

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\؟\?\؛])\s+")
_POETRY_HEMISTICH_SPLIT_RE = re.compile(r"\s*(?:\.{3,}|\*{3,}|={3,}|//)\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[،,:])\s+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Classical Arabic grammatical particle lexicons (normalized)
_SYART_PARTICLES_UNAMBIGUOUS = frozenset({
    "اذا", "لو", "لولا", "لوما", "متي", "حيثما", "كيفما", "ايان", "اما",
})
_SYART_PARTICLES = _SYART_PARTICLES_UNAMBIGUOUS | frozenset({"ان"})
_ISM_SYART_WORDS = frozenset({"من", "ما", "مهما", "اينما"})
_MAWSHUL_PRECEDING_NOUNS = frozenset({
    "كل", "بعض", "غير", "اول", "اخر", "اكثر", "احد", "مثل", "خير", "شر",
    "عند", "بين", "نحو", "دون", "سوي", "فيما", "كما", "مما", "عما", "بما",
})
_ISTITHNA_PARTICLES = frozenset({"الا", "غير", "سوي", "سوى", "خلا", "عدا", "حاشا"})
_ISTITHNA_NON_EXCEPTION_RAW = frozenset({"ألا", "ألّا", "ألاّ", "لئلا", "كيلا", "هلا", "أولا", "لولا"})
_ISTITHNA_JAWAB_FA_TOKENS = frozenset({
    "ف", "فلا", "فان", "فانه", "فانها", "فقد", "فهو", "فهي", "فهم",
    "فليس", "فلم", "فلن", "فما", "فكان", "فيكون", "فيجب", "فيلزم",
})
_ISTITHNA_GHAIR_NON_EXCEPTION_NEXT = frozenset({
    "مرة", "مرات", "قليل", "قليلة", "بعيد", "بعيدة", "كثير", "كثيرة",
    "يسير", "يسيرة", "قريب", "قريبة", "واحد", "واحدة", "موضع", "مكان",
    "وجه", "جهة", "شك", "ريب", "خلاف", "نزاع", "خاف", "خفي",
    "صحيح", "جائز", "ممكن", "معلوم", "معروف", "مقصود", "مراد", "معتبر", "لازم", "موجود",
    "شيء", "الشيء", "شي", "الشي",
})
_ISTITHNA_SAWA_VERB_RAW = frozenset({"وسوى", "فسوى", "وسوي", "فسوي"})
_ISTITHNA_SAWA_VERB_NEXT = frozenset({
    "بين", "بينهم", "بينهما", "بيننا", "بينكم", "في", "فيها", "فيه", "فيهم",
    "علي", "من", "الي", "له", "لها", "لهم", "به", "بها",
})
_HAL_SYARAH_OPENER_VERBS = frozenset({
    "يقول", "تقول", "اقول", "نقول", "قال", "قالت", "افاد", "يفيد",
    "اراد", "يريد", "تريد", "نريد", "يعني", "عني", "تعني",
    "اجمع", "اجمعوا", "اطلب", "طلب", "يطلب", "نطلب",
})
_HAL_QAWL_HEAD_VERBS = frozenset({
    "قال", "يقول", "قالت", "تقول", "اقول", "نقول",
    "روي", "يروي", "روت", "اخبر", "يخبر", "اخبرت", "ذكر", "يذكر", "ذكرت",
})
_HAL_MARKERS = frozenset({"و", "قد", "وقد", "بينما", "اذ", "اذما"})
_HAL_NAQISAH_MUQARABAH_SHURU = frozenset({
    # كان وأخواتها (21 lemmas + inflections + masdar كون)
    "كان", "يكون", "تكون", "اكون", "نكون", "كن", "كنت", "كنا", "كانت", "كانوا", "كنتم", "كنتن",
    "يكن", "تكن", "اكن", "نكن", "كون", "كونه", "كونها", "كونهم", "كوني", "كوننا", "كونك", "كونكم", "كونهما",
    "الكون", "لكون", "لكونه", "لكونها", "بكون", "بكونه", "كائن",
    "اصبح", "يصبح", "تصبح", "نصبح", "اصبحت", "اصبحوا", "اصباح", "اصباحه", "اصباحها", "الاصباح",
    "اضحي", "يضحي", "تضحي", "اضحت",
    "ظل", "يظل", "تظل", "نظل", "ظلت", "ظلوا", "ظللت",
    "امسي", "يمسي", "تمسي", "امست", "امساء", "الامساء",
    "بات", "يبيت", "تبيت", "باتت", "بت",
    "صار", "يصير", "تصير", "نصير", "صارت", "صاروا", "صرت", "صيرورة", "صيرورته", "صيرورتها", "صيرورتهم", "الصيرورة",
    "ليس", "ليست", "ليسوا", "لست", "لسنا", "لستم",
    "زال", "يزال", "تزال", "ازال", "نزال", "زالت", "مازال", "لازال",
    "برح", "يبرح", "تبرح", "ابرح", "نبرح", "برحت",
    "فتئ", "فتي", "يفتا", "تفتا", "فتئت",
    "انفك", "ينفك", "تنفك", "انفكت",
    "دام", "يدوم", "تدوم", "دامت", "دمت", "مادام",
    # أفعال المقاربة والرجاء
    "كاد", "يكاد", "تكاد", "اكاد", "نكاد", "كدت", "كادت", "كادوا", "كد", "يكد", "تكد", "اكد", "نكد",
    "اوشك", "يوشك", "توشك", "اوشكت",
    "عسي", "عسيت",
    # أفعال الشروع
    "بدا", "يبدا", "تبدا", "ابدا", "نبدا", "بدات", "بداوا", "ابتدا", "يبتدا",
    "شرع", "يشرع", "تشرع", "شرعت", "شرعوا",
    "اخذ", "ياخذ", "تاخذ", "اخذت", "اخذوا",
    "جعل", "يجعل", "تجعل", "جعلت", "جعلوا",
    "طفق", "يطفق", "تطفق", "طفقت", "طفقوا",
    "انشا", "ينشئ",
})
_HAL_ZALA_JUSSIVE_FORMS = frozenset({"ازل", "يزل", "تزل", "نزل"})
_HAL_ZALA_LEMMAS = frozenset({"زال", "يزال", "مازال", "لازال"})
_HAL_NEG_PARTICLES = frozenset({"لم", "لا", "ما", "لن"})
_HAL_QULUB_TAHWIL_VERBS = frozenset({
    "ظن", "يظن", "تظن", "اظن", "نظن", "ظنت", "ظننت",
    "حسب", "يحسب", "تحسب", "احسب", "نحسب", "حسبت",
    "خال", "يخال", "تخال", "اخال", "نخال", "خالت", "خلت",
    "زعم", "يزعم", "تزعم", "ازعم", "نزعم", "زعمت",
    "راي", "يري", "تري", "اري", "نري", "يرا", "ترا", "رايت", "رات",
    "علم", "يعلم", "تعلم", "اعلم", "نعلم", "علمت",
    "وجد", "يجد", "تجد", "اجد", "نجد", "وجدت",
    "الفي", "يلفي", "تلفي", "الفيت",
    "دري", "يدري", "تدري", "ادري", "ندري", "دريت",
    "جعل", "يجعل", "تجعل", "اجعل", "نجعل", "جعلت",
    "صير", "يصير", "تصير", "اصير", "نصير", "صيرت",
    "اتخذ", "يتخذ", "تتخذ", "اتخذت",
    "ترك", "يترك", "تترك", "اترك", "نترك", "تركت",
    "رتب", "يرتب", "ترتب", "رتبت",
    "عد", "يعد", "تعد", "اعد", "نعد", "عدت",
    "سمي", "يسمي", "تسمي", "اسمي", "نسمي", "سميت",
    "زال", "يزال", "تزال", "ازال", "نزال", "زالت", "زلت", "زلنا", "زلتم", "زلن", "مازال", "لازال",
})
_HAL_EXCLUDED_HEAD_VERBS = _HAL_NAQISAH_MUQARABAH_SHURU | _HAL_QULUB_TAHWIL_VERBS | frozenset({
    "قام", "يقوم",
    "قال", "يقول",
})
_HAL_PARTICIPLE_MUSYTAQ_RE = re.compile(
    r"^(?:[\u0621-\u064A]ا[\u0621-\u064A]{2,3}|م[\u0621-\u064A]{2}و[\u0621-\u064A]|م(?:ست|نت|ت)?[\u0621-\u064A]{3,5})(?:ة|ا|ين|ون)?$"
)


def _strip_verb_enclitic_norm(tok_norm: str) -> str:
    """Strip common pronominal enclitics from a normalized verb surface form (e.g. يراه -> يرا)."""
    for suf in ("هما", "كما", "هم", "هن", "كم", "كن", "ها", "نا", "ني", "ه", "ك"):
        if tok_norm.endswith(suf) and len(tok_norm) - len(suf) >= 2:
            return tok_norm[: -len(suf)]
    return tok_norm


def _is_musytaq_mansub_noun(raw_text: str, clean_text: str, feats: str) -> bool:
    """True when a NOUN xcomp candidate is an overt participle (musytaq) marked accusative/tanwin."""
    if "VerbForm=Part" in feats:
        return True
    has_mansub = ("\u064b" in raw_text) or ("Case=Acc" in feats)
    if not has_mansub:
        return False
    norm_clean = normalize_arabic_token(clean_text)
    return bool(_HAL_PARTICIPLE_MUSYTAQ_RE.match(norm_clean))
_HAL_HARF_JAR = frozenset({"في", "من", "الي", "علي", "ب", "ل", "عن", "ك"})
_HAL_SHILAH_MARKERS = frozenset({
    "فيما", "كما", "مما", "عما", "بما",
    "الذي", "التي", "الذين", "اللذان", "اللتان", "اللذين", "اللتين", "اللاتي", "اللواتي", "اللائي",
})
_TAQDIM_EXCLUDED_HEAD_VERBS = frozenset({
    "ليس", "ليست", "ليسوا", "لست", "لسنا",
    "يقول", "تقول", "اقول", "نقول", "افاد", "يفيد",
})
_TAQDIM_EXCLUDED_DEPENDENTS = frozenset({
    "الذي", "التي", "الذين", "اللذين", "اللتين", "اللاتي", "اللواتي", "من", "ما", "ماذا", "اين", "متي", "كيف",
})
_TAQDIM_CLAUSE_BREAK_PUNCT = frozenset({":", "؛", ".", "،", ",", ";", "!", "؟", "?"})
_TAQDIM_PROPER_NAME_VERB_AMBIGUOUS = frozenset({
    "حكمت", "عصمت", "رافت", "رفعت", "مدحت", "بهجت", "طلعت", "ثروت", "شوكت",
    "جودت", "فكرت", "نشات", "عزت", "صفوت", "نعمت", "حشمت", "فرحت",
    "احمد", "يزيد", "يحيي", "تغلب", "يشكر",
})
_TAQDIM_PERSON_CONTEXT_TOKENS = frozenset({
    "شيخ", "الشيخ", "امام", "الامام", "علامة", "العلامة", "حافظ", "الحافظ",
    "استاذ", "الاستاذ", "سيد", "السيد", "سلطان", "السلطان", "امير", "الامير",
    "قاضي", "القاضي", "مفتي", "المفتي", "دكتور", "الدكتور", "عارف", "العارف",
    "ابو", "ابي", "ابا", "ابن", "بن", "بنت", "ال", "افندي", "باشا", "بك",
    "محمد", "احمد", "علي", "عمر", "عثمان", "حسن", "حسين", "ابراهيم", "مصطفي", "عبد",
})
_TAQDIM_TITLE_OR_RUBRIC_PHRASES = frozenset({
    "شيخ الاسلام", "حجة الاسلام", "امير المؤمنين", "امام الحرمين", "سلطان العلماء",
    "في الاصطلاح", "في اللغة", "في الشرع", "في العرف", "في الاصل", "في المطبوع",
    "في الهامش", "في النسخة", "في المقدمة", "في ترجمته", "في باب", "في فصل",
    "في مسالة", "في بيان", "في ذكر", "في تعريف", "في معني",
})
_TAQDIM_CONDITIONAL_PARTICLES = _SYART_PARTICLES_UNAMBIGUOUS | frozenset({"كلما", "لما", "مهما", "اينما"})
_OPENING_PARTICLE_UPOS = frozenset({"CCONJ", "SCONJ", "PART", "INTJ"})
_OPENING_PARTICLE_TOKENS = frozenset({"و", "ف", "ثم", "قد", "وقد", "فقد", "لقد", "بل", "لكن", "ولكن", "اما", "واما", "فاما", "انما", "الا", "لا", "ما", "لم", "لن"})

_SYART_EXCLUDED_INNA_RE = re.compile(r"^(?:[وفل])?[إا]ن(?:ما|ه|ها|هم|هن|هما|ك|كم|كن|كما|ي|ني|نا)$")
_ENCLITIC_PRONS = frozenset({"ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "ني", "نا"})
_ISTITHNA_GHAIR_ENCLITIC_RE = re.compile(r"^(?:[وفبل])?غير(?:ه|ها|هم|هن|هما|ك|كم|كن|كما|ي|نا)$")
_ISTITHNA_GHAIR_VERB_RE = re.compile(r"^(?:[وفس])?(?:[يتنأا]غير|غير(?:ت|تا|تم|تن|نا|وا))$")
_ISTITHNA_GHAIR_DEMO_NEXT = frozenset({"ذلك", "هذا", "هذه", "تلك", "ذاك", "اولئك"})
_HAL_KANA_SISTERS = _HAL_NAQISAH_MUQARABAH_SHURU
_HAL_NAQISAH_MASHDAR_BASES = frozenset({"كون", "صيرور", "صيرورة", "اصباح", "امساء", "بيات", "مبيت"})
_HAL_INNA_PARTICLES = frozenset({
    "ان", "لان", "بان", "كان", "لكن", "ليت", "لعل",
    "انه", "انها", "انهم", "انك", "اني", "انني",
    "لانه", "لانها", "لانهم", "بانه", "بانها", "كانه", "كانها", "لكنه", "لكنها",
})
_HAL_INNA_RAW_RE = re.compile(r"^(?:[وفبل])?[إأا]ن(?:ه|ها|هم|هن|هما|ك|كم|كن|كما|ي|ني|نا)?$")
_HAL_ZARF_MUDHAF_MARKERS = frozenset({"حيث", "بحيث", "وحيث", "فحيث", "اذ", "واذ", "فاذ", "حين", "حينما", "عندما"})
_HAL_QUOTE_CHARS = frozenset({'"', "'", "«", "»", "“", "”", "‘", "’"})
_ISM_SYART_INTRO_TOKENS = frozenset({"قال", "روي", "نحو", "مثل", "ان", "فان", "الا", "حديث", "قوله", "تعالي"})
# Tokens that make a following من/ما an ism mawshul / coordinated relative, never an ism syart
_ISM_SYART_BLOCKING_PREV = frozenset({"اما", "واما", "فاما", "او", "ام", "اوما", "بل", "لكن", "ولكن"})
_SYART_JAWAB_FA_RE = re.compile(r"^(?:ف|فهو|فهي|فهم|فقد|فلا|فلن|فلم|فان|فإن|فله|فلها|فلهم|فعليه|فعليها|فما|فليس|فانه|فإنه)$")
_SYART_SUBORDINATE_PREV = frozenset({"ان", "الذي", "التي", "الذين", "كي", "حتي", "لان", "ل", "لكي", "لئلا"})
_HAL_CONTROL_VERBS = frozenset({
    "اراد", "يريد", "استطاع", "يستطيع", "احب", "يحب", "امر", "يامر", "طلب", "يطلب",
    "سال", "يسال", "حاول", "يحاول", "يمكن", "ينبغي", "يجب", "ود", "يود", "وسع", "اطاق", "يطيق",
})
# Nouns whose initial lam is part of the stem (لحاظ، لسان ...) and must never be split into jar ل + stem
_LAM_INITIAL_STEMS = frozenset({
    "لحاظ", "لسان", "لفظ", "لغة", "لقاء", "لباس", "ليل", "لون", "لحم", "لحن", "لطف", "لعب", "لغز",
    "لقب", "لمح", "لهب", "لوح", "لوم", "لين", "لذة", "لواء", "لحظ", "لحظة", "لبن", "لجنة", "لقاح", "لحية", "لهجة",
})
_LAM_FRAGMENTS = frozenset(s[1:] for s in _LAM_INITIAL_STEMS)
_INNA_SISTERS_TAQDIM = _HAL_INNA_PARTICLES - frozenset({"كان", "لكن", "لكنه", "لكنها"})
_ISTITHNA_GHAIR_NEGATED_SIFAH = frozenset({
    "مطابق", "مطابقه", "موافق", "موافقه", "مخالف", "مخالفه", "متفق", "منتظم", "منتظمه", "مقبول", "مقبوله",
    "مناسب", "مناسبه", "واضح", "واضحه", "ثابت", "ثابته", "ظاهر", "ظاهره", "مباشر", "مباشره", "معروف",
    "مشروع", "مشروعه", "مستقيم", "مستقيمه", "مضبوط", "مضبوطه", "صالح", "صالحه", "كاف", "كافيه", "دقيق", "دقيقه",
})
_ISTITHNA_GHAIR_PARTICIPLE_RE = re.compile(r"^م[\u0621-\u064A]{3,6}$")
_ISTITHNA_TANZIH_NEXT = frozenset({"كلا", "وكلا", "لله", "الله"})
_ISTITHNA_KHALA_LAZIM_NEXT = frozenset({"من", "عن", "الي", "ب", "في", "علي"})
_SAFE_CUT_TRAILING = frozenset({
    "ان", "اذا", "من", "ما", "الا", "غير", "في", "علي", "عن", "الي", "ب", "ل", "و", "ف", "لو", "لم", "لا", "قد", "حتي", "كان",
})
_MAN_SYART_FIIL_VERBAL_FORMS = frozenset({
    "كفي", "وقي", "رزق", "هدي", "اعطي", "سئل", "دعي", "نودي", "قتل", "ظلم", "اصيب", "ابتلي", "حرم",
    "عرف", "جهل", "شاء", "اراد", "احب", "ابغض", "صبر", "شكر", "تاب", "امن", "كفر", "ظن",
    "علم", "عمل", "فعل", "قال", "سمع", "راي", "نظر", "طلب", "اخذ", "ترك", "دخل", "خرج", "مات", "عاش",
})
_MAN_SYART_JAWAB_VERBAL_FORMS = frozenset({
    "انس", "استوحش", "دخل", "خرج", "نجا", "هلك", "فاز", "خسر", "افلح", "خاب",
    "سعد", "شقي", "عز", "ذل", "غلب", "قهر", "سلم", "ندم", "فرح", "حزن", "عظم", "هان",
    "نال", "ظفر", "استراح", "تعب",
})
_OBL_JAR_PREPOSITIONS = frozenset({"ب", "ل", "في", "علي", "عن", "الي", "من", "مع", "عند", "بعد", "قبل"})
_OBL_MANSUB_ZARF_WORDS = frozenset({
    "يوما", "ليلا", "نهارا", "صباحا", "مساء", "ابدا", "دائما", "حينا", "وقتا", "زمانا", "ساعة",
    "غدا", "امس", "اليوم", "الان", "هنا", "هناك", "ثم", "امام", "خلف", "فوق", "تحت",
    "يمينا", "شمالا", "شرقا", "غربا",
})
_OBL_SYART_PRECEDING = frozenset({"من", "اذا", "لو", "متي"})
_HAL_EULOGY_VERBS = frozenset({"تعالي", "عز", "جل", "تبارك", "تقدس"})
_HAL_TALIL_MARKS = frozenset({"ل", "لان", "لانه", "لانها", "لانهم", "لكي", "كي", "لئلا", "حتي"})
_HAL_DISCOURSE_ENUMERATORS = frozenset({
    "اولا", "ثانيا", "ثالثا", "رابعا", "خامسا", "سادسا", "سابعا", "ثامنا", "تاسعا", "عاشرا", "اخيرا",
})
_HAL_INTERROGATIVE_KAYFA = frozenset({"كيف", "فكيف", "وكيف"})
_HAL_AMMA_MARKERS = frozenset({"اما", "واما", "فاما"})
_HAL_PROPER_NAME_FRAGMENTS = frozenset({
    "يبوي", "سيبويه", "نفطويه", "عمرويه", "خالويه", "راهويه", "مسكويه",
})
_HAL_DISTANT_NAQIS_VERBS = frozenset({
    "كان", "يكون", "تكون", "اكون", "نكون", "كن", "كنت", "كانت", "كانوا", "يكن", "تكن",
    "اصبح", "يصبح", "تصبح", "اصبحت", "اصبحوا",
    "صار", "يصير", "تصير", "صارت", "صاروا",
    "ظل", "يظل", "تظل", "ظلت", "ظلوا",
    "بات", "يبيت", "تبيت", "باتت",
    "امسي", "يمسي", "تمسي", "امست",
    "اضحي", "يضحي", "تضحي", "اضحت",
    "ليس", "ليست", "ليسوا", "لست", "لسنا",
    "زال", "يزال", "تزال", "مازال", "لازال",
})
_TAQDIM_TRANSITION_STOPLIST = frozenset({
    "بهذا", "وبهذا", "فبهذا", "لهذا", "ولهذا", "فلهذا", "علي هذا", "وعلي هذا", "فعلي هذا",
    "بعد", "وبعد", "فبعد", "من ثم", "ومن ثم", "فمن ثم", "لذلك", "ولذلك", "فلذلك",
    "كذلك", "وكذلك", "هكذا", "وهكذا", "من هنا", "ومن هنا", "في هذا", "وفي هذا",
})


def normalize_arabic_token(text: str) -> str:
    s = _HARAKAT_TATWIL_RE.sub("", text or "")
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي")
    return s.strip()


def resolve_vram_batch_size(requested: Optional[int], vram_gb: Optional[float] = None) -> int:
    """Resolve VRAM-aware sentence batch size for Stanza UD dependency parsing."""
    if requested is not None and requested > 0:
        return max(1, min(512, int(requested)))

    detected_gb = vram_gb
    if detected_gb is None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                detected_gb = float(props.total_memory) / (1024.0 ** 3)
            else:
                detected_gb = 0.0
        except Exception:
            detected_gb = 0.0

    if detected_gb >= 32.0:
        return 256
    if detected_gb >= 20.0:
        return 128
    if detected_gb >= 12.0:
        return 64
    if detected_gb >= 6.0:
        return 32
    return 16


def extract_hijri_century(record: Dict[str, Any], filename: str) -> Optional[int]:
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


def format_cited_construction_pdf_lines(c: Dict[str, Any]) -> List[str]:
    """Format a cited Nahwu construction as 2 BiDi-safe lines: LTR metadata header + pure RTL Arabic quote."""
    ctype = str(c.get("construction_type") or "")
    subtype = str(c.get("subtype") or "")
    trigger = re.sub(r"\s+", " ", str(c.get("trigger") or "")).strip()
    if "->" in trigger:
        left, right = trigger.split("->", 1)
        trigger = f"dep: {left.strip()} -> head: {right.strip()}"
    book_title = re.sub(r"\s+", " ", str(c.get("book_title") or c.get("group_key") or "كتاب")).strip()
    citation = str(c.get("citation") or "")
    vol_val = c.get("volume")
    page_val = c.get("page")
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
    header = f"- [{ctype}/{subtype}] ({trigger}) | {book_title} (j. {vol or '-'} / p. {page or '-'})"
    clean_sent = _truncate_word_boundary(str(c.get("sentence") or ""), 220)
    return [header, clean_sent] if clean_sent else [header]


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


def _safe_cut_index(cur: str, limit: int = 240, min_cut: int = 60) -> int:
    """Choose a whitespace boundary near `limit` so words and 1-word triggers are never severed."""
    cut = cur.rfind(" ", 0, limit)
    if cut < min_cut:
        nxt = cur.find(" ", limit)
        cut = nxt if nxt != -1 else len(cur)
    # Do not strand a trigger particle (إن / إذا / من / ما / إلا / غير ...) at the end of a chunk
    guard = 0
    while 0 < cut < len(cur) and guard < 3:
        last_word = cur[:cut].rsplit(" ", 1)[-1]
        if normalize_arabic_token(last_word) not in _SAFE_CUT_TRAILING:
            break
        prev_space = cur.rfind(" ", 0, cut)
        if prev_space < min_cut:
            break
        cut = prev_space
        guard += 1
    return cut


def split_arabic_sentences(text: str, max_clause_chars: int = 160) -> List[str]:
    """Split a passage into clean Arabic sentences/clauses balanced across books for UD parsing."""
    cleaned = strip_muhaqqiq_footnotes(clean_shamela_text(text or ""))
    if not cleaned:
        return []
    raw_parts: List[str] = []
    for line in cleaned.splitlines():
        ln = line.strip()
        if not ln:
            continue
        for hemi in _POETRY_HEMISTICH_SPLIT_RE.split(ln):
            hemi = hemi.strip()
            if not hemi:
                continue
            raw_parts.extend(_SENT_SPLIT_RE.split(hemi))
    out: List[str] = []
    for part in raw_parts:
        s = re.sub(r"^\s*[»«]?\s*[0-9\u0660-\u0669\u06F0-\u06F9]{1,3}\s*[-\u2013\u2014]\s*", "", part)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) < 6 or re.match(r"^\[[^\]]+\]$", s):
            continue
        # Harmonize long classical prose stretches by splitting on Arabic comma/colon when > max_clause_chars
        sub_clauses = _CLAUSE_SPLIT_RE.split(s) if len(s) > max_clause_chars else [s]
        buf = ""
        merged_clauses: List[str] = []
        for cl in sub_clauses:
            cl = cl.strip()
            if not cl:
                continue
            if buf and len(buf) + 1 + len(cl) <= max_clause_chars:
                buf = f"{buf} {cl}"
            else:
                if buf:
                    merged_clauses.append(buf)
                buf = cl
        if buf:
            merged_clauses.append(buf)

        for clause in merged_clauses:
            cur = clause
            while len(cur) > 260:
                cut = _safe_cut_index(cur)
                out.append(cur[:cut].strip())
                cur = cur[cut:].strip()
            if len(cur) >= 6:
                out.append(cur)
    return out


def load_corpus_sentences(
    input_dir: Path,
    max_sentences_per_book: int = DEFAULT_MAX_SENTENCES_PER_BOOK,
    *,
    skip_frontmatter: bool = True,
) -> List[Dict[str, Any]]:
    """Load corpus sentences via shared runner/corpus_loader.py with strict format precedence."""
    records = load_corpus_records(input_dir, min_chars=6, skip_frontmatter=skip_frontmatter)
    sentences: List[Dict[str, Any]] = []
    per_book_count: Counter[str] = Counter()
    seen_sent_keys: set[Tuple[str, str]] = set()

    for rec in records:
        book_id = str(rec["book_id"])
        if per_book_count[book_id] >= max_sentences_per_book:
            continue
        book_title = str(rec["book_title"])
        author = str(rec["author"] or "unknown_author")
        cent = rec["century_h"]
        citation = str(rec["citation"] or f"[{book_title}، #{rec['page'] or 1}]")
        for s_text in split_arabic_sentences(strip_muhaqqiq_footnotes(clean_shamela_text(str(rec["text"])))):
            if per_book_count[book_id] >= max_sentences_per_book:
                break
            dedup_norm = re.sub(r"\s+", " ", strip_tashkil(s_text)).strip()
            s_key = (book_id, dedup_norm)
            if s_key in seen_sent_keys:
                continue
            seen_sent_keys.add(s_key)
            per_book_count[book_id] += 1
            sentences.append(
                {
                    "page_id": rec["page_id"],
                    "book_id": book_id,
                    "book_title": book_title,
                    "author": author,
                    "death_ah": rec.get("death_ah"),
                    "century_h": cent,
                    "volume": rec.get("volume"),
                    "page": rec.get("page"),
                    "citation": citation,
                    "text": s_text,
                }
            )
    return sentences


def resolve_group_key(sent: Dict[str, Any], group_by: str) -> str:
    if group_by == "author":
        return str(sent.get("author") or "unknown_author").strip() or "unknown_author"
    if group_by == "century":
        ch = sent.get("century_h")
        return f"{int(ch)}H" if isinstance(ch, (int, float)) and ch > 0 else "unknown_century"
    return str(sent.get("book_title") or sent.get("book_id") or "unknown_book").strip() or "unknown_book"


def _base_deprel(deprel: str) -> str:
    return (deprel or "").split(":", 1)[0].lower()


def classify_jumlah_type(words: Sequence[Dict[str, Any]]) -> str:
    """Classify an Arabic UD sentence tree into 'filiyyah' (verbal), 'ismiyyah' (nominal), or 'other'.

    Heuristic aligned with Classical Arabic Nahwu on UD PADT trees:
    - Locate the syntactic root (head == 0) and non-punctuation tokens.
    - If the root is a VERB (or AUX) AND does not follow an explicit topicalized nominal subject
      (mubtada before verbal khabar, i.e., nsubj.id < root.id), classify as `filiyyah`.
      Wait: in Classical Nahwu, a sentence beginning with a noun followed by a verb
      (e.g. زيدٌ كتبَ الدرسَ) is `ismiyyah` (mubtada + jumlah fi'liyyah as khabar),
      whereas a sentence beginning with a verb (كتبَ زيدٌ الدرسَ) is `filiyyah`.
    - If the root is NOUN/PROPN/PRON/ADJ/NUM/ADV/ADP (nominal/prepositional predicate), classify as `ismiyyah`.
    """
    content = [w for w in words if str(w.get("upos") or "").upper() not in ("PUNCT", "SYM", "X")]
    if not content:
        return "other"

    root = next((w for w in content if int(w.get("head") or 0) == 0 or _base_deprel(str(w.get("deprel") or "")) == "root"), None)
    if root is None:
        root = content[0]

    root_id = int(root.get("id") or 1)
    root_upos = str(root.get("upos") or "").upper()

    if root_upos in ("VERB", "AUX"):
        # Check if a nominal subject (mubtada) precedes the root verb -> jumlah ismiyyah (mubtada + khabar jumlah)
        has_preverbal_nsubj = any(
            int(w.get("head") or 0) == root_id
            and _base_deprel(str(w.get("deprel") or "")) in ("nsubj", "csubj")
            and int(w.get("id") or 0) < root_id
            and str(w.get("upos") or "").upper() in ("NOUN", "PROPN", "PRON", "DET")
            for w in content
        )
        return "ismiyyah" if has_preverbal_nsubj else "filiyyah"

    if root_upos in ("NOUN", "PROPN", "PRON", "ADJ", "NUM", "ADP", "ADV"):
        return "ismiyyah"

    # Skip opening particles/conjunctions (و، ف، قد، وقد، ثم، إن، بل...) before inspecting substantive POS
    substantive = [
        w
        for w in content
        if str(w.get("upos") or "").upper() not in _OPENING_PARTICLE_UPOS
        and normalize_arabic_token(str(w.get("text") or "")) not in _OPENING_PARTICLE_TOKENS
    ]
    first_tok = substantive[0] if substantive else content[0]
    first_upos = str(first_tok.get("upos") or "").upper()
    if first_upos in ("VERB", "AUX"):
        return "filiyyah"
    if first_upos in ("NOUN", "PROPN", "PRON", "ADJ", "NUM", "ADP", "ADV"):
        return "ismiyyah"
    # Final fallback: check if any VERB exists as primary predicate
    if any(str(w.get("upos") or "").upper() in ("VERB", "AUX") for w in substantive):
        return "filiyyah"
    if any(str(w.get("upos") or "").upper() in ("NOUN", "PROPN", "ADJ") for w in substantive):
        return "ismiyyah"
    return "other"


def compute_sentence_mdd(words: Sequence[Dict[str, Any]]) -> float:
    """Compute Mean Dependency Distance (MDD) = mean(|id - head|) over non-root, non-PUNCT tokens."""
    dists: List[int] = []
    for w in words:
        upos = str(w.get("upos") or "").upper()
        if upos in ("PUNCT", "SYM"):
            continue
        wid = int(w.get("id") or 0)
        head = int(w.get("head") or 0)
        if wid > 0 and head > 0:
            dists.append(abs(wid - head))
    if not dists:
        return 0.0
    return float(sum(dists) / len(dists))


def compute_tree_depth(words: Sequence[Dict[str, Any]]) -> int:
    """Compute maximum root-to-leaf depth of a UD dependency tree (cycle-safe)."""
    head_map: Dict[int, int] = {}
    for w in words:
        if str(w.get("upos") or "").upper() in ("PUNCT", "SYM"):
            continue
        wid = int(w.get("id") or 0)
        head = int(w.get("head") or 0)
        if wid > 0:
            head_map[wid] = head
    if not head_map:
        return 0

    max_depth = 0
    for wid in head_map:
        depth = 0
        cur = wid
        seen = set()
        while cur > 0 and cur in head_map and cur not in seen:
            seen.add(cur)
            depth += 1
            cur = head_map[cur]
        if depth > max_depth:
            max_depth = depth
    return max_depth


def _is_naqisah_token(
    tok: Optional[Dict[str, Any]],
    idx_map: Dict[int, int],
    words: Sequence[Dict[str, Any]],
    children_of: Dict[int, List[Dict[str, Any]]],
    _depth: int = 0,
) -> bool:
    """Return True if token (or its cop/aux child) is one of af'al al-naqisah/muqarabah/shuru' or kon."""
    if not tok:
        return False
    raw_norm = normalize_arabic_token(str(tok.get("text") or ""))
    lem_norm = normalize_arabic_token(str(tok.get("lemma") or ""))
    unclitic_raw = raw_norm[1:] if len(raw_norm) >= 3 and raw_norm[0] in ("و", "ف", "ب", "ل") else raw_norm
    if raw_norm in _HAL_NAQISAH_MUQARABAH_SHURU or unclitic_raw in _HAL_NAQISAH_MUQARABAH_SHURU or lem_norm in _HAL_NAQISAH_MUQARABAH_SHURU:
        return True
    # Check inflected mashdar of af'al naqishah (e.g. لكونه / بصيرورتها / بأصباحه)
    for m_cand in (raw_norm, lem_norm):
        s_m = m_cand
        for pre in ("وال", "فال", "بال", "كال", "ولل", "فلل", "لل", "ال", "و", "ف", "ب", "ل", "ك"):
            if s_m.startswith(pre) and len(s_m) - len(pre) >= 3:
                s_m = s_m[len(pre):]
                break
        for suf in ("هما", "كما", "هم", "هن", "كم", "كن", "ها", "نا", "ه", "ك", "ي"):
            if s_m.endswith(suf) and len(s_m) - len(suf) >= 3:
                s_m = s_m[:-len(suf)]
                break
        if s_m in _HAL_NAQISAH_MASHDAR_BASES:
            return True
    if raw_norm in _HAL_ZALA_JUSSIVE_FORMS or unclitic_raw in _HAL_ZALA_JUSSIVE_FORMS:
        if lem_norm in _HAL_ZALA_LEMMAS:
            return True
        tid = int(tok.get("id") or 0)
        if any(normalize_arabic_token(str(c.get("text") or "")) in _HAL_NEG_PARTICLES for c in children_of.get(tid, [])):
            return True
        pos = idx_map.get(tid)
        if pos is not None and pos > 0:
            prev_norm = normalize_arabic_token(str(words[pos - 1].get("text") or ""))
            if prev_norm in _HAL_NEG_PARTICLES:
                return True
    if _depth == 0:
        tid = int(tok.get("id") or 0)
        for c in children_of.get(tid, []):
            if _base_deprel(str(c.get("deprel") or "")) in ("cop", "aux"):
                if _is_naqisah_token(c, idx_map, words, children_of, _depth=1):
                    return True
    return False


def _is_inside_lexical_quote(
    words: Sequence[Dict[str, Any]],
    idx_w: int,
    head_idx: Optional[int],
) -> bool:
    """Return True if token or (head, token) span is inside lexical quotation marks (e.g. '"بزا يبزو"')."""
    txt_w = str(words[idx_w].get("text") or "")
    if any(ch in _HAL_QUOTE_CHARS for ch in txt_w):
        return True
    lo = max(0, min(idx_w, head_idx if head_idx is not None else idx_w) - 2)
    hi = min(len(words), idx_w + 3)
    if head_idx is not None and abs(idx_w - head_idx) <= 4:
        has_open = any(
            any(ch in _HAL_QUOTE_CHARS for ch in str(words[i].get("text") or ""))
            for i in range(lo, idx_w + 1)
        )
        has_close = any(
            any(ch in _HAL_QUOTE_CHARS for ch in str(words[i].get("text") or ""))
            for i in range(idx_w, hi)
        )
        if has_open and has_close:
            return True
    return False


def _subtree_min_id(root_id: int, children_of: Dict[int, List[Dict[str, Any]]]) -> int:
    """Return minimum non-punctuation token id in the dependency subtree rooted at root_id."""
    min_id = root_id
    stack = [root_id]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for c in children_of.get(cur, []):
            cid = int(c.get("id") or 0)
            if cid <= 0:
                continue
            if str(c.get("upos") or "").upper() not in ("PUNCT", "SYM") and cid < min_id:
                min_id = cid
            stack.append(cid)
    return min_id


def _subtree_has_norm_token(
    root_id: int,
    children_of: Dict[int, List[Dict[str, Any]]],
    by_id: Dict[int, Dict[str, Any]],
    target_norms: frozenset[str],
) -> bool:
    """Return True if any token in subtree rooted at root_id matches target_norms (cycle-safe)."""
    stack = [root_id]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        tok = by_id.get(cur)
        if tok:
            tn = normalize_arabic_token(str(tok.get("text") or ""))
            if tn in target_norms:
                return True
        for c in children_of.get(cur, []):
            cid = int(c.get("id") or 0)
            if cid > 0:
                stack.append(cid)
    return False


def _has_clause_initial_waw(
    wid: int,
    head_id: int,
    by_id: Dict[int, Dict[str, Any]],
    children_of: Dict[int, List[Dict[str, Any]]],
) -> bool:
    """Verify presence of token 'و' (CCONJ/SCONJ) right at the start of the subordinate hal clause."""
    min_id = _subtree_min_id(wid, children_of)
    first_tok = by_id.get(min_id)
    if first_tok is not None:
        if (
            str(first_tok.get("upos") or "").upper() in ("CCONJ", "SCONJ")
            and normalize_arabic_token(str(first_tok.get("text") or "")) == "و"
        ):
            return True
    prev_tok = by_id.get(min_id - 1)
    if prev_tok is not None:
        if (
            str(prev_tok.get("upos") or "").upper() in ("CCONJ", "SCONJ")
            and normalize_arabic_token(str(prev_tok.get("text") or "")) == "و"
            and int(prev_tok.get("head") or 0) in (wid, head_id)
        ):
            return True
    return False


def _tok_upos(tok: Optional[Dict[str, Any]]) -> str:
    return str((tok or {}).get("upos") or "").upper()


def _is_nakirah_noun(tok: Dict[str, Any], children_of: Dict[int, List[Dict[str, Any]]]) -> bool:
    """True for an indefinite common noun (no \u0627\u0644\u0640, no Definite=Def, not idafah to a definite/pronoun)."""
    if _tok_upos(tok) != "NOUN":
        return False
    raw = _HARAKAT_TATWIL_RE.sub("", str(tok.get("text") or "")).strip()
    if raw.startswith(("\u0627\u0644", "\u0644\u0644", "\u0648\u0627\u0644", "\u0641\u0627\u0644", "\u0628\u0627\u0644", "\u0643\u0627\u0644")) or "Definite=Def" in str(tok.get("feats") or ""):
        return False
    for c in children_of.get(int(tok.get("id") or 0), []):
        if _base_deprel(str(c.get("deprel") or "")) in ("nmod", "det", "flat") and _tok_upos(c) in ("PROPN", "PRON", "DET"):
            return False
    return True


def _hal_is_nat_after_nakirah(
    words: Sequence[Dict[str, Any]],
    idx_w: int,
    children_of: Dict[int, List[Dict[str, Any]]],
) -> bool:
    """Reject na'at (adjective/jumlah na'tiyyah) that directly follows a nakirah noun: \u0644\u0633\u0627\u0646\u0627 \u0639\u0631\u0628\u064a\u0627 \u0645\u0628\u064a\u0646\u0627\u060c \u0631\u0648\u062d \u062a\u0630\u0647\u0628."""
    w = words[idx_w]
    w_upos = _tok_upos(w)
    if w_upos not in ("ADJ", "VERB"):
        return False
    j = idx_w - 1
    if w_upos == "ADJ":
        while j >= 0 and _tok_upos(words[j]) == "ADJ":
            j -= 1
    if j < 0:
        return False
    ant = words[j]
    if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in str(ant.get("text") or "")):
        return False
    return _is_nakirah_noun(ant, children_of)


def _same_surface_token(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    a_sc, a_ec = a.get("start_char"), a.get("end_char")
    b_sc, b_ec = b.get("start_char"), b.get("end_char")
    return isinstance(a_sc, int) and isinstance(b_sc, int) and (a_sc == b_sc or a_ec == b_sc)


def _is_lam_prefix_fragment(words: Sequence[Dict[str, Any]], idx_w: int) -> bool:
    """True when `w` is the truncated stem of a lam-initial noun split as jar \u0644 + stem (\u0644\u062d\u0627\u0638\u0647 -> \u0644 + \u062d\u0627\u0638 + \u0647)."""
    w = words[idx_w]
    wid = int(w.get("id") or 0)
    stem = normalize_arabic_token(str(w.get("text") or ""))
    if not stem:
        return False
    for j in range(max(0, idx_w - 2), idx_w):
        p = words[j]
        if normalize_arabic_token(str(p.get("text") or "")) != "\u0644":
            continue
        attached = _same_surface_token(p, w) or (
            _tok_upos(p) == "ADP" and int(p.get("head") or 0) == wid
        ) or (_base_deprel(str(p.get("deprel") or "")) == "case" and int(p.get("head") or 0) == wid)
        if attached and ("\u0644" + stem in _LAM_INITIAL_STEMS or stem in _LAM_FRAGMENTS):
            return True
    return stem in _LAM_FRAGMENTS and len(stem) <= 3 and idx_w > 0 and normalize_arabic_token(
        str(words[idx_w - 1].get("text") or "")
    ) == "\u0644"


def _has_near_inna_before(words: Sequence[Dict[str, Any]], idx_w: int, window: int = 3) -> bool:
    """True when an inna/layta/la'alla/anna sister opens the same clause right before index `idx_w`."""
    for j in range(idx_w - 1, max(-1, idx_w - 1 - window), -1):
        bw = words[j]
        b_raw = _HARAKAT_TATWIL_RE.sub("", str(bw.get("text") or "")).strip()
        if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in b_raw):
            break
        b_norm = normalize_arabic_token(b_raw)
        if _tok_upos(bw) in ("SCONJ", "PART", "CCONJ") and (
            b_norm in _INNA_SISTERS_TAQDIM or (_HAL_INNA_RAW_RE.match(b_raw) and b_norm not in ("\u0627\u0646\u0645\u0627",))
        ):
            return True
    return False


def _select_balanced_construction_samples(
    constructions: Sequence[Dict[str, Any]],
    categories: Sequence[str] = VALID_CONSTRUCTIONS,
    max_total: int = 12,
) -> List[Dict[str, Any]]:
    """Round-robin sample across construction categories (syart/hal/istithna/taqdim) for reports."""
    buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in categories}
    for rec in constructions:
        ctype = str(rec.get("construction_type") or "")
        if ctype in buckets:
            buckets[ctype].append(rec)
    out: List[Dict[str, Any]] = []
    cursors = {c: 0 for c in categories}
    while len(out) < max_total:
        progressed = False
        for c in categories:
            if len(out) >= max_total:
                break
            if cursors[c] < len(buckets[c]):
                out.append(buckets[c][cursors[c]])
                cursors[c] += 1
                progressed = True
        if not progressed:
            break
    return out


def detect_constructions(
    words: Sequence[Dict[str, Any]],
    enabled: Sequence[str] = VALID_CONSTRUCTIONS,
    *,
    raw_sentence: str = "",
) -> List[Dict[str, Any]]:
    """Detect Classical Arabic Nahwu constructions (syart, hal, istithna, taqdim) from a UD tree."""
    enabled_set = set(enabled)
    by_id: Dict[int, Dict[str, Any]] = {int(w.get("id") or 0): w for w in words if int(w.get("id") or 0) > 0}
    idx_map: Dict[int, int] = {int(w.get("id") or 0): i for i, w in enumerate(words) if int(w.get("id") or 0) > 0}
    children_of: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for w in words:
        h = int(w.get("head") or 0)
        if h > 0:
            children_of[h].append(w)

    has_question_mark = any(ch in str(tok.get("text") or "") for tok in words for ch in ("؟", "?"))
    hits: List[Dict[str, Any]] = []

    # 1. Syart (Conditional clauses) — handle cliticized adawat (ولو/فإن/وإذا/ومن) & reject مِنْ (ADP) / إنما / إن+ضمير
    has_syart_clause = False
    if "syart" in enabled_set:
        syart_hit = None
        for idx_w, w in enumerate(words):
            raw_text = str(w.get("text") or "").strip()
            raw_no_harakat = _HARAKAT_TATWIL_RE.sub("", raw_text).strip()
            # Strip leading proclitic و/ف for cliticized particles (وَلَوْ، فَإِنْ، وَإِذَا، وَمَنْ)
            raw_unclitic = raw_no_harakat[1:] if len(raw_no_harakat) >= 3 and raw_no_harakat[0] in ("و", "ف") else raw_no_harakat
            norm = normalize_arabic_token(str(w.get("lemma") or raw_text))
            tok_norm = normalize_arabic_token(raw_text)
            unclitic_norm = normalize_arabic_token(raw_unclitic)
            upos = str(w.get("upos") or "").upper()
            dep = _base_deprel(str(w.get("deprel") or ""))
            wid = int(w.get("id") or 0)
            hid = int(w.get("head") or 0)
            head = by_id.get(hid)
            head_dep = _base_deprel(str(head.get("deprel") or "")) if head else ""
            head_upos = str(head.get("upos") or "").upper() if head else ""

            # Reject complement clauses (ccomp / xcomp) — e.g. "فلا يلبث أن ينزل"
            if head_dep in ("ccomp", "xcomp"):
                continue
            # Reject explicit أَنْ masdariyyah (alif with upper hamza)
            if raw_no_harakat in ("أن", "بأن", "لأن", "كأن", "فأن", "وأن"):
                continue
            # Reject إنما and إن/أن with attached enclitic pronoun (إنها، إنك، إنه...)
            if _SYART_EXCLUDED_INNA_RE.match(raw_no_harakat) or norm == "انما":
                continue

            next_w = words[idx_w + 1] if idx_w + 1 < len(words) else None
            if (tok_norm == "ان" or unclitic_norm == "ان" or norm == "ان") and next_w is not None:
                nw_no_harakat = _HARAKAT_TATWIL_RE.sub("", str(next_w.get("text") or "")).strip()
                nw_norm = normalize_arabic_token(nw_no_harakat)
                nw_upos = str(next_w.get("upos") or "").upper()
                nw_dep = _base_deprel(str(next_w.get("deprel") or ""))
                nw_head = int(next_w.get("head") or 0)
                w_sc, w_ec = w.get("start_char"), w.get("end_char")
                nw_sc = next_w.get("start_char")
                is_attached_mwt = (
                    isinstance(w_sc, int) and isinstance(nw_sc, int) and nw_sc in (w_sc, w_ec)
                )
                # MWT-split إنما -> إن + ما
                if nw_norm == "ما" and (nw_dep == "fixed" or is_attached_mwt):
                    continue
                # MWT-split إنها / إنك / إنه -> إن + PRON
                if (nw_upos == "PRON" or nw_norm in _ENCLITIC_PRONS) and (
                    is_attached_mwt or nw_head in (wid, hid)
                ):
                    continue

            if tok_norm == "ان" or unclitic_norm == "ان" or norm == "ان":
                # Require conditional mark on advcl with VERB predicate
                if (
                    raw_no_harakat in ("إن", "وإن", "فإن", "لئن", "ان", "وان", "فان")
                    and dep == "mark"
                    and head is not None
                    and head_dep == "advcl"
                    and head_upos == "VERB"
                ):
                    syart_hit = {"type": "syart", "subtype": "adawat_syart", "trigger": raw_text}
                    break
            elif (
                tok_norm in _SYART_PARTICLES_UNAMBIGUOUS
                or unclitic_norm in _SYART_PARTICLES_UNAMBIGUOUS
                or norm in _SYART_PARTICLES_UNAMBIGUOUS
            ) and dep == "mark" and head is not None and head_dep == "advcl" and head_upos == "VERB":
                syart_hit = {"type": "syart", "subtype": "adawat_syart", "trigger": raw_text}
                break
            elif tok_norm in _ISM_SYART_WORDS or unclitic_norm in _ISM_SYART_WORDS:
                # Reject interrogative sentences (istifham)
                if has_question_mark:
                    continue
                prev_w = words[idx_w - 1] if idx_w > 0 else None
                prev_upos = str(prev_w.get("upos") or "").upper() if prev_w else ""
                prev_raw_no_h = _HARAKAT_TATWIL_RE.sub("", str(prev_w.get("text") or "")).strip() if prev_w else ""
                prev_norm = normalize_arabic_token(prev_raw_no_h) if prev_w else ""

                # Reject ism mawshul coordinated/topicalized after أما / وأما / أو / أم (e.g. "أو ما فعله")
                if prev_norm in _ISM_SYART_BLOCKING_PREV:
                    continue

                # Reject explicit kasrah مِنْ (مِـ / ومِـ / فمِـ)
                if raw_text.startswith(("مِ", "ومِ", "فمِ")):
                    continue

                # Strict guard for ما: reject any harf jar / particle compound (فيما، مما، بما، عما، فلما، إلا ما، أي ما) or post-colon definition (: ما)
                is_ma_token = tok_norm == "ما" or unclitic_norm == "ما"
                if is_ma_token:
                    if raw_no_harakat in ("فيما", "مما", "بما", "عما", "لما", "فلما", "ولما", "كما", "انما", "إنما", "أنما"):
                        continue
                    if prev_w is not None:
                        pw_sc, pw_ec = prev_w.get("start_char"), prev_w.get("end_char")
                        w_sc = w.get("start_char")
                        is_mwt_ma = isinstance(pw_ec, int) and isinstance(w_sc, int) and w_sc in (pw_sc, pw_ec)
                        if (
                            dep == "fixed"
                            or prev_upos == "ADP"
                            or prev_raw_no_h == ":"
                            or prev_raw_no_h.endswith(":")
                            or prev_norm in (_HAL_HARF_JAR | {"الا", "اي", "في", "من", "ب", "ل", "عن", "علي", "الي", "ك", "كل", "بين", "ان", "لما", "فلما", "ولما"})
                            or (is_mwt_ma and prev_norm in ("ان", "كل", "بين", "في", "من", "ب", "ل", "عن", "ك", "ف", "و"))
                        ):
                            continue

                # Check if مَن is in a valid clause-opening position and followed by a verb (including passive/bare verbs like كفي)
                # Exclude MWT-split مِمَّا (من + ما) and prepositional مِنْ preceded by harf jar or mudhaf noun
                is_man_token = tok_norm == "من" or unclitic_norm == "من"
                can_open_man_syart = False
                man_followed_by_verb = False
                if is_man_token:
                    prev_blocks_man = (
                        prev_upos == "ADP"
                        or prev_norm in _HAL_HARF_JAR
                        or prev_norm in _MAWSHUL_PRECEDING_NOUNS
                        or (prev_upos in ("NOUN", "PROPN") and prev_norm not in _ISM_SYART_INTRO_TOKENS)
                    )
                    can_open_man_syart = (not prev_blocks_man) and (
                        idx_w == 0
                        or (len(raw_no_harakat) >= 3 and raw_no_harakat[0] in ("و", "ف"))
                        or prev_upos in ("PUNCT", "CCONJ")
                        or prev_norm in _ISM_SYART_INTRO_TOKENS
                        or (prev_w is not None and any(ch in _HAL_QUOTE_CHARS for ch in str(prev_w.get("text") or "")))
                    )
                    for j_chk in range(idx_w + 1, min(len(words), idx_w + 4)):
                        j_up = str(words[j_chk].get("upos") or "").upper()
                        if j_up in ("PUNCT", "SYM"):
                            continue
                        j_raw_no_h = _HARAKAT_TATWIL_RE.sub("", str(words[j_chk].get("text") or "")).strip()
                        j_norm = normalize_arabic_token(j_raw_no_h)
                        j_lemma_norm = normalize_arabic_token(str(words[j_chk].get("lemma") or ""))
                        j_feats = str(words[j_chk].get("feats") or "")
                        if j_norm == "ما":
                            break
                        if j_norm in ("لم", "لا"):
                            continue
                        if (
                            j_up == "VERB"
                            or "Voice=Pass" in j_feats
                            or (
                                not j_raw_no_h.startswith("ال")
                                and not j_raw_no_h.endswith("ة")
                                and (j_norm in _MAN_SYART_FIIL_VERBAL_FORMS or j_lemma_norm in _MAN_SYART_FIIL_VERBAL_FORMS)
                            )
                        ):
                            man_followed_by_verb = True
                        break

                # Reject preposition مِنْ (ADP/case) UNLESS unvocalized مَن is clearly followed by a conditional VERB
                if (upos == "ADP" or dep == "case") and not (is_man_token and can_open_man_syart and man_followed_by_verb):
                    continue

                # Reject relative مَنْ/ما maushulah (acl / nmod / preceded by ADP, VERB, or governing noun)
                if not (is_man_token and can_open_man_syart and man_followed_by_verb):
                    if (
                        dep in ("acl", "nmod", "obl")
                        or head_dep in ("acl", "nmod")
                        or prev_upos in ("ADP", "VERB")
                        or prev_norm in _MAWSHUL_PRECEDING_NOUNS
                    ):
                        continue
                # Require two distinct verbs (fi'il syart + jawab syart) in the same dependency tree or linear clause
                if head is not None and head_dep == "advcl" and head_upos == "VERB" and dep in ("nsubj", "obj", "mark", "obl") and wid < hid:
                    jawab_verb = by_id.get(int(head.get("head") or 0))
                    if (
                        jawab_verb is not None
                        and str(jawab_verb.get("upos") or "").upper() == "VERB"
                        and int(jawab_verb.get("id") or 0) > hid
                    ):
                        syart_hit = {"type": "syart", "subtype": "ism_syart", "trigger": raw_text}
                        break
                # Linear-clause fallback: من/ما/مهما/أينما + VERB_1 (fi'il syart) + VERB_2 (jawab syart)
                can_open_syart = (
                    (is_man_token and can_open_man_syart)
                    or tok_norm in ("مهما", "اينما")
                    or unclitic_norm in ("مهما", "اينما")
                    or (
                        not is_man_token
                        and (
                            idx_w == 0
                            or (len(raw_no_harakat) >= 3 and raw_no_harakat[0] in ("و", "ف"))
                            or prev_upos in ("PUNCT", "CCONJ")
                            or (not is_ma_token and prev_upos in ("SCONJ", "PART"))
                            or prev_norm in _ISM_SYART_INTRO_TOKENS
                            or (prev_w is not None and any(ch in _HAL_QUOTE_CHARS for ch in str(prev_w.get("text") or "")))
                        )
                    )
                )
                if can_open_syart:
                    # Reject ما لا <verb> maushulah (e.g. ما لا ينصرف) unless a separate jawab verb exists
                    next_non_punct_norm = ""
                    for j_np in range(idx_w + 1, min(len(words), idx_w + 3)):
                        if str(words[j_np].get("upos") or "").upper() not in ("PUNCT", "SYM"):
                            next_non_punct_norm = normalize_arabic_token(str(words[j_np].get("text") or ""))
                            break
                    v1_idx: Optional[int] = None
                    v1_id: Optional[int] = None
                    non_punct_seen = 0
                    for j_idx in range(idx_w + 1, min(len(words), idx_w + 6)):
                        jw = words[j_idx]
                        j_txt = str(jw.get("text") or "")
                        j_upos = str(jw.get("upos") or "").upper()
                        if any(ch in (".", "؛", "؟", "!") for ch in j_txt):
                            break
                        if j_upos in ("PUNCT", "SYM"):
                            continue
                        non_punct_seen += 1
                        j_raw_no_h = _HARAKAT_TATWIL_RE.sub("", j_txt).strip()
                        j_norm = normalize_arabic_token(j_raw_no_h)
                        j_lemma_norm = normalize_arabic_token(str(jw.get("lemma") or ""))
                        j_feats = str(jw.get("feats") or "")
                        is_v1_verb = j_upos == "VERB" or (
                            is_man_token
                            and (
                                "Voice=Pass" in j_feats
                                or (
                                    not j_raw_no_h.startswith("ال")
                                    and not j_raw_no_h.endswith("ة")
                                    and (j_norm in _MAN_SYART_FIIL_VERBAL_FORMS or j_lemma_norm in _MAN_SYART_FIIL_VERBAL_FORMS)
                                )
                            )
                        )
                        if is_v1_verb:
                            v1_idx = j_idx
                            v1_id = int(jw.get("id") or 0)
                            break
                        if non_punct_seen >= 3:
                            break
                    if v1_idx is not None:
                        v2_found = False
                        clause_steps = 0
                        max_steps = 12
                        for k_idx in range(v1_idx + 1, len(words)):
                            kw = words[k_idx]
                            k_txt = str(kw.get("text") or "")
                            k_upos = str(kw.get("upos") or "").upper()
                            k_dep = _base_deprel(str(kw.get("deprel") or ""))
                            if any(ch in (".", "؛", "؟", "!") for ch in k_txt) or (is_ma_token and ":" in k_txt):
                                break
                            if k_upos in ("PUNCT", "SYM"):
                                continue
                            clause_steps += 1
                            if clause_steps > max_steps:
                                break
                            k_raw_no_h = _HARAKAT_TATWIL_RE.sub("", k_txt).strip()
                            k_norm = normalize_arabic_token(k_raw_no_h)
                            k_lemma_norm = normalize_arabic_token(str(kw.get("lemma") or ""))
                            if is_ma_token and k_norm == "اي":
                                break
                            k_uncl = k_raw_no_h[1:] if len(k_raw_no_h) >= 3 and k_raw_no_h[0] in ("و", "ف") else k_raw_no_h
                            if k_raw_no_h.startswith(("ومن", "فمن", "وما", "فما")) or normalize_arabic_token(k_uncl) in ("مهما", "اينما"):
                                break
                            is_v2_verb = k_upos == "VERB" or (
                                is_man_token
                                and not k_raw_no_h.startswith("ال")
                                and not k_raw_no_h.endswith("ة")
                                and (k_norm in _MAN_SYART_JAWAB_VERBAL_FORMS or k_lemma_norm in _MAN_SYART_JAWAB_VERBAL_FORMS)
                            )
                            if is_v2_verb:
                                prev_k = words[k_idx - 1] if k_idx > v1_idx else None
                                prev_k_norm = normalize_arabic_token(str(prev_k.get("text") or "")) if prev_k else ""
                                if k_dep == "conj" and int(kw.get("head") or 0) == v1_id and prev_k_norm == "و":
                                    continue
                                if is_ma_token and next_non_punct_norm == "لا" and k_dep in ("acl", "ccomp", "xcomp", "conj"):
                                    continue
                                # A real syart needs a jawab: فـ rabithah OR main/root/paratactic jawab verb;
                                # relative clauses (acl) or verbs introduced by أن/الذي/كي/حتى/لأن are mawshul/subordinate.
                                if k_dep == "acl" or prev_k_norm in _SYART_SUBORDINATE_PREV:
                                    continue
                                k_id = int(kw.get("id") or 0)
                                v1_head_id = int(words[v1_idx].get("head") or 0)
                                has_rabita = (
                                    (k_raw_no_h.startswith("ف") and len(k_raw_no_h) >= 3 and not k_lemma_norm.startswith("ف"))
                                    or bool(_SYART_JAWAB_FA_RE.match(prev_k_norm))
                                )
                                structural_jawab = k_dep == "root" or int(kw.get("head") or 0) == 0 or v1_head_id == k_id
                                man_parataxis_jawab = is_man_token and (
                                    k_dep == "parataxis"
                                    or (
                                        k_dep == "ccomp"
                                        and int(kw.get("head") or 0) == v1_id
                                        and (k_norm in _MAN_SYART_JAWAB_VERBAL_FORMS or k_lemma_norm in _MAN_SYART_JAWAB_VERBAL_FORMS)
                                    )
                                )
                                if not (has_rabita or structural_jawab or man_parataxis_jawab):
                                    continue
                                v2_found = True
                                break
                        if v2_found:
                            syart_hit = {"type": "syart", "subtype": "ism_syart", "trigger": raw_text}
                            break
        if syart_hit:
            has_syart_clause = True
            hits.append(syart_hit)
    else:
        has_syart_clause = any(
            normalize_arabic_token(str(w.get("text") or "")) in _SYART_PARTICLES_UNAMBIGUOUS
            for w in words
        )

    # 2. Hal (Circumstantial clause / accusative participle)
    if "hal" in enabled_set:
        hal_hit = None
        for idx_w, w in enumerate(words):
            dep = _base_deprel(str(w.get("deprel") or ""))
            upos = str(w.get("upos") or "").upper()
            wid = int(w.get("id") or 0)
            head = by_id.get(int(w.get("head") or 0))
            if not head or upos in ("ADP", "PART", "CCONJ", "SCONJ", "PUNCT", "SYM", "PRON", "AUX"):
                continue
            head_norm = normalize_arabic_token(str(head.get("lemma") or head.get("text") or ""))
            feats = str(w.get("feats") or "")
            w_text_clean = _HARAKAT_TATWIL_RE.sub("", str(w.get("text") or "")).strip()
            w_tok_norm = normalize_arabic_token(w_text_clean)
            w_lemma_norm = normalize_arabic_token(str(w.get("lemma") or ""))
            w_norm = normalize_arabic_token(str(w.get("lemma") or w_text_clean))

            # Guard 1: Reject discourse enumerators (أولا، ثانيا، ثالثا...) and proper-name tokenization splits (سيبويه -> يبوي)
            if w_tok_norm in _HAL_DISCOURSE_ENUMERATORS or w_tok_norm in _HAL_PROPER_NAME_FRAGMENTS or w_norm in _HAL_PROPER_NAME_FRAGMENTS:
                continue
            prev_w_tok = words[idx_w - 1] if idx_w > 0 else None
            next_w_tok = words[idx_w + 1] if idx_w + 1 < len(words) else None
            prev_raw_clean = _HARAKAT_TATWIL_RE.sub("", str(prev_w_tok.get("text") or "")).strip() if prev_w_tok else ""
            next_raw_clean = _HARAKAT_TATWIL_RE.sub("", str(next_w_tok.get("text") or "")).strip() if next_w_tok else ""
            # Reconstruct MWT surface word when Stanza splits classical -wayh proper names (e.g. سـ + يبوي + ـه)
            mwt_parts = [w_text_clean]
            if prev_w_tok is not None:
                pw_sc, pw_ec = prev_w_tok.get("start_char"), prev_w_tok.get("end_char")
                w_sc = w.get("start_char")
                if (isinstance(pw_sc, int) and isinstance(w_sc, int) and (pw_sc == w_sc or pw_ec == w_sc)) or prev_raw_clean == "س":
                    mwt_parts.insert(0, prev_raw_clean)
            if next_w_tok is not None:
                nw_sc = next_w_tok.get("start_char")
                w_sc, w_ec = w.get("start_char"), w.get("end_char")
                if (isinstance(nw_sc, int) and isinstance(w_sc, int) and (nw_sc == w_sc or nw_sc == w_ec)) or next_raw_clean in ("ه", "يه"):
                    mwt_parts.append(next_raw_clean)
            reconstructed_surface = normalize_arabic_token("".join(mwt_parts))
            if reconstructed_surface in _HAL_PROPER_NAME_FRAGMENTS or reconstructed_surface.endswith("ويه"):
                continue

            # Guard 2: Reject non-hal constructions:
            # (a) main verb after interrogative كيف (فكيف يستقيم...),
            # (b) jumlah tafsiriyyah after أي (أي تكلم),
            # (c) jawab أما (وأما ... فقد أوضحنا).
            prev_norm = normalize_arabic_token(prev_raw_clean) if prev_w_tok else ""
            next_norm = normalize_arabic_token(next_raw_clean) if next_w_tok else ""
            prev2_norm = normalize_arabic_token(str(words[idx_w - 2].get("text") or "")) if idx_w > 1 else ""
            w_children = children_of.get(wid, [])
            w_child_norms = {normalize_arabic_token(str(c.get("text") or "")) for c in w_children}
            if (
                prev_norm in _HAL_INTERROGATIVE_KAYFA
                or prev2_norm in _HAL_INTERROGATIVE_KAYFA
                or head_norm in _HAL_INTERROGATIVE_KAYFA
                or bool(w_child_norms & _HAL_INTERROGATIVE_KAYFA)
            ):
                continue
            if (
                prev_norm == "اي"
                or (prev_raw_clean in ("،", ":", "-") and prev2_norm == "اي")
                or any(
                    _base_deprel(str(c.get("deprel") or "")) in ("mark", "cc", "advmod")
                    and normalize_arabic_token(str(c.get("text") or "")) == "اي"
                    for c in w_children
                )
            ):
                continue
            # Reject jawab أما (فقد + verb or فـ + clause preceded by أما/وأما/فأما in same sentence)
            is_faqad_preceded = (
                prev_norm == "فقد"
                or (prev_norm == "قد" and prev2_norm == "ف")
                or "فقد" in w_child_norms
                or ({"ف", "قد"}.issubset(w_child_norms))
            )
            has_prior_amma = any(
                normalize_arabic_token(str(words[j_a].get("text") or "")) in _HAL_AMMA_MARKERS
                for j_a in range(0, idx_w)
            )
            if is_faqad_preceded or (has_prior_amma and (prev_norm == "ف" or "ف" in w_child_norms or w_text_clean.startswith("ف"))):
                continue

            # Exclude af'al naqishah / muqarabah / syuru' (including mashdar كون/صيرورة/اصباح, xcomp parent,
            # and distant khabar كان/أصبح/صار within the same clause) and eulogy formulas
            head_parent = by_id.get(int(head.get("head") or 0))
            has_near_naqis_mashdar = False
            for j_back in range(idx_w - 1, max(-1, idx_w - 5), -1):
                bw = words[j_back]
                b_txt = str(bw.get("text") or "")
                if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in b_txt):
                    break
                b_norm = normalize_arabic_token(b_txt)
                for pre in ("وال", "فال", "بال", "كال", "ولل", "فلل", "لل", "ال", "و", "ف", "ب", "ل", "ك"):
                    if b_norm.startswith(pre) and len(b_norm) - len(pre) >= 3:
                        b_norm = b_norm[len(pre):]
                        break
                for suf in ("هما", "كما", "هم", "هن", "كم", "كن", "ها", "نا", "ه", "ك", "ي"):
                    if b_norm.endswith(suf) and len(b_norm) - len(suf) >= 3:
                        b_norm = b_norm[:-len(suf)]
                        break
                if b_norm in _HAL_NAQISAH_MASHDAR_BASES:
                    has_near_naqis_mashdar = True
                    break
            has_distant_kana_khabar = False
            if not _has_clause_initial_waw(wid, int(head.get("id") or 0), by_id, children_of):
                # Check ancestor chain up to 4 hops for fi'il naqish
                anc_k = head
                for _ in range(4):
                    if not anc_k:
                        break
                    if _is_naqisah_token(anc_k, idx_map, words, children_of):
                        has_distant_kana_khabar = True
                        break
                    anc_k = by_id.get(int(anc_k.get("head") or 0))
                # Also scan backwards up to 12 tokens in the same clause for كان/أصبح/صار (e.g. ما كان وضع في الأصل مختلفا)
                if not has_distant_kana_khabar:
                    for j_back in range(idx_w - 1, max(-1, idx_w - 13), -1):
                        bw = words[j_back]
                        b_txt = str(bw.get("text") or "")
                        if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in b_txt):
                            break
                        b_norm = normalize_arabic_token(b_txt)
                        b_lem = normalize_arabic_token(str(bw.get("lemma") or ""))
                        if (
                            b_norm in _HAL_DISTANT_NAQIS_VERBS
                            or b_lem in _HAL_DISTANT_NAQIS_VERBS
                            or _is_naqisah_token(bw, idx_map, words, children_of)
                        ):
                            has_distant_kana_khabar = True
                            break
            if (
                _is_naqisah_token(w, idx_map, words, children_of)
                or _is_naqisah_token(head, idx_map, words, children_of)
                or (_base_deprel(str(head.get("deprel") or "")) == "xcomp" and _is_naqisah_token(head_parent, idx_map, words, children_of))
                or has_near_naqis_mashdar
                or has_distant_kana_khabar
                or w_norm in _HAL_EULOGY_VERBS
            ):
                continue
            if (w_norm == "عز" and next_norm in ("جل", "وجل")) or (w_norm in ("جل", "وجل") and prev_norm == "عز"):
                continue

            # Reject isim/khabar of إنّ/أنّ/لأنّ/كأنّ & sisters (direct head, ancestor chain up to 4 hops, or clause-local particle)
            head_unclitic = head_norm[1:] if len(head_norm) >= 3 and head_norm[0] in ("و", "ف") else head_norm
            has_inna_child = any(
                _base_deprel(str(c.get("deprel") or "")) in ("mark", "case", "cop")
                and (
                    normalize_arabic_token(str(c.get("text") or "")) in _HAL_INNA_PARTICLES
                    or _HAL_INNA_RAW_RE.match(_HARAKAT_TATWIL_RE.sub("", str(c.get("text") or "")).strip())
                )
                for c in w_children
            )
            has_inna_ancestor = False
            anc = head
            for _ in range(4):
                if not anc:
                    break
                anc_id = int(anc.get("id") or 0)
                anc_upos = str(anc.get("upos") or "").upper()
                anc_raw = _HARAKAT_TATWIL_RE.sub("", str(anc.get("text") or "")).strip()
                anc_norm = normalize_arabic_token(str(anc.get("lemma") or anc_raw))
                anc_uncl = anc_norm[1:] if len(anc_norm) >= 3 and anc_norm[0] in ("و", "ف") else anc_norm
                if (
                    anc_upos in ("SCONJ", "PART", "CCONJ")
                    and (
                        anc_uncl in (_HAL_INNA_PARTICLES - {"كان"})
                        or anc_raw in ("أن", "إن", "لأن", "بأن", "كأن", "لأنه", "لأنها", "بأنه", "كأنه")
                        or _HAL_INNA_RAW_RE.match(anc_raw)
                    )
                ):
                    has_inna_ancestor = True
                    break
                if any(
                    _base_deprel(str(ac.get("deprel") or "")) in ("mark", "case", "cop")
                    and (
                        normalize_arabic_token(str(ac.get("text") or "")) in (_HAL_INNA_PARTICLES - {"كان"})
                        or _HAL_INNA_RAW_RE.match(_HARAKAT_TATWIL_RE.sub("", str(ac.get("text") or "")).strip())
                    )
                    for ac in children_of.get(anc_id, [])
                ):
                    has_inna_ancestor = True
                    break
                anc = by_id.get(int(anc.get("head") or 0))
            has_near_inna = False
            for j_back in range(idx_w - 1, max(-1, idx_w - 6), -1):
                bw = words[j_back]
                b_raw = _HARAKAT_TATWIL_RE.sub("", str(bw.get("text") or "")).strip()
                b_norm = normalize_arabic_token(b_raw)
                b_upos = str(bw.get("upos") or "").upper()
                if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in b_raw) or (j_back < idx_w - 2 and b_norm == "و"):
                    break
                if (
                    b_upos in ("SCONJ", "PART", "CCONJ")
                    and (
                        _HAL_INNA_RAW_RE.match(b_raw)
                        or b_norm in (_HAL_INNA_PARTICLES - {"كان"})
                        or b_raw.startswith(("لأن", "بأن", "كأن", "فإن", "وإن"))
                    )
                ) or (j_back >= idx_w - 2 and (_HAL_INNA_RAW_RE.match(b_raw) or b_norm in (_HAL_INNA_PARTICLES - {"كان"}))):
                    has_near_inna = True
                    break
            if head_unclitic in (_HAL_INNA_PARTICLES - {"كان"}) or has_inna_child or has_inna_ancestor or has_near_inna:
                continue

            prev_unclitic = prev_norm[1:] if len(prev_norm) >= 3 and prev_norm[0] in ("و", "ف") else prev_norm
            has_zarf_child = any(
                _base_deprel(str(c.get("deprel") or "")) in ("mark", "advmod", "case")
                and normalize_arabic_token(str(c.get("text") or "")) in _HAL_ZARF_MUDHAF_MARKERS
                for c in w_children
            )
            if prev_norm in _HAL_ZARF_MUDHAF_MARKERS or prev_unclitic in _HAL_ZARF_MUDHAF_MARKERS or has_zarf_child:
                continue
            if _is_inside_lexical_quote(words, idx_w, idx_map.get(int(head.get("id") or 0))):
                continue

            # Reject NOUN/PROPN majrur or prepositional phrase preceded by harf jar (في/من/إلى/على/ب/ل/عن/ك)
            has_case_child = any(_base_deprel(str(c.get("deprel") or "")) == "case" for c in w_children)
            prev_w = words[idx_w - 1] if idx_w > 0 else None
            prev_is_jar = prev_w is not None and (
                str(prev_w.get("upos") or "").upper() == "ADP"
                or (
                    _base_deprel(str(prev_w.get("deprel") or "")) == "case"
                    and normalize_arabic_token(str(prev_w.get("text") or "")) in _HAL_HARF_JAR
                )
            )
            if has_case_child or prev_is_jar or (upos in ("NOUN", "PROPN") and "Case=Gen" in feats):
                continue

            # Reject shilah mawshul (فيما أعلم / كما ترى / الذي...)
            has_shilah_child = any(
                _base_deprel(str(c.get("deprel") or "")) in ("mark", "case", "obl", "obj", "nsubj")
                and (
                    normalize_arabic_token(str(c.get("text") or "")) in _HAL_SHILAH_MARKERS
                    or (
                        _base_deprel(str(c.get("deprel") or "")) == "mark"
                        and normalize_arabic_token(str(c.get("text") or "")) == "ما"
                    )
                )
                for c in w_children
            )
            prev2_norm = normalize_arabic_token(str(words[idx_w - 2].get("text") or "")) if idx_w > 1 else ""
            is_split_shilah = prev_norm in ("ما", "من") and prev2_norm in _HAL_HARF_JAR
            if (
                head_norm in (_HAL_SHILAH_MARKERS | {"ما", "من"})
                or has_shilah_child
                or prev_norm in _HAL_SHILAH_MARKERS
                or is_split_shilah
            ):
                continue

            # Precision guards (Bug #12): maf'ul bih, khabar mubtada', na'at after nakirah, waw al-'athaf
            if dep in ("obj", "iobj"):
                continue
            is_waw_hal = _has_clause_initial_waw(wid, int(head.get("id") or 0), by_id, children_of)
            head_is_verb = str(head.get("upos") or "").upper() == "VERB"
            head_text_norm = normalize_arabic_token(str(head.get("text") or ""))
            head_text_base = _strip_verb_enclitic_norm(head_text_norm)
            head_candidates = {head_norm, head_text_norm, head_text_base}
            if head_text_norm.startswith(("و", "ف")) and len(head_text_norm) >= 4:
                head_no_conj = head_text_norm[1:]
                if len(head_no_conj) >= 3:
                    head_candidates.add(head_no_conj)
                head_no_conj_base = _strip_verb_enclitic_norm(head_no_conj)
                if len(head_no_conj_base) >= 3:
                    head_candidates.add(head_no_conj_base)
            if dep == "xcomp" and (
                head_norm in _HAL_CONTROL_VERBS
                or head_text_norm in _HAL_CONTROL_VERBS
                or head_text_base in _HAL_CONTROL_VERBS
            ):
                continue
            if not is_waw_hal:
                # khabar mubtada' / nominal predicate head: never a hal
                if not head_is_verb:
                    continue
                # Af'al al-qulub/tahwil (ظن وأخواتها), naqishah, زال, and excluded heads take maf'ul thani/khabar, never hal (both advcl & xcomp)
                if head_candidates & _HAL_EXCLUDED_HEAD_VERBS:
                    continue
                # Maqul al-qawl: verbal complement under قال/يقول/روى/أخبر/ذكر is reported speech, not hal
                if upos == "VERB" and (
                    head_norm in _HAL_QAWL_HEAD_VERBS
                    or head_text_norm in _HAL_QAWL_HEAD_VERBS
                    or head_text_base in _HAL_QAWL_HEAD_VERBS
                ):
                    continue
                # Commentary/syarah opener verbs (يقول، أفاد، أراد، يعني...) without waw al-hal are not circumstantial clauses
                if w_tok_norm in _HAL_SYARAH_OPENER_VERBS or w_lemma_norm in _HAL_SYARAH_OPENER_VERBS:
                    continue
                # Sequential فـ-clauses (e.g. فنحر لهم ناقته) are never hal
                if w_text_clean.startswith("ف") and len(w_text_clean) >= 4 and upos == "VERB" and not w_lemma_norm.startswith("ف"):
                    continue
                # Stanza MWT pronoun split & possessed concrete nouns (e.g. ناقت + ه / تزين + ها): mudhaf/maf'ul bih, not hal
                if upos != "VERB":
                    has_enclitic_pron_child = any(
                        str(c.get("upos") or "").upper() == "PRON"
                        and _base_deprel(str(c.get("deprel") or "")) in ("nmod", "det")
                        and int(c.get("head") or 0) == wid
                        for c in w_children
                    )
                    next_is_enclitic_pron = False
                    if next_w_tok is not None and str(next_w_tok.get("upos") or "").upper() == "PRON":
                        nw_sc = next_w_tok.get("start_char")
                        w_sc_h, w_ec_h = w.get("start_char"), w.get("end_char")
                        same_mwt_span = isinstance(nw_sc, int) and isinstance(w_sc_h, int) and (
                            nw_sc == w_sc_h or (isinstance(w_ec_h, int) and nw_sc == w_ec_h)
                        )
                        if (
                            same_mwt_span
                            or int(next_w_tok.get("head") or 0) == wid
                            or (next_raw_clean in _ENCLITIC_PRONS and nw_sc is None)
                        ):
                            next_is_enclitic_pron = True
                    if has_enclitic_pron_child or next_is_enclitic_pron:
                        continue
                if dep == "xcomp" and upos != "VERB" and (
                    w_text_clean.endswith(("ته", "تها", "تهم", "تهن"))
                    or (any(w_text_clean.endswith(suf) for suf in ("ه", "ها", "هم", "هن")) and "Definite=" not in feats and "VerbForm=Part" not in feats)
                ):
                    continue
                # Nominal/adjectival xcomp/advcl when head verb lacks another obj (e.g. صنع إليك عبدي معروفًا) -> maf'ul bih
                if dep in ("xcomp", "advcl") and upos in ("NOUN", "ADJ"):
                    head_has_other_obj = any(
                        _base_deprel(str(hc.get("deprel") or "")) == "obj" and int(hc.get("id") or 0) != wid
                        for hc in children_of.get(int(head.get("id") or 0), [])
                    )
                    if not head_has_other_obj:
                        continue
                    if upos == "NOUN" and not _is_musytaq_mansub_noun(str(w.get("text") or ""), w_text_clean, feats):
                        continue
                # hal is mansub; a marfu' word here is a khabar/na'at, not a hal
                if "Case=Nom" in feats and upos in ("ADJ", "NOUN", "PROPN"):
                    continue
                # na'at (adjective) or jumlah na'tiyyah right after a nakirah noun: لسانا عربيا مبينا / روح تذهب
                if _hal_is_nat_after_nakirah(words, idx_w, children_of):
                    continue
                # Al-jumal ba'da an-nakirat shifat: advcl/xcomp VERB preceded within 1-3 tokens by an explicit nakirah noun/adj/num (e.g. شخصا واحدًا يلقى الورى)
                if dep in ("advcl", "xcomp") and upos == "VERB":
                    is_sifah_after_nakirah = False
                    for back_off in (1, 2, 3):
                        p_idx = idx_w - back_off
                        if p_idx < 0:
                            break
                        p_tok = words[p_idx]
                        p_raw = str(p_tok.get("text") or "")
                        if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in p_raw):
                            break
                        p_upos = _tok_upos(p_tok)
                        if p_upos == "VERB":
                            break
                        if p_upos == "PRON":
                            continue
                        if p_upos in ("NOUN", "ADJ", "NUM"):
                            p_feats = str(p_tok.get("feats") or "")
                            p_bare = _HARAKAT_TATWIL_RE.sub("", p_raw).strip()
                            no_al = not p_bare.startswith(("ال", "لل", "وال", "فال", "بال", "كال"))
                            if p_upos == "NOUN":
                                has_def_nmod = any(
                                    _base_deprel(str(pc.get("deprel") or "")) == "nmod"
                                    and (
                                        _tok_upos(pc) in ("PROPN", "PRON", "DET")
                                        or "Definite=Def" in str(pc.get("feats") or "")
                                        or _HARAKAT_TATWIL_RE.sub("", str(pc.get("text") or "")).strip().startswith(
                                            ("ال", "لل", "وال", "فال", "بال", "كال")
                                        )
                                    )
                                    for pc in children_of.get(int(p_tok.get("id") or 0), [])
                                )
                                has_tanwin_fath = ("\u064b" in p_raw) or (
                                    "Case=Acc" in p_feats and p_bare.endswith("ا") and len(p_bare) >= 3 and no_al
                                )
                                is_nakirah = _is_nakirah_noun(p_tok, children_of) or (
                                    no_al and not has_def_nmod and ("Definite=Ind" in p_feats or has_tanwin_fath)
                                )
                            elif p_upos == "NUM":
                                has_ar_letters = any("\u0621" <= ch <= "\u064a" for ch in p_bare)
                                is_nakirah = has_ar_letters and (
                                    "\u064b" in p_raw
                                    or "Definite=Ind" in p_feats
                                    or ("Definite=Def" not in p_feats and no_al)
                                )
                            else:
                                is_nakirah = (
                                    "Definite=Ind" in p_feats
                                    or "\u064b" in p_raw
                                    or ("Definite=Def" not in p_feats and no_al)
                                )
                            if is_nakirah:
                                is_sifah_after_nakirah = True
                                break
                    if is_sifah_after_nakirah:
                        continue

            if dep == "advcl" and wid > int(head.get("id") or 0):
                # Reject sequential فـ-clauses (e.g. فنغني) and syart clauses
                if w_text_clean.startswith("ف") and len(w_text_clean) >= 4:
                    continue
                # Reject purpose/ta'lil clauses marked by لـ / لأن / لكي / لئلا
                has_talil_mark = False
                for c in w_children:
                    c_dep = _base_deprel(str(c.get("deprel") or ""))
                    c_raw = _HARAKAT_TATWIL_RE.sub("", str(c.get("text") or "")).strip()
                    c_norm = normalize_arabic_token(c_raw)
                    if c_dep in ("mark", "case", "advmod") and (c_raw.startswith("ل") or c_norm in _HAL_TALIL_MARKS):
                        has_talil_mark = True
                        break
                if has_talil_mark:
                    continue
                if upos == "VERB" and len(w_text_clean) >= 4 and w_text_clean.startswith(("لي", "لت", "لن", "لأ", "لا")) and not w_lemma_norm.startswith("ل"):
                    continue

                c_norms = {normalize_arabic_token(str(c.get("text") or "")) for c in w_children}
                if c_norms & _SYART_PARTICLES:
                    continue
                has_qad_marker = bool(c_norms & {"قد", "وقد"}) or prev_norm in ("قد", "وقد")
                is_imperfect = (
                    "Aspect=Imp" in feats
                    or (
                        upos == "VERB"
                        and "Aspect=Perf" not in feats
                        and "Mood=Imp" not in feats
                        and len(w_text_clean) >= 4
                        and w_text_clean[0] in ("ي", "ت", "ن", "أ")
                    )
                )
                has_initial_waw = _has_clause_initial_waw(wid, int(head.get("id") or 0), by_id, children_of)
                has_nsubj = any(_base_deprel(str(c.get("deprel") or "")) in ("nsubj", "csubj") for c in w_children)
                # waw al-'athaf (e.g. والغيظ صرفا): a nominal/adjectival word after waw is a real hal clause only
                # when it is a marfu' predicate with its own explicit subject; accusative/subject-less = 'athaf.
                if has_initial_waw and upos in ("ADJ", "NOUN", "PROPN") and ("Case=Acc" in feats or not has_nsubj):
                    continue

                if has_initial_waw and (
                    upos == "ADJ"
                    or is_imperfect
                    or (upos == "VERB" and has_qad_marker)
                    or (upos in ("NOUN", "PROPN") and has_nsubj and "Case=Gen" not in feats)
                ):
                    hal_hit = {"type": "hal", "subtype": "waw_al_hal", "trigger": str(w.get("text") or "")}
                    break
                if not has_initial_waw and upos in ("VERB", "ADJ"):
                    if upos == "VERB" and ("Mood=Imp" in feats or ("Aspect=Perf" in feats and not has_qad_marker)):
                        continue
                    if upos == "ADJ" or is_imperfect or (upos == "VERB" and has_qad_marker):
                        hal_hit = {"type": "hal", "subtype": "hal_clause", "trigger": str(w.get("text") or "")}
                        break
            if (
                dep == "xcomp"
                and upos in ("ADJ", "VERB")
                and str(head.get("upos") or "").upper() == "VERB"
                and head_norm not in _HAL_EXCLUDED_HEAD_VERBS
                and head_text_norm not in _HAL_EXCLUDED_HEAD_VERBS
                and head_text_base not in _HAL_EXCLUDED_HEAD_VERBS
                and "Case=Nom" not in feats
            ):
                if upos == "VERB":
                    c_norms_x = {normalize_arabic_token(str(c.get("text") or "")) for c in w_children}
                    has_qad_x = bool(c_norms_x & {"قد", "وقد"}) or prev_norm in ("قد", "وقد")
                    if "Mood=Imp" in feats or ("Aspect=Perf" in feats and not has_qad_x):
                        continue
                hal_hit = {"type": "hal", "subtype": "hal_mufrad", "trigger": str(w.get("text") or "")}
                break
        if hal_hit:
            hits.append(hal_hit)

    # 3. Istithna (Exception constructions) — preserve hamza distinction & reject fragments/adjectival غير
    if "istithna" in enabled_set:
        content_len = sum(1 for tok in words if str(tok.get("upos") or "").upper() not in ("PUNCT", "SYM"))
        for idx_w, w in enumerate(words):
            raw_text = str(w.get("text") or "").strip()
            raw_no_harakat = _HARAKAT_TATWIL_RE.sub("", raw_text).strip()
            # Reject non-exception hamza forms (ألا / ألّا / لئلا / كيلا) BEFORE alif normalization
            if raw_no_harakat in _ISTITHNA_NON_EXCEPTION_RAW:
                continue
            # Reject corrupted sub-word fragments (e.g. 'عْدا' from 'وعدا' or 'ْلا' from 'أهلا')
            if len(raw_no_harakat) < 3 or (raw_text and raw_text[0] in "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652"):
                continue
            raw_unclitic = raw_no_harakat[1:] if len(raw_no_harakat) >= 4 and raw_no_harakat[0] in ("و", "ف", "ب", "ل") else raw_no_harakat
            norm = normalize_arabic_token(raw_text)
            unclitic_norm = normalize_arabic_token(raw_unclitic)
            lemma_norm = normalize_arabic_token(str(w.get("lemma") or ""))
            upos = str(w.get("upos") or "").upper()
            dep = _base_deprel(str(w.get("deprel") or ""))
            wid = int(w.get("id") or 0)

            if norm == "الا":
                # Require hamza-below إلا (or bare الا) with particle/adposition/sconj/cconj POS
                if raw_no_harakat not in ("إلا", "الا") or upos in ("NOUN", "PROPN", "VERB", "ADJ"):
                    continue
                # Reject relative مَنْ/ما maushulah (acl / nmod / preceded by ADP, VERB, or governing noun)
                prev_w = words[idx_w - 1] if idx_w > 0 else None
                next_w = words[idx_w + 1] if idx_w + 1 < len(words) else None
                if next_w is not None:
                    nw_raw = _HARAKAT_TATWIL_RE.sub("", str(next_w.get("text") or "")).strip()
                    nw_norm = normalize_arabic_token(nw_raw)
                    nw_lemma = normalize_arabic_token(str(next_w.get("lemma") or ""))
                    nw_upos = str(next_w.get("upos") or "").upper()
                    prev_is_waw = prev_w is not None and normalize_arabic_token(str(prev_w.get("text") or "")) == "و"
                    if (
                        nw_norm in _ISTITHNA_JAWAB_FA_TOKENS
                        or (prev_is_waw and nw_raw.startswith("ف"))
                        or (nw_raw.startswith("ف") and nw_lemma and not nw_lemma.startswith("ف"))
                        or (nw_raw == "ف" and nw_upos in ("CCONJ", "SCONJ", "PART"))
                    ):
                        continue
                hits.append({"type": "istithna", "subtype": "adat_istithna", "trigger": raw_text})
                break
            if (
                norm in ("غير", "سوي", "سوى")
                or unclitic_norm in ("غير", "سوي", "سوى")
                or lemma_norm in ("غير", "سوي", "سوى")
                or _ISTITHNA_GHAIR_ENCLITIC_RE.match(raw_no_harakat)
                or _ISTITHNA_GHAIR_VERB_RE.match(raw_no_harakat)
            ):
                if upos == "VERB" or _ISTITHNA_GHAIR_VERB_RE.match(raw_no_harakat):
                    continue
                # Reject homograph verb وسوى / فسوى ("and he leveled/equalized"), especially before بين/في
                if raw_no_harakat in _ISTITHNA_SAWA_VERB_RAW:
                    continue
                if norm in ("سوي", "سوى") or unclitic_norm in ("سوي", "سوى"):
                    next_sawa = words[idx_w + 1] if idx_w + 1 < len(words) else None
                    prev_sawa = words[idx_w - 1] if idx_w > 0 else None
                    ns_norm = normalize_arabic_token(str(next_sawa.get("text") or "")) if next_sawa else ""
                    ps_norm = normalize_arabic_token(str(prev_sawa.get("text") or "")) if prev_sawa else ""
                    if ns_norm in _ISTITHNA_SAWA_VERB_NEXT or (ps_norm in ("و", "ف") and (ns_norm in _ISTITHNA_SAWA_VERB_NEXT or (next_sawa and str(next_sawa.get("upos") or "").upper() == "ADP"))):
                        continue
                if _ISTITHNA_GHAIR_ENCLITIC_RE.match(raw_no_harakat):
                    continue
                if wid <= 2 or content_len < 4:
                    continue
                if dep in ("amod", "nmod", "advmod", "obl"):
                    continue
                # Exclude prepositional/negation phrases like بغير / من غير (both glued بغير and MWT-split ب + غير)
                if raw_no_harakat.startswith(("بغير", "وبغير", "فبغير")) or norm in ("بغير", "وبغير", "فبغير"):
                    continue
                prev_w_ist = words[idx_w - 1] if idx_w > 0 else None
                if prev_w_ist is not None:
                    pw_ist_norm = normalize_arabic_token(str(prev_w_ist.get("text") or ""))
                    pw_ist_upos = str(prev_w_ist.get("upos") or "").upper()
                    if pw_ist_norm in ("ب", "من", "في", "عن", "علي", "الي", "ل") or pw_ist_upos == "ADP":
                        continue
                c_deps = {_base_deprel(str(c.get("deprel") or "")) for c in children_of.get(wid, [])}
                if "case" in c_deps:
                    continue
                # Exclude MWT-split غير + enclitic pronoun (وغيره), غير ذلك, non-exception collocations (غير مرة/قليل/بعيد), and غير + ADJ
                next_w = words[idx_w + 1] if idx_w + 1 < len(words) else None
                if next_w is not None:
                    nw_upos = str(next_w.get("upos") or "").upper()
                    nw_norm = normalize_arabic_token(str(next_w.get("text") or ""))
                    nw_lemma_norm = normalize_arabic_token(str(next_w.get("lemma") or ""))
                    if (
                        nw_upos in ("PRON", "ADJ")
                        or nw_norm in _ENCLITIC_PRONS
                        or nw_norm in _ISTITHNA_GHAIR_DEMO_NEXT
                        or nw_norm in _ISTITHNA_GHAIR_NON_EXCEPTION_NEXT
                        or nw_lemma_norm in _ISTITHNA_GHAIR_NON_EXCEPTION_NEXT
                    ):
                        continue
                has_adj_or_demo_child = any(
                    (
                        str(c.get("upos") or "").upper() == "ADJ"
                        or normalize_arabic_token(str(c.get("text") or "")) in _ISTITHNA_GHAIR_DEMO_NEXT
                        or normalize_arabic_token(str(c.get("text") or "")) in _ISTITHNA_GHAIR_NON_EXCEPTION_NEXT
                        or normalize_arabic_token(str(c.get("lemma") or "")) in _ISTITHNA_GHAIR_NON_EXCEPTION_NEXT
                    )
                    and int(c.get("id") or 0) == wid + 1
                    for c in children_of.get(wid, [])
                )
                if has_adj_or_demo_child:
                    continue
                # غير as negation/attribute of a nakirah sifah (غير مطابقة / غير موافق ...) is not an exception particle
                if next_w is not None:
                    nw_sifah = normalize_arabic_token(str(next_w.get("text") or ""))
                    nw_sifah_lemma = normalize_arabic_token(str(next_w.get("lemma") or ""))
                    if (
                        nw_sifah in _ISTITHNA_GHAIR_NEGATED_SIFAH
                        or nw_sifah_lemma in _ISTITHNA_GHAIR_NEGATED_SIFAH
                        or (
                            nw_sifah.endswith("ة")
                            and _ISTITHNA_GHAIR_PARTICIPLE_RE.match(nw_sifah[:-1])
                            and str(next_w.get("upos") or "").upper() in ("ADJ", "NOUN")
                        )
                    ):
                        continue
                hits.append({"type": "istithna", "subtype": "adat_istithna", "trigger": raw_text})
                break
            if norm in ("خلا", "عدا", "حاشا") and upos in ("ADP", "PART", "SCONJ", "VERB"):
                if wid <= 2 or content_len < 4:
                    continue
                prev_ist = words[idx_w - 1] if idx_w > 0 else None
                next_ist = words[idx_w + 1] if idx_w + 1 < len(words) else None
                next2_ist = words[idx_w + 2] if idx_w + 2 < len(words) else None
                next_ist_norm = normalize_arabic_token(str(next_ist.get("text") or "")) if next_ist else ""
                next2_ist_norm = normalize_arabic_token(str(next2_ist.get("text") or "")) if next2_ist else ""
                prev_ist_norm = normalize_arabic_token(str(prev_ist.get("text") or "")) if prev_ist else ""
                # Tanzih idiom (حاشا وكلا / حاشا لله) is not an exception
                if next_ist_norm in _ISTITHNA_TANZIH_NEXT or (next_ist_norm == "و" and next2_ist_norm in _ISTITHNA_TANZIH_NEXT):
                    continue
                if prev_ist_norm in ("كلا", "وكلا"):
                    continue
                # خلا + من/عن/إلى ... is the intransitive verb "was empty of" (fi'il lazim), not istithna
                if norm == "خلا" and next_ist_norm in _ISTITHNA_KHALA_LAZIM_NEXT:
                    continue
                hits.append({"type": "istithna", "subtype": "adat_istithna", "trigger": raw_text})
                break

    # 4. Taqdim wa Ta'khir (Fronting: obj/obl before main VERB with verified linear order)
    if "taqdim" in enabled_set and not has_syart_clause:
        # Reject entire sentence as taqdim candidate when opening token is a space-separated 1-letter
        # Arabic fragment (e.g. "بُ الجدِّ ..." or diacritic-stripped "ب الجد ..."), excluding standalone "و".
        taqdim_sentence_truncated = False
        if raw_sentence and re.match(r"^\s*(?!و[\u064B-\u065F]*\s)[\u0621-\u064A][\u064B-\u065F]*\s+", raw_sentence):
            taqdim_sentence_truncated = True
        elif words:
            w0_raw_tq = str(words[0].get("text") or "").strip()
            w0_bare_tq = _HARAKAT_TATWIL_RE.sub("", w0_raw_tq).strip()
            if len(w0_bare_tq) == 1 and w0_bare_tq != "و":
                if (
                    w0_raw_tq != w0_bare_tq
                    or w0_bare_tq not in ("و", "ف", "ب", "ل", "ك")
                    or (len(words) >= 2 and not _same_surface_token(words[0], words[1]))
                ):
                    taqdim_sentence_truncated = True
        for w in ([] if taqdim_sentence_truncated else words):
            dep = _base_deprel(str(w.get("deprel") or ""))
            if dep not in ("obj", "obl"):
                continue
            wid = int(w.get("id") or 0)
            hid = int(w.get("head") or 0)
            if wid >= hid:
                continue
            head = by_id.get(hid)
            if not head:
                continue
            w_upos = str(w.get("upos") or "").upper()
            w_feats_tq = str(w.get("feats") or "")
            if (
                w_upos == "VERB"
                or w_upos not in ("NOUN", "PRON", "PROPN", "DET", "ADJ", "NUM")
                or "VerbForm=Fin" in w_feats_tq
                or "Aspect=" in w_feats_tq
                or "Mood=" in w_feats_tq
            ):
                continue
            head_upos = str(head.get("upos") or "").upper()
            head_dep = _base_deprel(str(head.get("deprel") or ""))
            if head_upos != "VERB":
                continue
            head_norm = normalize_arabic_token(str(head.get("lemma") or head.get("text") or ""))
            head_raw_norm = normalize_arabic_token(str(head.get("text") or ""))
            dep_norm = normalize_arabic_token(str(w.get("text") or ""))
            if head_norm in _TAQDIM_EXCLUDED_HEAD_VERBS or head_raw_norm in _TAQDIM_EXCLUDED_HEAD_VERBS or dep_norm in _TAQDIM_EXCLUDED_DEPENDENTS:
                continue

            # Precision guards (Bug #12): head must be the MAIN verb; reject mubtada', ism inna/layta,
            # single-letter lexical quotes («ك م ل») and truncated lam-prefix stems (لحاظه -> حاظ)
            head_parent_tq = by_id.get(int(head.get("head") or 0))
            head_is_main_tq = (
                head_dep == "root"
                or int(head.get("head") or 0) == 0
                or (
                    head_dep == "conj"
                    and head_parent_tq is not None
                    and _base_deprel(str(head_parent_tq.get("deprel") or "")) == "root"
                )
            )
            if not head_is_main_tq:
                continue
            w_idx_tq = idx_map.get(wid)
            if "Case=Nom" in w_feats_tq:
                continue
            if dep == "obj" and any(
                _base_deprel(str(c.get("deprel") or "")) == "obj" and int(c.get("id") or 0) > hid
                for c in children_of.get(hid, [])
            ):
                continue
            if len(dep_norm) <= 1:
                continue
            if w_idx_tq is not None:
                if _has_near_inna_before(words, w_idx_tq):
                    continue
                if _is_lam_prefix_fragment(words, w_idx_tq):
                    continue
                head_idx_tq = idx_map.get(hid)
                if head_idx_tq is not None and _is_inside_lexical_quote(words, w_idx_tq, head_idx_tq):
                    continue

            # Require intact single clause between dependent and VERB (no : ؛ . ، or coordinated cc break)
            w_raw_txt = str(w.get("text") or "").strip()
            h_raw_txt = str(head.get("text") or "").strip()
            if (w_raw_txt and w_raw_txt[-1] in _TAQDIM_CLAUSE_BREAK_PUNCT) or (h_raw_txt and h_raw_txt[0] in _TAQDIM_CLAUSE_BREAK_PUNCT):
                continue
            has_clause_break = False
            for tok in words:
                tid = int(tok.get("id") or 0)
                if wid < tid < hid:
                    t_txt = str(tok.get("text") or "")
                    if any(ch in _TAQDIM_CLAUSE_BREAK_PUNCT for ch in t_txt):
                        has_clause_break = True
                        break
                    if (str(tok.get("upos") or "").upper() == "CCONJ" or _base_deprel(str(tok.get("deprel") or "")) == "cc") and int(tok.get("head") or 0) == hid:
                        has_clause_break = True
                        break
            if has_clause_break:
                continue

            # Reject if VERB is jawab syart of a conditional clause
            has_syart_child = any(
                _base_deprel(str(c.get("deprel") or "")) == "advcl"
                and int(c.get("id") or 0) < hid
                and (
                    str(c.get("upos") or "").upper() == "VERB"
                    or _subtree_has_norm_token(int(c.get("id") or 0), children_of, by_id, _TAQDIM_CONDITIONAL_PARTICLES | {"ان", "من", "ما"})
                )
                for c in children_of.get(hid, [])
            )
            if has_syart_child:
                continue
            has_preverbal_syart = False
            clause_start_idx = 0
            for idx_t, tok in enumerate(words):
                tid = int(tok.get("id") or 0)
                if tid >= hid:
                    break
                if any(ch in (".", "؛", "؟", "!") for ch in str(tok.get("text") or "")):
                    clause_start_idx = idx_t + 1
            seen_syart_opener = False
            for tok in words[clause_start_idx:]:
                tid = int(tok.get("id") or 0)
                if tid >= hid:
                    break
                t_raw_no_h = _HARAKAT_TATWIL_RE.sub("", str(tok.get("text") or "")).strip()
                t_norm = normalize_arabic_token(t_raw_no_h)
                t_upos = str(tok.get("upos") or "").upper()
                t_dep = _base_deprel(str(tok.get("deprel") or ""))
                t_unclitic = t_norm[1:] if len(t_norm) >= 3 and t_norm[0] in ("و", "ف") else t_norm
                if t_norm in _TAQDIM_CONDITIONAL_PARTICLES or t_unclitic in _TAQDIM_CONDITIONAL_PARTICLES:
                    has_preverbal_syart = True
                    break
                if (
                    t_raw_no_h in ("إن", "وإن", "فإن", "لئن")
                    and t_upos in ("SCONJ", "CCONJ", "PART")
                    and not _SYART_EXCLUDED_INNA_RE.match(t_raw_no_h)
                ):
                    has_preverbal_syart = True
                    break
                if (
                    (t_norm in ("من", "ما", "ان") or t_unclitic in ("من", "ما", "ان"))
                    and t_upos != "ADP"
                    and t_dep != "case"
                    and not str(tok.get("text") or "").startswith(("مِ", "ومِ", "فمِ"))
                    and t_raw_no_h not in ("أن", "بأن", "لأن", "كأن", "فأن", "وأن")
                    and not _SYART_EXCLUDED_INNA_RE.match(t_raw_no_h)
                ):
                    seen_syart_opener = True
                elif seen_syart_opener and t_upos == "VERB":
                    has_preverbal_syart = True
                    break
            if has_preverbal_syart:
                continue
            head_idx = idx_map.get(hid)
            prev_head_tok = words[head_idx - 1] if head_idx is not None and head_idx > 0 else None
            has_fa_jawab = (
                (prev_head_tok is not None and normalize_arabic_token(str(prev_head_tok.get("text") or "")) == "ف" and str(prev_head_tok.get("upos") or "").upper() in ("CCONJ", "SCONJ", "PART"))
                or (head_raw_norm.startswith("ف") and len(head_raw_norm) >= 3 and not head_norm.startswith("ف"))
            )
            if has_fa_jawab and any(int(t.get("id") or 0) < wid and str(t.get("upos") or "").upper() == "VERB" for t in words):
                continue

            # Reject proper names misparsed as VERB (e.g. أحمد عارف حكمت) and title/rubric phrases (شيخ الإسلام / في الاصطلاح:)
            if head_raw_norm in _TAQDIM_PROPER_NAME_VERB_AMBIGUOUS:
                near_prev = [t for t in words if 0 < hid - int(t.get("id") or 0) <= 3]
                if any(
                    str(t.get("upos") or "").upper() == "PROPN"
                    or normalize_arabic_token(str(t.get("text") or "")) in _TAQDIM_PERSON_CONTEXT_TOKENS
                    for t in near_prev
                ):
                    continue

            # Exclude discourse transition phrases (وبهذا، ولهذا، وعلى هذا، وبعد، ومن ثم...) & title/rubric phrases
            phrase_tokens = sorted(
                [
                    c
                    for c in children_of.get(wid, [])
                    if _base_deprel(str(c.get("deprel") or "")) in ("case", "cc", "fixed", "det", "nmod", "flat", "amod")
                    and int(c.get("id") or 0) < hid
                ]
                + [w],
                key=lambda tok: int(tok.get("id") or 0),
            )
            phrase_norms = [normalize_arabic_token(str(tok.get("text") or "")) for tok in phrase_tokens]
            joined_space = " ".join(p for p in phrase_norms if p)
            joined_tight = "".join(p for p in phrase_norms if p)
            unclitic_dep = dep_norm[1:] if len(dep_norm) >= 3 and dep_norm[0] in ("و", "ف") else dep_norm
            unclitic_space = joined_space[1:].strip() if len(joined_space) >= 4 and joined_space[0] in ("و", "ف") else joined_space
            min_sub = min((int(tok.get("id") or hid) for tok in phrase_tokens), default=wid)
            preverbal_window = " ".join(
                normalize_arabic_token(str(t.get("text") or ""))
                for t in words
                if min_sub <= int(t.get("id") or 0) < hid and str(t.get("upos") or "").upper() not in ("PUNCT", "SYM")
            )
            if (
                dep_norm in _TAQDIM_TRANSITION_STOPLIST
                or unclitic_dep in _TAQDIM_TRANSITION_STOPLIST
                or joined_space in _TAQDIM_TRANSITION_STOPLIST
                or joined_tight in _TAQDIM_TRANSITION_STOPLIST
                or unclitic_space in _TAQDIM_TRANSITION_STOPLIST
                or any(ph in joined_space or ph in preverbal_window for ph in _TAQDIM_TITLE_OR_RUBRIC_PHRASES)
            ):
                continue
            if dep == "obj" and w_upos == "PROPN" and "Case=Acc" not in str(w.get("feats") or ""):
                adj_person = any(
                    0 < hid - int(t.get("id") or 0) <= 3
                    and int(t.get("id") or 0) != wid
                    and (
                        str(t.get("upos") or "").upper() == "PROPN"
                        or normalize_arabic_token(str(t.get("text") or "")) in _TAQDIM_PERSON_CONTEXT_TOKENS
                    )
                    for t in words
                )
                if adj_person:
                    continue

            # Verify linear character order when available in Stanza output
            w_sc = w.get("start_char")
            h_sc = head.get("start_char")
            if isinstance(w_sc, int) and isinstance(h_sc, int) and w_sc >= h_sc:
                continue
            if dep == "obj":
                hits.append(
                    {
                        "type": "taqdim",
                        "subtype": "obj_before_verb",
                        "trigger": f"{w.get('text', '')} -> {head.get('text', '')}",
                    }
                )
                break
            if dep == "obl":
                # Verify obl heads directly on the main VERB (root or conj of root), not subordinate clauses
                head_parent = by_id.get(int(head.get("head") or 0))
                is_main_verb = (
                    head_dep == "root"
                    or int(head.get("head") or 0) == 0
                    or (head_dep == "conj" and head_parent is not None and _base_deprel(str(head_parent.get("deprel") or "")) == "root")
                )
                if not is_main_verb:
                    continue
                # Reject obl_before_verb if dependent or any token in fronted phrase has POS VERB (e.g. على تعمل ... لم يقع)
                if w_upos == "VERB" or any(
                    str(pt.get("upos") or "").upper() == "VERB" for pt in phrase_tokens
                ):
                    continue
                # Reject distant obl_before_verb when head verb is negated (لم/لن/لا between w and head) with >= 3 intervening tokens
                w_idx = idx_map.get(wid)
                h_idx_obl = idx_map.get(hid)
                if w_idx is not None and h_idx_obl is not None and (h_idx_obl - w_idx) >= 4:
                    if any(
                        normalize_arabic_token(str(words[k].get("text") or "")) in ("لم", "لن", "لا")
                        for k in range(w_idx + 1, h_idx_obl)
                    ):
                        continue
                # Reject obl_before_verb if immediately preceded by conditional particle (من / إن / إذا / لو / متى)
                prev_obl_tok = words[w_idx - 1] if w_idx is not None and w_idx > 0 else None
                if prev_obl_tok is not None:
                    po_raw = _HARAKAT_TATWIL_RE.sub("", str(prev_obl_tok.get("text") or "")).strip()
                    po_norm = normalize_arabic_token(po_raw)
                    po_uncl = po_norm[1:] if len(po_norm) >= 3 and po_norm[0] in ("و", "ف") else po_norm
                    if (
                        po_norm in _OBL_SYART_PRECEDING
                        or po_uncl in _OBL_SYART_PRECEDING
                        or po_raw in ("إن", "وإن", "فإن", "لئن", "ان", "وان", "فان")
                    ):
                        continue
                # Require explicit jar preposition (بـ/لـ/في/على/عن/إلى/من/مع/عند/بعد/قبل) OR accusative tanwin / zharf
                has_jar_case = False
                for c in children_of.get(wid, []):
                    if _base_deprel(str(c.get("deprel") or "")) == "case":
                        c_norm = normalize_arabic_token(str(c.get("text") or ""))
                        c_uncl = c_norm[1:] if len(c_norm) >= 3 and c_norm[0] in ("و", "ف") else c_norm
                        if c_norm in _OBL_JAR_PREPOSITIONS or c_uncl in _OBL_JAR_PREPOSITIONS:
                            has_jar_case = True
                            break
                w_raw_no_h = _HARAKAT_TATWIL_RE.sub("", w_raw_txt).strip()
                has_attached_jar = (
                    (w_raw_no_h.startswith(("بال", "لل", "وبال", "فبال", "ولل", "فلل")) and len(w_raw_no_h) >= 4)
                    or (prev_obl_tok is not None and normalize_arabic_token(str(prev_obl_tok.get("text") or "")) in _OBL_JAR_PREPOSITIONS)
                )
                has_tanwin_or_zarf = ("\u064b" in w_raw_txt) or (dep_norm in _OBL_MANSUB_ZARF_WORDS)
                if has_jar_case or has_attached_jar or has_tanwin_or_zarf:
                    hits.append(
                        {
                            "type": "taqdim",
                            "subtype": "obl_before_verb",
                            "trigger": f"{w.get('text', '')} -> {head.get('text', '')}",
                        }
                    )
                    break

    return hits


def profile_parsed_sentences(
    parsed_sentences: Sequence[Dict[str, Any]],
    group_by: str = DEFAULT_GROUP_BY,
    extract_constructions: Sequence[str] = VALID_CONSTRUCTIONS,
    max_examples_per_construction: int = 200,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate UD syntax metrics per group and extract cited Nahwu constructions."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ps in parsed_sentences:
        grouped[resolve_group_key(ps, group_by)].append(ps)

    profile_rows: List[Dict[str, Any]] = []
    # Stratified per-group buckets so constructions.jsonl is evenly balanced across all books/groups
    constructions_by_type_group: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    construction_type_counts: Counter[str] = Counter()
    global_jumlah: Counter[str] = Counter()
    global_mdds: List[float] = []
    global_depths: List[int] = []
    global_ud_rels: Counter[str] = Counter()

    def _sort_key(g: str) -> Tuple[int, str]:
        if group_by == "century":
            m = re.match(r"^(\d+)H$", g)
            return (int(m.group(1)), g) if m else (9999, g)
        return (0, g)

    for g_key in sorted(grouped.keys(), key=_sort_key):
        items = grouped[g_key]
        j_counts: Counter[str] = Counter()
        mdds: List[float] = []
        depths: List[int] = []
        ud_counts: Counter[str] = Counter()
        total_dep_tokens = 0
        c_counts: Counter[str] = Counter()

        for item in items:
            words = item.get("words") or []
            if not words:
                continue
            j_type = classify_jumlah_type(words)
            j_counts[j_type] += 1
            global_jumlah[j_type] += 1

            mdd = compute_sentence_mdd(words)
            depth = compute_tree_depth(words)
            mdds.append(mdd)
            depths.append(depth)
            global_mdds.append(mdd)
            global_depths.append(depth)

            for w in words:
                if str(w.get("upos") or "").upper() in ("PUNCT", "SYM"):
                    continue
                rel = _base_deprel(str(w.get("deprel") or ""))
                if rel:
                    ud_counts[rel] += 1
                    global_ud_rels[rel] += 1
                    total_dep_tokens += 1

            hits = detect_constructions(
                words,
                enabled=extract_constructions,
                raw_sentence=str(item.get("text") or ""),
            )
            for h in hits:
                ctype = h["type"]
                c_counts[ctype] += 1
                constructions_by_type_group[ctype][g_key].append(
                    {
                        "construction_type": ctype,
                        "subtype": h.get("subtype", ""),
                        "trigger": h.get("trigger", ""),
                        "group_key": g_key,
                        "book_title": item.get("book_title", ""),
                        "author": item.get("author", ""),
                        "century_h": item.get("century_h"),
                        "volume": item.get("volume"),
                        "page": item.get("page"),
                        "citation": item.get("citation", ""),
                        "sentence": item.get("text", ""),
                    }
                )

        n_sent = max(1, sum(j_counts.values()))
        n_classified = j_counts["filiyyah"] + j_counts["ismiyyah"]
        filiyyah_ratio = round(j_counts["filiyyah"] / n_classified, 4) if n_classified > 0 else 0.0
        ismiyyah_ratio = round(j_counts["ismiyyah"] / n_classified, 4) if n_classified > 0 else 0.0
        denom_tok = max(1, total_dep_tokens)

        row: Dict[str, Any] = {
            "group_key": g_key,
            "sentences_parsed": sum(j_counts.values()),
            "filiyyah_count": j_counts["filiyyah"],
            "ismiyyah_count": j_counts["ismiyyah"],
            "other_clause_count": j_counts["other"],
            "filiyyah_ratio": filiyyah_ratio,
            "ismiyyah_ratio": ismiyyah_ratio,
            "mean_mdd": round(float(np.mean(mdds)), 4) if mdds else 0.0,
            "mean_tree_depth": round(float(np.mean(depths)), 4) if depths else 0.0,
            "taqdim_count": c_counts["taqdim"],
            "taqdim_rate": round(c_counts["taqdim"] / n_sent, 4),
            "syart_count": c_counts["syart"],
            "hal_count": c_counts["hal"],
            "istithna_count": c_counts["istithna"],
        }
        for rel in TRACKED_UD_RELS:
            row[f"ud_{rel}_count"] = ud_counts[rel]
            row[f"ud_{rel}_ratio"] = round(ud_counts[rel] / denom_tok, 4)
        profile_rows.append(row)

    # Round-robin stratified selection across group_keys up to max_examples_per_construction per type
    constructions_out: List[Dict[str, Any]] = []
    for ctype in sorted(constructions_by_type_group.keys()):
        g_buckets = constructions_by_type_group[ctype]
        g_keys = sorted(g_buckets.keys(), key=_sort_key)
        cursors = {gk: 0 for gk in g_keys}
        taken = 0
        while taken < max_examples_per_construction:
            progressed = False
            for gk in g_keys:
                if taken >= max_examples_per_construction:
                    break
                cur = cursors[gk]
                if cur < len(g_buckets[gk]):
                    constructions_out.append(g_buckets[gk][cur])
                    cursors[gk] = cur + 1
                    taken += 1
                    progressed = True
            if not progressed:
                break
        construction_type_counts[ctype] = taken

    total_classified = global_jumlah["filiyyah"] + global_jumlah["ismiyyah"]
    summary = {
        "group_by": group_by,
        "groups_count": len(profile_rows),
        "total_sentences_parsed": sum(global_jumlah.values()),
        "global_filiyyah_ratio": round(global_jumlah["filiyyah"] / total_classified, 4) if total_classified > 0 else 0.0,
        "global_ismiyyah_ratio": round(global_jumlah["ismiyyah"] / total_classified, 4) if total_classified > 0 else 0.0,
        "global_mean_mdd": round(float(np.mean(global_mdds)), 4) if global_mdds else 0.0,
        "global_mean_tree_depth": round(float(np.mean(global_depths)), 4) if global_depths else 0.0,
        "global_ud_top_rels": dict(global_ud_rels.most_common(12)),
        "constructions_extracted": dict(construction_type_counts),
        "groups": profile_rows,
    }
    return profile_rows, constructions_out, summary


_STANZA_WORKER = r'''
import json
import os
import re
import sys
from pathlib import Path
import stanza

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
stanza_dir = cfg.get("stanza_dir")
if stanza_dir:
    os.environ["STANZA_RESOURCES_DIR"] = stanza_dir

sentences = json.loads(Path(cfg["sent_path"]).read_text(encoding="utf-8"))
batch_size = max(1, int(cfg.get("batch_size") or 32))

try:
    nlp = stanza.Pipeline(
        "ar",
        package="padt",
        processors="tokenize,pos,lemma,depparse",
        dir=stanza_dir or None,
        tokenize_no_ssplit=True,
        pos_batch_size=batch_size * 8,
        depparse_batch_size=batch_size * 8,
        verbose=False,
    )
except Exception:
    stanza.download("ar", package="padt", model_dir=stanza_dir or None, verbose=False)
    nlp = stanza.Pipeline(
        "ar",
        package="padt",
        processors="tokenize,pos,lemma,depparse",
        dir=stanza_dir or None,
        tokenize_no_ssplit=True,
        pos_batch_size=batch_size * 8,
        depparse_batch_size=batch_size * 8,
        verbose=False,
    )

_TASHKIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_FOOTNOTE_DIGIT_RE = re.compile(r"(?<=[\u0600-\u065F\u066A-\u06FF])[\u0660-\u0669]+")

parsed_out = []
for start in range(0, len(sentences), batch_size):
    batch = sentences[start : start + batch_size]
    # Strip Shamela attached footnotes + tashkil before Stanza PADT (MSA-trained MWT splitter corrupts vocalized tokens)
    joined = "\n\n".join(
        _TASHKIL_RE.sub("", _FOOTNOTE_DIGIT_RE.sub("", s["text"].replace("\n", " ")))
        for s in batch
    )
    doc = nlp(joined)
    for item, sent_obj in zip(batch, doc.sentences):
        words = [
            {
                "id": int(w.id),
                "text": str(w.text),
                "lemma": str(w.lemma or w.text),
                "upos": str(w.upos or "X"),
                "feats": str(w.feats or ""),
                "head": int(w.head),
                "deprel": str(w.deprel or "dep"),
                "start_char": int(w.start_char) if getattr(w, "start_char", None) is not None else None,
                "end_char": int(w.end_char) if getattr(w, "end_char", None) is not None else None,
            }
            for w in sent_obj.words
        ]
        parsed_out.append({**item, "words": words})

Path(cfg["out_json"]).write_text(json.dumps(parsed_out, ensure_ascii=False), encoding="utf-8")
'''


def _parse_sentences_stanza_gpu(
    sentences: List[Dict[str, Any]],
    batch_size: int,
    stanza_cache_dir: Path,
) -> List[Dict[str, Any]]:
    if not sentences:
        return []

    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_morphology_semantics.txt")
    py_bin = ensure_recipe_venv(
        "lab_morphology_semantics",
        packages=[
            "stanza",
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
        worker_py = tdir / "nahwu_stanza_worker.py"
        worker_py.write_text(_STANZA_WORKER, encoding="utf-8")
        sent_path = tdir / "sentences.json"
        sent_path.write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
        out_json = tdir / "parsed.json"
        cfg_path = tdir / "cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "stanza_dir": str(stanza_cache_dir),
                    "sent_path": str(sent_path),
                    "out_json": str(out_json),
                    "batch_size": batch_size,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run([str(py_bin), str(worker_py), str(cfg_path)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-3000:]
            raise RuntimeError(f"Meja G Stanza UD parsing gagal (exit {res.returncode}):\n{tail}")
        return json.loads(out_json.read_text(encoding="utf-8"))


def _write_parquet(rows: List[Dict[str, Any]], path: Path) -> bool:
    safe_rows = rows or [
        {
            "group_key": "",
            "sentences_parsed": 0,
            "filiyyah_count": 0,
            "ismiyyah_count": 0,
            "other_clause_count": 0,
            "filiyyah_ratio": 0.0,
            "ismiyyah_ratio": 0.0,
            "mean_mdd": 0.0,
            "mean_tree_depth": 0.0,
            "taqdim_count": 0,
            "taqdim_rate": 0.0,
            "syart_count": 0,
            "hal_count": 0,
            "istithna_count": 0,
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


def _render_syntax_chart(
    profile_rows: List[Dict[str, Any]],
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
        log_plot_failure("lab_nahwu_syntax_profiler.import_matplotlib", exc, report_progress=report_progress)
        return None

    try:
        configure_arabic_matplotlib(cache_dir=cache_dir)
        top_rows = profile_rows[:12]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=200)

        if top_rows:
            labels = [ar(str(r["group_key"]), max_len=28) for r in top_rows]
            y_pos = np.arange(len(labels))
            fi_vals = [float(r["filiyyah_ratio"]) * 100.0 for r in top_rows]
            is_vals = [float(r["ismiyyah_ratio"]) * 100.0 for r in top_rows]

            axes[0].barh(y_pos, fi_vals, color="#2563eb", label=ar("Jumlah Fi'liyyah (%)"))
            axes[0].barh(y_pos, is_vals, left=fi_vals, color="#f59e0b", label=ar("Jumlah Ismiyyah (%)"))
            axes[0].set_yticks(y_pos)
            axes[0].set_yticklabels(labels, fontsize=10)
            axes[0].invert_yaxis()
            axes[0].set_xlim(0, 100)
            axes[0].set_xlabel(ar("Percentage (%)"), fontsize=10)
            axes[0].set_title(ar("Jumlah Fi'liyyah vs Ismiyyah"), fontsize=11, fontweight="bold")
            axes[0].legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
                ncol=2,
                fontsize=10,
                frameon=True,
            )

            mdd_vals = [float(r["mean_mdd"]) for r in top_rows]
            depth_vals = [float(r["mean_tree_depth"]) for r in top_rows]
            width = 0.36
            axes[1].barh(y_pos - width / 2, mdd_vals, height=width, color="#0d9488", label=ar("Mean Dependency Distance (MDD)"))
            axes[1].barh(y_pos + width / 2, depth_vals, height=width, color="#7c3aed", label=ar("Mean Tree Depth"))
            axes[1].set_yticks(y_pos)
            axes[1].set_yticklabels(labels, fontsize=10)
            axes[1].invert_yaxis()
            axes[1].set_xlabel(ar("Syntactic Complexity Score"), fontsize=10)
            axes[1].set_title(ar("MDD & Tree Depth Comparison"), fontsize=11, fontweight="bold")
            axes[1].legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
                ncol=2,
                fontsize=10,
                frameon=True,
            )
        else:
            axes[0].text(0.5, 0.5, ar("No sentences parsed"), ha="center", va="center", fontsize=10)
            axes[1].text(0.5, 0.5, ar("No sentences parsed"), ha="center", va="center", fontsize=10)

        try:
            fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
        except TypeError:
            fig.tight_layout()
        return save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            dpi=200,
            pad_inches=0.25,
            stage="lab_nahwu_syntax_profiler.savefig",
            report_progress=report_progress,
        )
    except Exception as exc:
        log_plot_failure("lab_nahwu_syntax_profiler._render_syntax_chart", exc, report_progress=report_progress)
        return None


def run(
    ctx: Any,
    parse_fn: Optional[Callable[[List[Dict[str, Any]], int, Path], List[Dict[str, Any]]]] = None,
) -> None:
    max_sentences = max(1, min(50_000, int(ctx.params.get("max_sentences_per_book") or DEFAULT_MAX_SENTENCES_PER_BOOK)))
    group_by = str(ctx.params.get("group_by") or DEFAULT_GROUP_BY).lower().strip()
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"group_by tidak valid: '{group_by}'. Pilihan: {', '.join(VALID_GROUP_BY)}.")

    raw_constructions = ctx.params.get("extract_constructions")
    if raw_constructions is None:
        extract_constructions = list(VALID_CONSTRUCTIONS)
    else:
        if not isinstance(raw_constructions, list) or not raw_constructions:
            raise ValueError(f"extract_constructions harus berupa array non-kosong dari: {', '.join(VALID_CONSTRUCTIONS)}.")
        extract_constructions = [str(c).lower().strip() for c in raw_constructions]
        invalid = [c for c in extract_constructions if c not in VALID_CONSTRUCTIONS]
        if invalid:
            raise ValueError(f"extract_constructions mengandung nilai tidak valid: {', '.join(invalid)}.")

    raw_skip_fm = ctx.params.get("skip_frontmatter")
    skip_frontmatter = True if raw_skip_fm is None else bool(raw_skip_fm)

    req_batch = ctx.params.get("batch_size")
    batch_size = resolve_vram_batch_size(int(req_batch) if req_batch is not None else None)

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat dan memecah kalimat korpus Arab untuk profil sintaksis Meja G...")
    sentences = load_corpus_sentences(
        Path(ctx.input_dir),
        max_sentences_per_book=max_sentences,
        skip_frontmatter=skip_frontmatter,
    )
    if not sentences:
        raise FileNotFoundError("Tidak ada kalimat korpus Arab ditemukan pada drive_input.")

    stanza_cache_dir = Path(ctx.cache_dir) / "stanza"
    stanza_cache_dir.mkdir(parents=True, exist_ok=True)
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(18, "Menyinkronkan cache Stanza Arabic UD (PADT) dari Google Drive...")
        ctx.drive_io.sync_cache_bundle("stanza_ar_padt", stanza_cache_dir)

    ctx.report_progress(35, f"Menjalankan Stanza Arabic UD (padt) batch_size={batch_size} pada {len(sentences)} kalimat...")
    parser = parse_fn or _parse_sentences_stanza_gpu
    parsed_sentences = parser(sentences, batch_size, stanza_cache_dir)

    ctx.report_progress(72, f"Menghitung profil Nahwu (Fi'liyyah/Ismiyyah, MDD, Taqdim, Konstruksi) group_by={group_by}...")
    profile_rows, constructions_out, summary = profile_parsed_sentences(
        parsed_sentences,
        group_by=group_by,
        extract_constructions=extract_constructions,
    )

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_ok = _write_parquet(profile_rows, out_dir / "syntax_profile.parquet")
    summary["batch_size"] = batch_size
    summary["max_sentences_per_book"] = max_sentences
    summary["skip_frontmatter"] = skip_frontmatter
    summary["extract_constructions"] = extract_constructions
    summary["parquet_native"] = parquet_ok

    with (out_dir / "constructions.jsonl").open("w", encoding="utf-8") as fh:
        for rec in constructions_out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    (out_dir / "syntax_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ctx.report_progress(85, "Merender grafik komparatif sintaksis & laporan PDF Meja G...")
    chart_path = _render_syntax_chart(
        profile_rows,
        out_dir,
        cache_dir=Path(ctx.cache_dir),
        report_progress=ctx.report_progress,
    )

    ce_map = summary.get("constructions_extracted") or {}
    ce_formatted = (
        ", ".join(f"{k}={ce_map[k]}" for k in sorted(ce_map.keys()))
        if isinstance(ce_map, dict) and ce_map
        else "none"
    )
    highlights: List[str] = [
        f"Parsed {summary['total_sentences_parsed']} Arabic sentences across {summary['groups_count']} groups (group_by={group_by}, batch_size={batch_size}).",
        f"Global clause ratio: Jumlah Fi'liyyah {summary['global_filiyyah_ratio']:.1%} vs Jumlah Ismiyyah {summary['global_ismiyyah_ratio']:.1%}.",
        f"Global syntactic complexity: Mean MDD={summary['global_mean_mdd']:.3f}, Mean Tree Depth={summary['global_mean_tree_depth']:.2f}.",
        f"Extracted constructions: {ce_formatted}.",
    ]
    selected_samples = _select_balanced_construction_samples(constructions_out, VALID_CONSTRUCTIONS, max_total=12)
    sample_lines: List[str] = []
    for c in selected_samples:
        sample_lines.extend(format_cited_construction_pdf_lines(c))
    md_sample_lines = [
        f"- [{c['construction_type']}/{c['subtype']}] {c['citation']} ({c['trigger']}): {c['sentence'][:150]}"
        for c in selected_samples[:5]
    ]

    render_report_pdf(
        out_dir,
        title="Meja G — Nahwu Syntax Profiler & UD Construction Analysis",
        sections=[
            (
                "Syntactic Profile Summary", "\n".join(highlights)),
            ("Cited Nahwu Constructions (Syart / Hal / Istithna / Taqdim)", "\n".join(sample_lines) or "No constructions matched."),
        ],
        image_paths=[chart_path] if chart_path else None,
        image_captions={"preview_chart.png": "Figure 1: Meja G — Arabic Syntactic Profile (Fi'liyyah/Ismiyyah, MDD, Constructions)"},
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
    )

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if stanza_cache_dir.exists() and any(stanza_cache_dir.rglob("*")):
            ctx.drive_io.upload_cache_bundle_atomic("stanza_ar_padt", stanza_cache_dir)

    write_summary_markdown(
        out_dir,
        title="Meja G — Nahwu Syntax Profiler (Stanza Arabic UD PADT)",
        metadata={
            "group_by": group_by,
            "max_sentences_per_book": max_sentences,
            "skip_frontmatter": skip_frontmatter,
            "batch_size": batch_size,
            "extract_constructions": extract_constructions,
            "total_sentences_parsed": summary["total_sentences_parsed"],
            "global_filiyyah_ratio": summary["global_filiyyah_ratio"],
            "global_ismiyyah_ratio": summary["global_ismiyyah_ratio"],
            "global_mean_mdd": summary["global_mean_mdd"],
        },
        highlights=highlights + md_sample_lines,
    )
    ctx.report_progress(96, "Meja G (lab_nahwu_syntax_profiler) selesai.")
