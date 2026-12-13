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
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from corpus_loader import load_corpus_records
from reporting import (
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
        "في", "من", "الي", "علي", "عن", "مع", "ان", "انما", "او", "ام", "بل", "ثم",
        "قد", "لقد", "كان", "كانت", "يكون", "قال", "قالت", "يقول", "هذا", "هذه",
        "ذلك", "تلك", "الذي", "التي", "الذين", "وهو", "وهي", "وهم", "فان", "وان",
        "وما", "فما", "ولا", "فلا", "كما", "لما", "اذا", "اذ", "حيث", "بين", "عند",
        "بعد", "قبل", "غير", "كل", "بعض", "ليس", "ليست", "حتي", "نحو", "مثل", "فقد",
        "وقد", "عليك", "عليه", "عليهم", "منه", "منها", "منهم", "فيه", "فيها", "فيهم",
        "له", "لها", "لهم", "به", "بها", "بهم", "التي", "الذي", "كانوا", "يكونوا",
    }
)

_NEGATION_PARTICLES = frozenset({"لا", "لم", "لن", "ليس", "ليست", "غير", "بلا", "دون"})
_CLAUSE_INITIAL_PARTICLES = frozenset({"و", "ف", "ثم", "بل", "لكن", "ولكن"})
_HIGH_HOMOGRAPH_ANTONYM_PAIRS = frozenset(
    {
        frozenset({"ذكر", "انثي"}),
        frozenset({"قديم", "حديث"}),
    }
)
_POETRY_LINE_RE = re.compile(r"(?:\.{3,}|\*{3,}|\t{2,}|={3,}|//\s*من\s+)")
_SAJ_INFLECTIONAL_1CHAR = frozenset({"ا", "ي", "و", "ه", "ت", "ن", "م", "ك"})
_SAJ_PRONOMINAL_2CHAR = frozenset({"ها", "هم", "هن", "كم", "نا", "تم", "تن", "ون", "ين"})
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
    ("rich_poor", ("غني", "اغنياء", "ثراء", "يسار", "كثرة", "كثير", "كثيرا", "زيادة", "ربح", "نفع"), ("فقر", "فقير", "فقراء", "فاقة", "قلة", "قليل", "قليلا", "نقص", "خسارة", "ضر")),
    ("high_low", ("سماء", "علو", "عالي", "اعلي", "رفعة", "صعود", "عز", "عزة", "كبير", "عظيم"), ("ارض", "سفل", "سافل", "اسفل", "ضعة", "هبوط", "ذل", "ذلة", "صغير", "حقير")),
    ("open_hidden", ("ظاهر", "علان", "علانية", "جهر", "بادي", "مكشوف", "شهادة"), ("باطن", "سر", "اسرار", "خفي", "خفاء", "مكتوم", "غيب")),
    ("near_far", ("قريب", "قرب", "دنو", "وصل", "وصال", "اجتماع", "جمع", "اقبال", "دخول"), ("بعيد", "ابعد", "تباعد", "تبتعد", "ناي", "فصل", "هجر", "فراق", "تفريق", "ادبار", "خروج")),
    ("start_end", ("اول", "بداية", "مبدا", "قديم", "تقديم", "سابق"), ("اخر", "نهاية", "ختام", "حديث", "تاخير", "لاحق")),
    ("awake_sleep", ("يقظة", "ايقاظ", "يقظان", "سهر", "قيام", "حركة"), ("نوم", "رقود", "راقد", "نائم", "سبات", "قعود", "سكون")),
    ("give_withhold", ("اعطي", "عطاء", "كرم", "جود", "انفاق", "سخاء", "احل", "يحل", "حلال"), ("منع", "بخل", "امساك", "شح", "حرم", "يحرم", "حرام")),
    ("peace_war", ("سلم", "سلام", "امن", "امان", "رجاء", "امل", "رفق", "عدل", "محبة", "حب", "صديق"), ("حرب", "قتال", "خوف", "فزع", "ياس", "قنوط", "عنف", "ظلم", "بغض", "كره", "عدو")),
    ("ease_hardship", ("يسر", "سهل", "رخاء", "سعة", "فرج", "صحة", "قوة", "شباب"), ("عسر", "صعب", "شدة", "ضيق", "كرب", "مرض", "ضعف", "شيب")),
    ("reward_punish", ("جنة", "ثواب", "اجر", "مدح", "حمد", "طاعة", "دنيا", "ذكر"), ("نار", "عقاب", "وزر", "ذم", "هجاء", "معصية", "اخرة", "انثي")),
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


def strip_light_affixes(token: str) -> str:
    """Lightly strip Arabic definite article and single-letter proclitics/enclitics for lexical matching."""
    w = normalize_arabic(token)
    if len(w) <= 2:
        return w
    # Strip conjunction/preposition proclitics before 'ال' or stem
    for pref in ("وال", "فال", "بال", "كال", "لل", "فل", "ول"):
        if w.startswith(pref) and len(w) - len(pref) >= 3:
            w = w[len(pref) :]
            break
    else:
        if w.startswith("ال") and len(w) >= 5:
            w = w[2:]
        elif len(w) >= 4 and w[0] in ("و", "ف", "ب", "ل", "ك") and w not in _ANTONYM_AXIS_MAP:
            cand = w[1:]
            if cand in _ANTONYM_AXIS_MAP or (cand.startswith("ال") and len(cand) >= 5):
                w = cand[2:] if cand.startswith("ال") and len(cand) >= 5 else cand

    # Strip common possessive/object pronominal suffixes if stem remains >= 3
    if w not in _ANTONYM_AXIS_MAP:
        for suf in ("هم", "هن", "كم", "كن", "نا", "ها", "ون", "ين", "ان", "وا", "تم", "تن"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                cand = w[: -len(suf)]
                if cand in _ANTONYM_AXIS_MAP or len(cand) >= 3:
                    w = cand
                    break
        if w not in _ANTONYM_AXIS_MAP and len(w) >= 4 and w[-1] in ("ه", "ك", "ي", "ا", "ت"):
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
    """Extract phonological clause-final rhyme signature (rawiyy + optional preceding mad)."""
    w = normalize_arabic(word)
    if len(w) < 2:
        return ""
    # Normalize final ta marbutah / ha for classical prose rhyme equivalence
    if w.endswith("ة"):
        w = w[:-1] + "ه"
    # Strip trailing tanwin-alif (e.g., قليلا -> قليل) while keeping genuine -اء / -ا stems
    if len(w) >= 4 and w.endswith("ا") and w[-2] not in ("ء", "ا", "و", "ي"):
        w = w[:-1]
    if len(w) >= 3 and w[-2] in ("ا", "و", "ي"):
        return w[-2:]
    return w[-2:] if len(w) >= 2 else w


def _filter_prose_lines_for_saj(text: str) -> str:
    """Exclude poetry verse lines (hemistich separators like `...`, `***`, `\t\t`) before prose Saj' analysis."""
    prose_lines: List[str] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if _POETRY_LINE_RE.search(s):
            continue
        prose_lines.append(s)
    return "\n".join(prose_lines)


def detect_saj(text: str, min_run: int = DEFAULT_MIN_SAJ_RUN) -> Dict[str, Any]:
    """Detect Saj' (rhymed prose fawashil) density and extract rhyming clause chains."""
    prose_text = _filter_prose_lines_for_saj(text)
    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(prose_text) if c.strip()]
    clauses: List[Tuple[str, str, str]] = []  # (clause_text, last_word_norm, rhyme_key)
    for cl in raw_clauses:
        words = tokenize_arabic_words(cl)
        if len(words) < 2:
            continue
        last_w = words[-1]
        rhyme = extract_fashilah_rhyme(last_w)
        if rhyme:
            clauses.append((cl, last_w, rhyme))

    total_clauses = len(clauses)
    if total_clauses < 2:
        return {"total_clauses": total_clauses, "rhymed_clauses": 0, "saj_density": 0.0, "chains": []}

    chains: List[Dict[str, Any]] = []
    rhymed_indices: set[int] = set()
    req_run = max(2, int(min_run))

    i = 0
    while i < total_clauses:
        j = i + 1
        rhyme_i = clauses[i][2]
        word_i = clauses[i][1]
        while j < total_clauses:
            rhyme_j = clauses[j][2]
            word_j = clauses[j][1]
            # Exact 2-char rhyme match (exclude pure pronominal suffix pairs like عليهم/منهم)
            exact_2 = rhyme_j == rhyme_i and not (
                rhyme_i in _SAJ_PRONOMINAL_2CHAR and word_i.endswith(rhyme_i) and word_j.endswith(rhyme_j)
            )
            # 1-consonant final rawiyy fallback: forbid weak letters & common inflectional/pronominal suffixes
            single_1 = (
                len(rhyme_i) >= 2
                and len(rhyme_j) >= 2
                and rhyme_i[-1] == rhyme_j[-1]
                and rhyme_i[-1] not in _SAJ_INFLECTIONAL_1CHAR
                and rhyme_i not in _SAJ_PRONOMINAL_2CHAR
                and rhyme_j not in _SAJ_PRONOMINAL_2CHAR
            )
            if exact_2 or single_1:
                j += 1
            else:
                break
        run_len = j - i
        if run_len >= req_run:
            distinct_endings = {clauses[k][1] for k in range(i, j)}
            if len(distinct_endings) >= 2:
                for k in range(i, j):
                    rhymed_indices.add(k)
                chains.append(
                    {
                        "rhyme": rhyme_i,
                        "length": run_len,
                        "end_words": [clauses[k][1] for k in range(i, j)],
                        "clauses": [clauses[k][0][:120] for k in range(i, j)],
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


def _strip_article_only(w: str) -> str:
    if w.startswith(("وال", "فال", "بال", "كال")) and len(w) >= 6:
        return w[3:]
    if w.startswith("ال") and len(w) >= 5:
        return w[2:]
    if len(w) >= 5 and w[0] in ("و", "ف"):
        return w[1:]
    return w


_RAW_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0671\u064B-\u065F\u0670]+")


def detect_jinas(text: str, window_size: int = 12) -> Dict[str, Any]:
    """Detect Jinas Tamm (homograph/paronomasia), Jinas Naqis (consonantal edit distance), and Jinas Qalb (anagram)."""
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s.strip()]
    tamm_hits: List[Dict[str, Any]] = []
    naqis_hits: List[Dict[str, Any]] = []
    lexical_repetition_count = 0
    seen_pairs: set[Tuple[str, str, str]] = set()

    for sent in sentences:
        raw_words = [m.group(0) for m in _RAW_ARABIC_WORD_RE.finditer(sent)]
        words = [normalize_arabic(rw) for rw in raw_words]
        if len(words) < 2:
            continue
        for idx, w1 in enumerate(words):
            if len(w1) < 3 or w1 in _ARABIC_STOPWORDS:
                continue
            s1 = _strip_article_only(w1)
            if len(s1) < 3 or s1 in _ARABIC_STOPWORDS:
                continue
            raw_w1 = raw_words[idx]

            end_j = min(len(words), idx + window_size + 1)
            for jdx in range(idx + 1, end_j):
                w2 = words[jdx]
                if len(w2) < 3 or w2 in _ARABIC_STOPWORDS:
                    continue
                s2 = _strip_article_only(w2)
                if len(s2) < 3 or s2 in _ARABIC_STOPWORDS:
                    continue
                raw_w2 = raw_words[jdx]

                pair_key = (min(s1, s2), max(s1, s2), sent[:40])
                if pair_key in seen_pairs:
                    continue

                # 1. Jinas Tamm: require morphological/article contrast (w1 != w2, e.g. الساعة / ساعة)
                # OR explicit harakat contrast (e.g. البِرّ / البُرّ). Plain identical repetition is tracked separately.
                if s1 == s2:
                    has_harakat_contrast = (
                        bool(_HARAKAT_TATWIL_RE.search(raw_w1))
                        and bool(_HARAKAT_TATWIL_RE.search(raw_w2))
                        and raw_w1 != raw_w2
                    )
                    if w1 == w2 and not has_harakat_contrast:
                        lexical_repetition_count += 1
                        continue
                    seen_pairs.add(pair_key)
                    tamm_hits.append(
                        {
                            "subtype": "jinas_tamm",
                            "word_a": raw_w1 if has_harakat_contrast else w1,
                            "word_b": raw_w2 if has_harakat_contrast else w2,
                            "edit_distance": 0,
                            "context": sent[:180],
                        }
                    )
                    continue

                # 2. Jinas Qalb (anagram of >= 4 consonants, e.g. صفائح / صحائف)
                if len(s1) == len(s2) and len(s1) >= 4 and sorted(s1) == sorted(s2) and s1 != s2:
                    seen_pairs.add(pair_key)
                    naqis_hits.append(
                        {
                            "subtype": "jinas_qalb",
                            "word_a": w1,
                            "word_b": w2,
                            "edit_distance": _levenshtein_distance(s1, s2),
                            "context": sent[:180],
                        }
                    )
                    continue

                # 3. Jinas Naqis: consonantal Levenshtein distance = 1 (len >= 3),
                # excluding trivial inflectional prefix/suffix and mudhara'ah conjugations (يقول / تقول)
                if abs(len(s1) - len(s2)) <= 1:
                    dist = _levenshtein_distance(s1, s2)
                    if dist == 1 and min(len(s1), len(s2)) >= 3:
                        # Exclude same-root mudhara'ah prefix alternation (ي/ت/ن/ا + identical stem)
                        if (
                            len(s1) == len(s2)
                            and len(s1) >= 4
                            and s1[1:] == s2[1:]
                            and s1[0] in _MUDHARAAH_PREFIXES
                            and s2[0] in _MUDHARAAH_PREFIXES
                        ):
                            continue
                        # Exclude single-letter conjunction prefix only (e.g., علم / وعلم)
                        if (s1[1:] == s2 and s1[0] in ("و", "ف", "ب", "ل", "ك")) or (
                            s2[1:] == s1 and s2[0] in ("و", "ف", "ب", "ل", "ك")
                        ):
                            continue
                        # Exclude trivial feminine/pronominal suffix only (e.g. عالم / عالمة)
                        if (s1[:-1] == s2 and s1[-1] in ("ة", "ه", "ا", "ي", "ت")) or (
                            s2[:-1] == s1 and s2[-1] in ("ة", "ه", "ا", "ي", "ت")
                        ):
                            continue
                        seen_pairs.add(pair_key)
                        naqis_hits.append(
                            {
                                "subtype": "jinas_naqis",
                                "word_a": w1,
                                "word_b": w2,
                                "edit_distance": dist,
                                "context": sent[:180],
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
    if w_norm in _ANTONYM_AXIS_MAP:
        ax, pole = _ANTONYM_AXIS_MAP[w_norm]
        return ax, pole, w_norm

    stem = strip_light_affixes(w_norm)
    if stem in _ANTONYM_AXIS_MAP:
        ax, pole = _ANTONYM_AXIS_MAP[stem]
        return ax, pole, stem

    # Check common Arabic verbal/nominal prefixes (ي/ت/ن/ا/م/أ) on 3-letter roots in lexicon
    if len(stem) >= 4 and stem[0] in ("ي", "ت", "ن", "ا", "م"):
        cand = stem[1:]
        if cand in _ANTONYM_AXIS_MAP:
            ax, pole = _ANTONYM_AXIS_MAP[cand]
            return ax, pole, cand
    return None


def detect_tibaq_and_muqabalah(text: str, max_window_words: int = 24) -> Dict[str, Any]:
    """Detect Tibaq Ijab (antonym pairs), Tibaq Salb (negation contrast), and Muqabalah (2+ paired contrasts)."""
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s.strip()]
    tibaq_hits: List[Dict[str, Any]] = []
    muqabalah_hits: List[Dict[str, Any]] = []
    axis_activation: Counter[str] = Counter()

    for sent in sentences:
        words = tokenize_arabic_words(sent)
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

        sent_pairs: List[Tuple[int, int, Dict[str, Any]]] = []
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
            axis_activation[ax] += 1
            pair_info = {
                "subtype": "tibaq_ijab",
                "axis": ax,
                "word_a": p_item[1],
                "word_b": n_item[1],
                "context": sent[:180],
            }
            sent_pairs.append((min(p_item[0], n_item[0]), max(p_item[0], n_item[0]), pair_info))
            tibaq_hits.append(pair_info)

        # 2. Tibaq Salb: same lexical stem appears both affirmed and negated within local window.
        # Exclude ambiguous mawshulah `ما` ("قال ما قال"); only allow `ما` at clause start.
        affirmed: Dict[str, Tuple[int, str]] = {}
        negated: Dict[str, Tuple[int, str]] = {}
        for idx, w in enumerate(words):
            if w in _NEGATION_PARTICLES or w == "ما":
                continue
            stem = strip_light_affixes(w)
            if len(stem) < 3 or stem in _ARABIC_STOPWORDS:
                continue
            prev_w = words[idx - 1] if idx > 0 else ""
            is_neg = prev_w in _NEGATION_PARTICLES
            if not is_neg and prev_w == "ما":
                prev2 = words[idx - 2] if idx > 1 else ""
                # Only treat `ما` as negation if clause-initial (not `verb ما verb` mawshulah)
                if idx == 1 or prev2 in _CLAUSE_INITIAL_PARTICLES:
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
            pair_info = {
                "subtype": "tibaq_salb",
                "axis": "polarity_negation",
                "word_a": a_w,
                "word_b": n_w,
                "context": sent[:180],
            }
            sent_pairs.append((min(a_idx, n_idx), max(a_idx, n_idx), pair_info))
            tibaq_hits.append(pair_info)

        # 3. Muqabalah: 2 or more distinct antonym/contrast pairs within the same local window
        if len(sent_pairs) >= 2:
            sent_pairs.sort(key=lambda t: t[0])
            lo_span = sent_pairs[0][0]
            hi_span = max(t[1] for t in sent_pairs)
            if hi_span - lo_span <= max_window_words:
                muqabalah_hits.append(
                    {
                        "subtype": "muqabalah",
                        "pair_count": len(sent_pairs),
                        "pairs": [(t[2]["word_a"], t[2]["word_b"]) for t in sent_pairs],
                        "context": sent[:220],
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


def analyze_passage_badi(text: str, min_saj_run: int = DEFAULT_MIN_SAJ_RUN) -> Dict[str, Any]:
    """Run all Layer (a) deterministic-phonological Badi' detectors on a single passage."""
    words = tokenize_arabic_words(text)
    word_count = len(words)
    saj = detect_saj(text, min_run=min_saj_run)
    jinas = detect_jinas(text)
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
            "items": {
                "type": "object",
                "properties": {
                    "majaz_type": {
                        "type": "string",
                        "enum": ["istiarah", "tasybih", "kinayah", "majaz_mursal"],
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
}

MAJAZ_SYSTEM_PROMPT = (
    "أنت عالم متخصص في علم البيان والبلاغة العربية (الاستعارة، التشبيه، الكناية، المجاز المرسل). "
    "استخرج الصور البيانية والمجازات الواضحة من النص العربي، وحدد نوع كل صورة بدقة: "
    "istiarah (استعارة)، tasybih (تشبيه)، kinayah (كناية)، أو majaz_mursal (مجاز مرسل)، "
    "مع ذكر العبارة، والمشبه والمشبه به إن وجدا، وشرح بلاغي موجز دقيق. "
    "أعد النتيجة بصيغة JSON مطابقة تماماً للمخطط دون أي نص إضافي."
)

MAJAZ_USER_TEMPLATE = (
    "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
    "النص:\n{text}\n\n"
    "استخرج الاستعارات والتشبيهات والكنايات الواردة في هذا النص بصيغة JSON."
)


def _run_majaz_vllm_stage(
    ctx: Any,
    pages: List[Dict[str, Any]],
    requested_model_id: Optional[str],
    vram_gb: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Run Layer (b) vLLM batch worker in /tmp/venv_vllm and map Majaz items by page_id."""
    profile = select_vllm_model_profile(vram_gb=vram_gb, requested_model_id=requested_model_id)
    constraints_path = resolve_constraints_path("vllm.txt")
    venv_python = ensure_vllm_venv(
        constraints_path=constraints_path,
        drive_io=getattr(ctx, "drive_io", None) if getattr(ctx, "cache_hf_to_drive", True) else None,
    )
    worker_script = resolve_worker_script_path("vllm_batch_worker.py")

    majaz_jsonl = ctx.output_dir / "_majaz_raw.jsonl"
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
        "max_tokens": 1024,
        "hf_home": str(ctx.cache_dir / "hf_vllm"),
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix="_majaz_cfg.json", encoding="utf-8", delete=False) as tf:
        json.dump(worker_cfg, tf, ensure_ascii=False, indent=2)
        cfg_path = Path(tf.name)

    env = dict(os.environ)
    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    env["HF_HOME"] = worker_cfg["hf_home"]

    stderr_lines: List[str] = []
    try:
        proc = subprocess.Popen(
            [str(venv_python), str(worker_script), str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("@@COLAB_HUB_EVENT "):
                try:
                    ev = json.loads(line[len("@@COLAB_HUB_EVENT ") :])
                except Exception:
                    continue
                if ev.get("type") == "checkpoint":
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
        try:
            cfg_path.unlink(missing_ok=True)
            pages_path.unlink(missing_ok=True)
        except Exception:
            pass

    majaz_by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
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
                if rec.get("schema_error") is not None:
                    continue
                pid = str(rec.get("page_id") or "")
                parsed = rec.get("parsed")
                if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                    for item in parsed["items"]:
                        if isinstance(item, dict):
                            majaz_by_page[pid].append(item)
        try:
            majaz_jsonl.unlink(missing_ok=True)
        except Exception:
            pass

    return majaz_by_page, profile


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
    """Load pages via shared corpus_loader with globally unique composite page_ids."""
    limit = max(1, int(max_pages))
    records = load_corpus_records(input_dir, max_pages=limit, min_chars=10)
    pages: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        out = dict(rec)
        if not out.get("chapter"):
            out["chapter"] = f"{out.get('book_title') or 'unknown'} #{(idx - 1) // 10 + 1}"
        out["text"] = str(out.get("text") or "")[:2400]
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
) -> Path:
    """Render 2-panel chart: Badi' density heatmap per chapter/group + Matbu' vs Masnu' score bars."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except Exception:
        # Minimal 1x1 PNG fallback when matplotlib is absent in lightweight CI environments
        out_path = output_dir / "preview_chart.png"
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
            b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xe2&\x05\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return out_path

    top_rows = profile_rows[:18]
    labels = [shape_arabic_text(str(r["group_key"])[:28]) for r in top_rows]
    metrics_cols = ["saj_density", "jinas_per_100w", "tibaq_per_100w", "majaz_per_100w"]
    col_titles = ["Saj'\nDensity", "Jinas\n/100w", "Tibaq\n/100w", "Majaz\n/100w"]

    matrix = np.zeros((max(1, len(top_rows)), len(metrics_cols)), dtype=np.float32)
    for i, r in enumerate(top_rows):
        for j, k in enumerate(metrics_cols):
            matrix[i, j] = float(r.get(k) or 0.0)

    # Normalize each column to [0, 1] for heatmap visibility while annotating raw values
    col_max = np.maximum(matrix.max(axis=0, keepdims=True), 1e-6)
    norm_matrix = matrix / col_max

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, max(4.5, 0.45 * max(4, len(top_rows)) + 1.8)))
    im = ax1.imshow(norm_matrix, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(col_titles)))
    ax1.set_xticklabels(col_titles, fontsize=9)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_title("Badi' & Majaz Density Heatmap", fontsize=11, fontweight="bold")
    for i in range(len(top_rows)):
        for j in range(len(metrics_cols)):
            val = matrix[i, j]
            txt = f"{val:.2f}"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#111111" if norm_matrix[i, j] < 0.65 else "#ffffff")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Relative Intensity")

    y_pos = np.arange(len(top_rows))
    matbu_vals = [float(r.get("matbu_score") or 0.0) for r in top_rows]
    masnu_vals = [float(r.get("masnu_score") or 0.0) for r in top_rows]
    ax2.barh(y_pos, matbu_vals, color="#2E7D32", alpha=0.85, label="Matbu' (Natural)")
    ax2.barh(y_pos, masnu_vals, left=matbu_vals, color="#C62828", alpha=0.85, label="Masnu' (Ornate)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("Stylistic Proportion (0.0 - 1.0)")
    ax2.set_title("Matbu' vs Masnu' Stylistic Index", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    return save_preview_chart(fig, output_dir, filename="preview_chart.png")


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
    if enable_majaz_llm:
        ctx.report_progress(40, "Lapis (b) Neural Majaz: menjalankan vLLM di /tmp/venv_vllm untuk isti'arah, tasybih & kinayah...")
        majaz_by_page, vllm_profile = _run_majaz_vllm_stage(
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
                        "context": " ، ".join(ch["clauses"])[:220],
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
                        "subtype": str(mj.get("subtype") or ""),
                        "group_key": g_key,
                        "citation": p["citation"],
                        "phrase": str(mj.get("phrase") or ""),
                        "context": str(mj.get("tenor_mushabbah") or "") + " -> " + str(mj.get("vehicle_mushabbah_bih") or ""),
                        "explanation": str(mj.get("explanation") or ""),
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
                "majaz_mursal_count": majaz_counts["majaz_mursal"],
                "majaz_total": majaz_total,
                "majaz_per_100w": majaz_per_100w,
                "masnu_score": style["masnu_score"],
                "matbu_score": style["matbu_score"],
                "style_label": style["style_label"],
            }
        )

    ctx.report_progress(85, "Menulis rhetoric_profile.parquet, rhetoric_examples.jsonl, chart & report.pdf...")
    _write_rhetoric_parquet(profile_rows, ctx.output_dir / "rhetoric_profile.parquet")

    examples_path = ctx.output_dir / "rhetoric_examples.jsonl"
    with examples_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    render_balaghah_preview_chart(profile_rows, ctx.output_dir)

    avg_saj = round(float(np.mean([r["saj_density"] for r in profile_rows])) if profile_rows else 0.0, 4)
    avg_masnu = round(float(np.mean([r["masnu_score"] for r in profile_rows])) if profile_rows else 0.0, 4)
    avg_matbu = round(1.0 - avg_masnu, 4)
    total_jinas = sum(r["jinas_tamm_count"] + r["jinas_naqis_count"] for r in profile_rows)
    total_tibaq = sum(r["tibaq_count"] for r in profile_rows)
    total_muqabalah = sum(r["muqabalah_count"] for r in profile_rows)
    total_majaz = sum(r["majaz_total"] for r in profile_rows)

    group_lines = [
        f"- {r['group_key']}: saj'={r['saj_density']:.2f}, jinas={r['jinas_tamm_count']+r['jinas_naqis_count']}, "
        f"tibaq={r['tibaq_count']}, majaz={r['majaz_total']}, gaya={r['style_label']} (matbu'={r['matbu_score']:.2f} vs masnu'={r['masnu_score']:.2f})"
        for r in profile_rows[:12]
    ]
    sample_ex_lines = [
        f"- [{ex['device']}/{ex['subtype']}] {ex['citation']}: {ex['phrase']} — {ex['explanation']}"
        for ex in examples[:12]
    ]

    sections = [
        (
            "Ringkasan Laboratorium Balaghah (Meja F)",
            "\n".join(
                [
                    f"Total Halaman: {len(pages)} | Grup ({group_by}): {len(profile_rows)}",
                    f"Rata-rata Kepadatan Saj': {avg_saj:.3f} | Jinas: {total_jinas} | Tibaq: {total_tibaq} | Muqabalah: {total_muqabalah}",
                    f"Lapis Neural Majaz: {'Aktif (' + str((vllm_profile or {}).get('model_id', '')) + ')' if enable_majaz_llm else 'Nonaktif (Deterministik saja)'} | Total Majaz: {total_majaz}",
                    f"Rata-rata Gaya: Matbu'={avg_matbu:.2f} vs Masnu'={avg_masnu:.2f}",
                ]
            ),
        ),
        ("Profil Badi' per Grup", "\n".join(group_lines or ["- Tidak ada grup."])),
        ("Sampel Temuan Balaghah", "\n".join(sample_ex_lines or ["- Tidak ada contoh."])),
    ]

    render_report_pdf(
        output_dir=ctx.output_dir,
        title="Meja F — Laboratorium Balaghah, Badi' & Deteksi Majaz",
        sections=sections,
        image_paths=[ctx.output_dir / "preview_chart.png"],
        rtl=True,
        cache_dir=ctx.cache_dir,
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
            "avg_matbu_score": avg_matbu,
            "avg_masnu_score": avg_masnu,
        },
        highlights=(group_lines or ["- Tidak ada data."]) + (sample_ex_lines[:8] or []),
        notes=[
            "rhetoric_profile.parquet — profil badi' & skor matbu'/masnu' per grup",
            "rhetoric_examples.jsonl — daftar kutipan saj', jinas, tibaq, muqabalah & majaz",
            "preview_chart.png — heatmap kepadatan badi' & perbandingan matbu' vs masnu'",
            "report.pdf — laporan visual",
        ],
    )
    ctx.report_progress(100, f"Meja F selesai: {len(examples)} temuan balaghah dari {len(pages)} halaman.")
