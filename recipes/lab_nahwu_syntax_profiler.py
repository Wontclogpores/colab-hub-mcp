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
    from corpus_utils import clean_shamela_text
except ImportError:
    from runner.corpus_utils import clean_shamela_text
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
    "اذا", "لو", "لولا", "لوما", "مهما", "متي", "اينما", "حيثما", "كيفما", "ايان", "اما",
})
_SYART_PARTICLES = _SYART_PARTICLES_UNAMBIGUOUS | frozenset({"ان"})
_SYART_CONTEXT_PRONOUNS = frozenset({"من", "ما"})
_ISTITHNA_PARTICLES = frozenset({"الا", "غير", "سوي", "سوى", "خلا", "عدا", "حاشا"})
_ISTITHNA_NON_EXCEPTION_RAW = frozenset({"ألا", "ألّا", "ألاّ", "لئلا", "كيلا", "هلا", "أولا", "لولا"})
_HAL_MARKERS = frozenset({"و", "قد", "وقد", "بينما", "اذ", "اذما"})
_HAL_EXCLUDED_HEAD_VERBS = frozenset({
    "كان", "يكون", "صار", "يصير", "اصبح", "يصبح", "امسي", "يمسي", "اضحي", "يضحي",
    "ظل", "يظل", "بات", "يبيت", "ليس", "مازال", "لازال", "جعل", "يجعل", "انشا", "ينشئ",
    "طفق", "اخذ", "ياخذ", "بدا", "يبدا", "شرع", "يشرع", "قام", "يقوم",
    "ظن", "يظن", "حسب", "يحسب", "خال", "يخال", "زعم", "يزعم", "راي", "يري",
    "علم", "يعلم", "وجد", "يجد", "قال", "يقول",
})
_TAQDIM_EXCLUDED_HEAD_VERBS = frozenset({"ليس", "ليست", "ليسوا", "لست", "لسنا"})
_TAQDIM_EXCLUDED_DEPENDENTS = frozenset({
    "الذي", "التي", "الذين", "اللذين", "اللتين", "اللاتي", "اللواتي", "من", "ما", "ماذا", "اين", "متي", "كيف",
})
_OPENING_PARTICLE_UPOS = frozenset({"CCONJ", "SCONJ", "PART", "INTJ"})
_OPENING_PARTICLE_TOKENS = frozenset({"و", "ف", "ثم", "قد", "وقد", "فقد", "لقد", "بل", "لكن", "ولكن", "اما", "واما", "فاما", "انما", "الا", "لا", "ما", "لم", "لن"})

_SYART_EXCLUDED_INNA_RE = re.compile(r"^(?:[وفل])?[إا]ن(?:ما|ه|ها|هم|هن|هما|ك|كم|كن|كما|ي|ني|نا)$")
_ENCLITIC_PRONS = frozenset({"ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "ني", "نا"})
_ISTITHNA_GHAIR_ENCLITIC_RE = re.compile(r"^(?:[وفبل])?غير(?:ه|ها|هم|هن|هما|ك|كم|كن|كما|ي|نا)$")
_ISTITHNA_GHAIR_VERB_RE = re.compile(r"^(?:[وفس])?(?:[يتنأا]غير|غير(?:ت|تا|تم|تن|نا|وا))$")
_ISTITHNA_GHAIR_DEMO_NEXT = frozenset({"ذلك", "هذا", "هذه", "تلك", "ذاك", "اولئك"})
_HAL_KANA_SISTERS = frozenset({
    "كان", "يكون", "كن", "صار", "يصير", "اصبح", "يصبح", "امسي", "يمسي", "اضحي", "يضحي",
    "ظل", "يظل", "بات", "يبيت", "ليس", "مازال", "لازال", "زال", "يزال", "برح", "يبرح",
    "انفك", "فتئ", "دام", "يدوم",
})
_HAL_EULOGY_VERBS = frozenset({"تعالي", "عز", "جل", "تبارك", "تقدس"})
_HAL_TALIL_MARKS = frozenset({"ل", "لان", "لانه", "لانها", "لانهم", "لكي", "كي", "لئلا", "حتي"})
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


def split_arabic_sentences(text: str, max_clause_chars: int = 160) -> List[str]:
    """Split a passage into clean Arabic sentences/clauses balanced across books for UD parsing."""
    cleaned = clean_shamela_text(text or "")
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
        s = re.sub(r"\s+", " ", part).strip()
        if len(s) < 6:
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
                cut = cur.rfind(" ", 0, 240)
                if cut < 60:
                    cut = 240
                out.append(cur[:cut].strip())
                cur = cur[cut:].strip()
            if len(cur) >= 6:
                out.append(cur)
    return out


def load_corpus_sentences(
    input_dir: Path,
    max_sentences_per_book: int = DEFAULT_MAX_SENTENCES_PER_BOOK,
) -> List[Dict[str, Any]]:
    """Load corpus sentences via shared runner/corpus_loader.py with strict format precedence."""
    records = load_corpus_records(input_dir, min_chars=6)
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
        for s_text in split_arabic_sentences(clean_shamela_text(str(rec["text"]))):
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


def detect_constructions(
    words: Sequence[Dict[str, Any]],
    enabled: Sequence[str] = VALID_CONSTRUCTIONS,
) -> List[Dict[str, Any]]:
    """Detect Classical Arabic Nahwu constructions (syart, hal, istithna, taqdim) from a UD tree."""
    enabled_set = set(enabled)
    by_id: Dict[int, Dict[str, Any]] = {int(w.get("id") or 0): w for w in words if int(w.get("id") or 0) > 0}
    children_of: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for w in words:
        h = int(w.get("head") or 0)
        if h > 0:
            children_of[h].append(w)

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
            elif tok_norm in _SYART_CONTEXT_PRONOUNS or unclitic_norm in _SYART_CONTEXT_PRONOUNS:
                # Explicitly reject preposition مِنْ (upos == ADP or kasrah مِـ or deprel == case)
                if upos == "ADP" or dep == "case" or raw_text.startswith("مِ") or raw_text.startswith("ومِ") or raw_text.startswith("فمِ"):
                    continue
                # Reject relative مَنْ maushulah (acl / nmod / preceded by ADP)
                prev_upos = str(words[idx_w - 1].get("upos") or "").upper() if idx_w > 0 else ""
                if dep in ("acl", "nmod", "obl") or head_dep in ("acl", "nmod") or prev_upos == "ADP":
                    continue
                if head is not None and head_dep == "advcl" and head_upos == "VERB" and dep in ("nsubj", "obj", "mark"):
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
            w_lemma_norm = normalize_arabic_token(str(w.get("lemma") or ""))
            w_norm = normalize_arabic_token(str(w.get("lemma") or w_text_clean))

            # Exclude كان/أخواتها as either predicate or governing head, and eulogy formulas (تعالى / عز وجل)
            if w_norm in _HAL_KANA_SISTERS or head_norm in _HAL_KANA_SISTERS or w_norm in _HAL_EULOGY_VERBS:
                continue
            prev_norm = normalize_arabic_token(str(words[idx_w - 1].get("text") or "")) if idx_w > 0 else ""
            next_norm = normalize_arabic_token(str(words[idx_w + 1].get("text") or "")) if idx_w + 1 < len(words) else ""
            if (w_norm == "عز" and next_norm in ("جل", "وجل")) or (w_norm in ("جل", "وجل") and prev_norm == "عز"):
                continue

            if dep == "advcl" and wid > int(head.get("id") or 0):
                # Reject sequential فـ-clauses (e.g. فنغني) and syart clauses
                if w_text_clean.startswith("ف") and len(w_text_clean) >= 4:
                    continue
                # Reject purpose/ta'lil clauses marked by لـ / لأن / لكي / لئلا
                has_talil_mark = False
                for c in children_of.get(wid, []):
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

                c_norms = {normalize_arabic_token(str(c.get("text") or "")) for c in children_of.get(wid, [])}
                if c_norms & _SYART_PARTICLES:
                    continue
                # Distinguish waw al-hal from waw al-'atf: require قد/وقد/بينما/إذ or imperfect/ADJ predicate
                is_imperfect = (
                    "Aspect=Imp" in feats
                    or (upos == "VERB" and len(w_text_clean) >= 4 and w_text_clean[0] in ("ي", "ت", "ن", "أ"))
                )
                if c_norms & {"قد", "وقد", "بينما", "اذ", "اذما"}:
                    hal_hit = {"type": "hal", "subtype": "waw_al_hal", "trigger": str(w.get("text") or "")}
                    break
                if "و" in c_norms and (upos == "ADJ" or is_imperfect):
                    hal_hit = {"type": "hal", "subtype": "waw_al_hal", "trigger": str(w.get("text") or "")}
                    break
                if upos == "ADJ" or is_imperfect:
                    hal_hit = {"type": "hal", "subtype": "hal_clause", "trigger": str(w.get("text") or "")}
                    break
            if (
                dep == "xcomp"
                and upos in ("ADJ", "VERB")
                and str(head.get("upos") or "").upper() == "VERB"
                and head_norm not in _HAL_EXCLUDED_HEAD_VERBS
                and "Case=Nom" not in feats
            ):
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
                if _ISTITHNA_GHAIR_ENCLITIC_RE.match(raw_no_harakat):
                    continue
                if wid <= 2 or content_len < 4:
                    continue
                if dep in ("amod", "nmod", "advmod", "obl"):
                    continue
                # Exclude prepositional/negation phrases like بغير / من غير
                c_deps = {_base_deprel(str(c.get("deprel") or "")) for c in children_of.get(wid, [])}
                if "case" in c_deps:
                    continue
                # Exclude MWT-split غير + enclitic pronoun (وغيره), غير ذلك, and غير + ADJ
                next_w = words[idx_w + 1] if idx_w + 1 < len(words) else None
                if next_w is not None:
                    nw_upos = str(next_w.get("upos") or "").upper()
                    nw_norm = normalize_arabic_token(str(next_w.get("text") or ""))
                    if nw_upos in ("PRON", "ADJ") or nw_norm in _ENCLITIC_PRONS or nw_norm in _ISTITHNA_GHAIR_DEMO_NEXT:
                        continue
                has_adj_or_demo_child = any(
                    (
                        str(c.get("upos") or "").upper() == "ADJ"
                        or normalize_arabic_token(str(c.get("text") or "")) in _ISTITHNA_GHAIR_DEMO_NEXT
                    )
                    and int(c.get("id") or 0) == wid + 1
                    for c in children_of.get(wid, [])
                )
                if has_adj_or_demo_child:
                    continue
                hits.append({"type": "istithna", "subtype": "adat_istithna", "trigger": raw_text})
                break
            if norm in ("خلا", "عدا", "حاشا") and upos in ("ADP", "PART", "SCONJ", "VERB"):
                if wid <= 2 or content_len < 4:
                    continue
                hits.append({"type": "istithna", "subtype": "adat_istithna", "trigger": raw_text})
                break

    # 4. Taqdim wa Ta'khir (Fronting: obj/obl before main VERB with verified linear order)
    if "taqdim" in enabled_set and not has_syart_clause:
        for w in words:
            dep = _base_deprel(str(w.get("deprel") or ""))
            wid = int(w.get("id") or 0)
            hid = int(w.get("head") or 0)
            head = by_id.get(hid)
            if not head:
                continue
            head_upos = str(head.get("upos") or "").upper()
            head_dep = _base_deprel(str(head.get("deprel") or ""))
            if head_upos != "VERB":
                continue
            head_norm = normalize_arabic_token(str(head.get("lemma") or head.get("text") or ""))
            dep_norm = normalize_arabic_token(str(w.get("text") or ""))
            if head_norm in _TAQDIM_EXCLUDED_HEAD_VERBS or dep_norm in _TAQDIM_EXCLUDED_DEPENDENTS:
                continue
            # Exclude discourse transition phrases (وبهذا، ولهذا، وعلى هذا، وبعد، ومن ثم...)
            phrase_tokens = sorted(
                [
                    c
                    for c in children_of.get(wid, [])
                    if _base_deprel(str(c.get("deprel") or "")) in ("case", "cc", "fixed", "det")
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
            if (
                dep_norm in _TAQDIM_TRANSITION_STOPLIST
                or unclitic_dep in _TAQDIM_TRANSITION_STOPLIST
                or joined_space in _TAQDIM_TRANSITION_STOPLIST
                or joined_tight in _TAQDIM_TRANSITION_STOPLIST
                or unclitic_space in _TAQDIM_TRANSITION_STOPLIST
            ):
                continue
            # Verify linear character order when available in Stanza output
            w_sc = w.get("start_char")
            h_sc = head.get("start_char")
            if isinstance(w_sc, int) and isinstance(h_sc, int) and w_sc >= h_sc:
                continue
            if dep == "obj" and wid < hid:
                hits.append(
                    {
                        "type": "taqdim",
                        "subtype": "obj_before_verb",
                        "trigger": f"{w.get('text', '')} -> {head.get('text', '')}",
                    }
                )
                break
            if dep == "obl" and wid < hid:
                # Verify obl heads directly on the main VERB (root or conj of root), not subordinate clauses
                head_parent = by_id.get(int(head.get("head") or 0))
                is_main_verb = (
                    head_dep == "root"
                    or int(head.get("head") or 0) == 0
                    or (head_dep == "conj" and head_parent is not None and _base_deprel(str(head_parent.get("deprel") or "")) == "root")
                )
                if not is_main_verb:
                    continue
                # Require explicit prepositional `case` child on obl (jar wa majrur muqaddam)
                has_case_child = any(
                    _base_deprel(str(c.get("deprel") or "")) == "case"
                    for c in children_of.get(wid, [])
                )
                if has_case_child:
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

            hits = detect_constructions(words, enabled=extract_constructions)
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
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        if top_rows:
            labels = [ar(str(r["group_key"]), max_len=28) for r in top_rows]
            y_pos = np.arange(len(labels))
            fi_vals = [float(r["filiyyah_ratio"]) * 100.0 for r in top_rows]
            is_vals = [float(r["ismiyyah_ratio"]) * 100.0 for r in top_rows]

            axes[0].barh(y_pos, fi_vals, color="#2563eb", label="Jumlah Fi'liyyah (%)")
            axes[0].barh(y_pos, is_vals, left=fi_vals, color="#f59e0b", label="Jumlah Ismiyyah (%)")
            axes[0].set_yticks(y_pos)
            axes[0].set_yticklabels(labels)
            axes[0].invert_yaxis()
            axes[0].set_xlim(0, 100)
            axes[0].set_xlabel("Percentage (%)")
            axes[0].set_title(ar("Jumlah Fi'liyyah vs Ismiyyah"))
            axes[0].legend(loc="lower right", fontsize=8)

            mdd_vals = [float(r["mean_mdd"]) for r in top_rows]
            depth_vals = [float(r["mean_tree_depth"]) for r in top_rows]
            width = 0.36
            axes[1].barh(y_pos - width / 2, mdd_vals, height=width, color="#0d9488", label="Mean Dependency Distance (MDD)")
            axes[1].barh(y_pos + width / 2, depth_vals, height=width, color="#7c3aed", label="Mean Tree Depth")
            axes[1].set_yticks(y_pos)
            axes[1].set_yticklabels(labels)
            axes[1].invert_yaxis()
            axes[1].set_xlabel("Syntactic Complexity Score")
            axes[1].set_title(ar("MDD & Tree Depth Comparison"))
            axes[1].legend(loc="lower right", fontsize=8)
        else:
            axes[0].text(0.5, 0.5, "No sentences parsed", ha="center", va="center")
            axes[1].text(0.5, 0.5, "No sentences parsed", ha="center", va="center")

        fig.tight_layout()
        return save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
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

    req_batch = ctx.params.get("batch_size")
    batch_size = resolve_vram_batch_size(int(req_batch) if req_batch is not None else None)

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat dan memecah kalimat korpus Arab untuk profil sintaksis Meja G...")
    sentences = load_corpus_sentences(Path(ctx.input_dir), max_sentences_per_book=max_sentences)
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

    highlights: List[str] = [
        f"Parsed {summary['total_sentences_parsed']} Arabic sentences across {summary['groups_count']} groups (group_by={group_by}, batch_size={batch_size}).",
        f"Global clause ratio: Jumlah Fi'liyyah {summary['global_filiyyah_ratio']:.1%} vs Jumlah Ismiyyah {summary['global_ismiyyah_ratio']:.1%}.",
        f"Global syntactic complexity: Mean MDD={summary['global_mean_mdd']:.3f}, Mean Tree Depth={summary['global_mean_tree_depth']:.2f}.",
        f"Extracted constructions: {summary['constructions_extracted'] or 'none'}.",
    ]
    sample_lines = [
        f"- [{c['construction_type']}/{c['subtype']}] {c['citation']} ({c['trigger']}): {c['sentence'][:150]}"
        for c in constructions_out[:12]
    ]

    render_report_pdf(
        out_dir,
        title="Meja G — Nahwu Syntax Profiler & UD Construction Analysis",
        sections=[
            ("Syntactic Profile Summary", "\n".join(highlights)),
            ("Cited Nahwu Constructions (Syart / Hal / Istithna / Taqdim)", "\n".join(sample_lines) or "No constructions matched."),
        ],
        image_paths=[chart_path] if chart_path else None,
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
            "batch_size": batch_size,
            "extract_constructions": extract_constructions,
            "total_sentences_parsed": summary["total_sentences_parsed"],
            "global_filiyyah_ratio": summary["global_filiyyah_ratio"],
            "global_ismiyyah_ratio": summary["global_ismiyyah_ratio"],
            "global_mean_mdd": summary["global_mean_mdd"],
        },
        highlights=highlights + sample_lines[:5],
    )
    ctx.report_progress(96, "Meja G (lab_nahwu_syntax_profiler) selesai.")
