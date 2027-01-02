"""Zone 3 Recipe (Turats): Intertextuality (Tanassus & Muqabalah) via MinHash/LSH shingling + Qwen3-Embedding-4B semantic similarity."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from arabic_text import normalize_for_lexical_matching
from corpus_loader import load_corpus_records
from corpus_utils import (
    clean_shamela_text,
    find_local_hf_model_cache,
    is_toc_page,
    strip_html_and_mathml,
    strip_turats_editorial_apparatus,
)
from plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
from reporting import (
    ensure_arabic_shaping_libs,
    find_arabic_font,
    render_report_pdf,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv
try:
    from drive_io import hf_model_bundle_name
except ImportError:
    from runner.drive_io import hf_model_bundle_name

RECIPE_META = {
    "name": "lab_text_alignment",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

DEFAULT_MIN_NGRAM_JACCARD = 0.35
DEFAULT_MIN_NGRAM_CONTAINMENT = 0.45
DEFAULT_MIN_SEMANTIC_SIM = 0.78
DEFAULT_MIN_PARAPHRASE_LEXICAL_FLOOR = 0.08
DEFAULT_MATCH_MODE = "or"
DEFAULT_MAX_PAIRS_PER_PASSAGE = 5
DEFAULT_WINDOW_WORDS = 60
DEFAULT_WINDOW_STRIDE = 30
DEFAULT_PASSAGE_WINDOW_WORDS = 120
DEFAULT_PASSAGE_OVERLAP_WORDS = 30
DEFAULT_MAX_PAIRS = 500
DEFAULT_MAX_PASSAGES = 3000
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_SKIP_TOC = True
DEFAULT_STRIP_EDITORIAL_NOTES = True
DEFAULT_DEDUPLICATE_OVERLAPPING_PAIRS = True

_VALID_MATCH_MODES = ("or", "and")
_MAQAMAH_HEADING_RE = re.compile(
    r"(?=(?:^|\n|(?<=[.؟!؛])\s+)\s*(?:المقامة\s+[^\n]{2,60}|المجلس\s+[^\n]{2,60}|الباب\s+[^\n]{2,60}|فصل\s+[^\n]{2,60}))"
)

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD_RE = re.compile(r"[^\u0621-\u064A0-9A-Za-z\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Shamela editorial footnote / ta'liq muhaqqiq patterns
_SHAMELA_FOOTNOTE_DIVIDER_RE = re.compile(r"(?m)^[ \t]*[_ـ─━=-]{4,}[ \t]*$")
_MODERN_REF_PHRASE_RE = re.compile(
    r"(?:المرجع\s+المذكور|المصدر\s+السابق|المرجع\s+السابق|المصدر\s+نفسه|نفس\s+المصدر|انظر\s+الهامش|انظر\s+الحاشية)"
)
_FOOTNOTE_LINE_PREFIX_RE = re.compile(r"^\s*[\(（]\s*[\d٠-٩]+\s*[\)）]\s*")
_MODERN_EDITORIAL_CUE_RE = re.compile(
    r"(?:المرجع|المصدر|انظر|راجع|ينظر|الطبعة|مطبعة|تحقيق|المحقق|هامش|خفاجي|"
    r"القاهرة|بيروت|دمشق|دار\s+[\u0621-\u064A]+|في\s+الأصل|في\s+نسخة|في\s+ط\b|مخطوط|"
    r"\bص\s*[\d٠-٩]+|\bج\s*[\d٠-٩]+)"
)
_CITATION_PAGE_RE = re.compile(r"(?:ص\s*|#)(\d+)")
_SUBWINDOW_SUFFIX_RE = re.compile(r"^(.*)#s(\d+)$")


_KHUTBAH_FORMULA_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"بسم\s+الله\s+الرحمن\s+الرحيم"),
    re.compile(r"الحمد\s+لله\s+رب\s+العالمين"),
    re.compile(r"الحمد\s+لله\s+(?:الذي|وحده|حمدا)"),
    re.compile(r"(?:وصلي|صلي|والصلاة\s+والسلام)\s+(?:الله\s+)?علي\s+(?:سيدنا\s+)?(?:محمد|نبينا|نبيه|خير\s+خلقه)"),
    re.compile(r"وعلي\s+اله\s+وصحبه(?:\s+اجمعين|\s+وسلم)?"),
    re.compile(r"(?:اما|فاما)\s+بعد"),
)


def is_formulaic_khutbah_opening(text: str) -> bool:
    """Return True if a passage is dominated by classical book-opening doxology (basmalah, hamdalah, salawat)."""
    norm = normalize_for_lexical_matching(text or "")
    if not norm:
        return False
    hits = sum(1 for pat in _KHUTBAH_FORMULA_PATTERNS if pat.search(norm))
    if hits >= 2:
        stripped = norm
        for pat in _KHUTBAH_FORMULA_PATTERNS:
            stripped = pat.sub(" ", stripped)
        # If opening doxology occupies a major share or passage is short opening khutbah, mark formulaic
        rem_words = [w for w in stripped.split() if len(w) >= 2]
        orig_words = [w for w in norm.split() if len(w) >= 2]
        if len(orig_words) <= 65 or (len(rem_words) / max(1, len(orig_words))) < 0.72:
            return True
    return False


def _has_shared_content_4gram(text_a: str, text_b: str) -> bool:
    """Return True if two normalized Arabic passages share at least one contiguous 4-word n-gram."""
    wa = [w for w in normalize_for_lexical_matching(text_a or "").split() if len(w) >= 2]
    wb = [w for w in normalize_for_lexical_matching(text_b or "").split() if len(w) >= 2]
    if len(wa) < 4 or len(wb) < 4:
        return False
    grams_a = {tuple(wa[i : i + 4]) for i in range(len(wa) - 3)}
    for i in range(len(wb) - 3):
        if tuple(wb[i : i + 4]) in grams_a:
            return True
    return False


def strip_editorial_notes(text: str) -> Tuple[str, int, int]:
    """Strip Shamela footnote blocks and modern muhaqqiq editorial apparatus via canonical corpus_utils helper.

    Returns `(cleaned_text, removed_chars, removed_blocks)`.
    """
    return strip_turats_editorial_apparatus(text or "")


def _parse_page_and_window(
    page_val: Any,
    page_id: Any,
    citation: Any,
) -> Tuple[Optional[int], str, int]:
    """Extract `(page_num, base_page_id, subwindow_idx)` for overlap deduplication."""
    pid_str = str(page_id or "").strip()
    base_id = pid_str
    win_idx = 0
    m_sub = _SUBWINDOW_SUFFIX_RE.match(pid_str)
    if m_sub:
        base_id = m_sub.group(1)
        win_idx = int(m_sub.group(2))

    page_num: Optional[int] = None
    if page_val is not None and str(page_val).strip() != "":
        try:
            page_num = int(page_val)
        except (TypeError, ValueError):
            page_num = None
    if page_num is None and citation:
        m_cit = _CITATION_PAGE_RE.search(str(citation))
        if m_cit:
            page_num = int(m_cit.group(1))
    if page_num is None and base_id:
        m_pid = re.search(r"(\d+)$", base_id)
        if m_pid:
            page_num = int(m_pid.group(1))
    return page_num, base_id, win_idx


def deduplicate_overlapping_pairs(
    alignments: List[Dict[str, Any]],
    *,
    page_gap: int = 1,
) -> List[Dict[str, Any]]:
    """Merge sliding-window / adjacent-page alignment pairs belonging to the same passage span.

    Pairs on the same book combination whose source pages are within `<= page_gap` AND target
    pages are within `<= page_gap` (or that share overlapping window offsets on the same page)
    are grouped into connected components. Each component keeps the representative with the
    highest `combined_score` and records `merged_window_count`.
    """
    n = len(alignments)
    if n == 0:
        return []

    # Extract canonical orientation keys so (bookA, p1)<->(bookB, p2) aligns with (bookB, p2)<->(bookA, p1)
    records: List[Tuple[Tuple[str, str], Optional[int], str, int, Optional[int], str, int]] = []
    for al in alignments:
        sb = str(al.get("source_book_id") or al.get("source_book") or "")
        tb = str(al.get("target_book_id") or al.get("target_book") or "")
        sp, sbase, swin = _parse_page_and_window(
            al.get("source_page"), al.get("source_page_id"), al.get("source_citation")
        )
        tp, tbase, twin = _parse_page_and_window(
            al.get("target_page"), al.get("target_page_id"), al.get("target_citation")
        )
        if sb > tb:
            records.append(((tb, sb), tp, tbase, twin, sp, sbase, swin))
        else:
            records.append(((sb, tb), sp, sbase, swin, tp, tbase, twin))

    # Group indices by canonical book pair first to keep pairwise checks fast
    by_book_pair: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_book_pair[rec[0]].append(idx)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _side_close(p1: Optional[int], b1: str, w1: int, p2: Optional[int], b2: str, w2: int) -> bool:
        if p1 is not None and p2 is not None:
            return abs(p1 - p2) <= page_gap
        if b1 and b1 == b2:
            return abs(w1 - w2) <= max(1, page_gap)
        return False

    for idxs in by_book_pair.values():
        m = len(idxs)
        if m <= 1:
            continue
        for a_pos in range(m):
            i = idxs[a_pos]
            _, sp1, sb1, sw1, tp1, tb1, tw1 = records[i]
            for b_pos in range(a_pos + 1, m):
                j = idxs[b_pos]
                _, sp2, sb2, sw2, tp2, tb2, tw2 = records[j]
                if _side_close(sp1, sb1, sw1, sp2, sb2, sw2) and _side_close(tp1, tb1, tw1, tp2, tb2, tw2):
                    _union(i, j)

    components: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        components[_find(idx)].append(idx)

    deduped: List[Dict[str, Any]] = []
    for comp_idxs in components.values():
        best_idx = max(
            comp_idxs,
            key=lambda k: (
                float(alignments[k].get("combined_score") or 0.0),
                float(alignments[k].get("ngram_jaccard") or 0.0),
                float(alignments[k].get("semantic_sim") or 0.0),
            ),
        )
        rep = dict(alignments[best_idx])
        rep["merged_window_count"] = len(comp_idxs)
        deduped.append(rep)

    deduped.sort(
        key=lambda r: (
            float(r.get("combined_score") or 0.0),
            float(r.get("ngram_jaccard") or 0.0),
            float(r.get("semantic_sim") or 0.0),
        ),
        reverse=True,
    )
    return deduped

# Deterministic MinHash parameters (64 hashes = 16 bands x 4 rows)
_MINHASH_NUM_PERM = 64
_LSH_BANDS = 16
_LSH_ROWS = 4
_LARGE_PRIME = 4_294_967_311


def normalize_arabic_lexical(text: str) -> str:
    """Normalize Arabic text for lexical matching via shared arabic_text.normalize_for_lexical_matching."""
    return normalize_for_lexical_matching(text or "")


def chunk_on_maqamah_and_sentence_boundaries(text: str, max_chars: int = 2000) -> List[str]:
    """Split text at Maqamah/chapter headings and snap long chunks to sentence boundaries."""
    raw = (text or "").strip()
    if not raw:
        return []
    raw_sections = [s.strip() for s in _MAQAMAH_HEADING_RE.split(raw) if s and s.strip()]
    if not raw_sections:
        raw_sections = [raw]

    chunks: List[str] = []
    for sec in raw_sections:
        remaining = sec
        while len(remaining) > max_chars:
            window = remaining[:max_chars]
            floor = int(max_chars * 0.60)
            cut = -1
            for sep in ("\n\n", "\n", ".", "؟", "!", "؛", "،", " "):
                pos = window.rfind(sep)
                if pos >= floor:
                    cut = pos + len(sep)
                    break
            if cut <= 0:
                cut = max_chars
            part = remaining[:cut].strip()
            if part:
                chunks.append(part)
            remaining = remaining[cut:].strip()
        if remaining:
            chunks.append(remaining)
    return chunks or [raw[:max_chars]]


def build_shingles(normalized_text: str, word_n: int = 3, char_n: int = 5) -> Set[str]:
    """Generate combined word n-gram and character n-gram shingles for prose & poetry verses."""
    if not normalized_text:
        return set()
    shingles: Set[str] = set()
    words = normalized_text.split()
    if len(words) >= word_n:
        for i in range(len(words) - word_n + 1):
            shingles.add("w:" + " ".join(words[i : i + word_n]))
    elif words:
        shingles.add("w:" + " ".join(words))

    compact = normalized_text.replace(" ", "")
    if len(compact) >= char_n:
        step = 1 if len(compact) <= 600 else 2
        for i in range(0, len(compact) - char_n + 1, step):
            shingles.add("c:" + compact[i : i + char_n])
    elif compact:
        shingles.add("c:" + compact)
    return shingles


def _minhash_params() -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261207)
    a = rng.integers(1, _LARGE_PRIME - 1, size=_MINHASH_NUM_PERM, dtype=np.uint64)
    b = rng.integers(0, _LARGE_PRIME - 1, size=_MINHASH_NUM_PERM, dtype=np.uint64)
    return a, b


def compute_minhash_signature(shingles: Set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not shingles:
        return np.full(_MINHASH_NUM_PERM, _LARGE_PRIME, dtype=np.uint64)
    hashes = np.array(
        [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % _LARGE_PRIME for s in shingles],
        dtype=np.uint64,
    )
    # Vectorized (num_shingles, num_perm) -> min over axis 0
    vals = (hashes[:, None] * a[None, :] + b[None, :]) % _LARGE_PRIME
    return vals.min(axis=0)


def jaccard_similarity(s1: Set[str], s2: Set[str]) -> float:
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0


def containment_similarity(s1: Set[str], s2: Set[str]) -> float:
    """Compute asymmetric n-gram containment |S1 ∩ S2| / max(1, min(|S1|, |S2|))."""
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    denom = max(1, min(len(s1), len(s2)))
    return inter / denom


def _sliding_windows(norm_text: str, window_words: int = DEFAULT_WINDOW_WORDS, stride: int = DEFAULT_WINDOW_STRIDE) -> List[str]:
    words = norm_text.split()
    if not words:
        return []
    if len(words) <= window_words:
        return [norm_text]
    wins: List[str] = []
    for start in range(0, len(words), max(1, stride)):
        seg = words[start : start + window_words]
        if len(seg) < 8 and wins:
            break
        wins.append(" ".join(seg))
        if start + window_words >= len(words):
            break
    return wins


def compute_best_lexical_overlap(
    text_a: str,
    text_b: str,
    *,
    window_words: int = DEFAULT_WINDOW_WORDS,
    stride: int = DEFAULT_WINDOW_STRIDE,
) -> Tuple[float, float]:
    """Compute peak (ngram_jaccard, ngram_containment) across full texts and sliding windows."""
    norm_a = normalize_arabic_lexical(text_a)
    norm_b = normalize_arabic_lexical(text_b)
    if not norm_a or not norm_b:
        return 0.0, 0.0
    full_a = build_shingles(norm_a)
    full_b = build_shingles(norm_b)
    best_jac = jaccard_similarity(full_a, full_b)
    best_cont = containment_similarity(full_a, full_b)

    wins_a = _sliding_windows(norm_a, window_words=window_words, stride=stride)
    wins_b = _sliding_windows(norm_b, window_words=window_words, stride=stride)
    if len(wins_a) > 1 or len(wins_b) > 1:
        sh_a = [build_shingles(w) for w in wins_a]
        sh_b = [build_shingles(w) for w in wins_b]
        for sa in sh_a:
            for sb in sh_b:
                j = jaccard_similarity(sa, sb)
                c = containment_similarity(sa, sb)
                if j > best_jac:
                    best_jac = j
                if c > best_cont:
                    best_cont = c
    return round(float(best_jac), 6), round(float(best_cont), 6)


def detect_lexical_alignments_lsh(
    passages: List[Dict[str, Any]],
    min_jaccard: float = DEFAULT_MIN_NGRAM_JACCARD,
    min_containment: float = DEFAULT_MIN_NGRAM_CONTAINMENT,
    cross_book_only: bool = True,
) -> Dict[Tuple[int, int], float]:
    """Stage A: Sliding-window MinHash + LSH banding with two-level page aggregation & exact verification."""
    n = len(passages)
    if n < 2:
        return {}

    a, b = _minhash_params()
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    win_owner: List[int] = []
    win_shingles: List[Set[str]] = []

    for idx, p in enumerate(passages):
        norm = normalize_arabic_lexical(p["text"])
        for wtxt in _sliding_windows(norm):
            sh = build_shingles(wtxt)
            if not sh:
                continue
            w_idx = len(win_owner)
            win_owner.append(idx)
            win_shingles.append(sh)
            sig = compute_minhash_signature(sh, a, b)
            for band in range(_LSH_BANDS):
                start = band * _LSH_ROWS
                band_key = (band, tuple(int(x) for x in sig[start : start + _LSH_ROWS]))
                buckets[band_key].append(w_idx)

    candidate_page_pairs: Set[Tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        capped = members[:120]
        for i_pos in range(len(capped)):
            pi = win_owner[capped[i_pos]]
            for j_pos in range(i_pos + 1, len(capped)):
                pj = win_owner[capped[j_pos]]
                if pi == pj:
                    continue
                pair = (pi, pj) if pi < pj else (pj, pi)
                candidate_page_pairs.add(pair)

    if n <= 200:
        for i in range(n):
            for j in range(i + 1, n):
                candidate_page_pairs.add((i, j))

    matches: Dict[Tuple[int, int], float] = {}
    for i, j in candidate_page_pairs:
        if cross_book_only and passages[i]["book_id"] == passages[j]["book_id"]:
            continue
        jac, cont = compute_best_lexical_overlap(passages[i]["text"], passages[j]["text"])
        if jac >= min_jaccard or cont >= min_containment:
            matches[(i, j)] = round(float(jac), 6)
    return matches


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def detect_semantic_alignments(
    passages: List[Dict[str, Any]],
    embeddings: np.ndarray,
    min_semantic_sim: float = DEFAULT_MIN_SEMANTIC_SIM,
    cross_book_only: bool = True,
    csls_k: int = 10,
    min_csls_margin: float = 0.0,
) -> Dict[Tuple[int, int], float]:
    """Stage B: Dense cosine similarity with CSLS hubness mitigation over normalized bge-m3 embeddings."""
    n = len(passages)
    if n < 2 or embeddings.size == 0:
        return {}
    vecs = _l2_normalize(embeddings)
    sim_mat = vecs @ vecs.T

    # Compute CSLS local neighborhood mean r_i when corpus is large enough (>= 10 passages)
    apply_csls = n >= 10
    r_mean: Optional[np.ndarray] = None
    if apply_csls:
        k = min(csls_k, max(2, n - 1))
        masked = sim_mat.copy()
        np.fill_diagonal(masked, -2.0)
        if cross_book_only:
            book_ids = [p["book_id"] for p in passages]
            for i in range(n):
                for j in range(n):
                    if book_ids[i] == book_ids[j]:
                        masked[i, j] = -2.0
        # Top-k mean per row (fallback to non-masked if a book has no cross-book neighbors)
        r_vals = np.zeros(n, dtype=np.float32)
        for i in range(n):
            valid = masked[i][masked[i] > -1.5]
            if valid.size == 0:
                r_vals[i] = 0.0
            else:
                kk = min(k, valid.size)
                top_k_vals = np.partition(valid, valid.size - kk)[-kk:]
                r_vals[i] = float(np.mean(top_k_vals))
        r_mean = r_vals

    matches: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        row = sim_mat[i]
        for j in range(i + 1, n):
            if cross_book_only and passages[i]["book_id"] == passages[j]["book_id"]:
                continue
            score = float(row[j])
            if score < min_semantic_sim:
                continue
            if apply_csls and r_mean is not None:
                csls_val = 2.0 * score - float(r_mean[i]) - float(r_mean[j])
                if csls_val < min_csls_margin and score < 0.92:
                    continue
            matches[(i, j)] = round(score, 6)
    return matches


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


def split_into_paragraph_windows(
    text: str,
    *,
    window_words: int = DEFAULT_PASSAGE_WINDOW_WORDS,
    overlap_words: int = DEFAULT_PASSAGE_OVERLAP_WORDS,
    strip_editorial: bool = False,
) -> List[str]:
    """Split a page/document into sliding-window paragraph chunks (100-150 words, ~30-word overlap)."""
    raw_txt = text or ""
    if strip_editorial:
        raw_txt, _, _ = strip_editorial_notes(raw_txt)
    cleaned = clean_shamela_text(strip_html_and_mathml(raw_txt))
    if not cleaned:
        return []

    win_size = max(50, int(window_words))
    overlap = max(0, min(int(overlap_words), win_size - 1))
    stride = max(1, win_size - overlap)

    # First split on Maqamah/chapter headings or blank lines
    sections = chunk_on_maqamah_and_sentence_boundaries(cleaned, max_chars=4000)
    paragraphs: List[str] = []
    for sec in sections:
        for para in re.split(r"\n\s*\n+", sec):
            p = para.strip()
            if p:
                paragraphs.append(p)
    if not paragraphs:
        paragraphs = [cleaned]

    # Fast path: short page/section fits in a single window
    total_words = sum(len(p.split()) for p in paragraphs)
    if total_words <= win_size:
        return ["\n\n".join(paragraphs)]

    # Build sliding windows over word stream while respecting paragraph breaks when possible
    all_words = " ".join(paragraphs).split()
    windows: List[str] = []
    start = 0
    while start < len(all_words):
        end = min(len(all_words), start + win_size)
        seg = all_words[start:end]
        if len(seg) < 15 and windows:
            break
        windows.append(" ".join(seg))
        if end >= len(all_words):
            break
        start += stride
    return windows or [cleaned]


def load_multibook_corpus(
    input_dir: Path,
    max_passages: int = DEFAULT_MAX_PASSAGES,
    *,
    window_words: int = DEFAULT_PASSAGE_WINDOW_WORDS,
    overlap_words: int = DEFAULT_PASSAGE_OVERLAP_WORDS,
    skip_toc: bool = DEFAULT_SKIP_TOC,
    strip_editorial_notes_flag: bool = DEFAULT_STRIP_EDITORIAL_NOTES,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Load multi-book passages via shared runner/corpus_loader.py with sliding-window paragraph chunking."""
    records = load_corpus_records(input_dir, max_pages=max_passages, min_chars=10)
    if skip_toc:
        records = [r for r in records if not is_toc_page(r)]
    total_removed_chars = 0
    total_removed_blocks = 0
    passages: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        rec_text = str(rec["text"])
        if strip_editorial_notes_flag:
            rec_text, r_chars, r_blocks = strip_editorial_notes(rec_text)
            total_removed_chars += r_chars
            total_removed_blocks += r_blocks
            if not rec_text.strip():
                continue
        sub_chunks = split_into_paragraph_windows(
            rec_text,
            window_words=window_words,
            overlap_words=overlap_words,
        )
        for sub_idx, chunk_txt in enumerate(sub_chunks):
            pid = rec["page_id"] if len(sub_chunks) == 1 else f"{rec['page_id']}#s{sub_idx + 1}"
            passages.append(
                {
                    "page_id": pid,
                    "book_id": rec["book_id"],
                    "book_title": rec["book_title"],
                    "juz": rec["volume"],
                    "page": rec["page"] if rec["page"] is not None else idx,
                    "citation": rec["citation"] or f"[{rec['book_title']}، #{idx}]",
                    "text": chunk_txt,
                }
            )
            if len(passages) >= max_passages:
                if stats_out is not None:
                    stats_out["editorial_notes_chars_removed"] = total_removed_chars
                    stats_out["editorial_notes_blocks_removed"] = total_removed_blocks
                return passages
    if stats_out is not None:
        stats_out["editorial_notes_chars_removed"] = total_removed_chars
        stats_out["editorial_notes_blocks_removed"] = total_removed_blocks
    return passages


_EMBED_WORKER = r'''
import gc
import json
import os
import sys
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

texts = cfg["texts"]
vecs = None
try:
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
finally:
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
'''


def _embed_passages(texts: List[str], model_name: str, hf_cache_dir: Path) -> np.ndarray:
    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_text_alignment.txt")
    if not constraints.exists():
        constraints = Path(__file__).resolve().parent / "constraints" / "lab_text_alignment.txt"
    py_bin = ensure_recipe_venv(
        "lab_text_alignment",
        packages=["transformers", "sentence-transformers", "polars", "pyarrow", "matplotlib", "arabic-reshaper", "python-bidi", "adjustText", "fpdf2", "uharfbuzz"],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "embed_worker.py"
        cfg_json = tdir / "cfg.json"
        out_npy = tdir / "vecs.npy"
        worker_py.write_text(_EMBED_WORKER, encoding="utf-8")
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
            raise RuntimeError(f"lab_text_alignment embed worker gagal:\n{tail}")
        return _l2_normalize(np.load(out_npy))


def _write_parquet(records: List[Dict[str, Any]], parquet_path: Path) -> bool:
    rows = records or [
        {
            "source_book": "",
            "target_book": "",
            "source_citation": "",
            "target_citation": "",
            "alignment_type": "none",
            "ngram_jaccard": 0.0,
            "ngram_containment": 0.0,
            "semantic_sim": 0.0,
            "combined_score": 0.0,
            "source_text": "",
            "target_text": "",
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


def _render_alignment_matrix_chart(
    alignments: List[Dict[str, Any]],
    books: List[str],
    output_dir: Path,
    min_semantic_sim: float = DEFAULT_MIN_SEMANTIC_SIM,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Render an RTL-safe inter-book similarity chart via runner/plot_utils.py.

    Uses a horizontal grouped bar chart (Jaccard vs Semantic) when 1..5 pairs exist,
    so small pair counts never collapse into a degenerate/empty matrix.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists())
        ensure_arabic_shaping_libs(auto_install=is_colab)
        configure_arabic_matplotlib(cache_dir=cache_dir)
        arabic_fp = None
        try:
            from matplotlib.font_manager import FontProperties  # type: ignore[import-not-found]

            fp_path = find_arabic_font(cache_dir=cache_dir, allow_download=is_colab)
            if fp_path is not None:
                arabic_fp = FontProperties(fname=str(fp_path))
        except Exception:
            arabic_fp = None
        fp_kw: Dict[str, Any] = {"fontproperties": arabic_fp} if arabic_fp is not None else {}

        if 1 <= len(alignments) <= 5:
            fig, ax = plt.subplots(figsize=(11.5, max(4.2, 1.6 + 0.9 * len(alignments))), dpi=200)
            y_pos = np.arange(len(alignments))
            bar_h = 0.34
            jac_vals = [float(a.get("ngram_jaccard") or 0.0) for a in alignments]
            sem_vals = [float(a.get("semantic_sim") or 0.0) for a in alignments]
            pair_labels = [
                ar(
                    f"{a.get('source_book', '')} <-> {a.get('target_book', '')} ({a.get('source_citation', '')})",
                    max_len=40,
                )
                for a in alignments
            ]

            ax.barh(y_pos + bar_h / 2, jac_vals[::-1], height=bar_h, color="#3b82f6", label=ar("Jaccard (Lexical)"))
            ax.barh(y_pos - bar_h / 2, sem_vals[::-1], height=bar_h, color="#10b981", label=ar("Semantic Sim"))
            ax.axvline(
                max(0.0, float(min_semantic_sim)),
                color="#dc2626",
                linestyle="--",
                linewidth=1.3,
                label=ar(f"min semantic sim={min_semantic_sim:.2f}"),
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(pair_labels[::-1], fontsize=10, **fp_kw)
            ax.set_xlim(0.0, 1.08)
            ax.set_xlabel(ar("Similarity Score"), fontsize=10)
            ax.set_title(ar("مقارنة أزواج التناص (Jaccard vs Semantic)"), fontsize=11, fontweight="bold", **fp_kw)
            ax.legend(fontsize=10, loc="lower right")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            fig.tight_layout()
            return save_figure_safely(
                fig,
                output_dir,
                filename="preview_chart.png",
                dpi=200,
                pad_inches=0.25,
                stage="lab_text_alignment._render_alignment_matrix_chart",
            )

        if not alignments:
            fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=200)
            ax.text(
                0.5,
                0.5,
                ar("لم يتم العثور على أزواج تناص تتجاوز العتبة المحددة"),
                ha="center",
                va="center",
                fontsize=11,
                transform=ax.transAxes,
                **fp_kw,
            )
            ax.set_title(ar("مقارنة أزواج التناص (Jaccard vs Semantic)"), fontsize=11, fontweight="bold", **fp_kw)
            ax.axis("off")
            fig.tight_layout()
            return save_figure_safely(
                fig,
                output_dir,
                filename="preview_chart.png",
                dpi=200,
                pad_inches=0.25,
                stage="lab_text_alignment._render_alignment_matrix_chart",
            )

        top_books = books[:12] if books else ["(no books)"]
        idx_map = {b: i for i, b in enumerate(top_books)}
        size = len(top_books)
        mat = np.zeros((size, size), dtype=np.float32)
        for al in alignments:
            b1 = al["source_book"]
            b2 = al["target_book"]
            if b1 in idx_map and b2 in idx_map:
                i, j = idx_map[b1], idx_map[b2]
                mat[i, j] += 1.0
                if i != j:
                    mat[j, i] += 1.0

        fig, (ax_mat, ax_hist) = plt.subplots(1, 2, figsize=(13.0, 5.8), dpi=200)
        im = ax_mat.imshow(mat, cmap="YlOrRd", aspect="auto")
        labels = [ar(b, max_len=28) for b in top_books]
        ax_mat.set_xticks(range(size))
        ax_mat.set_yticks(range(size))
        ax_mat.set_xticklabels(labels, rotation=30, ha="right", fontsize=10, **fp_kw)
        ax_mat.set_yticklabels(labels, fontsize=10, **fp_kw)
        ax_mat.set_title(ar("Inter-Book Alignment Matrix"), fontsize=11, fontweight="bold", **fp_kw)
        fig.colorbar(im, ax=ax_mat, label=ar("Aligned Pairs"), fraction=0.046, pad=0.04)

        scores = [max(0.0, float(a.get("semantic_sim") or 0.0)) for a in alignments]
        ax_hist.hist(scores, bins=min(20, max(5, len(scores))), color="#2563eb", alpha=0.85, edgecolor="white")
        ax_hist.axvline(
            max(0.0, float(min_semantic_sim)),
            color="#dc2626",
            linestyle="--",
            linewidth=1.4,
            label=ar(f"min semantic sim={min_semantic_sim:.2f}"),
        )
        max_x = max([1.0, max(scores) + 0.05] if scores else [1.0])
        ax_hist.set_xlim(left=0.0, right=max_x)
        ax_hist.set_xlabel(ar("Semantic Similarity (Cosine >= 0.0)"), fontsize=10)
        ax_hist.set_ylabel(ar("Pairs"), fontsize=10)
        ax_hist.set_title(ar("Semantic Similarity Distribution"), fontsize=11, fontweight="bold")
        ax_hist.legend(fontsize=10, loc="upper left")

        fig.tight_layout()
        return save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            dpi=200,
            pad_inches=0.25,
            stage="lab_text_alignment._render_alignment_matrix_chart",
        )
    except Exception as exc:
        log_plot_failure("lab_text_alignment._render_alignment_matrix_chart", exc)
        return None


def run(
    ctx: Any,
    *,
    embed_fn: Optional[Callable[[List[str], str, Path], np.ndarray]] = None,
) -> None:
    min_ngram_jaccard = float(
        ctx.params.get("min_ngram_jaccard")
        if ctx.params.get("min_ngram_jaccard") is not None
        else DEFAULT_MIN_NGRAM_JACCARD
    )
    min_semantic_sim = float(
        ctx.params.get("min_semantic_sim")
        if ctx.params.get("min_semantic_sim") is not None
        else DEFAULT_MIN_SEMANTIC_SIM
    )
    cross_book_only = bool(ctx.params.get("cross_book_only", True))
    match_mode = str(ctx.params.get("match_mode") or DEFAULT_MATCH_MODE).strip().lower()
    if match_mode not in _VALID_MATCH_MODES:
        raise ValueError(f"match_mode tidak valid: '{match_mode}'. Gunakan 'or' atau 'and'.")
    max_pairs = max(1, min(10_000, int(ctx.params.get("max_pairs") or DEFAULT_MAX_PAIRS)))
    max_pairs_per_passage = max(
        1,
        min(
            500,
            int(
                ctx.params.get("max_pairs_per_passage")
                if ctx.params.get("max_pairs_per_passage") is not None
                else DEFAULT_MAX_PAIRS_PER_PASSAGE
            ),
        ),
    )
    embedding_model = str(ctx.params.get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()
    max_passages = max(2, min(15_000, int(ctx.params.get("max_passages") or DEFAULT_MAX_PASSAGES)))
    window_words = int(
        ctx.params.get("window_words")
        if ctx.params.get("window_words") is not None
        else DEFAULT_PASSAGE_WINDOW_WORDS
    )
    overlap_words = int(
        ctx.params.get("overlap_words")
        if ctx.params.get("overlap_words") is not None
        else DEFAULT_PASSAGE_OVERLAP_WORDS
    )
    skip_toc = bool(ctx.params.get("skip_toc", DEFAULT_SKIP_TOC))
    strip_editorial_notes_flag = bool(
        ctx.params.get("strip_editorial_notes", DEFAULT_STRIP_EDITORIAL_NOTES)
    )
    deduplicate_overlapping = bool(
        ctx.params.get("deduplicate_overlapping_pairs", DEFAULT_DEDUPLICATE_OVERLAPPING_PAIRS)
    )

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat korpus multi-kitab untuk deteksi intertekstualitas...")
    corpus_stats: Dict[str, int] = {
        "editorial_notes_chars_removed": 0,
        "editorial_notes_blocks_removed": 0,
    }
    passages = load_multibook_corpus(
        ctx.input_dir,
        max_passages=max_passages,
        window_words=window_words,
        overlap_words=overlap_words,
        skip_toc=skip_toc,
        strip_editorial_notes_flag=strip_editorial_notes_flag,
        stats_out=corpus_stats,
    )
    if len(passages) < 2:
        raise FileNotFoundError("Korpus minimal memerlukan 2 paragraf/halaman untuk analisis text alignment.")

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    local_model_dir = find_local_hf_model_cache(
        embedding_model, [hf_cache_dir, Path(ctx.cache_dir)]
    )
    if local_model_dir is not None:
        ctx.report_progress(
            18,
            f"Cache lokal {embedding_model} ditemukan ({local_model_dir}) — melewati unduhan .tar.zst dari Drive.",
        )
    elif getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        hf_bundle = hf_model_bundle_name(embedding_model)
        ctx.report_progress(18, f"Menyinkronkan cache {hf_bundle} (.tar.zst) dari Google Drive...")
        if hasattr(ctx.drive_io, "sync_hf_model_cache"):
            ctx.drive_io.sync_hf_model_cache(embedding_model, hf_cache_dir)
        else:
            ctx.drive_io.sync_cache_bundle(hf_bundle, hf_cache_dir)

    ctx.report_progress(35, "Tahap 1/2: Deteksi kutipan verbatim & bait syair via MinHash/LSH shingling...")
    lexical_hits = detect_lexical_alignments_lsh(
        passages,
        min_jaccard=min_ngram_jaccard,
        cross_book_only=cross_book_only,
    )

    ctx.report_progress(60, f"Tahap 2/2: Deteksi parafrasa tematik lintas kitab via {embedding_model}...")
    do_embed = embed_fn or _embed_passages
    embeddings = do_embed([p["text"] for p in passages], embedding_model, hf_cache_dir)
    semantic_hits = detect_semantic_alignments(
        passages,
        embeddings,
        min_semantic_sim=min_semantic_sim,
        cross_book_only=cross_book_only,
    )

    all_pairs = set(lexical_hits.keys()) | set(semantic_hits.keys())
    norm_vecs = _l2_normalize(embeddings) if getattr(embeddings, "size", 0) > 0 else np.zeros((0, 0), dtype=np.float32)
    alignments: List[Dict[str, Any]] = []
    for i, j in all_pairs:
        p1, p2 = passages[i], passages[j]
        # Filter formulaic classical opening doxologies (basmalah/hamdalah/salawat) from cross-book pairs
        if is_formulaic_khutbah_opening(p1["text"]) and is_formulaic_khutbah_opening(p2["text"]):
            continue
        # Mandatory lexical re-scoring on every Stage 1 & Stage 2 candidate (prevents 0.0 verbatim bug)
        jac, cont = compute_best_lexical_overlap(p1["text"], p2["text"])
        if (i, j) in lexical_hits and lexical_hits[(i, j)] > jac:
            jac = lexical_hits[(i, j)]
        if (i, j) in semantic_hits:
            sem = semantic_hits[(i, j)]
        elif norm_vecs.size > 0 and i < norm_vecs.shape[0] and j < norm_vecs.shape[0]:
            sem = round(float(np.dot(norm_vecs[i], norm_vecs[j])), 6)
        else:
            sem = 0.0
        is_lexical = jac >= min_ngram_jaccard or cont >= DEFAULT_MIN_NGRAM_CONTAINMENT
        is_semantic = sem >= min_semantic_sim
        if match_mode == "and" and not (is_lexical and is_semantic):
            continue
        if is_lexical and is_semantic:
            kind = "both"
        elif is_lexical:
            kind = "verbatim_lexical"
        else:
            # Guard match_mode="or" semantic_paraphrase against 0%-lexical false positives (except ultra-high >=0.95 synonym matches)
            if (
                sem < 0.95
                and cont < DEFAULT_MIN_PARAPHRASE_LEXICAL_FLOOR
                and not _has_shared_content_4gram(p1["text"], p2["text"])
            ):
                continue
            kind = "semantic_paraphrase"
        lex_signal = max(jac, cont)
        sem_pos = max(0.0, sem)
        combined = round(max(lex_signal, sem_pos) + (0.15 * min(lex_signal, sem_pos)), 6)
        alignments.append(
            {
                "source_page_id": p1["page_id"],
                "target_page_id": p2["page_id"],
                "source_page": p1.get("page"),
                "target_page": p2.get("page"),
                "source_book": p1["book_title"],
                "target_book": p2["book_title"],
                "source_book_id": p1["book_id"],
                "target_book_id": p2["book_id"],
                "source_citation": p1["citation"],
                "target_citation": p2["citation"],
                "alignment_type": kind,
                "ngram_jaccard": jac,
                "ngram_containment": cont,
                "semantic_sim": sem,
                "combined_score": combined,
                "source_text": p1["text"],
                "target_text": p2["text"],
            }
        )

    alignments.sort(key=lambda r: (r["combined_score"], r["ngram_jaccard"], r["semantic_sim"]), reverse=True)
    raw_alignments_before_dedup = len(alignments)
    if deduplicate_overlapping and alignments:
        alignments = deduplicate_overlapping_pairs(alignments, page_gap=1)
    # Hubness mitigation: cap how many pairs any single passage can appear in
    if max_pairs_per_passage > 0:
        passage_deg: Dict[str, int] = defaultdict(int)
        filtered_alignments: List[Dict[str, Any]] = []
        for al in alignments:
            s_key = str(al.get("source_page_id") or al["source_citation"])
            t_key = str(al.get("target_page_id") or al["target_citation"])
            if passage_deg[s_key] >= max_pairs_per_passage or passage_deg[t_key] >= max_pairs_per_passage:
                continue
            passage_deg[s_key] += 1
            passage_deg[t_key] += 1
            filtered_alignments.append(al)
            if len(filtered_alignments) >= max_pairs:
                break
        alignments = filtered_alignments
    else:
        alignments = alignments[:max_pairs]

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_books = sorted({p["book_title"] for p in passages})
    counts_by_type = {
        "both": sum(1 for a in alignments if a["alignment_type"] == "both"),
        "verbatim_lexical": sum(1 for a in alignments if a["alignment_type"] == "verbatim_lexical"),
        "semantic_paraphrase": sum(1 for a in alignments if a["alignment_type"] == "semantic_paraphrase"),
    }

    payload = {
        "passages_analyzed": len(passages),
        "books_count": len(unique_books),
        "books": unique_books,
        "min_ngram_jaccard": min_ngram_jaccard,
        "min_semantic_sim": min_semantic_sim,
        "match_mode": match_mode,
        "max_pairs_per_passage": max_pairs_per_passage,
        "cross_book_only": cross_book_only,
        "skip_toc": skip_toc,
        "strip_editorial_notes": strip_editorial_notes_flag,
        "editorial_notes_blocks_removed": corpus_stats["editorial_notes_blocks_removed"],
        "editorial_notes_chars_removed": corpus_stats["editorial_notes_chars_removed"],
        "deduplicate_overlapping_pairs": deduplicate_overlapping,
        "raw_alignments_before_dedup": raw_alignments_before_dedup,
        "total_alignments": len(alignments),
        "counts_by_type": counts_by_type,
        "alignments": alignments,
    }
    (out_dir / "alignments.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_parquet(alignments, out_dir / "alignments.parquet")

    chart_path = _render_alignment_matrix_chart(
        alignments,
        unique_books,
        out_dir,
        min_semantic_sim=min_semantic_sim,
        cache_dir=Path(ctx.cache_dir) if getattr(ctx, "cache_dir", None) else None,
    )
    def _snip(txt: str, limit: int = 110) -> str:
        clean = _MULTI_SPACE_RE.sub(" ", str(txt or "")).strip()
        if len(clean) <= limit:
            return clean
        cut = clean[:limit].rfind(" ")
        return (clean[:cut] if cut > limit // 2 else clean[:limit]).rstrip(" ،؛:,.") + "…"

    top_quote_lines = [
        f"- [{a['alignment_type']}] {a['source_citation']} <-> {a['target_citation']} "
        f"(combined={a['combined_score']:.3f}, jaccard={a['ngram_jaccard']:.3f}, sem={a['semantic_sim']:.3f}) | "
        f"src: \"{_snip(a['source_text'])}\" <-> tgt: \"{_snip(a['target_text'])}\""
        for a in alignments[:10]
    ]
    render_report_pdf(
        out_dir,
        title="Intertextuality Report (Tanassus & Muqabalah)",
        sections=[
            (
                "Summary Metrics",
                f"Passages analyzed: {len(passages)} across {len(unique_books)} books.\n"
                f"Total alignments: {len(alignments)} "
                f"(both={counts_by_type['both']}, lexical={counts_by_type['verbatim_lexical']}, "
                f"semantic={counts_by_type['semantic_paraphrase']}).",
            ),
            ("Top Aligned Passages", "\n".join(top_quote_lines) or "No aligned pairs exceeded thresholds."),
        ],
        image_paths=[chart_path] if chart_path else None,
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
    )

    write_summary_markdown(
        out_dir,
        title="Intertextuality & Text Alignment (Tanassus & Muqabalah)",
        metadata={
            "passages_analyzed": len(passages),
            "books_count": len(unique_books),
            "min_ngram_jaccard": min_ngram_jaccard,
            "min_semantic_sim": min_semantic_sim,
            "match_mode": match_mode,
            "max_pairs_per_passage": max_pairs_per_passage,
            "cross_book_only": cross_book_only,
            "skip_toc": skip_toc,
            "strip_editorial_notes": strip_editorial_notes_flag,
            "editorial_notes_blocks_removed": corpus_stats["editorial_notes_blocks_removed"],
            "editorial_notes_chars_removed": corpus_stats["editorial_notes_chars_removed"],
            "deduplicate_overlapping_pairs": deduplicate_overlapping,
            "raw_alignments_before_dedup": raw_alignments_before_dedup,
            "total_alignments": len(alignments),
            "embedding_model": embedding_model,
        },
        highlights=[
            f"Detected {len(alignments)} aligned pairs across {len(unique_books)} books (raw before overlap dedup: {raw_alignments_before_dedup}).",
            f"Editorial notes filter (strip_editorial_notes={strip_editorial_notes_flag}): removed {corpus_stats['editorial_notes_blocks_removed']} blocks ({corpus_stats['editorial_notes_chars_removed']} chars).",
            f"Breakdown: {counts_by_type['both']} verbatim+semantic, {counts_by_type['verbatim_lexical']} lexical-only, {counts_by_type['semantic_paraphrase']} semantic paraphrase.",
            *(top_quote_lines[:5]),
        ],
    )
    ctx.report_progress(96, "lab_text_alignment selesai.")
