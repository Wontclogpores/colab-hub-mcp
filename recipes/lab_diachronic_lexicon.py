"""Zone 3 Recipe (Turats — Meja E): Diachronic Lexicon, Word Sense Induction (UMAP + HDBSCAN), JSD/Cosine Drift & Awwal Isti'mal."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from corpus_loader import load_corpus_records
from plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
from reporting import (
    render_report_pdf,
    write_summary_markdown,
)
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_diachronic_lexicon",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_GROUP_BY = ("century", "book", "region")
DEFAULT_GROUP_BY = "book"
DEFAULT_MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-ca"
DEFAULT_MIN_CLUSTER_SIZE = 5
DEFAULT_MAX_OCCURRENCES_PER_TERM = 1500
CORPUS_EXTS = (".jsonl", ".txt", ".md", ".markdown", ".ara1")

_HARAKAT_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u064B-\u065F\u0670\u0640]+")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text by stripping harakat/tatwil and unifying alif/ta-marbuta/ya variants."""
    s = _HARAKAT_TATWIL_RE.sub("", text or "")
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي")
    return s.strip()


def normalize_arabic_root_key(text: str) -> str:
    """Strict normalization for root/lemma comparison (also collapses ة->ه and strips punctuation)."""
    s = normalize_arabic(text).replace("ة", "ه").replace(".", "")
    return "".join(_ARABIC_LETTER_RE.findall(s))


def _canonicalize_masdar_to_triliteral(norm: str) -> Optional[str]:
    """Derive triliteral root from common 4-letter masdar forms like بيان -> بين, كلام -> كلم."""
    if len(norm) != 4:
        return None
    # Pattern فَعَال / فِعَال / فُعَال (long alif at index 2): بيان -> بين, صيام -> صيم, كلام -> كلم
    if norm[2] == "ا" and norm[0] != "ا":
        return norm[0] + norm[1] + norm[3]
    # Pattern فَعُول / فَعِيل (long و/ي at index 2): دخول -> دخل, جميل -> جمل
    if norm[2] in ("و", "ي") and norm[0] != "ا":
        return norm[0] + norm[1] + norm[3]
    # Pattern تفع/مفع/حيلة (ta marbuta collapsed to ه at end): حيلة -> حيله -> حيل
    if norm[3] == "ه" and norm[0] != "ا":
        return norm[:3]
    return None


def build_root_regex(term: str) -> re.Pattern[str]:
    """Build a word-level regex matching an Arabic lemma/root and its inflected derivations.

    Prevents false subsequence matches across distinct roots (e.g. 'بيان' / ب-ي-ن will NEVER
    match 'بنيان' / ب-ن-ي) while accurately capturing derived verb/noun templates ('نتبين', 'مبين').
    """
    norm = normalize_arabic_root_key(term)
    if not norm:
        return re.compile(r"(?!x)x")

    # Derive canonical triliteral root when a 4-letter masdar/noun like بيان or حيلة is supplied
    derived_tri = _canonicalize_masdar_to_triliteral(norm)
    root_for_pattern = derived_tri if derived_tri else norm

    # Handle doubled final radical roots (e.g. حبب -> matches حب، يحب، محبة، أحباب)
    variants: List[str] = []
    if len(root_for_pattern) == 3 and root_for_pattern[1] == root_for_pattern[2]:
        c1, c2 = re.escape(root_for_pattern[0]), re.escape(root_for_pattern[1])
        variants.append(rf"{c1}[اوي]?{c2}(?:[اوي]?{c2})?")
    elif len(root_for_pattern) == 3:
        c1, c2, c3 = (re.escape(ch) for ch in root_for_pattern)
        # Allow valid morphological infixes (ا/و/ي/ت) between C1-C2 (NEVER 'ن' so ب-ي-ن != ب-ن-ي)
        # Handle hollow roots (middle و/ي/ا) e.g. بين -> بان/بيان/تبين/نتبين/مبين
        if root_for_pattern[1] in ("ي", "و", "ا"):
            c2_pat = r"[اوياى]"
            variants.append(rf"{c1}[ات]?{c2_pat}[اوي]?{c3}")
        elif root_for_pattern[2] in ("ي", "و", "ا"):
            variants.append(rf"{c1}[اويت]?{c2}[اوي]?[اوياى]?")
        else:
            variants.append(rf"{c1}[اويت]?{c2}[اوي]?{c3}")
    elif len(root_for_pattern) == 4:
        radicals = [re.escape(ch) for ch in root_for_pattern]
        variants.append("[اوي]?".join(radicals))
    else:
        variants.append(re.escape(norm))

    if norm != root_for_pattern:
        variants.append(re.escape(norm))

    prefix = r"(?:[وفبكل]?(?:ال)?|[وفبكل]?(?:است|مست|مت|نت|يت|تت|ات|ان|ت|ي|ن|ا|م|س)?)"
    suffix = r"(?:ون|ين|ان|ات|هم|هن|كم|كن|ها|نا|تم|تن|وا|[هةيكتنان])*"
    pat = rf"^{prefix}(?:{'|'.join(variants)}){suffix}$"
    return re.compile(pat)


def extract_hijri_century(record: Dict[str, Any], filename: str) -> Optional[int]:
    """Extract Hijri century from metadata or OpenITI filename prefix (e.g. 0310Tabari -> 4)."""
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


def extract_death_ah(record: Dict[str, Any], filename: str) -> Optional[int]:
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return year_ah
    ch = extract_hijri_century(record, filename)
    if ch is not None:
        return ch * 100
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


def load_corpus_passages(input_dir: Path, max_passages: int = 12_000) -> List[Dict[str, Any]]:
    """Load Arabic corpus passages via shared runner/corpus_loader.py with strict precedence."""
    records = load_corpus_records(input_dir, max_pages=max_passages, min_chars=10)
    passages: List[Dict[str, Any]] = []
    for rec in records:
        cent = rec["century_h"]
        dah = rec.get("death_ah")
        if dah is None and isinstance(cent, int) and cent > 0:
            dah = cent * 100
        passages.append(
            {
                "page_id": rec["page_id"],
                "book_id": rec["book_id"],
                "book_title": rec["book_title"],
                "author": rec.get("author", ""),
                "source_file": rec["source_file"],
                "page": rec["page"],
                "volume": rec["volume"],
                "citation": rec["citation"] or f"[{rec['book_title']}، ص {rec['page'] or 1}]",
                "century_h": cent,
                "death_ah": dah,
                "region": "unknown",
                "text": str(rec["text"])[:3000],
            }
        )
    return passages


def resolve_group_key(passage: Dict[str, Any], group_by: str) -> str:
    if group_by == "century":
        ch = passage.get("century_h")
        return f"{int(ch)}H" if isinstance(ch, (int, float)) and ch > 0 else "unknown_century"
    if group_by == "region":
        return str(passage.get("region") or "unknown").strip() or "unknown"
    return str(passage.get("book_title") or passage.get("book_id") or "unknown_book").strip() or "unknown_book"


def find_term_occurrences(
    passages: Sequence[Dict[str, Any]],
    target_terms: Sequence[str],
    group_by: str = DEFAULT_GROUP_BY,
    max_occurrences_per_term: int = DEFAULT_MAX_OCCURRENCES_PER_TERM,
    root_analyzer: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Locate target term/root occurrences across passages with surrounding context windows."""
    cleaned_terms = [t.strip() for t in target_terms if isinstance(t, str) and t.strip()]
    term_norms = {t: normalize_arabic_root_key(t) for t in cleaned_terms}
    term_regexes = {t: build_root_regex(t) for t in cleaned_terms}
    raw_by_term_group: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: defaultdict(list) for t in cleaned_terms}

    global_seq = 0
    for p in passages:
        text = str(p.get("text") or "")
        if not text:
            continue
        group_key = resolve_group_key(p, group_by)
        for m in _ARABIC_WORD_RE.finditer(text):
            raw_tok = m.group(0)
            norm_tok = normalize_arabic_root_key(raw_tok)
            if len(norm_tok) < 2:
                continue
            analyzed_root = None
            if root_analyzer is not None:
                try:
                    ar = root_analyzer(raw_tok)
                    analyzed_root = normalize_arabic_root_key(ar) if ar else None
                except Exception:
                    analyzed_root = None

            for term in cleaned_terms:
                t_norm = term_norms[term]
                matched = False
                if analyzed_root and analyzed_root == t_norm:
                    matched = True
                elif norm_tok == t_norm or term_regexes[term].match(norm_tok):
                    matched = True
                if not matched:
                    continue

                win_start = max(0, m.start() - 160)
                win_end = min(len(text), m.end() + 160)
                window_text = text[win_start:win_end]
                kwic_start = max(0, m.start() - 100)
                kwic_end = min(len(text), m.end() + 100)
                if kwic_start > 0:
                    sp_l = text.find(" ", kwic_start, m.start())
                    if sp_l != -1:
                        kwic_start = sp_l + 1
                if kwic_end < len(text):
                    sp_r = text.rfind(" ", m.end(), kwic_end)
                    if sp_r != -1:
                        kwic_end = sp_r
                kwic_snippet = (
                    text[kwic_start : m.start()]
                    + f"**{raw_tok}**"
                    + text[m.end() : kwic_end]
                ).strip()
                raw_by_term_group[term][group_key].append(
                    {
                        "term": term,
                        "matched_token": raw_tok,
                        "char_start_in_window": m.start() - win_start,
                        "char_end_in_window": m.end() - win_start,
                        "context_window": window_text,
                        "kwic_snippet": kwic_snippet,
                        "group_key": group_key,
                        "book_id": p.get("book_id", ""),
                        "book_title": p.get("book_title", ""),
                        "citation": p.get("citation", ""),
                        "century_h": p.get("century_h"),
                        "death_ah": p.get("death_ah"),
                        "region": p.get("region", "unknown"),
                        "seq_index": global_seq,
                    }
                )
                global_seq += 1

    # Stratified round-robin sampling across group_keys so later books are never starved
    occ_by_term: Dict[str, List[Dict[str, Any]]] = {}
    for term in cleaned_terms:
        g_map = raw_by_term_group[term]
        g_keys = sorted(g_map.keys())
        selected: List[Dict[str, Any]] = []
        if g_keys:
            cursors = {gk: 0 for gk in g_keys}
            while len(selected) < max_occurrences_per_term:
                progressed = False
                for gk in g_keys:
                    if len(selected) >= max_occurrences_per_term:
                        break
                    cur = cursors[gk]
                    if cur < len(g_map[gk]):
                        selected.append(g_map[gk][cur])
                        cursors[gk] = cur + 1
                        progressed = True
                if not progressed:
                    break
        selected.sort(key=lambda r: int(r.get("seq_index", 0)))
        occ_by_term[term] = selected

    return occ_by_term


def compute_jsd(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray, eps: float = 1e-12) -> float:
    """Compute base-2 Jensen-Shannon Divergence in [0.0, 1.0] between two discrete distributions."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    if pa.size == 0 or qa.size == 0 or pa.shape != qa.shape:
        return 0.0
    pa = np.clip(pa, 0.0, None)
    qa = np.clip(qa, 0.0, None)
    ps, qs = float(pa.sum()), float(qa.sum())
    if ps <= 0.0 or qs <= 0.0:
        return 0.0
    pa = pa / ps
    qa = qa / qs
    m = 0.5 * (pa + qa)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > eps
        if not np.any(mask):
            return 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))

    jsd = 0.5 * _kl(pa, m) + 0.5 * _kl(qa, m)
    return float(max(0.0, min(1.0, jsd)))


def compute_cosine_drift(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine drift = 1 - cosine_similarity(vec_a, vec_b), clamped to [0.0, 2.0]."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    cos_sim = float(np.dot(a, b) / (na * nb))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return float(max(0.0, min(2.0, 1.0 - cos_sim)))


def _pca_2d(embeddings: np.ndarray) -> np.ndarray:
    """Deterministic 2D projection via SVD/PCA fallback when UMAP is unavailable or N is small."""
    n = embeddings.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32)
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k = min(2, vt.shape[0])
    proj = x @ vt[:k].T
    if k < 2:
        proj = np.hstack([proj, np.zeros((n, 2 - k), dtype=np.float64)])
    return proj.astype(np.float32)


def _kmeans_fallback(coords: np.ndarray, k: int, max_iter: int = 25) -> np.ndarray:
    """Pure-numpy deterministic K-means fallback when HDBSCAN is unavailable or marks all points noise."""
    n = coords.shape[0]
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int32)
    # Deterministic spaced initialization
    idx = np.linspace(0, n - 1, k, dtype=int)
    centers = coords[idx].astype(np.float64).copy()
    x = coords.astype(np.float64)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            pts = x[labels == ci]
            if len(pts) > 0:
                centers[ci] = pts.mean(axis=0)
    return labels


def _merge_similar_sense_clusters(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cos_threshold: float = 0.85,
) -> np.ndarray:
    """Agglomeratively merge sense clusters whose embedding centroids have cosine similarity >= cos_threshold."""
    out = np.asarray(labels, dtype=np.int32).copy()
    embs = np.asarray(embeddings, dtype=np.float64)
    if out.size == 0 or embs.shape[0] != out.size:
        return out

    while True:
        cids = sorted({int(c) for c in out if int(c) >= 0})
        if len(cids) <= 1:
            break
        centroids: Dict[int, np.ndarray] = {}
        for cid in cids:
            vec = embs[out == cid].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            centroids[cid] = vec / norm if norm > 1e-12 else vec

        best_pair: Optional[Tuple[float, int, int]] = None
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                sim = float(np.dot(centroids[cids[i]], centroids[cids[j]]))
                if sim >= cos_threshold and (best_pair is None or sim > best_pair[0]):
                    best_pair = (sim, cids[i], cids[j])
        if best_pair is None:
            break
        _, keep_cid, drop_cid = best_pair
        out[out == drop_cid] = keep_cid

    # Relabel non-negative cluster IDs contiguously 0..K-1
    final_cids = sorted({int(c) for c in out if int(c) >= 0})
    remap = {old: new for new, old in enumerate(final_cids)}
    for idx in range(out.size):
        if out[idx] >= 0:
            out[idx] = remap[int(out[idx])]
    return out


def reduce_and_cluster_senses(
    embeddings: np.ndarray,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    use_umap: bool = True,
    use_hdbscan: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Reduce contextual token vectors to 2D (UMAP -> PCA fallback) and induce senses (HDBSCAN -> fallback).

    Small-sample guarantee:
    - If N == 0: returns empty arrays.
    - If N < max(4, min_cluster_size): skips UMAP/HDBSCAN, uses PCA 2D and assigns single cluster 0
      with `fallback_reason="small_sample"`.
    """
    embs = np.asarray(embeddings, dtype=np.float32)
    n = embs.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32), {
            "reducer": "none",
            "clusterer": "none",
            "fallback_reason": "empty",
        }

    adaptive_min = max(2, int(min_cluster_size), int(0.03 * n))
    if n < 50:
        adaptive_min = max(2, min(int(min_cluster_size), max(2, n // 6)))
    elif n >= 300:
        adaptive_min = max(adaptive_min, 12)
    eff_min = adaptive_min
    if n < max(4, eff_min):
        coords = _pca_2d(embs)
        labels = np.zeros(n, dtype=np.int32)
        return coords, labels, {
            "reducer": "pca_fallback",
            "clusterer": "single_cluster_fallback",
            "fallback_reason": "small_sample",
            "n_samples": n,
            "min_cluster_size": eff_min,
        }

    reducer_used = "pca_fallback"
    coords = None
    if use_umap:
        try:
            import umap  # type: ignore[import-not-found]

            n_neighbors = min(15, max(2, n // 3))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric="cosine",
                random_state=42,
            )
            coords = np.asarray(reducer.fit_transform(embs), dtype=np.float32)
            reducer_used = "umap"
        except Exception:
            coords = None
    if coords is None:
        coords = _pca_2d(embs)

    clusterer_used = "kmeans_fallback"
    fallback_reason: Optional[str] = None
    labels: Optional[np.ndarray] = None

    if use_hdbscan:
        try:
            import hdbscan  # type: ignore[import-not-found]

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=eff_min,
                metric="euclidean",
                cluster_selection_method="leaf" if n < 50 else "eom",
                cluster_selection_epsilon=0.05 if n < 50 else 0.15,
            )
            raw_labels = np.asarray(clusterer.fit_predict(coords), dtype=np.int32)
            non_noise = int(np.sum(raw_labels >= 0))
            n_clusters = len({int(x) for x in raw_labels if int(x) >= 0})
            if non_noise > 0 and not (n < 50 and (non_noise / n < 0.6 or n_clusters < 2)):
                labels = raw_labels
                clusterer_used = "hdbscan"
            else:
                fallback_reason = "hdbscan_small_sample_high_noise" if non_noise > 0 else "hdbscan_all_noise"
        except Exception:
            try:
                from sklearn.cluster import HDBSCAN as SkHDBSCAN  # type: ignore[import-not-found]

                clusterer = SkHDBSCAN(
                    min_cluster_size=eff_min,
                    cluster_selection_method="leaf" if n < 50 else "eom",
                    cluster_selection_epsilon=0.05 if n < 50 else 0.15,
                )
                raw_labels = np.asarray(clusterer.fit_predict(coords), dtype=np.int32)
                non_noise = int(np.sum(raw_labels >= 0))
                n_clusters = len({int(x) for x in raw_labels if int(x) >= 0})
                if non_noise > 0 and not (n < 50 and (non_noise / n < 0.6 or n_clusters < 2)):
                    labels = raw_labels
                    clusterer_used = "sklearn_hdbscan"
                else:
                    fallback_reason = "hdbscan_small_sample_high_noise" if non_noise > 0 else "hdbscan_all_noise"
            except Exception:
                fallback_reason = "hdbscan_unavailable"

    if labels is None:
        if n < eff_min * 2:
            labels = np.zeros(n, dtype=np.int32)
            clusterer_used = "single_cluster_fallback"
            fallback_reason = fallback_reason or "insufficient_for_split"
        else:
            # Cosine-space K-means with silhouette check for small samples
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            normed = embs / np.where(norms > 1e-8, norms, 1.0)
            best_k_labels = None
            best_sil = -1.0
            max_k = max(2, min(5, n // max(2, eff_min)))
            for k in range(2, max_k + 1):
                cand = _kmeans_fallback(normed, k=k)
                if len(set(cand.tolist())) < 2:
                    continue
                try:
                    from sklearn.metrics import silhouette_score  # type: ignore[import-not-found]

                    sil = float(silhouette_score(normed, cand, metric="cosine"))
                except Exception:
                    sil = 0.2
                if sil > best_sil:
                    best_sil = sil
                    best_k_labels = cand
            if best_k_labels is not None and best_sil >= 0.10:
                labels = best_k_labels
                clusterer_used = "cosine_kmeans_silhouette"
            else:
                labels = np.zeros(n, dtype=np.int32)
                clusterer_used = "single_cluster_fallback"
                fallback_reason = fallback_reason or "low_silhouette_single_sense"

    labels = _merge_similar_sense_clusters(embs, labels, cos_threshold=0.85)

    return coords, labels, {
        "reducer": reducer_used,
        "clusterer": clusterer_used,
        "fallback_reason": fallback_reason,
        "n_samples": n,
        "min_cluster_size": eff_min,
    }


def _group_sort_key(group_key: str, group_by: str) -> Tuple[int, str]:
    if group_by == "century":
        m = re.match(r"^(\d+)H$", group_key)
        if m:
            return (int(m.group(1)), group_key)
        return (9999, group_key)
    return (0, group_key)


def compute_term_drift_and_awwal_istimal(
    term: str,
    occurrences: Sequence[Dict[str, Any]],
    embeddings: np.ndarray,
    labels: np.ndarray,
    coords_2d: np.ndarray,
    group_by: str = DEFAULT_GROUP_BY,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate sense clusters, compute inter-group JSD & Cosine Drift, and record awwal isti'mal."""
    n = len(occurrences)
    cluster_rows: List[Dict[str, Any]] = []
    if n == 0:
        return cluster_rows, {
            "term": term,
            "total_occurrences": 0,
            "num_senses": 0,
            "groups": [],
            "pairwise_drift": [],
            "max_jsd": 0.0,
            "mean_jsd": 0.0,
            "max_cosine_drift": 0.0,
            "awwal_istimal": [],
        }

    unique_senses = sorted({int(x) for x in labels if int(x) >= 0})
    if not unique_senses:
        unique_senses = [-1]
    sense_to_idx = {sid: idx for idx, sid in enumerate(unique_senses)}

    by_group: Dict[str, List[int]] = defaultdict(list)
    by_sense: Dict[int, List[int]] = defaultdict(list)

    for i, occ in enumerate(occurrences):
        sid = int(labels[i])
        by_group[occ["group_key"]].append(i)
        by_sense[sid].append(i)
        cluster_rows.append(
            {
                "term": term,
                "sense_id": sid,
                "matched_token": occ["matched_token"],
                "group_key": occ["group_key"],
                "book_id": occ["book_id"],
                "book_title": occ["book_title"],
                "citation": occ["citation"],
                "century_h": occ.get("century_h"),
                "death_ah": occ.get("death_ah"),
                "region": occ.get("region", "unknown"),
                "umap_x": round(float(coords_2d[i, 0]), 5),
                "umap_y": round(float(coords_2d[i, 1]), 5),
                "context_window": occ["context_window"],
            }
        )

    group_min_date: Dict[str, Tuple[int, int]] = {}
    for g, idxs in by_group.items():
        deaths = [int(occurrences[i]["death_ah"]) for i in idxs if occurrences[i].get("death_ah") is not None]
        cents = [int(occurrences[i]["century_h"]) for i in idxs if occurrences[i].get("century_h") is not None]
        group_min_date[g] = (min(deaths) if deaths else 999999, min(cents) if cents else 9999)

    chronological_verified = all(
        group_min_date[g][0] < 999999 or group_min_date[g][1] < 9999 for g in by_group
    )
    if group_by == "century":
        ordered_groups = sorted(by_group.keys(), key=lambda g: _group_sort_key(g, group_by))
    else:
        ordered_groups = sorted(
            by_group.keys(),
            key=lambda g: (group_min_date[g][0], group_min_date[g][1], g),
        )
    group_dists: Dict[str, np.ndarray] = {}
    group_centroids: Dict[str, np.ndarray] = {}
    group_summaries: List[Dict[str, Any]] = []

    for g in ordered_groups:
        idxs = by_group[g]
        dist = np.zeros(len(unique_senses), dtype=np.float64)
        clustered_n = 0
        noise_n = 0
        for i in idxs:
            sid = int(labels[i])
            if sid < 0:
                noise_n += 1
            else:
                clustered_n += 1
            if sid in sense_to_idx:
                dist[sense_to_idx[sid]] += 1.0
        if dist.sum() == 0.0:
            dist[:] = 1.0 / len(unique_senses)
        else:
            dist /= dist.sum()
        group_dists[g] = dist
        centroid = embeddings[idxs].mean(axis=0)
        group_centroids[g] = centroid
        g_death = group_min_date[g][0] if group_min_date[g][0] < 999999 else None
        g_cent = group_min_date[g][1] if group_min_date[g][1] < 9999 else None
        group_summaries.append(
            {
                "group_key": g,
                "count": len(idxs),
                "total_count": len(idxs),
                "clustered_count": clustered_n,
                "noise_count": noise_n,
                "low_sample_size": len(idxs) < 3,
                "death_ah": g_death,
                "century_h": g_cent,
                "sense_distribution": {str(sid): round(float(dist[sense_to_idx[sid]]), 4) for sid in unique_senses},
            }
        )

    pairwise_drift: List[Dict[str, Any]] = []
    if group_by == "century":
        # Consecutive chronological transitions
        pairs = [(ordered_groups[i - 1], ordered_groups[i]) for i in range(1, len(ordered_groups))]
    else:
        # Pairwise comparisons across books/regions (chronologically ordered, capped at 45 pairs)
        pairs = [
            (ordered_groups[i], ordered_groups[j])
            for i in range(len(ordered_groups))
            for j in range(i + 1, len(ordered_groups))
        ][:45]

    for g1, g2 in pairs:
        jsd = compute_jsd(group_dists[g1], group_dists[g2])
        cos_d = compute_cosine_drift(group_centroids[g1], group_centroids[g2])
        pairwise_drift.append(
            {
                "from_group": g1,
                "to_group": g2,
                "jsd": round(jsd, 6),
                "cosine_drift": round(cos_d, 6),
                "low_sample_size": len(by_group[g1]) < 3 or len(by_group[g2]) < 3,
            }
        )

    # Awwal isti'mal (first attested occurrence) per sense cluster
    awwal_istimal: List[Dict[str, Any]] = []
    for sid in sorted(by_sense.keys()):
        if sid < 0 and len(by_sense) > 1:
            continue
        idxs = by_sense[sid]
        earliest_idx = min(
            idxs,
            key=lambda i: (
                occurrences[i].get("death_ah") if occurrences[i].get("death_ah") is not None else 999999,
                occurrences[i].get("century_h") if occurrences[i].get("century_h") is not None else 9999,
                occurrences[i].get("seq_index", i),
            ),
        )
        eo = occurrences[earliest_idx]
        top_tokens = [tok for tok, _ in Counter(occurrences[i]["matched_token"] for i in idxs).most_common(5)]
        kwic_ctx = eo.get("kwic_snippet")
        if not kwic_ctx:
            cw = str(eo.get("context_window") or "")
            s0 = int(eo.get("char_start_in_window") or 0)
            e0 = int(eo.get("char_end_in_window") or s0)
            tok = str(eo.get("matched_token") or "")
            if tok and 0 <= s0 < e0 <= len(cw):
                lo = max(0, s0 - 100)
                hi = min(len(cw), e0 + 100)
                kwic_ctx = cw[lo:s0] + f"**{cw[s0:e0]}**" + cw[e0:hi]
            else:
                kwic_ctx = cw[:240]
        awwal_istimal.append(
            {
                "sense_id": sid,
                "cluster_size": len(idxs),
                "top_surface_forms": top_tokens,
                "first_group": eo["group_key"],
                "first_book": eo["book_title"],
                "first_century_h": eo.get("century_h"),
                "first_death_ah": eo.get("death_ah"),
                "first_citation": eo["citation"],
                "first_context": kwic_ctx[:260],
            }
        )

    jsds = [p["jsd"] for p in pairwise_drift]
    cos_ds = [p["cosine_drift"] for p in pairwise_drift]
    return cluster_rows, {
        "term": term,
        "total_occurrences": n,
        "num_senses": len([s for s in unique_senses if s >= 0]),
        "chronological_order_verified": chronological_verified,
        "chronological_warning": (
            None
            if chronological_verified
            else "Metadata death_ah/century_h kosong pada sebagian/seluruh grup; urutan grup tidak dijamin kronologis."
        ),
        "noise_count": int(np.sum(labels < 0)),
        "groups": group_summaries,
        "pairwise_drift": pairwise_drift,
        "max_jsd": round(max(jsds), 6) if jsds else 0.0,
        "mean_jsd": round(float(np.mean(jsds)), 6) if jsds else 0.0,
        "max_cosine_drift": round(max(cos_ds), 6) if cos_ds else 0.0,
        "awwal_istimal": awwal_istimal,
    }


_EXTRACT_WORKER = r'''
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf_cache = cfg.get("hf_cache_dir")
if hf_cache:
    os.environ["HF_HOME"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache

model_name = cfg["model_name"]
occurrences = json.loads(Path(cfg["occ_path"]).read_text(encoding="utf-8"))
batch_size = int(cfg.get("batch_size") or 32)

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
model.to(device)
model.eval()
if device == "cuda":
    model.half()

all_vecs = []
for start in range(0, len(occurrences), batch_size):
    batch = occurrences[start : start + batch_size]
    texts = [o["context_window"] for o in batch]
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets_batch = enc.pop("offset_mapping").tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        # Average last 4 transformer hidden layers
        last4 = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)  # (B, T, H)
        last4 = last4.float().cpu().numpy()

    for b_idx, occ in enumerate(batch):
        c_start = int(occ["char_start_in_window"])
        c_end = int(occ["char_end_in_window"])
        offsets = offsets_batch[b_idx]
        span_indices = [
            ti for ti, (s, e) in enumerate(offsets)
            if e > s and not (e <= c_start or s >= c_end)
        ]
        if span_indices:
            vec = last4[b_idx, span_indices, :].mean(axis=0)
        else:
            # Fallback to [CLS] or mean of non-special tokens
            vec = last4[b_idx, 0, :]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        all_vecs.append(vec.astype(np.float32))

arr = np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)
np.save(cfg["out_npy"], arr)
'''


def _extract_contextual_embeddings_gpu(
    occurrences: List[Dict[str, Any]],
    model_name: str,
    hf_cache_dir: Path,
) -> np.ndarray:
    if not occurrences:
        return np.zeros((0, 768), dtype=np.float32)

    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_morphology_semantics.txt")
    py_bin = ensure_recipe_venv(
        "lab_morphology_semantics",
        packages=[
            "transformers",
            "umap-learn",
            "hdbscan",
            "scikit-learn",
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
        worker_py = tdir / "diachronic_extract.py"
        worker_py.write_text(_EXTRACT_WORKER, encoding="utf-8")
        occ_path = tdir / "occurrences.json"
        occ_path.write_text(json.dumps(occurrences, ensure_ascii=False), encoding="utf-8")
        out_npy = tdir / "vecs.npy"
        cfg_path = tdir / "cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "hf_cache_dir": str(hf_cache_dir),
                    "occ_path": str(occ_path),
                    "out_npy": str(out_npy),
                    "batch_size": 32,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run([str(py_bin), str(worker_py), str(cfg_path)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-3000:]
            raise RuntimeError(f"Meja E CAMeLBERT extraction gagal (exit {res.returncode}):\n{tail}")
        return np.load(out_npy)


def _write_parquet(rows: List[Dict[str, Any]], path: Path) -> bool:
    safe_rows = rows or [
        {
            "term": "",
            "sense_id": -1,
            "matched_token": "",
            "group_key": "",
            "book_id": "",
            "book_title": "",
            "citation": "",
            "century_h": None,
            "death_ah": None,
            "region": "",
            "umap_x": 0.0,
            "umap_y": 0.0,
            "context_window": "",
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


def _render_diachronic_chart(
    all_cluster_rows: List[Dict[str, Any]],
    term_metrics: List[Dict[str, Any]],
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
        log_plot_failure("lab_diachronic_lexicon.import_matplotlib", exc, report_progress=report_progress)
        return None

    try:
        configure_arabic_matplotlib(cache_dir=cache_dir)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: UMAP scatter of the primary (most frequent) term's induced senses
        primary = max(term_metrics, key=lambda m: m["total_occurrences"], default=None)
        if primary and primary["total_occurrences"] > 0:
            p_term = primary["term"]
            p_rows = [r for r in all_cluster_rows if r["term"] == p_term]
            xs = [r["umap_x"] for r in p_rows]
            ys = [r["umap_y"] for r in p_rows]
            sids = [r["sense_id"] for r in p_rows]
            scatter = axes[0].scatter(xs, ys, c=sids, cmap="tab10", alpha=0.8, s=26, edgecolors="none")
            axes[0].set_title(ar(f"UMAP Sense Clusters: {p_term}"))
            axes[0].set_xlabel("Dim 1")
            axes[0].set_ylabel("Dim 2")
            try:
                fig.colorbar(scatter, ax=axes[0], label="Sense ID", shrink=0.8)
            except Exception:
                pass
        else:
            axes[0].text(0.5, 0.5, "No occurrences matched", ha="center", va="center")
            axes[0].set_title("UMAP Sense Clusters")

        # Right: Bar chart of Max JSD per target term (RTL-safe Arabic labels)
        if term_metrics:
            labels = [ar(m["term"], max_len=28) for m in term_metrics]
            jsd_vals = [float(m["max_jsd"]) for m in term_metrics]
            bars = axes[1].barh(labels[::-1], jsd_vals[::-1], color="#2563eb")
            axes[1].set_xlim(0.0, max(1.0, max(jsd_vals, default=0.5) * 1.15))
            axes[1].set_xlabel("Max Jensen-Shannon Divergence (JSD)")
            axes[1].set_title(ar("Semantic Drift (JSD) per Target Term"))
            for bar, val in zip(bars, jsd_vals[::-1]):
                axes[1].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
        else:
            axes[1].set_title("Semantic Drift (JSD)")

        fig.tight_layout()
        return save_figure_safely(
            fig,
            output_dir,
            filename="preview_chart.png",
            stage="lab_diachronic_lexicon.savefig",
            report_progress=report_progress,
        )
    except Exception as exc:
        log_plot_failure("lab_diachronic_lexicon._render_diachronic_chart", exc, report_progress=report_progress)
        return None


def run(
    ctx: Any,
    extract_fn: Optional[Callable[[List[Dict[str, Any]], str, Path], np.ndarray]] = None,
    root_analyzer: Optional[Callable[[str], Optional[str]]] = None,
) -> None:
    raw_terms = ctx.params.get("target_terms")
    if not isinstance(raw_terms, list) or not [t for t in raw_terms if isinstance(t, str) and t.strip()]:
        raise ValueError("Parameter target_terms wajib berupa array berisi minimal 1 akar/lema Arab.")
    target_terms = [t.strip() for t in raw_terms if isinstance(t, str) and t.strip()][:30]

    group_by = str(ctx.params.get("group_by") or DEFAULT_GROUP_BY).lower().strip()
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"group_by tidak valid: '{group_by}'. Pilihan: {', '.join(VALID_GROUP_BY)}.")

    model_name = str(ctx.params.get("model_name") or DEFAULT_MODEL_NAME).strip()
    min_cluster_size = max(2, min(200, int(ctx.params.get("min_cluster_size") or DEFAULT_MIN_CLUSTER_SIZE)))
    max_occ = max(1, min(10_000, int(ctx.params.get("max_occurrences_per_term") or DEFAULT_MAX_OCCURRENCES_PER_TERM)))

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memuat korpus Arab untuk analisis diakronik Meja E...")
    passages = load_corpus_passages(Path(ctx.input_dir))
    if not passages:
        raise FileNotFoundError("Tidak ada korpus teks (.jsonl/.parquet/.mARkdown/.txt/.md) ditemukan pada drive_input.")

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    camel_cache_dir = Path(ctx.cache_dir) / "camel"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    camel_cache_dir.mkdir(parents=True, exist_ok=True)

    hf_synced = False
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(18, "Menyinkronkan cache CAMeLBERT-CA & HF dari ekosistem Meja A...")
        hf_synced = bool(ctx.drive_io.sync_cache_bundle("lab_meja_a_hf", hf_cache_dir))
        ctx.drive_io.sync_cache_bundle("camel_data_bert", camel_cache_dir)

    ctx.report_progress(28, f"Mencari kemunculan {len(target_terms)} akar/lema target (group_by={group_by})...")
    occ_by_term = find_term_occurrences(
        passages,
        target_terms=target_terms,
        group_by=group_by,
        max_occurrences_per_term=max_occ,
        root_analyzer=root_analyzer,
    )

    flat_occ: List[Dict[str, Any]] = []
    term_slices: Dict[str, Tuple[int, int]] = {}
    for term in target_terms:
        start = len(flat_occ)
        flat_occ.extend(occ_by_term[term])
        term_slices[term] = (start, len(flat_occ))

    ctx.report_progress(45, f"Ekstraksi contextual hidden states (4 layer terakhir) {model_name} untuk {len(flat_occ)} kemunculan...")
    extractor = extract_fn or _extract_contextual_embeddings_gpu
    all_embeddings = extractor(flat_occ, model_name, hf_cache_dir) if flat_occ else np.zeros((0, 768), dtype=np.float32)

    ctx.report_progress(70, "Menjalankan UMAP + HDBSCAN word sense induction & kalkulasi JSD/Cosine Drift...")
    all_cluster_rows: List[Dict[str, Any]] = []
    term_metrics: List[Dict[str, Any]] = []

    for term in target_terms:
        s_idx, e_idx = term_slices[term]
        t_occ = flat_occ[s_idx:e_idx]
        t_embs = all_embeddings[s_idx:e_idx] if e_idx > s_idx else np.zeros((0, 768), dtype=np.float32)
        coords_2d, labels, cluster_meta = reduce_and_cluster_senses(t_embs, min_cluster_size=min_cluster_size)
        rows, metrics = compute_term_drift_and_awwal_istimal(
            term=term,
            occurrences=t_occ,
            embeddings=t_embs,
            labels=labels,
            coords_2d=coords_2d,
            group_by=group_by,
        )
        metrics["clustering_meta"] = cluster_meta
        all_cluster_rows.extend(rows)
        term_metrics.append(metrics)

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_ok = _write_parquet(all_cluster_rows, out_dir / "sense_clusters.parquet")

    drift_payload = {
        "model_name": model_name,
        "group_by": group_by,
        "min_cluster_size": min_cluster_size,
        "max_occurrences_per_term": max_occ,
        "passages_loaded": len(passages),
        "total_occurrences": len(flat_occ),
        "parquet_native": parquet_ok,
        "terms": term_metrics,
    }
    (out_dir / "drift_metrics.json").write_text(
        json.dumps(drift_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ctx.report_progress(84, "Merender grafik klaster UMAP + JSD (savefig)...")
    t_chart = time.monotonic()
    chart_path = _render_diachronic_chart(
        all_cluster_rows,
        term_metrics,
        out_dir,
        cache_dir=Path(ctx.cache_dir),
        report_progress=ctx.report_progress,
    )
    chart_elapsed = time.monotonic() - t_chart
    if hasattr(ctx, "log_stage"):
        ctx.log_stage("chart_savefig", elapsed_s=chart_elapsed, cache_status="local_fonts")

    highlights: List[str] = [
        f"Analyzed {len(flat_occ)} occurrences across {len(target_terms)} target terms (group_by={group_by}, model={model_name}).",
    ]
    awwal_lines: List[str] = []
    for tm in term_metrics:
        highlights.append(
            f"Term `{tm['term']}`: {tm['total_occurrences']} occ, {tm['num_senses']} induced senses, "
            f"max JSD={tm['max_jsd']:.4f}, max Cosine Drift={tm['max_cosine_drift']:.4f}."
        )
        for aw in tm["awwal_istimal"][:3]:
            awwal_lines.append(
                f"- `{tm['term']}` [Sense {aw['sense_id']}, n={aw['cluster_size']}] "
                f"Awwal Isti'mal: {aw['first_citation']} ({aw['first_group']}) — {aw['first_context'][:140]}"
            )

    ctx.report_progress(88, "Merender laporan PDF Meja E (font lokal, timeout 60s)...")
    t_pdf = time.monotonic()
    render_report_pdf(
        out_dir,
        title="Meja E — Diachronic Lexicon & Word Sense Induction",
        sections=[
            ("Drift & Clustering Summary", "\n".join(highlights)),
            ("Awwal Isti'mal (First Attested Sense Uses)", "\n".join(awwal_lines) or "No matched occurrences."),
        ],
        image_paths=[chart_path] if chart_path else None,
        rtl=True,
        cache_dir=Path(ctx.cache_dir),
        allow_font_download=False,
        timeout_sec=60.0,
        log_fn=lambda m: sys.stdout.write(f"[lab_diachronic_lexicon] {m}\n"),
    )
    pdf_elapsed = time.monotonic() - t_pdf
    if hasattr(ctx, "log_stage"):
        ctx.log_stage("pdf_render", elapsed_s=pdf_elapsed, cache_status="local_fonts")

    if not hf_synced and getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if hf_cache_dir.exists() and any(hf_cache_dir.rglob("*")):
            ctx.report_progress(93, "Mengunggah cache HF ke Drive (.tar.zst)...")
            ctx.drive_io.upload_cache_bundle_atomic("lab_meja_a_hf", hf_cache_dir)

    write_summary_markdown(
        out_dir,
        title="Meja E — Diachronic Lexicon (Induksi Makna & Pergeseran Semantik)",
        metadata={
            "model_name": model_name,
            "group_by": group_by,
            "target_terms": target_terms,
            "min_cluster_size": min_cluster_size,
            "max_occurrences_per_term": max_occ,
            "passages_loaded": len(passages),
            "total_occurrences": len(flat_occ),
        },
        highlights=highlights + awwal_lines[:6],
    )
    ctx.report_progress(96, "Meja E (lab_diachronic_lexicon) selesai.")
