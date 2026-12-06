"""GPU semantic embeddings, incremental SHA-256 cache, cross-book links, and theme clustering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from obsidian_ingest import SectionRecord, sanitize_obsidian_slug


@dataclass
class RelatedLink:
    target_uid: str
    target_book_slug: str
    target_note_stem: str
    target_title: str
    similarity: float


@dataclass
class ThemeCluster:
    theme_id: int
    label: str
    slug: str
    member_uids: List[str]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _default_embed_texts(texts: List[str], model_name: str) -> np.ndarray:
    import torch  # type: ignore[import-not-found]
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        try:
            model.half()
        except Exception:
            pass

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
    raise RuntimeError("Embedding gagal setelah OOM backoff.")


def _prepare_embed_input(sec: SectionRecord) -> str:
    header = f"{sec.book_title} — {sec.section_title}".strip(" —")
    snippet = sec.text[:4000]
    return f"{header}\n{snippet}" if header else snippet


def compute_or_load_embeddings(
    sections: List[SectionRecord],
    model_name: str = "BAAI/bge-m3",
    cache_npz_path: Optional[Path] = None,
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> np.ndarray:
    """Compute L2-normalized embeddings for sections, reusing cached vectors keyed by content_sha256."""
    if not sections:
        return np.zeros((0, 0), dtype=np.float32)

    cached: Dict[str, np.ndarray] = {}
    if cache_npz_path and cache_npz_path.exists():
        try:
            data = np.load(cache_npz_path, allow_pickle=False)
            cached_model = str(data["model_name"].item()) if "model_name" in data.files else ""
            if cached_model == model_name:
                keys = data["keys"]
                vecs = data["vectors"]
                for k, v in zip(keys, vecs):
                    cached[str(k)] = np.asarray(v, dtype=np.float32)
        except Exception:
            cached = {}

    missing_indices: List[int] = []
    missing_texts: List[str] = []
    for idx, sec in enumerate(sections):
        if sec.content_sha256 not in cached:
            missing_indices.append(idx)
            missing_texts.append(_prepare_embed_input(sec))

    if missing_texts:
        fn = embed_fn if embed_fn is not None else (lambda ts: _default_embed_texts(ts, model_name))
        new_vecs = _l2_normalize(fn(missing_texts))
        for idx, vec in zip(missing_indices, new_vecs):
            cached[sections[idx].content_sha256] = vec

    ordered = _l2_normalize(np.stack([cached[s.content_sha256] for s in sections], axis=0))

    if cache_npz_path is not None:
        cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
        unique_keys = list(cached.keys())
        unique_vecs = np.stack([cached[k] for k in unique_keys], axis=0).astype(np.float32)
        np.savez_compressed(
            cache_npz_path,
            model_name=np.array(model_name, dtype=str),
            keys=np.array(unique_keys, dtype=str),
            vectors=unique_vecs,
        )

    return ordered


def build_cross_book_links(
    sections: List[SectionRecord],
    embeddings: np.ndarray,
    note_stems: Dict[str, str],
    top_k: int = 5,
    min_similarity: float = 0.55,
) -> Dict[str, List[RelatedLink]]:
    """Build top-K cosine similarity links across distinct books (falling back to non-adjacent sections if 1 book)."""
    n = len(sections)
    result: Dict[str, List[RelatedLink]] = {s.section_uid: [] for s in sections}
    if n < 2 or embeddings.size == 0:
        return result

    sim_matrix = embeddings @ embeddings.T
    distinct_books = {s.book_slug for s in sections}
    multi_book = len(distinct_books) > 1

    for i, src in enumerate(sections):
        row = sim_matrix[i]
        candidates: List[tuple[float, int]] = []
        for j, tgt in enumerate(sections):
            if i == j:
                continue
            if multi_book:
                if tgt.book_slug == src.book_slug:
                    continue
            else:
                if abs(tgt.section_index - src.section_index) <= 1:
                    continue
            score = float(row[j])
            if score >= min_similarity:
                candidates.append((score, j))
        candidates.sort(key=lambda x: x[0], reverse=True)
        links: List[RelatedLink] = []
        for score, j in candidates[:top_k]:
            tgt = sections[j]
            links.append(
                RelatedLink(
                    target_uid=tgt.section_uid,
                    target_book_slug=tgt.book_slug,
                    target_note_stem=note_stems[tgt.section_uid],
                    target_title=tgt.section_title,
                    similarity=round(score, 4),
                )
            )
        result[src.section_uid] = links
    return result


def _numpy_kmeans(embeddings: np.ndarray, k: int, max_iter: int = 30) -> np.ndarray:
    """Deterministic spherical K-Means fallback using pure numpy."""
    n = embeddings.shape[0]
    rng = np.random.default_rng(42)
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = embeddings[init_idx].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        sims = embeddings @ centroids.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                mean_vec = embeddings[mask].mean(axis=0)
                norm = np.linalg.norm(mean_vec)
                centroids[c] = mean_vec / norm if norm > 1e-12 else centroids[c]
    return labels


def cluster_sections_into_themes(
    sections: List[SectionRecord],
    embeddings: np.ndarray,
    num_themes: Union[int, str] = "auto",
) -> List[ThemeCluster]:
    """Cluster sections into semantic themes and derive faithful labels from representative headings."""
    n = len(sections)
    if n == 0:
        return []

    if isinstance(num_themes, int) and num_themes >= 1:
        k = min(num_themes, n)
    else:
        k = max(1, min(12, round(math.sqrt(n / 2.0))))
        k = min(k, n)

    if k <= 1 or n < 2:
        labels = np.zeros(n, dtype=np.int64)
    else:
        try:
            from sklearn.cluster import KMeans  # type: ignore[import-not-found]

            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(embeddings)
        except Exception:
            labels = _numpy_kmeans(embeddings, k)

    clusters: List[ThemeCluster] = []
    used_slugs: set[str] = set()
    theme_num = 0
    for cid in sorted(set(int(x) for x in labels)):
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
        if not member_indices:
            continue
        theme_num += 1
        cluster_vecs = embeddings[member_indices]
        centroid = cluster_vecs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 1e-12:
            centroid = centroid / norm
        # Pick the most central section's heading as the faithful theme label (no LLM hallucination)
        sims = cluster_vecs @ centroid
        rep_idx = member_indices[int(np.argmax(sims))]
        rep_sec = sections[rep_idx]
        raw_label = rep_sec.section_title.strip() or f"Tema {theme_num}"
        base_slug = sanitize_obsidian_slug(raw_label, fallback=f"Tema_{theme_num:02d}", max_len=50)
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{suffix}"
            suffix += 1
        used_slugs.add(slug)

        clusters.append(
            ThemeCluster(
                theme_id=theme_num,
                label=raw_label[:80],
                slug=f"Tema_{theme_num:02d}_{slug}",
                member_uids=[sections[i].section_uid for i in member_indices],
            )
        )
    return clusters
