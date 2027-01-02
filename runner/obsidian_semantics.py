"""GPU semantic embeddings, incremental SHA-256 cache, cross-book links, and theme clustering."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np

try:
    from arabic_text import normalize_arabic_orthography
except ImportError:
    from runner.arabic_text import normalize_arabic_orthography
try:
    from corpus_utils import normalize_nfc, strip_html_and_mathml
except ImportError:
    from runner.corpus_utils import normalize_nfc, strip_html_and_mathml
from obsidian_ingest import SectionRecord, sanitize_obsidian_slug, sanitize_turats_title

DEFAULT_MIN_LINK_SIM = 0.65
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_EMBEDDING_DIM = 1024

_GENERIC_SECTION_TITLE_RE = re.compile(
    r"^(?:Bagian|Halaman|Page|Section|Chunk|Part)\s*\d*|\s*\[ج\s*\d+\s*/\s*ص\s*\d+\]|"
    r"^\s*(?:تنبيه(?:\s+(?:آخر|اخر))?|تنبيهات|فصل|باب|(?:ال)?مس[أا]لة(?:\s+(?:الأولى|الاولى|الاولي|الثانية|الثانيه|الثالثة|الثالثه|الرابعة|الرابعه|الخامسة|الخامسه))?|خاتمة|فائدة|تتمة|مقدمة|تمهيد|مبحث|ملحق)\s*(?:[\d\u0660-\u0669]+)?\s*[:\-–—.]*$",
    re.IGNORECASE,
)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_KEYPHRASE_TOKEN_RE = re.compile(r"[\u0621-\u064A]{3,}")
_LATIN_KEYPHRASE_TOKEN_RE = re.compile(r"[A-Za-z]{4,}")
_KEYPHRASE_TOKEN_RE = re.compile(r"[\u0621-\u064A]{3,}|[A-Za-z]{4,}")
_THEME_STOPWORDS = frozenset(
    {
        "في", "من", "على", "إلى", "الى", "عن", "أن", "ان", "إن", "كان", "كانت", "هذا", "هذه",
        "ذلك", "تلك", "التي", "الذي", "الذين", "وهو", "وهي", "كما", "لكن", "حتى", "منه", "منها",
        "فيه", "فيها", "عليه", "عليها", "إليه", "قال", "يقول", "قالت", "قالوا", "فقال", "ثم",
        "فإن", "وإن", "ولا", "وما", "وقد", "فقد", "ولم", "فلم", "ولكن", "ليس", "غير", "عند",
        "بين", "بعد", "قبل", "مع", "كل", "بعض", "أنه", "أنها", "إنه", "إنها", "لما", "إذا",
        "اذا", "حيث", "أبو", "أبي", "ابن", "حدثنا", "الحارث", "همام", "عيسى", "هشام",
        "كيف", "لماذا", "ماذا", "أين", "متى", "هل", "نعم", "بل", "أو", "أما", "إنما", "كأن",
        "لعل", "ليت", "منذ", "ربما", "سوف", "لقد", "فقط", "أيضا", "جدا", "نحو", "مثل", "نفس",
        "ذات", "جميع", "سائر", "أكثر", "أقل", "أول", "ثاني", "آخر", "أخرى", "لدى", "إليها",
        "إليهم", "عليهم", "فيهم", "منهم", "بها", "بهم", "لها", "لهم", "عنها", "عنهم", "معه",
        "معها", "بينها", "بينه", "بينهم", "فكان", "وكان", "تكون", "يكون", "يكن", "تكن", "صار",
        "أصبح", "ظل", "ليست", "يمكن", "يجب", "ينبغي", "أراد", "يريد", "ذكر", "يذكر", "روى",
        "يروي", "ورد", "جاء", "تأتي", "يأتي", "القول", "قول", "كتاب", "صفحة", "الجزء", "الكتاب",
        "المؤلف", "المحقق", "الطبعة", "دار", "مكتبة", "انظر", "راجع", "انتهى", "المصدر", "السابق",
        "الهامش", "حاشية", "تعليق", "فهرس", "وفي", "ومن", "وعلى", "وإلى", "وهذا", "وذلك",
        "وكيف", "والذي", "والتي", "ففي", "فمن", "فعلى", "فهذا", "فذلك", "وكذلك", "كذلك",
        "لذلك", "بذلك", "بهذا", "لهذا", "فهو", "فهي", "وهم", "فهم", "بما", "مما", "عما", "فيما",
        # Turats religious/structural boilerplate stopwords
        "الله", "تعالى", "تعالي", "رحمه", "صلى", "صلي", "وسلم", "قوله", "بيتا", "باب", "فصل",
        "تنبيه", "تنبيهات", "اخر", "مسألة", "مسالة", "المسألة", "المسالة", "خاتمة", "كتابه", "مقدمة", "المقدمة",
        "فائدة", "تتمة", "تمهيد", "مبحث", "ملحق",
        # V3.2 function words & numbered heading ordinals
        "وقال", "فلما", "بأنها", "بانها", "وإما", "واما",
        "إلا", "الا", "وإلا", "والا", "أنا", "انا", "وأنا", "وانا",
        "نحن", "أنت", "انت", "أنتم", "انتم", "هو", "هي", "هم", "هن",
        # V3.3C jarr + dhamir function words (preposition + attached pronoun)
        "لكم", "لهم", "لنا", "له", "لها", "لهما", "لهن", "لك", "لي",
        "عليهم", "عليكم", "علينا", "عليك", "عليهما", "عليهن",
        "فيهم", "فيكم", "فينا", "فيك", "فيهما", "فيهن",
        "منهم", "منكم", "منا", "منك", "منهما", "منهن",
        "بهم", "بكم", "بنا", "به", "بك", "بهما", "بهن",
        "إليهم", "اليهم", "إليكم", "اليكم", "إلينا", "الينا", "إليك", "اليك", "إليهما", "اليهما",
        "عنكم", "عنا", "عنه", "عنك", "عنهما",
        "الأولى", "الاولى", "الاولي", "الثانية", "الثانيه", "الثالثة", "الثالثه", "الرابعة", "الرابعه", "الخامسة", "الخامسه",
        # Wave 3 generic classical verbs & poetic boilerplate that hijack single-doc TF-IDF theme labels
        "يضر", "تضر", "كفى", "كفي", "يكفي", "سمع", "يسمع", "رأى", "راى", "راي", "يرى", "يري",
        "علم", "يعلم", "عرف", "يعرف", "جعل", "يجعل", "أخذ", "اخذ", "يأخذ", "ياخذ", "وجد", "يوجد",
        "شعر", "الشعر", "البيت", "الأبيات", "الابيات",
        # HTML/MathML & generic boilerplate
        "math", "msup", "mrow", "mfrac", "msub", "mspace", "mtext", "html", "span", "href",
        "http", "https", "nbsp", "style", "class", "display", "inline",
        "bagian", "halaman", "page", "section", "chunk", "yang", "dan", "dari", "untuk", "dengan",
        "this", "that", "with", "from", "have", "were", "their", "about",
    }
)


@dataclass
class RelatedLink:
    target_uid: str
    target_book_slug: str
    target_note_stem: str
    target_title: str
    similarity: float
    target_book_title: str = ""


@dataclass
class ThemeCluster:
    theme_id: int
    label: str
    slug: str
    member_uids: List[str]
    representative_uid: str = ""


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _default_embed_texts(
    texts: List[str],
    model_name: str,
    *,
    truncate_dim: int = DEFAULT_EMBEDDING_DIM,
) -> np.ndarray:
    import gc
    import torch  # type: ignore[import-not-found]
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st_kwargs: Dict[str, Any] = {
        "device": device,
        "tokenizer_kwargs": {"padding_side": "left"},
    }
    if truncate_dim and truncate_dim > 0:
        st_kwargs["truncate_dim"] = int(truncate_dim)
    if device == "cuda":
        st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    model = SentenceTransformer(model_name, **st_kwargs)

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
                return np.asarray(vecs, dtype=np.float32)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                    torch.cuda.empty_cache()
                    continue
                raise
        raise RuntimeError("Embedding gagal setelah OOM backoff.")
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def _prepare_embed_input(sec: SectionRecord) -> str:
    header = strip_html_and_mathml(f"{sec.book_title} — {sec.section_title}").strip(" —")
    snippet = strip_html_and_mathml(sec.text[:4000])
    combined = f"{header}\n{snippet}" if header else snippet
    return normalize_arabic_orthography(
        combined,
        strip_diacritics=True,
        normalize_alif=True,
        normalize_alif_maqsura=False,
        normalize_ta_marbuta=False,
    )


def compute_or_load_embeddings(
    sections: List[SectionRecord],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_npz_path: Optional[Path] = None,
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    expected_dim: Optional[int] = None,
) -> np.ndarray:
    """Compute L2-normalized embeddings for sections, reusing cached vectors only when embedding_model & dim match."""
    if not sections:
        return np.zeros((0, 0), dtype=np.float32)

    cached: Dict[str, np.ndarray] = {}
    if cache_npz_path and cache_npz_path.exists():
        try:
            with np.load(cache_npz_path, allow_pickle=False) as data:
                if "embedding_model" in data.files:
                    cached_model = str(data["embedding_model"].item())
                elif "model_name" in data.files:
                    cached_model = str(data["model_name"].item())
                else:
                    cached_model = ""
                vecs = np.asarray(data["vectors"], dtype=np.float32)
                dim_ok = True
                if expected_dim is not None and vecs.ndim == 2 and vecs.shape[0] > 0:
                    dim_ok = int(vecs.shape[1]) == int(expected_dim)
                if cached_model == model_name and dim_ok:
                    keys = data["keys"]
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
        emb_dim = int(unique_vecs.shape[1]) if unique_vecs.ndim == 2 else 0
        np.savez_compressed(
            cache_npz_path,
            embedding_model=np.array(model_name, dtype=str),
            model_name=np.array(model_name, dtype=str),
            embedding_dim=np.array(emb_dim, dtype=np.int32),
            keys=np.array(unique_keys, dtype=str),
            vectors=unique_vecs,
        )

    return ordered


def build_cross_book_links(
    sections: List[SectionRecord],
    embeddings: np.ndarray,
    note_stems: Dict[str, str],
    top_k: int = 5,
    min_similarity: float = DEFAULT_MIN_LINK_SIM,
    min_link_sim: Optional[float] = None,
    adaptive_fallback: bool = True,
    min_adaptive_floor: float = 0.50,
) -> Dict[str, List[RelatedLink]]:
    """Build top-K cosine similarity links across distinct books (with adaptive fallback if < 20% of notes)."""
    threshold = float(min_link_sim) if min_link_sim is not None else float(min_similarity)
    n = len(sections)
    result: Dict[str, List[RelatedLink]] = {s.section_uid: [] for s in sections}
    if n < 2 or embeddings.size == 0:
        return result

    sim_matrix = embeddings @ embeddings.T
    distinct_books = {s.book_slug for s in sections}
    multi_book = len(distinct_books) > 1
    fallback_pool: List[tuple[float, int, int]] = []

    for i, src in enumerate(sections):
        row = sim_matrix[i]
        candidates: List[tuple[float, int]] = []
        best_below: Optional[tuple[float, int]] = None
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
            if score >= threshold:
                candidates.append((score, j))
            elif adaptive_fallback and score >= min_adaptive_floor:
                if best_below is None or score > best_below[0]:
                    best_below = (score, j)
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
                    target_book_title=tgt.book_title or tgt.book_slug,
                )
            )
        result[src.section_uid] = links
        if not links and best_below is not None:
            fallback_pool.append((best_below[0], i, best_below[1]))

    if adaptive_fallback and fallback_pool and threshold > min_adaptive_floor:
        target_min_links = max(1, math.ceil(0.20 * n))
        current_links = sum(len(v) for v in result.values())
        if current_links < target_min_links:
            fallback_pool.sort(key=lambda x: x[0], reverse=True)
            for score, i, j in fallback_pool:
                if current_links >= target_min_links:
                    break
                src = sections[i]
                tgt = sections[j]
                if len(result[src.section_uid]) >= top_k:
                    continue
                result[src.section_uid].append(
                    RelatedLink(
                        target_uid=tgt.section_uid,
                        target_book_slug=tgt.book_slug,
                        target_note_stem=note_stems[tgt.section_uid],
                        target_title=tgt.section_title,
                        similarity=round(score, 4),
                        target_book_title=tgt.book_title or tgt.book_slug,
                    )
                )
                current_links += 1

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


def _book_mean_center(sections: List[SectionRecord], embeddings: np.ndarray) -> np.ndarray:
    """Subtract per-book mean vector when >= 2 books exist to reduce author/stylometric clustering bias."""
    by_book: Dict[str, List[int]] = {}
    for i, sec in enumerate(sections):
        by_book.setdefault(sec.book_slug, []).append(i)
    if len(by_book) < 2:
        return embeddings
    centered = embeddings.astype(np.float32).copy()
    for idxs in by_book.values():
        if len(idxs) >= 2:
            book_mean = centered[idxs].mean(axis=0, keepdims=True)
            centered[idxs] = centered[idxs] - book_mean
    return _l2_normalize(centered)


_WAW_INITIAL_LEXEMES = frozenset({
    "وجود", "وصف", "وضع", "وصل", "وصول", "وضوح", "وفاة", "وحدة", "وعد", "وعيد",
    "وقت", "وزن", "وطن", "وجه", "وجوه", "وجوب", "ولادة", "وسيلة", "وصية", "وهم",
    "ولي", "ولاية", "ورق", "وزير", "وفاء", "وقوع", "وقوف", "وسع", "وحي", "وصال",
    "وداد", "وحشة", "وقاية", "وساطة", "وسط", "وطد", "وفاق", "وقار", "ولاء",
})


def _strip_leading_waw_conjunction(tok: str) -> str:
    """Strip leading Arabic conjunction prefix 'و' (e.g. ومصطلح -> مصطلح, والتمام -> التمام) while keeping root-initial و words."""
    if len(tok) < 4 or not tok.startswith("و"):
        return tok
    if tok.startswith("وال") and len(tok) >= 5:
        return tok[1:]
    norm = tok.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")
    if norm in _WAW_INITIAL_LEXEMES or norm.startswith("وا"):
        return tok
    cand = tok[1:]
    return cand if len(cand) >= 3 else tok


def _is_stopword_token(tok: str) -> bool:
    low = tok.lower()
    if low in _THEME_STOPWORDS:
        return True
    norm = low.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")
    return norm in _THEME_STOPWORDS


def _extract_clean_tokens(raw_text: str, *, prefer_arabic_only: bool = True) -> List[str]:
    cleaned = strip_html_and_mathml(normalize_nfc(raw_text))
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    ar_tokens: List[str] = []
    for raw_tok in _ARABIC_KEYPHRASE_TOKEN_RE.findall(cleaned):
        if _is_stopword_token(raw_tok):
            continue
        tok = _strip_leading_waw_conjunction(raw_tok)
        if _is_stopword_token(tok):
            continue
        ar_tokens.append(tok)
    if ar_tokens or prefer_arabic_only:
        return ar_tokens
    return [t for t in _LATIN_KEYPHRASE_TOKEN_RE.findall(cleaned) if not _is_stopword_token(t)]


def _canonical_theme_key(tok: str) -> str:
    """Normalize Arabic token (strip diacritics, unify alif/ya/ta-marbuta, strip leading ال) for dedup/filtering."""
    s = _DIACRITICS_RE.sub("", normalize_nfc(tok)).lower()
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    if len(s) > 4 and s.startswith("ال"):
        s = s[2:]
    return s


def _collect_book_meta_excluded_tokens(sections: List[SectionRecord]) -> set[str]:
    """Collect normalized tokens from book titles and authors so they do not pollute theme labels."""
    excluded: set[str] = set()
    for sec in sections:
        for meta_val in (sec.book_title, sec.author):
            if not meta_val:
                continue
            for tok in _KEYPHRASE_TOKEN_RE.findall(_DIACRITICS_RE.sub("", normalize_nfc(meta_val))):
                canon = _canonical_theme_key(tok)
                if len(canon) >= 2:
                    excluded.add(canon)
    return excluded


def _extract_ctfidf_theme_label(
    member_indices: List[int],
    sections: List[SectionRecord],
    doc_freq: Counter[str],
    total_docs: int,
    fallback: str,
    excluded_tokens: Optional[set[str]] = None,
) -> str:
    """Extract top Arabic (or Latin if no Arabic exists) c-TF-IDF keyphrases for a theme cluster."""
    cluster_tf: Counter[str] = Counter()
    cluster_doc_freq: Counter[str] = Counter()
    excl = excluded_tokens or set()
    has_arabic = any(
        _ARABIC_KEYPHRASE_TOKEN_RE.search(_DIACRITICS_RE.sub("", strip_html_and_mathml(sections[idx].text[:2500])))
        for idx in member_indices
    )
    for idx in member_indices:
        raw = f"{sections[idx].section_title} {sections[idx].text[:2500]}"
        doc_terms: set[str] = set()
        for tok in _extract_clean_tokens(raw, prefer_arabic_only=has_arabic):
            if _canonical_theme_key(tok) in excl:
                continue
            cluster_tf[tok] += 1
            doc_terms.add(tok)
        for tok in doc_terms:
            cluster_doc_freq[tok] += 1
    if not cluster_tf:
        return fallback

    min_cluster_df = 2 if len(member_indices) >= 3 else 1

    def _rank_terms(req_cluster_df: int, enforce_max_df: bool) -> List[tuple[float, str]]:
        out: List[tuple[float, str]] = []
        for term, tf in cluster_tf.items():
            if cluster_doc_freq.get(term, 0) < req_cluster_df:
                continue
            df = max(1, doc_freq.get(term, 1))
            if enforce_max_df and total_docs >= 5 and (df / float(total_docs)) > 0.80:
                continue
            idf = math.log(1.0 + (total_docs / float(df)))
            # Weight by sublinear TF + cluster spread so a single noisy doc cannot hijack the cluster label
            spread = cluster_doc_freq.get(term, 1) / float(max(1, len(member_indices)))
            out.append(((1.0 + math.log(float(tf))) * idf * (0.5 + spread), term))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    scored = _rank_terms(min_cluster_df, enforce_max_df=True)
    if not scored and min_cluster_df > 1:
        scored = _rank_terms(1, enforce_max_df=True)
    if not scored:
        scored = _rank_terms(1, enforce_max_df=False)

    top_terms: List[str] = []
    seen_canon: set[str] = set()
    for _, term in scored:
        canon = _canonical_theme_key(term)
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        top_terms.append(term)
        if len(top_terms) >= 3:
            break
    return normalize_nfc(" — ".join(top_terms)) if top_terms else fallback


def cluster_sections_into_themes(
    sections: List[SectionRecord],
    embeddings: np.ndarray,
    num_themes: Union[int, str] = "auto",
    min_cluster_size: int = 2,
) -> List[ThemeCluster]:
    """Cluster sections into semantic themes with book mean-centering, min_cluster_size, and c-TF-IDF labels."""
    n = len(sections)
    if n == 0:
        return []

    if isinstance(num_themes, int) and num_themes >= 1:
        k = min(num_themes, n)
    else:
        k = max(1, min(12, round(math.sqrt(n / 2.0))))
        k = min(k, n)
    if min_cluster_size >= 2 and n >= min_cluster_size * 2:
        k = min(k, n // min_cluster_size)

    cluster_vecs_all = _book_mean_center(sections, embeddings)

    if k <= 1 or n < 2:
        labels = np.zeros(n, dtype=np.int64)
    else:
        try:
            from sklearn.cluster import KMeans  # type: ignore[import-not-found]

            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(cluster_vecs_all)
        except Exception:
            labels = _numpy_kmeans(cluster_vecs_all, k)

    # Enforce min_cluster_size >= 2 by merging singleton clusters into their nearest non-singleton centroid
    if min_cluster_size >= 2 and n >= min_cluster_size * 2:
        counts = Counter(int(x) for x in labels)
        valid_cids = [cid for cid, cnt in counts.items() if cnt >= min_cluster_size]
        if valid_cids and len(valid_cids) < len(counts):
            valid_centroids: Dict[int, np.ndarray] = {}
            for cid in valid_cids:
                idxs = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
                cvec = cluster_vecs_all[idxs].mean(axis=0)
                cnorm = np.linalg.norm(cvec)
                valid_centroids[cid] = cvec / cnorm if cnorm > 1e-12 else cvec
            for i, lbl in enumerate(labels):
                if int(lbl) not in valid_centroids:
                    best_cid = max(
                        valid_cids,
                        key=lambda cid: float(np.dot(cluster_vecs_all[i], valid_centroids[cid])),
                    )
                    labels[i] = best_cid

    # Precompute document frequency across sections for c-TF-IDF theme naming
    excluded_tokens = _collect_book_meta_excluded_tokens(sections)
    doc_freq: Counter[str] = Counter()
    for sec in sections:
        seen_in_doc = set(_extract_clean_tokens(f"{sec.section_title} {sec.text[:2500]}", prefer_arabic_only=False))
        doc_freq.update(seen_in_doc)

    clusters: List[ThemeCluster] = []
    used_slugs: set[str] = set()
    theme_num = 0
    for cid in sorted(set(int(x) for x in labels)):
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
        if not member_indices:
            continue
        theme_num += 1
        cluster_vecs = cluster_vecs_all[member_indices]
        centroid = cluster_vecs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 1e-12:
            centroid = centroid / norm
        # Pick the medoid section (closest to cluster centroid)
        sims = cluster_vecs @ centroid
        rep_idx = member_indices[int(np.argmax(sims))]
        rep_sec = sections[rep_idx]
        candidate_heading = sanitize_turats_title(strip_html_and_mathml(rep_sec.section_title.strip()))
        heading_tokens = _KEYPHRASE_TOKEN_RE.findall(_DIACRITICS_RE.sub("", candidate_heading))
        only_stopwords = bool(heading_tokens) and all(_is_stopword_token(t) for t in heading_tokens)
        has_ar_members = any(
            _ARABIC_KEYPHRASE_TOKEN_RE.search(_DIACRITICS_RE.sub("", strip_html_and_mathml(sections[idx].text[:1500])))
            for idx in member_indices
        )
        has_latin_in_heading = bool(_LATIN_KEYPHRASE_TOKEN_RE.search(candidate_heading))
        is_generic = (
            (not candidate_heading)
            or only_stopwords
            or (has_ar_members and has_latin_in_heading)
            or bool(_GENERIC_SECTION_TITLE_RE.search(candidate_heading))
        )
        if is_generic:
            raw_label = _extract_ctfidf_theme_label(
                member_indices=member_indices,
                sections=sections,
                doc_freq=doc_freq,
                total_docs=n,
                fallback=f"Tema {theme_num}",
                excluded_tokens=excluded_tokens,
            )
        else:
            raw_label = candidate_heading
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
                representative_uid=rep_sec.section_uid,
            )
        )
    return clusters
