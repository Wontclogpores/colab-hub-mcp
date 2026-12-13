"""Shared Turats corpus preprocessing, frontmatter filtering, stratified sampling, and HF cache lookup."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Exclude Arabic-Indic digits (\u0660-\u0669) from the lookbehind so multi-digit
# standalone numbers like "٥١٦" are preserved while attached footnotes ("الكلمة١٢") are stripped.
ATTACHED_ARABIC_FOOTNOTE_RE = re.compile(
    r"(?<=[\u0600-\u065F\u066A-\u06FF])[\u0660-\u0669]+"
)
_ZERO_WIDTH_RE = re.compile(r"[\u200B\u200C\u200D\uFEFF]")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TASHKIL_AND_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ALIF_RE = re.compile(r"[أإآٱ]")

MODERN_FRONTMATTER_MARKERS: Tuple[str, ...] = (
    "مقدمة المحقق",
    "مقدمة التحقيق",
    "مقدمة عامة",
    "تصدير",
    "ترجمة المؤلف",
    "منهج التحقيق",
    "كلمة المحقق",
    "كلمة الناشر",
    "مقدمة الناشر",
    "مقدمة الطبعة",
    "وصف النسخ",
    "بطاقة الكتاب",
)

_NORMALIZED_FRONTMATTER_MARKERS: Tuple[str, ...] = tuple(
    _ALIF_RE.sub("ا", _TASHKIL_AND_TATWIL_RE.sub("", m)) for m in MODERN_FRONTMATTER_MARKERS
)

_MODEL_WEIGHT_GLOBS: Tuple[str, ...] = ("*.safetensors", "*.bin", "*.onnx", "*.pt")


def clean_shamela_text(text: str) -> str:
    """Remove Arabic-Indic footnote digits attached to words and normalize whitespace artifacts."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00A0", " ")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = ATTACHED_ARABIC_FOOTNOTE_RE.sub("", cleaned)

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    joined = "\n".join(lines)
    joined = _MULTI_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def _normalize_for_frontmatter_match(text: str) -> str:
    stripped = _TASHKIL_AND_TATWIL_RE.sub("", text or "")
    stripped = _ALIF_RE.sub("ا", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def is_modern_frontmatter_page(record: Dict[str, Any] | str) -> bool:
    """Return True if a page/record opens with modern editor paratext markers."""
    if isinstance(record, str):
        chapter = ""
        text = record
    else:
        chapter = str(record.get("chapter") or "")
        text = str(record.get("text") or record.get("content") or "")

    snippet = _normalize_for_frontmatter_match(f"{chapter}\n{text[:350]}")
    if not snippet:
        return False
    return any(marker in snippet for marker in _NORMALIZED_FRONTMATTER_MARKERS)


def filter_frontmatter_pages(
    records: Sequence[Dict[str, Any]],
    *,
    group_key: str = "book_id",
) -> List[Dict[str, Any]]:
    """Filter leading contiguous modern editor frontmatter pages per book.

    Stops skipping for a book as soon as the first author-body page is reached so
    mid-book quotations are never dropped. If all pages of a book match frontmatter,
    keeps that book's original pages untouched.
    """
    if not records:
        return []

    grouped_indices: Dict[str, List[int]] = {}
    group_order: List[str] = []
    for idx, rec in enumerate(records):
        gkey = str(rec.get(group_key) or "unknown")
        if gkey not in grouped_indices:
            grouped_indices[gkey] = []
            group_order.append(gkey)
        grouped_indices[gkey].append(idx)

    kept_indices: List[int] = []
    for gkey in group_order:
        indices = grouped_indices[gkey]
        book_kept: List[int] = []
        in_leading_frontmatter = True
        skipped_chapters: set[str] = set()

        for idx in indices:
            rec = records[idx]
            chap_norm = _normalize_for_frontmatter_match(str(rec.get("chapter") or ""))
            if in_leading_frontmatter:
                is_fm = is_modern_frontmatter_page(rec)
                if not is_fm and chap_norm and chap_norm in skipped_chapters:
                    is_fm = True
                if is_fm:
                    if chap_norm:
                        skipped_chapters.add(chap_norm)
                    continue
                in_leading_frontmatter = False
            book_kept.append(idx)

        if not book_kept:
            kept_indices.extend(indices)
        else:
            kept_indices.extend(book_kept)

    kept_indices.sort()
    return [records[i] for i in kept_indices]


def stratified_sample_pages(
    records: Sequence[Dict[str, Any]],
    max_pages: Optional[int],
    *,
    group_key: str = "book_id",
) -> List[Dict[str, Any]]:
    """Deterministically sample up to `max_pages` across groups via round-robin quotas."""
    if max_pages is None or max_pages <= 0 or len(records) <= max_pages:
        return list(records)

    groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    group_order: List[str] = []
    for idx, rec in enumerate(records):
        gkey = str(rec.get(group_key) or "unknown")
        if gkey not in groups:
            groups[gkey] = []
            group_order.append(gkey)
        groups[gkey].append((idx, rec))

    if len(group_order) <= 1:
        return list(records[:max_pages])

    quotas: Dict[str, int] = {g: 0 for g in group_order}
    remaining = int(max_pages)
    while remaining > 0:
        progressed = False
        for g in group_order:
            if remaining <= 0:
                break
            if quotas[g] < len(groups[g]):
                quotas[g] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected: List[Tuple[int, Dict[str, Any]]] = []
    for g in group_order:
        items = groups[g]
        q = quotas[g]
        if q <= 0:
            continue
        if q >= len(items):
            selected.extend(items)
        else:
            n = len(items)
            picked_positions = [int(i * n / q) for i in range(q)]
            for pos in picked_positions:
                selected.append(items[pos])

    selected.sort(key=lambda pair: pair[0])
    return [rec for _, rec in selected]


def _dir_has_valid_model_files(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    try:
        for pattern in _MODEL_WEIGHT_GLOBS:
            for p in candidate.rglob(pattern):
                if p.is_file() and p.stat().st_size > 0:
                    return True
        configs = [p for p in candidate.rglob("config.json") if p.is_file() and p.stat().st_size > 0]
        if configs:
            non_empty_files = [p for p in candidate.rglob("*") if p.is_file() and p.stat().st_size > 0]
            if len(non_empty_files) >= 2:
                return True
    except OSError:
        return False
    return False


def find_local_hf_model_cache(
    model_name: str,
    cache_dirs: Sequence[Path | str] = (),
) -> Optional[Path]:
    """Return local cached HuggingFace/SentenceTransformer directory for `model_name` if populated."""
    cleaned = str(model_name or "").strip()
    if not cleaned:
        return None

    direct = Path(cleaned)
    if "/" not in cleaned and "\\" not in cleaned:
        repo = cleaned
        hf_folder = f"models--{cleaned}"
        st_folder = cleaned
    else:
        parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
        if len(parts) >= 2:
            org, repo = parts[-2], parts[-1]
            hf_folder = f"models--{org}--{repo}"
            st_folder = f"{org}_{repo}"
        else:
            repo = parts[0]
            hf_folder = f"models--{repo}"
            st_folder = repo

    if direct.is_dir() and _dir_has_valid_model_files(direct):
        return direct

    roots: List[Path] = []
    seen_roots: set[str] = set()
    raw_roots: List[Path | str] = list(cache_dirs)
    for env_key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            raw_roots.append(val)
    raw_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    for r in raw_roots:
        rp = Path(r)
        key = str(rp)
        if key not in seen_roots:
            seen_roots.add(key)
            roots.append(rp)

    for root in roots:
        if not root.exists():
            continue
        candidates = (
            root / "hub" / hf_folder,
            root / hf_folder,
            root / "sentence_transformers" / st_folder,
            root / "sentence_transformers" / hf_folder,
            root / st_folder,
            root / repo,
        )
        for cand in candidates:
            if _dir_has_valid_model_files(cand):
                return cand
    return None
