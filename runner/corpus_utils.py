"""Shared Turats corpus preprocessing, frontmatter filtering, stratified sampling, and HF cache lookup."""

from __future__ import annotations

import hashlib
import html
import os
import re
import unicodedata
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
    "حقوق الطبع",
    "جميع الحقوق محفوظة",
    "رقم الإيداع",
    "بيانات الكتاب",
    "معلومات الكتاب",
    "صفحة العنوان",
)

_NORMALIZED_FRONTMATTER_MARKERS: Tuple[str, ...] = tuple(
    _ALIF_RE.sub("ا", _TASHKIL_AND_TATWIL_RE.sub("", m)) for m in MODERN_FRONTMATTER_MARKERS
)

_BIBLIO_CARD_FIELDS: Tuple[str, ...] = (
    "الكتاب:",
    "المؤلف:",
    "المحقق:",
    "الناشر:",
    "الطبعة:",
    "عدد الاجزاء:",
    "سنة النشر:",
    "تاريخ النشر:",
    "دار النشر",
    "دار الكتب",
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
    """Return True if a page/record opens with modern editor paratext or cover/copyright metadata."""
    if isinstance(record, str):
        chapter = ""
        text = record
    else:
        chapter = str(record.get("chapter") or "")
        text = str(record.get("text") or record.get("content") or "")

    snippet = _normalize_for_frontmatter_match(f"{chapter}\n{text[:350]}")
    if not snippet:
        return False
    if any(marker in snippet for marker in _NORMALIZED_FRONTMATTER_MARKERS):
        return True
    biblio_snippet = _normalize_for_frontmatter_match(f"{chapter}\n{text[:450]}")
    biblio_hits = sum(1 for field in _BIBLIO_CARD_FIELDS if field in biblio_snippet)
    return biblio_hits >= 2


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
                is_fm = bool(rec.get("is_frontmatter")) or is_modern_frontmatter_page(rec)
                if not is_fm and chap_norm and chap_norm in skipped_chapters:
                    is_fm = True
                if is_fm:
                    if chap_norm:
                        skipped_chapters.add(chap_norm)
                    continue
                in_leading_frontmatter = False
            if bool(rec.get("is_backmatter")) or bool(rec.get("is_frontmatter")):
                continue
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


# ---------------------------------------------------------------------------
# Shared Unicode NFC, filename slug, HTML/MathML cleaning, TOC, & metadata
# ---------------------------------------------------------------------------

_ARABIC_WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]+")
_MATHML_BLOCK_RE = re.compile(r"(?is)<math\b[^>]*>.*?</math>")
_MATHML_STRAY_RE = re.compile(r"(?is)</?math\b[^>]*>")
_SUP_FOOTNOTE_RE = re.compile(r"(?is)<sup\b[^>]*>\s*[\d\u0660-\u0669*†]+\s*</sup>")
_HTML_BREAK_RE = re.compile(r"(?is)<\s*(?:br\s*/?|/p|/div)\s*>")
_HTML_TAG_RE = re.compile(r"(?is)</?[a-zA-Z][^>]*>")
_TELEGRAM_URL_RE = re.compile(
    r"(?i)(?:https?://(?:t\.me|telegram\.me|telegram\.dog)/\S+|\bt\.me/\S+)"
)
_ASCII_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TOC_HEADER_RE = re.compile(
    r"^(?:فهرس(?:ت)?\s+(?:الموضوعات|الكتاب|المحتويات|الابواب|المسائل|الفصول|العام|الجزء(?:\s+\S+){0,3})|"
    r"الفهرس(?:ت)?(?:\s+(?:العام|الموضوعي))?|قائمة\s+المحتويات|المحتويات|"
    r"ثبت\s+الموضوعات|كشاف\s+الموضوعات)\s*[:\-–—.]*$"
)
_TOC_DOT_PAGE_RE = re.compile(
    r"(?:\.{2,}|…|\s{2,}|\t|[-–—])\s*[\d\u0660-\u0669]{1,4}\s*$"
)
_TOC_TRAILING_PAGE_RE = re.compile(r"\s+[\d\u0660-\u0669]{1,4}\s*$")
_TOC_NUMBERED_PREFIX_RE = re.compile(
    r"^\s*(?:[\d\u0660-\u0669]{1,3}\s*[\.\-\)\:]\s+|\(\s*[\d\u0660-\u0669]{1,3}\s*\)\s+|"
    r"(?:باب|فصل|مبحث|المبحث|مسالة|المسالة|مطلب|المطلب|مقدمة|خاتمة|المقامة|القسم|الجزء)\s+)"
)

_ARABIC_TRANSLIT_MAP: Dict[str, str] = {
    "ا": "a", "أ": "a", "إ": "a", "آ": "a", "ٱ": "a",
    "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "h", "خ": "kh",
    "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s", "ش": "sh",
    "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh",
    "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "h", "و": "w", "ي": "y", "ى": "a", "ؤ": "w", "ئ": "y", "ء": "",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
}

UNIFIED_CORPUS_FIELDS: Tuple[str, ...] = (
    "book_id",
    "page_id",
    "juz",
    "volume",
    "page",
    "title",
    "book_title",
    "author",
    "death_ah",
    "century_h",
    "chapter",
    "text",
    "source_file",
    "source_type",
    "is_frontmatter",
)


def normalize_nfc(text: Any) -> str:
    """Normalize any text value to Unicode NFC."""
    if text is None:
        return ""
    return unicodedata.normalize("NFC", str(text))


def clean_book_id(raw: Any, fallback: str = "unknown") -> str:
    """Normalize book_id to Unicode NFC and strip surrounding whitespace and underscores."""
    cleaned = normalize_nfc(raw).strip().strip("_").strip()
    if cleaned:
        return cleaned
    fb = normalize_nfc(fallback).strip().strip("_").strip()
    return fb or "unknown"


def _transliterate_arabic_to_slug(text: str, max_len: int = 40) -> str:
    nfc = _TASHKIL_AND_TATWIL_RE.sub("", normalize_nfc(text))
    buf: List[str] = []
    for ch in nfc:
        if ch in _ARABIC_TRANSLIT_MAP:
            buf.append(_ARABIC_TRANSLIT_MAP[ch])
        elif ch.isascii() and ch.isalnum():
            buf.append(ch.lower())
        else:
            buf.append("_")
    collapsed = re.sub(r"_+", "_", "".join(buf)).strip("_")
    if len(collapsed) <= max_len:
        return collapsed
    parts = collapsed.split("_")
    out: List[str] = []
    cur_len = 0
    for part in parts:
        if not part:
            continue
        added = len(part) + (1 if out else 0)
        if out and cur_len + added > max_len:
            break
        if not out and len(part) > max_len:
            return part[:max_len].rstrip("_")
        out.append(part)
        cur_len += added
    return "_".join(out)


def safe_book_filename_id(book_id: str, *, used: Optional[set[str]] = None) -> str:
    """Return a unique, OS-safe, NFC-normalized filename ID (never falls back to 'unknown')."""
    nfc_id = normalize_nfc(book_id).strip().strip("_").strip()
    if nfc_id and _ASCII_SAFE_ID_RE.fullmatch(nfc_id):
        base = nfc_id
    else:
        sha8 = hashlib.sha256((nfc_id or "empty").encode("utf-8")).hexdigest()[:8]
        slug = _transliterate_arabic_to_slug(nfc_id, max_len=40) if nfc_id else ""
        base = f"{slug}_{sha8}" if slug else sha8
    cand = normalize_nfc(base)
    if used is not None:
        idx = 2
        while cand in used:
            cand = normalize_nfc(f"{base}_{idx}")
            idx += 1
        used.add(cand)
    return cand


def strip_html_and_mathml(text: str, *, strip_telegram_urls: bool = False) -> str:
    """Strip MathML blocks, HTML tags (sup/br/b/etc.), and optionally Telegram URLs."""
    if not text:
        return ""
    cleaned = normalize_nfc(text)
    cleaned = _MATHML_BLOCK_RE.sub(" ", cleaned)
    cleaned = _MATHML_STRAY_RE.sub(" ", cleaned)
    cleaned = _SUP_FOOTNOTE_RE.sub("", cleaned)
    cleaned = _HTML_BREAK_RE.sub("\n", cleaned)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.replace("\u00A0", " ")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    if strip_telegram_urls:
        cleaned = _TELEGRAM_URL_RE.sub("", cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    joined = "\n".join(lines)
    joined = _MULTI_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def detect_ocr_repetition_loop(text: str, threshold: int = 10) -> Optional[Tuple[str, int]]:
    """Return (word, run_len) if any word repeats > threshold consecutive times."""
    if not text:
        return None
    stripped = _TASHKIL_AND_TATWIL_RE.sub("", strip_html_and_mathml(text))
    tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", stripped)
    if len(tokens) <= threshold:
        return None
    prev = tokens[0]
    run_len = 1
    for tok in tokens[1:]:
        if tok == prev:
            run_len += 1
            if run_len > threshold:
                return prev, run_len
        else:
            prev = tok
            run_len = 1
    return None


def count_arabic_words(text: str) -> int:
    """Count Arabic word tokens after stripping HTML/MathML tags and diacritics."""
    if not text:
        return 0
    cleaned = _TASHKIL_AND_TATWIL_RE.sub("", strip_html_and_mathml(text))
    return len(_ARABIC_WORD_RE.findall(cleaned))


def mark_frontmatter_pages(
    records: Sequence[Dict[str, Any]],
    *,
    group_key: str = "book_id",
) -> List[Dict[str, Any]]:
    """Annotate leading contiguous modern editor frontmatter pages per book with `is_frontmatter`."""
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

    out = [dict(r) for r in records]
    for gkey in group_order:
        indices = grouped_indices[gkey]
        in_leading = True
        skipped_chapters: set[str] = set()
        for idx in indices:
            rec = out[idx]
            existing = rec.get("is_frontmatter")
            chap_norm = _normalize_for_frontmatter_match(str(rec.get("chapter") or ""))
            if in_leading:
                is_fm = True if existing is True else is_modern_frontmatter_page(rec)
                if not is_fm and chap_norm and chap_norm in skipped_chapters:
                    is_fm = True
                if is_fm:
                    rec["is_frontmatter"] = True
                    if chap_norm:
                        skipped_chapters.add(chap_norm)
                    continue
                in_leading = False
            if is_toc_page(rec):
                rec["is_backmatter"] = True
                rec["is_frontmatter"] = True
            else:
                rec["is_frontmatter"] = bool(existing) if isinstance(existing, bool) else False
    return out


def is_toc_page(record: Dict[str, Any] | str) -> bool:
    """Return True if a page/record is a table-of-contents (fihris al-maudhu'at) page."""
    if isinstance(record, str):
        chapter = ""
        text = record
    else:
        chapter = str(record.get("chapter") or "")
        text = str(record.get("text") or record.get("content") or "")

    cleaned_chap = _normalize_for_frontmatter_match(strip_html_and_mathml(chapter))
    if cleaned_chap and _TOC_HEADER_RE.match(cleaned_chap):
        return True

    cleaned_text = strip_html_and_mathml(text)
    if not cleaned_text:
        return False

    head_lines = [
        _normalize_for_frontmatter_match(ln)
        for ln in cleaned_text[:350].splitlines()
        if ln.strip()
    ]
    for ln in head_lines[:3]:
        if _TOC_HEADER_RE.match(ln):
            return True

    lines = [
        _normalize_for_frontmatter_match(ln)
        for ln in cleaned_text.splitlines()
        if ln.strip()
    ]
    if len(lines) >= 5:
        mean_words = sum(len(ln.split()) for ln in lines) / float(len(lines))
        if mean_words <= 14.0:
            toc_like = 0
            for ln in lines:
                words = ln.split()
                if (
                    _TOC_DOT_PAGE_RE.search(ln)
                    or (len(words) <= 12 and _TOC_TRAILING_PAGE_RE.search(ln))
                    or _TOC_NUMBERED_PREFIX_RE.match(ln)
                ):
                    toc_like += 1
            if toc_like >= 5 and (toc_like / float(len(lines))) >= 0.60:
                return True
    return False


def filter_toc_pages(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter out table-of-contents (fihris al-maudhu'at) pages."""
    return [r for r in records if not is_toc_page(r)]


def _norm_lookup_key(text: str) -> str:
    s = _TASHKIL_AND_TATWIL_RE.sub("", normalize_nfc(text))
    s = _ALIF_RE.sub("ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\u0621-\u064A0-9A-Za-z\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


CLASSICAL_BOOKS_BY_SHAMELA_ID: Dict[str, Dict[str, Any]] = {
    "23018": {"author": "سيبويه", "death_ah": 180},
    "10518": {"author": "ابن حزم", "death_ah": 456},
    "1589": {"author": "أبو العلاء المعري", "death_ah": 449},
    "6743": {"author": "السراج القارئ", "death_ah": 500},
    "9986": {"author": "أبو الفتح عثمان بن جني", "death_ah": 392},
    "14246": {"author": "جلال الدين السيوطي", "death_ah": 911},
    "28113": {"author": "الحريري", "death_ah": 516},
    "26585": {"author": "بديع الزمان الهمذاني", "death_ah": 398},
}

_RAW_CLASSICAL_BOOKS: Tuple[Tuple[str, str, int], ...] = (
    ("الكتاب", "سيبويه", 180),
    ("الخصائص", "أبو الفتح عثمان بن جني", 392),
    ("سر صناعة الإعراب", "ابن جني", 392),
    ("المنصف", "ابن جني", 392),
    ("التصريف الملوكي", "ابن جني", 392),
    ("المقتضب", "المبرد", 285),
    ("الكامل في اللغة والأدب", "المبرد", 285),
    ("الأصول في النحو", "ابن السراج", 316),
    ("الجمل في النحو", "الزجاجي", 337),
    ("الإيضاح في علل النحو", "الزجاجي", 337),
    ("المفصل في علم العربية", "الزمخشري", 538),
    ("المفصل", "الزمخشري", 538),
    ("الكشاف", "الزمخشري", 538),
    ("أساس البلاغة", "الزمخشري", 538),
    ("شرح المفصل", "ابن يعيش", 643),
    ("شرح الكافية", "الرضي الأستراباذي", 686),
    ("شرح الشافية", "الرضي الأستراباذي", 686),
    ("الكافية في النحو", "ابن الحاجب", 646),
    ("الشافية في التصريف", "ابن الحاجب", 646),
    ("مغني اللبيب", "ابن هشام الأنصاري", 761),
    ("أوضح المسالك", "ابن هشام الأنصاري", 761),
    ("قطر الندى", "ابن هشام الأنصاري", 761),
    ("شذور الذهب", "ابن هشام الأنصاري", 761),
    ("شرح ابن عقيل", "ابن عقيل", 769),
    ("همع الهوامع", "السيوطي", 911),
    ("الاقتراح في أصول النحو", "جلال الدين السيوطي", 911),
    ("الاقتراح", "جلال الدين السيوطي", 911),
    ("المزهر في علوم اللغة", "السيوطي", 911),
    ("المزهر", "السيوطي", 911),
    ("الأشباه والنظائر في النحو", "السيوطي", 911),
    ("الإتقان في علوم القرآن", "السيوطي", 911),
    ("دلائل الإعجاز", "عبد القاهر الجرجاني", 471),
    ("أسرار البلاغة", "عبد القاهر الجرجاني", 471),
    ("أسرار البلاغة في علم البيان", "عبد القاهر الجرجاني", 471),
    ("مفتاح العلوم", "السكاكي", 626),
    ("الإيضاح في علوم البلاغة", "الخطيب القزويني", 739),
    ("تلخيص المفتاح", "الخطيب القزويني", 739),
    ("المحتسب", "ابن جني", 392),
    ("المحتسب في تبيين وجوه شواذ القراءات", "ابن جني", 392),
    ("مصارع العشاق", "السراج القارئ", 500),
    ("البيان والتبيين", "الجاحظ", 255),
    ("الحيوان", "الجاحظ", 255),
    ("البخلاء", "الجاحظ", 255),
    ("كتاب العين", "الخليل بن أحمد الفراهيدي", 170),
    ("جمهرة اللغة", "ابن دريد", 321),
    ("تهذيب اللغة", "الأزهري", 370),
    ("الصحاح", "الجوهري", 393),
    ("مقاييس اللغة", "ابن فارس", 395),
    ("الصاحبي في فقه اللغة", "ابن فارس", 395),
    ("المحكم والمحيط الأعظم", "ابن سيده", 458),
    ("المخصص", "ابن سيده", 458),
    ("لسان العرب", "ابن منظور", 711),
    ("القاموس المحيط", "الفيروزآبادي", 817),
    ("تاج العروس", "الزبيدي", 1205),
    ("فقه اللغة وسر العربية", "الثعالبي", 429),
    ("يتيمة الدهر", "الثعالبي", 429),
    ("مقامات الحريري", "الحريري", 516),
    ("مقامات بديع الزمان", "بديع الزمان الهمذاني", 398),
    ("رسالة الغفران", "أبو العلاء المعري", 449),
    ("العقد الفريد", "ابن عبد ربه", 328),
    ("أدب الكاتب", "ابن قتيبة", 276),
    ("الشعر والشعراء", "ابن قتيبة", 276),
    ("عيون الأخبار", "ابن قتيبة", 276),
    ("الأغاني", "أبو الفرج الأصفهاني", 356),
    ("العمدة في محاسن الشعر", "ابن رشيق القيرواني", 456),
    ("نقد الشعر", "قدامة بن جعفر", 337),
    ("كتاب الصناعتين", "أبو هلال العسكري", 395),
    ("الفروق اللغوية", "أبو هلال العسكري", 395),
    ("المثل السائر", "ابن الأثير", 637),
    ("الموازنة", "الآمدي", 370),
    ("الوساطة", "القاضي الجرجاني", 392),
    ("الرسالة", "الشافعي", 204),
    ("الموافقات", "الشاطبي", 790),
    ("مقدمة ابن خلدون", "ابن خلدون", 808),
    ("تاريخ الطبري", "الطبري", 310),
    ("جامع البيان", "الطبري", 310),
    ("إحياء علوم الدين", "الغزالي", 505),
    ("المستصفى", "الغزالي", 505),
    ("إعجاز القرآن", "الباقلاني", 403),
    ("البرهان في علوم القرآن", "الزركشي", 794),
    ("الفهرست", "ابن النديم", 385),
    ("وفيات الأعيان", "ابن خلكان", 681),
    ("البداية والنهاية", "ابن كثير", 774),
    ("تفسير ابن كثير", "ابن كثير", 774),
    ("صحيح البخاري", "البخاري", 256),
    ("صحيح مسلم", "مسلم", 261),
    ("موطأ مالك", "مالك بن أنس", 179),
    ("شرح التسهيل", "ابن مالك", 672),
    ("الإنصاف في مسائل الخلاف", "ابن الأنباري", 577),
    ("أسرار العربية", "ابن الأنباري", 577),
    ("لمع الأدلة", "ابن الأنباري", 577),
    ("شرح الأشموني", "الأشموني", 900),
    ("الجنى الداني", "المرادي", 749),
    ("رصف المباني", "المالقي", 702),
    ("معاني القرآن للفراء", "الفراء", 207),
    ("مجاز القرآن", "أبو عبيدة", 209),
    ("التبيان في إعراب القرآن", "العكبري", 616),
    ("الدر المصون", "السمين الحلبي", 756),
    ("البحر المحيط", "أبو حيان الأندلسي", 745),
    ("ارتشاف الضرب", "أبو حيان الأندلسي", 745),
    ("أمالي ابن الشجري", "ابن الشجري", 542),
    ("الأمالي للقالي", "أبو علي القالي", 356),
    ("مجمع الأمثال", "الميداني", 518),
    ("طوق الحمامة", "ابن حزم", 456),
    ("النحو الوافي", "عباس حسن", 1398),
)

CLASSICAL_BOOKS_BY_TITLE: Dict[str, Dict[str, Any]] = {
    _norm_lookup_key(title): {"author": author, "death_ah": death_ah}
    for title, author, death_ah in _RAW_CLASSICAL_BOOKS
}

CLASSICAL_AUTHORS_DEATH_AH: Dict[str, Tuple[str, int]] = {}
for _t, _auth, _dah in _RAW_CLASSICAL_BOOKS:
    _ak = _norm_lookup_key(_auth)
    if _ak and _ak not in CLASSICAL_AUTHORS_DEATH_AH:
        CLASSICAL_AUTHORS_DEATH_AH[_ak] = (_auth, _dah)

_TITLE_AUTHOR_LI_RE = re.compile(r"\s+ل(?:ل)?([^\s\-()]+(?:\s+[^\s\-()]+)?)")


def lookup_classical_book_metadata(
    book_id: str = "",
    title: str = "",
    author: str = "",
) -> Dict[str, Any]:
    """Lookup fallback (author, death_ah, century_h) for major classical Arabic books."""
    out: Dict[str, Any] = {}
    bid = clean_book_id(book_id, fallback="")
    bid = re.sub(r"^book[_\s\-]+", "", bid, flags=re.IGNORECASE).strip()
    norm_title = _norm_lookup_key(title)
    norm_bid = _norm_lookup_key(bid) if bid else ""
    if norm_title and norm_title != norm_bid and norm_title in CLASSICAL_BOOKS_BY_TITLE:
        out.update(CLASSICAL_BOOKS_BY_TITLE[norm_title])

    if not out and bid and bid in CLASSICAL_BOOKS_BY_SHAMELA_ID:
        out.update(CLASSICAL_BOOKS_BY_SHAMELA_ID[bid])

    if not out and norm_title:
        best_key = ""
        for k in CLASSICAL_BOOKS_BY_TITLE:
            if len(k) >= 6 and (k == norm_title or f" {k} " in f" {norm_title} " or norm_title.startswith(f"{k} ")):
                if len(k) > len(best_key):
                    best_key = k
        if best_key:
            out.update(CLASSICAL_BOOKS_BY_TITLE[best_key])

    if not out and bid and not bid.isdigit():
        norm_bid = _norm_lookup_key(bid)
        if norm_bid in CLASSICAL_BOOKS_BY_TITLE:
            out.update(CLASSICAL_BOOKS_BY_TITLE[norm_bid])

    if not out and norm_title:
        m = _TITLE_AUTHOR_LI_RE.search(norm_title)
        if m:
            cand_auth = m.group(1).strip()
            for ak, (canon_auth, dah) in CLASSICAL_AUTHORS_DEATH_AH.items():
                if cand_auth == ak or ak.endswith(cand_auth) or (len(cand_auth) >= 5 and cand_auth in ak):
                    out["author"] = canon_auth
                    out["death_ah"] = dah
                    break

    if not out and norm_title:
        for ak, (canon_auth, dah) in CLASSICAL_AUTHORS_DEATH_AH.items():
            if len(ak) >= 5 and (f" {ak} " in f" {norm_title} " or norm_title.endswith(f" {ak}")):
                out["author"] = canon_auth
                out["death_ah"] = dah
                break

    norm_author = _norm_lookup_key(author)
    if norm_author and ("death_ah" not in out or not out.get("author")):
        if norm_author in CLASSICAL_AUTHORS_DEATH_AH:
            canon_auth, dah = CLASSICAL_AUTHORS_DEATH_AH[norm_author]
            out.setdefault("author", canon_auth)
            out.setdefault("death_ah", dah)
        else:
            for ak, (canon_auth, dah) in CLASSICAL_AUTHORS_DEATH_AH.items():
                if len(ak) >= 5 and (ak in norm_author or norm_author in ak):
                    out.setdefault("author", canon_auth)
                    out.setdefault("death_ah", dah)
                    break

    dah_val = out.get("death_ah")
    if isinstance(dah_val, int) and 1 <= dah_val <= 1600:
        out["century_h"] = ((dah_val - 1) // 100) + 1
    return out


def _coerce_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return None if val != val else int(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        m = re.search(r"\d+", s)
        return int(m.group(0)) if m else None


def normalize_corpus_record(
    rec: Dict[str, Any],
    *,
    default_source_type: str = "",
    default_source_file: str = "",
) -> Dict[str, Any]:
    """Normalize any corpus record into the unified 15-field schema across JSONL and Parquet."""
    bid = clean_book_id(rec.get("book_id") or rec.get("id_book"), fallback="unknown")
    raw_title = rec.get("book_title") or rec.get("book_name") or rec.get("title") or rec.get("book") or bid
    title = normalize_nfc(raw_title).strip() or bid
    author = normalize_nfc(rec.get("author") or rec.get("author_name") or "").strip()
    if author.lower() in ("unknown", "unknown_author", "مجهول"):
        author = ""

    dah = _coerce_int(rec.get("death_ah"))
    ch = _coerce_int(rec.get("century_h"))

    if not author or dah is None or ch is None:
        fb = lookup_classical_book_metadata(book_id=bid, title=title, author=author)
        if not author and fb.get("author"):
            author = normalize_nfc(fb["author"]).strip()
        if dah is None and fb.get("death_ah") is not None:
            dah = int(fb["death_ah"])
        if ch is None and fb.get("century_h") is not None:
            ch = int(fb["century_h"])
    if ch is None and dah is not None and 1 <= dah <= 1600:
        ch = ((dah - 1) // 100) + 1

    juz_val = _coerce_int(rec.get("juz") if rec.get("juz") is not None else rec.get("volume"))
    if juz_val is None:
        juz_val = _coerce_int(rec.get("vol")) or 1
    page_val = _coerce_int(rec.get("page") if rec.get("page") is not None else rec.get("page_num"))
    if page_val is None:
        page_val = 1

    raw_pid = rec.get("page_id")
    pid_int = _coerce_int(raw_pid)
    if pid_int is not None and str(raw_pid).strip().isdigit():
        page_id: Any = pid_int
    elif raw_pid not in (None, ""):
        page_id = normalize_nfc(raw_pid).strip()
    else:
        page_id = page_val

    source_file = normalize_nfc(rec.get("source_file") or default_source_file or "").strip()
    source_type = normalize_nfc(rec.get("source_type") or default_source_type or "").strip()
    if not source_type:
        low_sf = source_file.lower()
        if low_sf.endswith((".md", ".markdown")) and not re.match(r"^book_\d+\.md$", low_sf):
            source_type = "markdown_ocr"
        elif low_sf.endswith(".ara1") or ".markdown" in low_sf:
            source_type = "openiti"
        elif low_sf.endswith(".txt"):
            source_type = "text"
        else:
            source_type = "shamela"

    return {
        "book_id": bid,
        "page_id": page_id,
        "juz": juz_val,
        "volume": juz_val,
        "page": page_val,
        "title": title,
        "book_title": title,
        "author": author,
        "death_ah": dah,
        "century_h": ch,
        "chapter": normalize_nfc(rec.get("chapter") or "").strip(),
        "text": normalize_nfc(rec.get("text") or ""),
        "source_file": source_file,
        "source_type": source_type,
        "is_frontmatter": bool(rec.get("is_frontmatter", False)),
    }
