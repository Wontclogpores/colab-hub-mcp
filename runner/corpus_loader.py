"""Shared Turats & Zone 3 corpus loader with strict format precedence and global composite page IDs.

Eliminates multi-ingestion across parallel formats (corpus.parquet + corpus.jsonl + book_*.md),
prevents ASCII-sort ingestion of SUMMARY_FOR_GEMINI.md, deduplicates records deterministically,
normalizes book titles across placeholders (e.g. "Book 1589" -> "رسالة الغفران"), and assigns
globally unique composite page IDs (`<canonical_book_id>::<raw_page_id>`).

Pure-Python module: `pyarrow` / `pandas` are lazily imported only when reading `.parquet`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from corpus_utils import (
        clean_book_id,
        clean_shamela_text,
        filter_frontmatter_pages,
        lookup_classical_book_metadata,
        normalize_nfc,
        stratified_sample_pages,
        strip_html_and_mathml,
    )
except ImportError:
    from runner.corpus_utils import (
        clean_book_id,
        clean_shamela_text,
        filter_frontmatter_pages,
        lookup_classical_book_metadata,
        normalize_nfc,
        stratified_sample_pages,
        strip_html_and_mathml,
    )

GLOBAL_FILENAME_BLACKLIST = frozenset(
    {
        "summary_for_gemini.md",
        "readme.md",
        "index_manifest.json",
        "manifest.json",
        "bootstrap_report.json",
        "_checkpoint.json",
    }
)

ANALYTIC_PARQUET_EXCLUSIONS = frozenset(
    {
        "results.parquet",
        "entities.parquet",
        "sense_clusters.parquet",
        "alignments.parquet",
        "syntax_profile.parquet",
        "rhetoric_profile.parquet",
        "extractions.parquet",
        "cognate_matrix.parquet",
        "ishtiqaaq_stats.parquet",
        "collation_table.parquet",
        "qiraat_acoustics.parquet",
        "lahajat_matrix.parquet",
    }
)

ANALYTIC_JSONL_EXCLUSIONS = frozenset(
    {
        "constructions.jsonl",
        "syntax_trees.jsonl",
        "rhetoric_examples.jsonl",
        "variants.jsonl",
        "extractions.jsonl",
        "lahajat_extractions.jsonl",
    }
)

IGNORED_SUBDIRS = frozenset(
    {
        "__pycache__",
        "obsidian_entity_notes",
        "obsidian_vault",
        "checkpoints",
    }
)

TEXT_EXTS = frozenset({".md", ".txt", ".markdown", ".ara1"})

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_HARAKAT_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_MD_HEADER_RE = re.compile(r"^\s*#{1,6}\s+.*$", re.MULTILINE)
_META_BULLET_RE = re.compile(r"^\s*-\s+\*\*[^*]+\*\*:.*$", re.MULTILINE)
_OPENITI_TAG_RE = re.compile(r"(?:\bms\d+\b|###\s*\|+|PageV\d+P\d+|@|~~)")
_BOOK_PREFIX_RE = re.compile(r"^book[_\s\-]+", re.IGNORECASE)
_PLACEHOLDER_TITLE_RE = re.compile(r"^book[_\s\-]*\d+$", re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:###\s*)?(?:PageV(\d+)P(\d+)|\[(?:ج\s*(\d+)\s*/\s*)?ص\s*(\d+)\]|(?:الصفحة|صفحة|ص)\s*[:\-]?\s*(\d+))\s*(?:\n|$)"
)
_CENTURY_RE = re.compile(r"(\d{1,2})\s*(?:هـ|ه|h|ah)?", re.IGNORECASE)


def compute_arabic_char_ratio(text: str) -> float:
    """Return ratio of Arabic characters to non-whitespace characters in `text`."""
    if not text:
        return 0.0
    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return 0.0
    arabic_chars = len(_ARABIC_CHAR_RE.findall(text))
    return round(arabic_chars / float(non_ws), 4)


def sanitize_turats_text(
    text: str,
    min_arabic_ratio: Optional[float] = None,
    *,
    clean_shamela: bool = True,
) -> str:
    """Strip YAML frontmatter, Markdown headers/metadata bullets, OpenITI markup, and Shamela footnotes.

    When `min_arabic_ratio` is provided (e.g. 0.55), drops lines whose Arabic character
    ratio falls below the threshold.
    """
    if not text:
        return ""
    cleaned = _FRONTMATTER_RE.sub("", normalize_nfc(text))
    cleaned = _MD_HEADER_RE.sub("", cleaned)
    cleaned = _META_BULLET_RE.sub("", cleaned)
    cleaned = _OPENITI_TAG_RE.sub(" ", cleaned)
    cleaned = strip_html_and_mathml(cleaned)
    if clean_shamela:
        cleaned = clean_shamela_text(cleaned)

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    kept: List[str] = []
    for ln in lines:
        if not ln:
            continue
        if min_arabic_ratio is not None and compute_arabic_char_ratio(ln) < min_arabic_ratio:
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def _parse_yaml_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    """Extract simple `key: value` frontmatter pairs and return (meta, body)."""
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower()
        v = v.strip().strip('"').strip("'")
        if k and v:
            meta[k] = v
    return meta, raw[m.end() :]


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val != val:  # NaN
            return None
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    m = re.search(r"\d+", s)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


_DEATH_IN_TEXT_RE = re.compile(
    r"(?:ت\s*[:\.]?\s*|توفي\s*(?:سنة\s*)?|و\.?\s*|d\.\s*)(\d{1,4})\s*(?:هـ|ه|h|ah)?",
    re.IGNORECASE,
)


def _extract_death_ah(rec: Dict[str, Any], filename: str = "") -> Optional[int]:
    for key in (
        "death_ah",
        "death_year_h",
        "death_year",
        "date_ah",
        "author_death_h",
        "author_death_ah",
        "wafat",
        "year_h",
    ):
        y = _safe_int(rec.get(key))
        if y is not None and 1 <= y <= 1600:
            return y
    for key in ("author", "author_name", "book_title", "title"):
        raw = str(rec.get(key) or "")
        if raw:
            m = _DEATH_IN_TEXT_RE.search(raw)
            if m:
                y = int(m.group(1))
                if 1 <= y <= 1600:
                    return y
    if filename:
        m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
        if m:
            y = int(m.group(1))
            if 1 <= y <= 1600:
                return y
    return None


def _extract_century_h(rec: Dict[str, Any], filename: str = "") -> Optional[int]:
    for key in ("century_h", "author_century_h", "century", "hijri_century", "death_century_h"):
        val = rec.get(key)
        c = _safe_int(val)
        if c is not None and 1 <= c <= 20:
            return c
    y = _extract_death_ah(rec, filename)
    if y is not None and 1 <= y <= 1600:
        return ((y - 1) // 100) + 1
    return None


def canonicalize_book_id(raw_book_id: Any, fallback_stem: str = "unknown") -> str:
    """Normalize book_id variants like 'Book 1589' / 'book_1589' / 1589 -> '1589'."""
    raw = clean_book_id(raw_book_id, fallback="")
    if not raw:
        raw = clean_book_id(fallback_stem, fallback="unknown")
    stripped = _BOOK_PREFIX_RE.sub("", raw).strip().strip("_").strip()
    if stripped:
        return stripped
    return raw or "unknown"


def _format_citation(
    volume: Optional[int],
    page: Optional[int],
    book_title: str = "",
    raw_citation: str = "",
) -> str:
    if raw_citation and raw_citation.strip():
        return raw_citation.strip()
    if volume is not None and page is not None:
        return f"[{book_title}، ج {volume} / ص {page}]" if book_title else f"[ج {volume} / ص {page}]"
    if page is not None:
        return f"[{book_title}، ص {page}]" if book_title else f"[ص {page}]"
    if book_title:
        return f"[{book_title}]"
    return ""


def _is_blacklisted_file(path: Path) -> bool:
    name = path.name
    low = name.lower()
    if name.startswith("."):
        return True
    if low in GLOBAL_FILENAME_BLACKLIST:
        return True
    if low.startswith("partial_") and low.endswith(".jsonl"):
        return True
    return False


def _is_excluded_parquet(path: Path) -> bool:
    return path.name.lower() in ANALYTIC_PARQUET_EXCLUSIONS


def _is_excluded_jsonl(path: Path) -> bool:
    low = path.name.lower()
    if low in ANALYTIC_JSONL_EXCLUSIONS:
        return True
    if low.startswith("partial_") and low.endswith(".jsonl"):
        return True
    if low.startswith("corpus_diacritized") and low.endswith(".jsonl"):
        return True
    return False


def _non_empty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def discover_corpus_files(input_path: Path | str) -> List[Path]:
    """Discover corpus source files applying strict per-root format precedence.

    Tier 1: `corpus.parquet` or non-analytic `*.parquet` (non-empty) -> STOP.
    Tier 2: `corpus.jsonl` or non-analytic `*.jsonl` (non-empty) -> STOP.
    Tier 3: `*.md`, `*.txt`, `*.mARkdown`, `*.ara1` (excluding blacklisted files).
    """
    root = Path(input_path)
    if not root.exists():
        return []
    if root.is_file():
        if _is_blacklisted_file(root):
            return []
        return [root]

    direct_files: List[Path] = []
    subdirs: List[Path] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if entry.name.lower() not in IGNORED_SUBDIRS:
                subdirs.append(entry)
        elif entry.is_file():
            if not _is_blacklisted_file(entry):
                direct_files.append(entry)

    fanin_subdirs = [sub for sub in subdirs if re.match(r"^source_\d+$", sub.name)]

    # Tier 1: Parquet
    parquets = [
        p
        for p in direct_files
        if p.suffix.lower() == ".parquet"
        and not _is_excluded_parquet(p)
        and _non_empty_file(p)
    ]
    if parquets:
        parquets.sort(key=lambda p: (0 if p.name.lower() == "corpus.parquet" else 1, p.name.lower()))
        fanin_nested: List[Path] = []
        for sub in fanin_subdirs:
            fanin_nested.extend(discover_corpus_files(sub))
        return parquets + fanin_nested

    # Tier 2: JSONL
    jsonls = [
        p
        for p in direct_files
        if p.suffix.lower() == ".jsonl"
        and not _is_excluded_jsonl(p)
        and _non_empty_file(p)
    ]
    if jsonls:
        jsonls.sort(key=lambda p: (0 if p.name.lower() == "corpus.jsonl" else 1, p.name.lower()))
        fanin_nested = []
        for sub in fanin_subdirs:
            fanin_nested.extend(discover_corpus_files(sub))
        return jsonls + fanin_nested

    # Tier 3: Text/Markdown + recurse into subdirectories (per source root)
    texts = [
        p
        for p in direct_files
        if p.suffix.lower() in TEXT_EXTS and _non_empty_file(p)
    ]
    texts.sort(key=lambda p: p.name.lower())

    nested: List[Path] = []
    for sub in subdirs:
        nested.extend(discover_corpus_files(sub))

    return texts + nested


def _read_parquet_rows(path: Path) -> List[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(str(path))
        return table.to_pylist()
    except ImportError:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        df = pd.read_parquet(str(path))
        return df.to_dict(orient="records")
    except ImportError:
        return []
    except Exception:
        return []


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _read_text_rows(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_yaml_frontmatter(raw)
    stem = path.stem
    book_id = canonicalize_book_id(meta.get("book_id") or meta.get("id") or stem, fallback_stem=stem)
    book_title = meta.get("book_title") or meta.get("title") or meta.get("book") or stem
    author = meta.get("author") or ""
    death_ah = _extract_death_ah(meta, path.name)
    century_h = _extract_century_h(meta, path.name)

    matches = list(_PAGE_MARKER_RE.finditer(body))
    if not matches:
        vol = _safe_int(meta.get("juz") or meta.get("volume"))
        return [
            {
                "book_id": book_id,
                "book_title": book_title,
                "author": author,
                "death_ah": death_ah,
                "century_h": century_h,
                "chapter": meta.get("chapter") or "",
                "volume": vol,
                "juz": vol,
                "page": _safe_int(meta.get("page")) or 1,
                "page_id": str(_safe_int(meta.get("page")) or 1),
                "text": body,
            }
        ]

    rows: List[Dict[str, Any]] = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        seg = body[start:end].strip()
        if not seg:
            continue
        vol = _safe_int(m.group(1) or m.group(3))
        pg = _safe_int(m.group(2) or m.group(4) or m.group(5)) or (idx + 1)
        rows.append(
            {
                "book_id": book_id,
                "book_title": book_title,
                "author": author,
                "death_ah": death_ah,
                "century_h": century_h,
                "chapter": meta.get("chapter") or "",
                "volume": vol,
                "juz": vol,
                "page": pg,
                "page_id": str(pg),
                "text": seg,
            }
        )
    return rows


def _load_sidecar_book_metadata(input_path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Read optional Shamela/Turats sidecar manifest JSONs for per-book metadata enrichment."""
    root = Path(input_path)
    if not root.exists():
        return {}
    search_dirs: List[Path] = [root.parent] if root.is_file() else [root]
    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir() and not entry.name.startswith(".") and entry.name.lower() not in IGNORED_SUBDIRS:
                search_dirs.append(entry)

    meta_by_book: Dict[str, Dict[str, Any]] = {}
    candidate_names = ("index_manifest.json", "manifest.json", "books_metadata.json", "metadata.json")
    for sdir in search_dirs:
        for fname in candidate_names:
            mpath = sdir / fname
            if not _non_empty_file(mpath):
                continue
            try:
                payload = json.loads(mpath.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            raw_books = (
                payload.get("books_metadata")
                or payload.get("books_meta")
                or payload.get("books")
                or payload.get("metadata")
            )
            entries: List[Tuple[str, Dict[str, Any]]] = []
            if isinstance(raw_books, dict):
                for k, v in raw_books.items():
                    if isinstance(v, dict):
                        entries.append((str(k), v))
            elif isinstance(raw_books, list):
                for item in raw_books:
                    if isinstance(item, dict):
                        bid_raw = item.get("book_id") or item.get("shamela_id") or item.get("id")
                        if bid_raw is not None:
                            entries.append((str(bid_raw), item))
            for raw_bid, info in entries:
                bid = canonicalize_book_id(raw_bid)
                cur = meta_by_book.setdefault(bid, {})
                title = str(
                    info.get("book_title") or info.get("book_name") or info.get("title") or ""
                ).strip()
                if _is_better_title(title, cur.get("book_title", "")):
                    cur["book_title"] = title
                author = str(info.get("author") or info.get("author_name") or "").strip()
                if author and len(author) > len(cur.get("author", "")):
                    cur["author"] = author
                dah = _extract_death_ah(info)
                if dah is not None and cur.get("death_ah") is None:
                    cur["death_ah"] = dah
                ch = _extract_century_h(info)
                if ch is not None and cur.get("century_h") is None:
                    cur["century_h"] = ch
    return meta_by_book


def _norm_for_dedup(text: str) -> str:
    t = _HARAKAT_RE.sub("", text or "")
    t = re.sub(r"\s+", " ", t).strip()
    return t[:256]


def _is_better_title(candidate: str, current: str) -> bool:
    cand = (candidate or "").strip()
    curr = (current or "").strip()
    if not cand:
        return False
    if not curr:
        return True
    cand_placeholder = bool(_PLACEHOLDER_TITLE_RE.match(cand))
    curr_placeholder = bool(_PLACEHOLDER_TITLE_RE.match(curr))
    if curr_placeholder and not cand_placeholder:
        return True
    if cand_placeholder and not curr_placeholder:
        return False
    cand_ar = len(_ARABIC_CHAR_RE.findall(cand))
    curr_ar = len(_ARABIC_CHAR_RE.findall(curr))
    if cand_ar != curr_ar:
        return cand_ar > curr_ar
    return len(cand) > len(curr)


def load_corpus_records(
    input_path: Path | str,
    *,
    max_pages: Optional[int] = None,
    min_chars: int = 1,
    min_arabic_ratio: Optional[float] = None,
    sanitize: bool = True,
    skip_frontmatter: bool = True,
) -> List[Dict[str, Any]]:
    """Load corpus records into the unified Zone 3 schema with deterministic deduplication.

    Returned record schema:
        {
            "page_id": f"{canonical_book_id}::{raw_page_id}",
            "book_id": str,
            "book_title": str,
            "author": str,
            "century_h": Optional[int],
            "chapter": str,
            "volume": Optional[int],
            "page": Optional[int],
            "citation": str,
            "text": str,
            "source_file": str,
            "arabic_char_ratio": float,
        }
    """
    files = discover_corpus_files(input_path)
    if not files:
        return []

    raw_items: List[Tuple[Path, int, Dict[str, Any]]] = []
    for path in files:
        ext = path.suffix.lower()
        if ext == ".parquet":
            rows = _read_parquet_rows(path)
        elif ext == ".jsonl":
            rows = _read_jsonl_rows(path)
        elif ext in TEXT_EXTS:
            rows = _read_text_rows(path)
        else:
            rows = []
        for idx, rec in enumerate(rows, start=1):
            if isinstance(rec, dict):
                raw_items.append((path, idx, rec))

    # Pass 1: Build canonical book_id -> longest Arabic title / author / death_ah / century_h map
    sidecar_meta = _load_sidecar_book_metadata(input_path)
    best_title_by_book: Dict[str, str] = {}
    best_author_by_book: Dict[str, str] = {}
    best_death_by_book: Dict[str, int] = {}
    best_century_by_book: Dict[str, int] = {}

    for bid, sinfo in sidecar_meta.items():
        if sinfo.get("book_title"):
            best_title_by_book[bid] = str(sinfo["book_title"])
        if sinfo.get("author"):
            best_author_by_book[bid] = str(sinfo["author"])
        if sinfo.get("death_ah") is not None:
            best_death_by_book[bid] = int(sinfo["death_ah"])
        if sinfo.get("century_h") is not None:
            best_century_by_book[bid] = int(sinfo["century_h"])

    for path, _idx, rec in raw_items:
        bid = canonicalize_book_id(
            rec.get("book_id") or rec.get("shamela_id") or rec.get("id_book"),
            fallback_stem=path.stem,
        )
        title = str(
            rec.get("book_title") or rec.get("book_name") or rec.get("title") or rec.get("book") or ""
        ).strip()
        if _is_better_title(title, best_title_by_book.get(bid, "")):
            best_title_by_book[bid] = title
        author = str(rec.get("author") or rec.get("author_name") or "").strip()
        if author and len(author) > len(best_author_by_book.get(bid, "")):
            best_author_by_book[bid] = author
        dah = _extract_death_ah(rec, path.name)
        if dah is not None and bid not in best_death_by_book:
            best_death_by_book[bid] = dah
        ch = _extract_century_h(rec, path.name)
        if ch is not None and bid not in best_century_by_book:
            best_century_by_book[bid] = ch
        elif dah is not None and bid not in best_century_by_book:
            best_century_by_book[bid] = ((dah - 1) // 100) + 1

    # Pass 2: Normalize, sanitize, deduplicate, and assign globally unique composite page_id
    records: List[Dict[str, Any]] = []
    seen_dedup_keys = set()
    seen_page_ids: Dict[str, int] = {}

    for path, idx, rec in raw_items:
        raw_text = str(
            rec.get("text")
            or rec.get("content")
            or rec.get("body")
            or rec.get("passage")
            or rec.get("page_text")
            or ""
        )
        text = (
            sanitize_turats_text(raw_text, min_arabic_ratio=min_arabic_ratio)
            if sanitize
            else raw_text.strip()
        )
        if len(text) < min_chars:
            continue

        ar_ratio = compute_arabic_char_ratio(text)
        if min_arabic_ratio is not None and ar_ratio < min_arabic_ratio:
            continue

        bid = canonicalize_book_id(
            rec.get("book_id") or rec.get("shamela_id") or rec.get("id_book"),
            fallback_stem=path.stem,
        )
        title = normalize_nfc(
            best_title_by_book.get(bid)
            or rec.get("book_title")
            or rec.get("title")
            or rec.get("book")
            or bid
        ).strip()
        author = normalize_nfc(best_author_by_book.get(bid) or rec.get("author") or "").strip()
        if author.lower() in ("unknown", "unknown_author", "مجهول"):
            author = ""
        death_ah = _extract_death_ah(rec, path.name)
        if death_ah is None:
            death_ah = best_death_by_book.get(bid)
        century_h = _extract_century_h(rec, path.name)
        if century_h is None:
            century_h = best_century_by_book.get(bid)
        if not author or death_ah is None or century_h is None:
            fb = lookup_classical_book_metadata(book_id=bid, title=title, author=author)
            if not author and fb.get("author"):
                author = normalize_nfc(fb["author"]).strip()
            if death_ah is None and fb.get("death_ah") is not None:
                death_ah = int(fb["death_ah"])
            if century_h is None and fb.get("century_h") is not None:
                century_h = int(fb["century_h"])
        if century_h is None and death_ah is not None:
            century_h = ((death_ah - 1) // 100) + 1

        volume = _safe_int(
            rec.get("volume")
            if rec.get("volume") is not None
            else (
                rec.get("vol")
                if rec.get("vol") is not None
                else (rec.get("juz") if rec.get("juz") is not None else rec.get("part"))
            )
        )
        page = _safe_int(
            rec.get("page")
            if rec.get("page") is not None
            else (rec.get("page_num") if rec.get("page_num") is not None else rec.get("page_number"))
        )
        chapter = str(rec.get("chapter") or rec.get("section") or rec.get("part") or "").strip()

        norm_hash = hashlib.sha1(_norm_for_dedup(text).encode("utf-8", errors="ignore")).hexdigest()
        dedup_key = (bid, volume, page, norm_hash)
        if dedup_key in seen_dedup_keys:
            continue
        seen_dedup_keys.add(dedup_key)

        raw_pid = str(
            rec.get("page_id")
            if rec.get("page_id") not in (None, "")
            else (
                rec.get("id")
                if rec.get("id") not in (None, "")
                else (page if page is not None else idx)
            )
        ).strip()
        # Avoid double-prefixing if already composite with this canonical_book_id
        prefix = f"{bid}::"
        base_pid = raw_pid if raw_pid.startswith(prefix) else f"{prefix}{raw_pid}"
        if base_pid in seen_page_ids:
            seen_page_ids[base_pid] += 1
            composite_pid = f"{base_pid}#sub{seen_page_ids[base_pid]}"
        else:
            seen_page_ids[base_pid] = 0
            composite_pid = base_pid

        citation = _format_citation(
            volume=volume,
            page=page,
            book_title=title,
            raw_citation=str(rec.get("citation") or ""),
        )

        records.append(
            {
                "page_id": composite_pid,
                "book_id": bid,
                "book_title": title,
                "author": author,
                "death_ah": death_ah,
                "century_h": century_h,
                "chapter": chapter,
                "volume": volume,
                "juz": volume,
                "page": page,
                "citation": citation,
                "text": text,
                "source_file": path.name,
                "arabic_char_ratio": ar_ratio,
            }
        )

    if skip_frontmatter:
        records = filter_frontmatter_pages(records, group_key="book_id")
    if max_pages is not None and max_pages > 0 and len(records) > max_pages:
        records = stratified_sample_pages(records, max_pages, group_key="book_id")

    return records
