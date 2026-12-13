"""Zone 3 Recipe: Multi-stage fan-in corpus merger with deterministic deduplication."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from corpus_utils import (
        clean_book_id,
        count_arabic_words,
        detect_ocr_repetition_loop,
        lookup_classical_book_metadata,
        mark_frontmatter_pages,
        normalize_corpus_record,
        normalize_nfc,
        safe_book_filename_id,
        strip_html_and_mathml,
    )
except ImportError:
    from runner.corpus_utils import (
        clean_book_id,
        count_arabic_words,
        detect_ocr_repetition_loop,
        lookup_classical_book_metadata,
        mark_frontmatter_pages,
        normalize_corpus_record,
        normalize_nfc,
        safe_book_filename_id,
        strip_html_and_mathml,
    )

RECIPE_META = {
    "name": "merge_corpora",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "cpu",
}

DEFAULT_MIN_ARABIC_WORDS = 5

TEXT_EXTS = frozenset({".md", ".txt", ".markdown", ".ara1"})
IGNORED_SUBDIRS = frozenset(
    {
        "__pycache__",
        "obsidian_entity_notes",
        "obsidian_vault",
        "checkpoints",
    }
)
BLACKLISTED_FILENAMES = frozenset(
    {
        "summary_for_gemini.md",
        "readme.md",
        "index_manifest.json",
        "manifest.json",
        "bootstrap_report.json",
        "_checkpoint.json",
    }
)
SIDECAR_MANIFEST_NAMES = (
    "index_manifest.json",
    "manifest.json",
    "books_metadata.json",
    "metadata.json",
)

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_PAGE_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:###\s*)?(?:PageV(\d+)P(\d+)|\[(?:ج\s*(\d+)\s*/\s*)?ص\s*(\d+)\]|(?:الصفحة|صفحة|ص)\s*[:\-]?\s*(\d+))\s*(?:\n|$)"
)
_MD_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_PLACEHOLDER_TITLE_RE = re.compile(r"^book[_\s\-]*\d+$", re.IGNORECASE)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_DEATH_IN_TEXT_RE = re.compile(
    r"(?:ت\s*[:\.]?\s*|توفي\s*(?:سنة\s*)?|و\.?\s*|d\.\s*)(\d{1,4})\s*(?:هـ|ه|h|ah)?",
    re.IGNORECASE,
)


def _safe_book_filename_id(book_id: str, *, used: Optional[set[str]] = None) -> str:
    return safe_book_filename_id(book_id, used=used)


def _int_or_none(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val != val:
            return None
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except (TypeError, ValueError):
        m = re.search(r"\d+", s)
        if not m:
            return None
        try:
            return int(m.group(0))
        except ValueError:
            return None


def _book_sort_key(book_id: str) -> Tuple[int, Any]:
    num = _int_or_none(book_id)
    if num is not None:
        return (0, num)
    return (1, str(book_id))


def _record_dedup_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    bid = str(rec.get("book_id", "")).strip()
    pid = _int_or_none(rec.get("page_id"))
    if pid is not None:
        return (bid, "pid", pid)
    raw_pid = rec.get("page_id")
    if raw_pid is not None and str(raw_pid).strip():
        return (bid, "pid_str", str(raw_pid).strip())
    return (
        bid,
        "jp",
        str(rec.get("juz", 1)),
        str(rec.get("page", 1)),
        str(rec.get("text", "")),
    )


def _page_sort_key(rec: Dict[str, Any], original_idx: int) -> Tuple[Any, ...]:
    pid = _int_or_none(rec.get("page_id"))
    if pid is not None:
        return (0, pid, original_idx)
    juz = _int_or_none(rec.get("juz"))
    page = _int_or_none(rec.get("page"))
    if juz is not None or page is not None:
        return (1, juz if juz is not None else 0, page if page is not None else 0, original_idx)
    return (2, str(rec.get("page_id", "")), original_idx)


def _non_empty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _is_blacklisted_file(path: Path) -> bool:
    name = path.name
    return name.startswith(".") or name.lower() in BLACKLISTED_FILENAMES


def _discover_dir_corpus_files(directory: Path) -> List[Path]:
    """Select corpus files inside a single directory, ignoring partial_*.jsonl when corpus.jsonl exists."""
    if not directory.exists() or not directory.is_dir():
        return []

    direct_files: List[Path] = []
    subdirs: List[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if entry.name.lower() not in IGNORED_SUBDIRS:
                subdirs.append(entry)
        elif entry.is_file() and not _is_blacklisted_file(entry) and _non_empty_file(entry):
            direct_files.append(entry)

    corpus_jsonl = [p for p in direct_files if p.name == "corpus.jsonl"]
    if corpus_jsonl:
        selected = corpus_jsonl
    else:
        partials = [p for p in direct_files if p.name.startswith("partial_") and p.suffix.lower() == ".jsonl"]
        if partials:
            selected = partials
        else:
            selected = [p for p in direct_files if p.suffix.lower() in TEXT_EXTS]

    nested: List[Path] = []
    for sub in subdirs:
        nested.extend(_discover_dir_corpus_files(sub))
    return selected + nested


def _discover_corpus_files(input_dir: Path) -> List[Path]:
    """Deterministically discover corpus files across input_dir and fan-in subdirectories.

    Within each directory:
    - If `corpus.jsonl` exists, `partial_*.jsonl` and `.md`/`.txt` in that same directory are ignored.
    - Else if `partial_*.jsonl` exists, those are selected.
    - Else `.md`/`.txt`/`.markdown`/`.ara1` files are ingested.
    """
    if not input_dir.exists():
        return []
    files = _discover_dir_corpus_files(input_dir)
    files.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return files


def _parse_yaml_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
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
        y = _int_or_none(rec.get(key))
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
        c = _int_or_none(rec.get(key))
        if c is not None and 1 <= c <= 20:
            return c
    y = _extract_death_ah(rec, filename)
    if y is not None and 1 <= y <= 1600:
        return ((y - 1) // 100) + 1
    return None


def _is_better_title(candidate: str, current: str) -> bool:
    cand = (candidate or "").strip()
    curr = (current or "").strip()
    if not cand:
        return False
    if not curr:
        return True
    cand_ph = bool(_PLACEHOLDER_TITLE_RE.match(cand))
    curr_ph = bool(_PLACEHOLDER_TITLE_RE.match(curr))
    if curr_ph and not cand_ph:
        return True
    if cand_ph and not curr_ph:
        return False
    cand_ar = len(_ARABIC_CHAR_RE.findall(cand))
    curr_ar = len(_ARABIC_CHAR_RE.findall(curr))
    if cand_ar != curr_ar:
        return cand_ar > curr_ar
    return len(cand) > len(curr)


def _update_book_meta(
    book_meta: Dict[str, Dict[str, Any]],
    bid: str,
    rec: Dict[str, Any],
    filename: str = "",
) -> None:
    bid_clean = clean_book_id(bid)
    cur = book_meta.setdefault(bid_clean, {})
    title = normalize_nfc(
        rec.get("book_title") or rec.get("book_name") or rec.get("title") or rec.get("book") or ""
    ).strip()
    if _is_better_title(title, str(cur.get("book_title") or "")):
        cur["book_title"] = title

    author = normalize_nfc(rec.get("author") or rec.get("author_name") or "").strip()
    if author and len(author) > len(str(cur.get("author") or "")):
        cur["author"] = author

    src_type = normalize_nfc(rec.get("source_type") or "").strip()
    if src_type and not cur.get("source_type"):
        cur["source_type"] = src_type

    dah = _extract_death_ah(rec, filename)
    if dah is not None and cur.get("death_ah") is None:
        cur["death_ah"] = dah

    ch = _extract_century_h(rec, filename)
    if ch is not None and cur.get("century_h") is None:
        cur["century_h"] = ch
    elif cur.get("death_ah") is not None and cur.get("century_h") is None:
        cur["century_h"] = ((int(cur["death_ah"]) - 1) // 100) + 1

    if not cur.get("author") or cur.get("death_ah") is None or cur.get("century_h") is None:
        fb = lookup_classical_book_metadata(
            book_id=bid_clean,
            title=str(cur.get("book_title") or title),
            author=str(cur.get("author") or author),
        )
        if not cur.get("author") and fb.get("author"):
            cur["author"] = normalize_nfc(fb["author"]).strip()
        if cur.get("death_ah") is None and fb.get("death_ah") is not None:
            cur["death_ah"] = int(fb["death_ah"])
        if cur.get("century_h") is None and fb.get("century_h") is not None:
            cur["century_h"] = int(fb["century_h"])


def _load_sidecar_book_metadata(input_dir: Path) -> Dict[str, Dict[str, Any]]:
    meta_by_book: Dict[str, Dict[str, Any]] = {}
    if not input_dir.exists():
        return meta_by_book

    for fname in SIDECAR_MANIFEST_NAMES:
        for mpath in sorted(input_dir.rglob(fname)):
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
                bid = clean_book_id(raw_bid, fallback="")
                if bid:
                    _update_book_meta(meta_by_book, bid, info, mpath.name)
    return meta_by_book


def ingest_markdown_or_text_file(
    path: Path,
    *,
    warnings: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Ingest a standalone `.md`/`.txt`/`.ara1` file into standard JSONL corpus records."""
    raw = normalize_nfc(path.read_text(encoding="utf-8", errors="ignore"))
    if not raw.strip():
        return []

    meta, body = _parse_yaml_frontmatter(raw)
    stem = clean_book_id(path.stem, fallback="unknown")
    book_id = clean_book_id(meta.get("book_id") or meta.get("id") or stem, fallback=stem)
    author = normalize_nfc(meta.get("author") or meta.get("author_name") or "").strip()
    death_ah = _extract_death_ah(meta, path.name)
    century_h = _extract_century_h(meta, path.name)
    default_juz = _int_or_none(meta.get("juz") or meta.get("volume")) or 1

    heading_matches = list(_MD_HEADING_RE.finditer(body))
    first_h1 = next((m.group(2).strip() for m in heading_matches if len(m.group(1)) == 1), "")
    title = normalize_nfc(
        meta.get("book_title") or meta.get("title") or meta.get("book") or first_h1 or stem
    ).strip()

    if not author or death_ah is None or century_h is None:
        fb = lookup_classical_book_metadata(book_id=book_id, title=title, author=author)
        if not author and fb.get("author"):
            author = normalize_nfc(fb["author"]).strip()
        if death_ah is None and fb.get("death_ah") is not None:
            death_ah = int(fb["death_ah"])
        if century_h is None and fb.get("century_h") is not None:
            century_h = int(fb["century_h"])

    ext = path.suffix.lower()
    raw_src = str(meta.get("source") or "").strip().lower()
    source_type = normalize_nfc(meta.get("source_type") or "").strip()
    if not source_type:
        if "shamela" in raw_src:
            source_type = "shamela"
        elif ext in (".md", ".markdown"):
            source_type = "markdown_ocr"
        elif ext == ".ara1":
            source_type = "openiti"
        else:
            source_type = "text"

    def _make_record(
        *,
        page_id: int,
        juz: int,
        page: int,
        text: str,
        chapter: str = "",
    ) -> Dict[str, Any]:
        cleaned_text = strip_html_and_mathml(text, strip_telegram_urls=True)
        cleaned_chapter = strip_html_and_mathml(chapter, strip_telegram_urls=True)
        if warnings is not None and cleaned_text:
            rep = detect_ocr_repetition_loop(cleaned_text, threshold=10)
            if rep is not None:
                word, run_len = rep
                warnings.append(
                    f"Deteksi OCR repetition loop pada {path.name} (book_id={book_id}, page={page}): "
                    f"kata '{word}' berulang {run_len}x berturut-turut."
                )
        return normalize_corpus_record(
            {
                "book_id": book_id,
                "page_id": page_id,
                "juz": juz,
                "volume": juz,
                "page": page,
                "title": title,
                "book_title": title,
                "author": author,
                "death_ah": death_ah,
                "century_h": century_h,
                "chapter": cleaned_chapter,
                "text": cleaned_text,
                "source_file": path.name,
                "source_type": source_type,
                "is_frontmatter": False,
            },
            default_source_type=source_type,
            default_source_file=path.name,
        )

    # 1. Explicit Shamela/OpenITI page markers
    page_matches = list(_PAGE_MARKER_RE.finditer(body))
    if page_matches:
        rows: List[Dict[str, Any]] = []
        for idx, m in enumerate(page_matches, start=1):
            start = m.end()
            end = page_matches[idx].start() if idx < len(page_matches) else len(body)
            seg = body[start:end].strip()
            if not seg:
                continue
            juz = _int_or_none(m.group(1) or m.group(3)) or default_juz
            pg = _int_or_none(m.group(2) or m.group(4) or m.group(5)) or idx
            rows.append(_make_record(page_id=pg, juz=juz, page=pg, text=seg, chapter=meta.get("chapter") or ""))
        if rows:
            return rows

    # 2. Markdown headings (split per heading section when >= 2 non-empty sections exist)
    if heading_matches:
        heading_rows: List[Dict[str, Any]] = []
        preface = body[: heading_matches[0].start()].strip()
        if preface:
            heading_rows.append(
                _make_record(
                    page_id=len(heading_rows) + 1,
                    juz=default_juz,
                    page=len(heading_rows) + 1,
                    text=preface,
                    chapter=meta.get("chapter") or "",
                )
            )
        for idx, hm in enumerate(heading_matches):
            h_title = hm.group(2).strip()
            start = hm.end()
            end = heading_matches[idx + 1].start() if idx + 1 < len(heading_matches) else len(body)
            seg = body[start:end].strip()
            if not seg:
                continue
            heading_rows.append(
                _make_record(
                    page_id=len(heading_rows) + 1,
                    juz=default_juz,
                    page=len(heading_rows) + 1,
                    text=seg,
                    chapter=h_title,
                )
            )
        if len(heading_rows) >= 2:
            return heading_rows

    # 3. Paragraph split (blank-line separated; drop standalone leading '# Title' line)
    cleaned_body = re.sub(r"^\s*#\s+[^\r\n]+\r?\n?", "", body, count=1).strip()
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", cleaned_body) if p.strip()]
    if not paragraphs and cleaned_body:
        paragraphs = [cleaned_body]

    return [
        _make_record(
            page_id=idx,
            juz=default_juz,
            page=idx,
            text=para,
            chapter=meta.get("chapter") or "",
        )
        for idx, para in enumerate(paragraphs, start=1)
    ]


def _read_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if not obj.get("book_id"):
            if path.stem.startswith("partial_"):
                obj["book_id"] = path.stem[len("partial_") :]
            else:
                obj["book_id"] = path.parent.name or "unknown"
        obj["book_id"] = clean_book_id(obj["book_id"], fallback="unknown")
        if not obj.get("source_type"):
            sf = str(obj.get("source_file") or "").lower()
            if sf.endswith((".md", ".markdown")) and not re.match(r"^book_\d+\.md$", sf):
                obj["source_type"] = "markdown_ocr"
            else:
                obj["source_type"] = "shamela"
        rows.append(obj)
    return rows


def _read_corpus_file(path: Path, *, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    if path.suffix.lower() in TEXT_EXTS:
        return ingest_markdown_or_text_file(path, warnings=warnings)
    return _read_jsonl_records(path)


def _write_parquet(records: List[Dict[str, Any]], parquet_path: Path) -> bool:
    if not records:
        return False
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        table = pa.Table.from_pylist(records)
        pq.write_table(table, parquet_path)
        return True
    except Exception:
        pass
    try:
        import polars as pl  # type: ignore

        pl.DataFrame(records).write_parquet(parquet_path)
        return True
    except Exception:
        pass
    try:
        import pandas as pd  # type: ignore

        pd.DataFrame(records).to_parquet(parquet_path, index=False)
        return True
    except Exception:
        return False


def _merge_record_metadata(target: Dict[str, Any], donor: Dict[str, Any]) -> None:
    """Backfill empty/missing metadata fields on `target` from `donor` without overwriting valid values."""
    if not str(target.get("author") or "").strip() and str(donor.get("author") or "").strip():
        target["author"] = str(donor["author"]).strip()
    if _int_or_none(target.get("death_ah")) is None:
        dah = _extract_death_ah(donor)
        if dah is not None:
            target["death_ah"] = dah
    if _int_or_none(target.get("century_h")) is None:
        ch = _extract_century_h(donor)
        if ch is not None:
            target["century_h"] = ch
    t_title = str(target.get("book_title") or target.get("title") or "").strip()
    d_title = str(donor.get("book_title") or donor.get("title") or "").strip()
    if _is_better_title(d_title, t_title):
        target["title"] = d_title
        target["book_title"] = d_title


def _source_slot_for_file(rel_posix: str) -> str:
    first = rel_posix.split("/", 1)[0]
    return first if re.match(r"^source_\d+$", first) else "."


def _collect_expected_sources(input_dir: Path) -> List[Dict[str, str]]:
    meta_file = input_dir / ".drive_sources.json"
    expected: List[Dict[str, str]] = []
    seen_dirs: set[str] = set()
    if meta_file.is_file():
        try:
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict) and item.get("source_dir"):
                        sdir = str(item["source_dir"])
                        seen_dirs.add(sdir)
                        expected.append(
                            {
                                "source_dir": sdir,
                                "drive_ref": str(item.get("drive_ref") or sdir),
                            }
                        )
        except Exception:
            pass
    if input_dir.exists():
        for entry in sorted(input_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir() and re.match(r"^source_\d+$", entry.name) and entry.name not in seen_dirs:
                seen_dirs.add(entry.name)
                expected.append({"source_dir": entry.name, "drive_ref": entry.name})
    return expected


def merge_corpus_with_diagnostics(
    input_dir: Path,
    *,
    sort_books: bool = True,
    min_arabic_words: int = DEFAULT_MIN_ARABIC_WORDS,
    flag_frontmatter: bool = True,
) -> Dict[str, Any]:
    """Merge corpus files with metadata preservation and per-source zero-record diagnostics."""
    files = _discover_corpus_files(input_dir)
    book_meta = _load_sidecar_book_metadata(input_dir)
    expected_sources = _collect_expected_sources(input_dir)
    source_record_counts: Dict[str, int] = {s["source_dir"]: 0 for s in expected_sources}

    seen_recs: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    by_book: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    book_order: List[str] = []
    duplicates_removed = 0
    filtered_short_pages = 0
    warnings: List[str] = []
    seq = 0

    for fp in files:
        rel_posix = fp.relative_to(input_dir).as_posix()
        slot = _source_slot_for_file(rel_posix)
        source_record_counts.setdefault(slot, 0)
        file_rows = _read_corpus_file(fp, warnings=warnings)
        source_record_counts[slot] += len(file_rows)

        for rec in file_rows:
            bid = clean_book_id(rec.get("book_id", "unknown"), fallback="unknown")
            rec["book_id"] = bid
            if min_arabic_words > 0 and count_arabic_words(rec.get("text", "")) < min_arabic_words:
                filtered_short_pages += 1
                continue
            _update_book_meta(book_meta, bid, rec, fp.name)

            key = _record_dedup_key(rec)
            if key in seen_recs:
                duplicates_removed += 1
                _merge_record_metadata(seen_recs[key], rec)
                continue
            seen_recs[key] = rec
            if bid not in by_book:
                by_book[bid] = []
                book_order.append(bid)
            by_book[bid].append((seq, rec))
            seq += 1

    ordered_books = sorted(book_order, key=_book_sort_key) if sort_books else book_order
    merged: List[Dict[str, Any]] = []
    for bid in ordered_books:
        items = by_book[bid]
        items.sort(key=lambda pair: _page_sort_key(pair[1], pair[0]))
        bmeta = book_meta.get(bid, {})
        for _, rec in items:
            _merge_record_metadata(rec, bmeta)
            # Ensure author/death_ah/century_h keys are present and consistent
            if not str(rec.get("author") or "").strip():
                rec["author"] = str(bmeta.get("author") or "")
            if _int_or_none(rec.get("death_ah")) is None and bmeta.get("death_ah") is not None:
                rec["death_ah"] = bmeta["death_ah"]
            if _int_or_none(rec.get("century_h")) is None:
                if bmeta.get("century_h") is not None:
                    rec["century_h"] = bmeta["century_h"]
                elif _int_or_none(rec.get("death_ah")) is not None:
                    rec["century_h"] = ((int(rec["death_ah"]) - 1) // 100) + 1
            merged.append(
                normalize_corpus_record(
                    rec,
                    default_source_type=str(rec.get("source_type") or bmeta.get("source_type") or "shamela"),
                    default_source_file=str(rec.get("source_file") or ""),
                )
            )

    if flag_frontmatter and merged:
        merged = mark_frontmatter_pages(merged, group_key="book_id")

    zero_record_sources: List[Dict[str, str]] = []
    for src in expected_sources:
        sdir = src["source_dir"]
        if source_record_counts.get(sdir, 0) == 0:
            zero_record_sources.append(
                {
                    "source_dir": sdir,
                    "drive_ref": src["drive_ref"],
                    "reason": "0 records extracted from source",
                }
            )
            warnings.append(
                f"Sumber '{src['drive_ref']}' ({sdir}) menghasilkan 0 record korpus."
            )

    rel_files = [fp.relative_to(input_dir).as_posix() for fp in files]
    return {
        "records": merged,
        "source_files": rel_files,
        "duplicates_removed": duplicates_removed,
        "filtered_short_pages": filtered_short_pages,
        "book_meta": book_meta,
        "zero_record_sources": zero_record_sources,
        "warnings": warnings,
    }


def merge_corpus_records(
    input_dir: Path,
    *,
    sort_books: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Read, deterministically deduplicate by (book_id, page_id), and order corpus records."""
    res = merge_corpus_with_diagnostics(input_dir, sort_books=sort_books)
    return res["records"], res["source_files"], res["duplicates_removed"]


def run(ctx: Any) -> Optional[Dict[str, Any]]:
    params = ctx.params
    formats = list(params.get("formats") or ["jsonl", "parquet", "markdown"])
    preserve_citations = bool(params.get("preserve_citations", True))
    sort_books = bool(params.get("sort_books", True))
    strict_sources = bool(params.get("strict_sources", False))
    raw_min_words = params.get("min_arabic_words")
    min_arabic_words = max(0, int(raw_min_words)) if raw_min_words is not None else DEFAULT_MIN_ARABIC_WORDS
    flag_frontmatter = bool(params.get("flag_frontmatter", True))

    ctx.report_progress(15, "Memindai file korpus (JSONL / MD / TXT) dari seluruh input...")
    diag = merge_corpus_with_diagnostics(
        ctx.input_dir,
        sort_books=sort_books,
        min_arabic_words=min_arabic_words,
        flag_frontmatter=flag_frontmatter,
    )
    records: List[Dict[str, Any]] = diag["records"]
    source_files: List[str] = diag["source_files"]
    duplicates_removed: int = diag["duplicates_removed"]
    filtered_short_pages: int = diag.get("filtered_short_pages", 0)
    zero_record_sources: List[Dict[str, str]] = diag["zero_record_sources"]
    warnings: List[str] = diag["warnings"]

    for w in warnings:
        ctx.report_progress(25, f"PERINGATAN: {w}", level="warn")

    if strict_sources and zero_record_sources:
        bad = ", ".join(s["drive_ref"] for s in zero_record_sources)
        raise ValueError(f"Satu atau lebih drive_inputs menghasilkan 0 record: {bad}")

    if not records:
        raise ValueError(
            "Tidak ada record korpus ditemukan (corpus.jsonl / partial_*.jsonl / .md / .txt kosong atau tidak ada). "
            "Periksa drive_input dan drive_inputs."
        )

    by_book: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_book.setdefault(str(rec["book_id"]), []).append(rec)

    ctx.report_progress(
        50,
        f"Menggabungkan {len(records)} halaman dari {len(by_book)} kitab "
        f"({duplicates_removed} duplikat dibuang)...",
    )

    # 1. corpus.jsonl
    if "jsonl" in formats:
        jsonl_path = ctx.output_dir / "corpus.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 2. corpus.parquet
    parquet_written = False
    if "parquet" in formats or "jsonl" in formats:
        parquet_written = _write_parquet(records, ctx.output_dir / "corpus.parquet")

    # 3. book_<id>.md with [ج X / ص Y] citations
    markdown_files: List[str] = []
    used_md_ids: set[str] = set()
    book_md_file: Dict[str, str] = {}
    if "markdown" in formats:
        for bid, rows in by_book.items():
            title = rows[0].get("book_title") or rows[0].get("title") or bid
            author = rows[0].get("author") or ""
            death_ah = rows[0].get("death_ah")
            century_h = rows[0].get("century_h")
            src_type = rows[0].get("source_type") or "shamela"
            lines = [
                "---",
                f'book_id: "{bid}"',
                f'book_title: "{title}"',
                f'title: "{title}"',
                f'author: "{author}"',
                f'source_type: "{src_type}"',
            ]
            if death_ah is not None:
                lines.append(f"death_ah: {death_ah}")
            if century_h is not None:
                lines.append(f"century_h: {century_h}")
            lines.extend(
                [
                    'source: "merge_corpora"',
                    "---",
                    "",
                    f"# {title}",
                    "",
                ]
            )
            for r in rows:
                if preserve_citations:
                    lines.append(f"## [ج {r.get('juz', 1)} / ص {r.get('page', 1)}]")
                lines.append(str(r.get("text", "")))
                lines.append("")
            md_name = f"book_{_safe_book_filename_id(bid, used=used_md_ids)}.md"
            book_md_file[bid] = md_name
            (ctx.output_dir / md_name).write_text("\n".join(lines), encoding="utf-8")
            markdown_files.append(md_name)

    # 4. index_manifest.json
    book_counts = {bid: len(rows) for bid, rows in by_book.items()}
    books_metadata = {
        bid: {
            "book_id": bid,
            "book_title": rows[0].get("book_title") or rows[0].get("title") or bid,
            "title": rows[0].get("book_title") or rows[0].get("title") or bid,
            "author": rows[0].get("author") or "",
            "death_ah": rows[0].get("death_ah"),
            "century_h": rows[0].get("century_h"),
            "source_type": rows[0].get("source_type") or "shamela",
            "page_count": len(rows),
            "frontmatter_pages": sum(1 for r in rows if r.get("is_frontmatter")),
            **({"markdown_file": book_md_file[bid]} if bid in book_md_file else {}),
        }
        for bid, rows in by_book.items()
        if rows
    }
    manifest = {
        "source": "merge_corpora",
        "source_files": source_files,
        "books_exported": list(by_book.keys()),
        "books_metadata": books_metadata,
        "book_page_counts": book_counts,
        "total_records": len(records),
        "duplicates_removed": duplicates_removed,
        "filtered_short_pages": filtered_short_pages,
        "min_arabic_words": min_arabic_words,
        "formats": formats,
        "parquet_generated": parquet_written,
        "markdown_files": markdown_files,
        "preserve_citations": preserve_citations,
        "zero_record_sources": zero_record_sources,
        "warnings": warnings,
    }
    (ctx.output_dir / "index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. SUMMARY_FOR_GEMINI.md
    book_list_preview = ", ".join(list(by_book.keys())[:20])
    summary_lines = [
        "# Merge Corpora Summary",
        "",
        f"- Source files merged: `{len(source_files)}`",
        f"- Books merged: `{len(by_book)}` ({book_list_preview})",
        f"- Total unique pages/records: `{len(records)}`",
        f"- Duplicates removed: `{duplicates_removed}`",
        f"- Filtered short/empty pages (< {min_arabic_words} Arabic words): `{filtered_short_pages}`",
        f"- Parquet generated: `{parquet_written}`",
        f"- Citations preserved (`[ج X / ص Y]`): `{preserve_citations}`",
    ]
    if warnings:
        summary_lines.extend(["", "## Warnings", ""])
        for w in warnings:
            summary_lines.append(f"- {w}")
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    ctx.report_progress(
        90,
        f"Penggabungan korpus selesai ({len(records)} halaman, {len(by_book)} kitab).",
    )
    return None
