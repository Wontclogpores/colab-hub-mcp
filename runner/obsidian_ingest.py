"""Multi-source corpus ingestion and section splitting for Obsidian Vault Builder."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from corpus_utils import (
        clean_book_id,
        clean_shamela_text,
        lookup_classical_book_metadata,
        normalize_nfc,
        strip_html_and_mathml,
    )
except ImportError:
    from runner.corpus_utils import (
        clean_book_id,
        clean_shamela_text,
        lookup_classical_book_metadata,
        normalize_nfc,
        strip_html_and_mathml,
    )

IGNORED_FILENAMES = frozenset(
    {
        "SUMMARY_FOR_GEMINI.md",
        "_checkpoint.json",
        "index_manifest.json",
        "manifest.json",
        "profile.json",
    }
)

_ILLEGAL_SLUG_RE = re.compile(r'[/\\:*?"<>|^#\[\]\x00-\x1f]')
_EMPTY_PAIR_RE = re.compile(r"(?:«\s*»|\(\s*\)|\[\s*\]|\{\s*\}|\"\"|'')")
_DECORATIVE_QUOTES_DASHES_RE = re.compile(r"[«»\"'—–]+")
_ARABIC_FOOTNOTE_DIGITS_RE = re.compile(r"[\u0660-\u0669]+")
_TITLE_STRIP_PUNCT_RE = re.compile(r"[:؟.،]+")
_WHITESPACE_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_PAGE_MARKER_RE = re.compile(
    r"^(?:##\s*\[ج\s*\d+\s*/\s*ص\s*\d+\]|##\s*Page\s+\d+|---\s*Page\s+\d+\s*---)\s*$",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[ج\s*\d+\s*/\s*ص\s*\d+\]")
_OPENITI_MILESTONE_RE = re.compile(r"^###\s+\|+\s*(.+?)\s*$")
_OPENITI_PAGE_RE = re.compile(r"PageV(\d+)P(\d+)")
_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
_ARABIC_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:المقامة|المجلس|الباب|باب|فصل|كتاب|مقدمة|المسألة|مسألة|مبحث|تنبيه|فائدة|خاتمة)(?:\b|(?=\s|[:：\-–—.\u060C\u061F]|$))[^\n]{0,80}\s*$"
)


@dataclass
class SectionRecord:
    section_uid: str
    book_slug: str
    book_title: str
    author: str
    source_type: str
    section_index: int
    section_title: str
    citations: List[str]
    text: str
    content_sha256: str


@dataclass
class BookDocument:
    book_slug: str
    book_title: str
    author: str
    source_type: str
    sections: List[SectionRecord] = field(default_factory=list)


def sanitize_turats_title(raw: str) -> str:
    """Strip HTML/MathML, Arabic-Indic footnote digits ([\u0660-\u0669]+), empty quotes («»), and title punctuation (:؟.،) cleanly."""
    cleaned = strip_html_and_mathml(normalize_nfc(raw))
    cleaned = _ARABIC_FOOTNOTE_DIGITS_RE.sub("", cleaned)
    cleaned = _EMPTY_PAIR_RE.sub(" ", cleaned)
    cleaned = _TITLE_STRIP_PUNCT_RE.sub(" ", cleaned)
    return normalize_nfc(_WHITESPACE_RE.sub(" ", cleaned).strip())


def _truncate_slug_on_word_boundary(slug: str, max_bytes: int) -> str:
    """Truncate an underscore-delimited slug to <= max_bytes UTF-8 without splitting words."""
    nfc = normalize_nfc(slug).strip("._- ")
    if not nfc or len(nfc.encode("utf-8")) <= max_bytes:
        return nfc
    parts = [p for p in nfc.split("_") if p]
    out: List[str] = []
    cur_bytes = 0
    for part in parts:
        pb = len(part.encode("utf-8"))
        sep = 1 if out else 0
        if out and cur_bytes + sep + pb > max_bytes:
            break
        if not out and pb > max_bytes:
            # Single token exceeds max_bytes: trim safely on UTF-8 char/combining boundary
            trimmed = part.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
            while trimmed and unicodedata.category(trimmed[-1]) in ("Mn", "Mc", "Me"):
                trimmed = trimmed[:-1]
            return trimmed.rstrip("._- ")
        out.append(part)
        cur_bytes += sep + pb
    return "_".join(out).rstrip("._- ")


def sanitize_obsidian_slug(raw: str, fallback: str = "item", max_len: int = 80) -> str:
    """Sanitize a string into an OS-safe, NFC-normalized, word-boundary-bounded Obsidian slug."""
    cleaned = strip_html_and_mathml(normalize_nfc(raw))
    cleaned = _ARABIC_FOOTNOTE_DIGITS_RE.sub("", cleaned)
    cleaned = _EMPTY_PAIR_RE.sub(" ", cleaned)
    cleaned = _DECORATIVE_QUOTES_DASHES_RE.sub(" ", cleaned)
    cleaned = _TITLE_STRIP_PUNCT_RE.sub(" ", cleaned)
    cleaned = _ILLEGAL_SLUG_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub("_", cleaned).strip("._- ")
    if not cleaned:
        return normalize_nfc(fallback)
    # Bound by UTF-8 bytes on '_' word boundaries so Arabic words are never sliced mid-word
    bounded = _truncate_slug_on_word_boundary(cleaned, max_len)
    return normalize_nfc(bounded or fallback)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _snap_split_long_paragraph(para: str, max_section_chars: int) -> List[str]:
    """Split an overly long paragraph on sentence boundaries rather than mid-word/mid-sentence."""
    remaining = para.strip()
    if len(remaining) <= max_section_chars:
        return [remaining] if remaining else []
    parts: List[str] = []
    floor = int(max_section_chars * 0.60)
    while len(remaining) > max_section_chars:
        window = remaining[:max_section_chars]
        cut = -1
        for sep in ("\n", ".", "؟", "!", "؛", "،", " "):
            pos = window.rfind(sep)
            if pos >= floor:
                cut = pos + len(sep)
                break
        if cut <= 0:
            cut = max_section_chars
        seg = remaining[:cut].strip()
        if seg:
            parts.append(seg)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _split_paragraphs_bounded(text: str, max_section_chars: int) -> List[str]:
    """Split text along paragraph and sentence boundaries so each chunk stays <= max_section_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not paragraphs:
        return []
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for para in paragraphs:
        if len(para) > max_section_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf = []
                cur_len = 0
            chunks.extend(_snap_split_long_paragraph(para, max_section_chars))
            continue
        added = len(para) + (2 if buf else 0)
        if buf and cur_len + added > max_section_chars:
            chunks.append("\n\n".join(buf))
            buf = [para]
            cur_len = len(para)
        else:
            buf.append(para)
            cur_len += added
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _parse_simple_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def _make_sections_from_blocks(
    book_slug: str,
    book_title: str,
    author: str,
    source_type: str,
    raw_blocks: List[Tuple[str, List[str], str]],
    max_section_chars: int,
) -> List[SectionRecord]:
    sections: List[SectionRecord] = []
    sec_idx = 0
    for title, citations, body in raw_blocks:
        body_clean = body.strip()
        if not body_clean:
            continue
        sub_chunks = (
            [body_clean]
            if len(body_clean) <= max_section_chars
            else _split_paragraphs_bounded(body_clean, max_section_chars)
        )
        for part_i, chunk in enumerate(sub_chunks):
            sec_idx += 1
            sec_title = title if len(sub_chunks) == 1 else f"{title} ({part_i + 1})"
            extracted_cites = list(dict.fromkeys(citations + _CITATION_RE.findall(chunk)))
            uid = f"{book_slug}::{sec_idx:04d}"
            sections.append(
                SectionRecord(
                    section_uid=uid,
                    book_slug=book_slug,
                    book_title=book_title,
                    author=author,
                    source_type=source_type,
                    section_index=sec_idx,
                    section_title=sec_title,
                    citations=extracted_cites,
                    text=chunk,
                    content_sha256=_sha256_text(chunk),
                )
            )
    return sections


def _load_input_manifests(src_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load per-book metadata (author, source_type, book_title) from index_manifest.json / manifest.json."""
    meta_map: Dict[str, Dict[str, Any]] = {}
    if not src_dir.exists():
        return meta_map
    for fname in ("index_manifest.json", "manifest.json", "books_metadata.json"):
        for mpath in sorted(src_dir.rglob(fname)):
            if not mpath.is_file():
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
                title = normalize_nfc(
                    info.get("book_title") or info.get("book_name") or info.get("title") or ""
                ).strip()
                author = normalize_nfc(info.get("author") or info.get("author_name") or "").strip()
                source_type = normalize_nfc(info.get("source_type") or "").strip()
                entry = {
                    "book_title": title,
                    "author": author,
                    "source_type": source_type,
                    "death_ah": info.get("death_ah"),
                    "century_h": info.get("century_h"),
                }
                if bid:
                    prev = meta_map.setdefault(bid, {})
                    for k, v in entry.items():
                        if v and not prev.get(k):
                            prev[k] = v
                if title:
                    tkey = f"title::{title}"
                    prev_t = meta_map.setdefault(tkey, {})
                    for k, v in entry.items():
                        if v and not prev_t.get(k):
                            prev_t[k] = v
    return meta_map


def _infer_row_source_type(rows: List[Dict[str, Any]], manifest_entry: Dict[str, Any]) -> str:
    for r in rows[:5]:
        st = normalize_nfc(r.get("source_type") or "").strip()
        if st:
            return st
    if manifest_entry.get("source_type"):
        return str(manifest_entry["source_type"])
    for r in rows[:5]:
        sf = str(r.get("source_file") or "").lower()
        if sf.endswith((".md", ".markdown")) and not re.match(r"^book_\d+\.md$", sf):
            return "markdown_ocr"
        if sf.endswith(".ara1") or ".markdown" in sf:
            return "openiti"
        if sf.endswith(".txt"):
            return "text"
    return "shamela"


def _ingest_shamela_jsonl(
    path: Path,
    split_strategy: str,
    max_section_chars: int,
    used_slugs: set[str],
    manifest_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[BookDocument]:
    by_book: Dict[str, List[Dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        bid = clean_book_id(rec.get("book_id") or path.stem, fallback=path.stem)
        by_book.setdefault(bid, []).append(rec)

    books: List[BookDocument] = []
    for bid, rows in by_book.items():
        m_entry = (manifest_meta or {}).get(bid) or {}
        raw_title = (
            m_entry.get("book_title")
            or next((r.get("book_title") or r.get("title") for r in rows if r.get("book_title") or r.get("title")), None)
            or bid
        )
        title = normalize_nfc(raw_title).strip()
        if not m_entry and title and manifest_meta:
            m_entry = manifest_meta.get(f"title::{title}") or {}

        author = normalize_nfc(
            next((r.get("author") for r in rows if str(r.get("author") or "").strip()), None)
            or m_entry.get("author")
            or ""
        ).strip()
        if not author:
            fb = lookup_classical_book_metadata(book_id=bid, title=title)
            if fb.get("author"):
                author = normalize_nfc(fb["author"]).strip()

        source_type = _infer_row_source_type(rows, m_entry)
        slug = _unique_slug(sanitize_obsidian_slug(title, fallback=f"book_{bid}"), used_slugs)

        raw_blocks: List[Tuple[str, List[str], str]] = []
        buf_lines: List[str] = []
        buf_cites: List[str] = []
        buf_len = 0
        buf_heading = ""
        part_num = 1

        for r in rows:
            txt = clean_shamela_text(strip_html_and_mathml(str(r.get("text") or "").strip()))
            if not txt:
                continue
            juz = r.get("juz") or r.get("vol") or 1
            page = r.get("page") or r.get("page_num") or 1
            cite = f"[ج {juz} / ص {page}]"
            entry = f"### {cite}\n{txt}"
            first_line = txt.splitlines()[0].strip() if txt.splitlines() else ""
            detected_heading = sanitize_turats_title(first_line) if _ARABIC_CHAPTER_HEADING_RE.match(first_line) else ""
            if split_strategy == "pages":
                block_title = detected_heading or f"Halaman {cite}"
                raw_blocks.append((block_title, [cite], entry))
                continue
            if detected_heading and buf_lines:
                first_c = buf_cites[0] if buf_cites else f"Bagian {part_num}"
                block_title = buf_heading or f"Bagian {part_num} {first_c}"
                raw_blocks.append((block_title, list(buf_cites), "\n\n".join(buf_lines)))
                part_num += 1
                buf_lines = [entry]
                buf_cites = [cite]
                buf_len = len(entry)
                buf_heading = detected_heading
                continue
            if buf_lines and buf_len + len(entry) + 2 > max_section_chars:
                first_c = buf_cites[0] if buf_cites else f"Bagian {part_num}"
                block_title = buf_heading or f"Bagian {part_num} {first_c}"
                raw_blocks.append((block_title, list(buf_cites), "\n\n".join(buf_lines)))
                part_num += 1
                buf_lines = [entry]
                buf_cites = [cite]
                buf_len = len(entry)
                buf_heading = detected_heading
            else:
                if detected_heading and not buf_heading:
                    buf_heading = detected_heading
                buf_lines.append(entry)
                buf_cites.append(cite)
                buf_len += len(entry) + 2

        if buf_lines:
            first_c = buf_cites[0] if buf_cites else f"Bagian {part_num}"
            block_title = buf_heading or f"Bagian {part_num} {first_c}"
            raw_blocks.append((block_title, list(buf_cites), "\n\n".join(buf_lines)))

        sections = _make_sections_from_blocks(slug, title, author, source_type, raw_blocks, max_section_chars)
        if sections:
            books.append(
                BookDocument(
                    book_slug=slug,
                    book_title=title,
                    author=author,
                    source_type=source_type,
                    sections=sections,
                )
            )
    return books


def _ingest_markdown(
    path: Path,
    split_strategy: str,
    max_section_chars: int,
    used_slugs: set[str],
    manifest_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[BookDocument]:
    raw = normalize_nfc(path.read_text(encoding="utf-8", errors="ignore"))
    meta, body = _parse_simple_frontmatter(raw)
    bid = clean_book_id(meta.get("book_id") or meta.get("id") or path.stem, fallback=path.stem)
    title = normalize_nfc(meta.get("book_title") or meta.get("title") or path.stem).strip()
    m_entry = ((manifest_meta or {}).get(bid) or (manifest_meta or {}).get(f"title::{title}") or {})

    author = normalize_nfc(meta.get("author") or m_entry.get("author") or "").strip()
    if not author:
        fb = lookup_classical_book_metadata(book_id=bid, title=title)
        if fb.get("author"):
            author = normalize_nfc(fb["author"]).strip()

    raw_src = str(meta.get("source") or "").strip().lower()
    source_type = normalize_nfc(meta.get("source_type") or m_entry.get("source_type") or "").strip()
    if not source_type:
        source_type = "shamela" if "shamela" in raw_src else "markdown_ocr"

    slug = _unique_slug(sanitize_obsidian_slug(title, fallback=path.stem), used_slugs)

    raw_blocks: List[Tuple[str, List[str], str]] = []
    cur_title = title
    cur_lines: List[str] = []

    use_headings = split_strategy in ("headings", "auto")
    use_pages = split_strategy in ("pages", "auto")

    for line in body.splitlines():
        if use_pages and _PAGE_MARKER_RE.match(line.strip()):
            if cur_lines:
                raw_blocks.append((cur_title, [], strip_html_and_mathml("\n".join(cur_lines))))
                cur_lines = []
            cur_title = strip_html_and_mathml(line.strip().lstrip("#").strip())
            cur_lines.append(line)
            continue
        if use_headings:
            hm = _HEADING_RE.match(line)
            if hm:
                if cur_lines:
                    raw_blocks.append((cur_title, [], strip_html_and_mathml("\n".join(cur_lines))))
                    cur_lines = []
                cur_title = sanitize_turats_title(hm.group(2).strip()) or hm.group(2).strip()
                cur_lines.append(line)
                continue
            if _ARABIC_CHAPTER_HEADING_RE.match(line.strip()):
                if cur_lines:
                    raw_blocks.append((cur_title, [], strip_html_and_mathml("\n".join(cur_lines))))
                    cur_lines = []
                cur_title = sanitize_turats_title(line.strip()) or line.strip()
                cur_lines.append(f"## {cur_title}")
                continue
        cur_lines.append(line)

    if cur_lines:
        raw_blocks.append((cur_title, [], strip_html_and_mathml("\n".join(cur_lines))))

    sections = _make_sections_from_blocks(slug, title, author, source_type, raw_blocks, max_section_chars)
    if not sections:
        return None
    return BookDocument(
        book_slug=slug,
        book_title=title,
        author=author,
        source_type=source_type,
        sections=sections,
    )


def _ingest_openiti(
    path: Path,
    max_section_chars: int,
    used_slugs: set[str],
) -> Optional[BookDocument]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    title = path.stem
    author = ""
    body_lines: List[str] = []
    in_header = raw.startswith("######OpenITI#")

    for line in raw.splitlines():
        if in_header:
            if "#META#Header#End#" in line:
                in_header = False
                continue
            if "#META#" in line and "::" in line:
                k, v = line.split("::", 1)
                val = v.strip()
                if "BookTitle" in k and val and val != "NODATA":
                    title = val
                elif "Author" in k and val and val != "NODATA":
                    author = val
            continue
        body_lines.append(line)

    slug = _unique_slug(sanitize_obsidian_slug(title, fallback=path.stem), used_slugs)
    raw_blocks: List[Tuple[str, List[str], str]] = []
    cur_title = title
    cur_lines: List[str] = []

    for line in body_lines:
        mm = _OPENITI_MILESTONE_RE.match(line.strip())
        if mm:
            if cur_lines:
                raw_blocks.append((cur_title, _extract_openiti_cites("\n".join(cur_lines)), "\n".join(cur_lines)))
                cur_lines = []
            cur_title = mm.group(1).strip()
            cur_lines.append(f"## {cur_title}")
            continue
        cur_lines.append(line)

    if cur_lines:
        raw_blocks.append((cur_title, _extract_openiti_cites("\n".join(cur_lines)), "\n".join(cur_lines)))

    sections = _make_sections_from_blocks(slug, title, author, "openiti", raw_blocks, max_section_chars)
    if not sections:
        return None
    return BookDocument(
        book_slug=slug,
        book_title=title,
        author=author,
        source_type="openiti",
        sections=sections,
    )


def _extract_openiti_cites(text: str) -> List[str]:
    return [f"[ج {int(v)} / ص {int(p)}]" for v, p in _OPENITI_PAGE_RE.findall(text)]


def _ingest_txt(
    path: Path,
    max_section_chars: int,
    used_slugs: set[str],
    split_strategy: str = "auto",
) -> Optional[BookDocument]:
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return None
    title = path.stem
    slug = _unique_slug(sanitize_obsidian_slug(title, fallback=path.stem), used_slugs)
    raw_blocks: List[Tuple[str, List[str], str]] = []
    if split_strategy in ("auto", "headings"):
        cur_title = title
        cur_lines: List[str] = []
        for line in raw.splitlines():
            if _ARABIC_CHAPTER_HEADING_RE.match(line.strip()):
                if cur_lines:
                    raw_blocks.append((cur_title, [], "\n".join(cur_lines)))
                    cur_lines = []
                cur_title = sanitize_turats_title(line.strip()) or line.strip()
                cur_lines.append(f"## {cur_title}")
            else:
                cur_lines.append(line)
        if cur_lines:
            raw_blocks.append((cur_title, [], "\n".join(cur_lines)))
    if not raw_blocks:
        raw_blocks = [(title, [], raw)]
    sections = _make_sections_from_blocks(slug, title, "", "text", raw_blocks, max_section_chars)
    if not sections:
        return None
    return BookDocument(
        book_slug=slug,
        book_title=title,
        author="",
        source_type="text",
        sections=sections,
    )


def _unique_slug(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    candidate = f"{base}_{i}"
    used.add(candidate)
    return candidate


def _is_openiti_file(path: Path) -> bool:
    name = path.name
    return (
        name.endswith("-ara1")
        or name.endswith(".mARkdown")
        or name.endswith(".completed")
        or ".mARkdown" in name
        or "-ara1." in name
    )


def ingest_sources(
    source_dirs: List[Path],
    split_strategy: str = "auto",
    max_section_chars: int = 8000,
) -> List[BookDocument]:
    """Ingest heterogeneous book/corpus files from 1..N directories into normalized BookDocuments."""
    books: List[BookDocument] = []
    used_slugs: set[str] = set()

    for src_dir in source_dirs:
        if not src_dir.exists():
            continue
        manifest_meta = _load_input_manifests(src_dir)
        files = sorted(p for p in src_dir.rglob("*") if p.is_file())
        jsonl_files = [
            f
            for f in files
            if f.suffix.lower() == ".jsonl"
            and f.name not in IGNORED_FILENAMES
            and not any(part.startswith(".") for part in f.relative_to(src_dir).parts)
        ]
        ingested_shamela_book_ids: set[str] = set()
        for jf in jsonl_files:
            # Track Shamela book_ids from JSONL so sibling book_<id>.md exports in the same dir aren't ingested twice
            for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("book_id") is not None:
                        ingested_shamela_book_ids.add(clean_book_id(rec["book_id"], fallback=""))
                except json.JSONDecodeError:
                    continue
            books.extend(_ingest_shamela_jsonl(jf, split_strategy, max_section_chars, used_slugs, manifest_meta=manifest_meta))

        for f in files:
            if f.name in IGNORED_FILENAMES or any(part.startswith(".") for part in f.relative_to(src_dir).parts):
                continue
            ext = f.suffix.lower()
            if ext == ".jsonl":
                continue
            elif _is_openiti_file(f):
                doc = _ingest_openiti(f, max_section_chars, used_slugs)
                if doc:
                    books.append(doc)
            elif ext in (".md", ".markdown"):
                if ingested_shamela_book_ids:
                    head_meta, _ = _parse_simple_frontmatter(f.read_text(encoding="utf-8", errors="ignore")[:1024])
                    if head_meta.get("book_id") and clean_book_id(head_meta["book_id"], fallback="") in ingested_shamela_book_ids:
                        continue
                doc = _ingest_markdown(f, split_strategy, max_section_chars, used_slugs, manifest_meta=manifest_meta)
                if doc:
                    books.append(doc)
            elif ext == ".txt":
                doc = _ingest_txt(f, max_section_chars, used_slugs, split_strategy=split_strategy)
                if doc:
                    books.append(doc)
    return books
