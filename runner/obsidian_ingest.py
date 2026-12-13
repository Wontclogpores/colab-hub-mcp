"""Multi-source corpus ingestion and section splitting for Obsidian Vault Builder."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from corpus_utils import clean_shamela_text
except ImportError:
    from runner.corpus_utils import clean_shamela_text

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
    """Strip Arabic-Indic footnote digits ([\u0660-\u0669]+) and title punctuation (:؟.،) cleanly."""
    cleaned = _ARABIC_FOOTNOTE_DIGITS_RE.sub("", str(raw or ""))
    cleaned = _TITLE_STRIP_PUNCT_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def sanitize_obsidian_slug(raw: str, fallback: str = "item", max_len: int = 80) -> str:
    """Sanitize a string into an OS-safe and Obsidian-wikilink-safe slug bounded by UTF-8 byte length."""
    cleaned = _ARABIC_FOOTNOTE_DIGITS_RE.sub("", str(raw or ""))
    cleaned = _TITLE_STRIP_PUNCT_RE.sub(" ", cleaned)
    cleaned = _ILLEGAL_SLUG_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub("_", cleaned).strip("._- ")
    if not cleaned:
        return fallback
    # Bound by UTF-8 bytes so multi-byte Arabic names never exceed Linux ext4 NAME_MAX (255 bytes)
    encoded = cleaned.encode("utf-8")
    if len(encoded) > max_len:
        cleaned = encoded[:max_len].decode("utf-8", errors="ignore")
    return cleaned.rstrip("._- ") or fallback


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


def _ingest_shamela_jsonl(
    path: Path,
    split_strategy: str,
    max_section_chars: int,
    used_slugs: set[str],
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
        bid = str(rec.get("book_id") or path.stem)
        by_book.setdefault(bid, []).append(rec)

    books: List[BookDocument] = []
    for bid, rows in by_book.items():
        title = str(rows[0].get("title") or bid).strip()
        author = str(rows[0].get("author") or "").strip()
        slug = _unique_slug(sanitize_obsidian_slug(title, fallback=f"book_{bid}"), used_slugs)

        raw_blocks: List[Tuple[str, List[str], str]] = []
        buf_lines: List[str] = []
        buf_cites: List[str] = []
        buf_len = 0
        buf_heading = ""
        part_num = 1

        for r in rows:
            txt = clean_shamela_text(str(r.get("text") or "").strip())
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

        sections = _make_sections_from_blocks(slug, title, author, "shamela", raw_blocks, max_section_chars)
        if sections:
            books.append(
                BookDocument(
                    book_slug=slug,
                    book_title=title,
                    author=author,
                    source_type="shamela",
                    sections=sections,
                )
            )
    return books


def _ingest_markdown(
    path: Path,
    split_strategy: str,
    max_section_chars: int,
    used_slugs: set[str],
) -> Optional[BookDocument]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    meta, body = _parse_simple_frontmatter(raw)
    title = meta.get("title") or path.stem
    author = meta.get("author") or ""
    slug = _unique_slug(sanitize_obsidian_slug(title, fallback=path.stem), used_slugs)

    raw_blocks: List[Tuple[str, List[str], str]] = []
    cur_title = title
    cur_lines: List[str] = []

    use_headings = split_strategy in ("headings", "auto")
    use_pages = split_strategy in ("pages", "auto")

    for line in body.splitlines():
        if use_pages and _PAGE_MARKER_RE.match(line.strip()):
            if cur_lines:
                raw_blocks.append((cur_title, [], "\n".join(cur_lines)))
                cur_lines = []
            cur_title = line.strip().lstrip("#").strip()
            cur_lines.append(line)
            continue
        if use_headings:
            hm = _HEADING_RE.match(line)
            if hm:
                if cur_lines:
                    raw_blocks.append((cur_title, [], "\n".join(cur_lines)))
                    cur_lines = []
                cur_title = sanitize_turats_title(hm.group(2).strip()) or hm.group(2).strip()
                cur_lines.append(line)
                continue
            if _ARABIC_CHAPTER_HEADING_RE.match(line.strip()):
                if cur_lines:
                    raw_blocks.append((cur_title, [], "\n".join(cur_lines)))
                    cur_lines = []
                cur_title = sanitize_turats_title(line.strip()) or line.strip()
                cur_lines.append(f"## {cur_title}")
                continue
        cur_lines.append(line)

    if cur_lines:
        raw_blocks.append((cur_title, [], "\n".join(cur_lines)))

    sections = _make_sections_from_blocks(slug, title, author, "markdown", raw_blocks, max_section_chars)
    if not sections:
        return None
    return BookDocument(
        book_slug=slug,
        book_title=title,
        author=author,
        source_type="markdown",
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
                        ingested_shamela_book_ids.add(str(rec["book_id"]))
                except json.JSONDecodeError:
                    continue
            books.extend(_ingest_shamela_jsonl(jf, split_strategy, max_section_chars, used_slugs))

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
                    if head_meta.get("book_id") and str(head_meta["book_id"]) in ingested_shamela_book_ids:
                        continue
                doc = _ingest_markdown(f, split_strategy, max_section_chars, used_slugs)
                if doc:
                    books.append(doc)
            elif ext == ".txt":
                doc = _ingest_txt(f, max_section_chars, used_slugs, split_strategy=split_strategy)
                if doc:
                    books.append(doc)
    return books
