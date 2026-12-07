"""Zone 3 Recipe: Multi-stage fan-in corpus merger with deterministic deduplication."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RECIPE_META = {
    "name": "merge_corpora",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "cpu",
}


def _safe_book_filename_id(book_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(book_id).strip()).strip("._")
    return cleaned or "unknown"


def _int_or_none(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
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


def _discover_corpus_files(input_dir: Path) -> List[Path]:
    """Deterministically discover all corpus.jsonl and partial_*.jsonl files under input_dir."""
    if not input_dir.exists():
        return []
    matches: List[Path] = []
    for p in input_dir.rglob("*.jsonl"):
        if not p.is_file():
            continue
        name = p.name
        if name == "corpus.jsonl" or name.startswith("partial_"):
            matches.append(p)
    matches.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return matches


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
        rows.append(obj)
    return rows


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


def merge_corpus_records(
    input_dir: Path,
    *,
    sort_books: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Read, deterministically deduplicate by (book_id, page_id), and order corpus records."""
    files = _discover_corpus_files(input_dir)
    if not files:
        return [], [], 0

    seen: set[Tuple[Any, ...]] = set()
    by_book: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    book_order: List[str] = []
    duplicates_removed = 0
    seq = 0

    for fp in files:
        for rec in _read_jsonl_records(fp):
            key = _record_dedup_key(rec)
            if key in seen:
                duplicates_removed += 1
                continue
            seen.add(key)
            bid = str(rec.get("book_id", "unknown")).strip() or "unknown"
            rec["book_id"] = bid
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
        for _, rec in items:
            merged.append(rec)

    rel_files = [fp.relative_to(input_dir).as_posix() for fp in files]
    return merged, rel_files, duplicates_removed


def run(ctx: Any) -> Optional[Dict[str, Any]]:
    params = ctx.params
    formats = list(params.get("formats") or ["jsonl", "parquet", "markdown"])
    preserve_citations = bool(params.get("preserve_citations", True))
    sort_books = bool(params.get("sort_books", True))

    ctx.report_progress(15, "Memindai file corpus.jsonl & partial_*.jsonl dari seluruh input...")
    records, source_files, duplicates_removed = merge_corpus_records(
        ctx.input_dir,
        sort_books=sort_books,
    )

    if not records:
        raise ValueError(
            "Tidak ada record korpus ditemukan (corpus.jsonl / partial_*.jsonl kosong atau tidak ada). "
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
    if "markdown" in formats:
        for bid, rows in by_book.items():
            title = rows[0].get("title") or bid
            author = rows[0].get("author") or ""
            lines = [
                "---",
                f'book_id: "{bid}"',
                f'title: "{title}"',
                f'author: "{author}"',
                'source: "merge_corpora"',
                "---",
                "",
                f"# {title}",
                "",
            ]
            for r in rows:
                if preserve_citations:
                    lines.append(f"## [ج {r.get('juz', 1)} / ص {r.get('page', 1)}]")
                lines.append(str(r.get("text", "")))
                lines.append("")
            md_name = f"book_{_safe_book_filename_id(bid)}.md"
            (ctx.output_dir / md_name).write_text("\n".join(lines), encoding="utf-8")
            markdown_files.append(md_name)

    # 4. index_manifest.json
    book_counts = {bid: len(rows) for bid, rows in by_book.items()}
    manifest = {
        "source": "merge_corpora",
        "source_files": source_files,
        "books_exported": list(by_book.keys()),
        "book_page_counts": book_counts,
        "total_records": len(records),
        "duplicates_removed": duplicates_removed,
        "formats": formats,
        "parquet_generated": parquet_written,
        "markdown_files": markdown_files,
        "preserve_citations": preserve_citations,
    }
    (ctx.output_dir / "index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. SUMMARY_FOR_GEMINI.md
    book_list_preview = ", ".join(list(by_book.keys())[:20])
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Merge Corpora Summary\n\n"
        f"- Source files merged: `{len(source_files)}`\n"
        f"- Books merged: `{len(by_book)}` ({book_list_preview})\n"
        f"- Total unique pages/records: `{len(records)}`\n"
        f"- Duplicates removed: `{duplicates_removed}`\n"
        f"- Parquet generated: `{parquet_written}`\n"
        f"- Citations preserved (`[ج X / ص Y]`): `{preserve_citations}`\n",
        encoding="utf-8",
    )

    ctx.report_progress(
        90,
        f"Penggabungan korpus selesai ({len(records)} halaman, {len(by_book)} kitab).",
    )
    return None
