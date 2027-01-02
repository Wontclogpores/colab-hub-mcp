"""Wave 1 Recipe: Bulk Arabic Turats exporter via Shamela MCP, Turath.io Portal MCP, or Drive dump."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from corpus_utils import (
        clean_book_id,
        count_arabic_words,
        lookup_classical_book_metadata,
        mark_frontmatter_pages,
        normalize_corpus_record,
        normalize_nfc,
        safe_book_filename_id,
    )
except ImportError:
    from runner.corpus_utils import (
        clean_book_id,
        count_arabic_words,
        lookup_classical_book_metadata,
        mark_frontmatter_pages,
        normalize_corpus_record,
        normalize_nfc,
        safe_book_filename_id,
    )

RECIPE_META = {
    "name": "shamela_bulk_export",
    "zone": "turats",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

DEFAULT_CONCURRENCY = 1
DEFAULT_DELAY_MIN_SEC = 1.0
DEFAULT_DELAY_MAX_SEC = 1.5
TURATH_DELAY_MIN_SEC = 0.2
TURATH_DELAY_MAX_SEC = 0.5
DEFAULT_TURATH_CONTEXT_WINDOW = 5
DEFAULT_MAX_PAGES = 300
DEFAULT_CHECKPOINT_INTERVAL_PAGES = 50
DEFAULT_SOFT_SLICE_MINUTES = 45.0
DEFAULT_MIN_ARABIC_WORDS = 5
PROBE_TIMEOUT_SEC = 3.0
TURATH_PROBE_TIMEOUT_SEC = 10.0


def _mcp_call(
    url: str,
    tool_name: str,
    arguments: Dict[str, Any],
    token: Optional[str] = None,
    timeout: float = 15.0,
    provider_label: str = "Shamela MCP",
) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "colab-hub-mcp/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, method="POST", data=payload, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            if "<html" in raw.lower() and "cloudflare" in raw.lower():
                raise RuntimeError(
                    f"Server {provider_label} mengembalikan challenge Cloudflare/anti-bot. "
                    "Gunakan source='turath_mcp' atau source='drive_dump' (Drive:/Colab-Hub/corpora/) tanpa bypass."
                )
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Server {provider_label} mengembalikan respons non-JSON (kemungkinan halaman blokir/HTML): {raw[:160]}"
                ) from exc
            if isinstance(parsed, dict) and parsed.get("error"):
                err_msg = (
                    parsed["error"].get("message", str(parsed["error"]))
                    if isinstance(parsed["error"], dict)
                    else str(parsed["error"])
                )
                raise RuntimeError(f"{provider_label} JSON-RPC error: {err_msg}")
            if isinstance(parsed, dict) and isinstance(parsed.get("result"), dict) and parsed["result"].get("isError"):
                raise RuntimeError(f"{provider_label} tool error: {parsed['result']}")
            return parsed
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(
                f"Server {provider_label} menolak akses (HTTP {e.code} — blokir IP/autentikasi). "
                "Fail-fast: gunakan source='turath_mcp' atau source='drive_dump' di Drive:/Colab-Hub/corpora/."
            ) from e
        raise


def _record_dedup_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    bid = str(rec.get("book_id", ""))
    pid = rec.get("page_id")
    if pid is not None:
        try:
            return (bid, "pid", int(pid))
        except (TypeError, ValueError):
            pass
    return (
        bid,
        "jp",
        str(rec.get("juz", 1)),
        str(rec.get("page", 1)),
        str(rec.get("text", "")),
    )


def _deduplicate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[Tuple[Any, ...]] = set()
    out: List[Dict[str, Any]] = []
    for rec in records:
        key = _record_dedup_key(rec)
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def _read_partial_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                rows.append(parsed)
        except json.JSONDecodeError:
            continue
    return _deduplicate_records(rows)


def _append_partial_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def _upload_partial_file(ctx: Any, partial_path: Path) -> None:
    if not partial_path.exists():
        return
    dio = getattr(ctx, "drive_io", None)
    if dio is None or not hasattr(dio, "upload_file_resumable"):
        return
    folder_ids = getattr(dio, "drive_folder_ids", None) or {}
    out_id = folder_ids.get("job_output")
    if not out_id:
        return
    uploaded = dio.upload_file_resumable(
        partial_path,
        parent_id=out_id,
        name=partial_path.name,
        mime_type="application/x-ndjson",
    )
    new_id = str(uploaded.get("id", ""))
    if new_id and hasattr(dio, "list_files") and hasattr(dio, "delete_file"):
        for old in dio.list_files(out_id, name_equals=partial_path.name, page_size=20):
            if str(old.get("id", "")) != new_id:
                dio.delete_file(str(old["id"]))


def _download_partial_files(ctx: Any) -> List[Path]:
    output_dir = Path(ctx.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dio = getattr(ctx, "drive_io", None)
    if dio is not None and hasattr(dio, "list_files") and hasattr(dio, "download_file"):
        folder_ids = getattr(dio, "drive_folder_ids", None) or {}
        out_id = folder_ids.get("job_output")
        if out_id:
            seen_names: set[str] = set()
            for item in dio.list_files(out_id, page_size=200):
                name = str(item.get("name", ""))
                if not (name.startswith("partial_") and name.endswith(".jsonl")):
                    continue
                if name in seen_names:
                    continue
                seen_names.add(name)
                safe_name = Path(name).name
                dio.download_file(str(item["id"]), output_dir / safe_name)
    return sorted(output_dir.glob("partial_*.jsonl"))


def _load_and_merge_partials(
    output_dir: Path,
    preferred_book_order: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    by_book: Dict[str, List[Dict[str, Any]]] = {}
    for p in sorted(output_dir.glob("partial_*.jsonl")):
        for rec in _read_partial_jsonl(p):
            bid = str(rec.get("book_id", p.stem.replace("partial_", "", 1)))
            by_book.setdefault(bid, []).append(rec)

    ordered_books: List[str] = []
    if preferred_book_order:
        for b in preferred_book_order:
            if b in by_book and b not in ordered_books:
                ordered_books.append(b)
    for b in sorted(by_book.keys()):
        if b not in ordered_books:
            ordered_books.append(b)

    merged: List[Dict[str, Any]] = []
    for bid in ordered_books:
        rows = _deduplicate_records(by_book[bid])
        if rows and all(isinstance(r.get("page_id"), int) for r in rows):
            rows.sort(key=lambda r: int(r["page_id"]))
        merged.extend(rows)
    return _deduplicate_records(merged)


def _write_parquet(records: List[Dict[str, Any]], parquet_path: Path) -> bool:
    if not records:
        return False
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pa.Table.from_pylist(records)
        pq.write_table(table, str(parquet_path))
        return True
    except ImportError:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        pd.DataFrame(records).to_parquet(str(parquet_path), index=False)
        return True
    except Exception:
        return False


def _resolve_soft_slice_sec(params: Dict[str, Any]) -> Optional[float]:
    raw = params.get("soft_slice_minutes")
    if raw is None:
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    if raw is False:
        return None
    try:
        mins = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    if mins <= 0:
        return None
    return mins * 60.0


def _resolve_checkpoint_interval(params: Dict[str, Any]) -> int:
    raw = params.get("checkpoint_interval_pages")
    if raw is None:
        return DEFAULT_CHECKPOINT_INTERVAL_PAGES
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_CHECKPOINT_INTERVAL_PAGES
    return max(1, val)


def _extract_from_drive_dump(input_dir: Path, completed_books: set) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                bid = str(row.get("book_id", path.stem))
                if bid in completed_books:
                    continue
                records.append(
                    normalize_corpus_record(
                        {
                            "book_id": bid,
                            "page_id": row.get("page_id"),
                            "title": row.get("book_title") or row.get("title") or bid,
                            "book_title": row.get("book_title") or row.get("title") or bid,
                            "author": row.get("author", ""),
                            "death_ah": row.get("death_ah"),
                            "century_h": row.get("century_h"),
                            "chapter": row.get("chapter", ""),
                            "juz": row.get("juz", row.get("volume", 1)),
                            "page": row.get("page", 1),
                            "text": row.get("text", ""),
                            "source_file": row.get("source_file") or path.name,
                            "source_type": row.get("source_type") or "shamela",
                            "is_frontmatter": row.get("is_frontmatter", False),
                        },
                        default_source_type="shamela",
                        default_source_file=path.name,
                    )
                )
        elif suffix in (".sqlite", ".db"):
            conn = sqlite3.connect(str(path))
            try:
                cur = conn.cursor()
                tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                book_meta: Dict[str, Dict[str, Any]] = {}
                if "books" in tables:
                    cols = [r[1] for r in cur.execute("PRAGMA table_info(books)").fetchall()]
                    id_col = next((c for c in ("book_id", "id", "bkid") if c in cols), None)
                    if id_col:
                        title_col = next((c for c in ("book_title", "title", "bk", "name") if c in cols), None)
                        author_col = next((c for c in ("author", "auth", "author_name") if c in cols), None)
                        death_col = next((c for c in ("death_ah", "death_year", "ad", "wafat") if c in cols), None)
                        cent_col = next((c for c in ("century_h", "century") if c in cols), None)
                        sel = [id_col] + [c for c in (title_col, author_col, death_col, cent_col) if c]
                        for brow in cur.execute(f"SELECT {', '.join(sel)} FROM books"):
                            bdict = dict(zip(sel, brow))
                            bm_id = str(bdict[id_col])
                            book_meta[bm_id] = {
                                "title": str(bdict.get(title_col) or bm_id) if title_col else bm_id,
                                "author": str(bdict.get(author_col) or "") if author_col else "",
                                "death_ah": bdict.get(death_col) if death_col else None,
                                "century_h": bdict.get(cent_col) if cent_col else None,
                            }
                if "pages" in tables:
                    for row in cur.execute("SELECT book_id, juz, page, text FROM pages LIMIT 50000"):
                        bid = str(row[0])
                        if bid in completed_books:
                            continue
                        bm = book_meta.get(bid, {})
                        btitle = bm.get("title") or bid
                        records.append(
                            normalize_corpus_record(
                                {
                                    "book_id": bid,
                                    "title": btitle,
                                    "book_title": btitle,
                                    "author": bm.get("author", ""),
                                    "death_ah": bm.get("death_ah"),
                                    "century_h": bm.get("century_h"),
                                    "juz": row[1],
                                    "page": row[2],
                                    "text": row[3] or "",
                                    "source_file": path.name,
                                    "source_type": "shamela",
                                },
                                default_source_type="shamela",
                                default_source_file=path.name,
                            )
                        )
            finally:
                conn.close()
        elif suffix in (".txt", ".md", ".markdown"):
            bid = path.stem if suffix else path.name
            if bid in completed_books:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            src_type = "markdown_ocr" if suffix in (".md", ".markdown") else "text"
            records.append(
                normalize_corpus_record(
                    {
                        "book_id": bid,
                        "title": bid,
                        "author": "",
                        "juz": 1,
                        "page": 1,
                        "text": text,
                        "source_file": path.name,
                        "source_type": src_type,
                    },
                    default_source_type=src_type,
                    default_source_file=path.name,
                )
            )
    return records


_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _parse_shamela_open_result(
    resp: Dict[str, Any], bid: str, fallback_page_id: int
) -> Tuple[str, str, int, int, Optional[int]]:
    """Parse Shamela MCP shamela_open response into (text, title, juz, page_num, next_page_id)."""
    res = resp.get("result") or {}
    payload: Optional[Dict[str, Any]] = None
    if isinstance(res.get("structuredContent"), dict):
        payload = res["structuredContent"]
    else:
        content_items = res.get("content") or []
        raw_text = "\n".join(
            c.get("text", "") for c in content_items if isinstance(c, dict)
        ).strip()
        if raw_text:
            try:
                maybe = json.loads(raw_text)
                if isinstance(maybe, dict) and "text" in maybe:
                    payload = maybe
            except Exception:
                return raw_text, f"Book {bid}", 1, fallback_page_id, fallback_page_id + 1

    if not payload:
        return "", f"Book {bid}", 1, fallback_page_id, None

    page_text = normalize_nfc(payload.get("text") or "").strip()
    title = f"Book {bid}"
    juz = 1
    page_num = fallback_page_id

    cit_md = normalize_nfc((payload.get("citation") or {}).get("markdown") or "")
    # Example: [الكتاب لسيبويه (١/ ٣)](https://shamela.ws/book/23018/1)
    m_cit = re.match(r"\[(.+?)\s*\(([^)]+)\)\]", cit_md)
    if m_cit:
        title = normalize_nfc(m_cit.group(1)).strip() or title
        ref_nums = m_cit.group(2).translate(_ARABIC_DIGITS)
        if "/" in ref_nums:
            parts = [p.strip() for p in ref_nums.split("/", 1)]
            if parts[0].isdigit():
                juz = int(parts[0])
            if parts[1].isdigit():
                page_num = int(parts[1])
        elif ref_nums.strip().isdigit():
            page_num = int(ref_nums.strip())

    nav = payload.get("navigation") or {}
    raw_next = nav.get("next_page_id")
    next_page_id = int(raw_next) if isinstance(raw_next, int) and raw_next > 0 else None
    return page_text, title, juz, page_num, next_page_id


def _extract_shamela_page_metadata(
    resp: Dict[str, Any],
    bid: str,
    title: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract author/death_ah/century_h/chapter from Shamela response with classical fallback."""
    res = resp.get("result") or {}
    payload = res.get("structuredContent") if isinstance(res.get("structuredContent"), dict) else {}
    book_obj = payload.get("book") if isinstance(payload.get("book"), dict) else {}
    meta_obj = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    cit_obj = payload.get("citation") if isinstance(payload.get("citation"), dict) else {}

    author = ""
    death_ah: Optional[int] = None
    century_h: Optional[int] = None
    chapter = ""

    for src in (payload, book_obj, meta_obj, cit_obj):
        if not author:
            raw_auth = src.get("author") or src.get("author_name")
            if isinstance(raw_auth, dict):
                raw_auth = raw_auth.get("name") or raw_auth.get("text")
            if raw_auth:
                author = normalize_nfc(raw_auth).strip()
        if death_ah is None:
            for k in ("death_ah", "death_year_h", "death_year", "author_death_ah", "wafat"):
                v = src.get(k)
                if v is not None and str(v).strip().isdigit():
                    y = int(str(v).strip())
                    if 1 <= y <= 1600:
                        death_ah = y
                        break
        if century_h is None:
            for k in ("century_h", "author_century_h", "century"):
                v = src.get(k)
                if v is not None and str(v).strip().isdigit():
                    c = int(str(v).strip())
                    if 1 <= c <= 20:
                        century_h = c
                        break
        if not chapter:
            raw_ch = src.get("chapter") or src.get("section") or src.get("heading")
            if raw_ch:
                chapter = normalize_nfc(raw_ch).strip()

    if isinstance(overrides, dict):
        ov = overrides.get(str(bid))
        if isinstance(ov, dict):
            if not author and ov.get("author"):
                author = normalize_nfc(ov["author"]).strip()
            if death_ah is None and ov.get("death_ah") is not None:
                try:
                    death_ah = int(ov["death_ah"])
                except (TypeError, ValueError):
                    pass
            if century_h is None and ov.get("century_h") is not None:
                try:
                    century_h = int(ov["century_h"])
                except (TypeError, ValueError):
                    pass

    if not author or death_ah is None or century_h is None:
        fb = lookup_classical_book_metadata(book_id=bid, title=title, author=author)
        if not author and fb.get("author"):
            author = normalize_nfc(fb["author"]).strip()
        if death_ah is None and fb.get("death_ah") is not None:
            death_ah = int(fb["death_ah"])
        if century_h is None and fb.get("century_h") is not None:
            century_h = int(fb["century_h"])

    if century_h is None and death_ah is not None and 1 <= death_ah <= 1600:
        century_h = ((death_ah - 1) // 100) + 1

    return {
        "author": author,
        "death_ah": death_ah,
        "century_h": century_h,
        "chapter": chapter,
    }


def _extract_from_shamela_mcp(
    ctx: Any,
    completed_books: set,
    resume_book: Optional[str] = None,
    resume_last_page_id: Optional[int] = None,
    start_mono: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    mcp_url = ctx.tokens.get("shamela_mcp_url")
    mcp_token = ctx.tokens.get("shamela_mcp_token")
    if not mcp_url:
        raise RuntimeError(
            "SHAMELA_MCP_URL belum dikonfigurasi di Cloudflare Worker secrets. "
            "Atau gunakan source='turath_mcp' / source='drive_dump'."
        )

    raw_book_ids = list(ctx.params.get("book_ids") or [])
    max_pages = max(1, int(ctx.params.get("max_pages") or DEFAULT_MAX_PAGES))
    if not raw_book_ids:
        raise ValueError("source='shamela_mcp' memerlukan daftar book_ids.")

    book_ids: List[int] = []
    for raw_b in raw_book_ids:
        try:
            book_ids.append(int(str(raw_b).strip()))
        except ValueError as exc:
            raise ValueError(f"book_id Shamela harus berupa integer, diterima: '{raw_b}'") from exc

    start_page = max(1, int(ctx.params.get("start_page") or 1))
    explicit_per_book = ctx.params.get("max_pages_per_book")
    per_book_cap = (
        max(1, int(explicit_per_book))
        if explicit_per_book is not None
        else max(1, max_pages // len(book_ids))
    )
    checkpoint_interval = _resolve_checkpoint_interval(ctx.params)
    soft_slice_sec = _resolve_soft_slice_sec(ctx.params)
    raw_min_words = ctx.params.get("min_arabic_words")
    min_arabic_words = max(0, int(raw_min_words)) if raw_min_words is not None else DEFAULT_MIN_ARABIC_WORDS
    books_meta_overrides = ctx.params.get("books_metadata") if isinstance(ctx.params.get("books_metadata"), dict) else None
    slice_start = start_mono if start_mono is not None else time.monotonic()

    book_id_strs = [str(b) for b in book_ids]
    output_dir = Path(ctx.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load existing partial files (restored from Drive on resume) to count prior progress accurately
    existing_by_book: Dict[str, List[Dict[str, Any]]] = {}
    for bid in book_id_strs:
        p = output_dir / f"partial_{bid}.jsonl"
        if p.exists():
            existing_by_book[bid] = _read_partial_jsonl(p)

    pages_fetched = sum(len(rows) for rows in existing_by_book.values())

    # Identify first uncompleted book for the 3-second fail-fast probe
    probe_target: Optional[Tuple[int, int]] = None
    for bid_int in book_ids:
        bid_s = str(bid_int)
        if bid_s in completed_books:
            continue
        first_pid = (
            resume_last_page_id + 1
            if resume_book == bid_s and resume_last_page_id is not None
            else start_page
        )
        probe_target = (bid_int, first_pid)
        break

    if probe_target is None:
        return _load_and_merge_partials(output_dir, preferred_book_order=book_id_strs), None

    # 3-second fail-fast probe on the first active book using live Shamela MCP integer schema
    probe_resp: Optional[Dict[str, Any]] = _mcp_call(
        mcp_url,
        "shamela_open",
        {"book_id": probe_target[0], "page_id": probe_target[1]},
        token=mcp_token,
        timeout=PROBE_TIMEOUT_SEC,
    )

    for idx, bid_int in enumerate(book_ids):
        bid = str(bid_int)
        if bid in completed_books:
            continue
        if pages_fetched >= max_pages:
            break

        partial_path = output_dir / f"partial_{bid}.jsonl"
        existing_rows = existing_by_book.get(bid, [])
        seen_keys = {_record_dedup_key(r) for r in existing_rows}
        book_pages_fetched = len(seen_keys)

        if resume_book == bid and resume_last_page_id is not None:
            next_pid: Optional[int] = resume_last_page_id + 1
            last_page_id: Optional[int] = resume_last_page_id
        else:
            next_pid = start_page
            last_page_id = None

        pending_buffer: List[Dict[str, Any]] = []
        pages_since_cp = 0

        def _flush_checkpoint(cur_book: Optional[str], cur_last_pid: Optional[int]) -> Dict[str, Any]:
            if pending_buffer:
                _append_partial_jsonl(partial_path, pending_buffer)
                pending_buffer.clear()
            if partial_path.exists():
                _upload_partial_file(ctx, partial_path)
            cp_state: Dict[str, Any] = {
                "completed_books": sorted(completed_books),
                "current_book": cur_book,
                "last_page_id": cur_last_pid,
                "pages_fetched": pages_fetched,
            }
            ctx.save_checkpoint(cp_state)
            return cp_state

        while next_pid is not None and book_pages_fetched < per_book_cap and pages_fetched < max_pages:
            if (
                probe_resp is not None
                and bid_int == probe_target[0]
                and next_pid == probe_target[1]
            ):
                resp = probe_resp
                probe_resp = None
            else:
                backoff = 2.0
                resp = None
                for _attempt in range(4):
                    try:
                        resp = _mcp_call(
                            mcp_url,
                            "shamela_open",
                            {"book_id": bid_int, "page_id": next_pid},
                            token=mcp_token,
                            timeout=15.0,
                        )
                        break
                    except urllib.error.HTTPError as e:
                        if e.code == 429 or e.code >= 500:
                            time.sleep(backoff)
                            backoff *= 2
                            continue
                        raise
            if not resp:
                break

            fetched_pid = next_pid
            page_text, title, juz, page_num, nxt = _parse_shamela_open_result(resp, bid, fetched_pid)
            if not page_text and nxt is None:
                break

            if page_text and (min_arabic_words <= 0 or count_arabic_words(page_text) >= min_arabic_words):
                meta_info = _extract_shamela_page_metadata(resp, bid, title, overrides=books_meta_overrides)
                rec = normalize_corpus_record(
                    {
                        "book_id": bid,
                        "title": title,
                        "book_title": title,
                        "author": meta_info["author"],
                        "death_ah": meta_info["death_ah"],
                        "century_h": meta_info["century_h"],
                        "chapter": meta_info["chapter"],
                        "juz": juz,
                        "page": page_num,
                        "page_id": fetched_pid,
                        "text": page_text,
                        "source_file": f"shamela:{bid}",
                        "source_type": "shamela",
                        "is_frontmatter": False,
                    },
                    default_source_type="shamela",
                    default_source_file=f"shamela:{bid}",
                )
                key = _record_dedup_key(rec)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pending_buffer.append(rec)
                    book_pages_fetched += 1
                    pages_fetched += 1
                    pages_since_cp += 1

            last_page_id = fetched_pid
            next_pid = nxt

            if pages_since_cp >= checkpoint_interval:
                _flush_checkpoint(bid, last_page_id)
                pages_since_cp = 0
                pct = min(
                    89,
                    max(
                        10,
                        int(((idx + (book_pages_fetched / max(1, per_book_cap))) / max(1, len(book_ids))) * 85),
                    ),
                )
                ctx.report_progress(
                    pct,
                    f"Checkpoint kitab {bid} (last_page_id={last_page_id}, {book_pages_fetched} hal., total {pages_fetched})",
                )

            has_more_in_book = (
                next_pid is not None and book_pages_fetched < per_book_cap and pages_fetched < max_pages
            )
            has_more_books = (
                any(str(b) not in completed_books for b in book_ids[idx + 1 :]) and pages_fetched < max_pages
            )
            if soft_slice_sec is not None and (time.monotonic() - slice_start) >= soft_slice_sec:
                if has_more_in_book or has_more_books:
                    if not has_more_in_book:
                        completed_books.add(bid)
                        cp_state = _flush_checkpoint(None, None)
                    else:
                        cp_state = _flush_checkpoint(bid, last_page_id)
                    pct = min(
                        89,
                        max(
                            10,
                            int(
                                (
                                    (len(completed_books) + (0 if not has_more_in_book else book_pages_fetched / max(1, per_book_cap)))
                                    / max(1, len(book_ids))
                                )
                                * 85
                            ),
                        ),
                    )
                    yield_msg = (
                        f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai — checkpoint disimpan "
                        f"({len(completed_books)}/{len(book_ids)} kitab, current_book={cp_state['current_book'] or '-'}, "
                        f"last_page_id={cp_state['last_page_id']}). Menjadwalkan lanjutan..."
                    )
                    return [], {
                        "checkpoint_yield": True,
                        "progress_pct": pct,
                        "message": yield_msg,
                        "checkpoint": cp_state,
                    }

            # Polite concurrency=1 jittered 1.0–1.5s delay
            if (
                DEFAULT_DELAY_MAX_SEC > 0
                and next_pid is not None
                and book_pages_fetched < per_book_cap
                and pages_fetched < max_pages
            ):
                time.sleep(random.uniform(DEFAULT_DELAY_MIN_SEC, DEFAULT_DELAY_MAX_SEC))

        completed_books.add(bid)
        cp_state = _flush_checkpoint(None, None)
        pct = min(90, int(((idx + 1) / max(1, len(book_ids))) * 85))
        ctx.report_progress(pct, f"Selesai tarik kitab {bid} ({book_pages_fetched} halaman, total {pages_fetched})")

        has_more_books = (
            any(str(b) not in completed_books for b in book_ids[idx + 1 :]) and pages_fetched < max_pages
        )
        if soft_slice_sec is not None and has_more_books and (time.monotonic() - slice_start) >= soft_slice_sec:
            yield_msg = (
                f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai setelah kitab {bid} — "
                f"checkpoint disimpan ({len(completed_books)}/{len(book_ids)} kitab). Menjadwalkan lanjutan..."
            )
            return [], {
                "checkpoint_yield": True,
                "progress_pct": pct,
                "message": yield_msg,
                "checkpoint": cp_state,
            }

    return _load_and_merge_partials(output_dir, preferred_book_order=book_id_strs), None


_BIDI_CTRL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_TURATH_AZ_PAGE_HEADER_RE = re.compile(
    r"(?m)^####\s+\[([^\]]+)\]\(https?://turath\.io/book/\d+\?page=(\d+)\)(?:\s*\*\((konteks|halaman target)\)\*)?\s*$"
)
_TURATH_AZ_META_LINE_RE = re.compile(
    r"^\s*-\s+`printed:\s*([^|`]+?)\s*\|\s*internal_page:\s*(\d+)[^`]*`\s*(?:\n|$)"
)
_TURATH_PAGE_HEADER_RE = re.compile(
    r"(?m)^####\s+Halaman\s+(\d+)(?:\s*[—–-]\s*([^\n*]+?))?\s*\*\((konteks|halaman target)\)\*\s*$"
)
_TURATH_EMPTY_PAGE_MARKERS = (
    "_(Halaman kosong atau tidak memiliki teks OCR)_",
    "(Halaman kosong atau tidak memiliki teks OCR)",
    "_(Halaman kosong)_",
)


def _extract_mcp_text_content(resp: Dict[str, Any]) -> str:
    res = resp.get("result") or {}
    content_items = res.get("content") or []
    return "\n".join(
        str(c.get("text", "")) for c in content_items if isinstance(c, dict) and c.get("text")
    ).strip()


def _parse_turath_get_book_result(
    resp: Dict[str, Any],
    bid: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse turath_portal_get_book Markdown response into structured metadata."""
    raw_text = normalize_nfc(_extract_mcp_text_content(resp))
    title = f"Book {bid}"
    author = ""
    collection = "turath"
    total_pages: Optional[int] = None
    death_ah: Optional[int] = None
    century_h: Optional[int] = None

    m_title = re.search(r"(?m)^###\s+\[([^\]]+)\]\(https?://turath\.io/book/", raw_text)
    if m_title:
        title = normalize_nfc(m_title.group(1)).strip() or title

    m_col = re.search(r"(?m)^-\s+\*\*Koleksi\*\*:.*?\(`([^`]+)`\)", raw_text)
    if m_col:
        collection = m_col.group(1).strip()

    m_auth = re.search(
        r"(?m)^-\s+\*\*Penulis\*\*:\s*(?:\[([^\]]+)\]\([^)]+\)|([^\n(]+))",
        raw_text,
    )
    if m_auth:
        author = normalize_nfc((m_auth.group(1) or m_auth.group(2) or "")).strip()

    m_pages = re.search(r"(?m)^-\s+\*\*Jumlah Halaman\*\*:\s*([٠-٩\d]+)", raw_text)
    if m_pages:
        p_str = m_pages.group(1).translate(_ARABIC_DIGITS)
        if p_str.isdigit() and int(p_str) > 0:
            total_pages = int(p_str)

    # Try extracting author death year (Hijri) from bibliographic info if present
    m_death = re.search(
        r"(?:المتوفى|توفي|\bت\s*[:：])\s*([٠-٩\d]{2,4})\s*(?:هـ|ه\b)",
        raw_text,
    )
    if m_death:
        y_str = m_death.group(1).translate(_ARABIC_DIGITS)
        if y_str.isdigit():
            y_val = int(y_str)
            if 1 <= y_val <= 1600:
                death_ah = y_val

    if isinstance(overrides, dict):
        ov = overrides.get(str(bid))
        if isinstance(ov, dict):
            if ov.get("author"):
                author = normalize_nfc(ov["author"]).strip()
            if ov.get("death_ah") is not None:
                try:
                    death_ah = int(ov["death_ah"])
                except (TypeError, ValueError):
                    pass
            if ov.get("century_h") is not None:
                try:
                    century_h = int(ov["century_h"])
                except (TypeError, ValueError):
                    pass

    if not author or death_ah is None or century_h is None:
        fb = lookup_classical_book_metadata(book_id=bid, title=title, author=author)
        if not author and fb.get("author"):
            author = normalize_nfc(fb["author"]).strip()
        if death_ah is None and fb.get("death_ah") is not None:
            death_ah = int(fb["death_ah"])
        if century_h is None and fb.get("century_h") is not None:
            century_h = int(fb["century_h"])

    if century_h is None and death_ah is not None and 1 <= death_ah <= 1600:
        century_h = ((death_ah - 1) // 100) + 1

    return {
        "title": title,
        "author": author,
        "collection": collection,
        "total_pages": total_pages,
        "death_ah": death_ah,
        "century_h": century_h,
    }


def _parse_turath_page_ref(ref_label: str, fallback_page: int) -> Tuple[int, int]:
    """Parse Turath page citation label (e.g. 'ج 2 ص 64', '٢ ‏/ ٦٥', '٥', 'ص٥') into (juz, page)."""
    cleaned = _BIDI_CTRL_RE.sub("", normalize_nfc(ref_label or "")).translate(_ARABIC_DIGITS).strip()
    if not cleaned or cleaned.lower() == "auto-pg":
        return 1, fallback_page
    m_jp = re.search(r"ج\s*(\d+)\s*[/،,]?\s*ص\s*(\d+)", cleaned)
    if m_jp:
        return max(1, int(m_jp.group(1))), max(1, int(m_jp.group(2)))
    if "/" in cleaned:
        left, right = cleaned.split("/", 1)
        m_l = re.search(r"\d+", left)
        m_r = re.search(r"\d+", right)
        juz = int(m_l.group(0)) if m_l else 1
        page = int(m_r.group(0)) if m_r else fallback_page
        return max(1, juz), max(1, page)
    m_num = re.search(r"\d+", cleaned)
    if m_num:
        return 1, max(1, int(m_num.group(0)))
    return 1, fallback_page


def _parse_turath_get_page_result(
    resp: Dict[str, Any],
) -> Tuple[List[Tuple[int, int, int, str, str]], Optional[int], bool]:
    """Parse turath_az_get_page / turath_portal_get_page response into (pages, total_pages, has_more)."""
    raw_text = normalize_nfc(_extract_mcp_text_content(resp))
    if not raw_text:
        return [], None, False

    total_pages: Optional[int] = None
    top_chapter = ""
    has_more = bool(re.search(r"(?m)^-\s+\*\*has_more\*\*:\s*`true`", raw_text))

    # Rust turath_az_get_page header: - **Halaman tercakup**: 1–3 (dari 64) | **Bab**: المقدمة
    m_az_hdr = re.search(
        r"(?m)^-\s+\*\*Halaman tercakup\*\*:[^\n]*?\(dari\s+([٠-٩\d]+)\)(?:\s*\|\s*\*\*Bab\*\*:\s*(.+?))?\s*$",
        raw_text,
    )
    if m_az_hdr:
        tp_str = m_az_hdr.group(1).translate(_ARABIC_DIGITS)
        if tp_str.isdigit() and int(tp_str) > 0:
            total_pages = int(tp_str)
        if m_az_hdr.group(2):
            top_chapter = normalize_nfc(m_az_hdr.group(2)).strip()
    else:
        # Legacy turath_portal_get_page header: - **Halaman**: 2 / 64 | Bab: المقدمة
        m_hdr = re.search(
            r"(?m)^-\s+\*\*Halaman\*\*:\s*[٠-٩\d]+\s*/\s*([٠-٩\d]+)(?:\s*\|\s*(?:\*\*)?Bab(?:\*\*)?:\s*(.+?))?\s*$",
            raw_text,
        )
        if m_hdr:
            tp_str = m_hdr.group(1).translate(_ARABIC_DIGITS)
            if tp_str.isdigit() and int(tp_str) > 0:
                total_pages = int(tp_str)
            if m_hdr.group(2):
                top_chapter = normalize_nfc(m_hdr.group(2)).strip()

    pages: List[Tuple[int, int, int, str, str]] = []

    az_matches = list(_TURATH_AZ_PAGE_HEADER_RE.finditer(raw_text))
    if az_matches:
        for i, m in enumerate(az_matches):
            title_with_ref = m.group(1)
            internal_pid = int(m.group(2))
            kind = m.group(3) or "halaman target"
            start_idx = m.end()
            end_idx = az_matches[i + 1].start() if i + 1 < len(az_matches) else len(raw_text)
            body = raw_text[start_idx:end_idx].lstrip("\r\n")

            ref_label = ""
            m_meta = _TURATH_AZ_META_LINE_RE.match(body)
            if m_meta:
                ref_label = m_meta.group(1).strip()
                body = body[m_meta.end() :]
            else:
                m_paren = re.search(r"\(([^)]+)\)\s*$", title_with_ref)
                if m_paren:
                    ref_label = m_paren.group(1).strip()

            body = re.sub(r"\n+---\s*$", "", body.strip()).strip()
            if body in _TURATH_EMPTY_PAGE_MARKERS:
                body = ""
            juz, page_num = _parse_turath_page_ref(ref_label, internal_pid)
            chapter = top_chapter if kind == "halaman target" else ""
            pages.append((internal_pid, juz, page_num, body, chapter))
        return pages, total_pages, has_more

    matches = list(_TURATH_PAGE_HEADER_RE.finditer(raw_text))
    for i, m in enumerate(matches):
        internal_pid = int(m.group(1))
        ref_label = (m.group(2) or "").strip()
        kind = m.group(3)
        start_idx = m.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        body = raw_text[start_idx:end_idx].strip()
        body = re.sub(r"\n+---\s*$", "", body).strip()
        if body in _TURATH_EMPTY_PAGE_MARKERS:
            body = ""
        juz, page_num = _parse_turath_page_ref(ref_label, internal_pid)
        chapter = top_chapter if kind == "halaman target" else ""
        pages.append((internal_pid, juz, page_num, body, chapter))

    return pages, total_pages, has_more


def _extract_from_turath_mcp(
    ctx: Any,
    completed_books: set,
    resume_book: Optional[str] = None,
    resume_last_page_id: Optional[int] = None,
    start_mono: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    mcp_url = ctx.tokens.get("turath_mcp_url")
    mcp_token = ctx.tokens.get("turath_mcp_token")
    if not mcp_url:
        raise RuntimeError(
            "TURATH_MCP_URL belum dikonfigurasi di Cloudflare Worker secrets. "
            "Set via `wrangler secret put TURATH_MCP_URL` atau gunakan source='shamela_mcp' / source='drive_dump'."
        )

    raw_book_ids = list(ctx.params.get("book_ids") or [])
    max_pages = max(1, int(ctx.params.get("max_pages") or DEFAULT_MAX_PAGES))
    if not raw_book_ids:
        raise ValueError("source='turath_mcp' memerlukan daftar book_ids.")

    book_ids: List[int] = []
    for raw_b in raw_book_ids:
        try:
            b_int = int(str(raw_b).strip())
            if b_int <= 0:
                raise ValueError("must be positive")
            book_ids.append(b_int)
        except ValueError as exc:
            raise ValueError(f"book_id Turath harus berupa integer positif, diterima: '{raw_b}'") from exc

    start_page = max(1, int(ctx.params.get("start_page") or 1))
    explicit_per_book = ctx.params.get("max_pages_per_book")
    per_book_cap = (
        max(1, int(explicit_per_book))
        if explicit_per_book is not None
        else max(1, max_pages // len(book_ids))
    )
    raw_ctx_win = ctx.params.get("turath_context_window")
    try:
        context_window = (
            min(5, max(0, int(raw_ctx_win)))
            if raw_ctx_win is not None
            else DEFAULT_TURATH_CONTEXT_WINDOW
        )
    except (TypeError, ValueError):
        context_window = DEFAULT_TURATH_CONTEXT_WINDOW

    checkpoint_interval = _resolve_checkpoint_interval(ctx.params)
    soft_slice_sec = _resolve_soft_slice_sec(ctx.params)
    raw_min_words = ctx.params.get("min_arabic_words")
    min_arabic_words = max(0, int(raw_min_words)) if raw_min_words is not None else DEFAULT_MIN_ARABIC_WORDS
    books_meta_overrides = ctx.params.get("books_metadata") if isinstance(ctx.params.get("books_metadata"), dict) else None
    slice_start = start_mono if start_mono is not None else time.monotonic()

    book_id_strs = [str(b) for b in book_ids]
    output_dir = Path(ctx.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_by_book: Dict[str, List[Dict[str, Any]]] = {}
    for bid in book_id_strs:
        p = output_dir / f"partial_{bid}.jsonl"
        if p.exists():
            existing_by_book[bid] = _read_partial_jsonl(p)

    pages_fetched = sum(len(rows) for rows in existing_by_book.values())

    def _call_turath_with_retry(tool_name: str, arguments: Dict[str, Any], timeout: float = 25.0) -> Optional[Dict[str, Any]]:
        backoff = 1.5
        for _attempt in range(4):
            try:
                return _mcp_call(
                    mcp_url,
                    tool_name,
                    arguments,
                    token=mcp_token,
                    timeout=timeout,
                    provider_label="Turath MCP",
                )
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise
        return None

    for idx, bid_int in enumerate(book_ids):
        bid = str(bid_int)
        if bid in completed_books:
            continue
        if pages_fetched >= max_pages:
            break

        # Fetch book metadata + total_pages (doubles as fail-fast probe on first book)
        book_resp = _call_turath_with_retry(
            "turath_az_get_book",
            {"book_id": bid_int, "toc_limit": 0},
            timeout=TURATH_PROBE_TIMEOUT_SEC if idx == 0 else 20.0,
        )
        if not book_resp:
            continue
        book_meta = _parse_turath_get_book_result(book_resp, bid, overrides=books_meta_overrides)
        book_total_pages: Optional[int] = book_meta.get("total_pages")

        partial_path = output_dir / f"partial_{bid}.jsonl"
        existing_rows = existing_by_book.get(bid, [])
        seen_keys = {_record_dedup_key(r) for r in existing_rows}
        book_pages_fetched = len(seen_keys)

        if resume_book == bid and resume_last_page_id is not None:
            cur_page = resume_last_page_id + 1
            last_page_id: Optional[int] = resume_last_page_id
        else:
            cur_page = start_page
            last_page_id = None

        pending_buffer: List[Dict[str, Any]] = []
        pages_since_cp = 0

        def _flush_checkpoint(cur_book: Optional[str], cur_last_pid: Optional[int]) -> Dict[str, Any]:
            if pending_buffer:
                _append_partial_jsonl(partial_path, pending_buffer)
                pending_buffer.clear()
            if partial_path.exists():
                _upload_partial_file(ctx, partial_path)
            cp_state: Dict[str, Any] = {
                "completed_books": sorted(completed_books),
                "current_book": cur_book,
                "last_page_id": cur_last_pid,
                "pages_fetched": pages_fetched,
            }
            ctx.save_checkpoint(cp_state)
            return cp_state

        while (
            book_pages_fetched < per_book_cap
            and pages_fetched < max_pages
            and (book_total_pages is None or cur_page <= book_total_pages)
        ):
            center_page = cur_page + context_window
            if book_total_pages is not None:
                center_page = min(center_page, book_total_pages)
            center_page = max(cur_page, center_page)

            resp = _call_turath_with_retry(
                "turath_az_get_page",
                {"book_id": bid_int, "page": center_page, "context": context_window, "max_chars": 64000},
                timeout=30.0,
            )
            if not resp:
                break

            parsed_pages, discovered_total, has_more = _parse_turath_get_page_result(resp)
            if discovered_total is not None and (book_total_pages is None or discovered_total > 0):
                book_total_pages = discovered_total

            forward_pages = sorted(
                (p for p in parsed_pages if p[0] >= cur_page),
                key=lambda x: x[0],
            )
            # If response hit max_chars truncation across multiple pages, drop the last page
            # so the next batch window re-fetches it completely without truncation.
            if has_more and len(forward_pages) > 1:
                forward_pages = forward_pages[:-1]
            if not forward_pages:
                break

            highest_pid = cur_page - 1
            for pid, juz, page_num, page_text, chapter in forward_pages:
                if book_pages_fetched >= per_book_cap or pages_fetched >= max_pages:
                    break
                highest_pid = pid
                if page_text and (min_arabic_words <= 0 or count_arabic_words(page_text) >= min_arabic_words):
                    rec = normalize_corpus_record(
                        {
                            "book_id": bid,
                            "title": book_meta["title"],
                            "book_title": book_meta["title"],
                            "author": book_meta["author"],
                            "death_ah": book_meta["death_ah"],
                            "century_h": book_meta["century_h"],
                            "chapter": chapter,
                            "juz": juz,
                            "page": page_num,
                            "page_id": pid,
                            "text": page_text,
                            "source_file": f"turath:{bid}",
                            "source_type": "turath",
                            "is_frontmatter": False,
                        },
                        default_source_type="turath",
                        default_source_file=f"turath:{bid}",
                    )
                    key = _record_dedup_key(rec)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        pending_buffer.append(rec)
                        book_pages_fetched += 1
                        pages_fetched += 1
                        pages_since_cp += 1

            if highest_pid < cur_page:
                break
            last_page_id = highest_pid
            cur_page = highest_pid + 1

            if pages_since_cp >= checkpoint_interval:
                _flush_checkpoint(bid, last_page_id)
                pages_since_cp = 0
                pct = min(
                    89,
                    max(
                        10,
                        int(((idx + (book_pages_fetched / max(1, per_book_cap))) / max(1, len(book_ids))) * 85),
                    ),
                )
                ctx.report_progress(
                    pct,
                    f"Checkpoint Turath kitab {bid} (last_page_id={last_page_id}, {book_pages_fetched} hal., total {pages_fetched})",
                )

            has_more_in_book = (
                (book_total_pages is None or cur_page <= book_total_pages)
                and book_pages_fetched < per_book_cap
                and pages_fetched < max_pages
            )
            has_more_books = (
                any(str(b) not in completed_books for b in book_ids[idx + 1 :]) and pages_fetched < max_pages
            )
            if soft_slice_sec is not None and (time.monotonic() - slice_start) >= soft_slice_sec:
                if has_more_in_book or has_more_books:
                    if not has_more_in_book:
                        completed_books.add(bid)
                        cp_state = _flush_checkpoint(None, None)
                    else:
                        cp_state = _flush_checkpoint(bid, last_page_id)
                    pct = min(
                        89,
                        max(
                            10,
                            int(
                                (
                                    (len(completed_books) + (0 if not has_more_in_book else book_pages_fetched / max(1, per_book_cap)))
                                    / max(1, len(book_ids))
                                )
                                * 85
                            ),
                        ),
                    )
                    yield_msg = (
                        f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai — checkpoint Turath disimpan "
                        f"({len(completed_books)}/{len(book_ids)} kitab, current_book={cp_state['current_book'] or '-'}, "
                        f"last_page_id={cp_state['last_page_id']}). Menjadwalkan lanjutan..."
                    )
                    return [], {
                        "checkpoint_yield": True,
                        "progress_pct": pct,
                        "message": yield_msg,
                        "checkpoint": cp_state,
                    }

            if TURATH_DELAY_MAX_SEC > 0 and has_more_in_book:
                time.sleep(random.uniform(TURATH_DELAY_MIN_SEC, TURATH_DELAY_MAX_SEC))

        completed_books.add(bid)
        cp_state = _flush_checkpoint(None, None)
        pct = min(90, int(((idx + 1) / max(1, len(book_ids))) * 85))
        ctx.report_progress(pct, f"Selesai tarik Turath kitab {bid} ({book_pages_fetched} halaman, total {pages_fetched})")

        has_more_books = (
            any(str(b) not in completed_books for b in book_ids[idx + 1 :]) and pages_fetched < max_pages
        )
        if soft_slice_sec is not None and has_more_books and (time.monotonic() - slice_start) >= soft_slice_sec:
            yield_msg = (
                f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai setelah Turath kitab {bid} — "
                f"checkpoint disimpan ({len(completed_books)}/{len(book_ids)} kitab). Menjadwalkan lanjutan..."
            )
            return [], {
                "checkpoint_yield": True,
                "progress_pct": pct,
                "message": yield_msg,
                "checkpoint": cp_state,
            }

    return _load_and_merge_partials(output_dir, preferred_book_order=book_id_strs), None


def _cleanup_transient_checkpoint_artifacts(ctx: Any) -> None:
    """Move local partial_*.jsonl / _checkpoint.json into .tmp/ and remove transient copies on Drive."""
    output_dir = Path(ctx.output_dir)
    transient: List[Path] = sorted(output_dir.glob("partial_*.jsonl"))
    local_cp = output_dir / "_checkpoint.json"
    if local_cp.exists() and local_cp.is_file():
        transient.append(local_cp)
    if transient:
        tmp_dir = output_dir / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for p in transient:
            try:
                dst = tmp_dir / p.name
                if dst.exists():
                    dst.unlink()
                shutil.move(str(p), str(dst))
            except OSError:
                pass

    dio = getattr(ctx, "drive_io", None)
    if dio is not None and hasattr(dio, "list_files") and hasattr(dio, "delete_file"):
        folder_ids = getattr(dio, "drive_folder_ids", None) or {}
        out_id = folder_ids.get("job_output")
        if out_id:
            try:
                for item in dio.list_files(out_id, page_size=200):
                    name = str(item.get("name", ""))
                    if name == "_checkpoint.json" or (name.startswith("partial_") and name.endswith(".jsonl")):
                        try:
                            dio.delete_file(str(item["id"]))
                        except Exception:
                            pass
            except Exception:
                pass


def _collect_written_formats(
    output_dir: Path,
    requested_formats: List[str],
    book_md_files: Dict[str, str],
    parquet_written: bool,
) -> List[str]:
    """Dynamically determine output format tags from artifacts actually written to disk."""
    req = {str(f).strip().lower() for f in requested_formats if str(f).strip()}
    written: List[str] = []

    jsonl_path = output_dir / "corpus.jsonl"
    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        written.append("jsonl")

    parquet_path = output_dir / "corpus.parquet"
    if parquet_written and parquet_path.is_file() and parquet_path.stat().st_size > 0:
        written.append("parquet")

    has_md = any(
        (output_dir / name).is_file() and (output_dir / name).stat().st_size > 0
        for name in book_md_files.values()
    ) or any(p.is_file() and p.stat().st_size > 0 for p in output_dir.glob("book_*.md"))
    if has_md:
        if "markdown" in req or "md" in req or "obsidian" not in req:
            written.append("markdown")
        if "obsidian" in req:
            written.append("obsidian")

    if any(p.is_file() and p.stat().st_size > 0 for p in output_dir.glob("*.epub")):
        written.append("epub")

    return written


def run(ctx: Any) -> Optional[Dict[str, Any]]:
    source = str(ctx.params.get("source") or "shamela_mcp")
    formats = [str(f).strip().lower() for f in (ctx.params.get("formats") or ["jsonl", "markdown"]) if str(f).strip()]
    preserve_citations = bool(ctx.params.get("preserve_citations", True))
    raw_min_words = ctx.params.get("min_arabic_words")
    min_arabic_words = max(0, int(raw_min_words)) if raw_min_words is not None else DEFAULT_MIN_ARABIC_WORDS
    flag_frontmatter = bool(ctx.params.get("flag_frontmatter", True))

    checkpoint = dict(getattr(ctx, "checkpoint", None) or {})
    completed_books = {str(b) for b in (checkpoint.get("completed_books") or [])}
    raw_cur_book = checkpoint.get("current_book")
    resume_book = str(raw_cur_book) if raw_cur_book not in (None, "") else None
    raw_last_pid = checkpoint.get("last_page_id")
    resume_last_page_id = int(raw_last_pid) if raw_last_pid is not None else None
    had_prior_checkpoint = bool(completed_books or resume_book)

    ctx.report_progress(10, f"Memulai ekstraksi korpus Turats (source={source})...")
    if had_prior_checkpoint:
        restored = _download_partial_files(ctx)
        if restored:
            ctx.report_progress(
                12,
                f"Resume checkpoint: {len(restored)} berkas partial_*.jsonl dipulihkan "
                f"(completed={len(completed_books)}, current_book={resume_book or '-'}, last_page_id={resume_last_page_id})",
            )

    if source == "shamela_mcp":
        records, yield_signal = _extract_from_shamela_mcp(
            ctx,
            completed_books,
            resume_book=resume_book,
            resume_last_page_id=resume_last_page_id,
        )
        if yield_signal is not None:
            ctx.report_progress(yield_signal.get("progress_pct"), str(yield_signal.get("message", "")))
            return yield_signal
    elif source == "turath_mcp":
        records, yield_signal = _extract_from_turath_mcp(
            ctx,
            completed_books,
            resume_book=resume_book,
            resume_last_page_id=resume_last_page_id,
        )
        if yield_signal is not None:
            ctx.report_progress(yield_signal.get("progress_pct"), str(yield_signal.get("message", "")))
            return yield_signal
    elif source == "drive_dump":
        has_input_files = any(p.is_file() for p in ctx.input_dir.rglob("*"))
        if not has_input_files:
            raise FileNotFoundError(
                f"Tidak ada file korpus ditemukan di input_dir untuk source='{source}'. "
                "Mode 'drive_dump' membaca file lokal dari drive_input (mis. 'corpora/...')."
            )
        new_records = _extract_from_drive_dump(ctx.input_dir, completed_books)
        prior_records = _load_and_merge_partials(Path(ctx.output_dir)) if had_prior_checkpoint else []
        records = _deduplicate_records(prior_records + new_records)
    else:
        raise ValueError(f"Source tidak didukung: {source}. Gunakan 'shamela_mcp', 'turath_mcp', atau 'drive_dump'.")

    records = _deduplicate_records(records)
    default_st = "shamela" if source == "shamela_mcp" else ("turath" if source == "turath_mcp" else "shamela")
    records = [
        normalize_corpus_record(r, default_source_type=default_st, default_source_file=str(r.get("source_file") or ""))
        for r in records
    ]
    filtered_short_pages = 0
    if min_arabic_words > 0:
        kept_records: List[Dict[str, Any]] = []
        for r in records:
            if count_arabic_words(r.get("text", "")) < min_arabic_words:
                filtered_short_pages += 1
                continue
            kept_records.append(r)
        records = kept_records

    if flag_frontmatter and records:
        records = mark_frontmatter_pages(records, group_key="book_id")

    if not records and not had_prior_checkpoint:
        raise RuntimeError(
            f"Ekstraksi korpus (source='{source}') menghasilkan 0 record. "
            "Periksa drive_input, format file, atau book_ids yang diminta."
        )

    # Group by book for markdown/obsidian export
    by_book: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_book.setdefault(clean_book_id(rec["book_id"]), []).append(rec)

    if "jsonl" in formats:
        jsonl_path = ctx.output_dir / "corpus.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    parquet_written = False
    if "parquet" in formats or "jsonl" in formats:
        parquet_written = _write_parquet(records, ctx.output_dir / "corpus.parquet")

    used_md_ids: set[str] = set()
    book_md_files: Dict[str, str] = {}
    if "markdown" in formats or "md" in formats or "obsidian" in formats:
        for bid, rows in by_book.items():
            title = rows[0].get("book_title") or rows[0].get("title") or bid
            author = rows[0].get("author", "")
            death_ah = rows[0].get("death_ah")
            century_h = rows[0].get("century_h")
            src_type = rows[0].get("source_type") or default_st
            lines = [
                "---",
                f"book_id: \"{bid}\"",
                f"book_title: \"{title}\"",
                f"title: \"{title}\"",
                f"author: \"{author}\"",
                f"source_type: \"{src_type}\"",
            ]
            if death_ah is not None:
                lines.append(f"death_ah: {death_ah}")
            if century_h is not None:
                lines.append(f"century_h: {century_h}")
            lines.extend(
                [
                    f"source: \"{source}\"",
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
            md_name = f"book_{safe_book_filename_id(bid, used=used_md_ids)}.md"
            book_md_files[bid] = md_name
            (ctx.output_dir / md_name).write_text("\n".join(lines), encoding="utf-8")

    for bid in by_book:
        completed_books.add(bid)
    ctx.save_checkpoint(
        {
            "completed_books": sorted(completed_books),
            "current_book": None,
            "last_page_id": None,
            "total_records": len(records),
        }
    )

    books_metadata = {
        bid: {
            "book_id": bid,
            "book_title": rows[0].get("book_title") or rows[0].get("title") or bid,
            "title": rows[0].get("book_title") or rows[0].get("title") or bid,
            "author": rows[0].get("author", ""),
            "death_ah": rows[0].get("death_ah"),
            "century_h": rows[0].get("century_h"),
            "source_type": rows[0].get("source_type") or default_st,
            "page_count": len(rows),
            "frontmatter_pages": sum(1 for r in rows if r.get("is_frontmatter")),
            **({"markdown_file": book_md_files[bid]} if bid in book_md_files else {}),
        }
        for bid, rows in by_book.items()
        if rows
    }
    actual_formats = _collect_written_formats(
        ctx.output_dir,
        requested_formats=formats,
        book_md_files=book_md_files,
        parquet_written=parquet_written,
    )
    manifest = {
        "source": source,
        "books_exported": sorted(by_book.keys()),
        "books_metadata": books_metadata,
        "total_records": len(records),
        "filtered_short_pages": filtered_short_pages,
        "min_arabic_words": min_arabic_words,
        "formats": actual_formats,
        "requested_formats": formats,
        "parquet_generated": parquet_written,
        "preserve_citations": preserve_citations,
    }
    (ctx.output_dir / "index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Shamela / Turats Bulk Export Summary\n\n"
        f"- Source: `{source}`\n"
        f"- Books exported: `{len(by_book)}` ({', '.join(sorted(by_book.keys())[:20])})\n"
        f"- Total pages/records: `{len(records)}`\n"
        f"- Filtered short/empty pages (< {min_arabic_words} Arabic words): `{filtered_short_pages}`\n"
        f"- Formats: `{', '.join(actual_formats)}`\n"
        f"- Citations preserved (`[ج X / ص Y]`): `{preserve_citations}`\n",
        encoding="utf-8",
    )
    _cleanup_transient_checkpoint_artifacts(ctx)
    ctx.report_progress(90, f"Ekstraksi korpus selesai ({len(records)} halaman).")
    return None
