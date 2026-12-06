"""Wave 1 Recipe: Polite official Shamela MCP bulk exporter + OpenITI / Drive dump extractor."""

from __future__ import annotations

import json
import random
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RECIPE_META = {
    "name": "shamela_bulk_export",
    "zone": "turats",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

DEFAULT_CONCURRENCY = 1
DEFAULT_DELAY_MIN_SEC = 1.0
DEFAULT_DELAY_MAX_SEC = 1.5
DEFAULT_MAX_PAGES = 300
PROBE_TIMEOUT_SEC = 3.0


def _mcp_call(
    url: str,
    tool_name: str,
    arguments: Dict[str, Any],
    token: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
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
                    "Server Shamela MCP mengembalikan challenge Cloudflare/anti-bot. "
                    "Gunakan source='openiti' atau source='drive_dump' (Drive:/Colab-Hub/corpora/) tanpa bypass."
                )
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Server Shamela MCP mengembalikan respons non-JSON (kemungkinan halaman blokir/HTML): {raw[:160]}"
                ) from exc
            if isinstance(parsed, dict) and parsed.get("error"):
                err_msg = parsed["error"].get("message", str(parsed["error"])) if isinstance(parsed["error"], dict) else str(parsed["error"])
                raise RuntimeError(f"Shamela MCP JSON-RPC error: {err_msg}")
            if isinstance(parsed, dict) and isinstance(parsed.get("result"), dict) and parsed["result"].get("isError"):
                raise RuntimeError(f"Shamela MCP tool error: {parsed['result']}")
            return parsed
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(
                f"Server resmi Shamela MCP menolak akses (HTTP {e.code} — blokir IP/autentikasi). "
                "Fail-fast: gunakan source='openiti' atau source='drive_dump' di Drive:/Colab-Hub/corpora/."
            ) from e
        raise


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
                    {
                        "book_id": bid,
                        "title": row.get("title", bid),
                        "author": row.get("author", ""),
                        "juz": row.get("juz", 1),
                        "page": row.get("page", 1),
                        "text": row.get("text", ""),
                    }
                )
        elif suffix in (".sqlite", ".db"):
            conn = sqlite3.connect(str(path))
            try:
                cur = conn.cursor()
                tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                if "pages" in tables:
                    for row in cur.execute("SELECT book_id, juz, page, text FROM pages LIMIT 50000"):
                        bid = str(row[0])
                        if bid in completed_books:
                            continue
                        records.append(
                            {
                                "book_id": bid,
                                "title": bid,
                                "author": "",
                                "juz": row[1],
                                "page": row[2],
                                "text": row[3] or "",
                            }
                        )
            finally:
                conn.close()
        elif suffix in (".txt", ".md", ".markdown", ".completed", ".inprogress", "") or "-ara" in path.name.lower():
            bid = path.stem if suffix else path.name
            if bid in completed_books:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            records.append(
                {
                    "book_id": bid,
                    "title": bid,
                    "author": "",
                    "juz": 1,
                    "page": 1,
                    "text": text,
                }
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

    page_text = str(payload.get("text") or "").strip()
    title = f"Book {bid}"
    juz = 1
    page_num = fallback_page_id

    cit_md = str((payload.get("citation") or {}).get("markdown") or "")
    # Example: [الكتاب لسيبويه (١/ ٣)](https://shamela.ws/book/23018/1)
    m_cit = re.match(r"\[(.+?)\s*\(([^)]+)\)\]", cit_md)
    if m_cit:
        title = m_cit.group(1).strip() or title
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


def _extract_from_shamela_mcp(ctx: Any, completed_books: set) -> List[Dict[str, Any]]:
    mcp_url = ctx.tokens.get("shamela_mcp_url")
    mcp_token = ctx.tokens.get("shamela_mcp_token")
    if not mcp_url:
        raise RuntimeError(
            "SHAMELA_MCP_URL belum dikonfigurasi di Cloudflare Worker secrets. "
            "Atau gunakan source='drive_dump' / source='openiti'."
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

    # 3-second fail-fast probe on the first book using live Shamela MCP integer schema
    first_book_int = book_ids[0]
    probe_resp = _mcp_call(
        mcp_url,
        "shamela_open",
        {"book_id": first_book_int, "page_id": start_page},
        token=mcp_token,
        timeout=PROBE_TIMEOUT_SEC,
    )

    records: List[Dict[str, Any]] = []
    pages_fetched = 0

    for idx, bid_int in enumerate(book_ids):
        bid = str(bid_int)
        if bid in completed_books:
            continue

        book_pages_fetched = 0
        next_pid: Optional[int] = start_page

        while next_pid is not None and book_pages_fetched < per_book_cap and pages_fetched < max_pages:
            if idx == 0 and book_pages_fetched == 0 and next_pid == start_page and probe_resp is not None:
                resp = probe_resp
                probe_resp = None
            else:
                backoff = 2.0
                resp = None
                for attempt in range(4):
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

            page_text, title, juz, page_num, nxt = _parse_shamela_open_result(resp, bid, next_pid)
            if not page_text:
                break
            records.append(
                {
                    "book_id": bid,
                    "title": title,
                    "author": "",
                    "juz": juz,
                    "page": page_num,
                    "page_id": next_pid,
                    "text": page_text,
                }
            )
            book_pages_fetched += 1
            pages_fetched += 1
            next_pid = nxt
            # Polite concurrency=1 jittered 1.0–1.5s delay
            if DEFAULT_DELAY_MAX_SEC > 0 and next_pid is not None and book_pages_fetched < per_book_cap:
                time.sleep(random.uniform(DEFAULT_DELAY_MIN_SEC, DEFAULT_DELAY_MAX_SEC))

        completed_books.add(bid)
        ctx.save_checkpoint({"completed_books": sorted(completed_books), "pages_fetched": pages_fetched})
        pct = min(90, int(((idx + 1) / max(1, len(book_ids))) * 85))
        ctx.report_progress(pct, f"Selesai tarik kitab {bid} ({book_pages_fetched} halaman, total {pages_fetched})")

    return records


def run(ctx: Any) -> None:
    source = str(ctx.params.get("source") or "shamela_mcp")
    formats = list(ctx.params.get("formats") or ["jsonl", "markdown"])
    preserve_citations = bool(ctx.params.get("preserve_citations", True))
    completed_books = set(ctx.checkpoint.get("completed_books") or [])

    ctx.report_progress(10, f"Memulai ekstraksi korpus Turats (source={source})...")
    had_prior_checkpoint = bool(completed_books)
    if source == "shamela_mcp":
        records = _extract_from_shamela_mcp(ctx, completed_books)
    elif source in ("drive_dump", "openiti"):
        has_input_files = any(p.is_file() for p in ctx.input_dir.rglob("*"))
        if not has_input_files:
            raise FileNotFoundError(
                f"Tidak ada file korpus ditemukan di input_dir untuk source='{source}'. "
                "Mode 'openiti'/'drive_dump' membaca file lokal dari drive_input (mis. 'corpora/...') "
                "dan tidak mengunduh otomatis dari GitHub."
            )
        records = _extract_from_drive_dump(ctx.input_dir, completed_books)
    else:
        raise ValueError(f"Source tidak didukung: {source}. Gunakan 'shamela_mcp', 'openiti', atau 'drive_dump'.")

    if not records and not had_prior_checkpoint:
        raise RuntimeError(
            f"Ekstraksi korpus (source='{source}') menghasilkan 0 record. "
            "Periksa drive_input, format file, atau book_ids yang diminta."
        )

    # Group by book for markdown/obsidian export
    by_book: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_book.setdefault(str(rec["book_id"]), []).append(rec)

    if "jsonl" in formats:
        jsonl_path = ctx.output_dir / "corpus.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if "markdown" in formats or "obsidian" in formats:
        for bid, rows in by_book.items():
            title = rows[0].get("title", bid)
            author = rows[0].get("author", "")
            lines = [
                "---",
                f"book_id: \"{bid}\"",
                f"title: \"{title}\"",
                f"author: \"{author}\"",
                f"source: \"{source}\"",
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
            (ctx.output_dir / f"book_{bid}.md").write_text("\n".join(lines), encoding="utf-8")

    for bid in by_book:
        completed_books.add(bid)
    ctx.save_checkpoint({"completed_books": sorted(completed_books), "total_records": len(records)})

    manifest = {
        "source": source,
        "books_exported": sorted(by_book.keys()),
        "total_records": len(records),
        "formats": formats,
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
        f"- Formats: `{', '.join(formats)}`\n"
        f"- Citations preserved (`[ج X / ص Y]`): `{preserve_citations}`\n",
        encoding="utf-8",
    )
    ctx.report_progress(90, f"Ekstraksi korpus selesai ({len(records)} halaman).")
