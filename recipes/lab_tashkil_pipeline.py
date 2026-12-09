"""Zone 3 Recipe (Turats): Mass neural Arabic diacritization (CATT / CAMeLBERT-Tashkeel) with incremental Drive checkpoints."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_tashkil_pipeline",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_ENGINES = ("catt", "camel_tashkeel", "auto")
DEFAULT_CHECKPOINT_INTERVAL_PAGES = 50
DEFAULT_SOFT_SLICE_MINUTES = 45.0
PARTIAL_FILENAME = "partial_tashkil.jsonl"

_HARAKAT_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_WORD_SPLIT_RE = re.compile(r"(\s+)")


def strip_harakat(text: str) -> str:
    return _HARAKAT_RE.sub("", text or "")


def count_harakat_stats(text: str) -> Tuple[int, int]:
    """Return (arabic_letters_count, harakat_marks_count)."""
    letters = len(_ARABIC_LETTER_RE.findall(text or ""))
    marks = len(_HARAKAT_RE.findall(text or ""))
    return letters, marks


def merge_preserve_existing_harakat(original: str, diacritized: str) -> Tuple[str, int, int]:
    """Merge diacritized text with original while preserving words that already contain harakat.

    Returns (merged_text, preserved_word_count, diacritized_word_count).
    """
    orig_tokens = _WORD_SPLIT_RE.split(original or "")
    diac_tokens = _WORD_SPLIT_RE.split(diacritized or "")

    # Align non-whitespace word lists
    orig_words = [t for t in orig_tokens if t and not t.isspace()]
    diac_words = [t for t in diac_tokens if t and not t.isspace()]
    if len(orig_words) != len(diac_words):
        # Fallback: preserve whole string if already heavily vocalized (>= 35% harakat/letter)
        letters, marks = count_harakat_stats(original)
        if letters > 0 and (marks / letters) >= 0.35:
            return original, len(orig_words), 0
        return diacritized, 0, len(diac_words)

    out_parts: List[str] = []
    w_idx = 0
    preserved = 0
    applied = 0
    for tok in orig_tokens:
        if not tok or tok.isspace():
            out_parts.append(tok)
            continue
        o_word = orig_words[w_idx]
        d_word = diac_words[w_idx]
        w_idx += 1
        if _HARAKAT_RE.search(o_word):
            out_parts.append(o_word)
            preserved += 1
        else:
            out_parts.append(d_word)
            applied += 1
    return "".join(out_parts), preserved, applied


def resolve_vram_batch_size(requested: Optional[int], vram_gb: Optional[float] = None) -> int:
    """Resolve VRAM-aware batch size for neural diacritization."""
    if requested is not None and requested > 0:
        return max(1, min(256, int(requested)))

    detected_gb = vram_gb
    if detected_gb is None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                detected_gb = float(props.total_memory) / (1024.0 ** 3)
            else:
                detected_gb = 0.0
        except Exception:
            detected_gb = 0.0

    if detected_gb >= 32.0:
        return 64
    if detected_gb >= 20.0:
        return 32
    if detected_gb >= 12.0:
        return 16
    if detected_gb >= 6.0:
        return 8
    return 4


def _page_record_key(rec: Dict[str, Any], idx: int) -> str:
    bid = str(rec.get("book_id") or "unknown")
    pid = rec.get("page_id")
    if pid is not None:
        return f"{bid}:{pid}"
    return f"{bid}:j{rec.get('juz', 0)}:p{rec.get('page', idx)}"


def load_input_pages(input_dir: Path, max_pages: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load pages from corpus.jsonl, partial_*.jsonl, book_*.md, or generic .md/.txt files."""
    if not input_dir.exists():
        return []

    pages: List[Dict[str, Any]] = []
    jsonl_files = sorted(
        (
            p
            for p in input_dir.rglob("*.jsonl")
            if p.is_file() and p.name != PARTIAL_FILENAME and not p.name.startswith("corpus_diacritized")
        ),
        key=lambda p: p.relative_to(input_dir).as_posix(),
    )
    for jf in jsonl_files:
        for idx, line in enumerate(jf.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            text = str(obj.get("text") or obj.get("body") or obj.get("content") or "").strip()
            if not text:
                continue
            rec = dict(obj)
            rec.setdefault("book_id", jf.stem)
            rec.setdefault("title", str(rec.get("book_title") or rec["book_id"]))
            rec.setdefault("page_id", idx)
            rec["text"] = text
            pages.append(rec)
            if max_pages is not None and len(pages) >= max_pages:
                return pages

    if pages:
        return pages

    # Fallback: book_*.md or other markdown/txt files
    md_files = sorted(
        (
            p
            for p in input_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in (".md", ".markdown", ".txt")
            and p.name not in ("SUMMARY_FOR_GEMINI.md", "README.md")
        ),
        key=lambda p: (0 if p.name.startswith("book_") else 1, p.relative_to(input_dir).as_posix()),
    )
    page_marker_re = re.compile(r"\[ج\s*(\d+)\s*/\s*ص\s*(\d+)\]")
    for mf in md_files:
        raw = mf.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw:
            continue
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw) if len(b.strip()) >= 4]
        for idx, blk in enumerate(blocks, start=1):
            m = page_marker_re.search(blk)
            pages.append(
                {
                    "book_id": mf.stem,
                    "title": mf.stem,
                    "juz": int(m.group(1)) if m else 1,
                    "page": int(m.group(2)) if m else idx,
                    "page_id": idx,
                    "text": blk,
                }
            )
            if max_pages is not None and len(pages) >= max_pages:
                return pages
    return pages


def _read_partial_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _append_partial_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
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


def _download_partial_file(ctx: Any, partial_path: Path) -> None:
    dio = getattr(ctx, "drive_io", None)
    if dio is None or not hasattr(dio, "list_files") or not hasattr(dio, "download_file"):
        return
    folder_ids = getattr(dio, "drive_folder_ids", None) or {}
    out_id = folder_ids.get("job_output")
    if not out_id:
        return
    for item in dio.list_files(out_id, name_equals=partial_path.name, page_size=10):
        dio.download_file(str(item["id"]), partial_path)
        break


def _write_parquet(records: List[Dict[str, Any]], parquet_path: Path) -> bool:
    if not records:
        return False
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pq.write_table(pa.Table.from_pylist(records), str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(records).write_parquet(str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        pd.DataFrame(records).to_parquet(str(parquet_path), index=False)
        return True
    except Exception:
        return False


_TASHKIL_WORKER = r'''
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
os.environ["HF_HOME"] = cfg["hf_cache_dir"]
os.environ["CAMELTOOLS_DATA"] = cfg["camel_cache_dir"]

texts = cfg["texts"]
engine = cfg["engine"]
batch_size = int(cfg["batch_size"])
catt_model_id = (cfg.get("catt_model_id") or "").strip()


def _run_catt(items):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    if not catt_model_id:
        raise RuntimeError(
            "Model CATT tidak tersedia di Hugging Face secara default (abjadai/catt-eo-base tidak ada). "
            "Set parameter catt_model_id ke repo HF / path lokal yang valid, atau gunakan engine='camel_tashkeel' / 'auto'."
        )
    model_id = catt_model_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForTokenClassification.from_pretrained(model_id).to(device)
    mdl.eval()
    id2label = mdl.config.id2label
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            logits = mdl(**enc).logits
        preds = logits.argmax(dim=-1).cpu().tolist()
        for text, pred_ids in zip(chunk, preds):
            chars = list(text)
            rebuilt = []
            for ch, pid in zip(chars, pred_ids[1 : 1 + len(chars)]):
                lbl = str(id2label.get(pid, ""))
                rebuilt.append(ch + (lbl if lbl and lbl not in ("O", "PAD", "<pad>") else ""))
            if len(chars) > len(rebuilt):
                rebuilt.extend(chars[len(rebuilt) :])
            out.append("".join(rebuilt))
    return out


def _ensure_camel_data():
    camel_data_bin = Path(sys.executable).parent / "camel_data"
    if not camel_data_bin.exists():
        found = shutil.which("camel_data")
        camel_data_bin = Path(found) if found else None
    for pkg in ("disambig-bert-unfactored-msa", "morphology-db-msa-r13"):
        cmd = [str(camel_data_bin), "-i", pkg] if camel_data_bin else [sys.executable, "-m", "camel_tools.cli.camel_data", "-i", pkg]
        subprocess.run(cmd, check=True, env=os.environ.copy())


def _run_camel(items):
    from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
    from camel_tools.tokenizers.word import simple_word_tokenize

    try:
        disambig = BERTUnfactoredDisambiguator.pretrained("msa")
    except Exception:
        _ensure_camel_data()
        disambig = BERTUnfactoredDisambiguator.pretrained("msa")
    out = []
    for text in items:
        words = simple_word_tokenize(text)
        if not words:
            out.append(text)
            continue
        disambig_res = disambig.disambiguate(words)
        diac_words = []
        for w, d in zip(words, disambig_res):
            if d.analyses:
                diac = d.analyses[0].analysis.get("diac") or w
                diac_words.append(diac)
            else:
                diac_words.append(w)
        out.append(" ".join(diac_words))
    return out


resolved_engine = engine
if engine == "auto":
    if catt_model_id:
        try:
            results = _run_catt(texts)
            resolved_engine = "catt"
        except Exception:
            results = _run_camel(texts)
            resolved_engine = "camel_tashkeel"
    else:
        results = _run_camel(texts)
        resolved_engine = "camel_tashkeel"
elif engine == "catt":
    results = _run_catt(texts)
else:
    results = _run_camel(texts)

Path(cfg["out_json"]).write_text(
    json.dumps({"engine_used": resolved_engine, "texts": results}, ensure_ascii=False),
    encoding="utf-8",
)
'''


def _diacritize_batch(
    texts: List[str],
    engine: str,
    batch_size: int,
    cache_dir: Path,
    catt_model_id: str = "",
) -> Tuple[List[str], str]:
    """Run neural diacritization in an isolated uv venv without modifying the base Colab venv."""
    pkgs = ["transformers", "camel-tools", "polars", "pyarrow"]
    py_bin = ensure_recipe_venv("lab_tashkil_pipeline", packages=pkgs, system_site_packages=True)
    hf_cache = cache_dir / "hf"
    camel_cache = cache_dir / "camel"
    hf_cache.mkdir(parents=True, exist_ok=True)
    camel_cache.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "tashkil_worker.py"
        cfg_json = tdir / "cfg.json"
        out_json = tdir / "out.json"
        worker_py.write_text(_TASHKIL_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "texts": texts,
                    "engine": engine,
                    "batch_size": batch_size,
                    "catt_model_id": catt_model_id,
                    "hf_cache_dir": str(hf_cache),
                    "camel_cache_dir": str(camel_cache),
                    "out_json": str(out_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"lab_tashkil_pipeline worker gagal (engine={engine}):\n{tail}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        return list(data["texts"]), str(data.get("engine_used") or engine)


def _resolve_soft_slice_sec(raw: Any) -> Optional[float]:
    if raw is None:
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    if raw is False:
        return None
    try:
        mins = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    return None if mins <= 0 else mins * 60.0


def run(
    ctx: Any,
    *,
    diacritize_fn: Optional[Callable[[List[str], str, int, Path], Tuple[List[str], str]]] = None,
) -> Optional[Dict[str, Any]]:
    engine = str(ctx.params.get("engine") or "auto").strip().lower()
    if engine not in VALID_ENGINES:
        raise ValueError(f"Engine tashkil tidak valid: '{engine}'. Pilihan: {', '.join(VALID_ENGINES)}.")

    raw_bs = ctx.params.get("batch_size")
    batch_size = resolve_vram_batch_size(int(raw_bs) if raw_bs is not None else None)
    preserve_existing = bool(ctx.params.get("preserve_existing_harakat", True))
    raw_max_pages = ctx.params.get("max_pages")
    max_pages = max(1, int(raw_max_pages)) if raw_max_pages is not None else None
    raw_cp_interval = ctx.params.get("checkpoint_interval_pages")
    checkpoint_interval = max(1, int(raw_cp_interval)) if raw_cp_interval is not None else DEFAULT_CHECKPOINT_INTERVAL_PAGES
    soft_slice_sec = _resolve_soft_slice_sec(ctx.params.get("soft_slice_minutes"))

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(5, "Memindai halaman korpus Arab untuk pengharakatan massal...")
    pages = load_input_pages(ctx.input_dir, max_pages=max_pages)
    if not pages:
        raise FileNotFoundError("Tidak ada corpus.jsonl atau book_*.md ditemukan pada drive_input.")

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(ctx.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(12, "Menyinkronkan cache model tashkil (.tar.zst) dari Drive...")
        if engine in ("catt", "auto"):
            ctx.drive_io.sync_cache_bundle("tashkil_catt_hf", cache_dir / "hf")
        if engine in ("camel_tashkeel", "auto"):
            ctx.drive_io.sync_cache_bundle("camel_data_bert", cache_dir / "camel")

    partial_path = out_dir / PARTIAL_FILENAME
    _download_partial_file(ctx, partial_path)
    existing_done = _read_partial_jsonl(partial_path)
    done_keys = {str(r.get("_tashkil_key")) for r in existing_done if r.get("_tashkil_key")}

    prior_cp = ctx.load_checkpoint() if hasattr(ctx, "load_checkpoint") else {}
    if isinstance(prior_cp, dict) and isinstance(prior_cp.get("processed_keys"), list):
        done_keys.update(str(k) for k in prior_cp["processed_keys"])

    pending: List[Tuple[str, Dict[str, Any]]] = []
    for idx, rec in enumerate(pages, start=1):
        key = _page_record_key(rec, idx)
        if key not in done_keys:
            pending.append((key, rec))

    catt_model_id = str(ctx.params.get("catt_model_id") or "").strip()
    do_diacritize = diacritize_fn or (
        lambda items, eng, bs, cdir: _diacritize_batch(items, eng, bs, cdir, catt_model_id=catt_model_id)
    )
    slice_start = time.monotonic()
    newly_processed_buffer: List[Dict[str, Any]] = []
    engine_used = engine
    total_pages = len(pages)
    pages_done_count = len(done_keys)

    def _flush_checkpoint() -> Dict[str, Any]:
        if newly_processed_buffer:
            _append_partial_jsonl(partial_path, newly_processed_buffer)
            newly_processed_buffer.clear()
        _upload_partial_file(ctx, partial_path)
        cp_state = {
            "engine_used": engine_used,
            "pages_done": len(done_keys),
            "total_pages": total_pages,
            "processed_keys": sorted(done_keys),
        }
        if hasattr(ctx, "save_checkpoint"):
            ctx.save_checkpoint(cp_state)
        return cp_state

    cursor = 0
    since_last_cp = 0
    while cursor < len(pending):
        chunk = pending[cursor : cursor + batch_size]
        cursor += len(chunk)
        raw_texts = [rec["text"] for _, rec in chunk]
        diac_texts, engine_used = do_diacritize(raw_texts, engine, batch_size, cache_dir)

        for (key, rec), orig_text, diac_text in zip(chunk, raw_texts, diac_texts):
            if preserve_existing:
                final_text, preserved_w, applied_w = merge_preserve_existing_harakat(orig_text, diac_text)
            else:
                final_text = diac_text
                preserved_w = 0
                applied_w = len([w for w in final_text.split() if w])

            letters_before, marks_before = count_harakat_stats(orig_text)
            _, marks_after = count_harakat_stats(final_text)

            out_rec = dict(rec)
            out_rec["text_original"] = orig_text
            out_rec["text"] = final_text
            out_rec["tashkil_engine"] = engine_used
            out_rec["words_preserved"] = preserved_w
            out_rec["words_diacritized"] = applied_w
            out_rec["harakat_before"] = marks_before
            out_rec["harakat_after"] = marks_after
            out_rec["arabic_letters"] = letters_before
            out_rec["_tashkil_key"] = key
            newly_processed_buffer.append(out_rec)
            done_keys.add(key)
            pages_done_count += 1
            since_last_cp += 1

        if since_last_cp >= checkpoint_interval:
            _flush_checkpoint()
            since_last_cp = 0
            pct = min(89, max(15, int((pages_done_count / max(1, total_pages)) * 85)))
            ctx.report_progress(
                pct,
                f"Tashkil checkpoint disimpan ({pages_done_count}/{total_pages} halaman, engine={engine_used})",
            )

        has_more = cursor < len(pending)
        if soft_slice_sec is not None and has_more and (time.monotonic() - slice_start) >= soft_slice_sec:
            cp_state = _flush_checkpoint()
            pct = min(89, max(15, int((pages_done_count / max(1, total_pages)) * 85)))
            yield_msg = (
                f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai — checkpoint tashkil disimpan "
                f"({pages_done_count}/{total_pages} halaman). Menjadwalkan lanjutan..."
            )
            ctx.report_progress(pct, yield_msg)
            return {
                "checkpoint_yield": True,
                "progress_pct": pct,
                "message": yield_msg,
                "checkpoint": cp_state,
            }

    if newly_processed_buffer:
        _flush_checkpoint()

    # Finalize outputs from partial_tashkil.jsonl in deterministic input order
    all_done = _read_partial_jsonl(partial_path)
    by_key: Dict[str, Dict[str, Any]] = {}
    for row in all_done:
        k = str(row.get("_tashkil_key") or "")
        if k:
            by_key[k] = row

    final_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(pages, start=1):
        k = _page_record_key(rec, idx)
        row = by_key.get(k)
        if row is not None:
            clean_row = {rk: rv for rk, rv in row.items() if rk != "_tashkil_key"}
            final_records.append(clean_row)

    jsonl_path = out_dir / "corpus_diacritized.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    parquet_path = out_dir / "corpus_diacritized.parquet"
    parquet_ok = _write_parquet(final_records, parquet_path)
    if not parquet_ok:
        # Ensure artifact file exists even in minimal CI env without pyarrow/pandas
        parquet_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")

    total_letters = sum(int(r.get("arabic_letters", 0)) for r in final_records)
    total_before = sum(int(r.get("harakat_before", 0)) for r in final_records)
    total_after = sum(int(r.get("harakat_after", 0)) for r in final_records)
    total_preserved = sum(int(r.get("words_preserved", 0)) for r in final_records)
    total_applied = sum(int(r.get("words_diacritized", 0)) for r in final_records)

    stats = {
        "engine_requested": engine,
        "engine_used": engine_used,
        "batch_size": batch_size,
        "preserve_existing_harakat": preserve_existing,
        "checkpoint_interval_pages": checkpoint_interval,
        "pages_processed": len(final_records),
        "words_preserved": total_preserved,
        "words_diacritized": total_applied,
        "arabic_letters": total_letters,
        "harakat_density_before": round(total_before / max(1, total_letters), 4),
        "harakat_density_after": round(total_after / max(1, total_letters), 4),
        "parquet_native": parquet_ok,
    }
    (out_dir / "tashkil_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if engine_used == "catt" and (cache_dir / "hf").exists():
            ctx.drive_io.upload_cache_bundle_atomic("tashkil_catt_hf", cache_dir / "hf")
        elif engine_used == "camel_tashkeel" and (cache_dir / "camel").exists():
            ctx.drive_io.upload_cache_bundle_atomic("camel_data_bert", cache_dir / "camel")

    write_summary_markdown(
        out_dir,
        title="Mass Arabic Neural Diacritization (Tashkil Pipeline)",
        metadata=stats,
        highlights=[
            f"Diacritized {len(final_records)} pages using `{engine_used}` (batch_size={batch_size}).",
            f"Harakat density increased from {stats['harakat_density_before']:.2%} to {stats['harakat_density_after']:.2%}.",
            f"Preserved {total_preserved} pre-vocalized words; diacritized {total_applied} unvocalized words.",
        ],
    )
    ctx.report_progress(96, "lab_tashkil_pipeline selesai.")
    return None
