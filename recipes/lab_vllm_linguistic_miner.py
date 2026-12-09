"""Zone 3 Recipe (Turats — Meja K): Batch vLLM Structured Linguistic Miner ('Ilal, Syawahid, Speech Acts, Custom Schema).

Executes structured JSON decoding in an isolated `/tmp/venv_vllm` subprocess via
`runner/uv_env.py` + `runner/workers/vllm_batch_worker.py` with automatic VRAM-aware
model selection (L4 24GB -> 14B AWQ, A100 40/80GB -> 32B AWQ) and 50-page incremental
Drive checkpointing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from reporting import render_report_pdf, write_summary_markdown
from uv_env import (
    ensure_vllm_venv,
    resolve_constraints_path,
    resolve_worker_script_path,
)

# Import pure-Python helpers from vllm_batch_worker (no vllm/torch import at module level)
_WORKERS_DIR = Path(__file__).resolve().parents[1] / "runner" / "workers"
if str(_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKERS_DIR))
_COLAB_WORKERS_DIR = Path("/tmp/colab_hub/runner/workers")
if _COLAB_WORKERS_DIR.exists() and str(_COLAB_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_COLAB_WORKERS_DIR))

from vllm_batch_worker import (  # noqa: E402
    CHECKPOINT_EVERY_PAGES,
    DEFAULT_A100_MODEL_ID,
    DEFAULT_L4_MODEL_ID,
    detect_gpu_vram_gb,
    select_vllm_model_profile,
)

RECIPE_META = {
    "name": "lab_vllm_linguistic_miner",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

VALID_TASK_PRESETS: Tuple[str, ...] = (
    "ilal_nahwiyyah",
    "syawahid_syiriyyah",
    "speech_acts",
    "custom_schema",
)
DEFAULT_TASK_PRESET = "ilal_nahwiyyah"
DEFAULT_MAX_PAGES = 500
CORPUS_EXTS = (".jsonl", ".parquet", ".txt", ".md", ".markdown", ".ara1")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# ---------------------------------------------------------------------------
# Strict JSON Schemas & System Prompts per Preset
# ---------------------------------------------------------------------------

PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "ilal_nahwiyyah": {
        "title": "Ekstraktor 'Ilal Nahwiyyah (العلل النحوية)",
        "system_prompt": (
            "أنت محقق متخصص في النحو العربي وأصوله (العلل النحوية). "
            "استخرج من النص كل علة نحوية (قياس، سماع، استثقال/تخفيف، حمل على المعنى، استحسان، إلخ) "
            "مع تحديد المسألة النحوية، ونوع العلة، ونص التعليل، والنحوي المذكور إن وجد، والشاهد. "
            "أعد النتيجة بصيغة JSON مطابقة تماماً للمخطط المطلوب دون أي نص إضافي."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج العلل النحوية الواردة في هذا المقطع بصيغة JSON."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_ilal": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rule_topic": {"type": "string"},
                            "illah_type": {
                                "type": "string",
                                "enum": [
                                    "qiyas",
                                    "sama",
                                    "takhfif",
                                    "haml_ala_mana",
                                    "istihsan",
                                    "awlawiyyah",
                                    "other",
                                ],
                            },
                            "illah_text": {"type": "string"},
                            "cited_grammarian": {"type": "string"},
                            "example_quote": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["rule_topic", "illah_type", "illah_text", "example_quote"],
                    },
                },
            },
            "required": ["has_ilal", "items"],
        },
        "category_field": "illah_type",
    },
    "syawahid_syiriyyah": {
        "title": "Ekstraktor Syawahid Syi'riyyah (الشواهد الشعرية)",
        "system_prompt": (
            "أنت محقق متخصص في الشواهد الشعرية في كتب النحو واللغة والبلاغة العربية. "
            "استخرج كل بيت شعر أو شطر مستشهد به في النص مع تحديد الصدر والعجز واسم الشاعر (أو 'مجهول') "
            "والبحر العروضي المحتمل وموطن الشاهد والقاعدة النحوية أو اللغوية المستشهد لها. "
            "أعد النتيجة بصيغة JSON مطابقة تماماً للمخطط المطلوب دون أي نص إضافي."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج الشواهد الشعرية الواردة في هذا المقطع بصيغة JSON."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_syawahid": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shatr_awal": {"type": "string"},
                            "shatr_thani": {"type": "string"},
                            "poet_name": {"type": "string"},
                            "bahr_hint": {"type": "string"},
                            "witness_phrase": {"type": "string"},
                            "grammatical_point": {"type": "string"},
                        },
                        "required": ["shatr_awal", "poet_name", "witness_phrase", "grammatical_point"],
                    },
                },
            },
            "required": ["has_syawahid", "items"],
        },
        "category_field": "poet_name",
    },
    "speech_acts": {
        "title": "Anotator Tindak Tutur Klasik (الخبر والإنشاء)",
        "system_prompt": (
            "أنت باحث متخصص في علم المعاني والتداولية العربية (الخبر والإنشاء الطلبي وغير الطلبي). "
            "حدد الأفعال الكلامية البارزة في النص وصنفها إلى: خبر (ابتدائي/طلبي/إنكاري)، "
            "أو إنشاء طلبي (أمر، نهي، استفهام، تمنٍّ، نداء)، أو إنشاء غير طلبي (مدح، ذم، تعجب، قسم، رجاء)، "
            "مع بيان الغرض البلاغي التداولي. أعد النتيجة بصيغة JSON مطابقة للمخطط فقط."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج الأفعال الكلامية (الخبر والإنشاء) في هذا المقطع بصيغة JSON."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_speech_acts": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "utterance": {"type": "string"},
                            "macro_type": {
                                "type": "string",
                                "enum": ["khabar", "insha_talabi", "insha_ghayr_talabi"],
                            },
                            "subtype": {"type": "string"},
                            "pragmatic_force": {"type": "string"},
                            "speaker_role": {"type": "string"},
                        },
                        "required": ["utterance", "macro_type", "subtype", "pragmatic_force"],
                    },
                },
            },
            "required": ["has_speech_acts", "items"],
        },
        "category_field": "macro_type",
    },
}


def validate_custom_json_schema(schema: Any) -> Dict[str, Any]:
    """Validate that a user-provided custom JSON schema is a well-formed object schema."""
    if not isinstance(schema, dict):
        raise ValueError("custom_json_schema harus berupa JSON object (dict).")
    if schema.get("type") != "object":
        raise ValueError("custom_json_schema harus memiliki '\"type\": \"object\"' pada level akar.")
    props = schema.get("properties")
    if not isinstance(props, dict) or len(props) == 0:
        raise ValueError("custom_json_schema harus memiliki 'properties' non-kosong.")
    try:
        import jsonschema  # type: ignore[import-not-found]

        jsonschema.Draft7Validator.check_schema(schema)
    except ImportError:
        pass
    except Exception as exc:
        raise ValueError(f"custom_json_schema tidak valid menurut JSON Schema: {exc}") from exc
    return schema


def resolve_task_spec(
    task_preset: str,
    custom_json_schema: Optional[Dict[str, Any]] = None,
    custom_instruction: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve preset prompt + strict JSON schema (or validate custom_schema)."""
    preset = (task_preset or DEFAULT_TASK_PRESET).strip().lower()
    if preset not in VALID_TASK_PRESETS:
        raise ValueError(
            f"task_preset '{preset}' tidak valid. Pilihan: {', '.join(VALID_TASK_PRESETS)}."
        )

    extra_instr = (custom_instruction or "").strip()
    if preset == "custom_schema":
        schema = validate_custom_json_schema(custom_json_schema)
        sys_prompt = extra_instr or (
            "أنت باحث متخصص في التراث العربي. استخرج البيانات المطلوبة بدقة من النص "
            "وأعد كائن JSON يطابق المخطط المطلوب حرفياً دون أي شرح خارجي."
        )
        return {
            "preset": preset,
            "title": "Custom Structured Extraction Schema",
            "system_prompt": sys_prompt,
            "user_prompt_template": (
                "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
                "النص:\n{text}\n\n"
                "أعد النتيجة بصيغة JSON المطابقة للمخطط."
            ),
            "json_schema": schema,
            "category_field": "",
        }

    base = PRESET_SPECS[preset]
    sys_prompt = str(base["system_prompt"])
    if extra_instr:
        sys_prompt = f"{sys_prompt}\nتعليمات إضافية: {extra_instr}"
    return {
        "preset": preset,
        "title": base["title"],
        "system_prompt": sys_prompt,
        "user_prompt_template": base["user_prompt_template"],
        "json_schema": base["json_schema"],
        "category_field": base["category_field"],
    }


# ---------------------------------------------------------------------------
# Corpus Ingestion (JSONL / Parquet / Markdown / Plain Text)
# ---------------------------------------------------------------------------

def _parse_yaml_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def _format_citation(rec: Dict[str, Any], book_title: str, fallback_id: str) -> str:
    if rec.get("citation"):
        return str(rec["citation"])
    vol = rec.get("vol") or rec.get("volume") or rec.get("juz") or rec.get("part")
    page = rec.get("page") or rec.get("page_num")
    if vol is not None and page is not None:
        return f"[{book_title}، ج {vol} / ص {page}]" if book_title else f"[ج {vol} / ص {page}]"
    if page is not None:
        return f"[{book_title}، ص {page}]" if book_title else f"[ص {page}]"
    return f"[{book_title}، {fallback_id}]" if book_title else f"[{fallback_id}]"


def _extract_century(rec: Dict[str, Any], filename: str) -> Optional[int]:
    for key in ("century_h", "author_century_h", "century"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return (int(val) - 1) // 100 + 1
    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return (year_ah - 1) // 100 + 1
    return None


def load_corpus_pages(input_dir: Path, max_pages: int = DEFAULT_MAX_PAGES) -> List[Dict[str, Any]]:
    """Load pages/passages from JSONL, Parquet, Markdown, or plain-text Turats files."""
    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in CORPUS_EXTS
    )
    pages: List[Dict[str, Any]] = []
    limit = max(1, int(max_pages))

    for fp in files:
        if len(pages) >= limit:
            break
        suffix = fp.suffix.lower()
        rel_name = str(fp.relative_to(input_dir))
        default_book = fp.stem

        if suffix == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for line_idx, line in enumerate(fh, start=1):
                    if len(pages) >= limit:
                        break
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    text = str(rec.get("text") or rec.get("content") or rec.get("body") or "").strip()
                    if len(text) < 10:
                        continue
                    book_title = str(rec.get("book_title") or rec.get("title") or rec.get("book") or default_book)
                    author = str(rec.get("author") or rec.get("author_name") or "")
                    chapter = str(rec.get("chapter") or rec.get("bab") or rec.get("section") or "")
                    pid = str(rec.get("page_id") or rec.get("id") or f"{fp.stem}_p{line_idx:05d}")
                    pages.append(
                        {
                            "page_id": pid,
                            "book_title": book_title,
                            "author": author,
                            "century_h": _extract_century(rec, fp.name),
                            "chapter": chapter,
                            "citation": _format_citation(rec, book_title, pid),
                            "source_file": rel_name,
                            "text": text[:6000],
                        }
                    )
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]

                tbl = pq.read_table(fp)
                for row_idx, rec in enumerate(tbl.to_pylist(), start=1):
                    if len(pages) >= limit:
                        break
                    text = str(rec.get("text") or rec.get("content") or rec.get("body") or "").strip()
                    if len(text) < 10:
                        continue
                    book_title = str(rec.get("book_title") or rec.get("title") or default_book)
                    author = str(rec.get("author") or "")
                    chapter = str(rec.get("chapter") or rec.get("bab") or "")
                    pid = str(rec.get("page_id") or rec.get("id") or f"{fp.stem}_r{row_idx:05d}")
                    pages.append(
                        {
                            "page_id": pid,
                            "book_title": book_title,
                            "author": author,
                            "century_h": _extract_century(rec, fp.name),
                            "chapter": chapter,
                            "citation": _format_citation(rec, book_title, pid),
                            "source_file": rel_name,
                            "text": text[:6000],
                        }
                    )
            except Exception:
                continue
        else:
            raw = fp.read_text(encoding="utf-8", errors="replace")
            meta, body = _parse_yaml_frontmatter(raw)
            book_title = meta.get("title") or meta.get("book_title") or default_book
            author = meta.get("author") or ""
            century = _extract_century(meta, fp.name)
            # Split into page-sized chunks (~1800 chars) on paragraph boundaries
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
            buf: List[str] = []
            buf_len = 0
            chunk_idx = 0
            current_chapter = ""
            for para in paragraphs:
                if para.startswith("#"):
                    current_chapter = para.lstrip("#").strip()[:120]
                if buf and buf_len + len(para) > 1800:
                    chunk_idx += 1
                    pid = f"{fp.stem}_c{chunk_idx:04d}"
                    pages.append(
                        {
                            "page_id": pid,
                            "book_title": book_title,
                            "author": author,
                            "century_h": century,
                            "chapter": current_chapter,
                            "citation": f"[{book_title}، قطعة {chunk_idx}]",
                            "source_file": rel_name,
                            "text": "\n".join(buf)[:6000],
                        }
                    )
                    if len(pages) >= limit:
                        break
                    buf = []
                    buf_len = 0
                buf.append(para)
                buf_len += len(para)
            if buf and len(pages) < limit:
                chunk_idx += 1
                pid = f"{fp.stem}_c{chunk_idx:04d}"
                pages.append(
                    {
                        "page_id": pid,
                        "book_title": book_title,
                        "author": author,
                        "century_h": century,
                        "chapter": current_chapter,
                        "citation": f"[{book_title}، قطعة {chunk_idx}]",
                        "source_file": rel_name,
                        "text": "\n".join(buf)[:6000],
                    }
                )

    return pages


# ---------------------------------------------------------------------------
# Subprocess Execution + 50-Page Incremental Drive Checkpoint
# ---------------------------------------------------------------------------

def _persist_incremental_checkpoint(
    ctx: Any,
    output_jsonl: Path,
    event: Dict[str, Any],
) -> None:
    """Persist 50-page worker progress via ctx.save_checkpoint and Drive upload when available."""
    ckpt_payload = {
        "recipe": RECIPE_META["name"],
        "completed_pages": int(event.get("completed_pages") or 0),
        "total_pages": int(event.get("total_pages") or 0),
        "valid_json_count": int(event.get("valid_json_count") or 0),
        "invalid_json_count": int(event.get("invalid_json_count") or 0),
        "model_id": str(event.get("model_id") or ""),
        "tier": str(event.get("tier") or ""),
        "output_jsonl": output_jsonl.name,
    }
    if hasattr(ctx, "save_checkpoint"):
        try:
            ctx.save_checkpoint(ckpt_payload)
        except Exception:
            pass

    drive_io = getattr(ctx, "drive_io", None)
    if drive_io is not None and output_jsonl.exists() and hasattr(drive_io, "upload_file_resumable"):
        folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
        parent_id = folder_ids.get("checkpoints") or folder_ids.get("outputs")
        if parent_id:
            try:
                drive_io.upload_file_resumable(
                    output_jsonl,
                    parent_id=parent_id,
                    name=f"{getattr(ctx, 'job_id', 'job')}_extractions_ckpt.jsonl",
                    mime_type="application/x-ndjson",
                )
            except Exception:
                pass


def run_vllm_worker_subprocess(
    ctx: Any,
    worker_cfg: Dict[str, Any],
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Ensure /tmp/venv_vllm via uv_env and execute runner/workers/vllm_batch_worker.py."""
    constraints_path = resolve_constraints_path("vllm.txt")
    venv_python = ensure_vllm_venv(
        constraints_path=constraints_path,
        drive_io=getattr(ctx, "drive_io", None) if getattr(ctx, "cache_hf_to_drive", True) else None,
    )
    worker_script = resolve_worker_script_path("vllm_batch_worker.py")

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_vllm_cfg.json",
        encoding="utf-8",
        delete=False,
    ) as tf:
        json.dump(worker_cfg, tf, ensure_ascii=False, indent=2)
        cfg_path = Path(tf.name)

    env = dict(os.environ)
    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if worker_cfg.get("hf_home"):
        env["HF_HOME"] = str(worker_cfg["hf_home"])

    last_summary: Dict[str, Any] = {}
    stderr_lines: List[str] = []
    try:
        proc = subprocess.Popen(
            [str(venv_python), str(worker_script), str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("@@COLAB_HUB_EVENT "):
                try:
                    ev = json.loads(line[len("@@COLAB_HUB_EVENT ") :])
                except Exception:
                    continue
                if on_event:
                    on_event(ev)
                if ev.get("type") == "done":
                    last_summary = ev
            else:
                if line:
                    stderr_lines.append(line)
                    if len(stderr_lines) > 80:
                        stderr_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            tail = "\n".join(stderr_lines[-20:])
            raise RuntimeError(f"vllm_batch_worker gagal (exit {rc}): {tail}")
    finally:
        try:
            cfg_path.unlink(missing_ok=True)
        except Exception:
            pass

    return last_summary


# ---------------------------------------------------------------------------
# Aggregation, Parquet Export & Reporting
# ---------------------------------------------------------------------------

def aggregate_extractions(
    output_jsonl: Path,
    task_spec: Dict[str, Any],
    profile: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read extractions.jsonl, flatten extracted items for Parquet, and compute miner_stats."""
    rows: List[Dict[str, Any]] = []
    total_pages = 0
    valid_pages = 0
    invalid_pages = 0
    pages_with_hits = 0
    category_counts: Counter[str] = Counter()
    book_counts: Counter[str] = Counter()
    category_field = str(task_spec.get("category_field") or "")

    if output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                total_pages += 1
                book_title = str(rec.get("book_title") or "")
                parsed = rec.get("parsed")
                err = rec.get("schema_error")
                if err is None and isinstance(parsed, dict):
                    valid_pages += 1
                else:
                    invalid_pages += 1

                items = parsed.get("items") if isinstance(parsed, dict) and isinstance(parsed.get("items"), list) else None
                if items is not None:
                    if len(items) > 0:
                        pages_with_hits += 1
                    for idx, item in enumerate(items, start=1):
                        if not isinstance(item, dict):
                            continue
                        cat_val = str(item.get(category_field) or "") if category_field else ""
                        if cat_val:
                            category_counts[cat_val] += 1
                        book_counts[book_title or "unknown"] += 1
                        flat: Dict[str, Any] = {
                            "page_id": str(rec.get("page_id") or ""),
                            "item_index": idx,
                            "book_title": book_title,
                            "author": str(rec.get("author") or ""),
                            "century_h": rec.get("century_h"),
                            "chapter": str(rec.get("chapter") or ""),
                            "citation": str(rec.get("citation") or ""),
                            "category": cat_val,
                            "payload_json": json.dumps(item, ensure_ascii=False),
                        }
                        for k, v in item.items():
                            if k not in flat and isinstance(v, (str, int, float, bool)):
                                flat[k] = v
                        rows.append(flat)
                elif isinstance(parsed, dict):
                    # custom_schema without top-level 'items' list -> one row per page
                    pages_with_hits += 1
                    book_counts[book_title or "unknown"] += 1
                    rows.append(
                        {
                            "page_id": str(rec.get("page_id") or ""),
                            "item_index": 1,
                            "book_title": book_title,
                            "author": str(rec.get("author") or ""),
                            "century_h": rec.get("century_h"),
                            "chapter": str(rec.get("chapter") or ""),
                            "citation": str(rec.get("citation") or ""),
                            "category": "custom",
                            "payload_json": json.dumps(parsed, ensure_ascii=False),
                        }
                    )

    stats: Dict[str, Any] = {
        "task_preset": task_spec["preset"],
        "task_title": task_spec["title"],
        "model_id": profile.get("model_id", ""),
        "gpu_tier": profile.get("tier", ""),
        "vram_gb": profile.get("vram_gb", 0.0),
        "total_pages_processed": total_pages,
        "valid_json_pages": valid_pages,
        "invalid_json_pages": invalid_pages,
        "json_validity_rate": round(valid_pages / max(1, total_pages), 4),
        "pages_with_extractions": pages_with_hits,
        "total_items_extracted": len(rows),
        "category_distribution": dict(category_counts.most_common(20)),
        "items_by_book": dict(book_counts.most_common(20)),
    }
    return rows, stats


def write_extractions_parquet(rows: List[Dict[str, Any]], out_path: Path) -> bool:
    """Write flattened extraction records to Parquet (polars -> pyarrow -> PAR1 placeholder)."""
    safe_rows = rows or [
        {
            "page_id": "",
            "item_index": 0,
            "book_title": "",
            "author": "",
            "century_h": 0,
            "chapter": "",
            "citation": "",
            "category": "",
            "payload_json": "{}",
        }
    ]
    all_keys: List[str] = []
    seen: set[str] = set()
    for r in safe_rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    norm_rows: List[Dict[str, Any]] = []
    for r in safe_rows:
        item: Dict[str, Any] = {}
        for k in all_keys:
            val = r.get(k)
            if isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False)
            item[k] = val
        norm_rows.append(item)

    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(norm_rows).write_parquet(out_path)
        return True
    except Exception:
        pass

    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        cols = {k: [r.get(k) for r in norm_rows] for k in all_keys}
        pq.write_table(pa.Table.from_pydict(cols), out_path)
        return True
    except Exception:
        out_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
        return False


def run(ctx: Any) -> None:
    task_preset = str(ctx.params.get("task_preset") or DEFAULT_TASK_PRESET).strip().lower()
    requested_model_id = ctx.params.get("model_id")
    custom_json_schema = ctx.params.get("custom_json_schema")
    custom_instruction = ctx.params.get("custom_instruction")
    max_pages = int(ctx.params.get("max_pages") or DEFAULT_MAX_PAGES)

    task_spec = resolve_task_spec(
        task_preset=task_preset,
        custom_json_schema=custom_json_schema,
        custom_instruction=custom_instruction,
    )

    ctx.report_progress(5, f"Memuat korpus untuk Meja K ({task_spec['title']})...")
    pages = load_corpus_pages(ctx.input_dir, max_pages=max_pages)
    if not pages:
        raise ValueError(
            "Tidak ditemukan halaman/teks Arab yang valid di input_dir "
            f"(ekstensi didukung: {', '.join(CORPUS_EXTS)})."
        )

    vram_gb = detect_gpu_vram_gb()
    profile = select_vllm_model_profile(
        vram_gb=vram_gb,
        requested_model_id=str(requested_model_id).strip() if requested_model_id else None,
    )
    ctx.report_progress(
        12,
        f"Profil vLLM: {profile['model_id']} (tier={profile['tier']}, VRAM={profile['vram_gb']} GiB, {len(pages)} halaman).",
    )

    output_jsonl = ctx.output_dir / "extractions.jsonl"
    pages_path = ctx.output_dir / "_miner_pages_input.json"
    pages_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    worker_cfg: Dict[str, Any] = {
        "pages_path": str(pages_path),
        "output_jsonl": str(output_jsonl),
        "checkpoint_state_path": str(ctx.output_dir / "vllm_checkpoint.json"),
        "model_id": profile["model_id"],
        "json_schema": task_spec["json_schema"],
        "system_prompt": task_spec["system_prompt"],
        "user_prompt_template": task_spec["user_prompt_template"],
        "checkpoint_every": CHECKPOINT_EVERY_PAGES,
        "temperature": 0.0,
        "max_tokens": 1024,
        "hf_home": str(ctx.cache_dir / "hf_vllm"),
    }

    def _on_worker_event(ev: Dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "loading_model":
            ctx.report_progress(20, f"Memuat model vLLM {ev.get('model_id')} di /tmp/venv_vllm...")
        elif etype == "checkpoint":
            done_n = int(ev.get("completed_pages") or 0)
            tot_n = max(1, int(ev.get("total_pages") or len(pages)))
            pct = 25 + int((done_n / tot_n) * 60)
            ctx.report_progress(
                min(85, pct),
                f"Checkpoint vLLM: {done_n}/{tot_n} halaman selesai (valid JSON: {ev.get('valid_json_count', 0)}).",
            )
            _persist_incremental_checkpoint(ctx, output_jsonl, ev)

    worker_summary = run_vllm_worker_subprocess(ctx, worker_cfg, on_event=_on_worker_event)
    try:
        pages_path.unlink(missing_ok=True)
    except Exception:
        pass

    if isinstance(worker_summary.get("profile"), dict):
        profile = worker_summary["profile"]

    ctx.report_progress(88, "Mengagregasi hasil ekstraksi ke Parquet, JSON, PDF, dan ringkasan...")
    rows, stats = aggregate_extractions(output_jsonl, task_spec=task_spec, profile=profile)

    write_extractions_parquet(rows, ctx.output_dir / "extractions.parquet")
    (ctx.output_dir / "miner_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sample_lines: List[str] = []
    for r in rows[:12]:
        cit = r.get("citation") or r.get("page_id")
        cat = r.get("category") or task_spec["preset"]
        payload_preview = str(r.get("payload_json") or "")[:180]
        sample_lines.append(f"- {cit} [{cat}]: {payload_preview}")

    cat_lines = [
        f"- {k}: {v}" for k, v in list(stats["category_distribution"].items())[:12]
    ] or ["- (Belum ada kategori terekstrak)"]

    sections = [
        (
            "Ringkasan Eksekusi vLLM",
            "\n".join(
                [
                    f"Preset Tugas: {stats['task_preset']} ({stats['task_title']})",
                    f"Model vLLM: {stats['model_id']} (tier={stats['gpu_tier']}, VRAM={stats['vram_gb']} GiB)",
                    f"Total Halaman Diproses: {stats['total_pages_processed']} (Valid JSON: {stats['valid_json_pages']} / {stats['json_validity_rate']*100:.1f}%)",
                    f"Total Entri Terekstrak: {stats['total_items_extracted']} dari {stats['pages_with_extractions']} halaman",
                ]
            ),
        ),
        ("Distribusi Kategori Teratas", "\n".join(cat_lines)),
        ("Sampel Ekstraksi Terstruktur", "\n".join(sample_lines or ["- Tidak ada ekstraksi."])),
    ]

    render_report_pdf(
        output_dir=ctx.output_dir,
        title=f"Meja K — {task_spec['title']}",
        sections=sections,
        rtl=True,
        cache_dir=ctx.cache_dir,
    )

    write_summary_markdown(
        output_dir=ctx.output_dir,
        title=f"Meja K — {task_spec['title']}",
        metadata={
            "task_preset": stats["task_preset"],
            "model_id": stats["model_id"],
            "gpu_tier": stats["gpu_tier"],
            "vram_gb": stats["vram_gb"],
            "total_pages_processed": stats["total_pages_processed"],
            "valid_json_pages": stats["valid_json_pages"],
            "json_validity_rate": stats["json_validity_rate"],
            "total_items_extracted": stats["total_items_extracted"],
        },
        highlights=cat_lines + (sample_lines[:8] or ["- Tidak ada entri."]),
        notes=[
            "extractions.jsonl — hasil JSON terstruktur per halaman",
            "extractions.parquet — tabel ekstraksi terstruktur",
            "miner_stats.json — statistik agregat dan validitas skema",
            "report.pdf — laporan ringkas",
        ],
    )
    ctx.report_progress(100, f"Meja K selesai: {stats['total_items_extracted']} entri diekstrak.")
