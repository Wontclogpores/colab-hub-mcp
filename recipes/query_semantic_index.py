"""Zone 3 Recipe (Turats): Semantic index query & cross-encoder reranking over FAISS / Obsidian embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from arabic_text import strip_tashkil
from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv
try:
    from drive_io import build_isolated_hf_env, hf_model_bundle_name
except ImportError:
    from runner.drive_io import build_isolated_hf_env, hf_model_bundle_name

RECIPE_META = {
    "name": "query_semantic_index",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_TOP_K = 10
MAX_QUERIES = 30
MAX_TOP_K = 100


_SHAMELA_BIBLIO_CARD_RE = re.compile(
    r"(?:\[\s*ترقيم\s+الكتاب|بطاقة\s+الكتاب|الناشر\s*[:\uFF1A]|رقم\s+الإيداع)"
)
_SHAMELA_BIBLIO_FIELD_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\n)\s*الكتاب\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*المؤلف\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*المحقق\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*الناشر\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*الطبعة\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*عدد\s+الأجزاء\s*[:\uFF1A]"),
    re.compile(r"(?:^|\n)\s*سنة\s+النشر\s*[:\uFF1A]"),
)


def is_shamela_biblio_card(text: str, fm_meta: Optional[Dict[str, str]] = None) -> bool:
    """Return True if a note/record is a Shamela bibliographic metadata card or frontmatter page."""
    if fm_meta:
        if str(fm_meta.get("is_frontmatter") or "").strip().lower() in ("true", "1", "yes"):
            return True
    sample = (text or "")[:1200]
    if not sample.strip():
        return False
    if _SHAMELA_BIBLIO_CARD_RE.search(sample):
        # Confirm it's predominantly a biblio card / metadata snippet rather than long author matn
        field_hits = sum(1 for pat in _SHAMELA_BIBLIO_FIELD_PATTERNS if pat.search(sample))
        if field_hits >= 2 or "ترقيم الكتاب" in sample or "بطاقة الكتاب" in sample:
            return True
    field_hits = sum(1 for pat in _SHAMELA_BIBLIO_FIELD_PATTERNS if pat.search(sample))
    return field_hits >= 3


def select_best_rerank_window(
    query: str,
    text: str,
    *,
    window_chars: int = 800,
    overlap_chars: int = 150,
) -> str:
    """Select the highest-relevance ~800-char sub-window of a long note before cross-encoder reranking."""
    clean_text = strip_tashkil(str(text or "")).strip()
    if len(clean_text) <= window_chars:
        return clean_text

    q_norm = re.sub(r"[إأآٱ]", "ا", strip_tashkil(str(query or "")).replace("ى", "ي"))
    q_tokens = {
        tok
        for tok in re.findall(r"[\u0621-\u064A0-9A-Za-z]{2,}", q_norm)
        if len(tok) >= 2
    }
    stride = max(120, window_chars - overlap_chars)
    windows: List[str] = []
    pos = 0
    n = len(clean_text)
    while pos < n:
        end = min(n, pos + window_chars)
        if end < n:
            sp = clean_text.rfind(" ", pos + int(window_chars * 0.6), end)
            if sp > pos:
                end = sp
        win = clean_text[pos:end].strip()
        if win:
            windows.append(win)
        if end >= n:
            break
        pos += stride

    if not windows:
        return clean_text[:window_chars]
    if not q_tokens:
        return windows[0]

    best_win = windows[0]
    best_score = -1.0
    for idx, win in enumerate(windows):
        w_norm = re.sub(r"[إأآٱ]", "ا", win.replace("ى", "ي"))
        w_toks = set(re.findall(r"[\u0621-\u064A0-9A-Za-z]{2,}", w_norm))
        overlap = len(q_tokens & w_toks)
        # Substring bonus for morphological variants (e.g. النظم matching نظم)
        sub_bonus = sum(0.35 for qt in q_tokens if qt in w_norm)
        score = float(overlap) + sub_bonus - (idx * 0.001)
        if score > best_score:
            best_score = score
            best_win = win
    return best_win


def _clean_vault_note_path(path: Path, base_dir: Optional[Path] = None) -> str:
    """Return clean vault-relative markdown path (stripping internal `_unzipped/<archive>/` prefix)."""
    rel = path.relative_to(base_dir).as_posix() if base_dir is not None else path.name
    parts = rel.split("/")
    if len(parts) >= 3 and parts[0] == "_unzipped":
        return "/".join(parts[2:])
    return rel


def _ensure_hf_model_downloaded_with_heartbeat(
    model_id: str,
    hf_cache_dir: Path,
    report_progress: Optional[Callable[[Optional[int], str], Any]] = None,
    pct: int = 32,
    heartbeat_interval_sec: float = 30.0,
) -> Optional[Path]:
    """Pre-download an uncached HF model with periodic heartbeats so 600s watchdogs never starve."""
    import threading
    import time

    hub_dir = hf_cache_dir / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    slug = "models--" + model_id.replace("/", "--")
    snaps_dir = hub_dir / slug / "snapshots"
    if snaps_dir.exists():
        for snap in sorted(snaps_dir.iterdir(), reverse=True):
            if snap.is_dir() and any(snap.glob("*.safetensors")) and (snap / "config.json").exists():
                return snap

    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except Exception:
        return None

    stop_evt = threading.Event()
    t0 = time.monotonic()

    def _hb_loop() -> None:
        while not stop_evt.wait(max(0.05, heartbeat_interval_sec)):
            if callable(report_progress):
                try:
                    report_progress(
                        pct,
                        f"Mengunduh model HuggingFace '{model_id}' ({int(time.monotonic() - t0)}s)...",
                    )
                except Exception:
                    pass

    hb_t = threading.Thread(target=_hb_loop, daemon=True)
    hb_t.start()
    try:
        if callable(report_progress):
            report_progress(pct, f"Pre-download model HuggingFace '{model_id}' ke cache lokal...")
        local_path = snapshot_download(
            repo_id=model_id,
            cache_dir=str(hub_dir),
            token=os.environ.get("HF_TOKEN") or None,
        )
        return Path(local_path)
    except Exception:
        return None
    finally:
        stop_evt.set()
        hb_t.join(timeout=1.0)


def format_arabic_citation(record: Dict[str, Any]) -> str:
    """Format a standardized Arabic verbatim citation as [الكتاب، ج / ص]."""
    book = str(
        record.get("book_title")
        or record.get("title")
        or record.get("book_name")
        or record.get("book_id")
        or record.get("doc_id")
        or "مصدر غير مسمى"
    ).strip()

    raw_cit = str(record.get("citation") or "").strip()
    vol = record.get("juz") or record.get("vol") or record.get("volume") or record.get("part")
    page = record.get("page") or record.get("page_num") or record.get("page_id")

    if vol is not None and str(vol).strip() and page is not None and str(page).strip():
        return f"[{book}، ج {vol} / ص {page}]"
    if page is not None and str(page).strip():
        return f"[{book}، ص {page}]"
    if raw_cit:
        inner = raw_cit.strip("[]")
        if book and book not in inner:
            return f"[{book}، {inner}]"
        return f"[{inner}]"
    return f"[{book}]"


def _read_parquet_rows(path: Path) -> List[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        return pq.read_table(str(path)).to_pylist()
    except Exception:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        return pl.read_parquet(str(path)).to_dicts()
    except Exception:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        return pd.read_parquet(str(path)).to_dict(orient="records")
    except Exception:
        return []


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _strip_obsidian_boilerplate(body: str) -> str:
    """Remove Colab-Hub Obsidian navigation headers, leading section title, and related-links footer."""
    for marker in ("\n---\n## Bagian Terkait di Buku Lain", "\n## Bagian Terkait di Buku Lain"):
        if marker in body:
            body = body.split(marker, 1)[0]
    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    if lines and lines[0].lstrip().startswith("> Navigasi:"):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    return "\n".join(lines).strip()


def _parse_markdown_records(path: Path, *, base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Parse book_*.md or Obsidian vault markdown notes into queryable passage records."""
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []

    fm_meta: Dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            fm, body = parts[1], parts[2].strip()
            for line in fm.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                fm_meta[k.strip()] = val.strip()

    book_title = fm_meta.get("book_title") or fm_meta.get("title") or path.stem
    page_re = re.compile(r"\[ج\s*(\d+)\s*/\s*ص\s*(\d+)\]")
    note_stem = path.stem
    note_path = _clean_vault_note_path(path, base_dir=base_dir)

    # Colab-Hub Obsidian vault section note: emit 1 clean section record aligned 1:1 with embeddings.npz source_hash
    if fm_meta.get("generated_by") == "colab-hub":
        clean_body = _strip_obsidian_boilerplate(body)
        if len(clean_body) < 12 or is_shamela_biblio_card(clean_body, fm_meta):
            return []
        m = page_re.search(clean_body) or page_re.search(fm_meta.get("section_title", ""))
        juz = int(m.group(1)) if m else None
        try:
            fallback_page = int(fm_meta.get("section_index") or "1")
        except ValueError:
            fallback_page = 1
        page = int(m.group(2)) if m else fallback_page
        sha = fm_meta.get("source_hash") or hashlib.sha256(clean_body.encode("utf-8")).hexdigest()
        return [
            {
                "book_id": fm_meta.get("book_slug") or path.stem,
                "book_title": book_title,
                "author": fm_meta.get("author", ""),
                "juz": juz,
                "page": page,
                "citation": m.group(0) if m else f"{path.stem}#{fallback_page}",
                "note_path": note_path,
                "note_stem": note_stem,
                "text": clean_body,
                "content_sha256": sha,
            }
        ]

    # Generic markdown fallback: strip any Obsidian boilerplate & heading-only lines
    clean_body = _strip_obsidian_boilerplate(body)
    if is_shamela_biblio_card(clean_body, fm_meta):
        return []
    chunks = [
        b.strip()
        for b in re.split(r"\n\s*\n+", clean_body)
        if len(b.strip()) >= 12
        and not b.strip().startswith("> Navigasi:")
        and not re.fullmatch(r"#{1,6}\s+[^\n]+", b.strip())
        and not is_shamela_biblio_card(b.strip())
    ]
    records: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        m = page_re.search(chunk)
        juz = int(m.group(1)) if m else None
        page = int(m.group(2)) if m else idx
        records.append(
            {
                "book_id": path.stem,
                "book_title": book_title,
                "juz": juz,
                "page": page,
                "citation": m.group(0) if m else f"{path.stem}#{idx}",
                "note_path": note_path,
                "note_stem": note_stem,
                "text": chunk,
                "content_sha256": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
            }
        )
    return records


def load_metadata_records(input_dir: Path) -> List[Dict[str, Any]]:
    """Load passage metadata from results.parquet, corpus.jsonl, or markdown notes."""
    if not input_dir.exists():
        return []

    # Priority 1: results.parquet (direct companion to lab_morphology_semantics semantic.index)
    parquet_files = sorted(
        (p for p in input_dir.rglob("*.parquet") if p.is_file()),
        key=lambda p: (0 if p.name == "results.parquet" else 1, p.relative_to(input_dir).as_posix()),
    )
    for pf in parquet_files:
        rows = _read_parquet_rows(pf)
        normalized = _normalize_metadata_rows(rows, fallback_book=pf.stem)
        if normalized:
            return normalized

    # Priority 2: corpus.jsonl / partial_*.jsonl
    jsonl_files = sorted(
        (p for p in input_dir.rglob("*.jsonl") if p.is_file()),
        key=lambda p: (0 if p.name == "corpus.jsonl" else 1, p.relative_to(input_dir).as_posix()),
    )
    all_jsonl: List[Dict[str, Any]] = []
    for jf in jsonl_files:
        all_jsonl.extend(_normalize_metadata_rows(_read_jsonl_rows(jf), fallback_book=jf.stem))
    if all_jsonl:
        return all_jsonl

    # Priority 3: Markdown notes (book_*.md or Obsidian vault notes)
    md_files = sorted(
        p
        for p in input_dir.rglob("*.md")
        if p.is_file()
        and p.name not in ("SUMMARY_FOR_GEMINI.md", "README.md", "query_results.md")
        and not p.name.startswith("00_")
        and not p.name.startswith("_Peta_")
        and "02_Peta_Tema" not in p.parts
    )
    md_records: List[Dict[str, Any]] = []
    for mf in md_files:
        md_records.extend(_parse_markdown_records(mf, base_dir=input_dir))
    return md_records


def _extract_vault_zips(input_dir: Path) -> int:
    """Safely extract any .zip vault archives in input_dir (with Zip Slip protection)."""
    extracted_count = 0
    if not input_dir.exists():
        return 0
    out_root = input_dir / "_unzipped"
    for zp in sorted(input_dir.rglob("*.zip")):
        if not zp.is_file() or "_unzipped" in zp.parts:
            continue
        dest = out_root / zp.stem
        if dest.exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest.resolve()
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel = Path(member.filename)
                    if rel.is_absolute() or ".." in rel.parts:
                        continue
                    target = (dest / rel).resolve()
                    if not target.is_relative_to(dest_resolved):
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(target, "wb") as dst:
                        dst.write(src.read())
            extracted_count += 1
        except (zipfile.BadZipFile, OSError):
            continue
    return extracted_count


_CITATION_PARSE_RE = re.compile(
    r"\[(?:(?P<title>[^،\[\]]+)\s*[،,]\s*)?(?:ج\s*(?P<juz>\d+)\s*/\s*)?ص\s*(?P<page>\d+)\]"
)


def _normalize_metadata_rows(rows: List[Dict[str, Any]], fallback_book: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, rec in enumerate(rows, start=1):
        if bool(rec.get("is_frontmatter")):
            continue
        text = str(rec.get("text") or rec.get("body") or rec.get("content") or "").strip()
        if not text or is_shamela_biblio_card(text):
            continue
        book_id = str(rec.get("book_id") or rec.get("doc_id") or rec.get("book_slug") or fallback_book)
        raw_title = str(rec.get("book_title") or rec.get("title") or "").strip()
        juz = rec.get("juz") if rec.get("juz") is not None else (rec.get("vol") if rec.get("vol") is not None else rec.get("volume"))
        page = rec.get("page") if rec.get("page") is not None else (rec.get("page_num") if rec.get("page_num") is not None else rec.get("page_id"))
        citation = rec.get("citation")
        if citation and (not raw_title or raw_title.isdigit() or juz is None or page is None):
            cm = _CITATION_PARSE_RE.search(str(citation))
            if cm:
                if (not raw_title or raw_title.isdigit()) and cm.group("title"):
                    raw_title = cm.group("title").strip()
                if juz is None and cm.group("juz"):
                    juz = int(cm.group("juz"))
                if page is None and cm.group("page"):
                    page = int(cm.group("page"))
        book_title = raw_title or book_id
        note_path = str(rec.get("note_path") or "")
        note_stem = str(rec.get("note_stem") or (Path(note_path).stem if note_path else ""))
        item = {
            "row_index": len(out),
            "book_id": book_id,
            "book_title": book_title,
            "author": str(rec.get("author") or ""),
            "death_ah": rec.get("death_ah"),
            "juz": juz,
            "page": page if page is not None else idx,
            "citation": citation,
            "century_h": rec.get("century_h"),
            "note_path": note_path or None,
            "note_stem": note_stem or None,
            "text": text,
            "content_sha256": str(
                rec.get("content_sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest()
            ),
        }
        item["formatted_citation"] = format_arabic_citation(item)
        out.append(item)
    return out


def discover_semantic_assets(input_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate semantic.index (FAISS) and embeddings.npz (Obsidian cache) in input_dir."""
    faiss_index: Optional[Path] = None
    npz_cache: Optional[Path] = None
    if input_dir.exists():
        for p in sorted(input_dir.rglob("semantic.index")):
            if p.is_file():
                faiss_index = p
                break
        for p in sorted(input_dir.rglob("*.npz")):
            if p.is_file() and ("embedding" in p.name.lower() or p.parent.name == ".colab_hub"):
                npz_cache = p
                break
    return {"faiss_index": faiss_index, "npz_cache": npz_cache}


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _load_npz_vectors(
    npz_path: Path,
    records: List[Dict[str, Any]],
    *,
    expected_model: Optional[str] = None,
    expected_dim: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]], str]:
    """Load L2-normalized vectors from Obsidian embeddings.npz; return (None, records, reason) if model/dim mismatched."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "embedding_model" in data.files:
            cached_model = str(data["embedding_model"].item())
        elif "model_name" in data.files:
            cached_model = str(data["model_name"].item())
        else:
            cached_model = ""
        if expected_model and cached_model != expected_model:
            return None, records, f"model_mismatch(cached={cached_model or 'unknown'}!=expected={expected_model})"

        keys = [str(k) for k in data["keys"]]
        vecs = _l2_normalize(np.asarray(data["vectors"], dtype=np.float32))
    if expected_dim is not None and vecs.ndim == 2 and vecs.shape[0] > 0 and int(vecs.shape[1]) != int(expected_dim):
        return None, records, f"dim_mismatch(cached={vecs.shape[1]}!=expected={expected_dim})"

    key_to_vec = {k: v for k, v in zip(keys, vecs)}
    aligned_vecs: List[np.ndarray] = []
    aligned_recs: List[Dict[str, Any]] = []
    for rec in records:
        sha = rec.get("content_sha256", "")
        if sha in key_to_vec:
            aligned_vecs.append(key_to_vec[sha])
            aligned_recs.append(rec)

    if aligned_vecs:
        return np.stack(aligned_vecs, axis=0), aligned_recs, "ok"
    if len(records) == len(vecs):
        return vecs, records, "ok"
    return None, records, f"key_mismatch(records={len(records)}!=npz={len(vecs)})"


_WORKER_SCRIPT = r'''
import gc
import json
import os
import sys
from pathlib import Path
import numpy as np

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mode = cfg["mode"]
hf_root = Path(cfg["hf_cache_dir"])
hub_dir = hf_root / "hub"
hub_dir.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(hf_root)
os.environ["HF_HUB_CACHE"] = str(hub_dir)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(hf_root)
os.environ.pop("TRANSFORMERS_CACHE", None)


def _resolve_local_model_path(model_id: str, cache_root: Path):
    """Resolve an HF repo ID to a local cached snapshot directory (searching both root/hub and root)."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        return cleaned, False
    direct = Path(cleaned)
    if direct.is_dir() and (direct / "config.json").is_file():
        return str(direct), True
    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    hf_folder = f"models--{parts[-2]}--{parts[-1]}" if len(parts) >= 2 else f"models--{parts[0]}"
    for base in (cache_root / "hub" / hf_folder, cache_root / hf_folder):
        if not base.is_dir():
            continue
        if (base / "config.json").is_file():
            return str(base), True
        refs_main = base / "refs" / "main"
        if refs_main.is_file():
            rev = refs_main.read_text(encoding="utf-8").strip()
            snap = base / "snapshots" / rev
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap), True
        snaps_dir = base / "snapshots"
        if snaps_dir.is_dir():
            for snap in sorted(snaps_dir.iterdir(), reverse=True):
                if snap.is_dir() and (snap / "config.json").is_file():
                    return str(snap), True
    return cleaned, False


if mode == "embed":
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    truncate_dim = int(cfg.get("truncate_dim") or 1024)
    resolved_model, is_local = _resolve_local_model_path(cfg["model_name"], hf_root)
    if is_local:
        os.environ["HF_HUB_OFFLINE"] = "1"
    st_kwargs = {
        "device": device,
        "truncate_dim": truncate_dim,
        "tokenizer_kwargs": {"padding_side": "left"},
        "local_files_only": is_local,
    }
    if device == "cuda":
        st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    model = SentenceTransformer(resolved_model, **st_kwargs)
    texts = cfg["texts"]
    is_query = bool(cfg.get("is_query", False))
    vecs = None
    try:
        for bs in (32, 16, 8, 4, 1):
            try:
                enc_kwargs = {
                    "batch_size": bs,
                    "normalize_embeddings": True,
                    "show_progress_bar": False,
                    "convert_to_numpy": True,
                }
                if is_query:
                    enc_kwargs["prompt_name"] = "query"
                try:
                    vecs = model.encode(texts, **enc_kwargs)
                except (TypeError, ValueError):
                    enc_kwargs.pop("prompt_name", None)
                    vecs = model.encode(texts, **enc_kwargs)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                    torch.cuda.empty_cache()
                    continue
                raise
        np.save(cfg["out_npy"], np.asarray(vecs, dtype=np.float32))
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

elif mode == "rerank":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_model, is_local = _resolve_local_model_path(cfg["model_name"], hf_root)
    if is_local:
        os.environ["HF_HUB_OFFLINE"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(resolved_model, padding_side="left", local_files_only=is_local)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(resolved_model, torch_dtype=dtype, local_files_only=is_local).to(device).eval()

    token_false_id = tokenizer.convert_tokens_to_ids("no")
    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    prefix = (
        '<|im_start|>system\n'
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    instruction = "Given a Classical Arabic research query, retrieve relevant passages that answer the query"
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
    max_len = 2048

    pairs = cfg["pairs"]
    formatted = [
        f"<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {d}"
        for q, d in pairs
    ]

    scores = []
    try:
        idx = 0
        bs = 8 if device == "cuda" else 4
        while idx < len(formatted):
            batch_txt = formatted[idx : idx + bs]
            try:
                enc = tokenizer(
                    batch_txt,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=max_len - len(prefix_tokens) - len(suffix_tokens),
                )
                for i in range(len(enc["input_ids"])):
                    enc["input_ids"][i] = prefix_tokens + enc["input_ids"][i] + suffix_tokens
                padded = tokenizer.pad(enc, padding=True, return_tensors="pt", max_length=max_len)
                padded = {k: v.to(device) for k, v in padded.items()}
                with torch.inference_mode():
                    logits = model(**padded).logits[:, -1, :]
                    true_vec = logits[:, token_true_id]
                    false_vec = logits[:, token_false_id]
                    stacked = torch.stack([false_vec, true_vec], dim=1).float()
                    probs = torch.nn.functional.log_softmax(stacked, dim=1)[:, 1].exp()
                    scores.extend([float(x) for x in probs.cpu().tolist()])
                idx += len(batch_txt)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                raise
        Path(cfg["out_json"]).write_text(json.dumps(scores), encoding="utf-8")
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

elif mode == "faiss_search":
    import faiss

    index = faiss.read_index(cfg["index_path"])
    q_vecs = np.load(cfg["queries_npy"]).astype(np.float32)
    scores, indices = index.search(q_vecs, int(cfg["top_k"]))
    Path(cfg["out_json"]).write_text(
        json.dumps({"scores": scores.tolist(), "indices": indices.tolist()}),
        encoding="utf-8",
    )
'''


def _release_cuda_memory() -> None:
    """Force Python GC and CUDA cache flush between embedding and reranker phases (anti-OOM T4 guard)."""
    import gc

    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_isolated_worker(py_bin: Path, payload: Dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "worker.py"
        cfg_json = tdir / "cfg.json"
        worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")
        cfg_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        env = build_isolated_hf_env(Path(payload["hf_cache_dir"])) if payload.get("hf_cache_dir") else None
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"query_semantic_index worker ({payload['mode']}) gagal:\n{tail}")


def _ensure_query_venv() -> Path:
    constraints = Path("/tmp/colab_hub/recipes/constraints/query_semantic_index.txt")
    if not constraints.exists():
        constraints = Path(__file__).resolve().parent / "constraints" / "query_semantic_index.txt"
    return ensure_recipe_venv(
        "query_semantic_index",
        packages=["transformers", "sentence-transformers", "accelerate", "faiss-cpu", "polars", "pyarrow"],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )


def _embed_texts(
    texts: List[str],
    model_name: str,
    hf_cache_dir: Path,
    *,
    is_query: bool = False,
    truncate_dim: int = DEFAULT_EMBEDDING_DIM,
) -> np.ndarray:
    py_bin = _ensure_query_venv()
    with tempfile.TemporaryDirectory() as td:
        out_npy = Path(td) / "vecs.npy"
        _run_isolated_worker(
            py_bin,
            {
                "mode": "embed",
                "model_name": model_name,
                "hf_cache_dir": str(hf_cache_dir),
                "texts": texts,
                "is_query": bool(is_query),
                "truncate_dim": int(truncate_dim),
                "out_npy": str(out_npy),
            },
        )
        return _l2_normalize(np.load(out_npy))


def _rerank_pairs(pairs: List[Tuple[str, str]], model_name: str, hf_cache_dir: Path) -> List[float]:
    if not pairs:
        return []
    py_bin = _ensure_query_venv()
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "scores.json"
        _run_isolated_worker(
            py_bin,
            {
                "mode": "rerank",
                "model_name": model_name,
                "hf_cache_dir": str(hf_cache_dir),
                "pairs": [[q, d] for q, d in pairs],
                "out_json": str(out_json),
            },
        )
        return [float(x) for x in json.loads(out_json.read_text(encoding="utf-8"))]


def _search_faiss_index(
    index_path: Path, query_vecs: np.ndarray, top_k: int, hf_cache_dir: Path
) -> Tuple[List[List[float]], List[List[int]]]:
    try:
        import faiss  # type: ignore[import-not-found]

        index = faiss.read_index(str(index_path))
        scores, indices = index.search(query_vecs.astype(np.float32), top_k)
        return scores.tolist(), indices.tolist()
    except Exception:
        py_bin = _ensure_query_venv()
        with tempfile.TemporaryDirectory() as td:
            q_npy = Path(td) / "q.npy"
            out_json = Path(td) / "res.json"
            np.save(q_npy, query_vecs.astype(np.float32))
            _run_isolated_worker(
                py_bin,
                {
                    "mode": "faiss_search",
                    "hf_cache_dir": str(hf_cache_dir),
                    "index_path": str(index_path),
                    "queries_npy": str(q_npy),
                    "top_k": top_k,
                    "out_json": str(out_json),
                },
            )
            data = json.loads(out_json.read_text(encoding="utf-8"))
            return data["scores"], data["indices"]


def render_query_results_markdown(
    results: List[Dict[str, Any]],
    group_by_book: bool = True,
    use_reranker: bool = True,
) -> str:
    """Render verbatim Arabic search results with [الكتاب، ج / ص] citations and scores."""
    lines: List[str] = ["# Semantic Index Query Results", ""]
    for q_idx, entry in enumerate(results, start=1):
        query_text = entry["query"]
        hits = entry.get("hits") or []
        lines.append(f"## Query {q_idx}: {query_text}")
        lines.append(f"- Matches returned: **{len(hits)}** | Reranker: `{use_reranker}`")
        lines.append("")
        if not hits:
            lines.append("_Tidak ditemukan kutipan yang relevan._")
            lines.append("")
            continue

        if group_by_book:
            grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for h in hits:
                grouped[str(h.get("book_title") or h.get("book_id") or "Unknown")].append(h)
            for book_name, book_hits in grouped.items():
                lines.append(f"### {book_name} ({len(book_hits)})")
                for h in book_hits:
                    score_txt = f"sim={h['similarity_score']:.4f}"
                    if h.get("rerank_score") is not None:
                        score_txt += f", rerank={h['rerank_score']:.4f}"
                    display_cit = h.get("wikilink") or h["formatted_citation"]
                    path_suffix = f" (`{h['note_path']}`)" if h.get("note_path") else ""
                    quoted = str(h["text"]).replace("\r\n", "\n").replace("\n", "\n  > ")
                    lines.append(f"- **{display_cit}**{path_suffix} ({score_txt})")
                    lines.append(f"  > {quoted}")
                lines.append("")
        else:
            for rank, h in enumerate(hits, start=1):
                score_txt = f"sim={h['similarity_score']:.4f}"
                if h.get("rerank_score") is not None:
                    score_txt += f", rerank={h['rerank_score']:.4f}"
                display_cit = h.get("wikilink") or h["formatted_citation"]
                path_suffix = f" (`{h['note_path']}`)" if h.get("note_path") else ""
                quoted = str(h["text"]).replace("\r\n", "\n").replace("\n", "\n   > ")
                lines.append(f"{rank}. **{display_cit}**{path_suffix} ({score_txt})")
                lines.append(f"   > {quoted}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_semantic_queries(
    *,
    queries: List[str],
    records: List[Dict[str, Any]],
    faiss_index_path: Optional[Path] = None,
    npz_cache_path: Optional[Path] = None,
    top_k: int = DEFAULT_TOP_K,
    use_reranker: bool = True,
    group_by_book: bool = True,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    hf_cache_dir: Optional[Path] = None,
    embed_fn: Optional[Callable[[List[str], str, Path], np.ndarray]] = None,
    rerank_fn: Optional[Callable[[List[Tuple[str, str]], str, Path], List[float]]] = None,
) -> Dict[str, Any]:
    """Execute dense retrieval (FAISS / embeddings.npz / on-the-fly Qwen3-Embedding-4B) + optional Qwen3-Reranker-4B."""
    cache_dir = hf_cache_dir or Path(tempfile.gettempdir()) / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    do_embed = embed_fn or _embed_texts
    do_rerank = rerank_fn or _rerank_pairs

    def _call_embed(texts_in: List[str], *, is_query: bool) -> np.ndarray:
        import inspect

        if "is_query" in inspect.signature(do_embed).parameters:
            return _l2_normalize(do_embed(texts_in, embedding_model, cache_dir, is_query=is_query))
        return _l2_normalize(do_embed(texts_in, embedding_model, cache_dir))

    query_vecs = _call_embed(queries, is_query=True)
    fetch_k = min(max(top_k * 3 if use_reranker else top_k, top_k), max(1, len(records)))

    backend_used = "on_the_fly_numpy"
    raw_scores: List[List[float]] = []
    raw_indices: List[List[int]] = []
    reembed_reason: Optional[str] = None

    if faiss_index_path is not None and faiss_index_path.exists():
        backend_used = "faiss_semantic_index"
        raw_scores, raw_indices = _search_faiss_index(faiss_index_path, query_vecs, fetch_k, cache_dir)
    elif npz_cache_path is not None and npz_cache_path.exists():
        doc_vecs, aligned_records, load_status = _load_npz_vectors(
            npz_cache_path,
            records,
            expected_model=embedding_model,
            expected_dim=int(query_vecs.shape[1]) if query_vecs.ndim == 2 else None,
        )
        if doc_vecs is not None:
            backend_used = "obsidian_embeddings_npz"
            records = aligned_records
            fetch_k = min(fetch_k, max(1, len(records)))
            sims = query_vecs @ doc_vecs.T
            for qi in range(len(queries)):
                order = np.argsort(-sims[qi])[:fetch_k]
                raw_indices.append([int(i) for i in order])
                raw_scores.append([float(sims[qi, i]) for i in order])
        else:
            # Stale vault cache (e.g. legacy BAAI/bge-m3): auto re-embed with active embedding_model
            reembed_reason = load_status
            backend_used = "on_the_fly_reembedded"
            doc_vecs = _call_embed([r["text"][:2000] for r in records], is_query=False)
            sims = query_vecs @ doc_vecs.T
            for qi in range(len(queries)):
                order = np.argsort(-sims[qi])[:fetch_k]
                raw_indices.append([int(i) for i in order])
                raw_scores.append([float(sims[qi, i]) for i in order])
    else:
        doc_vecs = _call_embed([r["text"][:2000] for r in records], is_query=False)
        sims = query_vecs @ doc_vecs.T
        for qi in range(len(queries)):
            order = np.argsort(-sims[qi])[:fetch_k]
            raw_indices.append([int(i) for i in order])
            raw_scores.append([float(sims[qi, i]) for i in order])

    # Guard anti-OOM T4: ensure embedding VRAM is released before loading reranker
    if use_reranker:
        _release_cuda_memory()

    # Build candidate lists for all queries first, then run reranker in a single batched pass
    per_query_candidates: List[List[Dict[str, Any]]] = []
    all_rerank_pairs: List[Tuple[str, str]] = []
    rerank_slices: List[Tuple[int, int]] = []
    for qi, q_text in enumerate(queries):
        candidates: List[Dict[str, Any]] = []
        seen_idx: set[int] = set()
        for sim_score, doc_idx in zip(raw_scores[qi], raw_indices[qi]):
            if doc_idx < 0 or doc_idx >= len(records) or doc_idx in seen_idx:
                continue
            seen_idx.add(doc_idx)
            rec = records[doc_idx]
            fmt_cit = rec.get("formatted_citation") or format_arabic_citation(rec)
            n_path = rec.get("note_path")
            n_stem = rec.get("note_stem") or (Path(str(n_path)).stem if n_path else None)
            wikilink = f"[[{n_stem}|{fmt_cit}]]" if n_stem else None
            candidates.append(
                {
                    "doc_index": doc_idx,
                    "book_id": rec["book_id"],
                    "book_title": rec["book_title"],
                    "juz": rec.get("juz"),
                    "page": rec.get("page"),
                    "formatted_citation": fmt_cit,
                    "note_path": n_path,
                    "wikilink": wikilink,
                    "text": rec["text"],
                    "similarity_score": round(float(sim_score), 6),
                    "rerank_score": None,
                }
            )
        per_query_candidates.append(candidates)
        start_pos = len(all_rerank_pairs)
        if use_reranker and candidates:
            q_norm = strip_tashkil(q_text)
            for c in candidates:
                best_win = select_best_rerank_window(q_norm, c["text"], window_chars=800, overlap_chars=150)
                all_rerank_pairs.append((q_norm, best_win))
        rerank_slices.append((start_pos, len(all_rerank_pairs)))

    all_rr_scores: List[float] = []
    if use_reranker and all_rerank_pairs:
        all_rr_scores = do_rerank(all_rerank_pairs, reranker_model, cache_dir)

    query_entries: List[Dict[str, Any]] = []
    for qi, q_text in enumerate(queries):
        candidates = per_query_candidates[qi]
        start_pos, end_pos = rerank_slices[qi]
        if use_reranker and candidates and end_pos > start_pos:
            rr_scores = all_rr_scores[start_pos:end_pos]
            for c, rr in zip(candidates, rr_scores):
                c["rerank_score"] = round(float(rr), 6)
            candidates.sort(key=lambda c: (c["rerank_score"], c["similarity_score"]), reverse=True)
        else:
            candidates.sort(key=lambda c: c["similarity_score"], reverse=True)

        top_hits = candidates[:top_k]
        grouped_hits: Optional[Dict[str, List[Dict[str, Any]]]] = None
        if group_by_book:
            grouped_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for rank, h in enumerate(top_hits, start=1):
                grouped_map[str(h["book_title"])].append(
                    {
                        "doc_index": h["doc_index"],
                        "hit_rank": rank,
                        "formatted_citation": h["formatted_citation"],
                        "note_path": h.get("note_path"),
                        "wikilink": h.get("wikilink"),
                        "similarity_score": h["similarity_score"],
                        "rerank_score": h["rerank_score"],
                    }
                )
            grouped_hits = dict(grouped_map)

        entry: Dict[str, Any] = {
            "query": q_text,
            "hit_count": len(top_hits),
            "hits": top_hits,
        }
        if grouped_hits is not None:
            entry["grouped_by_book"] = grouped_hits
        query_entries.append(entry)

    return {
        "backend": backend_used,
        "embedding_model": embedding_model,
        "reranker_model": reranker_model if use_reranker else None,
        "top_k": top_k,
        "use_reranker": use_reranker,
        "group_by_book": group_by_book,
        "total_passages_indexed": len(records),
        "queries": query_entries,
    }


def run(ctx: Any) -> None:
    raw_queries = ctx.params.get("queries")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("Parameter 'queries' wajib berupa array berisi 1-30 pertanyaan/konsep riset.")
    queries = [str(q).strip() for q in raw_queries if isinstance(q, str) and q.strip()]
    if not queries or len(queries) > MAX_QUERIES:
        raise ValueError(f"Jumlah queries harus antara 1 sampai {MAX_QUERIES}.")

    top_k = max(1, min(MAX_TOP_K, int(ctx.params.get("top_k") or DEFAULT_TOP_K)))
    use_reranker = bool(ctx.params.get("use_reranker", True))
    group_by_book = bool(ctx.params.get("group_by_book", True))
    embedding_model = str(ctx.params.get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()
    reranker_model = str(ctx.params.get("reranker_model") or DEFAULT_RERANKER_MODEL).strip()

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(10, "Memindai semantic.index dan metadata korpus dari drive_input...")
    records = load_metadata_records(ctx.input_dir)
    assets = discover_semantic_assets(ctx.input_dir)
    if not records or (not assets["faiss_index"] and not assets["npz_cache"]):
        if _extract_vault_zips(ctx.input_dir) > 0:
            records = load_metadata_records(ctx.input_dir)
            assets = discover_semantic_assets(ctx.input_dir)
    if (
        not records
        and getattr(ctx, "drive_io", None)
        and getattr(ctx, "drive_input", None)
        and hasattr(ctx.drive_io, "download_folder_recursive")
    ):
        try:
            ctx.drive_io.download_folder_recursive(str(ctx.drive_input), ctx.input_dir / "_recursive")
            records = load_metadata_records(ctx.input_dir)
            assets = discover_semantic_assets(ctx.input_dir)
        except Exception:
            pass
    if not records:
        raise FileNotFoundError(
            "Tidak ada metadata korpus (results.parquet, corpus.jsonl, atau catatan .md) di drive_input."
        )

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_hit = False
    rerank_cache_hit = False
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        emb_bundle = hf_model_bundle_name(embedding_model)
        rerank_bundle = hf_model_bundle_name(reranker_model)
        ctx.report_progress(22, f"Menyinkronkan cache {emb_bundle} (.tar.zst) dari Drive...")
        if hasattr(ctx.drive_io, "sync_hf_model_cache"):
            emb_cache_hit = bool(ctx.drive_io.sync_hf_model_cache(embedding_model, hf_cache_dir))
            if use_reranker:
                rerank_cache_hit = bool(ctx.drive_io.sync_hf_model_cache(reranker_model, hf_cache_dir))
        else:
            emb_cache_hit = bool(ctx.drive_io.sync_cache_bundle(emb_bundle, hf_cache_dir))
            if use_reranker:
                rerank_cache_hit = bool(ctx.drive_io.sync_cache_bundle(rerank_bundle, hf_cache_dir))

    if not emb_cache_hit:
        _ensure_hf_model_downloaded_with_heartbeat(
            embedding_model,
            hf_cache_dir,
            report_progress=ctx.report_progress,
            pct=30,
        )
    if use_reranker and not rerank_cache_hit:
        _ensure_hf_model_downloaded_with_heartbeat(
            reranker_model,
            hf_cache_dir,
            report_progress=ctx.report_progress,
            pct=38,
        )

    ctx.report_progress(45, f"Menjalankan {len(queries)} query semantik (top_k={top_k}, reranker={use_reranker})...")
    result = run_semantic_queries(
        queries=queries,
        records=records,
        faiss_index_path=assets["faiss_index"],
        npz_cache_path=assets["npz_cache"],
        top_k=top_k,
        use_reranker=use_reranker,
        group_by_book=group_by_book,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        hf_cache_dir=hf_cache_dir,
    )

    ctx.report_progress(85, "Menyusun laporan hasil query semantik...")
    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "query_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_text = render_query_results_markdown(
        result["queries"],
        group_by_book=group_by_book,
        use_reranker=use_reranker,
    )
    (out_dir / "query_results.md").write_text(md_text, encoding="utf-8")

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None) and hf_cache_dir.exists():
        if hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
            if not emb_cache_hit:
                ctx.drive_io.upload_hf_model_cache_atomic(
                    embedding_model,
                    hf_cache_dir,
                    on_heartbeat=lambda msg: ctx.report_progress(90, msg),
                )
            if use_reranker and not rerank_cache_hit:
                ctx.drive_io.upload_hf_model_cache_atomic(
                    reranker_model,
                    hf_cache_dir,
                    on_heartbeat=lambda msg: ctx.report_progress(92, msg),
                )
        elif use_reranker and not rerank_cache_hit:
            ctx.drive_io.upload_cache_bundle_atomic(
                hf_model_bundle_name(reranker_model),
                hf_cache_dir,
                on_heartbeat=lambda msg: ctx.report_progress(92, msg),
            )

    highlights: List[str] = [
        f"Backend retrieval: `{result['backend']}` ({result['total_passages_indexed']} passages indexed).",
        f"Executed {len(queries)} queries with `top_k={top_k}`, `use_reranker={use_reranker}`, `group_by_book={group_by_book}`.",
    ]
    for q_entry in result["queries"][:5]:
        if q_entry["hits"]:
            top_h = q_entry["hits"][0]
            sc = top_h["rerank_score"] if top_h["rerank_score"] is not None else top_h["similarity_score"]
            highlights.append(
                f"Query `{q_entry['query'][:60]}` -> top hit {top_h['formatted_citation']} (score={sc:.4f})."
            )

    write_summary_markdown(
        out_dir,
        title="Semantic Index Query Results (Zone 3 Turats)",
        metadata={
            "backend": result["backend"],
            "queries_count": len(queries),
            "top_k": top_k,
            "use_reranker": use_reranker,
            "group_by_book": group_by_book,
            "embedding_model": embedding_model,
            "reranker_model": reranker_model if use_reranker else "disabled",
            "total_passages_indexed": result["total_passages_indexed"],
        },
        highlights=highlights,
    )
    ctx.report_progress(95, "query_semantic_index selesai.")
