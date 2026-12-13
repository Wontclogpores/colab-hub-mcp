"""Zone 3 Recipe (Turats): Semantic index query & cross-encoder reranking over FAISS / Obsidian embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from arabic_text import strip_tashkil
from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv
try:
    from drive_io import hf_model_bundle_name
except ImportError:
    from runner.drive_io import hf_model_bundle_name

RECIPE_META = {
    "name": "query_semantic_index",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_TOP_K = 10
MAX_QUERIES = 30
MAX_TOP_K = 100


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


def _parse_markdown_records(path: Path) -> List[Dict[str, Any]]:
    """Parse book_*.md or Obsidian vault markdown notes into queryable passage records."""
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []

    book_title = path.stem
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            fm, body = parts[1], parts[2].strip()
            for line in fm.splitlines():
                m = re.match(r"^\s*(?:book_title|title)\s*:\s*['\"]?(.+?)['\"]?\s*$", line)
                if m:
                    book_title = m.group(1).strip()
                    break

    page_re = re.compile(r"\[ج\s*(\d+)\s*/\s*ص\s*(\d+)\]")
    chunks = [b.strip() for b in re.split(r"\n\s*\n+", body) if len(b.strip()) >= 12]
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
    )
    md_records: List[Dict[str, Any]] = []
    for mf in md_files:
        md_records.extend(_parse_markdown_records(mf))
    return md_records


_CITATION_PARSE_RE = re.compile(
    r"\[(?:(?P<title>[^،\[\]]+)\s*[،,]\s*)?(?:ج\s*(?P<juz>\d+)\s*/\s*)?ص\s*(?P<page>\d+)\]"
)


def _normalize_metadata_rows(rows: List[Dict[str, Any]], fallback_book: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, rec in enumerate(rows, start=1):
        text = str(rec.get("text") or rec.get("body") or rec.get("content") or "").strip()
        if not text:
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


def _load_npz_vectors(npz_path: Path, records: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    data = np.load(npz_path, allow_pickle=False)
    keys = [str(k) for k in data["keys"]]
    vecs = _l2_normalize(np.asarray(data["vectors"], dtype=np.float32))
    key_to_vec = {k: v for k, v in zip(keys, vecs)}

    aligned_vecs: List[np.ndarray] = []
    aligned_recs: List[Dict[str, Any]] = []
    for rec in records:
        sha = rec.get("content_sha256", "")
        if sha in key_to_vec:
            aligned_vecs.append(key_to_vec[sha])
            aligned_recs.append(rec)

    if aligned_vecs:
        return np.stack(aligned_vecs, axis=0), aligned_recs
    # Positional fallback when keys are section hashes vs raw passage hashes
    n = min(len(records), len(vecs))
    return vecs[:n], records[:n]


_WORKER_SCRIPT = r'''
import json
import os
import sys
from pathlib import Path
import numpy as np

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mode = cfg["mode"]
os.environ["HF_HOME"] = cfg["hf_cache_dir"]
os.environ["SENTENCE_TRANSFORMERS_HOME"] = cfg["hf_cache_dir"]

if mode == "embed":
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg["model_name"], device=device)
    if device == "cuda":
        try:
            model.half()
        except Exception:
            pass
    texts = cfg["texts"]
    vecs = None
    for bs in (32, 16, 8, 4, 1):
        try:
            vecs = model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                torch.cuda.empty_cache()
                continue
            raise
    np.save(cfg["out_npy"], np.asarray(vecs, dtype=np.float32))

elif mode == "rerank":
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(cfg["model_name"], device=device)
    pairs = cfg["pairs"]
    scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
    Path(cfg["out_json"]).write_text(
        json.dumps([float(s) for s in scores]),
        encoding="utf-8",
    )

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


def _run_isolated_worker(py_bin: Path, payload: Dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "worker.py"
        cfg_json = tdir / "cfg.json"
        worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")
        cfg_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"query_semantic_index worker ({payload['mode']}) gagal:\n{tail}")


def _ensure_query_venv() -> Path:
    return ensure_recipe_venv(
        "query_semantic_index",
        packages=["sentence-transformers", "faiss-cpu", "polars", "pyarrow"],
        system_site_packages=True,
    )


def _embed_texts(texts: List[str], model_name: str, hf_cache_dir: Path) -> np.ndarray:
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
                    quoted = str(h["text"]).replace("\r\n", "\n").replace("\n", "\n  > ")
                    lines.append(f"- **{h['formatted_citation']}** ({score_txt})")
                    lines.append(f"  > {quoted}")
                lines.append("")
        else:
            for rank, h in enumerate(hits, start=1):
                score_txt = f"sim={h['similarity_score']:.4f}"
                if h.get("rerank_score") is not None:
                    score_txt += f", rerank={h['rerank_score']:.4f}"
                quoted = str(h["text"]).replace("\r\n", "\n").replace("\n", "\n   > ")
                lines.append(f"{rank}. **{h['formatted_citation']}** ({score_txt})")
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
    """Execute dense retrieval (FAISS / embeddings.npz / on-the-fly bge-m3) + optional cross-encoder rerank."""
    cache_dir = hf_cache_dir or Path(tempfile.gettempdir()) / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    do_embed = embed_fn or _embed_texts
    do_rerank = rerank_fn or _rerank_pairs

    query_vecs = _l2_normalize(do_embed(queries, embedding_model, cache_dir))
    fetch_k = min(max(top_k * 3 if use_reranker else top_k, top_k), max(1, len(records)))

    backend_used = "on_the_fly_numpy"
    raw_scores: List[List[float]] = []
    raw_indices: List[List[int]] = []

    if faiss_index_path is not None and faiss_index_path.exists():
        backend_used = "faiss_semantic_index"
        raw_scores, raw_indices = _search_faiss_index(faiss_index_path, query_vecs, fetch_k, cache_dir)
    elif npz_cache_path is not None and npz_cache_path.exists():
        backend_used = "obsidian_embeddings_npz"
        doc_vecs, aligned_records = _load_npz_vectors(npz_cache_path, records)
        records = aligned_records
        fetch_k = min(fetch_k, max(1, len(records)))
        sims = query_vecs @ doc_vecs.T
        for qi in range(len(queries)):
            order = np.argsort(-sims[qi])[:fetch_k]
            raw_indices.append([int(i) for i in order])
            raw_scores.append([float(sims[qi, i]) for i in order])
    else:
        doc_vecs = _l2_normalize(do_embed([r["text"][:2000] for r in records], embedding_model, cache_dir))
        sims = query_vecs @ doc_vecs.T
        for qi in range(len(queries)):
            order = np.argsort(-sims[qi])[:fetch_k]
            raw_indices.append([int(i) for i in order])
            raw_scores.append([float(sims[qi, i]) for i in order])

    query_entries: List[Dict[str, Any]] = []
    for qi, q_text in enumerate(queries):
        candidates: List[Dict[str, Any]] = []
        seen_idx: set[int] = set()
        for sim_score, doc_idx in zip(raw_scores[qi], raw_indices[qi]):
            if doc_idx < 0 or doc_idx >= len(records) or doc_idx in seen_idx:
                continue
            seen_idx.add(doc_idx)
            rec = records[doc_idx]
            candidates.append(
                {
                    "doc_index": doc_idx,
                    "book_id": rec["book_id"],
                    "book_title": rec["book_title"],
                    "juz": rec.get("juz"),
                    "page": rec.get("page"),
                    "formatted_citation": rec.get("formatted_citation") or format_arabic_citation(rec),
                    "text": rec["text"],
                    "similarity_score": round(float(sim_score), 6),
                    "rerank_score": None,
                }
            )

        if use_reranker and candidates:
            q_norm = strip_tashkil(q_text)
            pairs = [(q_norm, strip_tashkil(c["text"][:1500])) for c in candidates]
            rr_scores = do_rerank(pairs, reranker_model, cache_dir)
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
    if not records:
        raise FileNotFoundError(
            "Tidak ada metadata korpus (results.parquet, corpus.jsonl, atau catatan .md) di drive_input."
        )
    assets = discover_semantic_assets(ctx.input_dir)

    hf_cache_dir = Path(ctx.cache_dir) / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        emb_bundle = hf_model_bundle_name(embedding_model)
        rerank_bundle = hf_model_bundle_name(reranker_model)
        ctx.report_progress(22, f"Menyinkronkan cache {emb_bundle} (.tar.zst) dari Drive...")
        if hasattr(ctx.drive_io, "sync_hf_model_cache"):
            ctx.drive_io.sync_hf_model_cache(embedding_model, hf_cache_dir)
            if use_reranker:
                ctx.drive_io.sync_hf_model_cache(reranker_model, hf_cache_dir)
        else:
            ctx.drive_io.sync_cache_bundle(emb_bundle, hf_cache_dir)
            if use_reranker:
                ctx.drive_io.sync_cache_bundle(rerank_bundle, hf_cache_dir)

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

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if use_reranker and hf_cache_dir.exists():
            ctx.drive_io.upload_cache_bundle_atomic("bge_reranker_v2_m3_hf", hf_cache_dir)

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
