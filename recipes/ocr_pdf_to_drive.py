"""Wave 1 Recipe: Arabic/RTL PDF & Manuscript OCR (Nuqta-Arabic-OCR-4B GPU default, Waraqa CPU ONNX, Kraken manuscripts)."""

from __future__ import annotations

import inspect
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from drive_io import build_isolated_hf_env
except ImportError:
    from runner.drive_io import build_isolated_hf_env
from uv_env import build_cuda_ld_library_path, ensure_recipe_venv, resolve_worker_script_path

RECIPE_META = {
    "name": "ocr_pdf_to_drive",
    "zone": "docs",
    "wave": 1,
    "default_gpu_profile": "l4",
}

DEFAULT_OCR_ENGINE = "nuqta"
NUQTA_MODEL_ID = "SalahALHaismawi/Nuqta-Arabic-OCR-4B"
VALID_OCR_ENGINES = ("nuqta", "waraqa", "kraken")


def _build_ocr_env(
    py_bin: Path,
    cache_hf_dir: Path,
    hf_token: str = "",
    engine: str = DEFAULT_OCR_ENGINE,
) -> Dict[str, str]:
    env = build_isolated_hf_env(cache_hf_dir, hf_token=hf_token)
    if engine == "waraqa":
        return env
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ld_path = build_cuda_ld_library_path(py_bin, env)
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    return env


def _resolve_ocr_constraints(filename: str) -> Optional[Path]:
    for cand in (
        Path("/tmp/colab_hub/recipes/constraints") / filename,
        Path(__file__).resolve().parent / "constraints" / filename,
    ):
        if cand.exists():
            return cand
    return None


def _resolve_waraqa_cmd(py_bin: Path) -> List[str]:
    waraqa_bin = py_bin.parent / ("waraqa.exe" if py_bin.suffix == ".exe" else "waraqa")
    if waraqa_bin.exists():
        return [str(waraqa_bin)]
    return [str(py_bin), "-m", "waraqa.cli"]


def _first_output_file(work_out: Path, preferred: str, glob_pat: str) -> Optional[Path]:
    pref = work_out / preferred
    if pref.is_file():
        return pref
    for cand in sorted(work_out.glob(glob_pat)):
        if cand.is_file():
            return cand
    return None


def _collect_waraqa_outputs(
    work_out: Path,
    output_dir: Path,
    stem: str,
    requested_outputs: List[str],
    stdout_fallback: str = "",
) -> List[str]:
    req = {str(o).strip().lower() for o in requested_outputs} or {"markdown", "searchable_pdf"}
    mapped: List[str] = []

    if "markdown" in req:
        dst_md = output_dir / f"{stem}.md"
        md_src = _first_output_file(work_out, "book.md", "*.md")
        if md_src is not None:
            shutil.copy2(md_src, dst_md)
            mapped.append(dst_md.name)
        else:
            txt_src = _first_output_file(work_out, "book.txt", "*.txt")
            if txt_src is not None:
                shutil.copy2(txt_src, dst_md)
                mapped.append(dst_md.name)
            elif stdout_fallback.strip():
                dst_md.write_text(stdout_fallback.strip() + "\n", encoding="utf-8")
                mapped.append(dst_md.name)

    if "searchable_pdf" in req:
        pdf_src = _first_output_file(work_out, "searchable.pdf", "*.pdf")
        if pdf_src is not None:
            dst_pdf = output_dir / f"{stem}_searchable.pdf"
            shutil.copy2(pdf_src, dst_pdf)
            mapped.append(dst_pdf.name)

    format_specs = (
        ("epub", "book.epub", "*.epub", ".epub"),
        ("docx", "book.docx", "*.docx", ".docx"),
        ("jsonl", "book.jsonl", "*.jsonl", ".jsonl"),
        ("html", "book.html", "*.html", ".html"),
    )
    for key, preferred, glob_pat, ext in format_specs:
        if key not in req:
            continue
        src_file = _first_output_file(work_out, preferred, glob_pat)
        if src_file is not None:
            dst_file = output_dir / f"{stem}{ext}"
            shutil.copy2(src_file, dst_file)
            mapped.append(dst_file.name)

    if ("markdown" in req or "html" in req) and (work_out / "assets").is_dir():
        asset_files = [p for p in sorted((work_out / "assets").iterdir()) if p.is_file()]
        if asset_files:
            dst_assets = output_dir / "assets"
            dst_assets.mkdir(parents=True, exist_ok=True)
            for af in asset_files:
                shutil.copy2(af, dst_assets / af.name)

    return mapped


def run(ctx: Any) -> None:
    engine = str(ctx.params.get("engine") or DEFAULT_OCR_ENGINE).strip().lower()
    if engine not in VALID_OCR_ENGINES:
        raise ValueError(
            f"Engine OCR '{engine}' tidak didukung. Pilihan valid: {', '.join(VALID_OCR_ENGINES)}."
        )
    languages: List[str] = list(ctx.params.get("languages") or ["ar", "en"])
    tashkeel = bool(ctx.params.get("tashkeel", False))
    outputs = [
        str(o).strip().lower()
        for o in (ctx.params.get("outputs") or ["markdown", "searchable_pdf"])
    ]
    workers = max(1, min(8, int(ctx.params.get("workers") or 4)))
    page_breaks = bool(ctx.params.get("page_breaks", True))
    model_id = str(ctx.params.get("model_id") or NUQTA_MODEL_ID).strip()
    try:
        max_pages = max(0, int(ctx.params.get("max_pages") or 0))
    except (TypeError, ValueError):
        max_pages = 0

    inputs = sorted(
        p for p in ctx.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
    )
    if not inputs:
        raise FileNotFoundError("Tidak ada file PDF/gambar ditemukan pada drive_input.")

    hf_cache_dir = ctx.cache_dir / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    if ctx.cache_hf_to_drive:
        ctx.report_progress(12, f"Menyinkronkan cache model OCR ({engine}) dari Google Drive...")
        if engine == "nuqta" and hasattr(ctx.drive_io, "sync_hf_model_cache"):
            ctx.drive_io.sync_hf_model_cache(model_id, hf_cache_dir)
        else:
            ctx.drive_io.sync_cache_bundle(f"ocr_{engine}", hf_cache_dir)

    if engine == "waraqa":
        constraints = _resolve_ocr_constraints("ocr_waraqa.txt")
        packages = ["waraqa"]
    elif engine == "kraken":
        constraints = _resolve_ocr_constraints("ocr.txt")
        packages = ["kraken"]
    else:
        constraints = _resolve_ocr_constraints("ocr_nuqta.txt")
        packages = ["transformers", "accelerate", "bitsandbytes", "pillow", "pypdfium2"]

    ctx.report_progress(20, f"Menyiapkan environment uv untuk engine OCR '{engine}'...")
    py_bin = ensure_recipe_venv(
        f"ocr_{engine}",
        packages=packages,
        constraints_path=constraints,
        system_site_packages=(engine not in ("kraken", "waraqa")),
    )
    worker_env = _build_ocr_env(
        py_bin,
        hf_cache_dir,
        hf_token=str((ctx.tokens or {}).get("hf_token") or ""),
        engine=engine,
    )

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    processed_names: List[str] = []
    waraqa_mapped_outputs: List[str] = []

    nuqta_worker_script: Optional[Path] = None
    if engine == "nuqta":
        nuqta_worker_script = resolve_worker_script_path("nuqta_ocr_worker.py")

    with tempfile.TemporaryDirectory() as td:
        for idx, src in enumerate(inputs):
            if src.name in completed_files:
                continue
            pct = 25 + int((idx / max(1, len(inputs))) * 60)
            ctx.report_progress(pct, f"Menjalankan OCR ({engine}) pada {src.name} ({idx + 1}/{len(inputs)})...")

            out_md = ctx.output_dir / f"{src.stem}.md"
            work_out: Optional[Path] = None
            if engine == "waraqa":
                work_out = Path(td) / f"waraqa_{idx}"
                work_out.mkdir(parents=True, exist_ok=True)
                waraqa_cmd = _resolve_waraqa_cmd(py_bin)
                cmd = [*waraqa_cmd, str(src)]
                if src.suffix.lower() != ".pdf":
                    cmd.append("--page")
                cmd.extend(["-o", str(work_out), "--workers", str(workers)])
                if page_breaks:
                    cmd.append("--page-breaks")
            elif engine == "kraken":
                kraken_bin = py_bin.parent / ("kraken.exe" if py_bin.suffix == ".exe" else "kraken")
                cmd = [str(kraken_bin), "-i", str(src), str(out_md), "binarize", "segment", "ocr"]
            else:
                assert nuqta_worker_script is not None
                out_json = ctx.output_dir / f"{src.stem}.nuqta.json"
                cmd = [
                    str(py_bin),
                    str(nuqta_worker_script),
                    str(src),
                    str(out_md),
                    str(out_json),
                    model_id,
                ]
                if max_pages > 0:
                    cmd.append(str(max_pages))

            res = subprocess.run(
                cmd,
                env=worker_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                tail = (
                    (getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")
                ).strip()[-3000:]
                raise RuntimeError(f"OCR ({engine}) gagal (exit {res.returncode}) pada {src.name}:\n{tail}")

            if engine == "waraqa" and work_out is not None:
                mapped = _collect_waraqa_outputs(
                    work_out,
                    ctx.output_dir,
                    src.stem,
                    outputs,
                    stdout_fallback=getattr(res, "stdout", "") or "",
                )
                waraqa_mapped_outputs.extend(mapped)

            completed_files.add(src.name)
            processed_names.append(src.name)
            ctx.save_checkpoint({"completed_files": sorted(completed_files)})

    if ctx.cache_hf_to_drive and hf_cache_dir.exists():
        ctx.report_progress(88, "Menyimpan cache OCR atomik ke Google Drive 5 TB...")
        if engine == "nuqta" and hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
            ctx.drive_io.upload_hf_model_cache_atomic(
                model_id,
                hf_cache_dir,
                on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
            )
        else:
            upload_fn = ctx.drive_io.upload_cache_bundle_atomic
            if "on_heartbeat" in inspect.signature(upload_fn).parameters:
                upload_fn(
                    f"ocr_{engine}",
                    hf_cache_dir,
                    on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
                )
            else:
                upload_fn(f"ocr_{engine}", hf_cache_dir)

    notes = []
    if engine == "nuqta":
        notes.append(f"Nuqta GPU Arabic OCR model: `{model_id}` (faithful printed tashkil transcription).")
        if tashkeel:
            notes.append("Note: Nuqta reads printed Arabic tashkil natively; post-OCR auto-tashkeel stage was skipped.")
    elif engine == "waraqa":
        notes.append(
            f"Waraqa CPU ONNX config: workers={workers}, page_breaks={page_breaks}, "
            f"requested_outputs=[{', '.join(outputs)}]."
        )
        if waraqa_mapped_outputs:
            notes.append(
                f"Mapped output artifacts ({len(waraqa_mapped_outputs)}): {', '.join(waraqa_mapped_outputs[:30])}"
            )
        if tashkeel:
            notes.append(
                "Note: Waraqa reads printed Arabic tashkil natively; post-OCR auto-tashkeel stage was skipped."
            )
        notes.append(
            "Note: Waraqa is specialized for printed Arabic/turath books on CPU (ONNX). "
            "Use engine='nuqta' for GPU Arabic VLM OCR and engine='kraken' for handwritten manuscripts."
        )
    else:
        if tashkeel:
            notes.append("Note: auto-tashkeel requires Wave 2 CATT/CAMeLBERT model weights (skipped in Wave 1 base OCR).")
        if "epub" in outputs:
            notes.append("Note: EPUB conversion uses pandoc when present in environment.")

    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# OCR Pipeline Summary\n\n"
        f"- Engine: `{engine}`\n"
        f"- Languages: `{', '.join(languages)}`\n"
        f"- Processed files ({len(processed_names)}): {', '.join(processed_names[:20])}\n"
        + ("\n".join(f"- {n}" for n in notes) + "\n" if notes else ""),
        encoding="utf-8",
    )
    ctx.report_progress(92, f"OCR selesai untuk {len(processed_names)} file.")
