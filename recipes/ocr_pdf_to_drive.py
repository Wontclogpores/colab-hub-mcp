"""Wave 1 Recipe: Arabic/RTL PDF & Manuscript OCR (Waraqa CPU ONNX, Surya/Marker + Kraken) + optional Tashkeel."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from uv_env import build_cuda_ld_library_path, ensure_recipe_venv

RECIPE_META = {
    "name": "ocr_pdf_to_drive",
    "zone": "docs",
    "wave": 1,
    "default_gpu_profile": "t4",
}

_SURYA_OCR_WORKER_SCRIPT = r'''
import gc
import inspect
import json
import os
import sys
from pathlib import Path
from PIL import Image

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _select_vram_profile():
    try:
        import torch
        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb <= 16.5:
                return 4, 8, 8
            return 8, 16, 16
    except Exception:
        pass
    return 4, 8, 8


PDF_BATCH_SIZE, DEFAULT_DET_BATCH, DEFAULT_REC_BATCH = _select_vram_profile()
os.environ.setdefault("DETECTOR_BATCH_SIZE", str(DEFAULT_DET_BATCH))
os.environ.setdefault("RECOGNITION_BATCH_SIZE", str(DEFAULT_REC_BATCH))

src_path = Path(sys.argv[1])
langs = [x.strip() for x in sys.argv[2].split(",") if x.strip()] or ["ar", "en"]
out_md_path = Path(sys.argv[3])
out_json_path = Path(sys.argv[4])


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError"


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _render_pdf_page_range(path: Path, start_idx: int, end_idx: int, scale: float = 2.0):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    imgs = []
    try:
        for idx in range(start_idx, end_idx):
            page = pdf[idx]
            try:
                bitmap = page.render(scale=scale)
                imgs.append(bitmap.to_pil().convert("RGB"))
            finally:
                page.close()
        return imgs
    except Exception:
        for img in imgs:
            try:
                img.close()
            except Exception:
                pass
        raise
    finally:
        pdf.close()


def iter_page_batches(path: Path, batch_size: int = PDF_BATCH_SIZE):
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            total = len(pdf)
        finally:
            pdf.close()
        step = max(1, int(batch_size))
        for start_idx in range(0, total, step):
            end_idx = min(total, start_idx + step)
            batch_imgs = _render_pdf_page_range(path, start_idx, end_idx, scale=2.0)
            try:
                yield (start_idx + 1, batch_imgs)
            finally:
                for img in batch_imgs:
                    try:
                        img.close()
                    except Exception:
                        pass
        return

    with Image.open(path) as opened:
        img = opened.convert("RGB")
        try:
            yield (1, [img])
        finally:
            try:
                img.close()
            except Exception:
                pass


def load_surya():
    try:
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor
        rec_sig = inspect.signature(RecognitionPredictor.__init__)
        if "foundation_predictor" in rec_sig.parameters:
            from surya.foundation import FoundationPredictor
        else:
            FoundationPredictor = None
        api_version = "v2"
    except ImportError:
        from surya.ocr import run_ocr
        from surya.model.detection.model import load_model as load_det_model, load_processor as load_det_proc
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import load_processor as load_rec_proc
        api_version = "v1"

    if api_version == "v2":
        if FoundationPredictor is not None:
            rec = RecognitionPredictor(FoundationPredictor())
        else:
            rec = RecognitionPredictor()
        return ("v2", DetectionPredictor(), rec)
    return ("v1", run_ocr, load_det_model(), load_det_proc(), load_rec_model(), load_rec_proc())


def _arabic_char_ratio(txt: str) -> float:
    non_ws = sum(1 for c in (txt or "") if not c.isspace())
    if non_ws == 0:
        return 0.0
    ar = sum(1 for c in (txt or "") if "\u0600" <= c <= "\u06ff")
    return round(ar / float(non_ws), 4)


def run_surya_pages(ocr_ctx, images, target_langs, start_page: int = 1):
    if ocr_ctx[0] == "v2":
        det_pred, rec_pred = ocr_ctx[1], ocr_ctx[2]
        call_params = list(inspect.signature(rec_pred.__call__).parameters.keys())
        if "det_predictor" in call_params and "langs" in call_params:
            preds = rec_pred(images, langs=[target_langs] * len(images), det_predictor=det_pred)
        elif "det_predictor" in call_params:
            preds = rec_pred(images, det_predictor=det_pred)
        else:
            preds = rec_pred(images, [target_langs] * len(images), det_pred)
    else:
        _, run_ocr_fn, det_m, det_p, rec_m, rec_p = ocr_ctx
        preds = run_ocr_fn(images, [target_langs] * len(images), det_m, det_p, rec_m, rec_p)

    results = []
    for offset, pred in enumerate(preds):
        page_idx = start_page + offset
        lines = [ln.text for ln in getattr(pred, "text_lines", []) if getattr(ln, "text", "").strip()]
        joined = "\n".join(lines).strip()
        results.append(
            {
                "page": page_idx,
                "text": joined,
                "lines": lines,
                "arabic_char_ratio": _arabic_char_ratio(joined),
            }
        )
    return results


def run_surya_pages_with_oom_fallback(ocr_ctx, path: Path, images, target_langs, start_page: int = 1):
    for det_bs in (None, 4, 2):
        if det_bs is not None:
            os.environ["DETECTOR_BATCH_SIZE"] = str(det_bs)
        try:
            return run_surya_pages(ocr_ctx, images, target_langs, start_page=start_page)
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            _clear_cuda_cache()

    results = []
    for offset, img in enumerate(images):
        page_idx = start_page + offset
        try:
            results.extend(run_surya_pages(ocr_ctx, [img], target_langs, start_page=page_idx))
            _clear_cuda_cache()
            continue
        except Exception as single_exc:
            if not _is_cuda_oom(single_exc):
                raise
            _clear_cuda_cache()

        if path.suffix.lower() != ".pdf":
            raise RuntimeError(f"CUDA OOM pada halaman {page_idx}")
        last_exc = None
        for fallback_scale in (1.5, 1.25):
            scaled_imgs = _render_pdf_page_range(path, page_idx - 1, page_idx, scale=fallback_scale)
            try:
                results.extend(run_surya_pages(ocr_ctx, scaled_imgs, target_langs, start_page=page_idx))
                last_exc = None
                break
            except Exception as scale_exc:
                if not _is_cuda_oom(scale_exc):
                    raise
                last_exc = scale_exc
                _clear_cuda_cache()
            finally:
                for simg in scaled_imgs:
                    try:
                        simg.close()
                    except Exception:
                        pass
        if last_exc is not None:
            raise last_exc
        _clear_cuda_cache()
    return results


ocr_ctx = load_surya()
page_results = []
for start_page, batch_imgs in iter_page_batches(src_path, batch_size=PDF_BATCH_SIZE):
    if batch_imgs:
        page_results.extend(
            run_surya_pages_with_oom_fallback(
                ocr_ctx, src_path, batch_imgs, langs, start_page=start_page
            )
        )
        _clear_cuda_cache()

out_json_path.write_text(json.dumps(page_results, ensure_ascii=False, indent=2), encoding="utf-8")
if len(page_results) == 1:
    md_text = page_results[0]["text"]
else:
    md_text = "\n\n".join(f"## Page {p['page']}\n\n{p['text']}" for p in page_results)
out_md_path.write_text(md_text + ("\n" if md_text else ""), encoding="utf-8")
'''


def _build_ocr_env(
    py_bin: Path,
    cache_hf_dir: Path,
    hf_token: str = "",
    engine: str = "surya",
) -> Dict[str, str]:
    env = dict(os.environ)
    env["HF_HOME"] = str(cache_hf_dir)
    env["HF_HUB_CACHE"] = str(cache_hf_dir / "hub")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if engine == "waraqa":
        return env
    # surya-ocr >=0.14,<0.18 downloads Datalab checkpoints into MODEL_CACHE_DIR
    env["MODEL_CACHE_DIR"] = str(cache_hf_dir / "surya_models")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("DETECTOR_BATCH_SIZE", "8")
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
    engine = str(ctx.params.get("engine") or "surya").strip().lower()
    languages: List[str] = list(ctx.params.get("languages") or ["ar", "en"])
    tashkeel = bool(ctx.params.get("tashkeel", False))
    outputs = [
        str(o).strip().lower()
        for o in (ctx.params.get("outputs") or ["markdown", "searchable_pdf"])
    ]
    workers = max(1, min(8, int(ctx.params.get("workers") or 4)))
    page_breaks = bool(ctx.params.get("page_breaks", True))

    inputs = sorted(
        p for p in ctx.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
    )
    if not inputs:
        raise FileNotFoundError("Tidak ada file PDF/gambar ditemukan pada drive_input.")

    if ctx.cache_hf_to_drive:
        ctx.report_progress(12, "Menyinkronkan cache model OCR dari Google Drive...")
        ctx.drive_io.sync_cache_bundle(f"ocr_{engine}", ctx.cache_dir / "hf")

    constraints = _resolve_ocr_constraints(
        "ocr_waraqa.txt" if engine == "waraqa" else "ocr.txt"
    )
    ctx.report_progress(20, f"Menyiapkan environment uv untuk engine OCR '{engine}'...")
    if engine == "waraqa":
        packages = ["waraqa"]
    elif engine == "kraken":
        packages = ["kraken"]
    elif engine == "marker":
        packages = ["marker-pdf", "transformers"]
    else:
        packages = ["surya-ocr", "transformers", "pillow", "pypdfium2"]
    py_bin = ensure_recipe_venv(
        f"ocr_{engine}",
        packages=packages,
        constraints_path=constraints,
        system_site_packages=(engine not in ("kraken", "waraqa")),
    )
    worker_env = _build_ocr_env(
        py_bin,
        ctx.cache_dir / "hf",
        hf_token=str((ctx.tokens or {}).get("hf_token") or ""),
        engine=engine,
    )

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    processed_names: List[str] = []
    waraqa_mapped_outputs: List[str] = []

    with tempfile.TemporaryDirectory() as td:
        worker_py = Path(td) / "run_surya_ocr.py"
        if engine not in ("marker", "kraken", "waraqa"):
            worker_py.write_text(_SURYA_OCR_WORKER_SCRIPT, encoding="utf-8")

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
            elif engine == "marker":
                cmd = [str(py_bin), "-m", "marker.scripts.convert_single", str(src), "--output_dir", str(ctx.output_dir)]
            elif engine == "kraken":
                kraken_bin = py_bin.parent / ("kraken.exe" if py_bin.suffix == ".exe" else "kraken")
                cmd = [str(kraken_bin), "-i", str(src), str(out_md), "binarize", "segment", "ocr"]
            else:
                out_json = ctx.output_dir / f"{src.stem}.surya.json"
                cmd = [
                    str(py_bin),
                    str(worker_py),
                    str(src),
                    ",".join(languages),
                    str(out_md),
                    str(out_json),
                ]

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

    if ctx.cache_hf_to_drive and (ctx.cache_dir / "hf").exists():
        ctx.report_progress(88, "Menyimpan cache OCR atomik ke Google Drive 5 TB...")
        upload_fn = ctx.drive_io.upload_cache_bundle_atomic
        if "on_heartbeat" in inspect.signature(upload_fn).parameters:
            upload_fn(
                f"ocr_{engine}",
                ctx.cache_dir / "hf",
                on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
            )
        else:
            upload_fn(f"ocr_{engine}", ctx.cache_dir / "hf")

    notes = []
    if engine == "waraqa":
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
            "Use engine='kraken' for handwritten manuscripts and engine='surya'/'marker' for complex bilingual tables."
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
