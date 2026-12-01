"""Wave 1 Recipe: Arabic/RTL PDF & Manuscript OCR (Surya/Marker + Kraken) + optional Tashkeel."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, List

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "ocr_pdf_to_drive",
    "zone": "docs",
    "wave": 1,
    "default_gpu_profile": "t4",
}


def run(ctx: Any) -> None:
    engine = str(ctx.params.get("engine") or "surya")
    languages: List[str] = list(ctx.params.get("languages") or ["ar", "en"])
    tashkeel = bool(ctx.params.get("tashkeel", False))
    outputs = list(ctx.params.get("outputs") or ["markdown", "searchable_pdf"])

    inputs = sorted(
        p for p in ctx.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
    )
    if not inputs:
        raise FileNotFoundError("Tidak ada file PDF/gambar ditemukan pada drive_input.")

    if ctx.cache_hf_to_drive:
        ctx.report_progress(12, "Menyinkronkan cache model OCR dari Google Drive...")
        ctx.drive_io.sync_cache_bundle(f"ocr_{engine}", ctx.cache_dir / "hf")

    constraints = Path("/tmp/colab_hub/recipes/constraints/ocr.txt")
    ctx.report_progress(20, f"Menyiapkan environment uv untuk engine OCR '{engine}'...")
    packages = ["kraken"] if engine == "kraken" else ["marker-pdf" if engine == "marker" else "surya-ocr"]
    py_bin = ensure_recipe_venv(
        f"ocr_{engine}",
        packages=packages,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=(engine != "kraken"),
    )

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    processed_names: List[str] = []

    for idx, src in enumerate(inputs):
        if src.name in completed_files:
            continue
        pct = 25 + int((idx / max(1, len(inputs))) * 60)
        ctx.report_progress(pct, f"Menjalankan OCR ({engine}) pada {src.name} ({idx + 1}/{len(inputs)})...")

        out_md = ctx.output_dir / f"{src.stem}.md"
        if engine == "marker":
            subprocess.run(
                [str(py_bin), "-m", "marker.scripts.convert_single", str(src), "--output_dir", str(ctx.output_dir)],
                check=True,
            )
        elif engine == "kraken":
            kraken_bin = py_bin.parent / ("kraken.exe" if py_bin.suffix == ".exe" else "kraken")
            subprocess.run(
                [str(kraken_bin), "-i", str(src), str(out_md), "binarize", "segment", "ocr"],
                check=True,
            )
        else:
            subprocess.run(
                [
                    str(py_bin),
                    "-m",
                    "surya.scripts.ocr_text",
                    str(src),
                    "--langs",
                    ",".join(languages),
                    "--output_dir",
                    str(ctx.output_dir),
                ],
                check=True,
            )

        completed_files.add(src.name)
        processed_names.append(src.name)
        ctx.save_checkpoint({"completed_files": sorted(completed_files)})

    if ctx.cache_hf_to_drive and (ctx.cache_dir / "hf").exists():
        ctx.report_progress(88, "Menyimpan cache OCR atomik ke Google Drive 5 TB...")
        ctx.drive_io.upload_cache_bundle_atomic(f"ocr_{engine}", ctx.cache_dir / "hf")

    notes = []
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
