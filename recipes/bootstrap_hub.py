"""Wave 1 Recipe: One-time Day-0 initializer for Drive:/Colab-Hub/."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

RECIPE_META = {
    "name": "bootstrap_hub",
    "zone": "ai",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

OPENITI_METADATA_URL = (
    "https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/master/output/OpenITI_Github_clone_metadata_light.csv"
)


def run(ctx: Any) -> None:
    ctx.report_progress(10, "Memverifikasi struktur direktori Colab-Hub di Google Drive...")
    folders = dict(ctx.drive_io.drive_folder_ids)
    warm_caches: List[str] = list(ctx.params.get("warm_caches") or [])
    fetch_openiti = bool(ctx.params.get("fetch_openiti_meta", False))

    report: Dict[str, Any] = {
        "drive_folder_ids": folders,
        "warmed_caches": [],
        "openiti_metadata_saved": False,
    }

    if fetch_openiti:
        ctx.report_progress(40, "Mengunduh katalog metadata OpenITI (korpus Arab klasik)...")
        dst = ctx.output_dir / "OpenITI_metadata_light.csv"
        try:
            with urllib.request.urlopen(OPENITI_METADATA_URL, timeout=60) as resp:
                dst.write_bytes(resp.read())
            # Also upload a copy into Drive:/Colab-Hub/corpora/
            if folders.get("corpora"):
                ctx.drive_io.upload_file_resumable(
                    dst,
                    parent_id=folders["corpora"],
                    name="OpenITI_metadata_light.csv",
                    mime_type="text/csv",
                )
            report["openiti_metadata_saved"] = True
        except Exception as exc:
            report["openiti_metadata_error"] = str(exc)

    if warm_caches:
        ctx.report_progress(70, f"Menyiapkan direktori cache lokal ({', '.join(warm_caches)})...")
        for name in warm_caches:
            sub = ctx.cache_dir / name
            sub.mkdir(parents=True, exist_ok=True)
            report["warmed_caches"].append(name)

    (ctx.output_dir / "bootstrap_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        "# Colab-Hub Bootstrap Report\n\n"
        f"- Verified Drive folders: `{', '.join(sorted(folders.keys()))}`\n"
        f"- Warmed caches: `{', '.join(report['warmed_caches']) or 'none'}`\n"
        f"- OpenITI metadata fetched: `{report['openiti_metadata_saved']}`\n",
        encoding="utf-8",
    )
    ctx.report_progress(90, "Bootstrap Colab-Hub selesai.")
