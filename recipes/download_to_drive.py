"""Wave 1 Recipe: High-speed datacenter download via yt-dlp / aria2c directly into Drive."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "download_to_drive",
    "zone": "media",
    "wave": 1,
    "default_gpu_profile": "cpu",
}


def run(ctx: Any) -> None:
    urls: List[str] = list(ctx.params.get("urls") or [])
    if not urls:
        raise ValueError("download_to_drive memerlukan parameter 'urls' (array URL).")
    mode = str(ctx.params.get("mode") or "video")
    quality = str(ctx.params.get("quality") or "best")
    cookies_id = ctx.params.get("cookies_drive_id")

    ctx.report_progress(10, "Menyiapkan environment yt-dlp...")
    py_bin = ensure_recipe_venv("download_to_drive", packages=["yt-dlp"], system_site_packages=True)

    cookies_file: Path | None = None
    if cookies_id:
        cookies_file = ctx.input_dir / "cookies.txt"
        ctx.drive_io.download_file(str(cookies_id), cookies_file)

    completed_urls = set(ctx.checkpoint.get("completed_urls") or [])
    results: List[Dict[str, Any]] = []

    for idx, url in enumerate(urls):
        if url in completed_urls:
            continue
        ctx.report_progress(
            15 + int((idx / max(1, len(urls))) * 70),
            f"Mengunduh ({idx + 1}/{len(urls)}): {url[:80]}",
        )
        if mode == "direct" and shutil.which("aria2c"):
            subprocess.run(
                ["aria2c", "-x", "8", "-s", "8", "-d", str(ctx.output_dir), url],
                check=True,
            )
        else:
            cmd = [
                str(py_bin),
                "-m",
                "yt_dlp",
                "-o",
                str(ctx.output_dir / "%(title).80s [%(id)s].%(ext)s"),
                "--no-playlist",
            ]
            if mode == "audio":
                cmd.extend(["-x", "--audio-format", "mp3"])
            else:
                cmd.extend(["-f", quality])
            if cookies_file and cookies_file.exists():
                cmd.extend(["--cookies", str(cookies_file)])
            cmd.append(url)
            subprocess.run(cmd, check=True)

        completed_urls.add(url)
        results.append({"url": url, "mode": mode, "status": "downloaded"})
        ctx.save_checkpoint({"completed_urls": sorted(completed_urls)})

    (ctx.output_dir / "manifest.json").write_text(
        json.dumps({"downloads": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Download to Drive Summary\n\n"
        f"- Mode: `{mode}`\n"
        f"- URLs processed: `{len(results)}`\n"
        + "\n".join(f"- {r['url']}" for r in results[:20])
        + "\n",
        encoding="utf-8",
    )
    ctx.report_progress(90, "Semua unduhan selesai.")
