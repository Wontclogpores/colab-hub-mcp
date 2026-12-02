"""Wave 1 Recipe: High-speed datacenter download via yt-dlp / aria2c directly into Drive."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "download_to_drive",
    "zone": "media",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

DEFAULT_MAX_HEIGHT = 720


def build_video_format_selector(
    quality: Optional[str],
    max_height: int = DEFAULT_MAX_HEIGHT,
    prefer_h264: bool = True,
) -> Tuple[str, bool]:
    """Return (yt-dlp -f selector, should_merge_mp4).

    Preserves 100% backward compatibility whenever `quality` explicitly specifies
    a custom format selector (anything other than empty or 'best').
    """
    raw_q = (quality or "").strip()
    if raw_q and raw_q.lower() != "best":
        return raw_q, False

    h = max(144, min(4320, int(max_height)))
    if prefer_h264:
        selector = (
            f"bestvideo[vcodec^=avc1][height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={h}][ext=mp4]/best[height<={h}]/best"
        )
        return selector, True

    selector = f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best"
    return selector, False


def extract_yt_metadata_entry(raw_info: Dict[str, Any], url: str) -> Dict[str, Any]:
    """Normalize yt-dlp --dump-json payload for downstream multimodal analysis."""
    raw_chapters = raw_info.get("chapters") or []
    chapters: List[Dict[str, Any]] = []
    if isinstance(raw_chapters, list):
        for ch in raw_chapters:
            if not isinstance(ch, dict):
                continue
            chapters.append(
                {
                    "title": str(ch.get("title") or ""),
                    "start_time": float(ch.get("start_time") or 0.0),
                    "end_time": float(ch.get("end_time") or 0.0),
                }
            )

    raw_heatmap = raw_info.get("heatmap") or []
    heatmap: List[Dict[str, Any]] = []
    if isinstance(raw_heatmap, list):
        for pt in raw_heatmap:
            if not isinstance(pt, dict):
                continue
            heatmap.append(
                {
                    "start_time": float(pt.get("start_time") or 0.0),
                    "end_time": float(pt.get("end_time") or 0.0),
                    "value": float(pt.get("value") or 0.0),
                }
            )

    subs = raw_info.get("subtitles")
    auto_caps = raw_info.get("automatic_captions")
    sub_langs = sorted(subs.keys()) if isinstance(subs, dict) else []
    auto_langs = sorted(auto_caps.keys()) if isinstance(auto_caps, dict) else []

    desc = str(raw_info.get("description") or "")
    if len(desc) > 8000:
        desc = desc[:8000]

    return {
        "url": url,
        "id": raw_info.get("id"),
        "title": raw_info.get("title"),
        "duration": raw_info.get("duration"),
        "chapters": chapters,
        "description": desc,
        "heatmap": heatmap,
        "subtitles": sub_langs,
        "automatic_captions": auto_langs,
    }


def _probe_yt_metadata(
    py_bin: Path,
    url: str,
    cookies_file: Optional[Path],
) -> Optional[Dict[str, Any]]:
    cmd = [
        str(py_bin),
        "-m",
        "yt_dlp",
        "--dump-json",
        "--no-playlist",
        "--skip-download",
    ]
    if cookies_file and cookies_file.exists():
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return extract_yt_metadata_entry(parsed, url)
        except Exception:
            continue
    return None


def run(ctx: Any) -> None:
    urls: List[str] = list(ctx.params.get("urls") or [])
    if not urls:
        raise ValueError("download_to_drive memerlukan parameter 'urls' (array URL).")
    mode = str(ctx.params.get("mode") or "video")
    quality_raw = ctx.params.get("quality")
    quality = str(quality_raw) if quality_raw is not None else "best"
    cookies_id = ctx.params.get("cookies_drive_id")
    raw_max_height = ctx.params.get("max_height")
    max_height = int(raw_max_height) if raw_max_height is not None else DEFAULT_MAX_HEIGHT
    prefer_h264 = bool(ctx.params.get("prefer_h264", True))
    extract_metadata = bool(ctx.params.get("extract_metadata", True))

    ctx.report_progress(10, "Menyiapkan environment yt-dlp...")
    py_bin = ensure_recipe_venv("download_to_drive", packages=["yt-dlp"], system_site_packages=True)

    cookies_file: Path | None = None
    if cookies_id:
        cookies_file = ctx.input_dir / "cookies.txt"
        ctx.drive_io.download_file(str(cookies_id), cookies_file)

    completed_urls = set(ctx.checkpoint.get("completed_urls") or [])
    results: List[Dict[str, Any]] = []
    metadata_entries: List[Dict[str, Any]] = []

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
            if extract_metadata:
                meta = _probe_yt_metadata(py_bin, url, cookies_file)
                if meta is not None:
                    metadata_entries.append(meta)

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
                fmt_selector, merge_mp4 = build_video_format_selector(
                    quality=quality,
                    max_height=max_height,
                    prefer_h264=prefer_h264,
                )
                cmd.extend(["-f", fmt_selector])
                if merge_mp4:
                    cmd.extend(["--merge-output-format", "mp4"])
            if cookies_file and cookies_file.exists():
                cmd.extend(["--cookies", str(cookies_file)])
            cmd.append(url)
            subprocess.run(cmd, check=True)

        completed_urls.add(url)
        results.append({"url": url, "mode": mode, "status": "downloaded"})
        ctx.save_checkpoint({"completed_urls": sorted(completed_urls)})

    if extract_metadata and metadata_entries:
        primary = metadata_entries[0]
        yt_payload: Dict[str, Any] = {
            "title": primary.get("title"),
            "id": primary.get("id"),
            "duration": primary.get("duration"),
            "chapters": primary.get("chapters", []),
            "description": primary.get("description", ""),
            "heatmap": primary.get("heatmap", []),
            "subtitles": primary.get("subtitles", []),
            "automatic_captions": primary.get("automatic_captions", []),
            "items": metadata_entries,
        }
        (ctx.output_dir / "yt_metadata.json").write_text(
            json.dumps(yt_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (ctx.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "downloads": results,
                "max_height": max_height if mode == "video" else None,
                "prefer_h264": prefer_h264 if mode == "video" else None,
                "has_yt_metadata": bool(extract_metadata and metadata_entries),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Download to Drive Summary\n\n"
        f"- Mode: `{mode}`\n"
        f"- Video cap: `max_height={max_height}`, `prefer_h264={prefer_h264}`\n"
        f"- Metadata extracted (`yt_metadata.json`): `{bool(extract_metadata and metadata_entries)}`\n"
        f"- URLs processed: `{len(results)}`\n"
        + "\n".join(f"- {r['url']}" for r in results[:20])
        + "\n",
        encoding="utf-8",
    )
    ctx.report_progress(90, "Semua unduhan selesai.")
