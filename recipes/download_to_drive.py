"""Wave 1 Recipe: High-speed datacenter download via yt-dlp / aria2c directly into Drive."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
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
_DENO_INSTALL_DIR = Path("/tmp/colab_hub_tools/deno")
_DENO_RELEASE_URL = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip"


def is_youtube_url(url: str) -> bool:
    """Return True if the URL targets YouTube or youtu.be."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        host = ""
    if host in ("youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        return True
    return host.endswith(".youtube.com") or "youtube.com/" in url.lower() or "youtu.be/" in url.lower()


def ensure_deno_runtime() -> Optional[str]:
    """Locate an existing deno binary for yt-dlp EJS, or best-effort install it in Colab (/content)."""
    candidates = [
        shutil.which("deno"),
        str(Path.home() / ".deno" / "bin" / "deno"),
        str(_DENO_INSTALL_DIR / "deno"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand

    if os.name != "posix":
        return None
    if not (Path("/content").exists() or os.environ.get("COLAB_HUB_AUTO_INSTALL_DENO") == "1"):
        return None

    try:
        _DENO_INSTALL_DIR.mkdir(parents=True, exist_ok=True)
        zip_path = _DENO_INSTALL_DIR / "deno.zip"
        req = urllib.request.Request(_DENO_RELEASE_URL, headers={"User-Agent": "ColabHubRunner/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, zip_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(_DENO_INSTALL_DIR)
        zip_path.unlink(missing_ok=True)
        deno_bin = _DENO_INSTALL_DIR / "deno"
        if deno_bin.is_file():
            deno_bin.chmod(0o755)
            return str(deno_bin)
    except Exception:
        return None
    return None


def _build_ytdlp_env(deno_path: Optional[str]) -> Dict[str, str]:
    env = dict(os.environ)
    if deno_path:
        deno_dir = str(Path(deno_path).parent)
        cur_path = env.get("PATH", "")
        env["PATH"] = f"{deno_dir}{os.pathsep}{cur_path}".strip(os.pathsep)
    return env


def _is_retryable_yt_error(stderr: str, stdout: str) -> bool:
    low = ((stderr or "") + "\n" + (stdout or "")).lower()
    markers = (
        "requested format is not available",
        "confirm you're not a bot",
        "confirm you’re not a bot",
        "cookies are no longer valid",
        "http error 403",
        "page needs to be reloaded",
        "no supported javascript runtime",
        "sign in to confirm",
        "nsig extraction failed",
    )
    return any(m in low for m in markers)


def build_ytdlp_commands(
    py_bin: Path,
    url: str,
    output_dir: Path,
    mode: str,
    quality: str,
    max_height: int,
    prefer_h264: bool,
    cookies_file: Optional[Path],
    deno_path: Optional[str] = None,
) -> List[Tuple[str, List[str]]]:
    """Build ordered (strategy_label, cmd) list with YouTube web_embedded HLS fallbacks."""
    is_yt = is_youtube_url(url)
    out_tpl = str(output_dir / "%(title).80s [%(id)s].%(ext)s")

    def _base_cmd() -> List[str]:
        cmd = [str(py_bin), "-m", "yt_dlp", "-o", out_tpl, "--no-playlist"]
        if is_yt and deno_path:
            cmd.extend(["--js-runtimes", f"deno:{deno_path}", "--remote-components", "ejs:github"])
        return cmd

    strategies: List[Tuple[str, List[str]]] = []

    default_cmd = _base_cmd()
    if mode == "audio":
        default_cmd.extend(["-x", "--audio-format", "mp3"])
    else:
        fmt_selector, merge_mp4 = build_video_format_selector(
            quality=quality,
            max_height=max_height,
            prefer_h264=prefer_h264,
        )
        default_cmd.extend(["-f", fmt_selector])
        if merge_mp4:
            default_cmd.extend(["--merge-output-format", "mp4"])
    if cookies_file and cookies_file.exists():
        default_cmd.extend(["--cookies", str(cookies_file)])
    default_cmd.append(url)
    strategies.append(("default", default_cmd))

    if is_yt:
        h = max(144, min(4320, int(max_height)))
        relaxed_fmt = f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best"

        # Strategy 2: web_embedded HLS without cookies (survives rotated/stale cookies!)
        emb_cmd = _base_cmd()
        emb_cmd.extend(["--extractor-args", "youtube:player_client=web_embedded"])
        if mode == "audio":
            emb_cmd.extend(["-x", "--audio-format", "mp3"])
        else:
            emb_cmd.extend(["-f", relaxed_fmt, "--merge-output-format", "mp4"])
        emb_cmd.append(url)
        strategies.append(("web_embedded_hls_nocookies", emb_cmd))

        # Strategy 3: tv + web_embedded with cookies if user supplied cookies.txt
        if cookies_file and cookies_file.exists():
            tv_cmd = _base_cmd()
            tv_cmd.extend(
                [
                    "--extractor-args",
                    "youtube:player_client=tv,web_embedded",
                    "--cookies",
                    str(cookies_file),
                ]
            )
            if mode == "audio":
                tv_cmd.extend(["-x", "--audio-format", "mp3"])
            else:
                tv_cmd.extend(["-f", relaxed_fmt, "--merge-output-format", "mp4"])
            tv_cmd.append(url)
            strategies.append(("tv_web_embedded_cookies", tv_cmd))

    return strategies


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
            f"bestvideo[height<={h}]+bestaudio/"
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
    deno_path: Optional[str] = None,
    yt_env: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    cmd = [
        str(py_bin),
        "-m",
        "yt_dlp",
        "--dump-json",
        "--no-playlist",
        "--skip-download",
    ]
    if is_youtube_url(url) and deno_path:
        cmd.extend(["--js-runtimes", f"deno:{deno_path}", "--remote-components", "ejs:github"])
    if cookies_file and cookies_file.exists():
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(url)
    proc = subprocess.run(cmd, env=yt_env, capture_output=True, text=True, check=False)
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


def _format_ytdlp_error(url: str, returncode: int, stderr: str, stdout: str) -> str:
    """Extract readable yt-dlp error details and add actionable hints for Colab datacenter IP blocks."""
    raw = ((stderr or "") + "\n" + (stdout or "")).strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if "ERROR:" in ln]
    snippet = " | ".join(err_lines[-3:]) if err_lines else " | ".join(lines[-5:])
    snippet = snippet[:600] if snippet else f"exit code {returncode}"

    low = raw.lower()
    hint = ""
    if "cookies are no longer valid" in low:
        hint = (
            " | Saran: Cookie YouTube pada cookies.txt sudah kedaluwarsa/dirotasi. "
            "Ekspor ulang cookies.txt baru dari sesi browser incognito YouTube lalu unggah ke inbox/cookies.txt."
        )
    elif (
        "sign in to confirm you're not a bot" in low
        or "sign in to confirm you’re not a bot" in low
        or "confirm you're not a bot" in low
        or "http error 403" in low
        or "use --cookies" in low
    ):
        hint = (
            " | Saran: IP datacenter Colab sering dibatasi YouTube. "
            "Ekspor cookies.txt dari browser Anda ke Drive:/Colab-Hub/inbox/cookies.txt lalu kirim ulang dengan "
            "cookies_drive_id='inbox/cookies.txt' (atau unggah file .mp4 langsung ke inbox/ lalu jalankan video_multimodal_intel)."
        )
    elif "no supported javascript runtime" in low:
        hint = (
            " | Saran: yt-dlp membutuhkan JS runtime (Deno) untuk menyelesaikan tantangan EJS YouTube."
        )
    elif "requested format is not available" in low:
        hint = (
            " | Saran: Format video tidak tersedia untuk filter saat ini; coba ulang dengan quality='bestvideo+bestaudio/best' "
            "atau prefer_h264=false."
        )
    return f"yt-dlp gagal mengunduh {url} (exit {returncode}): {snippet}{hint}"


def _resolve_cookies_file(ctx: Any, cookies_id: str) -> Optional[Path]:
    """Resolve cookies_drive_id whether given as a raw Drive file ID or a relative path like 'inbox/cookies.txt'."""
    raw = str(cookies_id).strip()
    if not raw:
        return None
    known_areas = ("inbox/", "outputs/", "cache/", "corpora/", "models/", "custom_modules/")
    if raw.lstrip("/").startswith(known_areas) and hasattr(ctx.drive_io, "resolve_and_download_input"):
        dl = ctx.drive_io.resolve_and_download_input(raw, ctx.input_dir / "_cookies")
        return dl[0] if dl else None
    cookies_file = ctx.input_dir / "cookies.txt"
    ctx.drive_io.download_file(raw, cookies_file)
    return cookies_file


def _derive_direct_filename(url: str, output_dir: Path, idx: int) -> Path:
    """Derive a collision-free local filename inside output_dir for a direct HTTP download."""
    parsed = urllib.parse.urlparse(url)
    raw_name = urllib.parse.unquote(Path(parsed.path).name or "").strip()
    safe_name = "".join(ch for ch in raw_name if ch not in '/\\:*?"<>|\r\n')
    if not safe_name or safe_name in (".", ".."):
        safe_name = f"download_{idx + 1}"
    dst = output_dir / safe_name
    if dst.exists():
        dst = output_dir / f"{dst.stem}_{idx + 1}{dst.suffix}"
    return dst


def _download_direct_url(url: str, output_dir: Path, idx: int) -> Tuple[str, Optional[str]]:
    """Download a direct binary URL (PDF/MP3/ZIP) via aria2c -> curl -> urllib streaming.

    Never falls back to yt-dlp for mode='direct' so binary files on Archive.org or
    Turath are streamed cleanly with retry/backoff instead of parsed as webpages.
    """
    ua = "Mozilla/5.0 (compatible; ColabHubRunner/1.0)"
    if shutil.which("aria2c"):
        res = subprocess.run(
            [
                "aria2c",
                "-x",
                "8",
                "-s",
                "8",
                "--max-tries=4",
                "--retry-wait=3",
                f"--user-agent={ua}",
                "-d",
                str(output_dir),
                url,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return "direct_aria2c", None
        detail = ((getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")).strip()[-500:]
        raise RuntimeError(f"aria2c gagal mengunduh {url} (exit {res.returncode}): {detail}")

    dst = _derive_direct_filename(url, output_dir, idx)
    if shutil.which("curl"):
        res = subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--retry-delay",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "20",
                "-A",
                ua,
                "-o",
                str(dst),
                url,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return "direct_curl", dst.name
        detail = ((getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")).strip()[-500:]
        raise RuntimeError(f"curl gagal mengunduh {url} (exit {res.returncode}): {detail}")

    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as out:
                shutil.copyfileobj(resp, out, length=262144)
            return "direct_urllib", dst.name
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                break
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"HTTP direct gagal mengunduh {url}: {last_err}")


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

    py_bin: Optional[Path] = None
    deno_path: Optional[str] = None
    yt_env: Optional[Dict[str, str]] = None
    cookies_file: Optional[Path] = None

    if mode != "direct":
        ctx.report_progress(10, "Menyiapkan environment yt-dlp...")
        try:
            py_bin = ensure_recipe_venv(
                "download_to_drive",
                packages=["yt-dlp[default]"],
                system_site_packages=True,
            )
        except Exception:
            py_bin = ensure_recipe_venv(
                "download_to_drive",
                packages=["yt-dlp"],
                system_site_packages=True,
            )

        deno_path = ensure_deno_runtime()
        yt_env = _build_ytdlp_env(deno_path)
        if cookies_id:
            cookies_file = _resolve_cookies_file(ctx, str(cookies_id))
    else:
        ctx.report_progress(10, "Menyiapkan pengunduh langsung (aria2c / curl / HTTP stream)...")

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
        strategy_used = mode
        downloaded_file: Optional[str] = None
        if mode == "direct":
            strategy_used, downloaded_file = _download_direct_url(url, ctx.output_dir, idx)
        else:
            assert py_bin is not None
            if extract_metadata:
                meta = _probe_yt_metadata(py_bin, url, cookies_file, deno_path=deno_path, yt_env=yt_env)
                if meta is not None:
                    metadata_entries.append(meta)

            strategies = build_ytdlp_commands(
                py_bin=py_bin,
                url=url,
                output_dir=ctx.output_dir,
                mode=mode,
                quality=quality,
                max_height=max_height,
                prefer_h264=prefer_h264,
                cookies_file=cookies_file,
                deno_path=deno_path,
            )
            last_res = None
            for s_idx, (label, cmd) in enumerate(strategies):
                res = subprocess.run(cmd, env=yt_env, capture_output=True, text=True, check=False)
                last_res = res
                if res.returncode == 0:
                    strategy_used = label
                    break
                err_s = getattr(res, "stderr", "") or ""
                out_s = getattr(res, "stdout", "") or ""
                if s_idx + 1 >= len(strategies) or not _is_retryable_yt_error(err_s, out_s):
                    break
                ctx.report_progress(
                    15 + int((idx / max(1, len(urls))) * 70),
                    f"Strategi yt-dlp '{label}' gagal; mencoba fallback '{strategies[s_idx + 1][0]}'...",
                    "warn",
                )

            assert last_res is not None
            if last_res.returncode != 0:
                raise RuntimeError(
                    _format_ytdlp_error(
                        url,
                        last_res.returncode,
                        getattr(last_res, "stderr", "") or "",
                        getattr(last_res, "stdout", "") or "",
                    )
                )

        completed_urls.add(url)
        rec: Dict[str, Any] = {"url": url, "mode": mode, "strategy": strategy_used, "status": "downloaded"}
        if downloaded_file:
            rec["filename"] = downloaded_file
        results.append(rec)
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
