"""Zone 1 (Media) Wave 2 Recipe: HyperFrames Long-Form Video Production Pipeline.

Supports 2-Stage Sequential execution (Audio TTS + Transcribe -> Snapshot QA / Segmented MP4 Render)
optimized for locked L4 (24 GB VRAM) and t4_highmem (16 GB VRAM, 51 GB RAM) Colab runtimes.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import time
import wave
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from node_env import DEFAULT_ENV_DIR, ensure_hyperframes_env
from uv_env import build_cuda_ld_library_path, ensure_recipe_venv, resolve_constraints_path, resolve_worker_script_path

RECIPE_META = {
    "name": "hyperframes_render",
    "zone": "media",
    "wave": 2,
    "default_gpu_profile": "l4",
}

MAX_PREVIEW_IMAGE_BYTES = 256 * 1024  # 256 KB ceiling for MCP read_drive_artifact(as_image=true) & Telegram
MAX_PREVIEW_CHART_BYTES = 1_500_000
FIREREDTTS3_GIT_REPO = "https://github.com/FireRedTeam/FireRedTTS3.git"
FIREREDTTS3_HF_REPO = "FireRedTeam/FireRedTTS3"
_FIRERED_SKIP_PKGS = ("torch", "torchaudio", "torchvision", "flash-attn", "flash_attn")
_PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
_COMPOSITION_ID_RE = re.compile(r'data-composition-id\s*=\s*["\']([^"\']+)["\']')
_DURATION_ATTR_RE = re.compile(r'data-duration\s*=\s*["\']([0-9]+(?:\.[0-9]+)?)["\']')
_START_ATTR_RE = re.compile(r'data-start\s*=\s*["\']([0-9]+(?:\.[0-9]+)?)["\']')


def _sanitize_project_id(raw: Any) -> str:
    pid = str(raw or "").strip()
    if not _PROJECT_ID_RE.fullmatch(pid):
        raise ValueError(
            f"project_id tidak valid ('{raw}'). Wajib slug [a-z0-9_-], panjang 1-80 karakter."
        )
    return pid


def _safe_rel_override_path(rel_key: str) -> Path:
    cleaned = rel_key.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        raise ValueError(f"scene_overrides path tidak aman: '{rel_key}'")
    return Path(cleaned)


def _detect_gpu_hardware() -> Dict[str, Any]:
    """Detect GPU name, VRAM (MB), and system RAM (GB) for worker & browser GPU tuning."""
    info: Dict[str, Any] = {
        "has_gpu": False,
        "gpu_name": "",
        "vram_mb": 0,
        "ram_gb": 0.0,
    }
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            info["has_gpu"] = True
            info["gpu_name"] = parts[0]
            if len(parts) >= 2 and parts[1].isdigit():
                info["vram_mb"] = int(parts[1])
    except Exception:
        pass

    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / (1024 * 1024), 1)
                    break
    except Exception:
        pass

    return info


def _select_worker_count(requested_workers: Any, hw: Dict[str, Any]) -> int:
    if isinstance(requested_workers, int) and 1 <= requested_workers <= 24:
        return requested_workers
    vram_mb = int(hw.get("vram_mb") or 0)
    ram_gb = float(hw.get("ram_gb") or 0.0)
    if vram_mb >= 20_000:
        return 6  # L4 / A100 / G4
    if vram_mb >= 14_000 and ram_gb >= 32.0:
        return 4  # t4_highmem
    if vram_mb >= 14_000:
        return 2  # standard T4
    return 4 if ram_gb >= 32.0 else 2


def _extract_archive_safe(archive_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (dst_dir / member.filename).resolve()
                if not str(target).startswith(str(dst_dir.resolve())):
                    raise ValueError(f"Zip entry path traversal terdeteksi: {member.filename}")
            zf.extractall(dst_dir)
    elif name_low.endswith(".tar.zst"):
        subprocess.run(
            ["tar", "-I", "zstd -d", "-xf", str(archive_path), "-C", str(dst_dir)],
            check=True,
        )
    elif name_low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = (dst_dir / member.name).resolve()
                if not str(target).startswith(str(dst_dir.resolve())):
                    raise ValueError(f"Tar entry path traversal terdeteksi: {member.name}")
            tf.extractall(dst_dir)
    else:
        raise ValueError(f"Format arsip bundle tidak didukung: {archive_path.name}")


def _locate_project_root(search_dir: Path) -> Optional[Path]:
    if (search_dir / "index.html").is_file():
        return search_dir
    for cand in sorted(search_dir.rglob("index.html")):
        if cand.is_file():
            return cand.parent
    return None


def _collect_stage_audio_artifacts(input_dir: Path) -> Dict[str, Path]:
    """Locate Stage 0 audio artifacts (narration.wav, mixed_audio.m4a, timings.json, words.json) in input_dir."""
    wanted = ("narration.wav", "mixed_audio.m4a", "timings.json", "words.json", "bgm.wav")
    found: Dict[str, Path] = {}
    if not input_dir.exists():
        return found
    for name in wanted:
        for p in sorted(input_dir.rglob(name)):
            if p.is_file() and p.stat().st_size > 0:
                found[name] = p
                break
    return found


def _prepare_project_workspace(
    ctx: Any,
    project_id: str,
    project_source: str,
    template_id: str,
    scenario_manifest: Optional[Dict[str, Any]],
    scene_overrides: Optional[Dict[str, str]],
    work_root: Path,
) -> Tuple[Path, Dict[str, Path]]:
    """Build local HyperFrames project directory from drive_bundle or template_manifest + Stage 0 audio."""
    project_dir = work_root / "project"
    project_dir.mkdir(parents=True, exist_ok=True)
    stage_audio = _collect_stage_audio_artifacts(ctx.input_dir)

    if project_source == "drive_bundle":
        # Check for archive bundle first (.tar.zst, .tar.gz, .tgz, .zip)
        archives = [
            p
            for p in sorted(ctx.input_dir.rglob("*"))
            if p.is_file()
            and p.name.lower().endswith((".tar.zst", ".tar.gz", ".tgz", ".zip"))
        ]
        extracted_dir = work_root / "extracted_bundle"
        if archives:
            _extract_archive_safe(archives[0], extracted_dir)
            root = _locate_project_root(extracted_dir)
        else:
            root = _locate_project_root(ctx.input_dir)

        if root is not None:
            shutil.copytree(root, project_dir, dirs_exist_ok=True)
        elif not scenario_manifest:
            # Allow audio_only mode without index.html if narration script is inside input_dir
            pass
    elif project_source == "template_manifest":
        # Prefer Drive:/Colab-Hub/assets/templates/<template_id>/, fallback to repo starter template
        synced = False
        if hasattr(ctx.drive_io, "sync_assets_dir"):
            try:
                files = ctx.drive_io.sync_assets_dir(f"templates/{template_id}", project_dir)
                synced = bool(files)
            except Exception:
                synced = False
        if not synced:
            repo_tpl = Path(__file__).resolve().parents[1] / "assets" / "templates" / template_id
            if repo_tpl.is_dir():
                shutil.copytree(repo_tpl, project_dir, dirs_exist_ok=True)
                synced = True
        if not synced:
            raise FileNotFoundError(
                f"Template '{template_id}' tidak ditemukan di Drive:/Colab-Hub/assets/templates/{template_id} "
                f"maupun repo lokal assets/templates/{template_id}."
            )

    if isinstance(scenario_manifest, dict) and scenario_manifest:
        (project_dir / "project_manifest.json").write_text(
            json.dumps(scenario_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if isinstance(scene_overrides, dict):
        for rel_key, content in scene_overrides.items():
            rel_path = _safe_rel_override_path(str(rel_key))
            target = project_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")

    # Merge Stage 0 audio artifacts into project/assets/audio/ and project/timings.json
    if stage_audio:
        audio_dst = project_dir / "assets" / "audio"
        audio_dst.mkdir(parents=True, exist_ok=True)
        for fname, src_path in stage_audio.items():
            shutil.copy2(src_path, audio_dst / fname)
            if fname in ("timings.json", "words.json"):
                shutil.copy2(src_path, project_dir / fname)

    return project_dir, stage_audio


def _extract_narration_acts(
    project_dir: Path,
    scenario_manifest: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract ordered narration acts [{id, text}] from scenario_manifest or project files."""
    if isinstance(scenario_manifest, dict):
        acts_raw = scenario_manifest.get("acts") or scenario_manifest.get("scenes") or []
        acts: List[Dict[str, Any]] = []
        for idx, item in enumerate(acts_raw):
            if isinstance(item, dict):
                txt = str(item.get("narration") or item.get("text") or item.get("script") or "").strip()
                if txt:
                    acts.append({"id": str(item.get("id") or f"act_{idx:02d}"), "text": txt})
            elif isinstance(item, str) and item.strip():
                acts.append({"id": f"act_{idx:02d}", "text": item.strip()})
        if acts:
            return acts
        single_text = str(scenario_manifest.get("narration") or scenario_manifest.get("script") or "").strip()
        if single_text:
            return [{"id": "act_00", "text": single_text}]

    for fname in ("narration_script.json", "script.json", "project_manifest.json"):
        cand = project_dir / fname
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    acts = _extract_narration_acts(project_dir, data)
                    if acts:
                        return acts
            except Exception:
                pass

    for txt_name in ("narration.txt", "script.txt"):
        cand = project_dir / txt_name
        if cand.is_file():
            raw = cand.read_text(encoding="utf-8").strip()
            if raw:
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
                return [{"id": f"act_{i:02d}", "text": p} for i, p in enumerate(paragraphs)]

    return []


def _ffprobe_media(media_path: Path) -> Dict[str, Any]:
    """Run ffprobe JSON inspection and verify non-empty duration/streams."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe gagal untuk {media_path.name}: {(res.stderr or '').strip()[-400:]}")
    data = json.loads(res.stdout or "{}")
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    duration = float(fmt.get("duration") or 0.0)
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    width = int(video_streams[0].get("width") or 0) if video_streams else 0
    height = int(video_streams[0].get("height") or 0) if video_streams else 0
    return {
        "duration_sec": round(duration, 3),
        "size_bytes": media_path.stat().st_size if media_path.exists() else 0,
        "width": width,
        "height": height,
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "video_codec": video_streams[0].get("codec_name") if video_streams else None,
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
    }


class _HyperFramesTimelineParser(HTMLParser):
    """Extract composition IDs and per-element start/duration bounds from HyperFrames HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.comp_ids: List[str] = []
        self.root_duration: Optional[float] = None
        self.max_elem_end: float = 0.0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        cid = attr_map.get("data-composition-id")
        if cid and cid not in self.comp_ids:
            self.comp_ids.append(cid)

        raw_dur = attr_map.get("data-duration")
        if not raw_dur:
            return
        try:
            dur = float(raw_dur)
        except ValueError:
            return
        if dur <= 0:
            return

        if cid and self.root_duration is None:
            self.root_duration = dur

        start = 0.0
        raw_start = attr_map.get("data-start")
        if raw_start:
            try:
                start = max(0.0, float(raw_start))
            except ValueError:
                start = 0.0

        elem_end = start + dur
        if elem_end > self.max_elem_end:
            self.max_elem_end = elem_end


def _extract_duration_from_check_report(check_report: Optional[Dict[str, Any]]) -> Optional[float]:
    """Read authoritative compiled film duration from `hyperframes check --json` output if present."""
    if not isinstance(check_report, dict):
        return None
    check_entry = check_report.get("check")
    if not isinstance(check_entry, dict):
        return None
    payload = check_entry.get("output")
    if not isinstance(payload, dict):
        return None

    candidates = [payload]
    for nested_key in ("composition", "timeline", "film", "meta"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            candidates.append(nested)

    for obj in candidates:
        for key in ("duration", "durationSec", "durationSeconds", "totalDuration", "total_duration_sec"):
            val = obj.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        frames = obj.get("frames") or obj.get("totalFrames")
        fps = obj.get("fps")
        if isinstance(frames, (int, float)) and isinstance(fps, (int, float)) and frames > 0 and fps > 0:
            return float(frames) / float(fps)
    return None


def _estimate_project_timeline(
    project_dir: Path,
    stage_audio: Dict[str, Path],
    check_report: Optional[Dict[str, Any]] = None,
) -> Tuple[float, List[str]]:
    """Estimate total composition duration (seconds) and list of sub-composition IDs.

    Priority for duration avoids over-estimating beyond the compiled HyperFrames film length
    (which would cause out-of-range segments to fail with "holds no frame"):
    1. `hyperframes check --json` reported duration/frames
    2. Root composition `data-duration` in `index.html`
    3. Per-element `data-start + data-duration` max in `index.html` (never mixing max(dur) + max(start) across tags)
    4. `timings.json` from Stage 0 audio
    5. Per-element max in `compositions/*.html`
    6. Fallback 60.0s
    """
    comp_ids: List[str] = []
    index_root_dur: Optional[float] = None
    index_max_end = 0.0
    comp_max_end = 0.0

    index_html = project_dir / "index.html"
    if index_html.is_file():
        try:
            parser = _HyperFramesTimelineParser()
            parser.feed(index_html.read_text(encoding="utf-8", errors="ignore"))
            for cid in parser.comp_ids:
                if cid not in comp_ids:
                    comp_ids.append(cid)
            index_root_dur = parser.root_duration
            index_max_end = parser.max_elem_end
        except Exception:
            pass

    comp_dir = project_dir / "compositions"
    if comp_dir.is_dir():
        for hf in sorted(comp_dir.glob("*.html")):
            try:
                parser = _HyperFramesTimelineParser()
                parser.feed(hf.read_text(encoding="utf-8", errors="ignore"))
                for cid in parser.comp_ids:
                    if cid not in comp_ids:
                        comp_ids.append(cid)
                cand = parser.root_duration or parser.max_elem_end
                if cand > comp_max_end:
                    comp_max_end = cand
            except Exception:
                pass

    check_dur = _extract_duration_from_check_report(check_report)
    if check_dur and check_dur > 0:
        return check_dur, comp_ids
    if index_root_dur and index_root_dur > 0:
        return index_root_dur, comp_ids
    if index_max_end > 0:
        return index_max_end, comp_ids

    # Fallback: timings.json from Stage 0 (only when index.html has no explicit duration)
    timings_path = project_dir / "timings.json"
    if not timings_path.is_file() and "timings.json" in stage_audio:
        timings_path = stage_audio["timings.json"]
    if timings_path.is_file():
        try:
            tdata = json.loads(timings_path.read_text(encoding="utf-8"))
            if isinstance(tdata, dict):
                dur = float(tdata.get("total_duration_sec") or tdata.get("duration") or 0.0)
                if dur > 0:
                    return dur, comp_ids
        except Exception:
            pass

    if comp_max_end > 0:
        return comp_max_end, comp_ids

    return 60.0, comp_ids


def _build_preview_contact_sheet(
    image_paths: List[Path],
    output_path: Path,
    max_bytes: int = MAX_PREVIEW_IMAGE_BYTES,
) -> Path:
    """Compose a QA contact sheet grid compressed strictly <= max_bytes (default 256 KB for MCP image preview)."""
    from PIL import Image

    if not image_paths:
        raise RuntimeError("Tidak ada frame snapshot untuk membuat preview_chart.png.")

    selected = image_paths[:9]
    cols = min(3, len(selected))
    rows = math.ceil(len(selected) / cols)

    # Iteratively shrink tile dimensions / quantize palette until <= max_bytes
    for tile_w in (420, 340, 280, 220, 180):
        imgs = []
        try:
            for p in selected:
                im = Image.open(p).convert("RGB")
                ratio = tile_w / max(1, im.width)
                tile_h = max(60, int(round(im.height * ratio)))
                imgs.append(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS))

            cell_h = max(im.height for im in imgs)
            pad = 8
            sheet_w = cols * tile_w + (cols + 1) * pad
            sheet_h = rows * cell_h + (rows + 1) * pad
            sheet = Image.new("RGB", (sheet_w, sheet_h), color=(18, 20, 26))
            for idx, im in enumerate(imgs):
                r, c = divmod(idx, cols)
                x = pad + c * (tile_w + pad)
                y = pad + r * (cell_h + pad) + (cell_h - im.height) // 2
                sheet.paste(im, (x, y))

            # Quantize to 256-color adaptive PNG for crisp UI text at tiny byte size
            quant = sheet.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
            quant.save(output_path, format="PNG", optimize=True)
            if output_path.stat().st_size <= max_bytes:
                return output_path
        finally:
            for im in imgs:
                im.close()

    # Final safety clamp if still slightly above max_bytes
    with Image.open(output_path) as im:
        small = im.convert("RGB").resize((480, max(120, int(im.height * 480 / max(1, im.width)))))
        small.quantize(colors=96).save(output_path, format="PNG", optimize=True)
    return output_path


def _run_streaming_command(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    ctx: Any,
    progress_pct: int,
    label: str,
    heartbeat_sec: float = 30.0,
) -> Tuple[int, str]:
    """Run subprocess while streaming stdout/stderr and emitting periodic progress heartbeats."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines: List[str] = []
    last_hb = time.monotonic()
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip()
        if line:
            tail_lines.append(line)
            if len(tail_lines) > 120:
                tail_lines.pop(0)
        now = time.monotonic()
        if now - last_hb >= heartbeat_sec:
            ctx.report_progress(progress_pct, f"{label}: {line[-120:] if line else 'running...'}", "info")
            last_hb = now
    rc = proc.wait()
    return rc, "\n".join(tail_lines)


def _resolve_fireredtts3_model_dir(tts_cache_dir: Path) -> Optional[Path]:
    """Locate direct FireRedTTS3 weights directory from pretrained_models/ or HF_HOME snapshot cache."""
    pretrained_sub = tts_cache_dir / "pretrained_models"
    if pretrained_sub.is_dir() and any(pretrained_sub.iterdir()):
        return pretrained_sub
    hf_snaps = tts_cache_dir / "hub" / "models--FireRedTeam--FireRedTTS3" / "snapshots"
    if hf_snaps.is_dir():
        snaps = sorted(
            (p for p in hf_snaps.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if snaps:
            return snaps[0]
    return None


def _filter_fireredtts3_requirements(req_path: Path, dst_path: Path) -> bool:
    """Write filtered requirements.txt excluding system CUDA torch/flash-attn packages."""
    if not req_path.is_file():
        return False
    kept: List[str] = []
    for raw_line in req_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        pkg_name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip().lower()
        if pkg_name in _FIRERED_SKIP_PKGS:
            continue
        kept.append(line)
    if not kept:
        return False
    dst_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return True


def _ensure_fireredtts3_runtime(ctx: Any, tts_cache_dir: Path, work_root: Path) -> Tuple[Path, Path, Path]:
    """Ensure FireRedTTS3 source repo, model weights, and isolated Python venv are importable."""
    tts_cache_dir.mkdir(parents=True, exist_ok=True)
    if not any(tts_cache_dir.iterdir()):
        if hasattr(ctx.drive_io, "sync_cache_bundle"):
            ctx.drive_io.sync_cache_bundle("tts_fireredtts3", tts_cache_dir)

    repo_dir = tts_cache_dir / "repo"
    if not (repo_dir / "fireredtts3").is_dir():
        ctx.report_progress(22, "Meng-clone source repo FireRedTTS3 ke cache lokal...")
        subprocess.run(
            ["git", "clone", "--depth", "1", FIREREDTTS3_GIT_REPO, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
        )

    py_bin = ensure_recipe_venv(
        "hyperframes_fireredtts3",
        packages=["huggingface_hub", "soundfile", "einops"],
        system_site_packages=True,
    )

    model_dir = _resolve_fireredtts3_model_dir(tts_cache_dir)
    if model_dir is None:
        ctx.report_progress(26, "Mengunduh bobot FireRedTTS3 dari Hugging Face...")
        pretrained_dir = tts_cache_dir / "pretrained_models"
        pretrained_dir.mkdir(parents=True, exist_ok=True)
        dl_env = dict(os.environ)
        dl_env["HF_HOME"] = str(tts_cache_dir)
        hf_tok = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
        if hf_tok:
            dl_env["HF_TOKEN"] = hf_tok
        dl_script = (
            "import os, sys\n"
            "from huggingface_hub import snapshot_download\n"
            "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], token=os.environ.get('HF_TOKEN') or None)\n"
        )
        subprocess.run(
            [str(py_bin), "-c", dl_script, FIREREDTTS3_HF_REPO, str(pretrained_dir)],
            env=dl_env,
            check=True,
        )
        model_dir = pretrained_dir

    check_env = dict(os.environ)
    existing_pp = check_env.get("PYTHONPATH", "")
    check_env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{existing_pp}" if existing_pp else str(repo_dir)
    verify_cmd = [str(py_bin), "-c", "from fireredtts3.core import FireRedTTS3, FireRedTTS3Instruct"]
    probe = subprocess.run(verify_cmd, env=check_env, capture_output=True, text=True)
    if probe.returncode != 0:
        ctx.report_progress(30, "Memasang dependensi Python FireRedTTS3 ke venv terisolasi...")
        filtered_req = work_root / "fireredtts3_requirements_filtered.txt"
        if _filter_fireredtts3_requirements(repo_dir / "requirements.txt", filtered_req):
            uv_bin = shutil.which("uv")
            if uv_bin:
                subprocess.run(
                    [uv_bin, "pip", "install", "--python", str(py_bin), "-r", str(filtered_req)],
                    check=True,
                )
            else:
                subprocess.run(
                    [str(py_bin), "-m", "pip", "install", "-r", str(filtered_req)],
                    check=True,
                )
        reprobe = subprocess.run(verify_cmd, env=check_env, capture_output=True, text=True)
        if reprobe.returncode != 0:
            err_tail = ((reprobe.stderr or "") + "\n" + (reprobe.stdout or "")).strip()[-1000:]
            raise RuntimeError(
                f"FireRedTTS3 gagal diverifikasi (`import fireredtts3.core`) menggunakan {py_bin}:\n{err_tail}"
            )

    return py_bin, repo_dir, model_dir


def _concat_pcm_wavs_with_timings(
    act_entries: List[Tuple[str, str, Path]],
    out_wav: Path,
    pause_sec: float,
) -> Tuple[List[Dict[str, Any]], float]:
    """Concatenate mono 16-bit PCM WAV files per act and return exact deterministic act timings."""
    if not act_entries:
        raise ValueError("Daftar file WAV per babak kosong.")

    act_records: List[Dict[str, Any]] = []
    cursor = 0.0
    params_ref: Optional[Tuple[int, int, int]] = None
    frames_out: List[bytes] = []

    for idx, (act_id, text, wav_path) in enumerate(act_entries):
        with wave.open(str(wav_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
        if params_ref is None:
            params_ref = (nchannels, sampwidth, framerate)
        dur = float(nframes) / float(framerate) if framerate > 0 else 0.0
        act_records.append(
            {
                "id": act_id,
                "file": wav_path.name,
                "start_sec": round(cursor, 4),
                "end_sec": round(cursor + dur, 4),
                "duration_sec": round(dur, 4),
                "text": text,
            }
        )
        frames_out.append(raw)
        cursor += dur
        if pause_sec > 0 and idx + 1 < len(act_entries):
            pause_frames = max(0, int(round(pause_sec * params_ref[2])))
            if pause_frames > 0:
                frames_out.append(b"\x00" * (pause_frames * params_ref[0] * params_ref[1]))
                cursor += float(pause_frames) / float(params_ref[2])

    assert params_ref is not None
    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(params_ref[0])
        out_wf.setsampwidth(params_ref[1])
        out_wf.setframerate(params_ref[2])
        out_wf.writeframes(b"".join(frames_out))

    return act_records, round(cursor, 4)


def _run_audio_stage(
    ctx: Any,
    project_id: str,
    project_dir: Path,
    stage_audio: Dict[str, Path],
    scenario_manifest: Optional[Dict[str, Any]],
    tts_cfg: Dict[str, Any],
    bgm_cfg: Dict[str, Any],
    transcribe_vo: bool,
    work_root: Path,
    project_drive_dirs: Dict[str, str],
) -> Dict[str, Any]:
    """Stage 0: Isolated TTS synthesis (FireRedTTS3 / edge_tts / prebuilt_assets) -> Transcribe -> BGM mix."""
    audio_out_dir = work_root / "stage0_audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    engine = str(tts_cfg.get("engine") or "fireredtts3").strip().lower()
    language = str(tts_cfg.get("language") or "auto").strip().lower()
    pause_sec = float(tts_cfg.get("pause_between_acts_sec") or 0.35)

    tts_meta: Dict[str, Any] = {"engine": engine, "language": language}
    narration_wav = audio_out_dir / "narration.wav"

    if engine == "prebuilt_assets":
        prebuilt_candidates = [
            stage_audio.get("narration.wav"),
            project_dir / "assets" / "audio" / "narration.wav",
            project_dir / "assets" / "narration.wav",
            project_dir / "assets" / "vo.wav",
            project_dir / "assets" / "audio" / "vo.wav",
            stage_audio.get("mixed_audio.m4a"),
            project_dir / "assets" / "audio" / "mixed_audio.m4a",
            project_dir / "assets" / "vo.mp3",
            project_dir / "assets" / "audio" / "vo.mp3",
            project_dir / "assets" / "narration.mp3",
            project_dir / "assets" / "audio" / "narration.mp3",
            project_dir / "assets" / "vo.m4a",
            project_dir / "assets" / "narration.m4a",
        ]
        matched_src = next(
            (p for p in prebuilt_candidates if p is not None and p.is_file() and p.stat().st_size > 0),
            None,
        )
        if matched_src is not None and matched_src.suffix.lower() == ".wav":
            shutil.copy2(matched_src, narration_wav)
        elif matched_src is not None:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(matched_src), "-ac", "1", "-ar", "24000", str(narration_wav)],
                check=True,
                capture_output=True,
            )
        else:
            raise FileNotFoundError(
                "tts.engine='prebuilt_assets' tetapi narration.wav / mixed_audio.m4a / vo.mp3 tidak ditemukan."
            )
        tts_meta["source"] = "prebuilt_assets"
        tts_meta["source_file"] = matched_src.name
    else:
        acts = _extract_narration_acts(project_dir, scenario_manifest)
        if not acts:
            raise ValueError(
                "Mode 'audio_only' memerlukan naskah narasi di scenario_manifest.acts/narration "
                "atau file narration_script.json / narration.txt dalam bundle proyek."
            )
        manifest_file = work_root / "tts_input_manifest.json"
        manifest_file.write_text(json.dumps({"acts": acts}, ensure_ascii=False, indent=2), encoding="utf-8")

        if engine == "fireredtts3":
            ctx.report_progress(18, "Memulihkan cache & runtime FireRedTTS3 (tts_fireredtts3.tar.zst)...")
            tts_cache_dir = ctx.cache_dir / "tts_fireredtts3"
            firered_py, firered_repo, firered_model_dir = _ensure_fireredtts3_runtime(
                ctx, tts_cache_dir, work_root
            )

            # Resolve optional reference audio from Drive
            ref_audio_path = ""
            ref_drive_id = str(tts_cfg.get("reference_audio_drive_id") or "").strip()
            if ref_drive_id:
                ref_local = work_root / "reference_voice.wav"
                ctx.drive_io.download_file(ref_drive_id, ref_local)
                ref_audio_path = str(ref_local)

            worker_script = resolve_worker_script_path("fireredtts3_worker.py")
            ctx.report_progress(35, f"Menjalankan FireRedTTS3 dalam subprocess terisolasi ({len(acts)} babak)...")
            worker_env = dict(os.environ)
            existing_pp = worker_env.get("PYTHONPATH", "")
            worker_env["PYTHONPATH"] = f"{firered_repo}{os.pathsep}{existing_pp}" if existing_pp else str(firered_repo)
            worker_env["HF_HOME"] = str(tts_cache_dir)
            worker_cmd = [
                str(firered_py),
                str(worker_script),
                "--manifest",
                str(manifest_file),
                "--model-dir",
                str(firered_model_dir),
                "--output-dir",
                str(audio_out_dir),
                "--variant",
                str(tts_cfg.get("variant") or ""),
                "--dtype",
                str(tts_cfg.get("dtype") or "auto"),
                "--attention",
                str(tts_cfg.get("attention") or "auto"),
                "--language",
                language,
                "--reference-audio",
                ref_audio_path,
                "--reference-text",
                str(tts_cfg.get("reference_text") or ""),
                "--voice-instruction",
                str(tts_cfg.get("voice_instruction") or ""),
                "--pause-sec",
                str(pause_sec),
            ]
            rc, tail = _run_streaming_command(
                worker_cmd,
                cwd=work_root,
                env=worker_env,
                ctx=ctx,
                progress_pct=45,
                label="FireRedTTS3",
            )
            if rc != 0:
                raise RuntimeError(f"FireRedTTS3 worker gagal (exit {rc}):\n{tail[-1200:]}")
            tts_manifest_path = audio_out_dir / "tts_manifest.json"
            if tts_manifest_path.is_file():
                tts_meta.update(json.loads(tts_manifest_path.read_text(encoding="utf-8")))
        elif engine == "edge_tts":
            ctx.report_progress(30, f"Menghasilkan narasi prototipe dengan edge-tts ({len(acts)} babak)...")
            py_bin = ensure_recipe_venv(
                "hyperframes_audio",
                packages=["edge-tts"],
                constraints_path=resolve_constraints_path("hyperframes_render.txt"),
                system_site_packages=True,
            )
            voice_map = {
                "id": "id-ID-ArdiNeural",
                "ar": "ar-SA-HamedNeural",
                "en": "en-US-AndrewNeural",
            }
            voice = str(tts_cfg.get("voice_instruction") or voice_map.get(language, "id-ID-ArdiNeural"))
            script = (
                "import asyncio, sys, edge_tts\n"
                "async def main():\n"
                "    c = edge_tts.Communicate(sys.argv[1], sys.argv[2])\n"
                "    await c.save(sys.argv[3])\n"
                "asyncio.run(main())\n"
            )
            act_wav_entries: List[Tuple[str, str, Path]] = []
            for idx, act in enumerate(acts):
                act_text = str(act.get("text") or "").strip()
                if not act_text:
                    continue
                act_id = str(act.get("id") or f"act_{idx:02d}")
                safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", act_id) or f"act_{idx:02d}"
                mp3_tmp = work_root / f"edge_{safe_id}.mp3"
                act_wav = audio_out_dir / f"{safe_id}.wav"
                subprocess.run([str(py_bin), "-c", script, act_text, voice, str(mp3_tmp)], check=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(mp3_tmp),
                        "-ac",
                        "1",
                        "-ar",
                        "24000",
                        "-sample_fmt",
                        "s16",
                        str(act_wav),
                    ],
                    check=True,
                    capture_output=True,
                )
                act_wav_entries.append((act_id, act_text, act_wav))

            act_records, total_dur = _concat_pcm_wavs_with_timings(act_wav_entries, narration_wav, pause_sec)
            tts_meta.update(
                {
                    "voice": voice,
                    "sample_rate": 24000,
                    "total_duration_sec": total_dur,
                    "narration_file": narration_wav.name,
                    "acts": act_records,
                }
            )
            (audio_out_dir / "tts_manifest.json").write_text(
                json.dumps(tts_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            raise ValueError(f"TTS engine tidak dikenal: '{engine}'")

    # Transcribe VO -> words.json & timings.json (VRAM is now 0% because FireRedTTS3 subprocess exited)
    timings_path = audio_out_dir / "timings.json"
    words_path = audio_out_dir / "words.json"
    existing_timings = stage_audio.get("timings.json") or (project_dir / "timings.json")

    if not transcribe_vo:
        if existing_timings and existing_timings.is_file():
            shutil.copy2(existing_timings, timings_path)
        else:
            probe_audio = _ffprobe_media(narration_wav) if narration_wav.is_file() else {"duration_sec": 0.0}
            dur_val = probe_audio["duration_sec"] or tts_meta.get("total_duration_sec") or 0.0
            timings_path.write_text(
                json.dumps(
                    {
                        "project_id": project_id,
                        "engine": "skipped",
                        "language": language,
                        "total_duration_sec": dur_val,
                        "acts": tts_meta.get("acts") or [],
                        "words": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            words_path.write_text(
                json.dumps({"language": language, "duration": dur_val, "words": [], "skipped": True}, indent=2),
                encoding="utf-8",
            )
    else:
        ctx.report_progress(65, "Mengekstrak word-level timestamps (faster-whisper)...")
        words: List[Dict[str, Any]] = []
        transcribe_engine_used = "tts_manifest_fallback"
        asr_error_msg: Optional[str] = None
        try:
            whisper_cache_dir = ctx.cache_dir / "audio_whisper_large_v3"
            if not whisper_cache_dir.exists() or not any(whisper_cache_dir.iterdir()):
                if hasattr(ctx.drive_io, "sync_cache_bundle"):
                    ctx.drive_io.sync_cache_bundle("audio_whisper_large_v3", whisper_cache_dir)

            py_bin = ensure_recipe_venv(
                "hyperframes_asr",
                packages=["faster-whisper"],
                constraints_path=resolve_constraints_path("hyperframes_render.txt"),
                system_site_packages=True,
            )
            asr_env = dict(os.environ)
            if whisper_cache_dir.exists():
                asr_env["HF_HOME"] = str(whisper_cache_dir)
            ld_path = build_cuda_ld_library_path(py_bin, asr_env)
            if ld_path:
                asr_env["LD_LIBRARY_PATH"] = ld_path
            asr_script = (
                "import json, subprocess, sys\n"
                "import numpy as np\n"
                "from faster_whisper import WhisperModel\n"
                "wav, out_json, lang = sys.argv[1], sys.argv[2], sys.argv[3]\n"
                "raw_pcm = subprocess.check_output([\n"
                "    'ffmpeg', '-v', 'error', '-i', wav, '-f', 'f32le', '-ac', '1', '-ar', '16000', 'pipe:1'\n"
                "])\n"
                "audio_np = np.frombuffer(raw_pcm, dtype=np.float32)\n"
                "try:\n"
                "    model = WhisperModel('large-v3', device='cuda', compute_type='float16')\n"
                "except Exception as cuda_exc:\n"
                "    print(f'CUDA faster-whisper fallback ke CPU small/int8: {cuda_exc}', file=sys.stderr)\n"
                "    model = WhisperModel('small', device='cpu', compute_type='int8')\n"
                "segs, info = model.transcribe(audio_np, language=None if lang=='auto' else lang, word_timestamps=True)\n"
                "words = []\n"
                "for s in segs:\n"
                "    for w in (s.words or []):\n"
                "        words.append({'word': w.word.strip(), 'start': round(w.start, 3), 'end': round(w.end, 3)})\n"
                "open(out_json, 'w', encoding='utf-8').write(json.dumps({'language': info.language, 'duration': round(info.duration, 3), 'words': words}, ensure_ascii=False, indent=2))\n"
            )
            subprocess.run(
                [str(py_bin), "-c", asr_script, str(narration_wav), str(words_path), language],
                env=asr_env,
                check=True,
                capture_output=True,
                text=True,
            )
            parsed_w = json.loads(words_path.read_text(encoding="utf-8"))
            words = list(parsed_w.get("words") or [])
            transcribe_engine_used = "faster_whisper"
        except subprocess.CalledProcessError as exc:
            stderr_tail = (exc.stderr or exc.stdout or str(exc)).strip()[-500:]
            asr_error_msg = f"exit {exc.returncode}: {stderr_tail}"
            ctx.report_progress(
                68,
                f"Peringatan: ASR faster-whisper gagal ({asr_error_msg[:220]}); memakai tts_manifest_fallback.",
                "warning",
            )
            probe = _ffprobe_media(narration_wav) if narration_wav.is_file() else {"duration_sec": 0.0}
            words_path.write_text(
                json.dumps({"language": language, "duration": probe["duration_sec"], "words": [], "error": asr_error_msg}, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            asr_error_msg = f"{type(exc).__name__}: {exc}"
            ctx.report_progress(
                68,
                f"Peringatan: ASR faster-whisper gagal ({asr_error_msg[:220]}); memakai tts_manifest_fallback.",
                "warning",
            )
            probe = _ffprobe_media(narration_wav) if narration_wav.is_file() else {"duration_sec": 0.0}
            words_path.write_text(
                json.dumps({"language": language, "duration": probe["duration_sec"], "words": [], "error": asr_error_msg}, indent=2),
                encoding="utf-8",
            )

        probe_audio = _ffprobe_media(narration_wav) if narration_wav.is_file() else {"duration_sec": 0.0}
        timings_payload: Dict[str, Any] = {
            "project_id": project_id,
            "engine": transcribe_engine_used,
            "language": language,
            "total_duration_sec": probe_audio["duration_sec"] or tts_meta.get("total_duration_sec") or 0.0,
            "acts": tts_meta.get("acts") or [],
            "words": words,
        }
        if asr_error_msg:
            timings_payload["asr_error"] = asr_error_msg
        timings_path.write_text(json.dumps(timings_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Optional BGM & FFmpeg auto-ducking -> mixed_audio.m4a
    bgm_source = str(bgm_cfg.get("source") or "none").strip().lower()
    duck_db = float(bgm_cfg.get("duck_db") if bgm_cfg.get("duck_db") is not None else -14.0)
    fade_out_sec = float(bgm_cfg.get("fade_out_sec") if bgm_cfg.get("fade_out_sec") is not None else 2.5)
    mixed_audio = audio_out_dir / "mixed_audio.m4a"
    bgm_wav: Optional[Path] = None

    if bgm_source == "prebuilt_assets":
        cand = stage_audio.get("bgm.wav") or (project_dir / "assets" / "audio" / "bgm.wav")
        if cand and cand.is_file():
            bgm_wav = cand
    elif bgm_source == "drive_asset":
        asset_name = str(bgm_cfg.get("asset_filename") or "").strip()
        if asset_name and hasattr(ctx.drive_io, "sync_assets_dir"):
            bgm_dir = work_root / "bgm_assets"
            ctx.drive_io.sync_assets_dir("audio", bgm_dir)
            cand = bgm_dir / asset_name
            if cand.is_file():
                bgm_wav = cand
    elif bgm_source == "ace_step":
        ctx.report_progress(74, "Mensintesis BGM instrumental dengan ACE-Music/Ace-Step1.5...")
        ace_cache_dir = Path(ctx.cache_dir) / "ace_step"
        ace_cache_dir.mkdir(parents=True, exist_ok=True)
        ace_synced = False
        if getattr(ctx, "cache_hf_to_drive", False) and hasattr(ctx.drive_io, "sync_cache_bundle"):
            ace_synced = bool(ctx.drive_io.sync_cache_bundle("audio_ace_step15", ace_cache_dir))

        ace_constraints = resolve_constraints_path("hyperframes_ace_step.txt")
        ace_py = ensure_recipe_venv(
            "hyperframes_ace_step",
            packages=[
                "huggingface_hub",
                "transformers",
                "diffusers",
                "accelerate",
                "soundfile",
                "einops",
                "numpy",
                "loguru",
                "scipy",
                "vector-quantize-pytorch",
                "toml",
                "diskcache",
                "peft",
                "pywavelets",
            ],
            constraints_path=ace_constraints if ace_constraints.exists() else None,
            system_site_packages=True,
        )
        ace_worker = resolve_worker_script_path("ace_step_bgm_worker.py")
        probe_vo_dur = _ffprobe_media(narration_wav)
        target_bgm_dur = max(10.0, min(240.0, float(probe_vo_dur["duration_sec"]) + 3.0))
        ace_out_wav = audio_out_dir / "bgm.wav"
        ace_cfg_path = work_root / "_ace_step_cfg.json"
        ace_cfg_path.write_text(
            json.dumps(
                {
                    "out_wav": str(ace_out_wav),
                    "cache_dir": str(ace_cache_dir),
                    "prompt": str(bgm_cfg.get("prompt") or "ambient cinematic instrumental background music, no vocals"),
                    "model": str(bgm_cfg.get("model") or "ACE-Music/Ace-Step1.5"),
                    "duration_sec": target_bgm_dur,
                    "bpm": bgm_cfg.get("bpm"),
                    "seed": bgm_cfg.get("seed"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        ace_env = dict(os.environ)
        ace_hub = ace_cache_dir / "hub"
        ace_hub.mkdir(parents=True, exist_ok=True)
        ace_env["HF_HOME"] = str(ace_cache_dir)
        ace_env["HF_HUB_CACHE"] = str(ace_hub)
        ace_env["HUGGINGFACE_HUB_CACHE"] = str(ace_hub)
        ace_env.pop("TRANSFORMERS_CACHE", None)
        hf_tok = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
        if hf_tok:
            ace_env["HF_TOKEN"] = hf_tok
        ace_res = subprocess.run(
            [str(ace_py), str(ace_worker), str(ace_cfg_path)],
            env=ace_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if ace_res.returncode != 0 or not ace_out_wav.is_file():
            tail = ((ace_res.stderr or "") + "\n" + (ace_res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"ACE-Step 1.5 BGM synthesis gagal (exit {ace_res.returncode}):\n{tail}")
        bgm_wav = ace_out_wav
        if (
            getattr(ctx, "cache_hf_to_drive", False)
            and not ace_synced
            and hasattr(ctx.drive_io, "upload_cache_bundle_atomic")
        ):
            ctx.drive_io.upload_cache_bundle_atomic("audio_ace_step15", ace_cache_dir)

    if bgm_wav is not None and bgm_wav.is_file():
        ctx.report_progress(80, "Melakukan mixing narasi + BGM dengan FFmpeg auto-ducking...")
        probe_vo = _ffprobe_media(narration_wav)
        total_dur = max(1.0, float(probe_vo["duration_sec"]))
        fade_start = max(0.0, total_dur - max(0.1, fade_out_sec))
        bgm_vol = round(10 ** (duck_db / 20.0), 4)
        filter_complex = (
            f"[1:a]aloop=loop=-1:size=2e+09,atrim=0:{total_dur:.3f},"
            f"volume={bgm_vol},afade=t=out:st={fade_start:.3f}:d={fade_out_sec:.3f}[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[outa]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(narration_wav),
                "-i",
                str(bgm_wav),
                "-filter_complex",
                filter_complex,
                "-map",
                "[outa]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mixed_audio),
            ],
            check=True,
            capture_output=True,
        )
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(narration_wav),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mixed_audio),
            ],
            check=True,
            capture_output=True,
        )

    # Clean up any leftover ACE-Step temp directory before syncing audio/ to Drive
    shutil.rmtree(audio_out_dir / "_ace_step_out", ignore_errors=True)

    # Copy all audio outputs into ctx.output_dir ($STAGE_0) and Drive:/Colab-Hub/video_projects/<id>/audio/
    for fname in ("narration.wav", "timings.json", "words.json", "mixed_audio.m4a", "tts_manifest.json"):
        src = audio_out_dir / fname
        if src.is_file():
            shutil.copy2(src, ctx.output_dir / fname)

    if project_drive_dirs.get("audio") and hasattr(ctx.drive_io, "upload_dir_to_folder"):
        ctx.drive_io.upload_dir_to_folder(
            audio_out_dir,
            parent_id=project_drive_dirs["audio"],
            replace_existing=True,
            preserve_subdirs=False,
        )

    return {
        "tts": tts_meta,
        "bgm_source": bgm_source,
        "audio_probe": _ffprobe_media(mixed_audio) if mixed_audio.is_file() else {},
    }


def _run_check_gate(
    hf_bin: Path,
    project_dir: Path,
    node_env: Dict[str, str],
    output_dir: Path,
) -> Dict[str, Any]:
    """Run hyperframes doctor --json, lint --json, and check --json."""
    report: Dict[str, Any] = {}
    for subcmd in (["doctor", "--json"], ["lint", ".", "--json"], ["check", ".", "--json"]):
        key = subcmd[0]
        res = subprocess.run(
            [str(hf_bin), *subcmd],
            cwd=str(project_dir),
            env=node_env,
            capture_output=True,
            text=True,
            check=False,
        )
        raw = (res.stdout or "").strip()
        parsed: Any = None
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = raw[-1000:]
        report[key] = {"exit_code": res.returncode, "output": parsed}
    (output_dir / "check_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _run_snapshot_qa_stage(
    ctx: Any,
    project_dir: Path,
    hf_env: Dict[str, Any],
    run_check_gate: bool,
    snapshot_times: Optional[List[float]],
    project_drive_dirs: Dict[str, str],
) -> Dict[str, Any]:
    """Stage 1a: doctor/lint/check + snapshot PNGs + compressed preview_chart.png (<= 256 KB)."""
    hf_bin: Path = hf_env["hyperframes_bin"]
    node_env: Dict[str, str] = hf_env["env"]

    check_report: Dict[str, Any] = {}
    if run_check_gate:
        ctx.report_progress(35, "Menjalankan preflight HyperFrames (doctor -> lint -> check)...")
        check_report = _run_check_gate(hf_bin, project_dir, node_env, ctx.output_dir)

    snap_dir = ctx.output_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_cmd = [str(hf_bin), "snapshot", ".", "--output", str(snap_dir)]
    if snapshot_times:
        times_arg = ",".join(f"{float(t):.2f}" for t in snapshot_times)
        snap_cmd.extend(["--at", times_arg])
    else:
        snap_cmd.extend(["--frames", "6"])

    ctx.report_progress(60, "Merender PNG snapshot QA HyperFrames...")
    rc, tail = _run_streaming_command(
        snap_cmd,
        cwd=project_dir,
        env=node_env,
        ctx=ctx,
        progress_pct=70,
        label="hyperframes snapshot",
    )
    if rc != 0:
        raise RuntimeError(f"hyperframes snapshot gagal (exit {rc}):\n{tail[-1200:]}")

    pngs = sorted(p for p in snap_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)
    if not pngs:
        raise RuntimeError("hyperframes snapshot tidak menghasilkan file PNG di output_dir/snapshots/.")

    preview_path = ctx.output_dir / "preview_chart.png"
    _build_preview_contact_sheet(pngs, preview_path, max_bytes=MAX_PREVIEW_IMAGE_BYTES)

    if project_drive_dirs.get("snapshots") and hasattr(ctx.drive_io, "upload_dir_to_folder"):
        ctx.drive_io.upload_dir_to_folder(
            snap_dir,
            parent_id=project_drive_dirs["snapshots"],
            replace_existing=True,
            preserve_subdirs=False,
        )

    return {
        "check_report": check_report,
        "snapshot_count": len(pngs),
        "preview_bytes": preview_path.stat().st_size,
    }


def _build_render_segments(
    total_duration: float,
    comp_ids: List[str],
    chunk_strategy: str,
    segment_seconds: int,
) -> List[Dict[str, Any]]:
    if chunk_strategy == "single" or total_duration <= segment_seconds:
        return [{"index": 0, "kind": "full", "start": 0.0, "end": round(total_duration, 3)}]
    if chunk_strategy == "by_composition" and len(comp_ids) > 1:
        return [
            {"index": idx, "kind": "composition", "composition_id": cid}
            for idx, cid in enumerate(comp_ids)
        ]
    segments: List[Dict[str, Any]] = []
    cur = 0.0
    idx = 0
    step = float(max(10, segment_seconds))
    while cur < total_duration:
        end = min(total_duration, cur + step)
        if segments and (end - cur) < 0.05:
            segments[-1]["end"] = round(total_duration, 3)
            break
        segments.append({"index": idx, "kind": "range", "start": round(cur, 3), "end": round(end, 3)})
        cur = end
        idx += 1
    return segments


def _run_render_mp4_stage(
    ctx: Any,
    project_id: str,
    project_dir: Path,
    stage_audio: Dict[str, Path],
    hf_env: Dict[str, Any],
    hw: Dict[str, Any],
    resolution: str,
    fps: int,
    quality: str,
    chunk_strategy: str,
    segment_seconds: int,
    soft_slice_minutes: int,
    workers: int,
    run_check_gate: bool,
    work_root: Path,
    project_drive_dirs: Dict[str, str],
) -> Dict[str, Any]:
    """Stage 1b: Segmented GPU render with checkpoint_yield, FFmpeg concat/mux, and ffprobe verification."""
    hf_bin: Path = hf_env["hyperframes_bin"]
    node_env: Dict[str, str] = hf_env["env"]
    t_start = time.monotonic()

    check_report: Dict[str, Any] = {}
    if run_check_gate and not ctx.checkpoint.get("check_done"):
        ctx.report_progress(15, "Menjalankan preflight HyperFrames (doctor -> lint -> check)...")
        check_report = _run_check_gate(hf_bin, project_dir, node_env, ctx.output_dir)

    total_duration, comp_ids = _estimate_project_timeline(project_dir, stage_audio, check_report=check_report)
    segments = _build_render_segments(total_duration, comp_ids, chunk_strategy, segment_seconds)

    completed_map: Dict[str, Dict[str, Any]] = dict(ctx.checkpoint.get("completed_segments") or {})
    seg_dir = work_root / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    use_browser_gpu = bool(hw.get("has_gpu"))
    beginframe_seen = bool(ctx.checkpoint.get("beginframe_capture", False))

    for seg in segments:
        idx = int(seg["index"])
        seg_key = f"seg_{idx:02d}.mp4"
        seg_local = seg_dir / seg_key

        if seg_key in completed_map:
            # Restore already-rendered segment from Drive if resuming on a fresh VM
            if not seg_local.is_file() and completed_map[seg_key].get("drive_id"):
                ctx.drive_io.download_file(completed_map[seg_key]["drive_id"], seg_local)
            continue

        pct = 20 + int((idx / max(1, len(segments))) * 65)
        ctx.report_progress(pct, f"Merender segmen {idx + 1}/{len(segments)} ({seg_key})...")

        def _build_cmd(enable_browser_gpu: bool) -> List[str]:
            cmd = [
                str(hf_bin),
                "render",
                ".",
                "--output",
                str(seg_local),
                "--fps",
                str(fps),
                "--quality",
                quality,
                "--workers",
                str(workers),
            ]
            if hw.get("has_gpu"):
                cmd.append("--gpu")
            if enable_browser_gpu:
                cmd.append("--browser-gpu")
            else:
                cmd.append("--no-browser-gpu")
            if resolution and resolution != "from_project":
                cmd.extend(["--resolution", resolution])
            if seg["kind"] == "range":
                cmd.extend(["--start", str(seg["start"]), "--end", str(seg["end"])])
            elif seg["kind"] == "composition":
                comp_html = project_dir / "compositions" / f"{seg['composition_id']}.html"
                if comp_html.is_file():
                    cmd.extend(["-c", str(comp_html)])
            return cmd

        rc, tail = _run_streaming_command(
            _build_cmd(use_browser_gpu),
            cwd=project_dir,
            env=node_env,
            ctx=ctx,
            progress_pct=pct,
            label=f"render {seg_key}",
        )
        if rc != 0 and use_browser_gpu:
            # Safe fallback without --browser-gpu when headless WebGL probe fails
            ctx.report_progress(pct, f"WebGL GPU gagal pada {seg_key}, fallback ke --no-browser-gpu...", "warning")
            use_browser_gpu = False
            rc, tail = _run_streaming_command(
                _build_cmd(False),
                cwd=project_dir,
                env=node_env,
                ctx=ctx,
                progress_pct=pct,
                label=f"render {seg_key} (sw)",
            )
        if rc != 0 or not seg_local.is_file() or seg_local.stat().st_size == 0:
            raise RuntimeError(f"Render segmen {seg_key} gagal (exit {rc}):\n{tail[-1200:]}")

        if "beginframe" in tail.lower():
            beginframe_seen = True

        seg_drive_id = ""
        if project_drive_dirs.get("segments") and hasattr(ctx.drive_io, "upload_file_resumable"):
            meta = ctx.drive_io.upload_file_resumable(
                seg_local,
                parent_id=project_drive_dirs["segments"],
                name=seg_key,
                mime_type="video/mp4",
            )
            seg_drive_id = str(meta.get("id") or "")

        completed_map[seg_key] = {
            "drive_id": seg_drive_id,
            "size_bytes": seg_local.stat().st_size,
        }
        ctx.save_checkpoint(
            {
                "project_id": project_id,
                "check_done": True,
                "beginframe_capture": beginframe_seen,
                "total_segments": len(segments),
                "completed_segments": completed_map,
            }
        )

        # Soft-slice checkpoint_yield so locked GPU runtime stays healthy across long renders
        elapsed_min = (time.monotonic() - t_start) / 60.0
        remaining = len(segments) - len(completed_map)
        if soft_slice_minutes > 0 and remaining > 0 and elapsed_min >= soft_slice_minutes:
            done_pct = 20 + int((len(completed_map) / len(segments)) * 65)
            return {
                "checkpoint_yield": True,
                "progress_pct": done_pct,
                "message": (
                    f"Soft-slice {soft_slice_minutes}m tercapai "
                    f"({len(completed_map)}/{len(segments)} segmen selesai) — melanjutkan otomatis..."
                ),
            }

    # Final Assembly: concat segments + mux master audio from Stage 0
    ctx.report_progress(88, "Menggabungkan segmen MP4 dan muxing audio master...")
    seg_files = [seg_dir / f"seg_{int(s['index']):02d}.mp4" for s in segments]
    concat_mp4 = work_root / "concat_video.mp4"
    if len(seg_files) == 1:
        shutil.copy2(seg_files[0], concat_mp4)
    else:
        concat_list = work_root / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in seg_files) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(concat_mp4)],
            check=True,
            capture_output=True,
        )

    final_mp4 = ctx.output_dir / f"{project_id}_final.mp4"
    master_audio = stage_audio.get("mixed_audio.m4a") or stage_audio.get("narration.wav")
    if master_audio and master_audio.is_file() and master_audio.stat().st_size > 0:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(concat_mp4),
                "-i",
                str(master_audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(final_mp4),
            ],
            check=True,
            capture_output=True,
        )
    else:
        shutil.copy2(concat_mp4, final_mp4)

    probe = _ffprobe_media(final_mp4)
    if not probe["has_video"] or probe["duration_sec"] <= 0:
        raise RuntimeError(f"Verifikasi ffprobe gagal untuk {final_mp4.name}: {probe}")

    # Extract 4 representative frames from final MP4 for preview_chart.png (<= 256 KB)
    thumb_dir = work_root / "final_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(probe["duration_sec"]))
    sample_ts = [round(dur * f, 2) for f in (0.1, 0.35, 0.65, 0.9)]
    thumb_paths: List[Path] = []
    for idx, ts in enumerate(sample_ts):
        tp = thumb_dir / f"thumb_{idx:02d}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(ts), "-i", str(final_mp4), "-frames:v", "1", str(tp)],
            check=False,
            capture_output=True,
        )
        if tp.is_file() and tp.stat().st_size > 0:
            thumb_paths.append(tp)
    preview_path = ctx.output_dir / "preview_chart.png"
    _build_preview_contact_sheet(thumb_paths, preview_path, max_bytes=MAX_PREVIEW_IMAGE_BYTES)

    # Also upload final MP4 copy to Drive:/Colab-Hub/video_projects/<project_id>/renders/
    render_drive_id = ""
    if project_drive_dirs.get("renders") and hasattr(ctx.drive_io, "upload_file_resumable"):
        meta = ctx.drive_io.upload_file_resumable(
            final_mp4,
            parent_id=project_drive_dirs["renders"],
            name=final_mp4.name,
            mime_type="video/mp4",
        )
        render_drive_id = str(meta.get("id") or "")

    return {
        "check_report": check_report,
        "segments_rendered": len(segments),
        "beginframe_capture": beginframe_seen,
        "browser_gpu_used": use_browser_gpu,
        "workers_used": workers,
        "ffprobe": probe,
        "render_drive_id": render_drive_id,
        "preview_bytes": preview_path.stat().st_size,
    }


def _verify_strict_outputs(mode: str, project_id: str, output_dir: Path) -> None:
    """Strict Output-Dir Verification (Fail-Fast): never complete with only SUMMARY_FOR_GEMINI.md."""
    if mode == "audio_only":
        has_audio = any(
            (output_dir / name).is_file() and (output_dir / name).stat().st_size > 0
            for name in ("narration.wav", "mixed_audio.m4a")
        )
        has_timings = (output_dir / "timings.json").is_file() and (output_dir / "timings.json").stat().st_size > 0
        if not has_audio or not has_timings:
            raise RuntimeError(
                "Strict Output Verification gagal (audio_only): wajib menghasilkan narration.wav/mixed_audio.m4a (>0 byte) "
                "dan timings.json di output_dir."
            )
    elif mode == "snapshot_qa":
        snap_dir = output_dir / "snapshots"
        pngs = [p for p in snap_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0] if snap_dir.is_dir() else []
        preview = output_dir / "preview_chart.png"
        if not pngs or not preview.is_file() or not (0 < preview.stat().st_size <= MAX_PREVIEW_CHART_BYTES):
            raise RuntimeError(
                "Strict Output Verification gagal (snapshot_qa): wajib ada >=1 PNG di snapshots/ "
                "dan preview_chart.png (<= 1.5 MB)."
            )
    elif mode == "render_mp4":
        final_mp4 = output_dir / f"{project_id}_final.mp4"
        preview = output_dir / "preview_chart.png"
        if not final_mp4.is_file() or final_mp4.stat().st_size <= 0:
            raise RuntimeError(
                f"Strict Output Verification gagal (render_mp4): {final_mp4.name} tidak ada atau 0 byte."
            )
        if not preview.is_file() or not (0 < preview.stat().st_size <= MAX_PREVIEW_CHART_BYTES):
            raise RuntimeError(
                "Strict Output Verification gagal (render_mp4): preview_chart.png tidak valid atau melebihi 1.5 MB."
            )


def _write_summary(
    output_dir: Path,
    project_id: str,
    mode: str,
    project_source: str,
    hw: Dict[str, Any],
    stage_meta: Dict[str, Any],
    project_drive_dirs: Dict[str, str],
) -> None:
    lines = [
        f"# HyperFrames Pipeline Report — `{project_id}`",
        "",
        f"- **Mode:** `{mode}`",
        f"- **Project Source:** `{project_source}`",
        f"- **Hardware:** `{hw.get('gpu_name') or 'CPU'}` (VRAM `{hw.get('vram_mb', 0)} MB`, RAM `{hw.get('ram_gb', 0)} GB`)",
    ]

    if mode == "render_mp4":
        probe = stage_meta.get("ffprobe") or {}
        lines.extend(
            [
                f"- **Final MP4:** `{project_id}_final.mp4` (`{probe.get('size_bytes', 0):,}` bytes)",
                f"- **Duration / Resolution:** `{probe.get('duration_sec', 0)}s` | `{probe.get('width', 0)}x{probe.get('height', 0)}`",
                f"- **Capture Path:** `beginframe_capture={stage_meta.get('beginframe_capture', False)}`, `browser_gpu={stage_meta.get('browser_gpu_used', False)}`, `workers={stage_meta.get('workers_used', 0)}`",
                f"- **Segments Rendered:** `{stage_meta.get('segments_rendered', 0)}`",
            ]
        )
    elif mode == "snapshot_qa":
        lines.extend(
            [
                f"- **Snapshots Captured:** `{stage_meta.get('snapshot_count', 0)}`",
                f"- **Preview Grid (`preview_chart.png`):** `{stage_meta.get('preview_bytes', 0):,}` bytes (siap dibaca via `read_drive_artifact(as_image=true)`)",
            ]
        )
    elif mode == "audio_only":
        probe = stage_meta.get("audio_probe") or {}
        tts_info = stage_meta.get("tts") or {}
        lines.extend(
            [
                f"- **TTS Engine / Variant:** `{tts_info.get('engine', 'n/a')}` / `{tts_info.get('variant', 'default')}`",
                f"- **Audio Duration:** `{probe.get('duration_sec', 0)}s`",
                f"- **BGM Source:** `{stage_meta.get('bgm_source', 'none')}`",
            ]
        )

    lines.extend(["", "## Direct Media Links"])
    for key in ("project", "audio", "snapshots", "segments", "renders"):
        fid = project_drive_dirs.get(key)
        if fid:
            lines.append(f"- **Drive `{key}/`:** https://drive.google.com/drive/folders/{fid}")
    if stage_meta.get("render_drive_id"):
        lines.append(
            f"- **Final MP4 Direct Link:** https://drive.google.com/file/d/{stage_meta['render_drive_id']}/view"
        )

    check_rep = stage_meta.get("check_report") or {}
    if check_rep:
        lines.extend(["", "## Preflight Gate (`doctor` / `lint` / `check`)"])
        for k, v in check_rep.items():
            lines.append(f"- `{k}`: exit `{v.get('exit_code')}`")

    (output_dir / "SUMMARY_FOR_GEMINI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(ctx: Any) -> Optional[Dict[str, Any]]:
    project_id = _sanitize_project_id(ctx.params.get("project_id"))
    project_source = str(ctx.params.get("project_source") or "drive_bundle").strip().lower()
    mode = str(ctx.params.get("mode") or "snapshot_qa").strip().lower()
    template_id = str(ctx.params.get("template_id") or "roblox_3d").strip()
    resolution = str(
        ctx.params.get("resolution") or ("from_project" if project_source == "drive_bundle" else "portrait")
    ).strip()
    fps = int(ctx.params.get("fps") or 30)
    quality = str(ctx.params.get("quality") or ("delivery" if mode == "render_mp4" else "looks")).strip().lower()
    chunk_strategy = str(ctx.params.get("chunk_strategy") or "by_seconds").strip().lower()
    segment_seconds = int(ctx.params.get("segment_seconds") or 120)
    soft_slice_minutes = int(
        ctx.params.get("soft_slice_minutes") if ctx.params.get("soft_slice_minutes") is not None else 25
    )
    requested_workers = ctx.params.get("workers")
    run_check_gate = bool(
        ctx.params.get("run_check_gate") if ctx.params.get("run_check_gate") is not None else True
    )
    transcribe_vo_raw = ctx.params.get("transcribe_vo")
    transcribe_vo = bool(transcribe_vo_raw) if transcribe_vo_raw is not None else (mode == "audio_only")
    scenario_manifest = ctx.params.get("scenario_manifest")
    scene_overrides = ctx.params.get("scene_overrides")
    tts_cfg = dict(ctx.params.get("tts") or {})
    bgm_cfg = dict(ctx.params.get("bgm") or {})
    snapshot_times = ctx.params.get("snapshot_times")

    hw = _detect_gpu_hardware()
    workers = _select_worker_count(requested_workers, hw)
    work_root = Path(ctx.output_dir).parent / f"hf_work_{project_id}"
    work_root.mkdir(parents=True, exist_ok=True)

    ctx.report_progress(8, f"Menyiapkan workspace proyek '{project_id}' (mode={mode})...")
    project_drive_dirs: Dict[str, str] = {}
    if hasattr(ctx.drive_io, "ensure_video_project_dirs"):
        try:
            project_drive_dirs = ctx.drive_io.ensure_video_project_dirs(project_id)
        except Exception:
            project_drive_dirs = {}

    project_dir, stage_audio = _prepare_project_workspace(
        ctx=ctx,
        project_id=project_id,
        project_source=project_source,
        template_id=template_id,
        scenario_manifest=scenario_manifest if isinstance(scenario_manifest, dict) else None,
        scene_overrides=scene_overrides if isinstance(scene_overrides, dict) else None,
        work_root=work_root,
    )

    if mode == "audio_only":
        stage_meta = _run_audio_stage(
            ctx=ctx,
            project_id=project_id,
            project_dir=project_dir,
            stage_audio=stage_audio,
            scenario_manifest=scenario_manifest if isinstance(scenario_manifest, dict) else None,
            tts_cfg=tts_cfg,
            bgm_cfg=bgm_cfg,
            transcribe_vo=transcribe_vo,
            work_root=work_root,
            project_drive_dirs=project_drive_dirs,
        )
    elif mode in ("snapshot_qa", "render_mp4"):
        ctx.report_progress(12, "Memulihkan runtime HyperFrames (hyperframes_env.tar.zst)...")
        hf_env = ensure_hyperframes_env(
            drive_io=ctx.drive_io,
            env_dir=DEFAULT_ENV_DIR,
            on_heartbeat=lambda msg: ctx.report_progress(14, msg, "info"),
        )
        if mode == "snapshot_qa":
            stage_meta = _run_snapshot_qa_stage(
                ctx=ctx,
                project_dir=project_dir,
                hf_env=hf_env,
                run_check_gate=run_check_gate,
                snapshot_times=snapshot_times if isinstance(snapshot_times, list) else None,
                project_drive_dirs=project_drive_dirs,
            )
        else:
            stage_meta = _run_render_mp4_stage(
                ctx=ctx,
                project_id=project_id,
                project_dir=project_dir,
                stage_audio=stage_audio,
                hf_env=hf_env,
                hw=hw,
                resolution=resolution,
                fps=fps,
                quality=quality,
                chunk_strategy=chunk_strategy,
                segment_seconds=segment_seconds,
                soft_slice_minutes=soft_slice_minutes,
                workers=workers,
                run_check_gate=run_check_gate,
                work_root=work_root,
                project_drive_dirs=project_drive_dirs,
            )
            if stage_meta.get("checkpoint_yield") is True:
                return stage_meta
    else:
        raise ValueError(f"mode hyperframes_render tidak valid: '{mode}'. Pilihan: audio_only, snapshot_qa, render_mp4.")

    _verify_strict_outputs(mode, project_id, ctx.output_dir)
    _write_summary(
        output_dir=ctx.output_dir,
        project_id=project_id,
        mode=mode,
        project_source=project_source,
        hw=hw,
        stage_meta=stage_meta,
        project_drive_dirs=project_drive_dirs,
    )
    ctx.report_progress(92, f"HyperFrames ({mode}) selesai dan terverifikasi.")
    return None
