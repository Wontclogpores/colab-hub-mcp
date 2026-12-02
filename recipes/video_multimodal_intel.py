"""Wave 2 Recipe (Zone 1): 2-Venv Isolated Multimodal Video Intelligence Worker.

Architecture (Sprint 1 — Sprint 2 Omni Drop-in Ready):
- Phase 1 (Audio Subprocess, /tmp/venv_audio): FFmpeg 16kHz mono demux -> Faster-Whisper large-v3-turbo
  (+ optional Demucs denoise & Pyannote diarization) -> segments.json, transcript.md, transcript.srt, optional .apkg
- Phase 2 (3-Layer Smart Keyframe Sampler, CPU): FFmpeg scene-change with accurate VFR pts_time parsing,
  periodic heartbeat filtered by pHash/SSIM, and Audio-Guided Deictic Triggers (AR/ID/EN at t + 1.5s) ->
  global deduplication + max_keyframes cap (priority: deictic > scene > heartbeat) -> keyframes/ + keyframes_index.json
- Phase 3 (Pluggable VisualBackend Subprocess, /tmp/venv_vision):
  * SlidesOcrBackend (Surya OCR full-res + optional Arabic CATT/CAMeLBERT-Tashkeel)
  * SceneVlmBackend (Qwen2.5-VL-7B-Instruct: 4-bit bnb on T4/L4 with <=1024px downscale; BF16 optional on A100)
  * HybridBackend (edge/text density + Arabic/slide heuristic router -> Surya OCR vs Qwen2.5-VL)
- Phase 4 (Temporal Alignment, Reporting & UTF-8 Safe Summary):
  Stitches visual events t_v into enclosing audio segments -> multimodal_timeline.json, multimodal_full.md,
  preview_chart.png (contact sheet + timeline density), report.pdf, SUMMARY_FOR_GEMINI.md (<= 58 KB UTF-8).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from drive_io import JobRevokedError
from reporting import render_report_pdf, save_preview_chart, shape_arabic_text, truncate_utf8_bytes
from uv_env import build_cuda_ld_library_path, ensure_recipe_venv, is_cuda_shared_lib_error

RECIPE_META = {
    "name": "video_multimodal_intel",
    "zone": "media",
    "wave": 2,
    "default_gpu_profile": "l4",
}

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts")
EVENT_PREFIX = "@@COLAB_HUB_EVENT "
SUMMARY_TARGET_MAX_BYTES = 58 * 1024  # 59,392 UTF-8 bytes (< 64 KB runner cap)
HEARTBEAT_INTERVAL_SEC = 40.0  # <= 45s safety margin for STARTUP_GRACE_MS (180s) & HEARTBEAT_WATCHDOG_MS (600s)
MAX_GPU_AUTO_CACHE_UPLOAD_BYTES = 2_500_000_000  # ~2.5 GB safe threshold for synchronous GPU cache upload
BUNDLE_WARM_CACHE_NAME: Dict[str, str] = {
    "audio_whisper": "whisper",
    "vision_surya": "surya",
    "vision_qwen25_vl_4bit": "qwen25_vl_4bit",
    "vision_qwen25_omni_7b": "qwen25_omni_7b",
}

VALID_VISUAL_MODES = ("slides_ocr", "scene_vlm", "hybrid", "omni")
VALID_SAMPLING_STRATEGIES = ("smart_hybrid", "scene_only", "interval")

SOURCE_PRIORITY: Dict[str, int] = {
    "deictic": 3,
    "scene": 2,
    "heartbeat": 1,
}

# Multilingual deictic cue patterns for Audio-Guided Sampling (Phase 2 Layer C)
DEICTIC_KEYWORDS_ID = (
    "lihat",
    "grafik",
    "tabel",
    "slide",
    "layar",
    "diagram",
    "peta",
    "gambar ini",
    "perhatikan",
)
DEICTIC_KEYWORDS_EN = (
    "look at",
    "chart",
    "diagram",
    "slide",
    "screen",
    "table",
    "graph",
    "figure",
    "on the board",
)
DEICTIC_KEYWORDS_AR = (
    "انظر",
    "الجدول",
    "الشكل",
    "الشريحه",
    "الشريحة",
    "السبوره",
    "السبورة",
    "الرسم",
    "الخريطه",
    "الخريطة",
    "الشاشه",
    "الشاشة",
    "لاحظ",
)

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_SHOWINFO_PTS_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


# =============================================================================
# Text, Timestamp & Formatting Helpers
# =============================================================================


def normalize_arabic_for_match(text: str) -> str:
    """Strip Arabic diacritics/tatweel and normalize alef/ta-marbuta for keyword matching."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text or "")
    cleaned = cleaned.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")
    return cleaned


def format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_srt_ts(sec: float) -> str:
    val = max(0.0, float(sec))
    h, rem = divmod(int(val), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((val - int(val)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def normalize_recipe_params(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize runtime params (mirrors TS validator.ts rules)."""
    language = str(raw.get("language") or "ar").strip().lower()
    visual_mode = str(raw.get("visual_mode") or "hybrid").strip().lower()
    if visual_mode not in VALID_VISUAL_MODES:
        raise ValueError(
            f"visual_mode '{visual_mode}' tidak valid. Pilihan: {', '.join(VALID_VISUAL_MODES)}."
        )
    sampling_strategy = str(raw.get("sampling_strategy") or "smart_hybrid").strip().lower()
    if sampling_strategy not in VALID_SAMPLING_STRATEGIES:
        raise ValueError(
            f"sampling_strategy '{sampling_strategy}' tidak valid. Pilihan: {', '.join(VALID_SAMPLING_STRATEGIES)}."
        )
    raw_max_kf = raw.get("max_keyframes")
    max_keyframes = int(raw_max_kf) if raw_max_kf is not None else 90
    if max_keyframes < 1 or max_keyframes > 300:
        raise ValueError(f"max_keyframes harus antara 1 dan 300 (diterima: {max_keyframes}).")

    denoise = bool(raw.get("denoise", False))
    diarize = bool(raw.get("diarize", False))
    tashkeel = bool(raw.get("tashkeel", False))
    analysis_focus = str(raw.get("analysis_focus") or "").strip()
    export_anki = bool(raw.get("export_anki", False))
    cache_upload_large = bool(raw.get("cache_upload_large", False))

    return {
        "language": language,
        "visual_mode": visual_mode,
        "sampling_strategy": sampling_strategy,
        "max_keyframes": max_keyframes,
        "denoise": denoise,
        "diarize": diarize,
        "tashkeel": tashkeel,
        "analysis_focus": analysis_focus,
        "export_anki": export_anki,
        "cache_upload_large": cache_upload_large,
    }


# =============================================================================
# Watchdog-Safe Subprocess Runner (<= 45s Heartbeat Keepalive)
# =============================================================================


def run_subprocess_with_heartbeat(
    cmd: Sequence[str],
    report_progress: Callable[[Optional[int], str, str], None],
    progress_pct: int,
    label: str,
    env: Optional[Dict[str, str]] = None,
    heartbeat_sec: float = HEARTBEAT_INTERVAL_SEC,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> List[str]:
    """Run a heavy subprocess while guaranteeing <=45s progress heartbeats and parsing @@COLAB_HUB_EVENT lines."""
    stop_evt = threading.Event()
    t0 = time.monotonic()
    last_ping = [t0]
    current_pct = [progress_pct]
    proc_ref: List[Optional[subprocess.Popen[str]]] = [None]
    revoked_err: List[Optional[JobRevokedError]] = [None]

    def _terminate_proc() -> None:
        p = proc_ref[0]
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def _keepalive() -> None:
        while not stop_evt.wait(max(0.5, min(heartbeat_sec, 45.0))):
            now = time.monotonic()
            if now - last_ping[0] >= max(0.5, min(heartbeat_sec, 45.0)) * 0.9:
                elapsed = int(now - t0)
                try:
                    report_progress(current_pct[0], f"{label} ({elapsed}s berjalan)...", "info")
                    last_ping[0] = now
                except JobRevokedError as rev_exc:
                    revoked_err[0] = rev_exc
                    _terminate_proc()
                    return
                except Exception:
                    pass

    hb_thread = threading.Thread(target=_keepalive, daemon=True)
    hb_thread.start()

    captured_lines: List[str] = []
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        proc_ref[0] = proc
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith(EVENT_PREFIX):
                payload_str = line[len(EVENT_PREFIX) :].strip()
                try:
                    ev = json.loads(payload_str)
                except Exception:
                    ev = None
                if isinstance(ev, dict):
                    if isinstance(ev.get("progress_pct"), int):
                        current_pct[0] = ev["progress_pct"]
                    if ev.get("message"):
                        try:
                            report_progress(
                                current_pct[0],
                                str(ev["message"]),
                                str(ev.get("level") or "info"),
                            )
                            last_ping[0] = time.monotonic()
                        except JobRevokedError:
                            _terminate_proc()
                            raise
                        except Exception:
                            pass
                    if on_event is not None:
                        try:
                            on_event(ev)
                        except JobRevokedError:
                            _terminate_proc()
                            raise
                        except Exception:
                            pass
            else:
                captured_lines.append(line)
                if len(captured_lines) > 300:
                    captured_lines = captured_lines[-300:]

        rc = proc.wait()
        if revoked_err[0] is not None:
            raise revoked_err[0]
        if rc != 0:
            tail = "\n".join(captured_lines[-25:])
            raise RuntimeError(f"Subprocess '{label}' gagal (exit {rc}):\n{tail}")
        return captured_lines
    finally:
        stop_evt.set()
        hb_thread.join(timeout=1.0)


# =============================================================================
# Phase 2: 3-Layer Smart Keyframe Sampler (Pure CPU, VFR-Safe)
# =============================================================================


def parse_ffmpeg_showinfo_pts(stderr_text: str) -> List[float]:
    """Parse accurate pts_time timestamps from FFmpeg `showinfo` filter output (VFR-safe)."""
    timestamps: List[float] = []
    for match in _SHOWINFO_PTS_RE.finditer(stderr_text or ""):
        try:
            val = float(match.group(1))
            if math.isfinite(val) and val >= 0.0:
                timestamps.append(round(val, 3))
        except ValueError:
            continue
    return timestamps


def extract_deictic_triggers(
    segments: Sequence[Dict[str, Any]],
    offset_sec: float = 1.5,
    video_duration: Optional[float] = None,
    cooldown_sec: float = 6.0,
) -> List[Dict[str, Any]]:
    """Scan ASR segments for ID/EN/AR deictic references and emit keyframe targets at t + offset_sec.

    Applies a deictic cooldown window (default 6.0s) so repeated cues in rapid succession do not
    exhaust the max_keyframes budget early in a lecture.
    """
    triggers: List[Dict[str, Any]] = []
    last_trigger_t: Optional[float] = None
    cooldown = float(cooldown_sec)

    for seg in segments:
        raw_text = str(seg.get("text") or "").strip()
        if not raw_text:
            continue
        lower_text = raw_text.lower()
        norm_ar = normalize_arabic_for_match(raw_text)

        matched_kw: Optional[str] = None
        matched_lang: Optional[str] = None

        for kw in DEICTIC_KEYWORDS_ID:
            if kw in lower_text:
                matched_kw = kw
                matched_lang = "id"
                break
        if matched_kw is None:
            for kw in DEICTIC_KEYWORDS_EN:
                if kw in lower_text:
                    matched_kw = kw
                    matched_lang = "en"
                    break
        if matched_kw is None:
            for kw in DEICTIC_KEYWORDS_AR:
                if normalize_arabic_for_match(kw) in norm_ar:
                    matched_kw = kw
                    matched_lang = "ar"
                    break

        if matched_kw is not None:
            base_t = float(seg.get("start") or 0.0)
            target_t = base_t + float(offset_sec)
            if video_duration is not None and video_duration > 0:
                target_t = min(target_t, max(0.0, video_duration - 0.1))
            rounded_t = round(max(0.0, target_t), 3)
            if cooldown > 0 and last_trigger_t is not None and (rounded_t - last_trigger_t) < cooldown:
                continue
            last_trigger_t = rounded_t
            triggers.append(
                {
                    "timestamp_sec": rounded_t,
                    "source": "deictic",
                    "priority": SOURCE_PRIORITY["deictic"],
                    "cue_keyword": matched_kw,
                    "cue_lang": matched_lang,
                    "cue_text": raw_text[:160],
                }
            )
    return triggers


def generate_heartbeat_timestamps(
    duration_sec: float,
    interval_sec: float = 28.0,
) -> List[Dict[str, Any]]:
    """Generate Layer B periodic heartbeat timestamps (every 25-30s)."""
    if duration_sec <= 0:
        return [{"timestamp_sec": 0.0, "source": "heartbeat", "priority": SOURCE_PRIORITY["heartbeat"]}]
    step = max(10.0, min(30.0, float(interval_sec)))
    out: List[Dict[str, Any]] = []
    t = min(2.0, duration_sec * 0.1)
    while t < duration_sec:
        out.append(
            {
                "timestamp_sec": round(t, 3),
                "source": "heartbeat",
                "priority": SOURCE_PRIORITY["heartbeat"],
            }
        )
        t += step
    return out


def compute_dhash64_from_pixels(rows: Sequence[Sequence[float]]) -> int:
    """Compute a 64-bit difference hash from an 8x9 grayscale pixel grid (pure Python, no GPU)."""
    bits = 0
    for r in range(min(8, len(rows))):
        row = rows[r]
        for c in range(min(8, len(row) - 1)):
            bits = (bits << 1) | (1 if row[c] > row[c + 1] else 0)
    return bits


def compute_image_dhash64(image_path: Path) -> Optional[int]:
    """Compute 64-bit dHash for an image file using Pillow (zero GPU required)."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as img:
            gray = img.convert("L").resize((9, 8))
            pixels = list(gray.getdata())
            rows = [pixels[i * 9 : (i + 1) * 9] for i in range(8)]
            return compute_dhash64_from_pixels(rows)
    except Exception:
        return None


def hamming_distance_64(h1: int, h2: int) -> int:
    return (int(h1) ^ int(h2)).bit_count()


def compute_simple_ssim(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Lightweight global SSIM approximation on downscaled grayscale luminance vectors."""
    n = min(len(vec_a), len(vec_b))
    if n == 0:
        return 1.0
    mean_a = sum(vec_a[:n]) / n
    mean_b = sum(vec_b[:n]) / n
    var_a = sum((vec_a[i] - mean_a) ** 2 for i in range(n)) / n
    var_b = sum((vec_b[i] - mean_b) ** 2 for i in range(n)) / n
    cov = sum((vec_a[i] - mean_a) * (vec_b[i] - mean_b) for i in range(n)) / n
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    denom = (mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2)
    if denom <= 0:
        return 1.0
    return float(((2 * mean_a * mean_b + c1) * (2 * cov + c2)) / denom)


def select_and_cap_keyframes(
    candidates: Sequence[Dict[str, Any]],
    max_keyframes: int,
    min_gap_sec: float = 1.0,
    phash_threshold: int = 6,
    ssim_threshold: float = 0.96,
) -> List[Dict[str, Any]]:
    """Global deduplication + priority-preserving cap (deictic > scene > heartbeat).

    Steps:
    1. Sort candidates by priority DESC, then timestamp ASC.
    2. Deduplicate temporally (within min_gap_sec) and visually (dHash Hamming <= phash_threshold
       or SSIM >= ssim_threshold when fingerprints exist), always retaining higher-priority hits.
    3. Cap to max_keyframes (highest priority wins) and return sorted chronologically.
    """
    if max_keyframes <= 0 or not candidates:
        return []

    normalized: List[Dict[str, Any]] = []
    for c in candidates:
        src = str(c.get("source") or "heartbeat")
        prio = int(c.get("priority") or SOURCE_PRIORITY.get(src, 1))
        entry = dict(c)
        entry["source"] = src
        entry["priority"] = prio
        entry["timestamp_sec"] = round(max(0.0, float(c.get("timestamp_sec") or 0.0)), 3)
        normalized.append(entry)

    # Higher priority first; break ties chronologically
    ordered = sorted(normalized, key=lambda x: (-x["priority"], x["timestamp_sec"]))

    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        ts = cand["timestamp_sec"]
        ph = cand.get("phash")
        luma = cand.get("luma_vec")

        is_dup = False
        for existing in kept:
            if abs(ts - existing["timestamp_sec"]) < min_gap_sec:
                is_dup = True
                break
            ex_ph = existing.get("phash")
            if ph is not None and ex_ph is not None:
                if hamming_distance_64(int(ph), int(ex_ph)) <= phash_threshold:
                    is_dup = True
                    break
            ex_luma = existing.get("luma_vec")
            if luma is not None and ex_luma is not None:
                if compute_simple_ssim(luma, ex_luma) >= ssim_threshold:
                    is_dup = True
                    break

        if not is_dup:
            kept.append(cand)
            if len(kept) >= max_keyframes:
                break

    kept.sort(key=lambda x: x["timestamp_sec"])
    for idx, item in enumerate(kept):
        item["index"] = idx + 1
        item.pop("luma_vec", None)
    return kept


def classify_keyframe_route_from_metrics(
    edge_density: float,
    uniform_bg_ratio: float,
    text_band_score: float,
    has_arabic_cue: bool = False,
) -> str:
    """Deterministic Hybrid router heuristic: decide 'slides_ocr' vs 'scene_vlm'.

    High uniform background + structured horizontal text bands + moderate/high edge density
    characterizes slides, boards, and text-heavy tables -> route to Surya OCR.
    Natural scenes, maps, photographs, or complex visual diagrams -> route to Qwen2.5-VL.
    """
    score = 0.0
    if uniform_bg_ratio >= 0.45:
        score += 0.42
    elif uniform_bg_ratio >= 0.30:
        score += 0.20

    if text_band_score >= 0.35:
        score += 0.38
    elif text_band_score >= 0.22:
        score += 0.18

    if 0.04 <= edge_density <= 0.32:
        score += 0.22
    elif edge_density > 0.32:
        # Very noisy/textured foliage/crowd/photo scenes penalize OCR routing
        score -= 0.15

    if has_arabic_cue and uniform_bg_ratio >= 0.30:
        score += 0.10

    return "slides_ocr" if score >= 0.62 else "scene_vlm"


def analyze_image_routing_metrics(image_path: Path) -> Dict[str, float]:
    """Compute lightweight CPU edge/background/text-band metrics for HybridBackend routing."""
    try:
        from PIL import Image, ImageFilter  # type: ignore

        with Image.open(image_path) as img:
            gray = img.convert("L").resize((256, 144))
            px = list(gray.getdata())
            total = max(1, len(px))

            # Uniform background ratio: share of pixels inside dominant 24-level luminance bucket
            hist = [0] * 11
            for v in px:
                hist[min(10, v // 24)] += 1
            uniform_bg_ratio = max(hist) / total

            # Edge density via Pillow FIND_EDGES
            edges = gray.filter(ImageFilter.FIND_EDGES)
            epx = list(edges.getdata())
            edge_density = sum(1 for v in epx if v >= 45) / total

            # Horizontal text-band score: fraction of rows showing clear text-like edge variance
            w, h = 256, 144
            active_rows = 0
            for y in range(h):
                row_slice = epx[y * w : (y + 1) * w]
                row_edges = sum(1 for v in row_slice if v >= 45) / w
                if 0.04 <= row_edges <= 0.55:
                    active_rows += 1
            text_band_score = active_rows / h

            return {
                "edge_density": round(edge_density, 4),
                "uniform_bg_ratio": round(uniform_bg_ratio, 4),
                "text_band_score": round(text_band_score, 4),
            }
    except Exception:
        return {"edge_density": 0.2, "uniform_bg_ratio": 0.2, "text_band_score": 0.2}


def probe_video_duration(video_path: Path) -> float:
    """Query video duration in seconds via ffprobe (returns 0.0 if unavailable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            val = float(proc.stdout.strip())
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
    return 0.0


def detect_scene_change_timestamps(
    video_path: Path,
    scene_threshold: float = 0.32,
) -> List[Dict[str, Any]]:
    """Run FFmpeg scene detector with showinfo to extract VFR-accurate pts_time values."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            f"select='gt(scene,{scene_threshold})',showinfo",
            "-vsync",
            "vfr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    pts_list = parse_ffmpeg_showinfo_pts(proc.stderr or "")
    return [
        {
            "timestamp_sec": ts,
            "source": "scene",
            "priority": SOURCE_PRIORITY["scene"],
        }
        for ts in pts_list
    ]


def extract_single_frame(video_path: Path, timestamp_sec: float, dst_jpg: Path) -> bool:
    """Extract a single JPEG frame at timestamp_sec using FFmpeg accurate seek."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dst_jpg),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dst_jpg.exists() and dst_jpg.stat().st_size > 0


def run_phase2_keyframe_sampling(
    video_path: Path,
    segments: Sequence[Dict[str, Any]],
    output_dir: Path,
    sampling_strategy: str,
    max_keyframes: int,
    report_progress: Callable[[Optional[int], str, str], None],
) -> List[Dict[str, Any]]:
    """Execute 3-layer smart keyframe sampling on CPU and save keyframes/ + keyframes_index.json."""
    duration = probe_video_duration(video_path)
    if duration <= 0 and segments:
        duration = max(float(s.get("end") or 0.0) for s in segments)

    candidates: List[Dict[str, Any]] = []
    if sampling_strategy in ("smart_hybrid", "scene_only"):
        report_progress(40, "Fase 2: Mendeteksi perpindahan adegan FFmpeg (VFR-safe PTS)...", "info")
        candidates.extend(detect_scene_change_timestamps(video_path))

    if sampling_strategy in ("smart_hybrid", "interval"):
        report_progress(44, "Fase 2: Membangkitkan kandidat heartbeat periodik (28s)...", "info")
        candidates.extend(generate_heartbeat_timestamps(duration, interval_sec=28.0))

    if sampling_strategy == "smart_hybrid":
        report_progress(46, "Fase 2: Memindai deictic triggers audio (AR/ID/EN, t + 1.5s)...", "info")
        candidates.extend(extract_deictic_triggers(segments, offset_sec=1.5, video_duration=duration or None))

    if not candidates:
        candidates.append({"timestamp_sec": 0.0, "source": "heartbeat", "priority": 1})

    # Pre-cap before disk extraction to keep CPU work bounded (keep 2x headroom for pHash dedup)
    pre_candidates = select_and_cap_keyframes(
        candidates,
        max_keyframes=min(max_keyframes * 2, 450),
        min_gap_sec=1.0,
    )

    kf_dir = output_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        extracted: List[Dict[str, Any]] = []
        for idx, cand in enumerate(pre_candidates):
            ts = float(cand["timestamp_sec"])
            tmp_jpg = tmp_root / f"cand_{idx:04d}.jpg"
            if not extract_single_frame(video_path, ts, tmp_jpg):
                continue
            item = dict(cand)
            item["_tmp_path"] = tmp_jpg
            item["phash"] = compute_image_dhash64(tmp_jpg)
            try:
                from PIL import Image  # type: ignore

                with Image.open(tmp_jpg) as im:
                    item["luma_vec"] = list(im.convert("L").resize((32, 18)).getdata())
            except Exception:
                pass
            extracted.append(item)

        final_kfs = select_and_cap_keyframes(
            extracted,
            max_keyframes=max_keyframes,
            min_gap_sec=1.0,
            phash_threshold=6,
            ssim_threshold=0.96,
        )

        keyframes_index: List[Dict[str, Any]] = []
        for idx, kf in enumerate(final_kfs, start=1):
            ts = float(kf["timestamp_sec"])
            ts_ms = int(round(ts * 1000))
            fname = f"kf_{idx:04d}_{ts_ms:07d}ms.jpg"
            dst_path = kf_dir / fname
            tmp_p = kf.pop("_tmp_path", None)
            if isinstance(tmp_p, Path) and tmp_p.exists():
                shutil.copy2(tmp_p, dst_path)
            metrics = analyze_image_routing_metrics(dst_path)
            kf["index"] = idx
            kf["filename"] = fname
            kf["rel_path"] = f"keyframes/{fname}"
            kf["metrics"] = metrics
            kf["suggested_route"] = classify_keyframe_route_from_metrics(
                edge_density=metrics["edge_density"],
                uniform_bg_ratio=metrics["uniform_bg_ratio"],
                text_band_score=metrics["text_band_score"],
                has_arabic_cue=(kf.get("cue_lang") == "ar"),
            )
            keyframes_index.append(kf)

    (output_dir / "keyframes_index.json").write_text(
        json.dumps(keyframes_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return keyframes_index


# =============================================================================
# Phase 3: Pluggable VisualBackend Architecture (Sprint 1 + Sprint 2 Ready)
# =============================================================================


def build_visual_prompt(language: str, analysis_focus: str = "", omni: bool = False) -> str:
    """Build language-consistent VLM/Omni JSON extraction prompt while keeping visible_text verbatim."""
    lang = (language or "ar").strip().lower()
    focus = (analysis_focus or "").strip()

    if lang == "en":
        if omni:
            base = (
                "Analyze this video+audio clip concisely and accurately (visual scene, on-screen text, and acoustic cues such as intonation, music, or pacing). "
                'Return valid JSON with keys: {"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}. '
                "Output language rule: You MUST write scene_summary and audio_cues strictly in English. "
                "Always transcribe visible_text verbatim in its original on-screen script without translating it."
            )
        else:
            base = (
                "Analyze this video frame concisely and accurately. "
                'Return valid JSON with keys: {"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}. '
                "Output language rule: You MUST write scene_summary strictly in English. "
                "Always transcribe visible_text verbatim in its original on-screen script without translating it."
            )
        return f"{base} Special focus: {focus}." if focus else base

    if lang == "id":
        if omni:
            base = (
                "Analisis klip video+audio ini secara ringkas dan akurat (visual layar, teks terlihat, dan isyarat akustik/intonasi/musik/pacing). "
                'Kembalikan JSON valid dengan kunci: {"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}. '
                "Aturan bahasa output: WAJIB tulis scene_summary dan audio_cues dalam Bahasa Indonesia secara konsisten. "
                "Tulis visible_text SELALU verbatim sesuai aksara asli di layar tanpa diterjemahkan."
            )
        else:
            base = (
                "Analisis frame video ini secara ringkas dan akurat. "
                'Kembalikan JSON valid dengan kunci: {"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}. '
                "Aturan bahasa output: WAJIB tulis scene_summary dalam Bahasa Indonesia secara konsisten. "
                "Tulis visible_text SELALU verbatim sesuai aksara asli di layar tanpa diterjemahkan."
            )
        return f"{base} Fokus khusus: {focus}." if focus else base

    if lang == "ar":
        fields = (
            '{"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}'
            if omni
            else '{"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}'
        )
        target_fields = "scene_summary and audio_cues" if omni else "scene_summary"
        subject = (
            "Analyze this video+audio clip concisely and accurately (visual scene, on-screen text, and acoustic cues)."
            if omni
            else "Analyze this video frame concisely and accurately."
        )
        base = (
            f"{subject} Return valid JSON with keys: {fields}. "
            f"Output language rule: Write {target_fields} consistently in Arabic (unless analysis_focus explicitly requests another language). "
            "Always transcribe visible_text verbatim in its original on-screen script without translating it."
        )
        return f"{base} Special focus: {focus}." if focus else base

    fields = (
        '{"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}'
        if omni
        else '{"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}'
    )
    target_fields = "scene_summary and audio_cues" if omni else "scene_summary"
    subject = (
        "Analyze this video+audio clip concisely and accurately (visual scene, on-screen text, and acoustic cues)."
        if omni
        else "Analyze this video frame concisely and accurately."
    )
    if lang == "auto":
        lang_rule = (
            f"Output language rule: Write {target_fields} in one consistent language matching the video's primary language "
            "(or the language of analysis_focus if specified), without mixing languages across frames."
        )
    else:
        lang_rule = f"Output language rule: Write {target_fields} strictly in language '{lang}'."
    base = (
        f"{subject} Return valid JSON with keys: {fields}. "
        f"{lang_rule} Always transcribe visible_text verbatim in its original on-screen script without translating it."
    )
    return f"{base} Special focus: {focus}." if focus else base


def _resolve_worker_script_path(filename: str) -> Path:
    """Resolve an extracted subprocess worker script in Colab (/tmp/colab_hub/runner/workers) or local repo."""
    candidates = [
        Path("/tmp/colab_hub/runner/workers") / filename,
        Path(__file__).resolve().parents[1] / "runner" / "workers" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Worker script '{filename}' tidak ditemukan di {[str(p) for p in candidates]}."
    )


class VisualBackend(ABC):
    """Pluggable visual analysis backend interface.

    Sprint 2 `OmniBackend` (Qwen2.5-Omni-7B) drops into `VISUAL_BACKEND_REGISTRY`
    with its own `venv_name = "venv_omni"` and `constraints_filename = "video_multimodal_omni.txt"`
    without altering checkpointing, sampling, or temporal alignment.
    """

    mode_name: str = ""
    venv_name: str = "venv_vision"
    constraints_filename: str = "video_multimodal_intel.txt"
    worker_script_filename: str = ""
    requires_cuda: bool = True

    @abstractmethod
    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        """Return pip packages required in this backend's isolated venv."""

    @abstractmethod
    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        """Return list of (bundle_name, cache_subdir_name) for Drive .tar.zst caching."""

    @abstractmethod
    def get_worker_script(self) -> str:
        """Return Python worker source executed inside the isolated subprocess."""

    def get_worker_script_path(self) -> Optional[Path]:
        """Return extracted worker .py file path when backed by runner/workers/, else None for -c fallback."""
        if not self.worker_script_filename:
            return None
        return _resolve_worker_script_path(self.worker_script_filename)

    def build_subprocess_config(
        self,
        keyframes: List[Dict[str, Any]],
        output_dir: Path,
        cache_dir: Path,
        params: Dict[str, Any],
        completed_filenames: Sequence[str],
        video_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        return {
            "mode": self.mode_name,
            "keyframes": keyframes,
            "output_dir": str(output_dir),
            "cache_dir": str(cache_dir),
            "language": params["language"],
            "tashkeel": params["tashkeel"],
            "analysis_focus": params["analysis_focus"],
            "visual_prompt": build_visual_prompt(
                language=params["language"],
                analysis_focus=params["analysis_focus"],
                omni=(self.mode_name == "omni"),
            ),
            "completed_filenames": list(completed_filenames),
            "events_path": str(output_dir / "visual_events.json"),
            "video_path": str(video_path) if video_path else None,
        }


class SlidesOcrBackend(VisualBackend):
    mode_name = "slides_ocr"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    worker_script_filename = "video_vision_worker.py"
    requires_cuda = False

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        pkgs = ["surya-ocr", "pillow"]
        if params.get("tashkeel"):
            pkgs.append("transformers")
        return pkgs

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [("vision_surya", "surya")]

    def get_worker_script(self) -> str:
        return _resolve_worker_script_path(self.worker_script_filename).read_text(encoding="utf-8")


class SceneVlmBackend(VisualBackend):
    mode_name = "scene_vlm"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    worker_script_filename = "video_vision_worker.py"
    requires_cuda = True

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        return ["transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "pillow"]

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [("vision_qwen25_vl_4bit", "qwen25_vl_4bit")]

    def get_worker_script(self) -> str:
        return _resolve_worker_script_path(self.worker_script_filename).read_text(encoding="utf-8")


class HybridBackend(VisualBackend):
    mode_name = "hybrid"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    worker_script_filename = "video_vision_worker.py"
    requires_cuda = True

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        return ["surya-ocr", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "pillow"]

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [
            ("vision_surya", "surya"),
            ("vision_qwen25_vl_4bit", "qwen25_vl_4bit"),
        ]

    def get_worker_script(self) -> str:
        return _resolve_worker_script_path(self.worker_script_filename).read_text(encoding="utf-8")


class OmniBackend(VisualBackend):
    """Sprint 2 drop-in unified audio+video backend (Qwen2.5-Omni-7B in isolated /tmp/venv_omni)."""

    mode_name = "omni"
    venv_name = "venv_omni"
    constraints_filename = "video_multimodal_omni.txt"
    worker_script_filename = "video_omni_worker.py"
    requires_cuda = True

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        return [
            "transformers",
            "accelerate",
            "bitsandbytes",
            "qwen-omni-utils",
            "pillow",
            "av",
            "soundfile",
        ]

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [("vision_qwen25_omni_7b", "qwen25_omni_7b")]

    def build_subprocess_config(
        self,
        keyframes: List[Dict[str, Any]],
        output_dir: Path,
        cache_dir: Path,
        params: Dict[str, Any],
        completed_filenames: Sequence[str],
        video_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        cfg = super().build_subprocess_config(
            keyframes=keyframes,
            output_dir=output_dir,
            cache_dir=cache_dir,
            params=params,
            completed_filenames=completed_filenames,
            video_path=video_path,
        )
        cfg["clip_window_sec"] = 12.0
        return cfg

    def get_worker_script(self) -> str:
        return _resolve_worker_script_path(self.worker_script_filename).read_text(encoding="utf-8")


VISUAL_BACKEND_REGISTRY: Dict[str, type[VisualBackend]] = {
    "slides_ocr": SlidesOcrBackend,
    "scene_vlm": SceneVlmBackend,
    "hybrid": HybridBackend,
    "omni": OmniBackend,
}


def register_visual_backend(mode_name: str, backend_cls: type[VisualBackend]) -> None:
    """Extension hook for Sprint 2 drop-in backends (e.g. 'omni')."""
    VISUAL_BACKEND_REGISTRY[mode_name.strip().lower()] = backend_cls


def get_visual_backend(mode_name: str) -> VisualBackend:
    key = (mode_name or "hybrid").strip().lower()
    cls = VISUAL_BACKEND_REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            f"Visual backend '{mode_name}' tidak terdaftar. Tersedia: {', '.join(sorted(VISUAL_BACKEND_REGISTRY))}."
        )
    return cls()


# =============================================================================
# Phase 4: Temporal Alignment, Reporting & UTF-8 Safe Summary
# =============================================================================


def align_multimodal_timeline(
    segments: Sequence[Dict[str, Any]],
    visual_events: Sequence[Dict[str, Any]],
    yt_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Stitch each visual event t_v to its enclosing audio segment (start <= t_v <= end) or nearest segment."""
    aligned_segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        aligned_segments.append(
            {
                "segment_index": idx + 1,
                "start": float(seg.get("start") or 0.0),
                "end": float(seg.get("end") or 0.0),
                "speaker": seg.get("speaker"),
                "text": str(seg.get("text") or "").strip(),
                "visual_events": [],
            }
        )

    standalone_visuals: List[Dict[str, Any]] = []

    for ev in visual_events:
        t_v = float(ev.get("timestamp_sec") or 0.0)
        enclosing_idx: Optional[int] = None
        for idx, seg in enumerate(aligned_segments):
            if seg["start"] <= t_v <= seg["end"]:
                enclosing_idx = idx
                break

        ev_copy = dict(ev)
        if enclosing_idx is not None:
            ev_copy["alignment"] = "enclosing"
            aligned_segments[enclosing_idx]["visual_events"].append(ev_copy)
        elif aligned_segments:
            # Attach to nearest segment if within 8s, else standalone
            best_idx = min(
                range(len(aligned_segments)),
                key=lambda i: min(
                    abs(t_v - aligned_segments[i]["start"]),
                    abs(t_v - aligned_segments[i]["end"]),
                ),
            )
            dist = min(
                abs(t_v - aligned_segments[best_idx]["start"]),
                abs(t_v - aligned_segments[best_idx]["end"]),
            )
            if dist <= 8.0:
                ev_copy["alignment"] = "nearest"
                aligned_segments[best_idx]["visual_events"].append(ev_copy)
            else:
                ev_copy["alignment"] = "standalone"
                standalone_visuals.append(ev_copy)
        else:
            ev_copy["alignment"] = "standalone"
            standalone_visuals.append(ev_copy)

    # Sort visual events inside each segment chronologically
    for seg in aligned_segments:
        seg["visual_events"].sort(key=lambda x: float(x.get("timestamp_sec") or 0.0))

    chapters: List[Dict[str, Any]] = []
    if isinstance(yt_metadata, dict) and isinstance(yt_metadata.get("chapters"), list):
        for ch in yt_metadata["chapters"]:
            if isinstance(ch, dict):
                chapters.append(
                    {
                        "title": str(ch.get("title") or "Chapter"),
                        "start_time": float(ch.get("start_time") or 0.0),
                        "end_time": float(ch.get("end_time") or 0.0),
                    }
                )

    heatmap_peaks: List[Dict[str, Any]] = []
    if isinstance(yt_metadata, dict) and isinstance(yt_metadata.get("heatmap"), list):
        sorted_hm = sorted(
            (h for h in yt_metadata["heatmap"] if isinstance(h, dict)),
            key=lambda h: float(h.get("value") or 0.0),
            reverse=True,
        )
        heatmap_peaks = sorted_hm[:5]

    return {
        "title": (yt_metadata or {}).get("title") if isinstance(yt_metadata, dict) else None,
        "duration": (yt_metadata or {}).get("duration") if isinstance(yt_metadata, dict) else None,
        "chapters": chapters,
        "heatmap_peaks": heatmap_peaks,
        "segments": aligned_segments,
        "standalone_visuals": standalone_visuals,
        "stats": {
            "segment_count": len(aligned_segments),
            "visual_event_count": len(visual_events),
            "enclosing_count": sum(
                1
                for s in aligned_segments
                for v in s["visual_events"]
                if v.get("alignment") == "enclosing"
            ),
            "standalone_count": len(standalone_visuals),
        },
    }


def render_multimodal_markdown(
    timeline: Dict[str, Any],
    video_name: str,
    params: Dict[str, Any],
) -> str:
    """Render chronological audio+visual timeline into multimodal_full.md."""
    title = timeline.get("title") or video_name
    lines: List[str] = [
        f"# Multimodal Video Analysis — {title}",
        "",
        f"- **Source:** `{video_name}`",
        f"- **Language:** `{params['language']}` | **Visual Mode:** `{params['visual_mode']}` | **Sampling:** `{params['sampling_strategy']}`",
        f"- **Segments:** `{timeline['stats']['segment_count']}` | **Visual Events:** `{timeline['stats']['visual_event_count']}`",
        "",
    ]

    chapters = timeline.get("chapters") or []
    if chapters:
        lines.append("## Chapters")
        for ch in chapters:
            lines.append(f"- **[{format_mmss(ch['start_time'])}–{format_mmss(ch['end_time'])}]** {ch['title']}")
        lines.append("")

    lines.append("## Synchronized Audio–Visual Timeline")
    lines.append("")
    emitted_chapters: set[int] = set()

    for seg in timeline.get("segments") or []:
        t_start = float(seg["start"])
        for c_idx, ch in enumerate(chapters):
            if c_idx not in emitted_chapters and t_start >= float(ch["start_time"]):
                lines.append(f"### [{format_mmss(ch['start_time'])}] {ch['title']}")
                lines.append("")
                emitted_chapters.add(c_idx)

        spk = f" **{seg['speaker']}**" if seg.get("speaker") else ""
        lines.append(f"- **[{format_mmss(t_start)}–{format_mmss(seg['end'])}]**{spk}: {seg['text']}")
        for v in seg.get("visual_events") or []:
            v_ts = format_mmss(float(v.get("timestamp_sec") or 0.0))
            backend_tag = v.get("backend_used") or params["visual_mode"]
            src_tag = v.get("source") or "scene"
            summary = str(v.get("scene_summary") or "").strip()
            vtext = str(v.get("visible_text") or "").strip()
            acues = str(v.get("audio_cues") or "").strip()
            detail_parts = []
            if summary:
                detail_parts.append(summary)
            if vtext:
                detail_parts.append(f"OCR/Text: {vtext.replace(chr(10), ' | ')}")
            if acues:
                detail_parts.append(f"Audio cues: {acues.replace(chr(10), ' | ')}")
            detail = " — ".join(detail_parts) or "(visual frame captured)"
            lines.append(f"  - 🖼️ `[{v_ts}]` (`{backend_tag}` / `{src_tag}`, `{v.get('rel_path', '')}`): {detail}")

    if timeline.get("standalone_visuals"):
        lines.append("")
        lines.append("## Standalone Visual Events (Outside Speech Segments)")
        for v in timeline["standalone_visuals"]:
            v_ts = format_mmss(float(v.get("timestamp_sec") or 0.0))
            parts_s = []
            if str(v.get("scene_summary") or "").strip():
                parts_s.append(str(v["scene_summary"]).strip())
            if str(v.get("visible_text") or "").strip():
                parts_s.append(f"OCR/Text: {str(v['visible_text']).strip().replace(chr(10), ' | ')}")
            if str(v.get("audio_cues") or "").strip():
                parts_s.append(f"Audio cues: {str(v['audio_cues']).strip().replace(chr(10), ' | ')}")
            detail = " — ".join(parts_s) or "(visual frame)"
            lines.append(f"- 🖼️ `[{v_ts}]` (`{v.get('rel_path', '')}`): {detail}")

    lines.append("")
    return "\n".join(lines)


def build_summary_for_gemini(
    video_name: str,
    params: Dict[str, Any],
    timeline: Dict[str, Any],
    timings: Dict[str, float],
    cache_status: Dict[str, str],
    output_dir: Path,
    max_bytes: int = SUMMARY_TARGET_MAX_BYTES,
) -> str:
    """Build SUMMARY_FOR_GEMINI.md guaranteed <= 58 KB UTF-8 bytes without splitting Arabic codepoints."""
    title = timeline.get("title") or video_name
    parts: List[str] = [
        f"# Video Multimodal Intel Summary — {title}",
        "",
        "## Configuration & Runtime Metrics",
        f"- **Video:** `{video_name}`",
        f"- **Mode:** `visual_mode={params['visual_mode']}`, `sampling_strategy={params['sampling_strategy']}`, `language={params['language']}`, `max_keyframes={params['max_keyframes']}`",
        f"- **Audio Options:** `denoise={params['denoise']}`, `diarize={params['diarize']}`, `tashkeel={params['tashkeel']}`, `export_anki={params['export_anki']}`",
        f"- **Phase Durations (s):** `cold_start={timings.get('cold_start', 0.0):.1f}s`, `audio={timings.get('audio', 0.0):.1f}s`, `sampling={timings.get('sampling', 0.0):.1f}s`, `visual={timings.get('visual', 0.0):.1f}s`, `align={timings.get('align', 0.0):.1f}s`",
        f"- **Cache Status (`cache_hit`):** `{json.dumps(cache_status, ensure_ascii=False)}`",
        f"- **Stats:** `{timeline['stats']['segment_count']}` audio segments, `{timeline['stats']['visual_event_count']}` visual events (`{timeline['stats']['enclosing_count']}` enclosing)",
        "",
    ]

    skipped_large = [
        b for b, st in cache_status.items() if st == "miss_skipped_large_on_gpu"
    ]
    if skipped_large:
        warm_keys = [BUNDLE_WARM_CACHE_NAME.get(b, b) for b in skipped_large]
        parts.extend(
            [
                "## Cache Warmup Recommendation",
                f"- Auto-upload cache besar ({', '.join(f'`{b}`' for b in skipped_large)}) dilewati di job GPU untuk menghemat Compute Units.",
                f"- Panaskan sekali saja lewat `bootstrap_hub` pada profil `cpu` (0.08 CU/jam) dengan `warm_caches: {json.dumps(warm_keys)}` (atau set `cache_upload_large: true` bila memang ingin upload sinkron di GPU).",
                "",
            ]
        )

    chapters = timeline.get("chapters") or []
    parts.append("## Chapter Map")
    if chapters:
        for ch in chapters[:30]:
            parts.append(f"- `[{format_mmss(ch['start_time'])}–{format_mmss(ch['end_time'])}]` {ch['title']}")
    else:
        segs = timeline.get("segments") or []
        if segs:
            step = max(1, len(segs) // 8)
            for s in segs[::step][:8]:
                parts.append(f"- `[{format_mmss(s['start'])}]` {s['text'][:120]}")
        else:
            parts.append("- (no chapters or transcript segments detected)")
    parts.append("")

    parts.append("## Audio–Visual Highlights")
    highlights: List[str] = []
    for seg in timeline.get("segments") or []:
        if seg.get("visual_events"):
            v0 = seg["visual_events"][0]
            v_desc = str(v0.get("scene_summary") or v0.get("visible_text") or "").replace("\n", " ").strip()
            highlights.append(
                f"- `[{format_mmss(seg['start'])}]` **Audio:** {seg['text'][:160]} | **Visual ({v0.get('backend_used', '')}):** {v_desc[:180]}"
            )
    if not highlights:
        for seg in (timeline.get("segments") or [])[:15]:
            highlights.append(f"- `[{format_mmss(seg['start'])}]` {seg['text'][:180]}")
    if not highlights:
        for v in (timeline.get("standalone_visuals") or [])[:25]:
            v_desc = str(v.get("scene_summary") or v.get("visible_text") or "").replace("\n", " ").strip()
            highlights.append(
                f"- `[{format_mmss(float(v.get('timestamp_sec') or 0.0))}]` **Visual ({v.get('backend_used', '')}):** {v_desc[:220]}"
            )
    parts.extend(highlights[:35] or ["- (no highlights)"])
    parts.append("")

    parts.append("## Drive Output Index")
    kf_dir = output_dir / "keyframes"
    kf_count = sum(1 for p in kf_dir.glob("*.jpg")) if kf_dir.exists() else 0
    for p in sorted(output_dir.iterdir()):
        if p.is_file() and p.name not in ("SUMMARY_FOR_GEMINI.md", "_checkpoint.json"):
            parts.append(f"- `{p.name}` ({p.stat().st_size:,} B)")
    if kf_count > 0:
        parts.append(f"- `keyframes/` ({kf_count} JPEG keyframes, indexed in `keyframes_index.json`)")
    parts.append("")

    full_text = "\n".join(parts)
    return truncate_utf8_bytes(
        full_text,
        max_bytes=max_bytes,
        suffix="\n\n... (ringkasan dipangkas <= 58 KB UTF-8 — buka `multimodal_full.md` & `multimodal_timeline.json` di Google Drive)\n",
    )


def generate_preview_chart(
    output_dir: Path,
    keyframes_index: Sequence[Dict[str, Any]],
    timeline: Dict[str, Any],
    language: str,
) -> Optional[Path]:
    """Generate preview_chart.png with a top keyframe contact sheet + timeline segment/visual density chart."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        from PIL import Image  # type: ignore
    except Exception:
        return None

    top_kfs = sorted(
        keyframes_index,
        key=lambda x: (-int(x.get("priority") or 1), float(x.get("timestamp_sec") or 0.0)),
    )[:6]
    top_kfs.sort(key=lambda x: float(x.get("timestamp_sec") or 0.0))

    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.38, wspace=0.18)

    for idx in range(6):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")
        if idx < len(top_kfs):
            kf = top_kfs[idx]
            img_p = output_dir / str(kf.get("rel_path") or "")
            if img_p.exists():
                with Image.open(img_p) as im:
                    ax.imshow(im.convert("RGB"))
            lbl = f"[{format_mmss(float(kf.get('timestamp_sec') or 0.0))}] {kf.get('source', '')}"
            ax.set_title(lbl, fontsize=9)
        else:
            ax.set_facecolor("#f4f4f6")

    ax_bar = fig.add_subplot(gs[2, :])
    segs = timeline.get("segments") or []
    max_t = max(
        [float(s.get("end") or 0.0) for s in segs]
        + [float(k.get("timestamp_sec") or 0.0) for k in keyframes_index]
        + [60.0]
    )
    bins = 24
    bin_w = max_t / bins
    speech_counts = [0] * bins
    visual_counts = [0] * bins

    for s in segs:
        b = min(bins - 1, max(0, int(float(s.get("start") or 0.0) / bin_w)))
        speech_counts[b] += 1
    for k in keyframes_index:
        b = min(bins - 1, max(0, int(float(k.get("timestamp_sec") or 0.0) / bin_w)))
        visual_counts[b] += 1

    xs = [i * bin_w for i in range(bins)]
    ax_bar.bar(xs, speech_counts, width=bin_w * 0.85, alpha=0.55, label="Audio Segments", color="#2563eb")
    ax_bar.bar(xs, visual_counts, width=bin_w * 0.45, alpha=0.85, label="Keyframes", color="#ea580c")
    ax_bar.set_xlabel("Timeline (seconds)")
    ax_bar.set_ylabel("Density")
    chart_title = "Multimodal Timeline Distribution (Audio Segments vs Smart Keyframes)"
    if language == "ar":
        chart_title = shape_arabic_text(chart_title)
    ax_bar.set_title(chart_title, fontsize=10, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=8)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

    return save_preview_chart(fig, output_dir, filename="preview_chart.png")


# Phase 1 Audio Subprocess Worker lives in runner/workers/video_audio_worker.py (Task B2)
AUDIO_WORKER_FILENAME = "video_audio_worker.py"


# =============================================================================
# Input Discovery, Cache Helpers & Main Entry Point
# =============================================================================


def _discover_inputs(input_dir: Path) -> Tuple[Path, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Locate primary video plus optional manifest.json & yt_metadata.json from download_to_drive relay."""
    videos = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        raise FileNotFoundError(
            "Tidak ada file video (.mp4/.mkv/.webm/.mov) ditemukan pada drive_input."
        )

    manifest: Optional[Dict[str, Any]] = None
    yt_meta: Optional[Dict[str, Any]] = None

    for mf in sorted(input_dir.rglob("manifest.json")):
        try:
            parsed = json.loads(mf.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                manifest = parsed
                break
        except Exception:
            pass

    for ym in sorted(input_dir.rglob("yt_metadata.json")):
        try:
            parsed = json.loads(ym.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                yt_meta = parsed
                break
        except Exception:
            pass

    return videos[0], manifest, yt_meta


BUNDLE_REPO_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "vision_surya": ("models--vikp--surya", "models--datalab-to--"),
    "vision_qwen25_vl_4bit": ("models--unsloth--Qwen2.5-VL", "models--Qwen--Qwen2.5-VL"),
    "vision_qwen25_omni_7b": ("models--Qwen--Qwen2.5-Omni",),
}


def _fast_link_or_copy(src: str, dst: str) -> str:
    """Hardlink when on the same filesystem (0.01s for 6GB safetensors), falling back to copy2."""
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def _dir_unique_size_bytes(root: Path) -> int:
    """Compute unique byte size of a directory tree without double-counting symlinks or hardlinks."""
    if not root.exists():
        return 0
    total = 0
    seen_inodes: set[Tuple[int, int]] = set()
    for p in root.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_ino:
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
        total += st.st_size
    return total


def stage_bundle_cache_dir(bundle_name: str, hf_root: Path, staging_root: Path) -> Optional[Path]:
    """Filter HF_HOME/hub (and surya_models/ for Surya >=0.14) to only weights belonging to bundle_name."""
    hub_dir = hf_root / "hub"
    prefixes = BUNDLE_REPO_PREFIXES.get(bundle_name)
    surya_dir = hf_root / "surya_models" if bundle_name == "vision_surya" else None
    has_surya_models = bool(surya_dir and surya_dir.exists() and any(surya_dir.iterdir()))

    if not prefixes and not has_surya_models:
        return hf_root if hf_root.exists() and any(hf_root.iterdir()) else None

    matched: List[Path] = []
    if prefixes and hub_dir.exists():
        matched = [
            p
            for p in hub_dir.iterdir()
            if any(p.name.lower().startswith(pref.lower()) for pref in prefixes)
        ]

    if not matched and not has_surya_models:
        if not hub_dir.exists() and not prefixes:
            return hf_root if hf_root.exists() and any(hf_root.iterdir()) else None
        return None

    bundle_root = staging_root / bundle_name
    if matched:
        dst_hub = bundle_root / "hub"
        dst_hub.mkdir(parents=True, exist_ok=True)
        for src in matched:
            dst = dst_hub / src.name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=_fast_link_or_copy)
            else:
                _fast_link_or_copy(str(src), str(dst))

    if has_surya_models and surya_dir is not None:
        dst_surya = bundle_root / "surya_models"
        shutil.copytree(surya_dir, dst_surya, dirs_exist_ok=True, copy_function=_fast_link_or_copy)

    return bundle_root


def _persist_checkpoint_file(
    ctx: Any,
    local_path: Path,
    remote_name: str,
    mime_type: str = "application/octet-stream",
) -> bool:
    """Best-effort dedup upload of a lightweight checkpoint artifact into Drive job_output for cross-VM resume."""
    if not local_path.exists():
        return False
    dio = getattr(ctx, "drive_io", None)
    if not dio or not hasattr(dio, "upload_file_resumable"):
        return False
    out_id = (getattr(dio, "drive_folder_ids", None) or {}).get("job_output")
    if not out_id:
        return False
    try:
        uploaded = dio.upload_file_resumable(
            local_path,
            parent_id=out_id,
            name=remote_name,
            mime_type=mime_type,
        )
        new_id = str((uploaded or {}).get("id") or "")
        if new_id and hasattr(dio, "list_files") and hasattr(dio, "delete_file"):
            for old in dio.list_files(out_id, name_equals=remote_name, page_size=10):
                if str(old.get("id")) != new_id:
                    dio.delete_file(str(old["id"]))
        return True
    except JobRevokedError:
        raise
    except Exception:
        return False


def _restore_checkpoint_file(ctx: Any, local_path: Path, remote_name: str) -> bool:
    """Best-effort download of a checkpoint artifact from Drive job_output onto a fresh VM."""
    if local_path.exists():
        return True
    dio = getattr(ctx, "drive_io", None)
    if not dio or not hasattr(dio, "list_files") or not hasattr(dio, "download_file"):
        return False
    out_id = (getattr(dio, "drive_folder_ids", None) or {}).get("job_output")
    if not out_id:
        return False
    try:
        matches = dio.list_files(out_id, name_equals=remote_name, page_size=1)
        if matches:
            dio.download_file(str(matches[0]["id"]), local_path)
            return local_path.exists()
    except JobRevokedError:
        raise
    except Exception:
        return False
    return False


def _restore_partial_visual_events_from_drive(ctx: Any, visual_events_path: Path) -> bool:
    """Best-effort restore of visual_events.json from Drive job_output on cross-VM checkpoint resume."""
    return _restore_checkpoint_file(ctx, visual_events_path, "visual_events.json")


def _load_existing_visual_events_map(visual_events_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load already-processed visual events keyed by filename; returns empty dict if missing/corrupt."""
    existing: Dict[str, Dict[str, Any]] = {}
    if not visual_events_path.exists():
        return existing
    try:
        parsed = json.loads(visual_events_path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            for ev in parsed:
                if isinstance(ev, dict) and ev.get("filename"):
                    existing[str(ev["filename"])] = ev
    except Exception:
        return {}
    return existing


def _upload_cache_bundle_safe(
    ctx: Any,
    bundle_name: str,
    src_dir: Path,
    progress_pct: int,
    cache_status: Dict[str, str],
    allow_large: bool = False,
    max_auto_bytes: int = MAX_GPU_AUTO_CACHE_UPLOAD_BYTES,
    swallow_errors: bool = False,
) -> bool:
    """Upload a cache bundle with <=45s heartbeat and GPU size-cap guard (>2.5 GB skipped unless overridden)."""
    size_bytes = _dir_unique_size_bytes(src_dir)
    if not allow_large and size_bytes > max_auto_bytes:
        cache_status[bundle_name] = "miss_skipped_large_on_gpu"
        warm_key = BUNDLE_WARM_CACHE_NAME.get(bundle_name, bundle_name)
        ctx.report_progress(
            progress_pct,
            f"Melewati auto-upload cache besar '{bundle_name}' ({size_bytes / 1e9:.2f} GB > {max_auto_bytes / 1e9:.1f} GB) di GPU — "
            f"panaskan via bootstrap_hub (profil cpu, warm_caches=['{warm_key}']).",
            "warn",
        )
        return False

    ctx.report_progress(progress_pct, f"Mengunggah cache {bundle_name} ke Drive...")
    upload_fn = ctx.drive_io.upload_cache_bundle_atomic
    try:
        if "on_heartbeat" in inspect.signature(upload_fn).parameters:
            upload_fn(
                bundle_name,
                src_dir,
                on_heartbeat=lambda msg: ctx.report_progress(progress_pct, msg, "info"),
            )
        else:
            upload_fn(bundle_name, src_dir)
        return True
    except JobRevokedError:
        raise
    except Exception:
        if swallow_errors:
            return False
        raise


def _append_runner_to_pythonpath(env: Dict[str, str]) -> None:
    runner_candidates = [Path("/tmp/colab_hub/runner"), Path(__file__).resolve().parents[1] / "runner"]
    extra = [str(p) for p in runner_candidates if p.exists()]
    if extra:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([*extra, *([existing] if existing else [])])


def _sync_bundle_with_local_check(
    ctx: Any,
    bundle_name: str,
    local_subdir: Path,
    merged_hf_dir: Optional[Path] = None,
) -> str:
    """Check local cache first, then Drive .tar.zst cache; return 'local' | 'drive' | 'miss'.

    When merged_hf_dir is provided, merges extracted HF hub repos into merged_hf_dir
    so multi-bundle backends (e.g. Hybrid: Surya + Qwen2.5-VL) share a single HF_HOME cleanly.
    """
    state = "miss"
    if local_subdir.exists() and any(local_subdir.iterdir()):
        state = "local"
    elif ctx.cache_hf_to_drive and hasattr(ctx.drive_io, "sync_cache_bundle"):
        if ctx.drive_io.sync_cache_bundle(bundle_name, local_subdir):
            state = "drive"

    if state in ("local", "drive") and merged_hf_dir is not None and local_subdir.resolve() != merged_hf_dir.resolve():
        merged_hf_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_subdir, merged_hf_dir, dirs_exist_ok=True, copy_function=_fast_link_or_copy)
    return state


def run(ctx: Any) -> None:
    t_cold0 = time.monotonic()
    params = normalize_recipe_params(
        {
            "language": ctx.params.get("language"),
            "visual_mode": ctx.params.get("visual_mode"),
            "sampling_strategy": ctx.params.get("sampling_strategy"),
            "max_keyframes": ctx.params.get("max_keyframes"),
            "denoise": ctx.params.get("denoise", False),
            "diarize": ctx.params.get("diarize", False),
            "tashkeel": ctx.params.get("tashkeel", False),
            "analysis_focus": ctx.params.get("analysis_focus"),
            "export_anki": ctx.params.get("export_anki", False),
            "cache_upload_large": ctx.params.get("cache_upload_large", False),
        }
    )

    if params["diarize"] and not ctx.tokens.get("hf_token"):
        raise RuntimeError("diarize=true memerlukan HF_TOKEN (pyannote/speaker-diarization-3.1).")

    video_path, _manifest, yt_meta = _discover_inputs(ctx.input_dir)
    backend = get_visual_backend(params["visual_mode"])

    cp: Dict[str, Any] = dict(ctx.checkpoint or {})
    timings: Dict[str, float] = dict(cp.get("timings") or {})
    cache_status: Dict[str, str] = dict(cp.get("cache_status") or {})

    segments_path = ctx.output_dir / "segments.json"
    transcript_md_path = ctx.output_dir / "transcript.md"
    transcript_srt_path = ctx.output_dir / "transcript.srt"
    apkg_path = ctx.output_dir / "lecture_deck.apkg" if params["export_anki"] else None
    keyframes_index_path = ctx.output_dir / "keyframes_index.json"
    visual_events_path = ctx.output_dir / "visual_events.json"

    recipes_constraints_dir = Path("/tmp/colab_hub/recipes/constraints")
    if not recipes_constraints_dir.exists():
        recipes_constraints_dir = Path(__file__).resolve().parent / "constraints"

    # -------------------------------------------------------------------------
    # FASE 1: Audio Subprocess (/tmp/venv_audio)
    # -------------------------------------------------------------------------
    if cp.get("phase_audio_done") and not segments_path.exists():
        _restore_checkpoint_file(ctx, segments_path, "segments.json")
        _restore_checkpoint_file(ctx, transcript_md_path, "transcript.md")
        _restore_checkpoint_file(ctx, transcript_srt_path, "transcript.srt")
        if apkg_path is not None:
            _restore_checkpoint_file(ctx, apkg_path, "lecture_deck.apkg")

    if not (cp.get("phase_audio_done") and segments_path.exists()):
        ctx.report_progress(8, "Fase 1: Menyinkronkan cache Faster-Whisper & menyiapkan /tmp/venv_audio...")
        audio_hf_dir = ctx.cache_dir / "hf_audio"
        cache_status["audio_whisper"] = _sync_bundle_with_local_check(ctx, "audio_whisper", audio_hf_dir)

        audio_pkgs = ["faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
        if params["denoise"]:
            audio_pkgs.append("demucs")
        if params["diarize"]:
            audio_pkgs.append("pyannote.audio")
        if params["export_anki"]:
            audio_pkgs.append("genanki")

        audio_constraints = recipes_constraints_dir / "audio.txt"
        py_audio = ensure_recipe_venv(
            "venv_audio",
            packages=audio_pkgs,
            constraints_path=audio_constraints if audio_constraints.exists() else None,
            system_site_packages=True,
            venv_root=Path("/tmp"),
        )
        timings["cold_start"] = round(time.monotonic() - t_cold0, 2)
        ctx.report_progress(14, "Fase 1: /tmp/venv_audio siap — mengekstrak audio 16kHz mono WAV...")

        t_audio0 = time.monotonic()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav_path = td_path / "audio_16k.wav"
            ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
            has_audio = True
            try:
                run_subprocess_with_heartbeat(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
                    report_progress=ctx.report_progress,
                    progress_pct=15,
                    label="Fase 1: FFmpeg demux WAV 16kHz",
                )
            except RuntimeError as demux_exc:
                err_low = str(demux_exc).lower()
                if "does not contain any stream" in err_low or "matches no streams" in err_low or not wav_path.exists():
                    has_audio = False
                else:
                    raise

            if not has_audio or not wav_path.exists() or wav_path.stat().st_size <= 44:
                ctx.report_progress(
                    34,
                    "Fase 1: Video tidak memiliki trek audio — menulis transkrip kosong dan melanjutkan ke analisis visual.",
                    "warn",
                )
                segments_path.write_text("[]", encoding="utf-8")
                transcript_md_path.write_text("", encoding="utf-8")
                transcript_srt_path.write_text("", encoding="utf-8")
            else:
                actual_wav = wav_path
                if params["denoise"]:
                    demucs_out = td_path / "demucs"
                    run_subprocess_with_heartbeat(
                        [str(py_audio), "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(wav_path)],
                        report_progress=ctx.report_progress,
                        progress_pct=16,
                        label="Fase 1: Demucs vocal denoise",
                    )
                    vocals = list(demucs_out.rglob("vocals.wav"))
                    if vocals:
                        actual_wav = vocals[0]

                audio_cfg = td_path / "audio_cfg.json"
                audio_cfg.write_text(
                    json.dumps(
                        {
                            "wav_path": str(actual_wav),
                            "language": params["language"],
                            "diarize": params["diarize"],
                            "export_anki": params["export_anki"],
                            "hf_token": ctx.tokens.get("hf_token", ""),
                            "out_json": str(segments_path),
                            "out_md": str(transcript_md_path),
                            "out_srt": str(transcript_srt_path),
                            "out_apkg": str(apkg_path) if apkg_path else None,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                audio_env = dict(os.environ)
                audio_env["HF_HOME"] = str(audio_hf_dir)
                if ctx.tokens.get("hf_token"):
                    audio_env["HF_TOKEN"] = str(ctx.tokens["hf_token"])
                _append_runner_to_pythonpath(audio_env)
                ld_path = build_cuda_ld_library_path(py_audio, audio_env)
                if ld_path:
                    audio_env["LD_LIBRARY_PATH"] = ld_path
                audio_worker_path = _resolve_worker_script_path(AUDIO_WORKER_FILENAME)
                run_subprocess_with_heartbeat(
                    [str(py_audio), str(audio_worker_path), str(audio_cfg)],
                    report_progress=ctx.report_progress,
                    progress_pct=20,
                    label="Fase 1: Transkripsi Faster-Whisper",
                    env=audio_env,
                )

        if cache_status.get("audio_whisper") == "miss" and ctx.cache_hf_to_drive and audio_hf_dir.exists():
            _upload_cache_bundle_safe(
                ctx,
                bundle_name="audio_whisper",
                src_dir=audio_hf_dir,
                progress_pct=36,
                cache_status=cache_status,
                allow_large=params["cache_upload_large"],
                swallow_errors=False,
            )

        _persist_checkpoint_file(ctx, segments_path, "segments.json", "application/json")
        _persist_checkpoint_file(ctx, transcript_md_path, "transcript.md", "text/markdown")
        _persist_checkpoint_file(ctx, transcript_srt_path, "transcript.srt", "text/plain")
        if apkg_path is not None and apkg_path.exists():
            _persist_checkpoint_file(ctx, apkg_path, "lecture_deck.apkg", "application/octet-stream")

        timings["audio"] = round(time.monotonic() - t_audio0, 2)
        cp["phase_audio_done"] = True
        cp["timings"] = timings
        cp["cache_status"] = cache_status
        ctx.save_checkpoint(cp)
    else:
        ctx.report_progress(36, "Fase 1 dilewati (pulih dari checkpoint audio).")

    segments: List[Dict[str, Any]] = json.loads(segments_path.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # FASE 2: 3-Layer Smart Keyframe Sampler (CPU)
    # -------------------------------------------------------------------------
    if cp.get("phase_sampling_done") and not keyframes_index_path.exists():
        _restore_checkpoint_file(ctx, keyframes_index_path, "keyframes_index.json")

    if not (cp.get("phase_sampling_done") and keyframes_index_path.exists()):
        t_samp0 = time.monotonic()
        keyframes_index = run_phase2_keyframe_sampling(
            video_path=video_path,
            segments=segments,
            output_dir=ctx.output_dir,
            sampling_strategy=params["sampling_strategy"],
            max_keyframes=params["max_keyframes"],
            report_progress=ctx.report_progress,
        )
        _persist_checkpoint_file(ctx, keyframes_index_path, "keyframes_index.json", "application/json")
        timings["sampling"] = round(time.monotonic() - t_samp0, 2)
        cp["phase_sampling_done"] = True
        cp["timings"] = timings
        ctx.save_checkpoint(cp)
    else:
        ctx.report_progress(49, "Fase 2 dilewati (pulih dari checkpoint keyframe).")
        keyframes_index = json.loads(keyframes_index_path.read_text(encoding="utf-8"))
        # Re-extract any missing local keyframe JPEGs (fast single-frame seek) for pending Phase 3 or Phase 4 preview_chart
        for kf in keyframes_index:
            rel_p = kf.get("rel_path")
            if not rel_p:
                continue
            dst_kf = ctx.output_dir / str(rel_p)
            if not dst_kf.exists():
                extract_single_frame(video_path, float(kf.get("timestamp_sec") or 0.0), dst_kf)

    # -------------------------------------------------------------------------
    # FASE 3: Pluggable VisualBackend Subprocess (/tmp/venv_vision)
    # -------------------------------------------------------------------------
    if (cp.get("phase_visual_done") or cp.get("completed_keyframes")) and not visual_events_path.exists():
        _restore_partial_visual_events_from_drive(ctx, visual_events_path)

    if not (cp.get("phase_visual_done") and visual_events_path.exists()):
        # CRITICAL (A1): Restore partial visual_events.json and check pending_kfs BEFORE syncing multi-GB caches or building venv!
        if not visual_events_path.exists():
            _restore_partial_visual_events_from_drive(ctx, visual_events_path)
        existing_visual_map = _load_existing_visual_events_map(visual_events_path)
        pending_kfs = [kf for kf in keyframes_index if kf.get("filename") not in existing_visual_map]

        if not pending_kfs:
            ordered_events = [
                existing_visual_map[kf["filename"]]
                for kf in keyframes_index
                if kf.get("filename") in existing_visual_map
            ]
            if not visual_events_path.exists():
                visual_events_path.write_text(
                    json.dumps(ordered_events, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            cp["phase_visual_done"] = True
            cp["completed_keyframes"] = sorted(existing_visual_map.keys())
            cp["timings"] = timings
            cp["cache_status"] = cache_status
            ctx.save_checkpoint(cp)
            ctx.report_progress(85, "Fase 3 dilewati (semua keyframe sudah ada di checkpoint visual_events.json).")
        else:
            t_vis0 = time.monotonic()
            vision_hf_dir = ctx.cache_dir / "hf_vision"
            vision_hf_dir.mkdir(parents=True, exist_ok=True)

            for bundle_name, sub_name in backend.get_cache_bundles():
                ctx.report_progress(51, f"Fase 3: Mengecek cache visual '{bundle_name}'...")
                target_sub = ctx.cache_dir / sub_name
                hit_state = _sync_bundle_with_local_check(
                    ctx, bundle_name, target_sub, merged_hf_dir=vision_hf_dir
                )
                cache_status[bundle_name] = hit_state

            ctx.report_progress(53, f"Fase 3: Menyiapkan /{backend.venv_name} ({backend.mode_name})...")
            vision_constraints = recipes_constraints_dir / backend.constraints_filename
            py_vision = ensure_recipe_venv(
                backend.venv_name,
                packages=backend.get_packages(params),
                constraints_path=vision_constraints if vision_constraints.exists() else None,
                system_site_packages=True,
                venv_root=Path("/tmp"),
            )
            ctx.report_progress(55, f"Fase 3: /tmp/{backend.venv_name} siap — memulai analisis visual...")

            def _on_visual_event(ev: Dict[str, Any]) -> None:
                if isinstance(ev.get("completed_filenames"), list):
                    cp["completed_keyframes"] = ev["completed_filenames"]
                    cp["timings"] = timings
                    cp["cache_status"] = cache_status
                    ctx.save_checkpoint(cp)
                    _persist_checkpoint_file(ctx, visual_events_path, "visual_events.json", "application/json")

            with tempfile.TemporaryDirectory() as td:
                vis_cfg_path = Path(td) / "vision_cfg.json"
                vis_cfg = backend.build_subprocess_config(
                    keyframes=keyframes_index,
                    output_dir=ctx.output_dir,
                    cache_dir=vision_hf_dir,
                    params=params,
                    completed_filenames=sorted(set(cp.get("completed_keyframes") or []).union(existing_visual_map.keys())),
                    video_path=video_path,
                )
                vis_cfg_path.write_text(json.dumps(vis_cfg, ensure_ascii=False), encoding="utf-8")
                vis_env = dict(os.environ)
                vis_env["HF_HOME"] = str(vision_hf_dir)
                vis_env["MODEL_CACHE_DIR"] = str(vision_hf_dir / "surya_models")
                _append_runner_to_pythonpath(vis_env)
                vis_ld = build_cuda_ld_library_path(py_vision, vis_env)
                if vis_ld:
                    vis_env["LD_LIBRARY_PATH"] = vis_ld
                if ctx.tokens.get("hf_token"):
                    vis_env["HF_TOKEN"] = str(ctx.tokens["hf_token"])
                vis_worker_path = backend.get_worker_script_path()
                vis_cmd = (
                    [str(py_vision), str(vis_worker_path), str(vis_cfg_path)]
                    if vis_worker_path is not None
                    else [str(py_vision), "-c", backend.get_worker_script(), str(vis_cfg_path)]
                )
                run_subprocess_with_heartbeat(
                    vis_cmd,
                    report_progress=ctx.report_progress,
                    progress_pct=60,
                    label=f"Fase 3: Visual Backend ({backend.mode_name})",
                    env=vis_env,
                    on_event=_on_visual_event,
                )

            with tempfile.TemporaryDirectory() as stage_td:
                stage_root = Path(stage_td)
                for bundle_name, _sub_name in backend.get_cache_bundles():
                    if cache_status.get(bundle_name) == "miss" and ctx.cache_hf_to_drive and vision_hf_dir.exists():
                        staged = stage_bundle_cache_dir(bundle_name, vision_hf_dir, stage_root)
                        if staged is None:
                            continue
                        _upload_cache_bundle_safe(
                            ctx,
                            bundle_name=bundle_name,
                            src_dir=staged,
                            progress_pct=85,
                            cache_status=cache_status,
                            allow_large=params["cache_upload_large"],
                            swallow_errors=True,
                        )

            _persist_checkpoint_file(ctx, visual_events_path, "visual_events.json", "application/json")
            timings["visual"] = round(time.monotonic() - t_vis0, 2)
            cp["phase_visual_done"] = True
            cp["timings"] = timings
            cp["cache_status"] = cache_status
            ctx.save_checkpoint(cp)
    else:
        ctx.report_progress(85, "Fase 3 dilewati (pulih dari checkpoint visual).")

    visual_events: List[Dict[str, Any]] = json.loads(visual_events_path.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # FASE 4: Temporal Alignment, Reporting & UTF-8 Safe Summary
    # -------------------------------------------------------------------------
    t_align0 = time.monotonic()
    ctx.report_progress(87, "Fase 4: Menjahit temporal alignment audio–visual & membuat laporan...")
    timeline = align_multimodal_timeline(segments, visual_events, yt_metadata=yt_meta)

    (ctx.output_dir / "multimodal_timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    full_md = render_multimodal_markdown(timeline, video_path.name, params)
    (ctx.output_dir / "multimodal_full.md").write_text(full_md, encoding="utf-8")

    preview_path = generate_preview_chart(
        ctx.output_dir,
        keyframes_index=keyframes_index,
        timeline=timeline,
        language=params["language"],
    )

    pdf_sections: List[Tuple[str, str]] = [
        (
            "Overview",
            f"Video: {video_path.name}\nVisual Mode: {params['visual_mode']}\n"
            f"Sampling: {params['sampling_strategy']} (max={params['max_keyframes']})\n"
            f"Segments: {timeline['stats']['segment_count']} | Visual Events: {timeline['stats']['visual_event_count']}",
        ),
        (
            "Synchronized Highlights",
            "\n".join(full_md.splitlines()[:80]),
        ),
    ]
    render_report_pdf(
        ctx.output_dir,
        title=f"Multimodal Video Intel — {timeline.get('title') or video_path.name}",
        sections=pdf_sections,
        image_paths=[preview_path] if preview_path else None,
        filename="report.pdf",
        rtl=(params["language"] == "ar"),
    )

    timings["align"] = round(time.monotonic() - t_align0, 2)
    summary_text = build_summary_for_gemini(
        video_name=video_path.name,
        params=params,
        timeline=timeline,
        timings=timings,
        cache_status=cache_status,
        output_dir=ctx.output_dir,
        max_bytes=SUMMARY_TARGET_MAX_BYTES,
    )
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(summary_text, encoding="utf-8")

    cp["phase_align_done"] = True
    cp["timings"] = timings
    ctx.save_checkpoint(cp)
    ctx.report_progress(93, "Analisis video multimodal selesai.")
