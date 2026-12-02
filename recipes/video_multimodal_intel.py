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
from uv_env import ensure_recipe_venv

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
) -> List[Dict[str, Any]]:
    """Scan ASR segments for ID/EN/AR deictic references and emit keyframe targets at t + offset_sec."""
    triggers: List[Dict[str, Any]] = []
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
            triggers.append(
                {
                    "timestamp_sec": round(max(0.0, target_t), 3),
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


class VisualBackend(ABC):
    """Pluggable visual analysis backend interface.

    Sprint 2 `OmniBackend` (Qwen2.5-Omni-7B) drops into `VISUAL_BACKEND_REGISTRY`
    with its own `venv_name = "venv_omni"` and `constraints_filename = "video_multimodal_omni.txt"`
    without altering checkpointing, sampling, or temporal alignment.
    """

    mode_name: str = ""
    venv_name: str = "venv_vision"
    constraints_filename: str = "video_multimodal_intel.txt"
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
            "completed_filenames": list(completed_filenames),
            "events_path": str(output_dir / "visual_events.json"),
            "video_path": str(video_path) if video_path else None,
        }


_VISION_SUBPROCESS_SCRIPT = r'''
import json
import os
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mode = cfg["mode"]
keyframes = cfg["keyframes"]
output_dir = Path(cfg["output_dir"])
events_path = Path(cfg["events_path"])
language = cfg.get("language", "ar")
tashkeel = bool(cfg.get("tashkeel", False))
analysis_focus = str(cfg.get("analysis_focus") or "").strip()
completed_set = set(cfg.get("completed_filenames") or [])


def emit(obj):
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


# Load any already-completed events from previous checkpointed run
existing_events = {}
if events_path.exists():
    try:
        for ev in json.loads(events_path.read_text(encoding="utf-8")):
            if isinstance(ev, dict) and ev.get("filename"):
                existing_events[ev["filename"]] = ev
    except Exception:
        pass

effective_completed = completed_set.intersection(existing_events.keys())
pending = [kf for kf in keyframes if kf["filename"] not in effective_completed]
if not pending:
    emit({"progress_pct": 82, "message": "Fase 3: Semua keyframe sudah dianalisis (checkpoint hit)."})
    sys.exit(0)

from PIL import Image
import torch

has_cuda = torch.cuda.is_available()
vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if has_cuda
    else 0.0
)

# Determine which sub-engines are needed
need_ocr = mode == "slides_ocr" or (
    mode == "hybrid" and any(kf.get("suggested_route") == "slides_ocr" for kf in pending)
)
need_vlm = mode == "scene_vlm" or (
    mode == "hybrid" and any(kf.get("suggested_route") != "slides_ocr" for kf in pending)
)

ocr_ctx = None
vlm_ctx = None
tashkeel_fn = None


def load_surya():
    import inspect

    emit({"progress_pct": 56, "message": "Fase 3: Memuat model Surya OCR..."})
    try:
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        rec_sig = inspect.signature(RecognitionPredictor.__init__)
        if "foundation_predictor" in rec_sig.parameters:
            from surya.foundation import FoundationPredictor

            rec = RecognitionPredictor(FoundationPredictor())
        else:
            rec = RecognitionPredictor()
        return ("v2", DetectionPredictor(), rec)
    except Exception:
        from surya.ocr import run_ocr
        from surya.model.detection.model import load_model as load_det_model, load_processor as load_det_proc
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import load_processor as load_rec_proc

        return ("v1", run_ocr, load_det_model(), load_det_proc(), load_rec_model(), load_rec_proc())


def run_surya_on_image(img_path: Path) -> str:
    import inspect

    img = Image.open(img_path).convert("RGB")
    langs = ["ar", "en"] if language in ("ar", "auto") else [language, "en"]
    if ocr_ctx[0] == "v2":
        det_pred, rec_pred = ocr_ctx[1], ocr_ctx[2]
        call_params = list(inspect.signature(rec_pred.__call__).parameters.keys())
        if "det_predictor" in call_params and "langs" in call_params:
            preds = rec_pred([img], langs=[langs], det_predictor=det_pred)
        elif "det_predictor" in call_params:
            preds = rec_pred([img], det_predictor=det_pred)
        else:
            preds = rec_pred([img], [langs], det_pred)
        lines = [ln.text for ln in preds[0].text_lines if getattr(ln, "text", "").strip()]
        return "\n".join(lines).strip()
    _, run_ocr_fn, det_m, det_p, rec_m, rec_p = ocr_ctx
    preds = run_ocr_fn([img], [langs], det_m, det_p, rec_m, rec_p)
    lines = [ln.text for ln in preds[0].text_lines if getattr(ln, "text", "").strip()]
    return "\n".join(lines).strip()


def load_tashkeel():
    if not (tashkeel and language in ("ar", "auto")):
        return None
    try:
        from camel_tools.disambig.bert import BERTUnfactoredDisambiguator

        emit({"progress_pct": 58, "message": "Fase 3: Memuat CAMeLBERT-CA Tashkeel disambiguator..."})
        disambig = BERTUnfactoredDisambiguator.pretrained("ca")

        def _diacritize_camel(txt: str) -> str:
            out_lines = []
            for ln in txt.splitlines():
                tokens = ln.split()
                if not tokens:
                    out_lines.append("")
                    continue
                res = disambig.disambiguate(tokens)
                out_lines.append(
                    " ".join(
                        (d.analyses[0].analysis.get("diac") if d.analyses else d.word) or d.word
                        for d in res
                    )
                )
            return "\n".join(out_lines)

        return _diacritize_camel
    except Exception:
        pass

    try:
        from transformers import pipeline

        emit({"progress_pct": 58, "message": "Fase 3: Memuat fallback Arabic Tashkeel (CATT)..."})
        pipe = pipeline("text2text-generation", model="abjadai/catt-eo", device=0 if has_cuda else -1)
        return lambda txt: pipe(txt[:512])[0].get("generated_text", txt)
    except Exception:
        emit(
            {
                "progress_pct": 58,
                "message": "Fase 3: Model Tashkeel tidak tersedia di env ini — melanjutkan dengan teks OCR asli.",
                "level": "warn",
            }
        )
        return None


def load_qwen_vl():
    if not has_cuda:
        raise RuntimeError(
            "Mode 'scene_vlm'/'hybrid' memerlukan GPU CUDA (T4/L4/A100). "
            "Beralihlah ke 'audio_lecture_pipeline' atau visual_mode='slides_ocr'."
        )
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig

    use_bf16 = has_cuda and vram_gb >= 32.0
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct" if use_bf16 else "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"
    emit({"progress_pct": 60, "message": f"Fase 3: Memuat VLM {model_id} (VRAM={vram_gb:.1f}GB, bf16={use_bf16})..."})
    try:
        if use_bf16:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto"
            )
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            try:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, device_map="auto"
                )
            except Exception:
                model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, quantization_config=bnb_cfg, device_map="auto"
                )
        processor = AutoProcessor.from_pretrained(model_id, max_pixels=1024 * 1024)
        return (model, processor, model_id)
    except Exception as exc:
        raise RuntimeError(f"Gagal memuat Qwen2.5-VL-7B ({model_id}): {exc}") from exc


def downscale_for_vlm(img_path: Path, max_side: int = 1024) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        ratio = max_side / float(longest)
        img = img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)
    return img


def run_vlm_on_image(img_path: Path) -> dict:
    model, processor, _ = vlm_ctx
    img = downscale_for_vlm(img_path, max_side=1024)
    focus_clause = f" Fokus khusus: {analysis_focus}." if analysis_focus else ""
    prompt = (
        "Analisis frame video ini secara ringkas dan akurat. Kembalikan JSON valid dengan kunci: "
        '{"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}.'
        + focus_clause
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_in], images=[img], padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
    trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
    raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    # Best-effort structured JSON extraction
    parsed = {"scene_summary": raw_out, "visible_text": "", "visual_elements": []}
    s_idx = raw_out.find("{")
    e_idx = raw_out.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        try:
            obj = json.loads(raw_out[s_idx : e_idx + 1])
            if isinstance(obj, dict):
                parsed["scene_summary"] = str(obj.get("scene_summary") or raw_out)
                parsed["visible_text"] = str(obj.get("visible_text") or "")
                els = obj.get("visual_elements")
                parsed["visual_elements"] = [str(x) for x in els] if isinstance(els, list) else []
        except Exception:
            pass
    return parsed


# Run OCR pass first (free VRAM cleanly before loading VLM in hybrid mode!)
ocr_targets = [kf for kf in pending if mode == "slides_ocr" or (mode == "hybrid" and kf.get("suggested_route") == "slides_ocr")]
vlm_targets = [kf for kf in pending if mode == "scene_vlm" or (mode == "hybrid" and kf.get("suggested_route") != "slides_ocr")]

processed_count = 0
total_pending = max(1, len(pending))


def flush_checkpoint_batch(done_list):
    ordered_events = [existing_events[kf["filename"]] for kf in keyframes if kf["filename"] in existing_events]
    events_path.write_text(json.dumps(ordered_events, ensure_ascii=False, indent=2), encoding="utf-8")
    pct = 62 + int((processed_count / total_pending) * 20)
    emit(
        {
            "progress_pct": pct,
            "message": f"Fase 3: Menganalisis keyframe {processed_count}/{total_pending} ({mode})...",
            "completed_filenames": sorted(existing_events.keys()),
        }
    )


if need_ocr and ocr_targets:
    ocr_ctx = load_surya()
    tashkeel_fn = load_tashkeel()
    for kf in ocr_targets:
        img_p = output_dir / kf["rel_path"]
        ocr_text = run_surya_on_image(img_p)
        if tashkeel_fn and ocr_text:
            try:
                ocr_text = tashkeel_fn(ocr_text)
            except Exception:
                pass
        existing_events[kf["filename"]] = {
            "index": kf["index"],
            "timestamp_sec": kf["timestamp_sec"],
            "source": kf["source"],
            "filename": kf["filename"],
            "rel_path": kf["rel_path"],
            "backend_used": "slides_ocr",
            "scene_summary": "",
            "visible_text": ocr_text,
            "visual_elements": ["slide_text"] if ocr_text else [],
        }
        processed_count += 1
        if processed_count % 5 == 0 or processed_count == len(ocr_targets):
            flush_checkpoint_batch(existing_events)
    del ocr_ctx
    if has_cuda:
        torch.cuda.empty_cache()

if need_vlm and vlm_targets:
    vlm_ctx = load_qwen_vl()
    for idx_v, kf in enumerate(vlm_targets, start=1):
        img_p = output_dir / kf["rel_path"]
        vlm_res = run_vlm_on_image(img_p)
        existing_events[kf["filename"]] = {
            "index": kf["index"],
            "timestamp_sec": kf["timestamp_sec"],
            "source": kf["source"],
            "filename": kf["filename"],
            "rel_path": kf["rel_path"],
            "backend_used": "scene_vlm",
            "scene_summary": vlm_res["scene_summary"],
            "visible_text": vlm_res["visible_text"],
            "visual_elements": vlm_res["visual_elements"],
        }
        processed_count += 1
        if idx_v % 5 == 0 or idx_v == len(vlm_targets):
            flush_checkpoint_batch(existing_events)

ordered_events = [existing_events[kf["filename"]] for kf in keyframes if kf["filename"] in existing_events]
events_path.write_text(json.dumps(ordered_events, ensure_ascii=False, indent=2), encoding="utf-8")
emit({"progress_pct": 84, "message": f"Fase 3 selesai: {len(ordered_events)} event visual diekstrak."})
'''


class SlidesOcrBackend(VisualBackend):
    mode_name = "slides_ocr"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    requires_cuda = False

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        pkgs = ["surya-ocr", "pillow"]
        if params.get("tashkeel"):
            pkgs.append("transformers")
        return pkgs

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [("vision_surya", "surya")]

    def get_worker_script(self) -> str:
        return _VISION_SUBPROCESS_SCRIPT


class SceneVlmBackend(VisualBackend):
    mode_name = "scene_vlm"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    requires_cuda = True

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        return ["transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "pillow"]

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [("vision_qwen25_vl_4bit", "qwen25_vl_4bit")]

    def get_worker_script(self) -> str:
        return _VISION_SUBPROCESS_SCRIPT


class HybridBackend(VisualBackend):
    mode_name = "hybrid"
    venv_name = "venv_vision"
    constraints_filename = "video_multimodal_intel.txt"
    requires_cuda = True

    def get_packages(self, params: Dict[str, Any]) -> List[str]:
        return ["surya-ocr", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "pillow"]

    def get_cache_bundles(self) -> List[Tuple[str, str]]:
        return [
            ("vision_surya", "surya"),
            ("vision_qwen25_vl_4bit", "qwen25_vl_4bit"),
        ]

    def get_worker_script(self) -> str:
        return _VISION_SUBPROCESS_SCRIPT


_OMNI_SUBPROCESS_SCRIPT = r'''
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
keyframes = cfg["keyframes"]
output_dir = Path(cfg["output_dir"])
events_path = Path(cfg["events_path"])
video_path = Path(cfg["video_path"]) if cfg.get("video_path") else None
analysis_focus = str(cfg.get("analysis_focus") or "").strip()
clip_window_sec = float(cfg.get("clip_window_sec") or 12.0)
completed_set = set(cfg.get("completed_filenames") or [])


def emit(obj):
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


existing_events = {}
if events_path.exists():
    try:
        for ev in json.loads(events_path.read_text(encoding="utf-8")):
            if isinstance(ev, dict) and ev.get("filename"):
                existing_events[ev["filename"]] = ev
    except Exception:
        pass

effective_completed = completed_set.intersection(existing_events.keys())
pending = [kf for kf in keyframes if kf["filename"] not in effective_completed]
if not pending:
    emit({"progress_pct": 82, "message": "Fase 3 (omni): Semua segmen sudah dianalisis (checkpoint hit)."})
    sys.exit(0)

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Mode 'omni' (Qwen2.5-Omni-7B) memerlukan GPU CUDA (L4/A100).")

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
if vram_gb < 18.0:
    raise RuntimeError(
        f"Mode 'omni' (Qwen2.5-Omni-7B) memerlukan >= 18 GB VRAM (L4/A100), terdeteksi {vram_gb:.1f} GB. "
        "Gunakan visual_mode='hybrid' atau 'scene_vlm' untuk GPU T4."
    )

from transformers import BitsAndBytesConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

model_id = "Qwen/Qwen2.5-Omni-7B"
use_bf16 = vram_gb >= 32.0
emit({"progress_pct": 58, "message": f"Fase 3 (omni): Memuat {model_id} (VRAM={vram_gb:.1f}GB, bf16={use_bf16})..."})

if use_bf16:
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
else:
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map="auto"
    )

# Reclaim ~4 GB VRAM: text-only multimodal analysis uses Thinker without Talker speech synthesis
if hasattr(model, "disable_talker"):
    model.disable_talker()

processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
ffmpeg_bin = shutil.which("ffmpeg")


def extract_clip(center_t: float, dst_mp4: Path) -> bool:
    if not (ffmpeg_bin and video_path and video_path.exists()):
        return False
    start_t = max(0.0, center_t - min(4.0, clip_window_sec * 0.35))
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_t:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{clip_window_sec:.2f}",
            "-vf",
            "fps=1.5,scale='min(720,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(dst_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dst_mp4.exists() and dst_mp4.stat().st_size > 0


def infer_omni(kf: dict, tmp_dir: Path) -> dict:
    focus_clause = f" Fokus khusus: {analysis_focus}." if analysis_focus else ""
    prompt = (
        "Analisis klip video+audio ini secara serentak (visual layar, teks terlihat, dan isyarat akustik/intonasi/musik/pacing). "
        'Kembalikan JSON valid: {"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}.'
        + focus_clause
    )
    clip_path = tmp_dir / f"clip_{kf['index']:04d}.mp4"
    use_video_clip = extract_clip(float(kf.get("timestamp_sec") or 0.0), clip_path)

    if use_video_clip:
        media_item = {"type": "video", "video": str(clip_path)}
    else:
        media_item = {"type": "image", "image": str(output_dir / kf["rel_path"])}

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a precise multimodal audio-video analyst."}],
        },
        {
            "role": "user",
            "content": [media_item, {"type": "text", "text": prompt}],
        },
    ]
    text_in = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_video_clip)
    inputs = processor(
        text=text_in,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_video_clip,
    ).to(model.device)
    with torch.inference_mode():
        gen_out = model.generate(**inputs, use_audio_in_video=use_video_clip, return_audio=False, max_new_tokens=360)
    seq = gen_out[0] if isinstance(gen_out, tuple) else gen_out
    trimmed = seq[:, inputs.input_ids.shape[1] :]
    raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    parsed = {"scene_summary": raw_out, "visible_text": "", "audio_cues": "", "visual_elements": []}
    s_idx = raw_out.find("{")
    e_idx = raw_out.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        try:
            obj = json.loads(raw_out[s_idx : e_idx + 1])
            if isinstance(obj, dict):
                parsed["scene_summary"] = str(obj.get("scene_summary") or raw_out)
                parsed["visible_text"] = str(obj.get("visible_text") or "")
                parsed["audio_cues"] = str(obj.get("audio_cues") or "")
                els = obj.get("visual_elements")
                parsed["visual_elements"] = [str(x) for x in els] if isinstance(els, list) else []
        except Exception:
            pass
    if clip_path.exists():
        try:
            clip_path.unlink()
        except OSError:
            pass
    return parsed


total_pending = max(1, len(pending))
with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    for idx_k, kf in enumerate(pending, start=1):
        res = infer_omni(kf, td_path)
        existing_events[kf["filename"]] = {
            "index": kf["index"],
            "timestamp_sec": kf["timestamp_sec"],
            "source": kf["source"],
            "filename": kf["filename"],
            "rel_path": kf["rel_path"],
            "backend_used": "omni",
            "scene_summary": res["scene_summary"],
            "visible_text": res["visible_text"],
            "audio_cues": res["audio_cues"],
            "visual_elements": res["visual_elements"],
        }
        if idx_k % 5 == 0 or idx_k == len(pending):
            ordered = [existing_events[k["filename"]] for k in keyframes if k["filename"] in existing_events]
            events_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
            pct = 62 + int((idx_k / total_pending) * 20)
            emit(
                {
                    "progress_pct": pct,
                    "message": f"Fase 3 (omni): Menganalisis klip {idx_k}/{total_pending}...",
                    "completed_filenames": sorted(existing_events.keys()),
                }
            )

ordered = [existing_events[k["filename"]] for k in keyframes if k["filename"] in existing_events]
events_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
emit({"progress_pct": 84, "message": f"Fase 3 (omni) selesai: {len(ordered)} event audio-visual diekstrak."})
'''


class OmniBackend(VisualBackend):
    """Sprint 2 drop-in unified audio+video backend (Qwen2.5-Omni-7B in isolated /tmp/venv_omni)."""

    mode_name = "omni"
    venv_name = "venv_omni"
    constraints_filename = "video_multimodal_omni.txt"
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
        return _OMNI_SUBPROCESS_SCRIPT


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


# =============================================================================
# Phase 1 Audio Subprocess Script (/tmp/venv_audio)
# =============================================================================

_AUDIO_SUBPROCESS_SCRIPT = r'''
import json
import sys
import wave
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src_wav = cfg["wav_path"]
language = cfg["language"]
diarize = bool(cfg["diarize"])
export_anki = bool(cfg["export_anki"])
hf_token = cfg.get("hf_token") or ""
out_json = Path(cfg["out_json"])
out_md = Path(cfg["out_md"])
out_srt = Path(cfg["out_srt"])
out_apkg = Path(cfg["out_apkg"]) if cfg.get("out_apkg") else None


def emit(obj):
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


def load_wav_16k_float32(path: str):
    """Decode 16kHz mono PCM16 WAV via stdlib wave + numpy, bypassing PyAV version incompatibilities."""
    import numpy as np

    with wave.open(path, "rb") as wf:
        if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
            raw = wf.readframes(wf.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return path


import torch
from faster_whisper import WhisperModel

has_cuda = torch.cuda.is_available()
lang_arg = None if language == "auto" else language
audio_input = load_wav_16k_float32(src_wav)


def _transcribe_with(device_name: str, ctype: str):
    emit({"progress_pct": 18, "message": f"Fase 1: Memuat Faster-Whisper large-v3-turbo (device={device_name}, {ctype})..."})
    mdl = WhisperModel("large-v3-turbo", device=device_name, compute_type=ctype)
    segs_iter, _info = mdl.transcribe(audio_input, language=lang_arg, vad_filter=True)
    out = []
    for idx, s in enumerate(segs_iter, start=1):
        out.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()})
        if idx % 25 == 0:
            emit({"progress_pct": 25, "message": f"Fase 1: Mentranskrip segmen #{idx} ({int(s.end)}s)..."})
    return out


try:
    items = _transcribe_with("cuda" if has_cuda else "cpu", "float16" if has_cuda else "int8")
except RuntimeError as exc:
    if has_cuda and ("libcublas" in str(exc).lower() or "libcudnn" in str(exc).lower() or "cuda" in str(exc).lower()):
        emit({"progress_pct": 19, "message": f"Fase 1: Fallback ASR ke CPU int8 karena CUDA lib ({str(exc)[:120]})...", "level": "warn"})
        items = _transcribe_with("cpu", "int8")
    else:
        raise

if diarize and hf_token:
    emit({"progress_pct": 31, "message": "Fase 1: Menjalankan Pyannote speaker diarization..."})
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    diar = pipe(src_wav)
    turns = [
        {"start": float(t.start), "end": float(t.end), "speaker": str(spk)}
        for t, _, spk in diar.itertracks(yield_label=True)
    ]
    for it in items:
        best_spk, best_ov = None, 0.0
        for tr in turns:
            ov = max(0.0, min(it["end"], tr["end"]) - max(it["start"], tr["start"]))
            if ov > best_ov:
                best_ov = ov
                best_spk = tr["speaker"]
        if best_spk:
            it["speaker"] = best_spk


def srt_ts(t):
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


out_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
out_md.write_text(
    "\n".join(
        f"[{i['start']}s]{' (' + i['speaker'] + ')' if i.get('speaker') else ''} {i['text']}"
        for i in items
    ),
    encoding="utf-8",
)
out_srt.write_text(
    "\n\n".join(
        f"{k + 1}\n{srt_ts(i['start'])} --> {srt_ts(i['end'])}\n{i['text']}"
        for k, i in enumerate(items)
    ),
    encoding="utf-8",
)

if export_anki and out_apkg is not None:
    import genanki

    deck = genanki.Deck(2059400119, "Colab-Hub Video Multimodal Deck")
    m = genanki.Model(
        1607392329,
        "Simple",
        fields=[{"name": "Time"}, {"name": "Text"}],
        templates=[{"name": "Card 1", "qfmt": "{{Time}}", "afmt": "{{FrontSide}}<hr>{{Text}}"}],
    )
    for it in items:
        deck.add_note(genanki.Note(model=m, fields=[f"{it['start']}s-{it['end']}s", it["text"]]))
    genanki.Package(deck).write_to_file(str(out_apkg))

emit({"progress_pct": 35, "message": f"Fase 1 selesai: {len(items)} segmen audio."})
'''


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


def stage_bundle_cache_dir(bundle_name: str, hf_root: Path, staging_root: Path) -> Optional[Path]:
    """Filter HF_HOME/hub to only repos belonging to bundle_name so multi-bundle backends never duplicate weights."""
    hub_dir = hf_root / "hub"
    prefixes = BUNDLE_REPO_PREFIXES.get(bundle_name)
    if not prefixes or not hub_dir.exists():
        return hf_root if hf_root.exists() and any(hf_root.iterdir()) else None

    matched = [
        p
        for p in hub_dir.iterdir()
        if any(p.name.lower().startswith(pref.lower()) for pref in prefixes)
    ]
    if not matched:
        return None

    dst_hub = staging_root / bundle_name / "hub"
    dst_hub.mkdir(parents=True, exist_ok=True)
    for src in matched:
        dst = dst_hub / src.name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=_fast_link_or_copy)
        else:
            _fast_link_or_copy(str(src), str(dst))
    return staging_root / bundle_name


def _restore_partial_visual_events_from_drive(ctx: Any, visual_events_path: Path) -> bool:
    """Best-effort restore of visual_events.json from Drive job_output on cross-VM checkpoint resume."""
    if visual_events_path.exists():
        return True
    dio = getattr(ctx, "drive_io", None)
    if not dio or not hasattr(dio, "list_files") or not hasattr(dio, "download_file"):
        return False
    out_id = (getattr(dio, "drive_folder_ids", None) or {}).get("job_output")
    if not out_id:
        return False
    try:
        matches = dio.list_files(out_id, name_equals="visual_events.json", page_size=1)
        if matches:
            dio.download_file(str(matches[0]["id"]), visual_events_path)
            return visual_events_path.exists()
    except Exception:
        return False
    return False


def _build_cuda_ld_library_path(venv_python: Path, base_env: Dict[str, str]) -> str:
    """Discover pip-installed nvidia/*/lib directories inside the venv and system packages for CTranslate2/CUDA."""
    lib_dirs: List[str] = []
    search_roots = [
        venv_python.parent.parent / "lib",
        Path("/usr/local/lib"),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for nv_lib in root.glob("python*/site-packages/nvidia/*/lib"):
            if nv_lib.is_dir():
                lib_dirs.append(str(nv_lib))
        for nv_lib in root.glob("python*/dist-packages/nvidia/*/lib"):
            if nv_lib.is_dir():
                lib_dirs.append(str(nv_lib))
    existing = base_env.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.append(existing)
    # Preserve order while deduplicating
    seen: set[str] = set()
    uniq = [d for d in lib_dirs if d and not (d in seen or seen.add(d))]
    return os.pathsep.join(uniq)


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
        shutil.copytree(local_subdir, merged_hf_dir, dirs_exist_ok=True)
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
                ld_path = _build_cuda_ld_library_path(py_audio, audio_env)
                if ld_path:
                    audio_env["LD_LIBRARY_PATH"] = ld_path
                run_subprocess_with_heartbeat(
                    [str(py_audio), "-c", _AUDIO_SUBPROCESS_SCRIPT, str(audio_cfg)],
                    report_progress=ctx.report_progress,
                    progress_pct=20,
                    label="Fase 1: Transkripsi Faster-Whisper",
                    env=audio_env,
                )

        if cache_status.get("audio_whisper") == "miss" and ctx.cache_hf_to_drive and audio_hf_dir.exists():
            ctx.report_progress(36, "Fase 1: Mengunggah cache audio_whisper (.tar.zst) ke Drive...")
            ctx.drive_io.upload_cache_bundle_atomic("audio_whisper", audio_hf_dir)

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
        timings["sampling"] = round(time.monotonic() - t_samp0, 2)
        cp["phase_sampling_done"] = True
        cp["timings"] = timings
        ctx.save_checkpoint(cp)
    else:
        ctx.report_progress(49, "Fase 2 dilewati (pulih dari checkpoint keyframe).")
        keyframes_index = json.loads(keyframes_index_path.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # FASE 3: Pluggable VisualBackend Subprocess (/tmp/venv_vision)
    # -------------------------------------------------------------------------
    if not (cp.get("phase_visual_done") and visual_events_path.exists()):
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

        if cp.get("completed_keyframes") and not visual_events_path.exists():
            _restore_partial_visual_events_from_drive(ctx, visual_events_path)

        def _on_visual_event(ev: Dict[str, Any]) -> None:
            if isinstance(ev.get("completed_filenames"), list):
                cp["completed_keyframes"] = ev["completed_filenames"]
                cp["timings"] = timings
                cp["cache_status"] = cache_status
                ctx.save_checkpoint(cp)
                # Best-effort persist partial visual_events.json to Drive for true cross-VM resume
                if (
                    visual_events_path.exists()
                    and hasattr(ctx.drive_io, "upload_file_resumable")
                    and (getattr(ctx.drive_io, "drive_folder_ids", None) or {}).get("job_output")
                ):
                    try:
                        out_id = ctx.drive_io.drive_folder_ids["job_output"]
                        uploaded = ctx.drive_io.upload_file_resumable(
                            visual_events_path,
                            parent_id=out_id,
                            name="visual_events.json",
                            mime_type="application/json",
                        )
                        if hasattr(ctx.drive_io, "list_files") and hasattr(ctx.drive_io, "delete_file"):
                            for old in ctx.drive_io.list_files(out_id, name_equals="visual_events.json", page_size=10):
                                if str(old.get("id")) != str(uploaded.get("id")):
                                    ctx.drive_io.delete_file(str(old["id"]))
                    except Exception:
                        pass

        with tempfile.TemporaryDirectory() as td:
            vis_cfg_path = Path(td) / "vision_cfg.json"
            vis_cfg = backend.build_subprocess_config(
                keyframes=keyframes_index,
                output_dir=ctx.output_dir,
                cache_dir=vision_hf_dir,
                params=params,
                completed_filenames=cp.get("completed_keyframes") or [],
                video_path=video_path,
            )
            vis_cfg_path.write_text(json.dumps(vis_cfg, ensure_ascii=False), encoding="utf-8")
            vis_env = dict(os.environ)
            vis_env["HF_HOME"] = str(vision_hf_dir)
            vis_ld = _build_cuda_ld_library_path(py_vision, vis_env)
            if vis_ld:
                vis_env["LD_LIBRARY_PATH"] = vis_ld
            if ctx.tokens.get("hf_token"):
                vis_env["HF_TOKEN"] = str(ctx.tokens["hf_token"])
            run_subprocess_with_heartbeat(
                [str(py_vision), "-c", backend.get_worker_script(), str(vis_cfg_path)],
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
                    ctx.report_progress(85, f"Fase 3: Mengunggah cache {bundle_name} (.tar.zst) ke Drive...")
                    try:
                        ctx.drive_io.upload_cache_bundle_atomic(bundle_name, staged)
                    except Exception:
                        pass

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
