"""Wave 1 Recipe: Audio/Lecture Pipeline (CohereLabs/cohere-transcribe-2.0 + isolated Pyannote diarization)."""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from uv_env import (
    build_cuda_ld_library_path,
    ensure_recipe_venv,
    resolve_constraints_path,
    resolve_worker_script_path,
)

RECIPE_META = {
    "name": "audio_lecture_pipeline",
    "zone": "media",
    "wave": 1,
    "default_gpu_profile": "t4",
}

ASR_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
COHERE_CACHE_BUNDLE = "audio_cohere_transcribe2"
COHERE_MODEL_HUB_REL = "hub/models--CohereLabs--cohere-transcribe-2.0"
COHERE_CACHE_MIN_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB guard against empty/corrupt archives
COHERE_SUPPORTED_LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
ALLOWED_TRANSCRIPT_MODES = ("clean", "verbatim")

_ARABIC_LETTER_CLS = (
    r"\u0621-\u064A\u066E-\u06D3\u06D5\u0671\u0750-\u077F"
    r"\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"
)
_ARABIC_MARK_CLS = r"\u064B-\u065F\u0670\u0640"
_ARABIC_LETTER_RE = re.compile(rf"[{_ARABIC_LETTER_CLS}]")
_HEBREW_HE_WORD_FINAL_RE = re.compile(
    rf"(?<=[{_ARABIC_LETTER_CLS}{_ARABIC_MARK_CLS}])\u05D4(?![{_ARABIC_LETTER_CLS}])"
)
_HEBREW_HE_ADJ_ARABIC_RE = re.compile(
    rf"(?:(?<=[{_ARABIC_LETTER_CLS}{_ARABIC_MARK_CLS}])\u05D4|\u05D4(?=[{_ARABIC_LETTER_CLS}]))"
)
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u3040-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]+"
)

_LANG_UNSET = object()


def _normalize_language(raw: Any) -> Optional[str]:
    """Normalize language param: omitted -> 'ar', None/'auto'/'' -> None (auto-detect), else 14 Cohere codes."""
    if raw is _LANG_UNSET:
        return "ar"
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("auto", "none"):
        return None
    if s not in COHERE_SUPPORTED_LANGUAGES:
        raise ValueError(
            f"language tidak valid untuk {ASR_MODEL_ID}: {s!r}. "
            f"Didukung: {', '.join(COHERE_SUPPORTED_LANGUAGES)}, atau null/'auto' untuk deteksi otomatis."
        )
    return s


def _normalize_transcript_mode(raw: Any) -> str:
    s = str("clean" if raw is None else raw).strip().lower() or "clean"
    if s not in ALLOWED_TRANSCRIPT_MODES:
        raise ValueError(
            f"transcript_mode tidak valid: {s!r}. Pilihan yang didukung: {', '.join(ALLOWED_TRANSCRIPT_MODES)}."
        )
    return s


def _sanitize_arabic_foreign_script(text: str) -> str:
    """Remove/replace stray non-Arabic script characters (Hebrew/Greek/Cyrillic/CJK/Thai) while preserving digits, punctuation, and Latin terms."""
    if not text:
        return text
    s = _HEBREW_HE_WORD_FINAL_RE.sub("ة", text)
    s = _HEBREW_HE_ADJ_ARABIC_RE.sub("ه", s)
    s = _FOREIGN_SCRIPT_RE.sub("", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _is_predominantly_arabic(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    return (len(_ARABIC_LETTER_RE.findall(text)) / float(len(letters))) >= 0.30


def _sanitize_arabic_segments(
    segments: List[dict[str, Any]], language: Optional[str]
) -> tuple[List[dict[str, Any]], int]:
    lang_norm = (language or "").strip().lower()
    if lang_norm and lang_norm != "ar":
        return segments, 0
    cleaned: List[dict[str, Any]] = []
    modified = 0
    for seg in segments:
        item = dict(seg)
        orig = str(item.get("text") or "")
        if lang_norm == "ar" or _is_predominantly_arabic(orig):
            fixed = _sanitize_arabic_foreign_script(orig)
            if fixed != orig:
                modified += 1
                item["text"] = fixed
        cleaned.append(item)
    return cleaned, modified


_DIARIZE_WORKER_SCRIPT = r'''
import gc
import json
import os
import sys
import wave
from pathlib import Path

src, out_p = sys.argv[1:3]
hf_tok = os.environ.get("HF_TOKEN") or ""
if not hf_tok:
    raise RuntimeError("HF_TOKEN env tidak tersedia untuk Pyannote speaker diarization.")

import torch
from pyannote.audio import Pipeline


def _load_pipeline(token: str):
    try:
        return Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    except TypeError as exc:
        msg = str(exc).lower()
        if "token" in msg or "unexpected keyword" in msg or not msg:
            return Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
        raise


def _load_diarization_input(path: str):
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32")
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        data = np.ascontiguousarray(data, dtype=np.float32)
        waveform = torch.from_numpy(data).unsqueeze(0)
        return {"waveform": waveform, "sample_rate": int(sr)}
    except Exception:
        pass
    try:
        import numpy as np

        with wave.open(path, "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                raw = wf.readframes(wf.getnframes())
                arr = np.ascontiguousarray(
                    np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0,
                    dtype=np.float32,
                )
                return {"waveform": torch.from_numpy(arr).unsqueeze(0), "sample_rate": 16000}
    except Exception:
        pass
    return path


pipe = _load_pipeline(hf_tok)
try:
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))

    diar = pipe(_load_diarization_input(src))
    ann = getattr(diar, "speaker_diarization", diar)
    turns = [
        {"start": round(float(t.start), 2), "end": round(float(t.end), 2), "speaker": str(spk)}
        for t, _, spk in ann.itertracks(yield_label=True)
    ]
    Path(out_p).write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")
finally:
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
'''


def _format_mmss(t: float) -> str:
    total = max(0, int(float(t)))
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _format_srt_ts(t: float) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((t - int(t)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _merge_speakers_into_segments(
    segments: List[dict[str, Any]], turns: List[dict[str, Any]]
) -> List[dict[str, Any]]:
    """Assign each transcript segment the speaker with largest total temporal overlap."""
    merged: List[dict[str, Any]] = []
    for seg in segments:
        item = dict(seg)
        seg_start = float(item.get("start", 0.0))
        seg_end = float(item.get("end", seg_start))
        overlap_by_speaker: dict[str, float] = {}
        for tr in turns:
            spk = tr.get("speaker")
            if not spk:
                continue
            ov = max(0.0, min(seg_end, float(tr["end"])) - max(seg_start, float(tr["start"])))
            if ov > 0.0:
                spk_key = str(spk)
                overlap_by_speaker[spk_key] = overlap_by_speaker.get(spk_key, 0.0) + ov
        if overlap_by_speaker:
            best_spk = max(overlap_by_speaker.items(), key=lambda kv: kv[1])[0]
            item["speaker"] = best_spk
        merged.append(item)
    return merged


def _render_transcript_md(segments: List[dict[str, Any]]) -> str:
    lines: List[str] = []
    for seg in segments:
        ts = _format_mmss(float(seg["start"]))
        spk = seg.get("speaker")
        prefix = f"[{ts}] [{spk}] " if spk else f"[{ts}] "
        lines.append(f"{prefix}{seg['text']}")
    return "\n".join(lines)


def _render_srt(segments: List[dict[str, Any]]) -> str:
    blocks: List[str] = []
    for idx, seg in enumerate(segments):
        spk = seg.get("speaker")
        text = f"[{spk}] {seg['text']}" if spk else str(seg["text"])
        blocks.append(
            f"{idx + 1}\n{_format_srt_ts(float(seg['start']))} --> {_format_srt_ts(float(seg['end']))}\n{text}"
        )
    return "\n\n".join(blocks)


def _apply_arabic_sanitization_to_outputs(
    out_json: Path,
    out_md: Path,
    out_srt: Path | None,
    language: Optional[str] = "ar",
) -> int:
    """Apply Arabic foreign-script sanitation safety pass to outputs on disk."""
    if not out_json.exists():
        return 0
    segments = json.loads(out_json.read_text(encoding="utf-8"))
    if not isinstance(segments, list):
        return 0
    cleaned, sanitized = _sanitize_arabic_segments(segments, language)
    if sanitized > 0:
        out_json.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
        out_md.write_text(_render_transcript_md(cleaned), encoding="utf-8")
        if out_srt is not None:
            out_srt.write_text(_render_srt(cleaned), encoding="utf-8")
    return sanitized


def _apply_diarization_to_outputs(
    out_json: Path,
    out_speakers: Path,
    out_md: Path,
    out_srt: Path | None,
) -> int:
    if not out_json.exists() or not out_speakers.exists():
        return 0
    segments = json.loads(out_json.read_text(encoding="utf-8"))
    turns = json.loads(out_speakers.read_text(encoding="utf-8"))
    if not isinstance(segments, list) or not isinstance(turns, list):
        return 0
    merged = _merge_speakers_into_segments(segments, turns)
    out_json.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(_render_transcript_md(merged), encoding="utf-8")
    if out_srt is not None:
        out_srt.write_text(_render_srt(merged), encoding="utf-8")
    return sum(1 for seg in merged if seg.get("speaker"))


def _prepare_16k_mono_wav(src: Path, tmp_dir: Path) -> Path:
    """Convert arbitrary audio/video input to 16kHz mono PCM16 WAV via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return src
    wav_path = tmp_dir / f"{src.stem}_16k.wav"
    res = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
        return wav_path
    return src


def _build_worker_env(
    py_bin: Path,
    cache_hf_dir: Path,
    hf_token: str = "",
    xet_cache_dir: Optional[Path] = None,
) -> dict[str, str]:
    env = dict(os.environ)
    hub_dir = cache_hf_dir / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(cache_hf_dir)
    env["HF_HUB_CACHE"] = str(hub_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    # Prevent stale TRANSFORMERS_CACHE inherited from colab_runner.py from overriding HF_HUB_CACHE
    env.pop("TRANSFORMERS_CACHE", None)
    if xet_cache_dir is not None:
        xet_cache_dir.mkdir(parents=True, exist_ok=True)
        env["HF_XET_CACHE"] = str(xet_cache_dir)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    ld_path = build_cuda_ld_library_path(py_bin, env)
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    runner_candidates = [Path("/tmp/colab_hub/runner"), Path(__file__).resolve().parents[1] / "runner"]
    extra_py = [str(p) for p in runner_candidates if p.exists()]
    if extra_py:
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([*extra_py, *([existing_pp] if existing_pp else [])])
    return env


def _inspect_cohere_cache(cache_dir: Path) -> tuple[int, List[str]]:
    """Measure unique non-symlink payload bytes in cache_dir and return a diagnostic summary."""
    if not cache_dir.exists():
        return 0, ["(direktori cache tidak ada)"]
    total_bytes = 0
    seen_inodes: set[tuple[int, int]] = set()
    sized_entries: List[tuple[int, str]] = []
    for p in cache_dir.rglob("*"):
        name = p.name
        if name.startswith(".colab_hub_cache_") or name.endswith(".lock"):
            continue
        if p.is_symlink() or not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        ino_key = (int(st.st_dev), int(st.st_ino))
        if st.st_ino and ino_key in seen_inodes:
            continue
        if st.st_ino:
            seen_inodes.add(ino_key)
        total_bytes += int(st.st_size)
        try:
            rel = p.relative_to(cache_dir).as_posix()
        except ValueError:
            rel = p.name
        sized_entries.append((int(st.st_size), rel))
    sized_entries.sort(key=lambda item: item[0], reverse=True)
    summary = [f"{rel} ({sz / (1024 * 1024):.2f} MB)" for sz, rel in sized_entries[:10]]
    if not summary:
        top_items = sorted(p.name for p in cache_dir.iterdir())[:10]
        summary = top_items or ["(kosong)"]
    return total_bytes, summary


_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9_-]{6,}\b")
_HF_REPO_URL_RE = re.compile(r"https://huggingface\.co/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def _redact_hf_tokens(text: str, extra_secret: str = "") -> str:
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", text)
    if extra_secret and len(extra_secret) >= 6:
        out = out.replace(extra_secret, "[REDACTED_HF_TOKEN]")
    return out


def _build_gated_repo_hint(stderr_text: str) -> str:
    low = stderr_text.lower()
    is_gated = (
        "gatedrepoerror" in low
        or "cannot access gated repo" in low
        or "speaker-diarization-community-1" in low
        or ("403 client error" in low and "huggingface.co" in low)
    )
    if not is_gated:
        return ""
    urls: List[str] = []
    for match in _HF_REPO_URL_RE.findall(stderr_text):
        clean_url = match.rstrip(".,;:)'\"")
        if clean_url not in urls:
            urls.append(clean_url)
    if "speaker-diarization-community-1" in low:
        comm_url = "https://huggingface.co/pyannote/speaker-diarization-community-1"
        if comm_url not in urls:
            urls.append(comm_url)
    if not urls:
        urls = [
            "https://huggingface.co/pyannote/speaker-diarization-3.1",
            "https://huggingface.co/pyannote/segmentation-3.0",
            "https://huggingface.co/pyannote/speaker-diarization-community-1",
        ]
    return (
        " Petunjuk: Setujui syarat akses repo gated Hugging Face dengan akun pemilik HF_TOKEN di: "
        + ", ".join(urls)
    )


def _run_worker_subprocess(
    cmd: List[str],
    *,
    env: dict[str, str],
    stage_label: str,
    max_tail_lines: int = 20,
) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    hf_secret = str(env.get("HF_TOKEN") or "")
    stderr_raw = getattr(res, "stderr", None) or ""
    stdout_raw = getattr(res, "stdout", None) or ""
    if res.returncode == 0:
        if stderr_raw.strip():
            print(_redact_hf_tokens(stderr_raw, hf_secret), file=sys.stderr, end="" if stderr_raw.endswith("\n") else "\n")
        return res

    combined = (stderr_raw.strip() or stdout_raw.strip())
    redacted = _redact_hf_tokens(combined, hf_secret)
    tail_lines = redacted.splitlines()[-max_tail_lines:] if redacted else []
    tail_text = "\n".join(tail_lines) if tail_lines else "(tidak ada output stderr)"
    hint = _build_gated_repo_hint(redacted)
    raise RuntimeError(f"{stage_label} gagal (exit {res.returncode}).{hint}\nStderr tail:\n{tail_text}")


def _sync_bundle_safe(ctx: Any, bundle_name: str, target_dir: Path, pct: int) -> bool:
    sync_fn = ctx.drive_io.sync_cache_bundle
    if "on_heartbeat" in inspect.signature(sync_fn).parameters:
        return bool(
            sync_fn(
                bundle_name,
                target_dir,
                on_heartbeat=lambda payload: ctx.report_progress(
                    pct,
                    payload.get("message", f"Sync cache {bundle_name}...")
                    if isinstance(payload, dict)
                    else str(payload),
                    "info",
                ),
            )
        )
    return bool(sync_fn(bundle_name, target_dir))


def run(ctx: Any) -> None:
    language = _normalize_language(ctx.params.get("language", _LANG_UNSET))
    transcript_mode = _normalize_transcript_mode(ctx.params.get("transcript_mode", "clean"))
    raw_diarize = ctx.params.get("enable_diarization", True)
    enable_diarization = True if raw_diarize is None else bool(raw_diarize)
    denoise = bool(ctx.params.get("denoise", False))
    export_srt = bool(ctx.params.get("export_srt", True))
    export_anki = bool(ctx.params.get("export_anki", False))

    hf_token = str((ctx.tokens or {}).get("hf_token") or "")
    if enable_diarization and not hf_token:
        raise RuntimeError("enable_diarization=true memerlukan HF_TOKEN (pyannote/speaker-diarization-3.1).")

    audio_exts = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm")
    inputs = sorted(p for p in ctx.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in audio_exts)
    if not inputs:
        raise FileNotFoundError("Tidak ada file audio/video ditemukan pada drive_input.")

    cohere_cache_dir = ctx.cache_dir / "hf_cohere"
    diarize_cache_dir = ctx.cache_dir / "hf_diarize"
    xet_cache_dir = ctx.cache_dir / "hf_xet"
    cohere_cache_hit = False
    if ctx.cache_hf_to_drive:
        ctx.report_progress(10, f"Menyinkronkan cache {COHERE_CACHE_BUNDLE} dari Google Drive...")
        cohere_cache_hit = _sync_bundle_safe(ctx, COHERE_CACHE_BUNDLE, cohere_cache_dir, pct=10)
        if cohere_cache_hit:
            restored_bytes, restored_entries = _inspect_cohere_cache(cohere_cache_dir)
            if restored_bytes < COHERE_CACHE_MIN_BYTES:
                warn_msg = (
                    f"[audio_lecture_pipeline] Cache Drive '{COHERE_CACHE_BUNDLE}' tidak valid/terlalu kecil "
                    f"({restored_bytes / (1024 * 1024):.2f} MB < {COHERE_CACHE_MIN_BYTES / (1024 * 1024):.0f} MB; "
                    f"isi: {', '.join(restored_entries)}). Mengabaikan cache hit dan akan membangun ulang cache setelah ASR."
                )
                print(warn_msg, file=sys.stderr)
                ctx.report_progress(12, warn_msg, "warning")
                cohere_cache_hit = False

    # Isolated uv venv 1: Cohere Transcribe 2.0 ASR (transformers>=5.27.0, Python 3.11+)
    cohere_constraints = resolve_constraints_path("audio_lecture_pipeline.txt")
    cohere_pkgs = [
        "transformers[torch,audio]>=5.27.0",
        "accelerate>=1.1.0",
        "soundfile>=0.13.0",
        "soxr>=0.5.0",
    ]
    if export_anki:
        cohere_pkgs.append("genanki")

    ctx.report_progress(18, "Menyiapkan venv terisolasi audio_cohere_asr (transformers>=5.27.0)...")
    venv_kwargs: dict[str, Any] = {
        "packages": cohere_pkgs,
        "constraints_path": cohere_constraints,
        "system_site_packages": True,
    }
    if sys.version_info < (3, 11) and "python_spec" in inspect.signature(ensure_recipe_venv).parameters:
        venv_kwargs["python_spec"] = ">=3.11"
    cohere_py_bin = ensure_recipe_venv("audio_cohere_asr", **venv_kwargs)
    cohere_env = _build_worker_env(
        cohere_py_bin,
        cohere_cache_dir,
        hf_token=hf_token,
        xet_cache_dir=xet_cache_dir,
    )

    # Isolated uv venv 2 (optional): Demucs vocal separation
    demucs_py_bin: Optional[Path] = None
    demucs_env: Optional[dict[str, str]] = None
    if denoise:
        ctx.report_progress(21, "Menyiapkan venv terisolasi audio_demucs...")
        demucs_py_bin = ensure_recipe_venv(
            "audio_demucs",
            packages=["demucs"],
            system_site_packages=True,
        )
        demucs_env = _build_worker_env(demucs_py_bin, ctx.cache_dir / "demucs")

    # Isolated uv venv 3 (optional): Pyannote speaker diarization (isolated from transformers>=5.27.0)
    diarize_py_bin: Optional[Path] = None
    diarize_env: Optional[dict[str, str]] = None
    if enable_diarization:
        ctx.report_progress(23, "Menyiapkan venv terisolasi audio_pyannote_diarize...")
        diarize_constraints = resolve_constraints_path("audio_pyannote.txt")
        diarize_py_bin = ensure_recipe_venv(
            "audio_pyannote_diarize",
            packages=["pyannote.audio", "soundfile"],
            constraints_path=diarize_constraints,
            system_site_packages=True,
        )
        diarize_env = _build_worker_env(
            diarize_py_bin,
            diarize_cache_dir,
            hf_token=hf_token,
            xet_cache_dir=xet_cache_dir,
        )

    worker_script = resolve_worker_script_path("cohere_asr_worker.py")

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    transcript_summaries: List[str] = []
    total_sanitized_arabic = 0
    total_oom_retries = 0
    total_windows = 0
    peak_vram_gb = 0.0
    observed_dtype = "auto"

    def _upload_cohere_cache_if_needed() -> None:
        nonlocal cohere_cache_hit
        if not ctx.cache_hf_to_drive or cohere_cache_hit or not cohere_cache_dir.exists():
            return
        cached_bytes, cache_entries = _inspect_cohere_cache(cohere_cache_dir)
        if cached_bytes < COHERE_CACHE_MIN_BYTES:
            warn_msg = (
                f"[audio_lecture_pipeline] Skip upload cache '{COHERE_CACHE_BUNDLE}': ukuran direktori cache "
                f"{cohere_cache_dir} hanya {cached_bytes / (1024 * 1024):.2f} MB "
                f"(< {COHERE_CACHE_MIN_BYTES / (1024 * 1024):.0f} MB). "
                f"Isi aktual: {', '.join(cache_entries)}"
            )
            print(warn_msg, file=sys.stderr)
            ctx.report_progress(88, warn_msg, "warning")
            return

        ctx.report_progress(
            88,
            f"Menyimpan cache {COHERE_CACHE_BUNDLE} ({cached_bytes / (1024 ** 3):.2f} GB) ke Google Drive...",
        )
        upload_fn = ctx.drive_io.upload_cache_bundle_atomic
        sig_params = inspect.signature(upload_fn).parameters
        upload_kwargs: dict[str, Any] = {}
        if "on_heartbeat" in sig_params:
            upload_kwargs["on_heartbeat"] = lambda msg: ctx.report_progress(
                88,
                msg.get("message", f"Upload cache {COHERE_CACHE_BUNDLE}...")
                if isinstance(msg, dict)
                else str(msg),
                "info",
            )
        model_hub_path = cohere_cache_dir / COHERE_MODEL_HUB_REL
        if "include_paths" in sig_params and model_hub_path.exists():
            hub_bytes, _ = _inspect_cohere_cache(model_hub_path)
            if hub_bytes >= COHERE_CACHE_MIN_BYTES:
                upload_kwargs["include_paths"] = [COHERE_MODEL_HUB_REL]
        upload_fn(COHERE_CACHE_BUNDLE, cohere_cache_dir, **upload_kwargs)
        cohere_cache_hit = True

    for idx, src in enumerate(inputs):
        if src.name in completed_files:
            continue
        pct = 25 + int((idx / max(1, len(inputs))) * 60)
        ctx.report_progress(pct, f"Mentranskrip {src.name} dengan Cohere Transcribe 2.0 ({idx + 1}/{len(inputs)})...")

        actual_src = src
        if denoise and demucs_py_bin is not None and demucs_env is not None:
            demucs_out = ctx.output_dir / "_demucs"
            _run_worker_subprocess(
                [str(demucs_py_bin), "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(src)],
                env=demucs_env,
                stage_label=f"Demucs vocal denoise ({src.name})",
            )
            vocals = list(demucs_out.rglob("vocals.wav"))
            if vocals:
                actual_src = vocals[0]

        out_json = ctx.output_dir / f"{src.stem}.segments.json"
        out_words_json = ctx.output_dir / f"{src.stem}.words.json"
        out_md = ctx.output_dir / f"{src.stem}.transcript.md"
        out_srt = str(ctx.output_dir / f"{src.stem}.srt") if export_srt else "NONE"
        out_apkg = str(ctx.output_dir / f"{src.stem}.apkg") if export_anki else "NONE"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav_src = _prepare_16k_mono_wav(actual_src, td_path)
            asr_stats_path = td_path / "asr_stats.json"
            asr_cfg_path = td_path / "asr_cfg.json"
            asr_cfg_path.write_text(
                json.dumps(
                    {
                        "model_id": ASR_MODEL_ID,
                        "language": language,
                        "transcript_mode": transcript_mode,
                        "hf_cache_dir": str(cohere_cache_dir),
                        "out_json": str(out_json),
                        "out_words_json": str(out_words_json),
                        "out_md": str(out_md),
                        "out_srt": out_srt,
                        "out_apkg": out_apkg,
                        "stats_path": str(asr_stats_path),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Phase 1: Cohere ASR subprocess (unloads model + exits cleanly before Pyannote starts)
            _run_worker_subprocess(
                [str(cohere_py_bin), str(worker_script), str(wav_src), str(asr_cfg_path)],
                env=cohere_env,
                stage_label=f"Cohere Transcribe 2.0 ASR ({src.name})",
            )
            _upload_cohere_cache_if_needed()

            if asr_stats_path.exists():
                try:
                    st = json.loads(asr_stats_path.read_text(encoding="utf-8"))
                    total_sanitized_arabic += int(st.get("sanitized_arabic_segments") or 0)
                    total_oom_retries += int(st.get("oom_retries") or 0)
                    total_windows += int(st.get("windows_count") or 0)
                    peak_vram_gb = max(peak_vram_gb, float(st.get("peak_vram_gb") or 0.0))
                    if st.get("dtype"):
                        observed_dtype = str(st["dtype"])
                except Exception:
                    pass

            san_disk = _apply_arabic_sanitization_to_outputs(
                out_json=out_json,
                out_md=out_md,
                out_srt=Path(out_srt) if export_srt else None,
                language=language,
            )
            total_sanitized_arabic += san_disk

            # Phase 2: Sequential isolated Pyannote diarization (only after Cohere ASR process exited)
            if enable_diarization and diarize_py_bin is not None and diarize_env is not None:
                out_speakers = ctx.output_dir / f"{src.stem}.speakers.json"
                _run_worker_subprocess(
                    [str(diarize_py_bin), "-c", _DIARIZE_WORKER_SCRIPT, str(wav_src), str(out_speakers)],
                    env=diarize_env,
                    stage_label=f"Pyannote speaker diarization ({src.name})",
                )
                _apply_diarization_to_outputs(
                    out_json=out_json,
                    out_speakers=out_speakers,
                    out_md=out_md,
                    out_srt=Path(out_srt) if export_srt else None,
                )

        completed_files.add(src.name)
        transcript_summaries.append(src.name)
        ctx.save_checkpoint({"completed_files": sorted(completed_files)})

    _upload_cohere_cache_if_needed()

    lang_display = language if language is not None else "auto"
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Audio Lecture Pipeline Summary\n\n"
        f"- Model: `{ASR_MODEL_ID}` | Language: `{lang_display}` | Transcript mode: `{transcript_mode}`\n"
        f"- Denoise (Demucs): `{denoise}` | Diarize (Pyannote): `{enable_diarization}`\n"
        f"- Export SRT: `{export_srt}` | Export Anki: `{export_anki}`\n"
        f"- ASR Drive cache bundle: `{COHERE_CACHE_BUNDLE}` | Dtype: `{observed_dtype}` | Peak VRAM: `{peak_vram_gb:.2f} GB`\n"
        f"- Macro-windows processed: `{total_windows}` | OOM auto-retries: `{total_oom_retries}` | Sanitized Arabic segments: `{total_sanitized_arabic}`\n"
        f"- Processed files ({len(transcript_summaries)}): {', '.join(transcript_summaries[:20])}\n",
        encoding="utf-8",
    )
    ctx.report_progress(92, "Pipeline transkripsi audio Cohere Transcribe 2.0 selesai.")
