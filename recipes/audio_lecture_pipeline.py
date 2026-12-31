"""Wave 1 Recipe: Audio/Lecture Pipeline (Faster-Whisper + optional Demucs, Pyannote, SRT, Anki)."""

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
from typing import Any, List

from uv_env import build_cuda_ld_library_path, ensure_recipe_venv

RECIPE_META = {
    "name": "audio_lecture_pipeline",
    "zone": "media",
    "wave": 1,
    "default_gpu_profile": "t4",
}

_AUDIO_WORKER_SCRIPT = r'''
import json
import sys
import wave
from pathlib import Path

src, lang, out_json, out_md, out_srt, out_apkg = sys.argv[1:7]

try:
    from uv_env import is_cuda_shared_lib_error
except Exception:
    def is_cuda_shared_lib_error(exc):
        msg = str(exc).lower()
        if any(f in msg for f in ("out of memory", "oom", "device-side assert", "illegal memory access")):
            return False
        return any(
            m in msg
            for m in ("libcublas", "libcudnn", "cannot open shared object", "cublas_status_not_initialized", "cudnn_status")
        )


def load_wav_16k_float32(path: str):
    """Decode 16kHz mono PCM16 WAV via stdlib wave + numpy, bypassing PyAV 16+ incompatibilities."""
    try:
        with wave.open(path, "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                import numpy as np

                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        pass
    return path


import torch
from faster_whisper import WhisperModel

has_cuda = torch.cuda.is_available()
lang_arg = None if lang == "auto" else lang
audio_input = load_wav_16k_float32(src)


def _transcribe_with(device_name: str, ctype: str):
    model = WhisperModel("large-v3-turbo", device=device_name, compute_type=ctype)
    segs, _info = model.transcribe(audio_input, language=lang_arg, vad_filter=True)
    return [{"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()} for s in segs]


try:
    items = _transcribe_with("cuda" if has_cuda else "cpu", "float16" if has_cuda else "int8")
except (RuntimeError, OSError) as exc:
    if has_cuda and is_cuda_shared_lib_error(exc):
        print(f"[audio_lecture_pipeline] Fallback ASR ke CPU int8 karena CUDA shared lib: {str(exc)[:140]}", file=sys.stderr)
        items = _transcribe_with("cpu", "int8")
    else:
        raise

Path(out_json).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
Path(out_md).write_text("\n".join(f"[{i['start']}s] {i['text']}" for i in items), encoding="utf-8")
if out_srt != "NONE":
    def ts(t):
        h, rem = divmod(int(t), 3600)
        m, s = divmod(rem, 60)
        ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    srt = "\n\n".join(f"{k + 1}\n{ts(i['start'])} --> {ts(i['end'])}\n{i['text']}" for k, i in enumerate(items))
    Path(out_srt).write_text(srt, encoding="utf-8")
if out_apkg != "NONE":
    import genanki

    deck = genanki.Deck(2059400110, "Colab-Hub Lecture Deck")
    m = genanki.Model(
        1607392319,
        "Simple",
        fields=[{"name": "Time"}, {"name": "Text"}],
        templates=[{"name": "Card 1", "qfmt": "{{Time}}", "afmt": "{{FrontSide}}<hr>{{Text}}"}],
    )
    for it in items:
        deck.add_note(genanki.Note(model=m, fields=[f"{it['start']}s-{it['end']}s", it["text"]]))
    genanki.Package(deck).write_to_file(out_apkg)
'''

_DIARIZE_WORKER_SCRIPT = r'''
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
if torch.cuda.is_available():
    pipe.to(torch.device("cuda"))

diar = pipe(_load_diarization_input(src))
ann = getattr(diar, "speaker_diarization", diar)
turns = [
    {"start": round(float(t.start), 2), "end": round(float(t.end), 2), "speaker": str(spk)}
    for t, _, spk in ann.itertracks(yield_label=True)
]
Path(out_p).write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")
'''


def _format_srt_ts(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int((t - int(t)) * 1000)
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
        spk = seg.get("speaker")
        prefix = f"[{seg['start']}s] [{spk}] " if spk else f"[{seg['start']}s] "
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
    """Convert arbitrary audio/video input to 16kHz mono PCM16 WAV via ffmpeg to bypass PyAV 16+ decoding issues."""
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


def _build_worker_env(py_bin: Path, cache_hf_dir: Path, hf_token: str = "") -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("HF_HOME", str(cache_hf_dir))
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


def run(ctx: Any) -> None:
    language = str(ctx.params.get("language") or "ar")
    denoise = bool(ctx.params.get("denoise", False))
    diarize = bool(ctx.params.get("diarize", False))
    export_srt = bool(ctx.params.get("export_srt", True))
    export_anki = bool(ctx.params.get("export_anki", False))

    if diarize and not ctx.tokens.get("hf_token"):
        raise RuntimeError("diarize=true memerlukan HF_TOKEN (pyannote/speaker-diarization-3.1).")

    audio_exts = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm")
    inputs = sorted(p for p in ctx.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in audio_exts)
    if not inputs:
        raise FileNotFoundError("Tidak ada file audio/video ditemukan pada drive_input.")

    if ctx.cache_hf_to_drive:
        ctx.report_progress(10, "Menyinkronkan cache Faster-Whisper dari Google Drive...")
        ctx.drive_io.sync_cache_bundle("audio_whisper", ctx.cache_dir / "hf")

    constraints = Path("/tmp/colab_hub/recipes/constraints/audio.txt")
    pkgs = ["faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
    if denoise:
        pkgs.append("demucs")
    if diarize:
        pkgs.extend(["pyannote.audio", "soundfile"])
    if export_anki:
        pkgs.append("genanki")

    ctx.report_progress(20, "Menyiapkan environment uv untuk audio_lecture_pipeline...")
    py_bin = ensure_recipe_venv(
        "audio_lecture_pipeline",
        packages=pkgs,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )
    worker_env = _build_worker_env(
        py_bin,
        ctx.cache_dir / "hf",
        hf_token=str((ctx.tokens or {}).get("hf_token") or ""),
    )

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    transcript_summaries: List[str] = []

    for idx, src in enumerate(inputs):
        if src.name in completed_files:
            continue
        pct = 25 + int((idx / max(1, len(inputs))) * 60)
        ctx.report_progress(pct, f"Mentranskrip {src.name} ({idx + 1}/{len(inputs)})...")

        actual_src = src
        if denoise:
            demucs_out = ctx.output_dir / "_demucs"
            _run_worker_subprocess(
                [str(py_bin), "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(src)],
                env=worker_env,
                stage_label=f"Demucs vocal denoise ({src.name})",
            )
            vocals = list(demucs_out.rglob("vocals.wav"))
            if vocals:
                actual_src = vocals[0]

        out_json = ctx.output_dir / f"{src.stem}.segments.json"
        out_md = ctx.output_dir / f"{src.stem}.transcript.md"
        out_srt = str(ctx.output_dir / f"{src.stem}.srt") if export_srt else "NONE"
        out_apkg = str(ctx.output_dir / f"{src.stem}.apkg") if export_anki else "NONE"

        with tempfile.TemporaryDirectory() as td:
            wav_src = _prepare_16k_mono_wav(actual_src, Path(td))
            _run_worker_subprocess(
                [str(py_bin), "-c", _AUDIO_WORKER_SCRIPT, str(wav_src), language, str(out_json), str(out_md), out_srt, out_apkg],
                env=worker_env,
                stage_label=f"Faster-Whisper ASR ({src.name})",
            )

            if diarize:
                out_speakers = ctx.output_dir / f"{src.stem}.speakers.json"
                diar_env = dict(worker_env)
                diar_env["HF_TOKEN"] = str(ctx.tokens["hf_token"])
                _run_worker_subprocess(
                    [str(py_bin), "-c", _DIARIZE_WORKER_SCRIPT, str(wav_src), str(out_speakers)],
                    env=diar_env,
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

    if ctx.cache_hf_to_drive and (ctx.cache_dir / "hf").exists():
        ctx.report_progress(88, "Menyimpan cache Faster-Whisper ke Google Drive...")
        upload_fn = ctx.drive_io.upload_cache_bundle_atomic
        if "on_heartbeat" in inspect.signature(upload_fn).parameters:
            upload_fn(
                "audio_whisper",
                ctx.cache_dir / "hf",
                on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
            )
        else:
            upload_fn("audio_whisper", ctx.cache_dir / "hf")

    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Audio Lecture Pipeline Summary\n\n"
        f"- Language: `{language}`\n"
        f"- Denoise (Demucs): `{denoise}` | Diarize (Pyannote): `{diarize}`\n"
        f"- Export SRT: `{export_srt}` | Export Anki: `{export_anki}`\n"
        f"- Processed files ({len(transcript_summaries)}): {', '.join(transcript_summaries[:20])}\n",
        encoding="utf-8",
    )
    ctx.report_progress(92, "Pipeline transkripsi audio selesai.")
