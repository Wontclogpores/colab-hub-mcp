"""Wave 1 Recipe: Audio/Lecture Pipeline (Faster-Whisper + optional Demucs, Pyannote, SRT, Anki)."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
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
        pkgs.append("pyannote.audio")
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
            subprocess.run(
                [str(py_bin), "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(src)],
                env=worker_env,
                check=True,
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
            subprocess.run(
                [str(py_bin), "-c", _AUDIO_WORKER_SCRIPT, str(wav_src), language, str(out_json), str(out_md), out_srt, out_apkg],
                env=worker_env,
                check=True,
            )

            if diarize:
                diar_script = (
                    "import json, sys\n"
                    "from pyannote.audio import Pipeline\n"
                    "src, hf_tok, out_p = sys.argv[1:4]\n"
                    "pipe = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', use_auth_token=hf_tok)\n"
                    "diar = pipe(src)\n"
                    "turns = [{'start': round(t.start, 2), 'end': round(t.end, 2), 'speaker': spk} for t, _, spk in diar.itertracks(yield_label=True)]\n"
                    "open(out_p, 'w', encoding='utf-8').write(json.dumps(turns, ensure_ascii=False, indent=2))\n"
                )
                subprocess.run(
                    [str(py_bin), "-c", diar_script, str(wav_src), ctx.tokens["hf_token"], str(ctx.output_dir / f"{src.stem}.speakers.json")],
                    env=worker_env,
                    check=True,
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
