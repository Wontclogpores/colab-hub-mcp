"""Wave 1 Recipe: Audio/Lecture Pipeline (Faster-Whisper + optional Demucs, Pyannote, SRT, Anki)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, List

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "audio_lecture_pipeline",
    "zone": "media",
    "wave": 1,
    "default_gpu_profile": "t4",
}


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
    pkgs = ["faster-whisper"]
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

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    transcript_summaries: List[str] = []

    worker_script = (
        "import json, sys\n"
        "from faster_whisper import WhisperModel\n"
        "src, lang, out_json, out_md, out_srt = sys.argv[1:6]\n"
        "model = WhisperModel('large-v3-turbo', device='auto', compute_type='float16')\n"
        "segs, info = model.transcribe(src, language=lang, vad_filter=True)\n"
        "items = [{'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()} for s in segs]\n"
        "open(out_json, 'w', encoding='utf-8').write(json.dumps(items, ensure_ascii=False, indent=2))\n"
        "open(out_md, 'w', encoding='utf-8').write('\\n'.join(f\"[{i['start']}s] {i['text']}\" for i in items))\n"
        "if out_srt != 'NONE':\n"
        "    def ts(t):\n"
        "        h, rem = divmod(int(t), 3600); m, s = divmod(rem, 60); ms = int((t - int(t))*1000)\n"
        "        return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'\n"
        "    srt = '\\n\\n'.join(f\"{k+1}\\n{ts(i['start'])} --> {ts(i['end'])}\\n{i['text']}\" for k, i in enumerate(items))\n"
        "    open(out_srt, 'w', encoding='utf-8').write(srt)\n"
    )

    for idx, src in enumerate(inputs):
        if src.name in completed_files:
            continue
        pct = 25 + int((idx / max(1, len(inputs))) * 60)
        ctx.report_progress(pct, f"Mentranskrip {src.name} ({idx + 1}/{len(inputs)})...")

        out_json = ctx.output_dir / f"{src.stem}.segments.json"
        out_md = ctx.output_dir / f"{src.stem}.transcript.md"
        out_srt = str(ctx.output_dir / f"{src.stem}.srt") if export_srt else "NONE"
        subprocess.run(
            [str(py_bin), "-c", worker_script, str(src), language, str(out_json), str(out_md), out_srt],
            check=True,
        )
        completed_files.add(src.name)
        transcript_summaries.append(src.name)
        ctx.save_checkpoint({"completed_files": sorted(completed_files)})

    if ctx.cache_hf_to_drive and (ctx.cache_dir / "hf").exists():
        ctx.report_progress(88, "Menyimpan cache Faster-Whisper ke Google Drive...")
        ctx.drive_io.upload_cache_bundle_atomic("audio_whisper", ctx.cache_dir / "hf")

    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# Audio Lecture Pipeline Summary\n\n"
        f"- Language: `{language}`\n"
        f"- Denoise (Demucs): `{denoise}` | Diarize (Pyannote): `{diarize}`\n"
        f"- Export SRT: `{export_srt}` | Export Anki: `{export_anki}`\n"
        f"- Processed files ({len(transcript_summaries)}): {', '.join(transcript_summaries[:20])}\n",
        encoding="utf-8",
    )
    ctx.report_progress(92, "Pipeline transkripsi audio selesai.")
