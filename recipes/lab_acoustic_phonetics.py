"""Wave 2 Recipe (Zone 3 — Meja B): 'Ilm al-Ashwat Arabic Acoustic Phonetics (Parselmouth/Praat, Librosa, Wav2Vec2-XLSR-Arabic)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv, run_worker_subprocess

RECIPE_META = {
    "name": "lab_acoustic_phonetics",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".webm")


def _tg_escape(text: str) -> str:
    return (text or "").replace('"', '""')


def format_textgrid(
    duration_sec: float,
    interval_tiers: Dict[str, List[Tuple[float, float, str]]],
    point_tiers: Optional[Dict[str, List[Tuple[float, str]]]] = None,
) -> str:
    """Serialize Praat ooTextFile TextGrid with IntervalTiers and optional TextTiers."""
    dur = max(0.001, float(duration_sec))
    p_tiers = point_tiers or {}
    total_tiers = len(interval_tiers) + len(p_tiers)

    lines: List[str] = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0.000000",
        f"xmax = {dur:.6f}",
        "tiers? <exists>",
        f"size = {total_tiers}",
        "item []:",
    ]

    tier_idx = 1
    for tname, raw_intervals in interval_tiers.items():
        # Ensure sorted, clamped, gap-filled coverage of [0, dur]
        cleaned: List[Tuple[float, float, str]] = []
        cursor = 0.0
        for s, e, lbl in sorted(raw_intervals, key=lambda x: x[0]):
            s_c = max(cursor, min(dur, float(s)))
            e_c = max(s_c, min(dur, float(e)))
            if s_c > cursor + 1e-4:
                cleaned.append((cursor, s_c, ""))
            if e_c > s_c + 1e-4:
                cleaned.append((s_c, e_c, lbl))
                cursor = e_c
        if cursor < dur - 1e-4 or not cleaned:
            cleaned.append((cursor, dur, ""))

        lines.extend(
            [
                f"    item [{tier_idx}]:",
                '        class = "IntervalTier"',
                f'        name = "{_tg_escape(tname)}"',
                "        xmin = 0.000000",
                f"        xmax = {dur:.6f}",
                f"        intervals: size = {len(cleaned)}",
            ]
        )
        for i, (s, e, lbl) in enumerate(cleaned, start=1):
            lines.extend(
                [
                    f"        intervals [{i}]:",
                    f"            xmin = {s:.6f}",
                    f"            xmax = {e:.6f}",
                    f'            text = "{_tg_escape(lbl)}"',
                ]
            )
        tier_idx += 1

    for tname, raw_points in p_tiers.items():
        pts = [(max(0.0, min(dur, float(t))), lbl) for t, lbl in sorted(raw_points, key=lambda x: x[0])]
        lines.extend(
            [
                f"    item [{tier_idx}]:",
                '        class = "TextTier"',
                f'        name = "{_tg_escape(tname)}"',
                "        xmin = 0.000000",
                f"        xmax = {dur:.6f}",
                f"        points: size = {len(pts)}",
            ]
        )
        for i, (t, lbl) in enumerate(pts, start=1):
            lines.extend(
                [
                    f"        points [{i}]:",
                    f"            number = {t:.6f}",
                    f'            mark = "{_tg_escape(lbl)}"',
                ]
            )
        tier_idx += 1

    return "\n".join(lines) + "\n"


_WORKER_SCRIPT = r'''
import csv
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])
sys.path.insert(0, cfg["recipes_dir"])

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import reporting
from lab_acoustic_phonetics import format_textgrid

output_dir = Path(cfg["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)

f0_min = float(cfg.get("f0_min", 75.0))
f0_max = float(cfg.get("f0_max", 500.0))
max_formant_hz = float(cfg.get("max_formant_hz", 5500.0))
measure_vot = bool(cfg.get("measure_vot", True))
export_textgrid = bool(cfg.get("export_textgrid", True))
align_arabic = bool(cfg.get("align_arabic", True))
asr_model = str(cfg.get("asr_model") or "jonatasgrosman/wav2vec2-large-xlsr-53-arabic").strip()
phoneme_align = bool(cfg.get("phoneme_align", False))
phoneme_model = str(cfg.get("phoneme_model") or "MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr").strip()

asr_pipe = None
phoneme_pipe = None
if align_arabic or phoneme_align:
    try:
        import torch
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        if align_arabic:
            try:
                asr_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=asr_model,
                    device=device,
                    chunk_length_s=30,
                )
            except Exception:
                asr_pipe = None
        if phoneme_align:
            try:
                phoneme_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=phoneme_model,
                    device=device,
                    chunk_length_s=30,
                )
            except Exception:
                phoneme_pipe = None
    except Exception:
        asr_pipe = None
        phoneme_pipe = None

rows = []
primary_plot_data = None

for item in cfg["wav_items"]:
    orig_name = item["orig_name"]
    wav_path = Path(item["wav_path"])
    snd = parselmouth.Sound(str(wav_path))
    dur = float(snd.get_total_duration())
    y, sr = librosa.load(str(wav_path), sr=16000, mono=True)

    pitch = snd.to_pitch(pitch_floor=f0_min, pitch_ceiling=f0_max)
    f0_vals = pitch.selected_array["frequency"]
    f0_voiced = f0_vals[f0_vals > 0]
    f0_mean = float(np.mean(f0_voiced)) if len(f0_voiced) else 0.0
    f0_median = float(np.median(f0_voiced)) if len(f0_voiced) else 0.0

    formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=max_formant_hz)
    times = np.linspace(0.02, max(0.03, dur - 0.02), num=min(400, max(20, int(dur * 25))))
    f1_list, f2_list, f3_list = [], [], []
    f_times = []
    for t in times:
        if pitch.get_value_at_time(float(t)) > 0:
            v1 = formant.get_value_at_time(1, float(t))
            v2 = formant.get_value_at_time(2, float(t))
            v3 = formant.get_value_at_time(3, float(t))
            if not np.isnan(v1) and not np.isnan(v2):
                f1_list.append(float(v1))
                f2_list.append(float(v2))
                f3_list.append(float(v3) if not np.isnan(v3) else 0.0)
                f_times.append(float(t))

    intensity = snd.to_intensity()
    int_mean = float(intensity.get_average())

    # Voiced / vowel nucleus durations (ms) for harakah vs madd duration stats
    voiced_intervals = librosa.effects.split(y, top_db=28)
    nuc_durs_ms = [round(((e - s) / sr) * 1000.0, 1) for s, e in voiced_intervals if (e - s) > 0]
    mean_nuc_ms = float(np.mean(nuc_durs_ms)) if nuc_durs_ms else 0.0
    max_nuc_ms = float(np.max(nuc_durs_ms)) if nuc_durs_ms else 0.0

    # VOT burst-to-voicing estimation (ms)
    vot_points = []
    vot_ms_list = []
    if measure_vot:
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
        for ot in onsets[:40]:
            # Look forward up to 120ms for pitch voicing onset
            for step_ms in range(5, 125, 5):
                probe_t = float(ot) + (step_ms / 1000.0)
                if probe_t >= dur:
                    break
                if pitch.get_value_at_time(probe_t) > 0:
                    vot_ms_list.append(float(step_ms))
                    vot_points.append((float(ot), f"VOT={step_ms}ms"))
                    break

    aligned_intervals = [(float(s) / sr, float(e) / sr, f"seg_{i+1}") for i, (s, e) in enumerate(voiced_intervals)]
    transcript = ""
    if asr_pipe is not None:
        try:
            asr_out = asr_pipe(str(wav_path), return_timestamps="word")
            transcript = str(asr_out.get("text") or "").strip()
            chunks = asr_out.get("chunks") or []
            word_ints = []
            for ch in chunks:
                ts = ch.get("timestamp")
                if ts and ts[0] is not None and ts[1] is not None:
                    word_ints.append((float(ts[0]), float(ts[1]), str(ch.get("text") or "").strip()))
            if word_ints:
                aligned_intervals = word_ints
        except Exception:
            pass

    phoneme_intervals = []
    phoneme_transcript = ""
    if phoneme_pipe is not None:
        try:
            try:
                ph_out = phoneme_pipe(str(wav_path), return_timestamps="word")
            except Exception:
                ph_out = phoneme_pipe(str(wav_path), return_timestamps="char")
            phoneme_transcript = str(ph_out.get("text") or "").strip()
            for ch in (ph_out.get("chunks") or []):
                ts = ch.get("timestamp")
                lbl = str(ch.get("text") or "").strip()
                if ts and ts[0] is not None and ts[1] is not None and lbl:
                    phoneme_intervals.append((float(ts[0]), float(ts[1]), lbl))
        except Exception:
            pass

    if export_textgrid:
        tg_tiers = {"segments": aligned_intervals}
        if phoneme_intervals:
            tg_tiers["phonemes"] = phoneme_intervals
        tg_text = format_textgrid(
            duration_sec=dur,
            interval_tiers=tg_tiers,
            point_tiers={"vot_bursts": vot_points} if vot_points else None,
        )
        (output_dir / f"{Path(orig_name).stem}.TextGrid").write_text(tg_text, encoding="utf-8")

    row = {
        "file": orig_name,
        "duration_sec": round(dur, 3),
        "f0_mean_hz": round(f0_mean, 2),
        "f0_median_hz": round(f0_median, 2),
        "f1_mean_hz": round(float(np.mean(f1_list)), 1) if f1_list else 0.0,
        "f2_mean_hz": round(float(np.mean(f2_list)), 1) if f2_list else 0.0,
        "f3_mean_hz": round(float(np.mean(f3_list)), 1) if f3_list else 0.0,
        "intensity_db": round(int_mean, 2),
        "mean_nucleus_ms": round(mean_nuc_ms, 1),
        "max_nucleus_ms": round(max_nuc_ms, 1),
        "vot_count": len(vot_ms_list),
        "vot_mean_ms": round(float(np.mean(vot_ms_list)), 1) if vot_ms_list else 0.0,
        "transcript_preview": transcript[:160],
        "phoneme_count": len(phoneme_intervals),
        "phoneme_preview": phoneme_transcript[:160],
    }
    rows.append(row)

    if primary_plot_data is None:
        primary_plot_data = (orig_name, y, sr, dur, f_times, f1_list, f2_list, f3_list, nuc_durs_ms)

csv_path = output_dir / "measurements.csv"
fieldnames = list(rows[0].keys()) if rows else ["file", "duration_sec"]
with csv_path.open("w", encoding="utf-8", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

chart_path = None
if primary_plot_data is not None:
    orig_name, y, sr, dur, f_times, f1_list, f2_list, f3_list, nuc_durs_ms = primary_plot_data
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.0))
    t_axis = np.linspace(0, dur, num=len(y))
    axes[0].plot(t_axis, y, linewidth=0.6, color="#1d4ed8")
    axes[0].set_title(reporting.shape_arabic_text(f"Waveform — {orig_name}"))
    axes[0].set_ylabel("Amplitude")

    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=128)), ref=np.max)
    axes[1].imshow(D, aspect="auto", origin="lower", extent=[0, dur, 0, sr / 2], cmap="magma")
    if f_times:
        axes[1].plot(f_times, f1_list, "c.", markersize=2.5, label="F1")
        axes[1].plot(f_times, f2_list, "y.", markersize=2.5, label="F2")
        axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_ylim(0, min(5500, sr / 2))
    axes[1].set_title("Spectrogram + Formant Tracks (F1/F2)")
    axes[1].set_ylabel("Hz")

    if f1_list and f2_list:
        axes[2].scatter(f2_list, f1_list, s=12, alpha=0.65, color="#0d9488")
        axes[2].invert_xaxis()
        axes[2].invert_yaxis()
        axes[2].set_xlabel("F2 (Hz — inverted IPA convention)")
        axes[2].set_ylabel("F1 (Hz)")
        axes[2].set_title("Arabic Vowel Space (F1 vs F2)")
    else:
        axes[2].hist(nuc_durs_ms or [0], bins=15, color="#0d9488")
        axes[2].set_title("Nucleus Duration Distribution (ms)")

    fig.tight_layout()
    chart_path = reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")

highlights = [
    f"Analyzed {len(rows)} audio file(s) with Parselmouth (Praat) + Librosa"
    + (" + Wav2Vec2-XLSR-Arabic." if asr_pipe else "."),
]
if rows:
    r0 = rows[0]
    highlights.append(
        f"Primary `{r0['file']}` ({r0['duration_sec']}s): F0={r0['f0_mean_hz']} Hz, "
        f"F1={r0['f1_mean_hz']} Hz, F2={r0['f2_mean_hz']} Hz, mean VOT={r0['vot_mean_ms']} ms, "
        f"max nucleus={r0['max_nucleus_ms']} ms."
    )

reporting.render_report_pdf(
    output_dir,
    title="Meja B — Arabic Acoustic Phonetics Report",
    sections=[
        ("Key Findings", "\n".join(highlights)),
        (
            "Per-File Measurements",
            "\n".join(
                f"- {r['file']}: dur={r['duration_sec']}s, F0={r['f0_mean_hz']}Hz, F1/F2={r['f1_mean_hz']}/{r['f2_mean_hz']}Hz, VOT={r['vot_mean_ms']}ms"
                for r in rows[:20]
            ),
        ),
    ],
    image_paths=[chart_path] if chart_path else [],
    rtl=False,
)

Path(cfg["result_json"]).write_text(json.dumps({"rows": rows, "highlights": highlights}, ensure_ascii=False), encoding="utf-8")
'''


def run(ctx: Any) -> None:
    audio_files = sorted(
        p for p in ctx.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not audio_files:
        raise FileNotFoundError("Tidak ada file audio/video (.wav/.mp3/.m4a/.flac/.mp4) ditemukan pada drive_input.")

    measure_vot = bool(ctx.params.get("measure_vot", True))
    export_textgrid = bool(ctx.params.get("export_textgrid", True))
    align_arabic = bool(ctx.params.get("align_arabic", True))
    asr_model = str(ctx.params.get("asr_model") or "jonatasgrosman/wav2vec2-large-xlsr-53-arabic").strip()
    phoneme_align = bool(ctx.params.get("phoneme_align", False))
    phoneme_model = str(ctx.params.get("phoneme_model") or "MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr").strip()
    f0_min = float(ctx.params.get("f0_min", 75))
    f0_max = float(ctx.params.get("f0_max", 500))
    max_formant_hz = float(ctx.params.get("max_formant_hz", 5500))

    if ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    if ctx.cache_hf_to_drive and ctx.drive_io and (align_arabic or phoneme_align):
        ctx.report_progress(10, "Menyinkronkan cache ASR/Phoneme Meja B dari Drive...")
        ctx.drive_io.sync_cache_bundle("lab_meja_b_hf", ctx.cache_dir / "hf")

    ctx.report_progress(20, "Menyiapkan environment uv untuk Meja B (Parselmouth/Librosa)...")
    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_acoustic_phonetics.txt")
    pkgs = [
        "praat-parselmouth",
        "librosa",
        "soundfile",
        "scipy",
        "numpy",
        "matplotlib",
        "arabic-reshaper",
        "python-bidi",
    ]
    if align_arabic or phoneme_align:
        pkgs.append("transformers")

    py_bin = ensure_recipe_venv(
        "lab_acoustic_phonetics",
        packages=pkgs,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    completed = set(ctx.checkpoint.get("completed_files") or [])
    wav_items: List[Dict[str, str]] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wav_dir = tdir / "wavs"
        wav_dir.mkdir()

        for idx, src in enumerate(audio_files):
            if src.name in completed:
                continue
            pct = 25 + int((idx / max(1, len(audio_files))) * 25)
            ctx.report_progress(pct, f"Menormalkan audio 16kHz mono: {src.name}...")
            dst_wav = wav_dir / f"{idx:03d}_{src.stem}.wav"
            if src.suffix.lower() == ".wav":
                dst_wav.write_bytes(src.read_bytes())
            else:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst_wav)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            wav_items.append({"orig_name": src.name, "wav_path": str(dst_wav)})

        result_json = tdir / "result.json"
        worker_py = tdir / "meja_b_worker.py"
        cfg_json = tdir / "cfg.json"
        worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
                    "recipes_dir": str(Path(__file__).resolve().parent),
                    "output_dir": str(ctx.output_dir),
                    "wav_items": wav_items,
                    "measure_vot": measure_vot,
                    "export_textgrid": export_textgrid,
                    "align_arabic": align_arabic,
                    "asr_model": asr_model,
                    "phoneme_align": phoneme_align,
                    "phoneme_model": phoneme_model,
                    "f0_min": f0_min,
                    "f0_max": f0_max,
                    "max_formant_hz": max_formant_hz,
                    "result_json": str(result_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        ctx.report_progress(60, "Menjalankan ekstraksi F0, Formant F1/F2/F3, VOT, dan TextGrid...")
        run_worker_subprocess(
            [str(py_bin), str(worker_py), str(cfg_json)],
            label="lab_acoustic_phonetics worker",
            stderr_tail_lines=40,
        )
        # Checkpoint completed_files ONLY after acoustic extraction succeeds!
        for item in wav_items:
            completed.add(item["orig_name"])
        ctx.save_checkpoint({"completed_files": sorted(completed)})
        res_data = json.loads(result_json.read_text(encoding="utf-8")) if result_json.exists() else {}

    if ctx.cache_hf_to_drive and ctx.drive_io and (align_arabic or phoneme_align) and (ctx.cache_dir / "hf").exists():
        ctx.drive_io.upload_cache_bundle_atomic("lab_meja_b_hf", ctx.cache_dir / "hf")

    write_summary_markdown(
        ctx.output_dir,
        title="Meja B — Arabic Acoustic Phonetics ('Ilm al-Ashwat)",
        metadata={
            "audio_files": len(audio_files),
            "measure_vot": measure_vot,
            "export_textgrid": export_textgrid,
            "align_arabic": align_arabic,
            "asr_model": asr_model if align_arabic else "disabled",
            "phoneme_align": phoneme_align,
            "phoneme_model": phoneme_model if phoneme_align else "disabled",
            "f0_range_hz": f"{f0_min}-{f0_max}",
            "max_formant_hz": max_formant_hz,
        },
        highlights=list(res_data.get("highlights") or ["Analisis fonetik akustik selesai."]),
    )
    ctx.report_progress(92, "Meja B selesai.")
