"""Isolated Phase 1 audio transcription worker for video_multimodal_intel (/tmp/venv_audio)."""

from __future__ import annotations

import gc
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List


def emit(obj: Dict[str, Any]) -> None:
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


try:
    from uv_env import is_cuda_shared_lib_error
except Exception:

    def is_cuda_shared_lib_error(exc: BaseException | str) -> bool:
        msg = str(exc).lower()
        if any(f in msg for f in ("out of memory", "oom", "device-side assert", "illegal memory access")):
            return False
        return any(
            m in msg
            for m in (
                "libcublas",
                "libcudnn",
                "cannot open shared object",
                "cublas_status_not_initialized",
                "cudnn_status",
            )
        )


def load_wav_16k_float32(path: str) -> Any:
    """Decode 16kHz mono PCM16 WAV via stdlib wave + numpy, bypassing PyAV version incompatibilities."""
    try:
        with wave.open(path, "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                import numpy as np

                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        pass
    return path


def srt_ts(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_pyannote_pipeline(hf_token: str, pipeline_cls: Any = None) -> Any:
    """Load pyannote/speaker-diarization-3.1 across pyannote.audio v4.x (token=) and v3.x (use_auth_token=)."""
    if pipeline_cls is None:
        from pyannote.audio import Pipeline as pipeline_cls
    try:
        return pipeline_cls.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    except TypeError as exc:
        msg = str(exc).lower()
        if "token" in msg or "unexpected keyword" in msg or not msg:
            return pipeline_cls.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        raise


def load_diarization_input(path: str) -> Any:
    """Preload mono float32 waveform [1, N] via soundfile (or stdlib wave) to bypass torchcodec issues."""
    try:
        import numpy as np
        import soundfile as sf
        import torch

        data, sr = sf.read(path, dtype="float32")
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        data = np.ascontiguousarray(data, dtype=np.float32)
        return {"waveform": torch.from_numpy(data).unsqueeze(0), "sample_rate": int(sr)}
    except Exception:
        pass
    try:
        import numpy as np
        import torch

        arr = load_wav_16k_float32(path)
        if isinstance(arr, np.ndarray):
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            return {"waveform": torch.from_numpy(arr).unsqueeze(0), "sample_rate": 16000}
    except Exception:
        pass
    return path


def extract_diarization_turns(diar: Any) -> List[Dict[str, Any]]:
    """Extract speaker turns from pyannote v4.x DiarizeOutput or v3.x Annotation."""
    ann = getattr(diar, "speaker_diarization", diar)
    return [
        {"start": round(float(t.start), 2), "end": round(float(t.end), 2), "speaker": str(spk)}
        for t, _, spk in ann.itertracks(yield_label=True)
    ]


def merge_speakers_into_segments(
    segments: List[Dict[str, Any]], turns: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Assign each transcript segment the speaker with largest total temporal overlap."""
    merged: List[Dict[str, Any]] = []
    for seg in segments:
        item = dict(seg)
        seg_start = float(item.get("start", 0.0))
        seg_end = float(item.get("end", seg_start))
        overlap_by_speaker: Dict[str, float] = {}
        for tr in turns:
            spk = tr.get("speaker")
            if not spk:
                continue
            ov = max(0.0, min(seg_end, float(tr["end"])) - max(seg_start, float(tr["start"])))
            if ov > 0.0:
                spk_key = str(spk)
                overlap_by_speaker[spk_key] = overlap_by_speaker.get(spk_key, 0.0) + ov
        if overlap_by_speaker:
            item["speaker"] = max(overlap_by_speaker.items(), key=lambda kv: kv[1])[0]
        merged.append(item)
    return merged


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    src_wav = cfg["wav_path"]
    language = cfg["language"]
    diarize = bool(cfg["diarize"])
    export_anki = bool(cfg["export_anki"])
    hf_token = os.environ.get("HF_TOKEN") or cfg.get("hf_token") or ""
    out_json = Path(cfg["out_json"])
    out_md = Path(cfg["out_md"])
    out_srt = Path(cfg["out_srt"])
    out_apkg = Path(cfg["out_apkg"]) if cfg.get("out_apkg") else None

    import torch
    from faster_whisper import WhisperModel

    has_cuda = torch.cuda.is_available()
    lang_arg = None if language == "auto" else language
    audio_input = load_wav_16k_float32(src_wav)

    def _transcribe_with(device_name: str, ctype: str) -> List[Dict[str, Any]]:
        emit(
            {
                "progress_pct": 18,
                "message": f"Fase 1: Memuat Faster-Whisper large-v3-turbo (device={device_name}, {ctype})...",
            }
        )
        mdl = WhisperModel("large-v3-turbo", device=device_name, compute_type=ctype)
        segs_iter, _info = mdl.transcribe(audio_input, language=lang_arg, vad_filter=True)
        out: List[Dict[str, Any]] = []
        for idx, s in enumerate(segs_iter, start=1):
            out.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()})
            if idx % 25 == 0:
                emit({"progress_pct": 25, "message": f"Fase 1: Mentranskrip segmen #{idx} ({int(s.end)}s)..."})
        return out

    try:
        items = _transcribe_with("cuda" if has_cuda else "cpu", "float16" if has_cuda else "int8")
    except (RuntimeError, OSError) as exc:
        if has_cuda and is_cuda_shared_lib_error(exc):
            emit(
                {
                    "progress_pct": 19,
                    "message": f"Fase 1: Fallback ASR ke CPU int8 karena CUDA shared lib ({str(exc)[:120]})...",
                    "level": "warn",
                }
            )
            items = _transcribe_with("cpu", "int8")
        else:
            raise

    if diarize and hf_token:
        emit({"progress_pct": 31, "message": "Fase 1: Menjalankan Pyannote speaker diarization..."})
        if has_cuda:
            gc.collect()
            torch.cuda.empty_cache()
        pipe = load_pyannote_pipeline(hf_token)
        if has_cuda:
            pipe.to(torch.device("cuda"))
        diar = pipe(load_diarization_input(src_wav))
        turns = extract_diarization_turns(diar)
        items = merge_speakers_into_segments(items, turns)

    out_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(
        "\n".join(
            f"[{i['start']}s]{' [' + i['speaker'] + ']' if i.get('speaker') else ''} {i['text']}"
            for i in items
        ),
        encoding="utf-8",
    )
    out_srt.write_text(
        "\n\n".join(
            f"{k + 1}\n{srt_ts(i['start'])} --> {srt_ts(i['end'])}\n{'[' + i['speaker'] + '] ' if i.get('speaker') else ''}{i['text']}"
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


if __name__ == "__main__":
    main(sys.argv[1])
