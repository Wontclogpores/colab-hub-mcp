"""Isolated Cohere Transcribe 2.0 ASR worker for audio_lecture_pipeline.

Runs inside a dedicated uv virtualenv (`audio_cohere_asr`, Python 3.11+,
`transformers[torch,audio]>=5.27.0`) completely isolated from Pyannote diarization.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import wave
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
SAMPLE_RATE = 16000
MIN_TRANSFORMERS_VERSION = (5, 27, 0)

SUPPORTED_LANGUAGES = (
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
NO_SPACE_LANGUAGES = {"zh", "ja"}

# Anti-OOM macro-windowing & official model-card VAD constants
MIN_VAD_SEGMENT_SEC = 4.0
VAD_FRAME_SEC = 0.03
VAD_HOP_SEC = 0.01
VAD_MIN_SILENCE_SEC = 0.40
VAD_SPEECH_PAD_SEC = 0.25

MIN_MACRO_WINDOW_SEC = 300.0     # 5 minutes
TARGET_MACRO_WINDOW_SEC = 360.0  # 6 minutes
MAX_MACRO_WINDOW_SEC = 480.0     # 8 minutes
MIN_TAIL_WINDOW_SEC = 15.0
OOM_RETRY_CAPS_SEC = (180.0, 60.0, 35.0)  # 3 min -> 60s -> 35s

# Word-to-segment grouping thresholds
PAUSE_SPLIT_SEC = 0.8
SOFT_SEGMENT_SEC = 15.0
HARD_SEGMENT_SEC = 20.0
SENTENCE_END_CHARS = (".", "!", "?", "؟", "؛", "。", "！", "？", "…")
CLAUSE_BREAK_CHARS = (",", "،", ":")

# Arabic foreign-script sanitation regexes (preserve digits, punctuation, standalone Latin terms)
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


def parse_semver_prefix(ver: str) -> Tuple[int, int, int]:
    parts = [int(p) for p in re.findall(r"\d+", str(ver or ""))[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def check_cohere_runtime(transformers_mod: Any, torchaudio_mod: Any) -> None:
    ver_str = str(getattr(transformers_mod, "__version__", "0.0.0"))
    if parse_semver_prefix(ver_str) < MIN_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"transformers>={'.'.join(map(str, MIN_TRANSFORMERS_VERSION))} wajib untuk {MODEL_ID} "
            f"(terpasang: {ver_str})."
        )
    ta_func = getattr(torchaudio_mod, "functional", None)
    if ta_func is None or not hasattr(ta_func, "forced_align"):
        raise RuntimeError(
            "torchaudio.functional.forced_align tidak tersedia; diperlukan oleh "
            "CohereAsrV2Processor.align_word_timestamps()."
        )


def select_torch_dtype(torch_mod: Any) -> Tuple[Any, Optional[str]]:
    """Select BF16 on Ampere/Ada/Hopper (L4/G4/A100), FP16 on Turing (T4 sm_75), FP32 on CPU."""
    if torch_mod.cuda.is_available():
        dtype = (
            torch_mod.bfloat16
            if torch_mod.cuda.is_bf16_supported()
            else torch_mod.float16
        )
        return dtype, "auto"
    return torch_mod.float32, None


def is_cuda_oom_error(exc: BaseException, torch_mod: Any = None) -> bool:
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda oom" in msg
        or "cublas_status_alloc_failed" in msg
        or "cuda error: out of memory" in msg
    )


def load_audio_16k_mono(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load audio as contiguous 1D float32 numpy waveform at 16 kHz mono without torchcodec."""
    p = str(path)
    arr: Optional[np.ndarray] = None
    sr = target_sr

    try:
        import soundfile as sf

        data, file_sr = sf.read(p, dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        sr = int(file_sr)
    except Exception:
        arr = None

    if arr is None:
        with wave.open(p, "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = int(wf.getframerate())
            if sw != 2:
                raise RuntimeError(f"Format WAV PCM non-16-bit (sampwidth={sw}) tanpa soundfile.")
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
            arr = pcm

    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    if sr != target_sr and arr.size > 0:
        try:
            import soxr

            arr = np.ascontiguousarray(soxr.resample(arr, sr, target_sr), dtype=np.float32)
        except Exception:
            try:
                import torch
                import torchaudio

                t = torch.from_numpy(arr).unsqueeze(0)
                t = torchaudio.functional.resample(t, sr, target_sr)
                arr = np.ascontiguousarray(t.squeeze(0).numpy(), dtype=np.float32)
            except Exception:
                new_len = max(1, int(round(arr.size * (target_sr / float(sr)))))
                x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
                arr = np.ascontiguousarray(np.interp(x_new, x_old, arr), dtype=np.float32)

    return arr


def _compute_frame_rms(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    frame_sec: float = VAD_FRAME_SEC,
    hop_sec: float = VAD_HOP_SEC,
) -> Tuple[np.ndarray, int]:
    hop = max(1, int(round(hop_sec * sr)))
    frame = max(hop, int(round(frame_sec * sr)))
    n = waveform.size
    if n == 0:
        return np.zeros(0, dtype=np.float32), hop
    if n < frame:
        rms_val = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
        return np.array([rms_val], dtype=np.float32), hop

    n_frames = 1 + (n - frame) // hop
    # Fast vectorized energy via cumulative sum of squares
    sq = np.empty(n + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(waveform.astype(np.float64) ** 2, out=sq[1:])
    starts = np.arange(n_frames, dtype=np.int64) * hop
    ends = starts + frame
    mean_sq = np.maximum(0.0, (sq[ends] - sq[starts]) / float(frame))
    return np.sqrt(mean_sq).astype(np.float32), hop


def detect_vad_speech_segments(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_silence_sec: float = VAD_MIN_SILENCE_SEC,
    speech_pad_sec: float = VAD_SPEECH_PAD_SEC,
) -> List[Tuple[float, float]]:
    """Detect speech regions using adaptive RMS energy VAD."""
    total_sec = waveform.size / float(sr)
    if total_sec <= 0.0:
        return []
    rms, hop = _compute_frame_rms(waveform, sr=sr)
    if rms.size == 0:
        return [(0.0, total_sec)]

    noise_floor = float(np.percentile(rms, 15))
    peak_rms = float(np.percentile(rms, 98))
    if peak_rms <= 1e-5:
        return []

    threshold = max(1e-4, noise_floor + 0.15 * max(0.0, peak_rms - noise_floor))
    threshold = min(threshold, max(5e-4, 0.35 * peak_rms))

    active = rms >= threshold
    hop_sec = hop / float(sr)

    raw_segs: List[Tuple[float, float]] = []
    in_seg = False
    seg_start = 0.0
    for idx, is_speech in enumerate(active):
        t = idx * hop_sec
        if is_speech and not in_seg:
            seg_start = t
            in_seg = True
        elif not is_speech and in_seg:
            raw_segs.append((seg_start, min(total_sec, t + VAD_FRAME_SEC)))
            in_seg = False
    if in_seg:
        raw_segs.append((seg_start, total_sec))

    if not raw_segs:
        return []

    # Close short internal pauses and apply padding
    merged: List[Tuple[float, float]] = []
    for s, e in raw_segs:
        ps = max(0.0, s - speech_pad_sec)
        pe = min(total_sec, e + speech_pad_sec)
        if merged and (ps - merged[-1][1]) < min_silence_sec:
            merged[-1] = (merged[-1][0], max(merged[-1][1], pe))
        else:
            merged.append((ps, pe))
    return merged


def merge_short_vad_segments(
    segments: Sequence[Tuple[float, float]],
    min_duration_sec: float = MIN_VAD_SEGMENT_SEC,
) -> List[Tuple[float, float]]:
    """Enforce Cohere model-card rule: merge any VAD segment shorter than 4 seconds with its nearest neighbor."""
    segs = [(float(s), float(e)) for s, e in segments if float(e) > float(s)]
    if len(segs) <= 1:
        return segs

    while len(segs) > 1:
        short_idx = next(
            (i for i, (s, e) in enumerate(segs) if (e - s) < min_duration_sec),
            None,
        )
        if short_idx is None:
            break
        cur_s, cur_e = segs[short_idx]
        if short_idx == 0:
            nxt_s, nxt_e = segs[1]
            segs[0:2] = [(cur_s, max(cur_e, nxt_e))]
        elif short_idx == len(segs) - 1:
            prv_s, prv_e = segs[-2]
            segs[-2:] = [(prv_s, max(prv_e, cur_e))]
        else:
            gap_prev = max(0.0, cur_s - segs[short_idx - 1][1])
            gap_next = max(0.0, segs[short_idx + 1][0] - cur_e)
            if gap_prev <= gap_next:
                prv_s, prv_e = segs[short_idx - 1]
                segs[short_idx - 1 : short_idx + 1] = [(prv_s, max(prv_e, cur_e))]
            else:
                nxt_s, nxt_e = segs[short_idx + 1]
                segs[short_idx : short_idx + 2] = [(cur_s, max(cur_e, nxt_e))]
    return segs


def find_quietest_split_sample(
    waveform: np.ndarray,
    search_start_sec: float,
    search_end_sec: float,
    sr: int = SAMPLE_RATE,
) -> int:
    """Locate the lowest-RMS-energy sample within [search_start_sec, search_end_sec]."""
    n = waveform.size
    lo = max(0, min(n, int(round(search_start_sec * sr))))
    hi = max(lo + 1, min(n, int(round(search_end_sec * sr))))
    if hi <= lo:
        return min(n, lo)
    sub = waveform[lo:hi]
    rms, hop = _compute_frame_rms(sub, sr=sr, frame_sec=0.10, hop_sec=0.05)
    if rms.size == 0:
        return (lo + hi) // 2
    best_frame = int(np.argmin(rms))
    return min(n, lo + best_frame * hop + int(round(0.05 * sr)))


def plan_macro_windows(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_window_sec: float = MIN_MACRO_WINDOW_SEC,
    target_window_sec: float = TARGET_MACRO_WINDOW_SEC,
    max_window_sec: float = MAX_MACRO_WINDOW_SEC,
) -> List[Tuple[int, int]]:
    """Split long audio into 5-8 minute macro-windows along VAD silence boundaries (4s merge rule)."""
    total_samples = int(waveform.size)
    if total_samples <= 0:
        return []
    total_sec = total_samples / float(sr)
    if total_sec <= max_window_sec:
        return [(0, total_samples)]

    raw_vad = detect_vad_speech_segments(waveform, sr=sr)
    vad_segs = merge_short_vad_segments(raw_vad, min_duration_sec=MIN_VAD_SEGMENT_SEC)

    # Quiet boundary cut candidates: midpoints of silence gaps between >=4s merged VAD segments
    silence_cuts: List[float] = []
    for idx in range(len(vad_segs) - 1):
        gap_start = vad_segs[idx][1]
        gap_end = vad_segs[idx + 1][0]
        if gap_end > gap_start:
            silence_cuts.append((gap_start + gap_end) / 2.0)

    windows: List[Tuple[int, int]] = []
    cur_start_sample = 0
    while cur_start_sample < total_samples:
        cur_start_sec = cur_start_sample / float(sr)
        remaining_sec = total_sec - cur_start_sec
        if remaining_sec <= max_window_sec:
            windows.append((cur_start_sample, total_samples))
            break

        lo_sec = cur_start_sec + min_window_sec
        hi_sec = min(total_sec - MIN_VAD_SEGMENT_SEC, cur_start_sec + max_window_sec)
        target_sec = cur_start_sec + target_window_sec

        candidates = [c for c in silence_cuts if lo_sec <= c <= hi_sec]
        if candidates:
            chosen_sec = min(candidates, key=lambda c: abs(c - target_sec))
            cut_sample = int(round(chosen_sec * sr))
        else:
            cut_sample = find_quietest_split_sample(waveform, lo_sec, hi_sec, sr=sr)

        cut_sample = max(cur_start_sample + int(round(MIN_VAD_SEGMENT_SEC * sr)), min(total_samples, cut_sample))
        if total_samples - cut_sample < int(round(MIN_VAD_SEGMENT_SEC * sr)):
            windows.append((cur_start_sample, total_samples))
            break
        windows.append((cur_start_sample, cut_sample))
        cur_start_sample = cut_sample

    # Tail protection: never leave a tiny final window (< 15s, especially < 4s)
    if len(windows) >= 2:
        last_s, last_e = windows[-1]
        prev_s, prev_e = windows[-2]
        last_dur = (last_e - last_s) / float(sr)
        if last_dur < MIN_TAIL_WINDOW_SEC:
            combined_dur = (last_e - prev_s) / float(sr)
            if combined_dur <= max_window_sec + 30.0:
                windows[-2:] = [(prev_s, last_e)]
            else:
                mid_sec = (prev_s + last_e) / (2.0 * sr)
                rebalanced = find_quietest_split_sample(
                    waveform,
                    max((prev_s / float(sr)) + 60.0, mid_sec - 30.0),
                    min((last_e / float(sr)) - 60.0, mid_sec + 30.0),
                    sr=sr,
                )
                windows[-2:] = [(prev_s, rebalanced), (rebalanced, last_e)]

    return windows


def _split_window_for_oom(
    waveform: np.ndarray,
    start_sample: int,
    end_sample: int,
    cap_sec: float,
    sr: int = SAMPLE_RATE,
) -> List[Tuple[int, int]]:
    dur_sec = (end_sample - start_sample) / float(sr)
    if dur_sec <= cap_sec or dur_sec <= (2.0 * MIN_VAD_SEGMENT_SEC):
        return [(start_sample, end_sample)]

    n_parts = max(2, int(math.ceil(dur_sec / cap_sec)))
    sub_windows: List[Tuple[int, int]] = []
    cur = start_sample
    step_sec = dur_sec / float(n_parts)
    for part_idx in range(1, n_parts):
        ideal_sec = (start_sample / float(sr)) + part_idx * step_sec
        margin = min(15.0, step_sec * 0.25)
        lo_sec = max((cur / float(sr)) + MIN_VAD_SEGMENT_SEC, ideal_sec - margin)
        hi_sec = min((end_sample / float(sr)) - MIN_VAD_SEGMENT_SEC, ideal_sec + margin)
        if hi_sec > lo_sec:
            cut = find_quietest_split_sample(waveform, lo_sec, hi_sec, sr=sr)
        else:
            cut = int(round(ideal_sec * sr))
        cut = max(cur + int(round(MIN_VAD_SEGMENT_SEC * sr)), min(end_sample - int(round(MIN_VAD_SEGMENT_SEC * sr)), cut))
        sub_windows.append((cur, cut))
        cur = cut
    sub_windows.append((cur, end_sample))
    return sub_windows


def sanitize_arabic_foreign_script(text: str) -> str:
    """Clean stray non-Arabic script characters (Hebrew/Greek/Cyrillic/CJK/Thai) while keeping digits, punctuation, and Latin terms."""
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
    ar_count = len(_ARABIC_LETTER_RE.findall(text))
    return (ar_count / float(len(letters))) >= 0.30


def sanitize_segments_for_arabic(
    segments: List[dict[str, Any]],
    language: Optional[str],
) -> Tuple[List[dict[str, Any]], int]:
    """Apply Arabic foreign-script sanitation when language=='ar' or auto-detected Arabic text."""
    lang_norm = (language or "").strip().lower()
    if lang_norm and lang_norm != "ar":
        return segments, 0
    cleaned: List[dict[str, Any]] = []
    modified = 0
    for seg in segments:
        item = dict(seg)
        orig = str(item.get("text") or "")
        if lang_norm == "ar" or _is_predominantly_arabic(orig):
            fixed = sanitize_arabic_foreign_script(orig)
            if fixed != orig:
                modified += 1
                item["text"] = fixed
        if item.get("text"):
            cleaned.append(item)
    return cleaned, modified


def _join_tokens(words: Sequence[str], no_space: bool) -> str:
    if no_space:
        return "".join(words).strip()
    out = " ".join(w.strip() for w in words if w.strip())
    # Remove stray space before punctuation
    out = re.sub(r"\s+([.,!?;:،؛؟])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def group_words_to_segments(
    words: Sequence[dict[str, Any]],
    language: Optional[str] = "ar",
    pause_split_sec: float = PAUSE_SPLIT_SEC,
    soft_segment_sec: float = SOFT_SEGMENT_SEC,
    hard_segment_sec: float = HARD_SEGMENT_SEC,
) -> List[dict[str, Any]]:
    """Group 10 ms word timestamps into clean monotonic sentence segments."""
    if not words:
        return []

    no_space = (language or "").strip().lower() in NO_SPACE_LANGUAGES
    segments: List[dict[str, Any]] = []

    cur_words: List[str] = []
    seg_start = 0.0
    prev_end = 0.0

    def _flush() -> None:
        nonlocal cur_words, seg_start, prev_end
        if not cur_words:
            return
        text = _join_tokens(cur_words, no_space=no_space)
        if text:
            s_val = round(seg_start, 2)
            e_val = round(max(seg_start, prev_end), 2)
            if segments and s_val < segments[-1]["start"]:
                s_val = segments[-1]["start"]
                e_val = max(s_val, e_val)
            segments.append({"start": s_val, "end": e_val, "text": text})
        cur_words = []

    for w in words:
        tok = str(w.get("word") or w.get("text") or "").strip()
        if not tok:
            continue
        w_start = max(0.0, float(w.get("start", 0.0)))
        w_end = max(w_start, float(w.get("end", w_start)))

        if cur_words:
            pause = w_start - prev_end
            projected_dur = w_end - seg_start
            if pause > pause_split_sec or projected_dur > hard_segment_sec:
                _flush()

        if not cur_words:
            seg_start = max(w_start, segments[-1]["start"]) if segments else w_start
        cur_words.append(tok)
        prev_end = max(seg_start, w_end)

        cur_dur = prev_end - seg_start
        ends_sentence = tok.endswith(SENTENCE_END_CHARS)
        ends_clause = tok.endswith(CLAUSE_BREAK_CHARS)
        if ends_sentence or (cur_dur >= soft_segment_sec and ends_clause) or cur_dur >= hard_segment_sec:
            _flush()

    _flush()
    return segments


def format_mmss(sec: float) -> str:
    total = max(0, int(sec))
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_srt_ts(t: float) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((t - int(t)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def render_transcript_md(segments: Sequence[dict[str, Any]]) -> str:
    lines: List[str] = []
    for seg in segments:
        ts = format_mmss(float(seg["start"]))
        spk = seg.get("speaker")
        prefix = f"[{ts}] [{spk}] " if spk else f"[{ts}] "
        lines.append(f"{prefix}{seg['text']}")
    return "\n".join(lines)


def render_srt(segments: Sequence[dict[str, Any]]) -> str:
    blocks: List[str] = []
    for idx, seg in enumerate(segments):
        spk = seg.get("speaker")
        text = f"[{spk}] {seg['text']}" if spk else str(seg["text"])
        blocks.append(
            f"{idx + 1}\n{format_srt_ts(float(seg['start']))} --> {format_srt_ts(float(seg['end']))}\n{text}"
        )
    return "\n\n".join(blocks)


def load_cohere_model_and_processor(
    model_id: str,
    transformers_mod: Any,
    torch_mod: Any,
    cache_dir: Optional[str] = None,
) -> Tuple[Any, Any, Any, str]:
    dtype, device_map = select_torch_dtype(torch_mod)
    proc_kwargs: dict[str, Any] = {}
    load_kwargs: dict[str, Any] = {}
    if cache_dir:
        proc_kwargs["cache_dir"] = cache_dir
        load_kwargs["cache_dir"] = cache_dir
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    processor = transformers_mod.AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    try:
        model = transformers_mod.AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=dtype,
            **load_kwargs,
        )
    except TypeError:
        model = transformers_mod.AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            **load_kwargs,
        )
    model.eval()
    device_label = str(getattr(model, "device", "cuda" if torch_mod.cuda.is_available() else "cpu"))
    return model, processor, dtype, device_label


def transcribe_single_window(
    audio_slice: np.ndarray,
    window_offset_sec: float,
    *,
    model: Any,
    processor: Any,
    torch_mod: Any,
    language: Optional[str],
    transcript_mode: str,
    sr: int = SAMPLE_RATE,
) -> List[dict[str, Any]]:
    """Run Cohere Transcribe 2.0 on one macro-window with mandatory greedy word alignment."""
    window_dur_sec = audio_slice.size / float(sr)
    inputs = None
    outputs = None
    aligned = None
    try:
        inputs = processor.apply_transcription_request(
            audio_slice,
            language=language,
            transcript_mode=transcript_mode,
        ).to(model.device, dtype=model.dtype)

        with torch_mod.inference_mode():
            # Official model-card rule: return_alignment_logits=True requires greedy decoding (num_beams=1)
            outputs = model.generate(
                **inputs,
                return_alignment_logits=True,
                num_beams=1,
            )

        transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
        aligned = processor.align_word_timestamps(
            transcripts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs.get("audio_chunk_index"),
        )

        entry = aligned[0] if isinstance(aligned, list) and aligned else (aligned if isinstance(aligned, dict) else {})
        chunks = entry.get("chunks") or []
        words: List[dict[str, Any]] = []
        for ch in chunks:
            word_text = str(ch.get("text") or "").strip()
            ts = ch.get("timestamp")
            if not word_text or not ts or len(ts) != 2:
                continue
            rel_s = max(0.0, float(ts[0]))
            rel_e = max(rel_s, float(ts[1]))
            words.append(
                {
                    "word": word_text,
                    "start": round(window_offset_sec + rel_s, 2),
                    "end": round(window_offset_sec + rel_e, 2),
                }
            )

        # Fallback if alignment failed on noisy clip while transcript text exists (never silently drop speech)
        if not words:
            fallback_text = str(entry.get("text") or "").strip()
            if not fallback_text and isinstance(transcripts, list):
                fallback_text = " ".join(str(t).strip() for t in transcripts if str(t).strip()).strip()
            if fallback_text:
                words.append(
                    {
                        "word": fallback_text,
                        "start": round(window_offset_sec, 2),
                        "end": round(window_offset_sec + window_dur_sec, 2),
                    }
                )
        return words
    finally:
        del inputs, outputs, aligned
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def transcribe_window_with_oom_retry(
    waveform: np.ndarray,
    start_sample: int,
    end_sample: int,
    *,
    model: Any,
    processor: Any,
    torch_mod: Any,
    language: Optional[str],
    transcript_mode: str,
    sr: int = SAMPLE_RATE,
    retry_caps_sec: Sequence[float] = OOM_RETRY_CAPS_SEC,
    stats_out: Optional[dict[str, Any]] = None,
) -> List[dict[str, Any]]:
    """Transcribe a macro-window; on CUDA OOM automatically split into <=3 min (then 60s / 35s) sub-windows."""
    window_dur_sec = (end_sample - start_sample) / float(sr)
    window_offset_sec = start_sample / float(sr)
    audio_slice = np.ascontiguousarray(waveform[start_sample:end_sample], dtype=np.float32)

    try:
        return transcribe_single_window(
            audio_slice,
            window_offset_sec,
            model=model,
            processor=processor,
            torch_mod=torch_mod,
            language=language,
            transcript_mode=transcript_mode,
            sr=sr,
        )
    except Exception as exc:
        if not is_cuda_oom_error(exc, torch_mod):
            raise
        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()

        next_cap = next((cap for cap in retry_caps_sec if window_dur_sec > cap + 1.0), None)
        if next_cap is None:
            raise RuntimeError(
                f"CUDA OOM persisten pada window {window_offset_sec:.1f}s-{window_offset_sec + window_dur_sec:.1f}s "
                f"(durasi {window_dur_sec:.1f}s) bahkan setelah pemecahan terkecil."
            ) from exc

        if stats_out is not None:
            stats_out["oom_retries"] = int(stats_out.get("oom_retries", 0)) + 1
        print(
            f"[cohere_asr_worker] CUDA OOM pada window {window_offset_sec:.1f}s "
            f"({window_dur_sec:.1f}s); retry dengan potongan <= {next_cap:.0f}s...",
            file=sys.stderr,
        )

        sub_windows = _split_window_for_oom(waveform, start_sample, end_sample, cap_sec=next_cap, sr=sr)
        if len(sub_windows) <= 1:
            raise RuntimeError(
                f"CUDA OOM pada window {window_offset_sec:.1f}s ({window_dur_sec:.1f}s) tidak dapat dipecah lebih kecil."
            ) from exc

        remaining_caps = [cap for cap in retry_caps_sec if cap < next_cap]
        collected: List[dict[str, Any]] = []
        for sub_s, sub_e in sub_windows:
            collected.extend(
                transcribe_window_with_oom_retry(
                    waveform,
                    sub_s,
                    sub_e,
                    model=model,
                    processor=processor,
                    torch_mod=torch_mod,
                    language=language,
                    transcript_mode=transcript_mode,
                    sr=sr,
                    retry_caps_sec=remaining_caps,
                    stats_out=stats_out,
                )
            )
        return collected


def run_worker(src_wav: str, cfg_path: str) -> dict[str, Any]:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    language: Optional[str] = cfg.get("language")
    if isinstance(language, str):
        language = language.strip().lower() or None
        if language in ("auto", "none"):
            language = None
    transcript_mode = str(cfg.get("transcript_mode") or "clean").strip().lower()
    out_json = Path(cfg["out_json"])
    out_words_json = Path(cfg["out_words_json"])
    out_md = Path(cfg["out_md"])
    out_srt = str(cfg.get("out_srt") or "NONE")
    out_apkg = str(cfg.get("out_apkg") or "NONE")
    stats_path = str(cfg.get("stats_path") or "")

    # Configure HF cache env vars BEFORE importing transformers/huggingface_hub so downloads
    # always land inside the exact directory packed by DriveIO (never stale colab_runner defaults).
    hf_cache_dir_raw = str(cfg.get("hf_cache_dir") or "").strip()
    hf_hub_cache_dir: Optional[str] = None
    if hf_cache_dir_raw:
        hf_home_path = Path(hf_cache_dir_raw)
        hf_hub_path = hf_home_path / "hub"
        hf_hub_path.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_home_path)
        os.environ["HF_HUB_CACHE"] = str(hf_hub_path)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_path)
        os.environ.pop("TRANSFORMERS_CACHE", None)
        hf_hub_cache_dir = str(hf_hub_path)
    elif os.environ.get("HF_HUB_CACHE"):
        hf_hub_cache_dir = os.environ["HF_HUB_CACHE"]
    elif os.environ.get("HF_HOME"):
        hf_hub_path = Path(os.environ["HF_HOME"]) / "hub"
        hf_hub_path.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(hf_hub_path)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_path)
        os.environ.pop("TRANSFORMERS_CACHE", None)
        hf_hub_cache_dir = str(hf_hub_path)

    import torch
    import torchaudio
    import transformers

    check_cohere_runtime(transformers, torchaudio)

    waveform = load_audio_16k_mono(src_wav, target_sr=SAMPLE_RATE)
    audio_dur_sec = waveform.size / float(SAMPLE_RATE)
    windows = plan_macro_windows(waveform, sr=SAMPLE_RATE)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = None
    processor = None
    stats: dict[str, Any] = {
        "model_id": MODEL_ID,
        "language": language or "auto",
        "transcript_mode": transcript_mode,
        "audio_duration_sec": round(audio_dur_sec, 2),
        "windows_count": len(windows),
        "oom_retries": 0,
        "word_count": 0,
        "segment_count": 0,
        "sanitized_arabic_segments": 0,
        "peak_vram_gb": 0.0,
        "dtype": "unknown",
        "device": "cpu",
        "transformers_version": str(getattr(transformers, "__version__", "")),
    }

    all_words: List[dict[str, Any]] = []
    try:
        model, processor, dtype, device_label = load_cohere_model_and_processor(
            MODEL_ID,
            transformers,
            torch,
            cache_dir=hf_hub_cache_dir,
        )
        stats["dtype"] = str(dtype)
        stats["device"] = device_label

        for win_idx, (win_s, win_e) in enumerate(windows, 1):
            print(
                f"[cohere_asr_worker] Window {win_idx}/{len(windows)}: "
                f"{win_s / SAMPLE_RATE:.1f}s - {win_e / SAMPLE_RATE:.1f}s",
                file=sys.stderr,
            )
            win_words = transcribe_window_with_oom_retry(
                waveform,
                win_s,
                win_e,
                model=model,
                processor=processor,
                torch_mod=torch,
                language=language,
                transcript_mode=transcript_mode,
                sr=SAMPLE_RATE,
                stats_out=stats,
            )
            all_words.extend(win_words)

        if torch.cuda.is_available():
            stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    finally:
        # Mandatory VRAM unload before worker exit & Pyannote diarization phase
        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Enforce monotonic timestamps across window boundaries
    prev_word_start = 0.0
    for w in all_words:
        w["start"] = round(min(audio_dur_sec, max(prev_word_start, float(w["start"]))), 2)
        w["end"] = round(min(audio_dur_sec, max(w["start"], float(w["end"]))), 2)
        prev_word_start = w["start"]

    raw_segments = group_words_to_segments(all_words, language=language)
    segments, sanitized_count = sanitize_segments_for_arabic(raw_segments, language=language)

    stats["word_count"] = len(all_words)
    stats["segment_count"] = len(segments)
    stats["sanitized_arabic_segments"] = sanitized_count

    out_json.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    out_words_json.write_text(json.dumps(all_words, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_transcript_md(segments), encoding="utf-8")

    if out_srt != "NONE":
        Path(out_srt).write_text(render_srt(segments), encoding="utf-8")

    if out_apkg != "NONE":
        import genanki

        deck = genanki.Deck(2059400110, "Colab-Hub Lecture Deck")
        note_model = genanki.Model(
            1607392319,
            "Simple",
            fields=[{"name": "Time"}, {"name": "Text"}],
            templates=[{"name": "Card 1", "qfmt": "{{Time}}", "afmt": "{{FrontSide}}<hr>{{Text}}"}],
        )
        for seg in segments:
            deck.add_note(
                genanki.Note(
                    model=note_model,
                    fields=[f"{format_mmss(seg['start'])}-{format_mmss(seg['end'])}", seg["text"]],
                )
            )
        genanki.Package(deck).write_to_file(out_apkg)

    if stats_path:
        Path(stats_path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return stats


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: cohere_asr_worker.py <wav_16k> <asr_cfg.json>")
    run_worker(sys.argv[1], sys.argv[2])
