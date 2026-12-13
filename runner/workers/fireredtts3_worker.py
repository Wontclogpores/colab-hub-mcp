"""Isolated subprocess worker for FireRedTTS3 (Base & Instruct) with T4/L4 VRAM & attention safety.

Running TTS in a dedicated subprocess guarantees 100% CUDA VRAM release (0% usage) on process exit
before Whisper transcription or Chromium rendering starts on t4_highmem (16 GB VRAM) and L4 (24 GB VRAM).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LANGUAGE_MAP: Dict[str, Optional[str]] = {
    "id": "Indonesian",
    "indonesian": "Indonesian",
    "ar": "Arabic",
    "arabic": "Arabic",
    "en": "English",
    "english": "English",
    "auto": None,
}


def resolve_device_profile(
    requested_dtype: str = "auto",
    requested_attention: str = "auto",
    compute_capability: Optional[Tuple[int, int]] = None,
    flash_attn_available: Optional[bool] = None,
) -> Dict[str, Any]:
    """Select safe dtype and attention backend for the active CUDA GPU.

    Turing (sm_75, e.g. T4 / t4_highmem) does not support flash_attention_2 and lacks fast native bf16,
    so auto mode selects sdpa + fp16. Ampere/Ada/Hopper (sm_80+, e.g. L4/A100) uses bf16 + flash_attention_2
    when installed (falling back cleanly to sdpa if flash_attn is absent).
    """
    if compute_capability is None:
        try:
            import torch

            if torch.cuda.is_available():
                compute_capability = tuple(torch.cuda.get_device_capability(0))
            else:
                compute_capability = (0, 0)
        except Exception:
            compute_capability = (0, 0)

    if flash_attn_available is None:
        flash_attn_available = importlib.util.find_spec("flash_attn") is not None

    is_ampere_or_newer = compute_capability[0] >= 8
    req_attn = (requested_attention or "auto").strip().lower()
    req_dtype = (requested_dtype or "auto").strip().lower()

    if req_attn == "flash_attention":
        if is_ampere_or_newer and flash_attn_available:
            attn = "flash_attention_2"
        else:
            attn = "sdpa"
    elif req_attn == "sdpa":
        attn = "sdpa"
    else:
        attn = "flash_attention_2" if (is_ampere_or_newer and flash_attn_available) else "sdpa"

    if req_dtype == "bf16":
        dtype = "bfloat16" if is_ampere_or_newer else "float16"
    elif req_dtype == "fp32":
        dtype = "float32"
    elif req_dtype == "int8":
        dtype = "int8"
    else:
        dtype = "bfloat16" if is_ampere_or_newer else "float16"

    return {
        "compute_capability": list(compute_capability),
        "is_ampere_or_newer": is_ampere_or_newer,
        "attention": attn,
        "dtype": dtype,
        "needs_turing_patch": (attn != "flash_attention_2") or (dtype != "bfloat16"),
    }


def resolve_model_dir(model_dir: Path) -> Path:
    """Resolve direct FireRedTTS3 weights directory from either flat layout or HF_HOME snapshot cache."""
    pretrained_sub = model_dir / "pretrained_models"
    if pretrained_sub.is_dir() and any(pretrained_sub.iterdir()):
        return pretrained_sub

    hf_snaps = model_dir / "hub" / "models--FireRedTeam--FireRedTTS3" / "snapshots"
    if hf_snaps.is_dir():
        candidates = sorted(
            (p for p in hf_snaps.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]

    return model_dir


def resolve_variant_and_language(
    requested_variant: Optional[str],
    requested_language: Optional[str],
    has_reference_audio: bool,
) -> Tuple[str, Optional[str]]:
    """Resolve FireRedTTS3 variant: respect explicit choice; auto-select Base for ID/AR or reference audio."""
    lang_key = (requested_language or "auto").strip().lower()
    mapped_lang = LANGUAGE_MAP.get(lang_key, requested_language if lang_key != "auto" else None)

    raw_variant = (requested_variant or "").strip().lower()
    if raw_variant in ("base", "instruct"):
        variant = raw_variant
        if variant == "instruct" and lang_key in ("id", "indonesian", "ar", "arabic"):
            print(
                f"WARNING: FireRedTTS3 variant 'instruct' diminta eksplisit untuk bahasa '{lang_key}'; "
                "varian 'base' + reference_audio_drive_id umumnya lebih optimal untuk kualitas pelafalan ID/AR.",
                file=sys.stderr,
            )
    else:
        if lang_key in ("id", "indonesian", "ar", "arabic"):
            variant = "base"
        else:
            variant = "base" if has_reference_audio else "instruct"

    if variant == "base" and not has_reference_audio:
        raise ValueError(
            "FireRedTTS3 varian 'base' memerlukan reference_audio_drive_id (.wav) agar voice cloning bekerja. "
            "Untuk Voice Design tanpa audio referensi, setel variant='instruct'."
        )
    return variant, mapped_lang


def _apply_turing_compat_patch(target_attn: str, target_dtype_name: str) -> None:
    """Patch upstream FireRedTTS3 modules when running on T4 (sm_75) or without flash_attn."""
    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int8": torch.float16,
    }
    target_dtype = dtype_map.get(target_dtype_name, torch.float16)

    # Patch torch.autocast so hardcoded bfloat16 decorators in upstream FireRedTTS3 safely run as fp16 on T4
    if target_dtype != torch.bfloat16:
        orig_autocast = torch.autocast

        def _compat_autocast(device_type: str, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
            if device_type == "cuda" and dtype == torch.bfloat16:
                dtype = target_dtype
            return orig_autocast(device_type, dtype=dtype, *args, **kwargs)

        torch.autocast = _compat_autocast  # type: ignore[assignment]

    # Patch transformers PreTrainedModel.from_pretrained & AutoConfig to force sdpa when flash_attn_2 unavailable
    if target_attn == "sdpa":
        try:
            from transformers import PreTrainedModel

            orig_from_pretrained = PreTrainedModel.from_pretrained.__func__  # type: ignore[attr-defined]

            @classmethod  # type: ignore[misc]
            def _sdpa_from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
                if kwargs.get("attn_implementation") == "flash_attention_2":
                    kwargs["attn_implementation"] = "sdpa"
                cfg = kwargs.get("config")
                if cfg is not None and getattr(cfg, "_attn_implementation", None) == "flash_attention_2":
                    cfg._attn_implementation = "sdpa"
                return orig_from_pretrained(cls, *args, **kwargs)

            PreTrainedModel.from_pretrained = _sdpa_from_pretrained  # type: ignore[assignment]
        except Exception:
            pass


def _synthesize_with_fireredtts3(
    model_dir: Path,
    acts: List[Dict[str, Any]],
    output_dir: Path,
    variant: str,
    mapped_lang: Optional[str],
    profile: Dict[str, Any],
    reference_audio: Optional[Path],
    reference_text: str,
    voice_instruction: str,
    pause_sec: float,
) -> Dict[str, Any]:
    import torch
    import torchaudio

    if profile["needs_turing_patch"]:
        _apply_turing_compat_patch(profile["attention"], profile["dtype"])

    try:
        from fireredtts3.core import FireRedTTS3, FireRedTTS3Instruct
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Paket 'fireredtts3' tidak ditemukan di Python runtime ({sys.executable}). "
            f"Pastikan repo FireRedTeam/FireRedTTS3 sudah di-clone ke cache/repo dan dependensinya terpasang. "
            f"Detail: {exc}"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    use_wetext = mapped_lang in ("English", "Chinese", None)
    model: Any = None
    act_records: List[Dict[str, Any]] = []
    chunks: List[Any] = []
    sample_rate = 24000

    try:
        if variant == "base":
            assert reference_audio is not None
            prompt_wav, prompt_sr = torchaudio.load(str(reference_audio))
            model = FireRedTTS3(str(model_dir), use_wetext=use_wetext, use_llm_tn=False)
            for idx, act in enumerate(acts):
                text = str(act.get("text") or "").strip()
                if not text:
                    continue
                act_id = str(act.get("id") or f"act_{idx:02d}")
                gen_audio, gen_sr = model.generate(
                    language=mapped_lang,
                    prompt_text=reference_text,
                    prompt_audio=prompt_wav,
                    prompt_audio_sr=prompt_sr,
                    text=text,
                    do_tn=use_wetext,
                )
                wav_cpu = gen_audio.detach().cpu()
                if wav_cpu.dim() == 1:
                    wav_cpu = wav_cpu.unsqueeze(0)
                sample_rate = int(gen_sr)
                act_path = output_dir / f"{act_id}.wav"
                torchaudio.save(str(act_path), wav_cpu, sample_rate)
                dur_sec = float(wav_cpu.shape[-1]) / float(sample_rate)
                chunks.append(wav_cpu)
                act_records.append(
                    {
                        "id": act_id,
                        "file": act_path.name,
                        "duration_sec": round(dur_sec, 4),
                        "text": text,
                    }
                )
        else:
            model = FireRedTTS3Instruct(str(model_dir), use_wetext=use_wetext, use_llm_tn=False)
            instruction = voice_instruction.strip() or (
                "A clear, engaging narrator voice with natural pacing and studio broadcast quality."
            )
            for idx, act in enumerate(acts):
                text = str(act.get("text") or "").strip()
                if not text:
                    continue
                act_id = str(act.get("id") or f"act_{idx:02d}")
                gen_audio, gen_sr, _voice_plan = model.generate_voice_design(
                    instruction=instruction,
                    text=text,
                )
                wav_cpu = gen_audio.detach().cpu()
                if wav_cpu.dim() == 1:
                    wav_cpu = wav_cpu.unsqueeze(0)
                sample_rate = int(gen_sr)
                act_path = output_dir / f"{act_id}.wav"
                torchaudio.save(str(act_path), wav_cpu, sample_rate)
                dur_sec = float(wav_cpu.shape[-1]) / float(sample_rate)
                chunks.append(wav_cpu)
                act_records.append(
                    {
                        "id": act_id,
                        "file": act_path.name,
                        "duration_sec": round(dur_sec, 4),
                        "text": text,
                    }
                )

        if not chunks:
            raise RuntimeError("Tidak ada segmen teks narasi yang berhasil disintesis oleh FireRedTTS3.")

        pause_samples = max(0, int(round(max(0.0, pause_sec) * sample_rate)))
        assembled: List[Any] = []
        cursor = 0.0
        for idx, chunk in enumerate(chunks):
            dur = float(chunk.shape[-1]) / float(sample_rate)
            act_records[idx]["start_sec"] = round(cursor, 4)
            act_records[idx]["end_sec"] = round(cursor + dur, 4)
            assembled.append(chunk)
            cursor += dur
            if pause_samples > 0 and idx + 1 < len(chunks):
                silence = torch.zeros((chunk.shape[0], pause_samples), dtype=chunk.dtype)
                assembled.append(silence)
                cursor += float(pause_samples) / float(sample_rate)

        full_wav = torch.cat(assembled, dim=-1)
        narration_path = output_dir / "narration.wav"
        torchaudio.save(str(narration_path), full_wav, sample_rate)

        manifest_out = {
            "engine": "fireredtts3",
            "variant": variant,
            "language": mapped_lang or "auto",
            "profile": profile,
            "sample_rate": sample_rate,
            "total_duration_sec": round(cursor, 4),
            "narration_file": narration_path.name,
            "acts": act_records,
        }
        (output_dir / "tts_manifest.json").write_text(
            json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest_out
    finally:
        # Strict VRAM cleanup before subprocess exits
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated FireRedTTS3 worker")
    parser.add_argument("--manifest", required=True, help="JSON file with acts: [{id, text}]")
    parser.add_argument("--model-dir", required=True, help="Path to FireRedTTS3 pretrained_models")
    parser.add_argument("--output-dir", required=True, help="Directory for narration.wav & tts_manifest.json")
    parser.add_argument("--variant", default="", help="base | instruct")
    parser.add_argument("--dtype", default="auto", help="auto | bf16 | fp32 | int8")
    parser.add_argument("--attention", default="auto", help="auto | sdpa | flash_attention")
    parser.add_argument("--language", default="auto", help="id | en | ar | auto")
    parser.add_argument("--reference-audio", default="", help="Local path to reference .wav")
    parser.add_argument("--reference-text", default="", help="Exact transcript of reference .wav")
    parser.add_argument("--voice-instruction", default="", help="Voice design prompt for Instruct")
    parser.add_argument("--pause-sec", type=float, default=0.35, help="Silence between acts in seconds")
    args = parser.parse_args(argv)

    # Allow importing FireRedTTS3 source repo placed beside or inside model cache
    raw_model_dir = Path(args.model_dir)
    for candidate in (
        raw_model_dir / "repo",
        raw_model_dir.parent / "repo",
        raw_model_dir.parent / "FireRedTTS3",
        Path("/tmp/FireRedTTS3"),
    ):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    model_dir = resolve_model_dir(raw_model_dir)

    manifest_data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    acts = list(manifest_data.get("acts") or [])
    if not acts:
        raise ValueError("Manifest TTS tidak berisi daftar 'acts' non-kosong.")

    ref_audio = Path(args.reference_audio) if args.reference_audio else None
    has_ref = ref_audio is not None and ref_audio.is_file()
    variant, mapped_lang = resolve_variant_and_language(args.variant, args.language, has_ref)
    profile = resolve_device_profile(args.dtype, args.attention)

    result = _synthesize_with_fireredtts3(
        model_dir=model_dir,
        acts=acts,
        output_dir=Path(args.output_dir),
        variant=variant,
        mapped_lang=mapped_lang,
        profile=profile,
        reference_audio=ref_audio,
        reference_text=args.reference_text,
        voice_instruction=args.voice_instruction,
        pause_sec=args.pause_sec,
    )
    print(json.dumps({"ok": True, "narration_file": result["narration_file"], "duration_sec": result["total_duration_sec"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
