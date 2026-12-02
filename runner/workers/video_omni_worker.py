"""Isolated Phase 3 unified audio+video worker (Qwen2.5-Omni-7B) for video_multimodal_intel (/tmp/venv_omni)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict


def emit(obj: Dict[str, Any]) -> None:
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


def parse_omni_json_response(raw_out: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "scene_summary": raw_out,
        "visible_text": "",
        "audio_cues": "",
        "visual_elements": [],
    }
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
    return parsed


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    keyframes = cfg["keyframes"]
    output_dir = Path(cfg["output_dir"])
    events_path = Path(cfg["events_path"])
    video_path = Path(cfg["video_path"]) if cfg.get("video_path") else None
    language = str(cfg.get("language") or "ar").strip().lower()
    analysis_focus = str(cfg.get("analysis_focus") or "").strip()
    visual_prompt = str(cfg.get("visual_prompt") or "").strip()
    clip_window_sec = float(cfg.get("clip_window_sec") or 12.0)
    completed_set = set(cfg.get("completed_filenames") or [])

    existing_events: Dict[str, Dict[str, Any]] = {}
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

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 18.0:
        raise RuntimeError(
            f"Mode 'omni' (Qwen2.5-Omni-7B) memerlukan >= 18 GB VRAM (L4/A100), terdeteksi {vram_gb:.1f} GB. "
            "Gunakan visual_mode='hybrid' atau 'scene_vlm' untuk GPU T4."
        )

    from qwen_omni_utils import process_mm_info
    from transformers import BitsAndBytesConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    model_id = "Qwen/Qwen2.5-Omni-7B"
    use_bf16 = vram_gb >= 32.0
    emit(
        {
            "progress_pct": 58,
            "message": f"Fase 3 (omni): Memuat {model_id} (VRAM={vram_gb:.1f}GB, bf16={use_bf16})...",
        }
    )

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

    def infer_omni(kf: Dict[str, Any], tmp_dir: Path) -> Dict[str, Any]:
        if visual_prompt:
            prompt = visual_prompt
        else:
            focus_clause = f" Special focus: {analysis_focus}." if analysis_focus else ""
            prompt = (
                "Analyze this video+audio clip concisely and accurately (visual scene, on-screen text, and acoustic cues). "
                'Return valid JSON: {"scene_summary": "...", "visible_text": "...", "audio_cues": "...", "visual_elements": ["..."]}. '
                f"Write scene_summary and audio_cues strictly in language '{language}'. Always keep visible_text verbatim without translating."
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
            gen_out = model.generate(
                **inputs, use_audio_in_video=use_video_clip, return_audio=False, max_new_tokens=360
            )
        seq = gen_out[0] if isinstance(gen_out, tuple) else gen_out
        trimmed = seq[:, inputs.input_ids.shape[1] :]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        parsed = parse_omni_json_response(raw_out)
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


if __name__ == "__main__":
    main(sys.argv[1])
