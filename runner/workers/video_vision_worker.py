"""Isolated Phase 3 vision worker (Surya OCR / Qwen3-VL-8B-Instruct / Hybrid) for video_multimodal_intel (/tmp/venv_vision)."""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict

QWEN3_VL_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)


def emit(obj: Dict[str, Any]) -> None:
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


def parse_vlm_json_response(raw_out: str) -> Dict[str, Any]:
    cleaned = _THINK_BLOCK_RE.sub("", raw_out or "").strip()
    parsed: Dict[str, Any] = {"scene_summary": cleaned, "visible_text": "", "visual_elements": []}
    s_idx = cleaned.find("{")
    e_idx = cleaned.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        try:
            obj = json.loads(cleaned[s_idx : e_idx + 1])
            if isinstance(obj, dict):
                parsed["scene_summary"] = str(obj.get("scene_summary") or cleaned)
                parsed["visible_text"] = str(obj.get("visible_text") or "")
                els = obj.get("visual_elements")
                parsed["visual_elements"] = [str(x) for x in els] if isinstance(els, list) else []
        except Exception:
            pass
    return parsed


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    mode = cfg["mode"]
    keyframes = cfg["keyframes"]
    output_dir = Path(cfg["output_dir"])
    events_path = Path(cfg["events_path"])
    language = cfg.get("language", "ar")
    tashkeel = bool(cfg.get("tashkeel", False))
    analysis_focus = str(cfg.get("analysis_focus") or "").strip()
    visual_prompt = str(cfg.get("visual_prompt") or "").strip()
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
        emit({"progress_pct": 82, "message": "Fase 3: Semua keyframe sudah dianalisis (checkpoint hit)."})
        sys.exit(0)

    from PIL import Image
    import torch

    has_cuda = torch.cuda.is_available()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if has_cuda else 0.0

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
        emit({"progress_pct": 56, "message": "Fase 3: Memuat model Surya OCR..."})
        try:
            from surya.detection import DetectionPredictor
            from surya.recognition import RecognitionPredictor

            rec_sig = inspect.signature(RecognitionPredictor.__init__)
            if "foundation_predictor" in rec_sig.parameters:
                from surya.foundation import FoundationPredictor
            else:
                FoundationPredictor = None
            api_version = "v2"
        except ImportError:
            from surya.model.detection.model import load_model as load_det_model
            from surya.model.detection.model import load_processor as load_det_proc
            from surya.model.recognition.model import load_model as load_rec_model
            from surya.model.recognition.processor import load_processor as load_rec_proc
            from surya.ocr import run_ocr
            api_version = "v1"

        if api_version == "v2":
            if FoundationPredictor is not None:
                rec = RecognitionPredictor(FoundationPredictor())
            else:
                rec = RecognitionPredictor()
            return ("v2", DetectionPredictor(), rec)
        return ("v1", run_ocr, load_det_model(), load_det_proc(), load_rec_model(), load_rec_proc())

    def run_surya_on_image(img_path: Path) -> str:
        img = Image.open(img_path).convert("RGB")
        langs = ["ar", "en"] if language in ("ar", "auto") else [language, "en"]
        assert ocr_ctx is not None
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

            emit({"progress_pct": 58, "message": "Fase 3: Memuat CAMeLBERT-MSA Tashkeel disambiguator..."})
            try:
                disambig = BERTUnfactoredDisambiguator.pretrained("msa")
            except Exception:
                import shutil
                import subprocess

                camel_bin = Path(sys.executable).parent / "camel_data"
                if not camel_bin.exists():
                    found = shutil.which("camel_data")
                    camel_bin = Path(found) if found else None
                for pkg in ("disambig-bert-unfactored-msa", "morphology-db-msa-r13"):
                    cmd = [str(camel_bin), "-i", pkg] if camel_bin else [sys.executable, "-m", "camel_tools.cli.camel_data", "-i", pkg]
                    subprocess.run(cmd, check=True)
                disambig = BERTUnfactoredDisambiguator.pretrained("msa")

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

        catt_model = os.environ.get("TASHKIL_CATT_MODEL_ID", "").strip()
        if catt_model:
            try:
                from transformers import pipeline

                emit({"progress_pct": 58, "message": "Fase 3: Memuat fallback Arabic Tashkeel (CATT)..."})
                pipe = pipeline("text2text-generation", model=catt_model, device=0 if has_cuda else -1)
                return lambda txt: pipe(txt[:512])[0].get("generated_text", txt)
            except Exception:
                pass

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
        from transformers import AutoProcessor, BitsAndBytesConfig

        try:
            from transformers import Qwen3VLForConditionalGeneration as VlmModelCls
        except ImportError:
            from transformers import AutoModelForImageTextToText as VlmModelCls

        use_bf16 = has_cuda and vram_gb >= 20.0
        model_id = QWEN3_VL_MODEL_ID
        emit(
            {
                "progress_pct": 60,
                "message": f"Fase 3: Memuat VLM {model_id} (VRAM={vram_gb:.1f}GB, bf16={use_bf16})...",
            }
        )
        try:
            if use_bf16:
                model = VlmModelCls.from_pretrained(
                    model_id,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    device_map="auto",
                )
            else:
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                model = VlmModelCls.from_pretrained(
                    model_id,
                    quantization_config=bnb_cfg,
                    device_map="auto",
                )
            processor = AutoProcessor.from_pretrained(model_id, max_pixels=1024 * 1024)
            return (model, processor, model_id)
        except Exception as exc:
            raise RuntimeError(f"Gagal memuat Qwen3-VL-8B-Instruct ({model_id}): {exc}") from exc

    def downscale_for_vlm(img_path: Path, max_side: int = 1024) -> Image.Image:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            ratio = max_side / float(longest)
            img = img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)
        return img

    def run_vlm_on_image(img_path: Path) -> Dict[str, Any]:
        assert vlm_ctx is not None
        model, processor, _ = vlm_ctx
        img = downscale_for_vlm(img_path, max_side=1024)
        if visual_prompt:
            prompt = visual_prompt
        else:
            focus_clause = f" Special focus: {analysis_focus}." if analysis_focus else ""
            prompt = (
                "Analyze this video frame concisely and accurately. Return valid JSON with keys: "
                '{"scene_summary": "...", "visible_text": "...", "visual_elements": ["..."]}. '
                f"Write scene_summary strictly in language '{language}'. Always keep visible_text verbatim without translating."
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
        return parse_vlm_json_response(raw_out)

    ocr_targets = [
        kf for kf in pending if mode == "slides_ocr" or (mode == "hybrid" and kf.get("suggested_route") == "slides_ocr")
    ]
    vlm_targets = [
        kf for kf in pending if mode == "scene_vlm" or (mode == "hybrid" and kf.get("suggested_route") != "slides_ocr")
    ]

    processed_count = 0
    total_pending = max(1, len(pending))

    def flush_checkpoint_batch() -> None:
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
                flush_checkpoint_batch()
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
                flush_checkpoint_batch()

    ordered_events = [existing_events[kf["filename"]] for kf in keyframes if kf["filename"] in existing_events]
    events_path.write_text(json.dumps(ordered_events, ensure_ascii=False, indent=2), encoding="utf-8")
    emit({"progress_pct": 84, "message": f"Fase 3 selesai: {len(ordered_events)} event visual diekstrak."})


if __name__ == "__main__":
    main(sys.argv[1])
