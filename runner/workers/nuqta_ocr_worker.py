"""Isolated GPU Arabic Book OCR worker (SalahALHaismawi/Nuqta-Arabic-OCR-4B) for ocr_pdf_to_drive.

Protocol:
    python runner/workers/nuqta_ocr_worker.py <src_path> <out_md_path> <out_json_path> [model_id]
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

NUQTA_DEFAULT_MODEL_ID = "SalahALHaismawi/Nuqta-Arabic-OCR-4B"
NUQTA_OCR_PROMPT = (
    "Transcribe the Arabic text in this image exactly as written. "
    "Include only the diacritics (tashkeel) that are visible in the image. "
    "Preserve original line breaks (\\n) line by line, keep any running header on its own top line, "
    "and separate footnotes at the bottom from the main text with a blank line."
)


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError"


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _arabic_char_ratio(txt: str) -> float:
    non_ws = sum(1 for c in (txt or "") if not c.isspace())
    if non_ws == 0:
        return 0.0
    ar = sum(1 for c in (txt or "") if "\u0600" <= c <= "\u06ff")
    return round(ar / float(non_ws), 4)


def _render_pdf_page(path: Path, page_idx: int, scale: float = 2.0):
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[page_idx]
        try:
            bitmap = page.render(scale=scale)
            return bitmap.to_pil().convert("RGB")
        finally:
            page.close()
    finally:
        pdf.close()


def _count_pdf_pages(path: Path) -> int:
    if path.suffix.lower() != ".pdf":
        return 1
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def _load_nuqta_model(model_id: str):
    import torch  # type: ignore[import-not-found]
    from transformers import AutoProcessor, BitsAndBytesConfig  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Engine OCR 'nuqta' (Nuqta-Arabic-OCR-4B) memerlukan GPU CUDA (L4/T4/A100). "
            "Gunakan engine='waraqa' untuk OCR kitab Arab cetak di CPU."
        )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    try:
        from transformers import AutoModelForImageTextToText as ModelCls  # type: ignore[import-not-found]
    except ImportError:
        try:
            from transformers import AutoModelForMultimodalLM as ModelCls  # type: ignore[import-not-found]
        except ImportError:
            from transformers import AutoModelForVision2Seq as ModelCls  # type: ignore[import-not-found]

    processor = AutoProcessor.from_pretrained(model_id)
    if vram_gb >= 18.0:
        try:
            model = ModelCls.from_pretrained(
                model_id,
                device_map="auto",
                dtype=torch.bfloat16,
            )
        except TypeError:
            model = ModelCls.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = ModelCls.from_pretrained(
            model_id,
            device_map="auto",
            quantization_config=bnb_cfg,
        )
    model.eval()
    return model, processor


def _prepare_nuqta_image(image: Any) -> Any:
    """Resize page images to Nuqta-Arabic-OCR-4B's recommended 2.4 MP training cap."""
    size = getattr(image, "size", None)
    if not (isinstance(size, tuple) and len(size) == 2 and hasattr(image, "resize")):
        return image
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        return image
    is_page = max(w, h) <= 2 * min(w, h) and min(w, h) >= 450
    if is_page or (w * h) > 2_400_000:
        from PIL import Image  # type: ignore[import-not-found]

        resample = getattr(Image, "LANCZOS", getattr(Image, "BICUBIC", 3))
        k = (2_400_000 / float(w * h)) ** 0.5
        return image.resize((max(32, int(w * k)), max(32, int(h * k))), resample)
    return image


def _transcribe_image(model: Any, processor: Any, image: Any) -> str:
    import torch  # type: ignore[import-not-found]

    prepared = _prepare_nuqta_image(image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": prepared},
                {"type": "text", "text": NUQTA_OCR_PROMPT},
            ],
        }
    ]
    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(model.device)
    except TypeError:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    return processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    src_path = Path(sys.argv[1])
    out_md_path = Path(sys.argv[2])
    out_json_path = Path(sys.argv[3])
    model_id = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].strip() else NUQTA_DEFAULT_MODEL_ID
    max_pages = 0
    if len(sys.argv) > 5 and sys.argv[5].strip():
        try:
            max_pages = max(0, int(sys.argv[5]))
        except ValueError:
            max_pages = 0

    from PIL import Image  # type: ignore[import-not-found]

    model, processor = _load_nuqta_model(model_id)
    total_pages = _count_pdf_pages(src_path)
    if max_pages > 0:
        total_pages = min(total_pages, max_pages)
    page_results: List[Dict[str, Any]] = []

    try:
        for page_idx in range(total_pages):
            text = ""
            last_exc: BaseException | None = None
            scales = (2.0, 1.5, 1.2) if src_path.suffix.lower() == ".pdf" else (1.0,)
            for scale in scales:
                img = None
                try:
                    if src_path.suffix.lower() == ".pdf":
                        img = _render_pdf_page(src_path, page_idx, scale=scale)
                    else:
                        with Image.open(src_path) as opened:
                            img = opened.convert("RGB")
                    text = _transcribe_image(model, processor, img)
                    last_exc = None
                    break
                except Exception as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    last_exc = exc
                    _clear_cuda_cache()
                finally:
                    if img is not None:
                        try:
                            img.close()
                        except Exception:
                            pass
            if last_exc is not None:
                raise last_exc

            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            page_results.append(
                {
                    "page": page_idx + 1,
                    "text": text,
                    "lines": lines,
                    "arabic_char_ratio": _arabic_char_ratio(text),
                    "model_id": model_id,
                }
            )
            _clear_cuda_cache()
    finally:
        del model
        _clear_cuda_cache()

    out_json_path.write_text(json.dumps(page_results, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(page_results) == 1:
        md_text = page_results[0]["text"]
    else:
        md_text = "\n\n".join(f"## Page {p['page']}\n\n{p['text']}" for p in page_results)
    out_md_path.write_text(md_text + ("\n" if md_text else ""), encoding="utf-8")


if __name__ == "__main__":
    main()
