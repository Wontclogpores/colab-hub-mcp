"""Isolated batch vLLM structured-JSON worker (/tmp/venv_vllm) for Turats Meja K & Meja F.

Runs inside an isolated uv venv (`/tmp/venv_vllm`) created via `runner/uv_env.py` with
`recipes/constraints/vllm.txt` so vLLM's torch/transformers pins never conflict with the
main Colab runtime.

Protocol:
    python runner/workers/vllm_batch_worker.py <config.json>

Emits newline-delimited `@@COLAB_HUB_EVENT {...}` messages on stdout for real-time
progress heartbeats and incremental 50-page Drive checkpoint persistence by the parent recipe.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CHECKPOINT_EVERY_PAGES = 50
DEFAULT_L4_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
DEFAULT_A100_MODEL_ID = "Qwen/Qwen3-32B-AWQ"
DEFAULT_T4_MODEL_ID = "Qwen/Qwen3-8B-AWQ"

VLLM_VENV_PACKAGES: Tuple[str, ...] = (
    "vllm",
    "pydantic",
    "huggingface_hub",
    "jsonschema",
)


def emit(obj: Dict[str, Any]) -> None:
    """Emit a structured event line consumed by the parent recipe's heartbeat reader."""
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


class _HeartbeatEmitter:
    """Background daemon thread emitting periodic heartbeat events during long model load/inference."""

    def __init__(self, stage: str, model_id: str, interval_sec: float = 45.0) -> None:
        self.stage = stage
        self.model_id = model_id
        self.interval_sec = max(0.05, float(interval_sec))
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_ts = 0.0

    def __enter__(self) -> "_HeartbeatEmitter":
        self._start_ts = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_evt.wait(self.interval_sec):
            emit(
                {
                    "type": "heartbeat",
                    "stage": self.stage,
                    "model_id": self.model_id,
                    "elapsed_sec": round(time.monotonic() - self._start_ts, 1),
                }
            )


def detect_gpu_vram_gb() -> float:
    """Detect total GPU VRAM in GiB via torch.cuda or nvidia-smi fallback (returns 0.0 on CPU)."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(float(props.total_memory) / (1024.0 ** 3), 2)
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0].strip()
            mib = float(first_line)
            if mib > 0:
                return round(mib / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def infer_quantization_from_model_id(model_id: str) -> Optional[str]:
    """Infer vLLM quantization backend from Hugging Face model identifier."""
    low = (model_id or "").lower()
    if "awq" in low:
        return "awq_marlin"
    if "gptq" in low:
        return "gptq_marlin"
    if "fp8" in low:
        return "fp8"
    return None


def select_vllm_model_profile(
    vram_gb: float,
    requested_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Select VRAM-appropriate Qwen3 model ID and vLLM engine settings.

    Tier policy:
    - A100 80GB (>= 70 GiB): Qwen3-32B-AWQ, max_model_len=8192, half (AWQ)
    - A100 40GB (>= 38 GiB): Qwen3-32B-AWQ, max_model_len=4096, half (AWQ)
    - L4 24GB   (>= 20 GiB): Qwen3-14B-AWQ, max_model_len=4096, half (AWQ)
    - T4 16GB   (>= 12 GiB): Qwen3-8B-AWQ,  max_model_len=3072, half (Turing sm_75)
    - Low/CPU   (< 12 GiB):  Qwen3-8B-AWQ,  max_model_len=2048, half
    """
    req = (requested_model_id or "").strip()
    if vram_gb >= 70.0:
        tier = "a100_80gb"
        default_model = DEFAULT_A100_MODEL_ID
        max_model_len = 8192
        gpu_util = 0.90
        dtype = "bfloat16"
        max_num_seqs = 64
    elif vram_gb >= 38.0:
        tier = "a100_40gb"
        default_model = DEFAULT_A100_MODEL_ID
        max_model_len = 4096
        gpu_util = 0.92
        dtype = "bfloat16"
        max_num_seqs = 32
    elif vram_gb >= 20.0:
        tier = "l4_24gb"
        default_model = DEFAULT_L4_MODEL_ID
        max_model_len = 4096
        gpu_util = 0.90
        dtype = "bfloat16"
        max_num_seqs = 24
    elif vram_gb >= 12.0:
        tier = "t4_16gb"
        default_model = DEFAULT_T4_MODEL_ID
        max_model_len = 3072
        gpu_util = 0.88
        dtype = "half"
        max_num_seqs = 12
    else:
        tier = "low_vram"
        default_model = DEFAULT_T4_MODEL_ID
        max_model_len = 2048
        gpu_util = 0.85
        dtype = "half"
        max_num_seqs = 8

    model_id = req or default_model
    quantization = infer_quantization_from_model_id(model_id)
    if tier in ("t4_16gb", "low_vram") and quantization == "awq_marlin":
        # Turing (sm_75) and low-VRAM environments lack Marlin kernels; fall back to standard awq
        quantization = "awq"
    if quantization in ("awq", "awq_marlin", "gptq", "gptq_marlin"):
        # AWQ/GPTQ weights are FP16; awq_marlin rejects bfloat16 on several vLLM versions
        dtype = "half"

    return {
        "tier": tier,
        "vram_gb": round(float(vram_gb), 2),
        "model_id": model_id,
        "quantization": quantization,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_util,
        "max_num_seqs": max_num_seqs,
        "enforce_eager": tier in ("t4_16gb", "low_vram"),
    }


def _count_prompt_tokens(text: str, tokenizer: Any = None) -> int:
    """Count token length using tokenizer.encode() when available, else conservative Arabic heuristic."""
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text))
        except Exception:
            pass
    # Conservative Classical Arabic estimate (~1.35 chars/token on Qwen2.5 BPE)
    return max(1, int(len(text) / 1.35) + 1)


def _trim_at_boundary(text: str, max_chars: int) -> str:
    """Trim `text` to at most `max_chars` cleanly at a sentence or whitespace boundary."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    # Prefer sentence boundary in the last 25% of clipped window
    floor = int(max_chars * 0.75)
    for sep in ("\n", "۔", ".", "؟", "!", "؛", "،"):
        pos = clipped.rfind(sep)
        if pos >= floor:
            return clipped[: pos + 1].rstrip()
    ws = clipped.rfind(" ")
    if ws >= floor:
        return clipped[:ws].rstrip()
    return clipped.rstrip()


def truncate_text_for_prompt_budget(
    system_prompt: str,
    user_prompt_template: str,
    page: Dict[str, Any],
    *,
    max_model_len: int,
    max_tokens: int,
    tokenizer: Any = None,
    safety_margin: int = 64,
    enable_thinking: bool = False,
) -> Tuple[str, str, bool]:
    """Build chat prompt guaranteed to fit within `max_model_len - max_tokens - safety_margin`.

    Returns `(chat_prompt, fitted_text, was_truncated)`.
    """
    budget = max(128, int(max_model_len) - int(max_tokens) - int(safety_margin))
    raw_text = str(page.get("text") or "")

    def _render(txt: str) -> str:
        user_msg = user_prompt_template.format(
            text=txt,
            book_title=str(page.get("book_title") or ""),
            author=str(page.get("author") or ""),
            citation=str(page.get("citation") or ""),
            page_id=str(page.get("page_id") or ""),
        )
        return build_chat_prompt(
            system_prompt,
            user_msg,
            tokenizer=tokenizer,
            enable_thinking=enable_thinking,
        )

    prompt = _render(raw_text)
    if _count_prompt_tokens(prompt, tokenizer=tokenizer) <= budget:
        return prompt, raw_text, False

    # Binary search on character length so final prompt stays strictly <= budget
    lo, hi = 0, len(raw_text)
    best_text = ""
    best_prompt = _render("")
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_text = _trim_at_boundary(raw_text, mid)
        candidate_prompt = _render(candidate_text)
        if _count_prompt_tokens(candidate_prompt, tokenizer=tokenizer) <= budget:
            best_text = candidate_text
            best_prompt = candidate_prompt
            lo = mid + 1
        else:
            hi = mid - 1
    return best_prompt, best_text, True


def build_chat_prompt(
    system_prompt: str,
    user_content: str,
    tokenizer: Any = None,
    *,
    enable_thinking: bool = False,
) -> str:
    """Format system + user messages with tokenizer chat template (Qwen3 enable_thinking=False by default)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        except Exception:
            pass
    think_stub = "" if enable_thinking else "<think>\n\n</think>\n\n"
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_stub}"
    )


def _fallback_validate_schema(instance: Any, schema: Dict[str, Any], path: str = "$") -> Optional[str]:
    """Lightweight recursive JSON Schema validator (type, required, enum, properties, items) when jsonschema is absent."""
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(instance, dict):
            return f"{path}: expected object"
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                return f"{path}: missing required key '{req_key}'"
        props = schema.get("properties") or {}
        for k, subschema in props.items():
            if k in instance and isinstance(subschema, dict):
                err = _fallback_validate_schema(instance[k], subschema, f"{path}.{k}")
                if err:
                    return err
    elif expected_type == "array":
        if not isinstance(instance, list):
            return f"{path}: expected array"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                err = _fallback_validate_schema(item, item_schema, f"{path}[{idx}]")
                if err:
                    return err
    elif expected_type == "string":
        if not isinstance(instance, str):
            return f"{path}: expected string"
    elif expected_type == "boolean":
        if not isinstance(instance, bool):
            return f"{path}: expected boolean"
    elif expected_type == "number":
        if not isinstance(instance, (int, float)) or isinstance(instance, bool):
            return f"{path}: expected number"

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and instance not in enum_vals:
        return f"{path}: value {instance!r} not in enum {enum_vals}"
    return None


_CYRILLIC_LEAK_RE = re.compile(r"[\u0400-\u04FF]")
_CJK_LEAK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")
_PERSIAN_CHARS_RE = re.compile(r"[پچژگ]")
_PERSIAN_WORD_MARKERS_RE = re.compile(
    r"(?<![\u0621-\u064A\u0671\u067E\u0686\u0698\u06AF])"
    r"(?:آب|است|سرد|نبيذ)"
    r"(?![\u0621-\u064A\u0671\u067E\u0686\u0698\u06AF])"
)
_HARAKAT_STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ENGLISH_LEAK_RE = re.compile(r"[\u0621-\u064A][A-Za-z]{2,}|[A-Za-z]{2,}[\u0621-\u064A]|[A-Za-z]{4,}")
_ALLOWED_LATIN_ENUMS = frozenset({"istiarah", "tasybih", "kinayah", "qiyas", "takhfif", "sama", "istihsan", "haml_ala_mana", "awlawiyyah", "other"})


def has_language_leak_in_parsed(parsed: Any) -> bool:
    """Detect CJK/Mandarin, Cyrillic, Persian-specific letters/words, or English monologue leakage inside ANY string field of parsed items."""
    if not isinstance(parsed, dict):
        return False
    items = parsed.get("items")
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict):
            continue
        for key, val in item.items():
            if key in ("majaz_type", "illah_type"):
                continue
            if not isinstance(val, str) or not val:
                continue
            val_no_h = _HARAKAT_STRIP_RE.sub("", val)
            if (
                _CJK_LEAK_RE.search(val)
                or _CYRILLIC_LEAK_RE.search(val)
                or _PERSIAN_CHARS_RE.search(val)
                or _PERSIAN_WORD_MARKERS_RE.search(val_no_h)
            ):
                return True
            if key == "subtype":
                continue
            for m in _ENGLISH_LEAK_RE.finditer(val):
                if m.group(0).lower() not in _ALLOWED_LATIN_ENUMS:
                    return True
    return False


def _try_repair_json(candidate: str) -> Optional[Any]:
    """Attempt to repair slightly malformed JSON using json_repair if available, else stdlib heuristics."""
    s = (candidate or "").strip()
    if not s:
        return None
    try:
        import json_repair  # type: ignore[import-not-found]

        repaired = json_repair.loads(s)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass

    # Lightweight stdlib repair: strip trailing commas before } or ] and close unclosed braces/brackets
    cleaned = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # If truncated mid-array/object, trim back to last complete '}' and balance delimiters
    last_brace = cleaned.rfind("}")
    if last_brace > 0:
        trimmed = cleaned[: last_brace + 1]
        trimmed = re.sub(r",\s*([}\]])", r"\1", trimmed)
        open_curly = trimmed.count("{") - trimmed.count("}")
        open_sq = trimmed.count("[") - trimmed.count("]")
        if open_curly >= 0 and open_sq >= 0:
            attempt = trimmed + ("]" * open_sq) + ("}" * open_curly)
            try:
                return json.loads(attempt)
            except Exception:
                pass
    return None


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>[\s\S]*?(?=\{)", re.IGNORECASE)


def strip_thinking_blocks(raw_text: str) -> str:
    """Strip Qwen3 <think>...</think> (and any stray unclosed <think> preamble before JSON) from LLM output."""
    s = _THINK_BLOCK_RE.sub("", raw_text or "")
    s = _UNCLOSED_THINK_RE.sub("", s)
    return s.strip()


def parse_and_validate_json_output(
    raw_text: str,
    json_schema: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract JSON object from LLM response, stripping Qwen3 <think> blocks and applying repair/schema validation."""
    text = strip_thinking_blocks(raw_text)
    if not text:
        return None, "empty_output"

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text)
    candidate = fence_match.group(1) if fence_match else text
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
        elif start != -1:
            candidate = candidate[start:]

    try:
        parsed = json.loads(candidate)
    except Exception as exc:
        repaired = _try_repair_json(candidate)
        if repaired is not None:
            parsed = repaired
        else:
            return None, f"json_decode_error: {exc}"

    if not isinstance(parsed, dict):
        return None, f"expected_object_got_{type(parsed).__name__}"

    if json_schema:
        try:
            import jsonschema  # type: ignore[import-not-found]

            jsonschema.validate(instance=parsed, schema=json_schema)
        except ImportError:
            err = _fallback_validate_schema(parsed, json_schema)
            if err:
                return parsed, f"schema_validation_error: {err}"
        except Exception as exc:
            return parsed, f"schema_validation_error: {str(exc)[:240]}"

    return parsed, None


def build_sampling_params_with_mode(
    json_schema: Optional[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    repetition_penalty: float = 1.1,
    presence_penalty: float = 0.4,
) -> Tuple[Any, str]:
    """Build vLLM SamplingParams with guided/structured JSON decoding across vLLM 0.6–0.12+ and return mode."""
    from vllm import SamplingParams  # type: ignore[import-not-found]

    kwargs: Dict[str, Any] = {
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "repetition_penalty": float(repetition_penalty),
        "presence_penalty": float(presence_penalty),
    }
    mode = "none"
    if json_schema:
        try:
            from vllm.sampling_params import StructuredOutputsParams  # type: ignore[import-not-found]

            sp_cand = SamplingParams(**kwargs, structured_outputs=StructuredOutputsParams(json=json_schema))
            return sp_cand, "structured_outputs"
        except Exception:
            pass
        try:
            from vllm.sampling_params import GuidedDecodingParams  # type: ignore[import-not-found]

            sp_cand = SamplingParams(**kwargs, guided_decoding=GuidedDecodingParams(json=json_schema))
            return sp_cand, "guided_decoding"
        except Exception:
            pass
    return SamplingParams(**kwargs), mode


def _build_sampling_params(
    json_schema: Optional[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    repetition_penalty: float = 1.1,
    presence_penalty: float = 0.4,
) -> Any:
    """Build vLLM SamplingParams with guided/structured JSON decoding across vLLM 0.6–0.12+."""
    sp, _mode = build_sampling_params_with_mode(
        json_schema=json_schema,
        temperature=temperature,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
    )
    return sp


def load_completed_page_ids(output_jsonl: Path) -> set[str]:
    """Read already-processed page_ids from an existing JSONL checkpoint file."""
    done: set[str] = set()
    if not output_jsonl.exists():
        return done
    with output_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                pid = obj.get("page_id")
                if pid is not None:
                    done.add(str(pid))
            except Exception:
                continue
    return done


def _chunk_sequence(items: Sequence[Dict[str, Any]], chunk_size: int) -> List[List[Dict[str, Any]]]:
    step = max(1, int(chunk_size))
    return [list(items[i : i + step]) for i in range(0, len(items), step)]


def run_batch_inference(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute vLLM guided-JSON batch inference with incremental 50-page checkpoints."""
    pages_path = Path(cfg["pages_path"])
    output_jsonl = Path(cfg["output_jsonl"])
    checkpoint_state_path = Path(cfg.get("checkpoint_state_path") or (output_jsonl.parent / "vllm_checkpoint.json"))
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    pages: List[Dict[str, Any]] = json.loads(pages_path.read_text(encoding="utf-8"))
    json_schema: Optional[Dict[str, Any]] = cfg.get("json_schema")
    system_prompt: str = str(cfg.get("system_prompt") or "You are an expert Classical Arabic scholar. Return valid JSON.")
    user_prompt_template: str = str(cfg.get("user_prompt_template") or "{text}")
    checkpoint_every: int = max(1, int(cfg.get("checkpoint_every") or CHECKPOINT_EVERY_PAGES))
    temperature: float = float(cfg.get("temperature", 0.0))
    max_tokens: int = max(64, int(cfg.get("max_tokens", 1024)))
    repetition_penalty: float = float(cfg.get("repetition_penalty", 1.1))
    presence_penalty: float = float(cfg.get("presence_penalty", 0.4))
    requested_model_id: Optional[str] = cfg.get("model_id")

    vram_gb = float(cfg["vram_gb_override"]) if cfg.get("vram_gb_override") is not None else detect_gpu_vram_gb()
    profile = select_vllm_model_profile(vram_gb=vram_gb, requested_model_id=requested_model_id)

    completed_ids = load_completed_page_ids(output_jsonl)
    pending_pages = [p for p in pages if str(p.get("page_id", "")) not in completed_ids]

    emit(
        {
            "type": "init",
            "profile": profile,
            "total_pages": len(pages),
            "already_completed": len(completed_ids),
            "pending_pages": len(pending_pages),
            "checkpoint_every": checkpoint_every,
        }
    )

    if not pending_pages:
        summary = {
            "status": "completed",
            "profile": profile,
            "total_pages": len(pages),
            "processed_now": 0,
            "valid_json_count": len(completed_ids),
            "invalid_json_count": 0,
        }
        checkpoint_state_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        emit({"type": "done", **summary})
        return summary

    if cfg.get("hf_home"):
        hf_home = Path(str(cfg["hf_home"]))
        hub_dir = hf_home / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_CACHE"] = str(hub_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
        os.environ.pop("TRANSFORMERS_CACHE", None)
    if cfg.get("hf_token"):
        os.environ["HF_TOKEN"] = str(cfg["hf_token"])
    # Enforce enable_thinking=False whenever json_schema is active (Qwen3 structured JSON guard)
    enable_thinking = False if json_schema else bool(cfg.get("enable_thinking", False))

    from vllm import LLM  # type: ignore[import-not-found]

    llm_kwargs: Dict[str, Any] = {
        "model": profile["model_id"],
        "dtype": profile["dtype"],
        "max_model_len": profile["max_model_len"],
        "gpu_memory_utilization": profile["gpu_memory_utilization"],
        "max_num_seqs": profile["max_num_seqs"],
        "trust_remote_code": True,
        "enforce_eager": profile["enforce_eager"],
    }
    if profile["quantization"]:
        llm_kwargs["quantization"] = profile["quantization"]

    heartbeat_interval = float(cfg.get("heartbeat_interval_sec", 45.0))
    t_run_start = time.monotonic()
    emit({"type": "loading_model", "model_id": profile["model_id"], "tier": profile["tier"], "vram_gb": profile["vram_gb"]})
    llm = None
    try:
        with _HeartbeatEmitter("loading_model", profile["model_id"], interval_sec=heartbeat_interval):
            llm = LLM(**llm_kwargs)
        tokenizer = llm.get_tokenizer() if hasattr(llm, "get_tokenizer") else None
        sampling_params, structured_mode = build_sampling_params_with_mode(
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
        )
        emit({"type": "sampling_config", "structured_output_mode": structured_mode, "model_id": profile["model_id"]})

        total_pages = len(pages)
        processed_now = 0
        valid_json_count = 0
        invalid_json_count = 0
        retry_recovered_count = 0
        total_tokens_processed = 0
        failed_pages: List[Dict[str, str]] = []
        reject_language_leak = bool(cfg.get("reject_language_leak", False))
        max_retries = max(0, int(cfg.get("max_retries", 1)))
        retry_sampling_params, _ = build_sampling_params_with_mode(
            json_schema=json_schema,
            temperature=0.0,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
        )
        retry_system_prompt = (
            system_prompt
            + "\nتنبيه صارم: أعد كائن JSON صالحاً فقط وفق المخطط المطلوب، واكتب جميع الشروحات بالعربية الفصحى الخالصة دون أي أحرف صينية أو إنجليزية أو تعليقات جانبية."
        )

        def _count_output_tokens(out_obj: Any, fallback_text: str) -> int:
            tok_n = 0
            p_ids = getattr(out_obj, "prompt_token_ids", None)
            if isinstance(p_ids, (list, tuple)):
                tok_n += len(p_ids)
            outs = getattr(out_obj, "outputs", None)
            if outs:
                o_ids = getattr(outs[0], "token_ids", None)
                if isinstance(o_ids, (list, tuple)):
                    tok_n += len(o_ids)
            if tok_n == 0 and fallback_text:
                tok_n = max(1, len(fallback_text) // 4)
            return tok_n

        chunks = _chunk_sequence(pending_pages, checkpoint_every)
        for chunk_idx, chunk in enumerate(chunks, start=1):
            prompts = []
            for page in chunk:
                chat_prompt, _fitted_txt, _trunc = truncate_text_for_prompt_budget(
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt_template,
                    page=page,
                    max_model_len=profile["max_model_len"],
                    max_tokens=max_tokens,
                    tokenizer=tokenizer,
                    enable_thinking=enable_thinking,
                )
                prompts.append(chat_prompt)

            with _HeartbeatEmitter(f"generating_chunk_{chunk_idx}", profile["model_id"], interval_sec=heartbeat_interval):
                outputs = llm.generate(prompts, sampling_params)

            # First pass parse + identify candidates for automatic 1x retry (parse error or language leak)
            chunk_results: List[Tuple[Dict[str, Any], str, Optional[Dict[str, Any]], Optional[str], bool]] = []
            retry_indices: List[int] = []
            for idx_in_chunk, (page, out) in enumerate(zip(chunk, outputs)):
                raw_text = ""
                if getattr(out, "outputs", None):
                    raw_text = str(out.outputs[0].text or "")
                total_tokens_processed += _count_output_tokens(out, raw_text)
                parsed, err = parse_and_validate_json_output(raw_text, json_schema=json_schema)
                leaked = bool(reject_language_leak and err is None and has_language_leak_in_parsed(parsed))
                chunk_results.append((page, raw_text, parsed, err, leaked))
                if max_retries > 0 and (err is not None or leaked):
                    retry_indices.append(idx_in_chunk)

            if retry_indices:
                retry_prompts = []
                for r_idx in retry_indices:
                    r_page = chunk_results[r_idx][0]
                    r_prompt, _fitted_txt, _trunc = truncate_text_for_prompt_budget(
                        system_prompt=retry_system_prompt,
                        user_prompt_template=user_prompt_template,
                        page=r_page,
                        max_model_len=profile["max_model_len"],
                        max_tokens=max_tokens,
                        tokenizer=tokenizer,
                        enable_thinking=enable_thinking,
                    )
                    retry_prompts.append(r_prompt)
                retry_outputs = llm.generate(retry_prompts, retry_sampling_params)
                for r_idx, r_out in zip(retry_indices, retry_outputs):
                    r_page = chunk_results[r_idx][0]
                    r_raw = str(r_out.outputs[0].text or "") if getattr(r_out, "outputs", None) else ""
                    total_tokens_processed += _count_output_tokens(r_out, r_raw)
                    r_parsed, r_err = parse_and_validate_json_output(r_raw, json_schema=json_schema)
                    r_leaked = bool(reject_language_leak and r_err is None and has_language_leak_in_parsed(r_parsed))
                    if r_err is None and not r_leaked:
                        retry_recovered_count += 1
                        chunk_results[r_idx] = (r_page, r_raw, r_parsed, None, False)
                    elif r_err is None and chunk_results[r_idx][3] is not None:
                        # Recovered valid JSON even if leak check flagged an item (recipe post-processor will filter leaked items)
                        retry_recovered_count += 1
                        chunk_results[r_idx] = (r_page, r_raw, r_parsed, None, r_leaked)

            with output_jsonl.open("a", encoding="utf-8") as fh:
                for page, raw_text, parsed, err, leaked in chunk_results:
                    if err is None:
                        valid_json_count += 1
                    else:
                        invalid_json_count += 1
                        failed_pages.append(
                            {
                                "page_id": str(page.get("page_id") or ""),
                                "citation": str(page.get("citation") or ""),
                                "error": str(err)[:160],
                            }
                        )

                    record = {
                        "page_id": str(page.get("page_id") or ""),
                        "book_title": str(page.get("book_title") or ""),
                        "author": str(page.get("author") or ""),
                        "century_h": page.get("century_h"),
                        "chapter": str(page.get("chapter") or ""),
                        "citation": str(page.get("citation") or ""),
                        "source_file": str(page.get("source_file") or ""),
                        "parsed": parsed,
                        "schema_error": err,
                        "language_leak": leaked,
                        "raw_response": raw_text if err is not None else "",
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    processed_now += 1
                fh.flush()

            completed_total = len(completed_ids) + processed_now
            elapsed_now = max(0.001, time.monotonic() - t_run_start)
            ckpt_state = {
                "completed_pages": completed_total,
                "total_pages": total_pages,
                "chunk_index": chunk_idx,
                "total_chunks": len(chunks),
                "valid_json_count": valid_json_count,
                "invalid_json_count": invalid_json_count,
                "retry_recovered_count": retry_recovered_count,
                "elapsed_sec": round(elapsed_now, 2),
                "pages_per_min": round(processed_now / (elapsed_now / 60.0), 2),
                "total_tokens": total_tokens_processed,
                "tok_per_sec": round(total_tokens_processed / elapsed_now, 2),
                "failed_pages": failed_pages[:50],
                "model_id": profile["model_id"],
                "tier": profile["tier"],
                "structured_output_mode": structured_mode,
                "output_jsonl": str(output_jsonl),
                "completed_page_ids": sorted(load_completed_page_ids(output_jsonl)),
            }
            checkpoint_state_path.write_text(json.dumps(ckpt_state, ensure_ascii=False, indent=2), encoding="utf-8")
            emit(
                {
                    "type": "checkpoint",
                    **ckpt_state,
                    "output_jsonl": str(output_jsonl),
                }
            )

        elapsed_total = max(0.001, time.monotonic() - t_run_start)
        summary = {
            "status": "completed",
            "profile": profile,
            "total_pages": total_pages,
            "processed_now": processed_now,
            "valid_json_count": valid_json_count,
            "invalid_json_count": invalid_json_count,
            "retry_recovered_count": retry_recovered_count,
            "elapsed_sec": round(elapsed_total, 2),
            "pages_per_min": round(processed_now / (elapsed_total / 60.0), 2),
            "total_tokens": total_tokens_processed,
            "tok_per_sec": round(total_tokens_processed / elapsed_total, 2),
            "failed_pages": failed_pages[:50],
        }
        emit({"type": "done", **summary})
        return summary
    finally:
        _shutdown_vllm_engine(llm)
        llm = None


def _shutdown_vllm_engine(llm: Any) -> None:
    """Explicitly tear down vLLM EngineCore, model parallel groups, and CUDA VRAM so idle runtimes stay clean."""
    import gc

    if llm is not None:
        try:
            eng = getattr(llm, "llm_engine", None)
            if eng is not None:
                core = getattr(eng, "engine_core", None)
                if core is not None and hasattr(core, "shutdown"):
                    core.shutdown()
                elif hasattr(eng, "shutdown"):
                    eng.shutdown()
        except Exception:
            pass
    try:
        from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        try:
            destroy_model_parallel()
        except Exception:
            pass
        try:
            destroy_distributed_environment()
        except Exception:
            pass
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        dist = getattr(torch, "distributed", None)
        if dist is not None and hasattr(dist, "is_initialized") and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
    except Exception:
        pass
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    run_batch_inference(cfg)


def _resolve_cli_config_path(argv: Sequence[str]) -> str:
    """Accept both `vllm_batch_worker.py <config.json>` and `vllm_batch_worker.py --config <config.json>`."""
    args = list(argv[1:])
    if len(args) >= 2 and args[0] == "--config":
        return args[1]
    if len(args) >= 1 and args[0].startswith("--config="):
        return args[0].split("=", 1)[1]
    if len(args) >= 1:
        return args[0]
    raise SystemExit("Usage: vllm_batch_worker.py [--config] <config.json>")


if __name__ == "__main__":
    main(_resolve_cli_config_path(sys.argv))
