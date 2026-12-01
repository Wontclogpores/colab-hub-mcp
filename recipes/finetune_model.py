"""Wave 2 Recipe (Zone 4): Unsloth QLoRA, PEFT, or ByT5 Fine-Tuning saving checkpoints & final adapter into Drive:/Colab-Hub/models/."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "finetune_model",
    "zone": "ai",
    "wave": 2,
    "default_gpu_profile": "l4",
}

MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
DATA_EXTS = (".jsonl", ".json", ".parquet", ".csv")
EVENT_PREFIX = "@@COLAB_HUB_EVENT "


def validate_model_name(name: str) -> str:
    raw = (name or "").strip()
    if not raw or raw in (".", "..") or ".." in raw or not MODEL_NAME_RE.match(raw):
        raise ValueError(
            f"model_name '{name}' tidak valid. Gunakan 1-64 karakter [a-zA-Z0-9._-] tanpa '/' atau '..'."
        )
    return raw


def detect_dataset_schema(sample: Dict[str, Any]) -> str:
    if isinstance(sample.get("messages"), list):
        return "messages"
    if "instruction" in sample and "output" in sample:
        return "instruction"
    if ("input_text" in sample and "target_text" in sample) or ("source" in sample and "target" in sample):
        return "seq2seq"
    if "text" in sample:
        return "plain"
    raise ValueError(
        "Format dataset tidak dikenali. Gunakan salah satu: {messages}, {instruction, output}, {input_text, target_text}, {source, target}, atau {text}."
    )


def resolve_backend(base_model: str, requested: str = "auto") -> str:
    req = (requested or "auto").lower().strip()
    if req in ("unsloth", "byt5", "peft"):
        return req
    if req != "auto":
        raise ValueError(f"Backend tidak valid: '{requested}'. Gunakan 'auto', 'unsloth', 'byt5', atau 'peft'.")
    lower = base_model.lower()
    if "byt5" in lower or "/t5" in lower or "mt5" in lower:
        return "byt5"
    return "unsloth"


def has_cuda_gpu() -> bool:
    if shutil.which("nvidia-smi"):
        res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if res.returncode == 0:
            return True
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _discover_dataset(input_dir: Path) -> Path:
    candidates = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXTS
    )
    if not candidates:
        raise FileNotFoundError(
            "Tidak ada file dataset (.jsonl/.json/.parquet/.csv) ditemukan pada drive_input."
        )
    return candidates[0]


_TRAIN_WORKER = r'''
import inspect
import json
import os
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])
sys.path.insert(0, cfg["recipes_dir"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from transformers import TrainerCallback
import reporting
from finetune_model import detect_dataset_schema


def emit(obj):
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


def _pick_kwarg(fn, preferred: str, fallback: str) -> str:
    params = inspect.signature(fn).parameters
    return preferred if preferred in params else fallback


dataset_path = Path(cfg["dataset_path"])
ext = dataset_path.suffix.lower()
if ext in (".jsonl", ".json"):
    ds = load_dataset("json", data_files=str(dataset_path), split="train")
elif ext == ".parquet":
    ds = load_dataset("parquet", data_files=str(dataset_path), split="train")
else:
    ds = load_dataset("csv", data_files=str(dataset_path), split="train")

if len(ds) == 0:
    raise ValueError("Dataset kosong.")

schema = detect_dataset_schema(dict(ds[0]))
eval_split = float(cfg.get("eval_split", 0.05))
if len(ds) >= 20 and eval_split > 0.0:
    split = ds.train_test_split(test_size=min(0.3, max(0.02, eval_split)), seed=42)
    train_ds, eval_ds = split["train"], split["test"]
else:
    train_ds, eval_ds = ds, None

backend = cfg["backend"]
base_model = cfg["base_model"]
work_dir = Path(cfg["work_dir"])
final_dir = Path(cfg["final_model_dir"])
output_dir = Path(cfg["output_dir"])
work_dir.mkdir(parents=True, exist_ok=True)
final_dir.mkdir(parents=True, exist_ok=True)

metrics = []


class HubEventCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and ("loss" in logs or "eval_loss" in logs):
            entry = {
                "step": int(state.global_step),
                "epoch": round(float(state.epoch or 0.0), 3),
                "train_loss": float(logs["loss"]) if "loss" in logs else None,
                "eval_loss": float(logs["eval_loss"]) if "eval_loss" in logs else None,
            }
            metrics.append(entry)
            pct = 25 + int((state.global_step / max(1, state.max_steps)) * 60)
            emit({"type": "progress", "pct": min(85, pct), "message": f"Step {state.global_step}/{state.max_steps} (loss={entry['train_loss']})"})

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = work_dir / f"checkpoint-{state.global_step}"
        if ckpt_dir.exists():
            emit({"type": "epoch_checkpoint", "epoch": round(float(state.epoch or 0.0), 2), "step": int(state.global_step), "dir": str(ckpt_dir)})


def format_sft_text(example, tokenizer):
    if schema == "messages":
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}
        return {"text": "\n".join(f"{m['role']}: {m['content']}" for m in example["messages"])}
    if schema == "instruction":
        inp = f"\nInput: {example.get('input', '')}" if example.get("input") else ""
        return {"text": f"### Instruction:\n{example['instruction']}{inp}\n\n### Response:\n{example['output']}"}
    if schema == "seq2seq":
        src = example.get("input_text") or example.get("source") or ""
        tgt = example.get("target_text") or example.get("target") or ""
        return {"text": f"{src}\n{tgt}"}
    return {"text": str(example["text"])}


resume_path = cfg.get("resume_ckpt_dir") or None
epochs = int(cfg["epochs"])
lr = float(cfg["learning_rate"])
batch_size = int(cfg["batch_size"])
grad_accum = int(cfg["grad_accum_steps"])
lora_r = int(cfg["lora_r"])
max_seq_len = int(cfg["max_seq_len"])
actual_backend = backend

if backend == "byt5":
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    def tok_seq2seq(batch):
        srcs = batch.get("input_text") or batch.get("source") or batch.get("text")
        tgts = batch.get("target_text") or batch.get("target") or srcs
        model_inputs = tokenizer(srcs, max_length=min(max_seq_len, 512), truncation=True)
        labels = tokenizer(text_target=tgts, max_length=min(max_seq_len, 256), truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tr_tok = train_ds.map(tok_seq2seq, batched=True, remove_columns=train_ds.column_names)
    ev_tok = eval_ds.map(tok_seq2seq, batched=True, remove_columns=eval_ds.column_names) if eval_ds else None

    eval_kw = _pick_kwarg(Seq2SeqTrainingArguments.__init__, "eval_strategy", "evaluation_strategy")
    tok_kw = _pick_kwarg(Seq2SeqTrainer.__init__, "processing_class", "tokenizer")
    args_kwargs = {
        "output_dir": str(work_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "logging_steps": 5,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        eval_kw: "epoch" if ev_tok is not None else "no",
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        "report_to": "none",
    }
    args = Seq2SeqTrainingArguments(**args_kwargs)
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tr_tok,
        eval_dataset=ev_tok,
        **{tok_kw: tokenizer},
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=[HubEventCallback()],
    )
    trainer.train(resume_from_checkpoint=resume_path)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
else:
    model = None
    tokenizer = None
    if backend == "unsloth":
        try:
            from unsloth import FastLanguageModel
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=base_model,
                max_seq_length=max_seq_len,
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_r,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=lora_r,
                lora_dropout=0,
                use_gradient_checkpointing="unsloth",
            )
            actual_backend = "unsloth"
        except Exception:
            actual_backend = "peft"

    if model is None:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if torch.cuda.is_available() else None
        model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map="auto" if torch.cuda.is_available() else None)
        if bnb is not None:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_r * 2, task_type="CAUSAL_LM"))

    from trl import SFTConfig, SFTTrainer

    tr_fmt = train_ds.map(lambda ex: format_sft_text(ex, tokenizer))
    ev_fmt = eval_ds.map(lambda ex: format_sft_text(ex, tokenizer)) if eval_ds else None

    len_kw = _pick_kwarg(SFTConfig.__init__, "max_length", "max_seq_length")
    sft_tok_kw = _pick_kwarg(SFTTrainer.__init__, "processing_class", "tokenizer")
    sft_kwargs = {
        "output_dir": str(work_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        len_kw: max_seq_len,
        "dataset_text_field": "text",
        "logging_steps": 5,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "report_to": "none",
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    }
    sft_args = SFTConfig(**sft_kwargs)
    trainer = SFTTrainer(
        model=model,
        **{sft_tok_kw: tokenizer},
        train_dataset=tr_fmt,
        eval_dataset=ev_fmt,
        args=sft_args,
        callbacks=[HubEventCallback()],
    )
    trainer.train(resume_from_checkpoint=resume_path)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

(final_dir / "adapter_meta.json").write_text(
    json.dumps(
        {
            "base_model": base_model,
            "model_name": cfg["model_name"],
            "backend": actual_backend,
            "dataset_schema": schema,
            "epochs": epochs,
            "lora_r": lora_r,
            "train_rows": len(train_ds),
            "eval_rows": len(eval_ds) if eval_ds else 0,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
(output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# Plot loss curve <= 1.5 MB
fig, ax = plt.subplots(figsize=(8.5, 4.5))
tr_pts = [(m["step"], m["train_loss"]) for m in metrics if m.get("train_loss") is not None]
ev_pts = [(m["step"], m["eval_loss"]) for m in metrics if m.get("eval_loss") is not None]
if tr_pts:
    ax.plot([s for s, _ in tr_pts], [l for _, l in tr_pts], label="Train Loss", color="#2563eb", linewidth=2)
if ev_pts:
    ax.plot([s for s, _ in ev_pts], [l for _, l in ev_pts], label="Eval Loss", color="#dc2626", marker="o", linewidth=1.8)
ax.set_title(f"Fine-Tuning Loss Curve — {cfg['model_name']} ({actual_backend})")
ax.set_xlabel("Step")
ax.set_ylabel("Loss")
ax.grid(alpha=0.3)
if tr_pts or ev_pts:
    ax.legend()
fig.tight_layout()
reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")
'''


def run(ctx: Any) -> None:
    base_model = str(ctx.params.get("base_model") or "").strip()
    if not base_model:
        raise ValueError("Parameter 'base_model' wajib diisi untuk finetune_model.")
    model_name = validate_model_name(str(ctx.params.get("model_name") or ""))
    backend = resolve_backend(base_model, str(ctx.params.get("backend") or "auto"))
    epochs = max(1, min(20, int(ctx.params.get("epochs") or 3)))
    learning_rate = float(ctx.params.get("learning_rate") or 2e-4)
    batch_size = max(1, min(64, int(ctx.params.get("batch_size") or 2)))
    grad_accum_steps = max(1, min(64, int(ctx.params.get("grad_accum_steps") or 4)))
    lora_r = max(4, min(128, int(ctx.params.get("lora_r") or 16)))
    max_seq_len = max(128, min(8192, int(ctx.params.get("max_seq_len") or 2048)))
    eval_split = max(0.0, min(0.3, float(ctx.params.get("eval_split", 0.05))))
    overwrite = bool(ctx.params.get("overwrite", False))
    allow_cpu_smoke = bool(ctx.params.get("allow_cpu_smoke", False))

    if not allow_cpu_smoke and not has_cuda_gpu():
        raise RuntimeError(
            "finetune_model memerlukan GPU CUDA (L4 atau A100). Ubah gpu_profile ke 'l4' atau 'a100'."
        )

    dataset_path = _discover_dataset(ctx.input_dir)
    if ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    model_folder_id: Optional[str] = None
    is_resume = bool(ctx.checkpoint.get("checkpoint_archive"))
    if ctx.drive_io and ctx.drive_io.drive_folder_ids.get("models"):
        model_folder_id = ctx.drive_io.ensure_subfolder(
            ctx.drive_io.drive_folder_ids["models"], model_name
        )
        if not is_resume and not overwrite:
            existing = ctx.drive_io.list_files(model_folder_id, page_size=5)
            if existing:
                raise FileExistsError(
                    f"Folder Drive:/Colab-Hub/models/{model_name}/ sudah berisi file ({len(existing)}+). "
                    f"Gunakan model_name baru atau setel overwrite=true untuk menimpa."
                )

    ctx.report_progress(12, f"Menyiapkan environment uv untuk fine-tuning ({backend})...")
    constraints = Path("/tmp/colab_hub/recipes/constraints/finetune_model.txt")
    pkgs = ["datasets", "peft", "trl", "accelerate", "bitsandbytes", "transformers", "sentencepiece", "matplotlib"]
    if backend == "unsloth":
        pkgs.append("unsloth")
    py_bin = ensure_recipe_venv(
        "finetune_model",
        packages=pkgs,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    ckpt_archive_name = f"_ckpt_latest{ctx.drive_io.archive_ext if ctx.drive_io else '.tar.gz'}"

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        work_dir = tdir / "train_work"
        final_model_dir = tdir / "final_model"
        resume_ckpt_dir: Optional[Path] = None

        if is_resume and ctx.drive_io and ctx.drive_io.drive_folder_ids.get("job_output"):
            arch_name = str(ctx.checkpoint["checkpoint_archive"])
            matches = ctx.drive_io.list_files(
                ctx.drive_io.drive_folder_ids["job_output"], name_equals=arch_name, page_size=1
            )
            if matches:
                ctx.report_progress(18, f"Memulihkan checkpoint training ({arch_name})...")
                local_arch = tdir / arch_name
                ctx.drive_io.download_file(matches[0]["id"], local_arch)
                resume_ckpt_dir = tdir / "resume_ckpt"
                ctx.drive_io._extract_archive(local_arch, resume_ckpt_dir)

        worker_py = tdir / "train_worker.py"
        cfg_json = tdir / "train_cfg.json"
        worker_py.write_text(_TRAIN_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
                    "recipes_dir": str(Path(__file__).resolve().parent),
                    "dataset_path": str(dataset_path),
                    "base_model": base_model,
                    "model_name": model_name,
                    "backend": backend,
                    "epochs": epochs,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "lora_r": lora_r,
                    "max_seq_len": max_seq_len,
                    "eval_split": eval_split,
                    "work_dir": str(work_dir),
                    "final_model_dir": str(final_model_dir),
                    "output_dir": str(ctx.output_dir),
                    "resume_ckpt_dir": str(resume_ckpt_dir) if resume_ckpt_dir else None,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        ctx.report_progress(22, f"Memulai fine-tuning {base_model} -> models/{model_name}/...")
        proc = subprocess.Popen(
            [str(py_bin), str(worker_py), str(cfg_json)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        assert proc.stdout is not None
        tail_lines: List[str] = []
        for line in proc.stdout:
            if not line.startswith(EVENT_PREFIX):
                stripped = line.rstrip()
                if stripped:
                    tail_lines.append(stripped)
                    if len(tail_lines) > 40:
                        tail_lines.pop(0)
                continue
            try:
                ev = json.loads(line[len(EVENT_PREFIX) :].strip())
            except Exception:
                continue
            ev_type = ev.get("type")
            if ev_type == "progress":
                ctx.report_progress(ev.get("pct"), str(ev.get("message") or "Training..."))
            elif ev_type == "epoch_checkpoint":
                ckpt_dir = Path(str(ev.get("dir") or ""))
                if ckpt_dir.exists() and ctx.drive_io and ctx.drive_io.drive_folder_ids.get("job_output"):
                    job_out_id = ctx.drive_io.drive_folder_ids["job_output"]
                    local_tar = tdir / ckpt_archive_name
                    ctx.drive_io._compress_dir(ckpt_dir, local_tar)
                    uploaded_ckpt = ctx.drive_io.upload_file_resumable(
                        local_tar, parent_id=job_out_id, name=ckpt_archive_name
                    )
                    new_ckpt_id = str(uploaded_ckpt["id"])
                    for old in ctx.drive_io.list_files(job_out_id, name_equals=ckpt_archive_name, page_size=10):
                        if str(old.get("id")) != new_ckpt_id:
                            ctx.drive_io.delete_file(str(old["id"]))
                    ctx.save_checkpoint(
                        {
                            "last_checkpoint_step": ev.get("step"),
                            "last_epoch": ev.get("epoch"),
                            "checkpoint_archive": ckpt_archive_name,
                        }
                    )

        rc = proc.wait()
        if rc != 0:
            diag = "\n".join(tail_lines[-20:])
            raise RuntimeError(f"Training subprocess gagal dengan exit code {rc}.\n{diag}" if diag else f"Training subprocess gagal dengan exit code {rc}.")

        uploaded_model_files: List[Dict[str, Any]] = []
        if ctx.drive_io and model_folder_id and final_model_dir.exists():
            ctx.report_progress(88, f"Mengunggah final adapter ke Drive:/Colab-Hub/models/{model_name}/...")
            uploaded_model_files = ctx.drive_io.upload_dir_to_folder(
                final_model_dir, parent_id=model_folder_id, replace_existing=overwrite
            )
            # Clean up temporary epoch checkpoint tarballs from job_output
            job_out_id = ctx.drive_io.drive_folder_ids.get("job_output")
            if job_out_id:
                for tmp_item in ctx.drive_io.list_files(job_out_id, name_equals=ckpt_archive_name, page_size=10):
                    ctx.drive_io.delete_file(str(tmp_item["id"]))

    metrics_path = ctx.output_dir / "training_metrics.json"
    metrics_list = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else []
    final_loss = next((m.get("train_loss") for m in reversed(metrics_list) if m.get("train_loss") is not None), "n/a")
    model_url = f"https://drive.google.com/drive/folders/{model_folder_id}" if model_folder_id else f"Drive:/Colab-Hub/models/{model_name}/"

    write_summary_markdown(
        ctx.output_dir,
        title=f"Fine-Tuning Summary — {model_name}",
        metadata={
            "base_model": base_model,
            "model_name": model_name,
            "backend": backend,
            "epochs": epochs,
            "lora_r": lora_r,
            "final_train_loss": final_loss,
            "uploaded_model_files": len(uploaded_model_files),
            "drive_model_folder": model_url,
        },
        highlights=[
            f"Fine-tuned `{base_model}` -> saved adapter & tokenizer to `{model_url}` ({len(uploaded_model_files)} files).",
            f"Final recorded train_loss: `{final_loss}` across {len(metrics_list)} logged step(s).",
            f"Compatible with `lab_arudh_stylometry` via `arudh_model: \"drive:{model_name}\"` (for ByT5 checkpoints).",
        ],
    )
    ctx.report_progress(92, f"Fine-tuning {model_name} selesai.")
