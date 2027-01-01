"""Isolated GPU BGM synthesis worker (ACE-Music/Ace-Step1.5) for hyperframes_render Stage 0.

Protocol:
    python runner/workers/ace_step_bgm_worker.py <config.json>
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

ACE_STEP_REPO_ID = "ACE-Music/Ace-Step1.5"
ACE_STEP_GIT_URL = "https://github.com/ACE-Music/ACE-Step-1.5.git"


def emit(obj: Dict[str, Any]) -> None:
    print("@@COLAB_HUB_EVENT " + json.dumps(obj, ensure_ascii=False), flush=True)


def _ensure_ace_step_assets(cache_dir: Path, repo_id: str, git_url: str, hf_token: str) -> tuple[Path, Path]:
    repo_dir = cache_dir / "repo"
    ckpt_dir = cache_dir / "checkpoints"
    hub_dir = cache_dir / "hub"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hub_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ.pop("TRANSFORMERS_CACHE", None)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    if not (repo_dir / "acestep").is_dir():
        emit({"stage": "ace_step_clone", "message": f"Mengkloning repo ACE-Step 1.5 ({git_url})..."})
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", git_url, str(repo_dir)], check=True)

    has_ckpt = any(ckpt_dir.rglob("*.safetensors")) or any(ckpt_dir.rglob("*.bin"))
    if not has_ckpt:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        emit({"stage": "ace_step_download", "message": f"Mengunduh bobot {repo_id}..."})
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(ckpt_dir),
            token=hf_token or None,
        )
    repo_ckpt_link = repo_dir / "checkpoints"
    if not repo_ckpt_link.exists() and not repo_ckpt_link.is_symlink():
        try:
            repo_ckpt_link.symlink_to(ckpt_dir, target_is_directory=True)
        except OSError:
            pass
    return repo_dir, ckpt_dir


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    out_wav = Path(cfg["out_wav"])
    cache_dir = Path(cfg["cache_dir"])
    prompt = str(cfg.get("prompt") or "ambient cinematic instrumental background music, gentle warm pads, no vocals").strip()
    duration_sec = max(5.0, min(240.0, float(cfg.get("duration_sec") or 30.0)))
    bpm = cfg.get("bpm")
    seed = cfg.get("seed")
    repo_id = str(cfg.get("model") or ACE_STEP_REPO_ID).strip()
    git_url = str(cfg.get("git_repo") or ACE_STEP_GIT_URL).strip()
    hf_token = str(os.environ.get("HF_TOKEN") or cfg.get("hf_token") or "")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    repo_dir, ckpt_dir = _ensure_ace_step_assets(cache_dir, repo_id, git_url, hf_token)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    import torch  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emit({"stage": "ace_step_load", "message": f"Memuat ACE-Step 1.5 ({repo_id}) di {device}..."})

    from acestep.handler import AceStepHandler  # type: ignore[import-not-found]
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore[import-not-found]

    dit_handler = AceStepHandler()
    llm_handler = None
    try:
        from acestep.llm_inference import LLMHandler  # type: ignore[import-not-found]

        llm_handler = LLMHandler()
        llm_handler.initialize(
            checkpoint_dir=str(ckpt_dir),
            lm_model_path="acestep-5Hz-lm-0.6B",
            backend="pt",
            device=device,
        )
    except Exception:
        llm_handler = None

    dit_handler.initialize_service(
        project_root=str(repo_dir),
        config_path="acestep-v15-turbo",
        device=device,
    )

    gen_kwargs: Dict[str, Any] = {
        "caption": prompt,
        "lyrics": "[Instrumental]",
        "duration": int(round(duration_sec)),
    }
    if bpm is not None:
        gen_kwargs["bpm"] = int(bpm)
    if seed is not None:
        gen_kwargs["seed"] = int(seed)

    params = GenerationParams(**gen_kwargs)
    gen_cfg = GenerationConfig(batch_size=1, audio_format="wav")
    tmp_out_dir = out_wav.parent / "_ace_step_out"
    tmp_out_dir.mkdir(parents=True, exist_ok=True)

    try:
        emit({"stage": "ace_step_generate", "message": f"Mensintesis BGM ACE-Step 1.5 ({duration_sec:.1f}s)..."})
        result = generate_music(
            dit_handler=dit_handler,
            llm_handler=llm_handler,
            params=params,
            config=gen_cfg,
            save_dir=str(tmp_out_dir),
        )
        if not getattr(result, "success", False) or not getattr(result, "audios", None):
            raise RuntimeError(f"ACE-Step 1.5 gagal menghasilkan audio: {getattr(result, 'error', 'unknown error')}")

        first_audio = result.audios[0]
        audio_path = Path(first_audio["path"] if isinstance(first_audio, dict) else str(first_audio))
        if not audio_path.is_file():
            raise FileNotFoundError(f"File output ACE-Step 1.5 tidak ditemukan: {audio_path}")
        shutil.copy2(audio_path, out_wav)
        emit({"stage": "ace_step_done", "out_wav": str(out_wav), "model": repo_id, "duration_sec": duration_sec})
    finally:
        shutil.rmtree(tmp_out_dir, ignore_errors=True)
        del dit_handler
        if llm_handler is not None:
            del llm_handler
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
