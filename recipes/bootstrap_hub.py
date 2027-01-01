"""Wave 1 Recipe: One-time Day-0 initializer for Drive:/Colab-Hub/ and atomic .tar.zst cache warming."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from drive_io import HF_MODEL_MIN_BYTES, build_isolated_hf_env, measure_hf_payload_bytes
from uv_env import ensure_recipe_venv, run_worker_subprocess

RECIPE_META = {
    "name": "bootstrap_hub",
    "zone": "ai",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

# Registry of warmable .tar.zst cache bundles synced to Drive:/Colab-Hub/cache/
# Single-choice modern stack (retired monolithic/legacy bundles removed).
WARM_CACHE_SPECS: Dict[str, Dict[str, Any]] = {
    "cohere_transcribe": {
        "bundle": "audio_cohere_transcribe2",
        "kind": "hf_repo",
        "repo_id": "CohereLabs/cohere-transcribe-2.0",
        "packages": ["huggingface_hub"],
    },
    "surya": {
        "bundle": "vision_surya",
        "kind": "surya_datalab",
        # surya-ocr>=0.14.0,<0.18.0 fetches checkpoints from Datalab S3 into MODEL_CACHE_DIR (for video_multimodal_intel slides_ocr)
        "model_cache_subdir": "surya_models",
        "constraints": "ocr.txt",
        "packages": ["surya-ocr", "pillow"],
    },
    "waraqa": {
        "bundle": "ocr_waraqa",
        "kind": "hf_repo",
        "repo_id": "ieasybooks-org/waraqa",
        "packages": ["huggingface_hub"],
    },
    "nuqta": {
        "bundle": "ocr_nuqta",
        "kind": "hf_repo",
        "repo_id": "SalahALHaismawi/Nuqta-Arabic-OCR-4B",
        "packages": ["huggingface_hub"],
    },
    "qwen3_vl_8b": {
        "bundle": "vision_qwen3_vl_8b",
        "kind": "hf_repo",
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "packages": ["huggingface_hub"],
    },
    "vllm_env": {
        "bundle": "vllm_env",
        "kind": "uv_venv",
        "constraints": "vllm.txt",
        "packages": ["vllm", "pydantic", "huggingface_hub", "jsonschema"],
    },
    "hyperframes_env": {
        "bundle": "hyperframes_env",
        "kind": "node_env",
        "cli_version": "0.10.18",
    },
    "tts_fireredtts3": {
        "bundle": "tts_fireredtts3",
        "kind": "fireredtts3",
        "repo_id": "FireRedTeam/FireRedTTS3",
        "git_repo": "https://github.com/FireRedTeam/FireRedTTS3.git",
        "fasttext_url": "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz",
        "packages": ["huggingface_hub"],
    },
    "ace_step": {
        "bundle": "audio_ace_step15",
        "kind": "ace_step",
        "repo_id": "ACE-Music/Ace-Step1.5",
        "git_repo": "https://github.com/ACE-Music/ACE-Step-1.5.git",
        "packages": ["huggingface_hub"],
    },
    "qwen3_embedding_4b": {
        "bundle": "qwen3-embedding-4b",
        "kind": "hf_repo",
        "repo_id": "Qwen/Qwen3-Embedding-4B",
        "packages": ["huggingface_hub"],
    },
    "qwen3_reranker_4b": {
        "bundle": "qwen3-reranker-4b",
        "kind": "hf_repo",
        "repo_id": "Qwen/Qwen3-Reranker-4B",
        "packages": ["huggingface_hub"],
    },
    "camelbert_ca": {
        "bundle": "camelbert-ca",
        "kind": "hf_repo",
        "repo_id": "CAMeL-Lab/bert-base-arabic-camelbert-ca",
        "packages": ["huggingface_hub"],
    },
}


def _warm_hf_repos(
    cache_name: str,
    repo_ids: List[str],
    target_dir: Path,
    hf_token: str = "",
) -> None:
    """Download one or more Hugging Face repos into an isolated HF_HUB_CACHE directory."""
    py_bin = ensure_recipe_venv(
        f"bootstrap_{cache_name}",
        packages=["huggingface_hub"],
        system_site_packages=True,
    )
    script = (
        "import os, sys\n"
        "from huggingface_hub import snapshot_download\n"
        "cache_root = sys.argv[1]\n"
        "repos = sys.argv[2:]\n"
        "tok = os.environ.get('HF_TOKEN') or None\n"
        "for rid in repos:\n"
        "    snapshot_download(repo_id=rid, cache_dir=cache_root, token=tok)\n"
    )
    env = build_isolated_hf_env(target_dir, hf_token=hf_token)
    run_worker_subprocess(
        [str(py_bin), "-c", script, str(target_dir / "hub"), *repo_ids],
        env=env,
        label=f"bootstrap_hub hf_repos ({cache_name})",
        stderr_tail_lines=40,
    )


def _warm_surya_models(
    cache_name: str,
    target_dir: Path,
    hf_token: str = "",
) -> None:
    """Warm Surya >=0.14,<0.18 checkpoints via official Surya predictors into MODEL_CACHE_DIR (Datalab S3)."""
    constraints = Path("/tmp/colab_hub/recipes/constraints/ocr.txt")
    if not constraints.exists():
        constraints = Path(__file__).resolve().parent / "constraints" / "ocr.txt"

    py_bin = ensure_recipe_venv(
        f"bootstrap_{cache_name}",
        packages=["surya-ocr", "pillow"],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )
    surya_cache = target_dir / "surya_models"
    surya_cache.mkdir(parents=True, exist_ok=True)
    script = (
        "import inspect\n"
        "from surya.detection import DetectionPredictor\n"
        "from surya.recognition import RecognitionPredictor\n"
        "DetectionPredictor()\n"
        "rec_sig = inspect.signature(RecognitionPredictor.__init__)\n"
        "if 'foundation_predictor' in rec_sig.parameters:\n"
        "    from surya.foundation import FoundationPredictor\n"
        "    RecognitionPredictor(FoundationPredictor())\n"
        "else:\n"
        "    RecognitionPredictor()\n"
    )
    env = dict(os.environ)
    env["HF_HOME"] = str(target_dir)
    env["MODEL_CACHE_DIR"] = str(surya_cache)
    env.setdefault("TORCH_DEVICE", "cpu")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    run_worker_subprocess(
        [str(py_bin), "-c", script],
        env=env,
        label=f"bootstrap_hub surya ({cache_name})",
        stderr_tail_lines=40,
    )


def _warm_uv_venv(
    cache_name: str,
    spec: Dict[str, Any],
    target_dir: Path,
) -> None:
    """Build an isolated uv venv inside target_dir for atomic .tar.zst caching (e.g. vllm_env -> /tmp/venv_vllm)."""
    constraints_name = str(spec.get("constraints") or "")
    constraints: Path | None = None
    if constraints_name:
        for cand in (
            Path("/tmp/colab_hub/recipes/constraints") / constraints_name,
            Path(__file__).resolve().parent / "constraints" / constraints_name,
        ):
            if cand.exists():
                constraints = cand
                break
    ensure_recipe_venv(
        target_dir.name,
        packages=list(spec.get("packages") or []),
        constraints_path=constraints,
        system_site_packages=False,
        venv_root=target_dir.parent,
    )


def _warm_node_env(
    spec: Dict[str, Any],
    target_dir: Path,
) -> None:
    """Warm Node.js 22+, pinned HyperFrames CLI, and chrome-headless-shell into target_dir."""
    from node_env import DEFAULT_HYPERFRAMES_VERSION, ensure_hyperframes_env

    cli_version = str(spec.get("cli_version") or DEFAULT_HYPERFRAMES_VERSION)
    ensure_hyperframes_env(
        drive_io=None,
        env_dir=target_dir,
        cli_version=cli_version,
        upload_on_miss=False,
    )


def _warm_fireredtts3(
    cache_name: str,
    spec: Dict[str, Any],
    target_dir: Path,
    hf_token: str = "",
) -> None:
    """Clone FireRedTTS3 source repo and download model weights + FastText lid.176.ftz into target_dir."""
    git_repo = str(spec.get("git_repo") or "https://github.com/FireRedTeam/FireRedTTS3.git")
    repo_dir = target_dir / "repo"
    if not (repo_dir / "fireredtts3").is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", git_repo, str(repo_dir)],
            check=True,
        )

    repo_id = str(spec.get("repo_id") or "FireRedTeam/FireRedTTS3")
    pretrained_dir = target_dir / "pretrained_models"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    py_bin = ensure_recipe_venv(
        f"bootstrap_{cache_name}",
        packages=["huggingface_hub"],
        system_site_packages=True,
    )
    dl_script = (
        "import os, sys\n"
        "from huggingface_hub import snapshot_download\n"
        "repo_id, local_dir = sys.argv[1], sys.argv[2]\n"
        "tok = os.environ.get('HF_TOKEN') or None\n"
        "snapshot_download(repo_id=repo_id, local_dir=local_dir, token=tok)\n"
    )
    env = dict(os.environ)
    env["HF_HOME"] = str(target_dir)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    subprocess.run(
        [str(py_bin), "-c", dl_script, repo_id, str(pretrained_dir)],
        env=env,
        check=True,
    )

    ft_url = str(
        spec.get("fasttext_url")
        or "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
    )
    ft_dst = target_dir / "fasttext" / "lid.176.ftz"
    ft_dst.parent.mkdir(parents=True, exist_ok=True)
    if not ft_dst.exists():
        req = urllib.request.Request(ft_url, headers={"User-Agent": "ColabHubRunner/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            ft_dst.write_bytes(resp.read())


def _warm_ace_step(
    cache_name: str,
    spec: Dict[str, Any],
    target_dir: Path,
    hf_token: str = "",
) -> None:
    """Clone ACE-Step 1.5 source repo and download ACE-Music/Ace-Step1.5 checkpoints into target_dir."""
    git_repo = str(spec.get("git_repo") or "https://github.com/ACE-Music/ACE-Step-1.5.git")
    repo_dir = target_dir / "repo"
    if not (repo_dir / "acestep").is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", git_repo, str(repo_dir)], check=True)

    repo_id = str(spec.get("repo_id") or "ACE-Music/Ace-Step1.5")
    ckpt_dir = target_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    py_bin = ensure_recipe_venv(
        f"bootstrap_{cache_name}",
        packages=["huggingface_hub"],
        system_site_packages=True,
    )
    dl_script = (
        "import os, sys\n"
        "from huggingface_hub import snapshot_download\n"
        "repo_id, local_dir = sys.argv[1], sys.argv[2]\n"
        "tok = os.environ.get('HF_TOKEN') or None\n"
        "snapshot_download(repo_id=repo_id, local_dir=local_dir, token=tok)\n"
    )
    env = build_isolated_hf_env(target_dir, hf_token=hf_token)
    run_worker_subprocess(
        [str(py_bin), "-c", dl_script, repo_id, str(ckpt_dir)],
        env=env,
        label=f"bootstrap_hub ace_step ({cache_name})",
        stderr_tail_lines=40,
    )


def warm_named_cache(ctx: Any, name: str) -> Dict[str, Any]:
    """Warm a single named cache into local cache_dir and upload atomic .tar.zst bundle to Drive when supported."""
    key = name.strip().lower()
    sub = ctx.cache_dir / key
    sub.mkdir(parents=True, exist_ok=True)

    spec = WARM_CACHE_SPECS.get(key)
    if not spec:
        return {"name": name, "bundle": None, "status": "dir_prepared"}

    bundle = str(spec["bundle"])
    drive_io = ctx.drive_io
    has_sync = hasattr(drive_io, "sync_cache_bundle") and hasattr(drive_io, "upload_cache_bundle_atomic")
    archive_ext = getattr(drive_io, "archive_ext", ".tar.zst")

    if has_sync and drive_io.sync_cache_bundle(bundle, sub):
        min_bytes = HF_MODEL_MIN_BYTES.get(bundle, 0)
        if min_bytes > 0:
            payload_bytes, has_weights = measure_hf_payload_bytes(sub)
            if payload_bytes >= min_bytes and has_weights:
                return {
                    "name": name,
                    "bundle": f"{bundle}{archive_ext}",
                    "status": "already_cached",
                }
            # Corrupt/undersized Drive archive (e.g. legacy empty camelbert-ca): rebuild cleanly
            import shutil

            shutil.rmtree(sub, ignore_errors=True)
            sub.mkdir(parents=True, exist_ok=True)
        else:
            return {
                "name": name,
                "bundle": f"{bundle}{archive_ext}",
                "status": "already_cached",
            }

    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    if spec.get("kind") == "surya_datalab":
        _warm_surya_models(key, sub, hf_token=hf_token)
    elif spec.get("kind") == "uv_venv":
        _warm_uv_venv(key, spec, sub)
    elif spec.get("kind") == "node_env":
        _warm_node_env(spec, sub)
    elif spec.get("kind") == "fireredtts3":
        _warm_fireredtts3(key, spec, sub, hf_token=hf_token)
    elif spec.get("kind") == "ace_step":
        _warm_ace_step(key, spec, sub, hf_token=hf_token)
    else:
        repo_ids = list(spec.get("repo_ids") or ([spec["repo_id"]] if spec.get("repo_id") else []))
        _warm_hf_repos(key, repo_ids, sub, hf_token=hf_token)

    uploaded_id = None
    if has_sync:
        upload_fn = drive_io.upload_cache_bundle_atomic
        if "on_heartbeat" in inspect.signature(upload_fn).parameters:
            uploaded_id = upload_fn(
                bundle,
                sub,
                on_heartbeat=lambda msg: ctx.report_progress(75, msg, "info"),
            )
        else:
            uploaded_id = upload_fn(bundle, sub)

    return {
        "name": name,
        "bundle": f"{bundle}{archive_ext}",
        "status": "warmed_and_uploaded" if uploaded_id else "warmed_local",
        "drive_id": uploaded_id,
    }


def run(ctx: Any) -> None:
    ctx.report_progress(10, "Memverifikasi struktur direktori Colab-Hub di Google Drive...")
    folders = dict(ctx.drive_io.drive_folder_ids)
    # Ensure first-class HyperFrames Drive trees (assets/ & video_projects/) exist
    if hasattr(ctx.drive_io, "ensure_assets_tree") and folders.get("root"):
        try:
            assets_tree = ctx.drive_io.ensure_assets_tree()
            folders["assets"] = assets_tree.get("assets", folders.get("assets", ""))
            folders["assets_subfolders"] = sorted(k for k in assets_tree.keys() if k != "assets")
        except Exception as exc:
            folders["assets_error"] = str(exc)
    if hasattr(ctx.drive_io, "ensure_subfolder") and folders.get("root"):
        try:
            vp_id = folders.get("video_projects") or ctx.drive_io.ensure_subfolder(
                folders["root"], "video_projects"
            )
            folders["video_projects"] = vp_id
            ctx.drive_io.drive_folder_ids["video_projects"] = vp_id
        except Exception as exc:
            folders["video_projects_error"] = str(exc)
    warm_caches: List[str] = list(ctx.params.get("warm_caches") or [])

    report: Dict[str, Any] = {
        "drive_folder_ids": folders,
        "warmed_caches": [],
        "cache_details": {},
    }

    if warm_caches:
        total = max(1, len(warm_caches))
        for idx, name in enumerate(warm_caches):
            pct = 45 + int((idx / total) * 40)
            ctx.report_progress(pct, f"Memanaskan cache '{name}' ({idx + 1}/{total})...")
            try:
                detail = warm_named_cache(ctx, str(name))
                report["warmed_caches"].append(name)
                report["cache_details"][name] = detail
            except Exception as exc:
                report["cache_details"][name] = {"name": name, "status": "error", "error": str(exc)}

    (ctx.output_dir / "bootstrap_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cache_lines = [
        f"  - `{k}`: `{v.get('status')}`" + (f" (`{v.get('bundle')}`)" if v.get("bundle") else "")
        for k, v in report["cache_details"].items()
    ]
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        "# Colab-Hub Bootstrap Report\n\n"
        f"- Verified Drive folders: `{', '.join(sorted(folders.keys()))}`\n"
        f"- Warmed caches: `{', '.join(report['warmed_caches']) or 'none'}`\n"
        + ("\n".join(cache_lines) + "\n" if cache_lines else ""),
        encoding="utf-8",
    )
    ctx.report_progress(90, "Bootstrap Colab-Hub selesai.")
