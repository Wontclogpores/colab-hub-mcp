"""Wave 1 Recipe: One-time Day-0 initializer for Drive:/Colab-Hub/ and atomic .tar.zst cache warming."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "bootstrap_hub",
    "zone": "ai",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

OPENITI_METADATA_URL = (
    "https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/master/output/OpenITI_Github_clone_metadata_light.csv"
)

# Registry of warmable .tar.zst cache bundles synced to Drive:/Colab-Hub/cache/
WARM_CACHE_SPECS: Dict[str, Dict[str, Any]] = {
    "whisper": {
        "bundle": "audio_whisper",
        "kind": "hf_repo",
        "repo_id": "Systran/faster-whisper-large-v3-turbo",
        "packages": ["huggingface_hub"],
    },
    "surya": {
        "bundle": "vision_surya",
        "kind": "surya_datalab",
        # surya-ocr>=0.14.0,<0.18.0 fetches checkpoints from Datalab S3 into MODEL_CACHE_DIR (surya_models/)
        "model_cache_subdir": "surya_models",
        "constraints": "ocr.txt",
        "packages": ["surya-ocr", "pillow"],
    },
    "qwen25_vl_4bit": {
        "bundle": "vision_qwen25_vl_4bit",
        "kind": "hf_repo",
        "repo_id": "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
        "packages": ["huggingface_hub"],
    },
    "qwen25_omni_7b": {
        "bundle": "vision_qwen25_omni_7b",
        "kind": "hf_repo",
        "repo_id": "Qwen/Qwen2.5-Omni-7B",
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
    "musicgen_small": {
        "bundle": "audio_musicgen_small",
        "kind": "hf_repo",
        "repo_id": "facebook/musicgen-small",
        "packages": ["huggingface_hub"],
    },
    "bge_m3": {
        "bundle": "bge-m3",
        "kind": "hf_repo",
        "repo_id": "BAAI/bge-m3",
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
    """Download one or more Hugging Face repos into an isolated HF_HOME directory."""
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
    env = dict(os.environ)
    env["HF_HOME"] = str(target_dir)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    subprocess.run(
        [str(py_bin), "-c", script, str(target_dir / "hub"), *repo_ids],
        env=env,
        check=True,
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
    subprocess.run([str(py_bin), "-c", script], env=env, check=True)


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
    fetch_openiti = bool(ctx.params.get("fetch_openiti_meta", False))

    report: Dict[str, Any] = {
        "drive_folder_ids": folders,
        "warmed_caches": [],
        "cache_details": {},
        "openiti_metadata_saved": False,
    }

    if fetch_openiti:
        ctx.report_progress(35, "Mengunduh katalog metadata OpenITI (korpus Arab klasik)...")
        dst = ctx.output_dir / "OpenITI_metadata_light.csv"
        try:
            with urllib.request.urlopen(OPENITI_METADATA_URL, timeout=60) as resp:
                dst.write_bytes(resp.read())
            # Also upload a copy into Drive:/Colab-Hub/corpora/
            if folders.get("corpora"):
                ctx.drive_io.upload_file_resumable(
                    dst,
                    parent_id=folders["corpora"],
                    name="OpenITI_metadata_light.csv",
                    mime_type="text/csv",
                )
            report["openiti_metadata_saved"] = True
        except Exception as exc:
            report["openiti_metadata_error"] = str(exc)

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
        + ("\n".join(cache_lines) + "\n" if cache_lines else "")
        + f"- OpenITI metadata fetched: `{report['openiti_metadata_saved']}`\n",
        encoding="utf-8",
    )
    ctx.report_progress(90, "Bootstrap Colab-Hub selesai.")
