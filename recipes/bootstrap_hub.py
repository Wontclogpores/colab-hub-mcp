"""Wave 1 Recipe: One-time Day-0 initializer for Drive:/Colab-Hub/ and atomic .tar.zst cache warming."""

from __future__ import annotations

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
        "kind": "surya",
        "repo_ids": [
            "vikp/surya_det3",
            "vikp/surya_rec2",
        ],
        "packages": ["huggingface_hub"],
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

    repo_ids = list(spec.get("repo_ids") or ([spec["repo_id"]] if spec.get("repo_id") else []))
    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    _warm_hf_repos(key, repo_ids, sub, hf_token=hf_token)

    uploaded_id = None
    if has_sync:
        uploaded_id = drive_io.upload_cache_bundle_atomic(bundle, sub)

    return {
        "name": name,
        "bundle": f"{bundle}{archive_ext}",
        "status": "warmed_and_uploaded" if uploaded_id else "warmed_local",
        "drive_id": uploaded_id,
    }


def run(ctx: Any) -> None:
    ctx.report_progress(10, "Memverifikasi struktur direktori Colab-Hub di Google Drive...")
    folders = dict(ctx.drive_io.drive_folder_ids)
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
