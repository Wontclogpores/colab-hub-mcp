"""Wave 1 Recipe: Isolated custom_script escape hatch (zero Worker secrets in subprocess env)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "custom_script",
    "zone": "ai",
    "wave": 1,
    "default_gpu_profile": "cpu",
}

STRIPPED_SECRET_ENV_KEYS = {
    "JOB_SECRET",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_WEBHOOK_SECRET",
    "ADMIN_SECRET",
    "MCP_PATH_SECRET",
    "GOOGLE_CLIENT_SECRET",
    "GITHUB_TOKEN",
    "REFRESH_TOKEN",
}

CANONICAL_INPUT_DIR: Optional[Path] = Path("/tmp/job_input") if os.name == "posix" else None
CANONICAL_OUTPUT_DIR: Optional[Path] = Path("/tmp/job_output") if os.name == "posix" else None


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _ensure_canonical_dir(alias_dir: Optional[Path], target_dir: Path, *, mirror_existing: bool = False) -> None:
    """Ensure canonical /tmp/job_input or /tmp/job_output points to target_dir (symlink with copy fallback)."""
    if alias_dir is None:
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    if _same_path(alias_dir, target_dir):
        return
    try:
        if alias_dir.is_symlink() or alias_dir.is_file():
            alias_dir.unlink()
        elif alias_dir.is_dir():
            shutil.rmtree(alias_dir, ignore_errors=True)
        alias_dir.symlink_to(target_dir, target_is_directory=True)
        return
    except OSError:
        pass

    # Fallback when symlink creation is unavailable (e.g. non-elevated Windows): use a real dir
    alias_dir.mkdir(parents=True, exist_ok=True)
    if mirror_existing:
        _sync_dir_into(target_dir, alias_dir)


def _sync_dir_into(src_dir: Optional[Path], dst_dir: Path) -> int:
    """Sync files from canonical /tmp/job_output into ctx.output_dir before summary/upload."""
    if src_dir is None or not src_dir.exists() or not src_dir.is_dir():
        return 0
    if _same_path(src_dir, dst_dir):
        return 0
    copied = 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(src_dir.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_dir)
        dst_file = dst_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if not dst_file.exists() or src_file.stat().st_mtime_ns > dst_file.stat().st_mtime_ns:
            shutil.copy2(src_file, dst_file)
            copied += 1
    return copied


def run(ctx: Any) -> None:
    code = str(ctx.params.get("custom_code") or "")
    if not code.strip():
        raise ValueError("custom_script memerlukan parameter custom_code.")

    ctx.input_dir.mkdir(parents=True, exist_ok=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_canonical_dir(CANONICAL_INPUT_DIR, ctx.input_dir, mirror_existing=True)
    _ensure_canonical_dir(CANONICAL_OUTPUT_DIR, ctx.output_dir, mirror_existing=False)

    pip_packages: List[str] = list(ctx.params.get("pip_packages") or [])
    py_exec = sys.executable
    if pip_packages:
        ctx.report_progress(15, f"Memasang paket Python: {', '.join(pip_packages[:6])}...")
        py_exec = str(
            ensure_recipe_venv("custom_script", packages=pip_packages, system_site_packages=True)
        )

    # Build sanitized environment with zero Worker secrets
    clean_env = {k: v for k, v in os.environ.items() if k not in STRIPPED_SECRET_ENV_KEYS}
    clean_env["JOB_ID"] = ctx.job_id
    clean_env["JOB_INPUT_DIR"] = str(ctx.input_dir)
    clean_env["JOB_OUTPUT_DIR"] = str(ctx.output_dir)
    clean_env["LAB_CACHE_DIR"] = str(ctx.cache_dir)
    input_files = sorted(p for p in ctx.input_dir.rglob("*") if p.is_file())
    if len(input_files) == 1:
        clean_env["JOB_INPUT_FILE"] = str(input_files[0])
    else:
        clean_env.pop("JOB_INPUT_FILE", None)
    if ctx.tokens.get("hf_token"):
        clean_env["HF_TOKEN"] = ctx.tokens["hf_token"]

    ctx.report_progress(30, "Menjalankan custom_script...")
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "custom_job.py"
        script_path.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [py_exec, str(script_path)],
            env=clean_env,
            cwd=str(ctx.output_dir),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1200:]
            raise RuntimeError(f"custom_script exit {proc.returncode}:\n{err_tail}")

        # Sync any files written to canonical /tmp/job_output/ (e.g. if symlink was replaced or unavailable)
        _sync_dir_into(CANONICAL_OUTPUT_DIR, ctx.output_dir)

        summary_path = ctx.output_dir / "SUMMARY_FOR_GEMINI.md"
        if not summary_path.exists():
            stdout_tail = (proc.stdout or "").strip()[-2000:]
            files = [
                f"- `{p.relative_to(ctx.output_dir).as_posix()}` ({p.stat().st_size} B)"
                for p in sorted(ctx.output_dir.rglob("*"))
                if p.is_file() and p.name != "_checkpoint.json"
            ]
            summary_path.write_text(
                f"# Custom Script Summary ({ctx.job_id})\n\n"
                f"## Output Files\n"
                + ("\n".join(files) or "- (none)")
                + "\n\n## Stdout Tail\n```text\n"
                + (stdout_tail or "(empty)")
                + "\n```\n",
                encoding="utf-8",
            )
    ctx.report_progress(90, "custom_script selesai.")
