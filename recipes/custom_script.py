"""Wave 1 Recipe: Isolated custom_script escape hatch (zero Worker secrets in subprocess env)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, List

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


def run(ctx: Any) -> None:
    code = str(ctx.params.get("custom_code") or "")
    if not code.strip():
        raise ValueError("custom_script memerlukan parameter custom_code.")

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

        summary_path = ctx.output_dir / "SUMMARY_FOR_GEMINI.md"
        if not summary_path.exists():
            stdout_tail = (proc.stdout or "").strip()[-2000:]
            files = [
                f"- `{p.name}` ({p.stat().st_size} B)"
                for p in sorted(ctx.output_dir.iterdir())
                if p.is_file()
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
