"""Isolated uv virtual environment builder for Colab-Hub recipes."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional


def ensure_uv_installed() -> str:
    existing = shutil.which("uv")
    if existing:
        return existing
    subprocess.run(["pip", "install", "-q", "uv"], check=True)
    return shutil.which("uv") or "uv"


def ensure_recipe_venv(
    recipe: str,
    packages: Optional[List[str]] = None,
    constraints_path: Optional[Path] = None,
    system_site_packages: bool = True,
    venv_root: Path = Path("/tmp/colab_hub_venvs"),
) -> Path:
    """Create (or reuse) an isolated uv venv and return its python executable path."""
    uv = ensure_uv_installed()
    venv_dir = venv_root / recipe
    python_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    if not python_bin.exists():
        venv_root.mkdir(parents=True, exist_ok=True)
        cmd = [uv, "venv", str(venv_dir)]
        if system_site_packages:
            cmd.append("--system-site-packages")
        subprocess.run(cmd, check=True)

    install_args: List[str] = []
    if constraints_path and constraints_path.exists():
        install_args.extend(["-c", str(constraints_path)])
    if packages:
        install_args.extend(packages)

    if packages:
        res = subprocess.run(
            [uv, "pip", "install", "--python", str(python_bin), *install_args],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            detail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-800:]
            raise RuntimeError(f"uv pip install gagal (exit {res.returncode}): {detail}")

    return python_bin
