"""Isolated uv virtual environment builder for Colab-Hub recipes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

_CUDA_SHARED_LIB_MARKERS = (
    "libcublas",
    "libcudnn",
    "cannot open shared object",
    "cublas_status_not_initialized",
    "cudnn_status",
)
_CUDA_FATAL_NO_FALLBACK_MARKERS = (
    "out of memory",
    "oom",
    "device-side assert",
    "illegal memory access",
)


def run_worker_subprocess(
    cmd: Sequence[str],
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[Union[str, Path]] = None,
    label: str = "worker",
    stderr_tail_lines: int = 40,
) -> subprocess.CompletedProcess[str]:
    """Run an isolated recipe worker subprocess, surfacing the last N lines of stderr on non-zero exit."""
    res = subprocess.run(
        list(cmd),
        env=dict(env) if env is not None else None,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        stderr_lines = (res.stderr or "").splitlines()
        stdout_lines = (res.stdout or "").splitlines()
        stderr_tail = "\n".join(stderr_lines[-stderr_tail_lines:]).strip()
        stdout_tail = "\n".join(stdout_lines[-20:]).strip()
        parts = [f"{label} subprocess failed with exit code {res.returncode}."]
        if stderr_tail:
            parts.append(
                f"--- stderr (last {min(len(stderr_lines), stderr_tail_lines)} lines) ---\n{stderr_tail}"
            )
        elif stdout_tail:
            parts.append(
                f"--- stdout (last {min(len(stdout_lines), 20)} lines) ---\n{stdout_tail}"
            )
        raise RuntimeError("\n".join(parts))
    return res


def is_cuda_shared_lib_error(exc: Union[BaseException, str]) -> bool:
    """Return True only when an error indicates a missing/broken CUDA shared library (safe for CPU int8 fallback).

    Explicitly returns False for OOM or device-side assert errors so GPU jobs fail fast instead of silently
    falling back to slow CPU execution while GPU compute units keep ticking.
    """
    msg = str(exc).lower()
    if any(fatal in msg for fatal in _CUDA_FATAL_NO_FALLBACK_MARKERS):
        return False
    return any(marker in msg for marker in _CUDA_SHARED_LIB_MARKERS)


def build_cuda_ld_library_path(
    venv_python: Path,
    base_env: Optional[Mapping[str, str]] = None,
) -> str:
    """Discover pip-installed nvidia/*/lib directories inside the venv and system packages for CTranslate2/CUDA."""
    lib_dirs: List[str] = []
    search_roots = [
        venv_python.parent.parent / "lib",
        Path("/usr/local/lib"),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for nv_lib in root.glob("python*/site-packages/nvidia/*/lib"):
            if nv_lib.is_dir():
                lib_dirs.append(str(nv_lib))
        for nv_lib in root.glob("python*/dist-packages/nvidia/*/lib"):
            if nv_lib.is_dir():
                lib_dirs.append(str(nv_lib))
    existing = (base_env or {}).get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.append(existing)
    seen: set[str] = set()
    uniq = [d for d in lib_dirs if d and not (d in seen or seen.add(d))]
    return os.pathsep.join(uniq)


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
    python_spec: Optional[str] = None,
) -> Path:
    """Create (or reuse) an isolated uv venv and return its python executable path."""
    uv = ensure_uv_installed()
    venv_dir = venv_root / recipe
    python_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    uv_env = {k: v for k, v in os.environ.items() if k != "UV_SYSTEM_PYTHON"}

    if not python_bin.exists():
        venv_root.mkdir(parents=True, exist_ok=True)
        cmd = [uv, "venv", str(venv_dir)]
        if python_spec:
            cmd.extend(["--python", str(python_spec)])
        if system_site_packages:
            cmd.append("--system-site-packages")
        subprocess.run(cmd, env=uv_env, check=True)

    install_args: List[str] = []
    if constraints_path and constraints_path.exists():
        install_args.extend(["-c", str(constraints_path)])
    if packages:
        install_args.extend(packages)

    if packages:
        sig_payload = {
            "packages": sorted(str(p).strip() for p in packages),
            "system_site_packages": bool(system_site_packages),
            "python_spec": str(python_spec or ""),
            "constraints_sha256": (
                hashlib.sha256(constraints_path.read_bytes()).hexdigest()
                if constraints_path and constraints_path.exists()
                else ""
            ),
        }
        sig_hash = hashlib.sha256(
            json.dumps(sig_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        marker_path = venv_dir / ".colab_hub_uv_sig.json"
        if marker_path.exists():
            try:
                existing_sig = json.loads(marker_path.read_text(encoding="utf-8"))
                if existing_sig.get("sig_hash") == sig_hash:
                    return python_bin
            except Exception:
                pass

        res = subprocess.run(
            [uv, "pip", "install", "--python", str(python_bin), *install_args],
            env=uv_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            detail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-800:]
            raise RuntimeError(f"uv pip install gagal (exit {res.returncode}): {detail}")
        if system_site_packages and not any(
            str(p).strip().lower().split("[")[0].split("=")[0].split("<")[0].split(">")[0] == "torch"
            for p in packages
        ):
            # Prevent venv-local PyPI torch (e.g. cu132) from shadowing Colab's matched system torch/torchaudio (cu130)
            has_venv_torch = any(
                (sp / "torch").is_dir()
                for sp in venv_dir.glob("lib/python*/site-packages")
            )
            if has_venv_torch and importlib.util.find_spec("torch") is not None:
                subprocess.run(
                    [uv, "pip", "uninstall", "--python", str(python_bin), "torch"],
                    env=uv_env,
                    capture_output=True,
                    check=False,
                )
        try:
            marker_path.write_text(
                json.dumps({"sig_hash": sig_hash, **sig_payload}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    return python_bin


VLLM_DEFAULT_PACKAGES: List[str] = [
    "vllm",
    "pydantic",
    "huggingface_hub",
    "jsonschema",
]


def resolve_constraints_path(filename: str) -> Optional[Path]:
    """Locate a constraints file in Colab (/tmp/colab_hub/recipes/constraints/) or local repo."""
    candidates = [
        Path("/tmp/colab_hub/recipes/constraints") / filename,
        Path(__file__).resolve().parents[1] / "recipes" / "constraints" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def resolve_worker_script_path(filename: str) -> Path:
    """Locate an isolated worker script in Colab (/tmp/colab_hub/runner/workers/) or local repo."""
    candidates = [
        Path("/tmp/colab_hub/runner/workers") / filename,
        Path(__file__).resolve().parents[1] / "runner" / "workers" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Worker script '{filename}' tidak ditemukan di {[str(p) for p in candidates]}."
    )


def ensure_vllm_venv(
    packages: Optional[List[str]] = None,
    constraints_path: Optional[Path] = None,
    drive_io: object = None,
    venv_root: Path = Path("/tmp"),
    venv_name: str = "venv_vllm",
    bundle_name: str = "vllm_env",
) -> Path:
    """Ensure isolated /tmp/venv_vllm exists, restoring/uploading Drive .tar.zst cache when available."""
    venv_dir = venv_root / venv_name
    python_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    has_sync = drive_io is not None and hasattr(drive_io, "sync_cache_bundle")
    has_upload = drive_io is not None and hasattr(drive_io, "upload_cache_bundle_atomic")

    if not python_bin.exists() and has_sync:
        try:
            restored = bool(drive_io.sync_cache_bundle(bundle_name, venv_dir))  # type: ignore[attr-defined]
            if restored and python_bin.exists():
                return python_bin
        except Exception:
            pass

    existed_before = python_bin.exists()
    resolved_constraints = constraints_path or resolve_constraints_path("vllm.txt")
    pkgs = list(packages) if packages is not None else list(VLLM_DEFAULT_PACKAGES)
    py_path = ensure_recipe_venv(
        venv_name,
        packages=pkgs,
        constraints_path=resolved_constraints,
        system_site_packages=False,
        venv_root=venv_root,
    )

    if not existed_before and has_upload:
        try:
            drive_io.upload_cache_bundle_atomic(bundle_name, venv_dir)  # type: ignore[attr-defined]
        except Exception:
            pass

    return py_path
