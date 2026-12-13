"""Bootstrap and atomic Drive .tar.zst cache manager for Node.js 22+, HyperFrames CLI, and Chromium."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

DEFAULT_NODE_VERSION = "22.23.4"
DEFAULT_HYPERFRAMES_VERSION = "0.10.18"
DEFAULT_ENV_DIR = Path("/tmp/hyperframes_env")
DEFAULT_BUNDLE_NAME = "hyperframes_env"

LINUX_CHROMIUM_SHARED_LIBS: List[str] = [
    "libnss3",
    "libnspr4",
    "libatk1.0-0",
    "libatk-bridge2.0-0",
    "libcups2",
    "libdrm2",
    "libxkbcommon0",
    "libatspi2.0-0",
    "libxcomposite1",
    "libxdamage1",
    "libxfixes3",
    "libxrandr2",
    "libgbm1",
    "libpango-1.0-0",
    "libcairo2",
    "libasound2t64",
]


def _node_bin_path(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "node" / "node.exe"
    return env_dir / "node" / "bin" / "node"


def _npm_bin_path(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "node" / "npm.cmd"
    return env_dir / "node" / "bin" / "npm"


def _hyperframes_bin_path(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "npm" / "node_modules" / ".bin" / "hyperframes.cmd"
    return env_dir / "npm" / "node_modules" / ".bin" / "hyperframes"


def build_node_env_vars(
    env_dir: Path = DEFAULT_ENV_DIR,
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Build environment variables pointing Node, HyperFrames CLI, and browser caches inside env_dir."""
    env = dict(base_env if base_env is not None else os.environ)
    node_bin_dir = env_dir / ("node" if os.name == "nt" else "node/bin")
    hf_bin_dir = env_dir / "npm" / "node_modules" / ".bin"
    cache_root = env_dir / "cache"
    config_root = env_dir / "config"
    browsers_root = cache_root / "browsers"

    path_parts = [str(hf_bin_dir), str(node_bin_dir)]
    existing_path = env.get("PATH", "")
    if existing_path:
        path_parts.append(existing_path)
    env["PATH"] = os.pathsep.join(path_parts)
    env["XDG_CACHE_HOME"] = str(cache_root)
    env["HYPERFRAMES_CONFIG_DIR"] = str(config_root)
    env["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_root)
    env["PUPPETEER_CACHE_DIR"] = str(browsers_root)
    env["npm_config_cache"] = str(cache_root / "npm")
    env["npm_config_update_notifier"] = "false"
    return env


def ensure_linux_chromium_libs() -> bool:
    """Install required Ubuntu 24.04 shared libraries for chrome-headless-shell on Linux (idempotent)."""
    if os.name != "posix":
        return False
    if shutil.which("apt-get") is None:
        return False
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        return False

    marker = Path("/tmp/.colab_hub_chromium_libs_ok")
    if marker.exists():
        return True

    env = dict(os.environ)
    env["DEBIAN_FRONTEND"] = "noninteractive"
    subprocess.run(["apt-get", "update", "-qq"], env=env, check=False)

    res = subprocess.run(
        ["apt-get", "install", "-y", "-qq", *LINUX_CHROMIUM_SHARED_LIBS],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        # Fallback for Ubuntu 22.04 where libasound2t64 is named libasound2
        fallback_libs = [
            "libasound2" if pkg == "libasound2t64" else pkg
            for pkg in LINUX_CHROMIUM_SHARED_LIBS
        ]
        res2 = subprocess.run(
            ["apt-get", "install", "-y", "-qq", *fallback_libs],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res2.returncode != 0:
            return False

    try:
        marker.write_text("ok\n", encoding="utf-8")
    except OSError:
        pass
    return True


def _install_node_tarball(env_dir: Path, node_version: str = DEFAULT_NODE_VERSION) -> Path:
    """Download official Node.js Linux x64 binary tarball into env_dir/node."""
    node_dir = env_dir / "node"
    node_bin = _node_bin_path(env_dir)
    if node_bin.exists():
        return node_bin

    env_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://nodejs.org/dist/v{node_version}/node-v{node_version}-linux-x64.tar.xz"
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / f"node-v{node_version}.tar.xz"
        req = urllib.request.Request(url, headers={"User-Agent": "ColabHubRunner/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        extract_root = Path(td) / "extract"
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:xz") as tf:
            tf.extractall(extract_root)
        extracted_dirs = [p for p in extract_root.iterdir() if p.is_dir()]
        if not extracted_dirs:
            raise RuntimeError(f"Ekstraksi Node.js v{node_version} kosong.")
        if node_dir.exists():
            shutil.rmtree(node_dir, ignore_errors=True)
        shutil.move(str(extracted_dirs[0]), str(node_dir))

    if not node_bin.exists():
        raise RuntimeError(f"Binary node tidak ditemukan setelah instalasi di {node_bin}.")
    return node_bin


def _install_hyperframes_cli(
    env_dir: Path,
    cli_version: str = DEFAULT_HYPERFRAMES_VERSION,
) -> Path:
    """Install pinned hyperframes CLI inside env_dir/npm and ensure chrome-headless-shell."""
    npm_prefix = env_dir / "npm"
    npm_prefix.mkdir(parents=True, exist_ok=True)
    (env_dir / "cache").mkdir(parents=True, exist_ok=True)
    (env_dir / "config").mkdir(parents=True, exist_ok=True)

    env = build_node_env_vars(env_dir)
    npm_bin = _npm_bin_path(env_dir)
    pkg_spec = f"hyperframes@{cli_version}" if cli_version else "hyperframes"

    res = subprocess.run(
        [str(npm_bin), "install", "--no-audit", "--no-fund", "--prefix", str(npm_prefix), pkg_spec],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        detail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-800:]
        raise RuntimeError(f"npm install {pkg_spec} gagal (exit {res.returncode}): {detail}")

    hf_bin = _hyperframes_bin_path(env_dir)
    if not hf_bin.exists():
        raise RuntimeError(f"Binary hyperframes tidak ditemukan di {hf_bin} setelah npm install.")

    # Pre-install chrome-headless-shell into env_dir/cache so it is bundled in hyperframes_env.tar.zst
    browser_res = subprocess.run(
        [str(hf_bin), "browser", "ensure"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if browser_res.returncode != 0:
        detail = ((browser_res.stderr or "") + "\n" + (browser_res.stdout or "")).strip()[-600:]
        raise RuntimeError(f"hyperframes browser ensure gagal (exit {browser_res.returncode}): {detail}")

    return hf_bin


def ensure_hyperframes_env(
    drive_io: Any = None,
    env_dir: Path = DEFAULT_ENV_DIR,
    node_version: str = DEFAULT_NODE_VERSION,
    cli_version: str = DEFAULT_HYPERFRAMES_VERSION,
    bundle_name: str = DEFAULT_BUNDLE_NAME,
    upload_on_miss: bool = True,
    on_heartbeat: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Ensure Node.js 22+, pinned HyperFrames CLI, Chromium, and Linux shared libs are ready.

    Restores atomic .tar.zst cache from Drive:/Colab-Hub/cache/hyperframes_env.tar.zst when available.
    """
    ensure_linux_chromium_libs()

    node_bin = _node_bin_path(env_dir)
    hf_bin = _hyperframes_bin_path(env_dir)

    if node_bin.exists() and hf_bin.exists():
        return {
            "env_dir": env_dir,
            "node_bin": node_bin,
            "hyperframes_bin": hf_bin,
            "env": build_node_env_vars(env_dir),
            "cache_status": "local_hit",
        }

    has_sync = drive_io is not None and hasattr(drive_io, "sync_cache_bundle")
    has_upload = drive_io is not None and hasattr(drive_io, "upload_cache_bundle_atomic")

    if has_sync:
        try:
            restored = bool(drive_io.sync_cache_bundle(bundle_name, env_dir))
            if restored and node_bin.exists() and hf_bin.exists():
                return {
                    "env_dir": env_dir,
                    "node_bin": node_bin,
                    "hyperframes_bin": hf_bin,
                    "env": build_node_env_vars(env_dir),
                    "cache_status": "drive_hit",
                }
        except Exception:
            pass

    _install_node_tarball(env_dir, node_version=node_version)
    _install_hyperframes_cli(env_dir, cli_version=cli_version)

    cache_status = "installed_local"
    if upload_on_miss and has_upload:
        try:
            upload_fn = drive_io.upload_cache_bundle_atomic
            if on_heartbeat is not None and "on_heartbeat" in inspect.signature(upload_fn).parameters:
                upload_fn(bundle_name, env_dir, on_heartbeat=on_heartbeat)
            else:
                upload_fn(bundle_name, env_dir)
            cache_status = "installed_and_cached"
        except Exception:
            cache_status = "installed_cache_upload_failed"

    return {
        "env_dir": env_dir,
        "node_bin": node_bin,
        "hyperframes_bin": hf_bin,
        "env": build_node_env_vars(env_dir),
        "cache_status": cache_status,
    }


def probe_hyperframes_cli(env_dir: Path = DEFAULT_ENV_DIR) -> Dict[str, Any]:
    """Run `hyperframes --version` and `hyperframes doctor --json` to inspect runtime readiness."""
    hf_bin = _hyperframes_bin_path(env_dir)
    env = build_node_env_vars(env_dir)
    out: Dict[str, Any] = {"cli_path": str(hf_bin), "version": None, "doctor": None}
    if not hf_bin.exists():
        out["error"] = f"hyperframes binary not found at {hf_bin}"
        return out

    ver_res = subprocess.run(
        [str(hf_bin), "--version"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if ver_res.returncode == 0:
        out["version"] = (ver_res.stdout or "").strip()

    doc_res = subprocess.run(
        [str(hf_bin), "doctor", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    raw_doc = (doc_res.stdout or "").strip()
    if raw_doc:
        try:
            out["doctor"] = json.loads(raw_doc)
        except json.JSONDecodeError:
            out["doctor_raw"] = raw_doc[-1000:]
    out["doctor_exit_code"] = doc_res.returncode
    return out
