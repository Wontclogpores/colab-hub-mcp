"""Wave 2 Recipe: Strict CPU-pool Rust build/test/gate offloading with 2-layer Drive cache and smart auto-update."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RECIPE_META = {
    "name": "rust_build",
    "zone": "ai",
    "wave": 2,
    "default_gpu_profile": "cpu_highram",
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

RUST_ENV_ROOT = Path("/opt/rust-colab")
LAYER1_ARCHIVE_NAME = "rust_env_colab.tar.zst"
LAYER1_SIDECAR_NAMES: Tuple[str, ...] = ("rust_env_colab.tar.zst.sha256", "rust_env_colab.sha256")
LAYER2_ARCHIVE_NAME = "rust_warm_cache_colab.tar.zst"
WARM_CACHE_MARKER_NAME = ".warm_cache_restored.json"

WARM_CACHE_REL_DIRS: Tuple[str, ...] = (
    "cargo/registry/cache",
    "cargo/registry/index",
    "cargo/git/db",
    "sccache",
)

LAYER1_PACK_EXCLUDES: Tuple[str, ...] = (
    "sccache",
    "cargo/registry",
    "cargo/git",
    "rustup/tmp",
    "rustup/downloads",
    WARM_CACHE_MARKER_NAME,
)

ALL_12_TOOLS: Tuple[Tuple[str, str], ...] = (
    ("rustc", "rustc --version"),
    ("cargo", "cargo --version"),
    ("clippy", "cargo clippy --version"),
    ("rustfmt", "rustfmt --version"),
    ("mold", "mold --version || ld.mold --version"),
    ("sccache", "sccache --version"),
    ("just", "just --version"),
    ("cargo-nextest", "cargo-nextest --version || cargo nextest --version"),
    ("cargo-audit", "cargo-audit --version || cargo audit --version"),
    ("cargo-deny", "cargo-deny --version || cargo deny --version"),
    ("cargo-machete", "cargo-machete --version || cargo machete --version"),
    ("cargo-binstall", "cargo-binstall -V"),
)

# C++ linker `mold` is NOT a crates.io crate; only the 7 Rust CLI tools use cargo-binstall.
BINSTALL_CRATES: Tuple[Tuple[str, str], ...] = (
    ("sccache", "sccache"),
    ("just", "just"),
    ("cargo-nextest", "cargo-nextest"),
    ("cargo-audit", "cargo-audit"),
    ("cargo-deny", "cargo-deny"),
    ("cargo-machete", "cargo-machete"),
    ("cargo-binstall", "cargo-binstall"),
)

_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
_SEMVER_RE = re.compile(r"\b(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\b")
_IGNORED_INPUT_NAMES = {".drive_sources.json", ".DS_Store", "Thumbs.db"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_sha256_text(text: str) -> str:
    m = _SHA256_RE.search(text or "")
    return m.group(1).lower() if m else ""


def _extract_semver(version_output: str) -> Optional[str]:
    m = _SEMVER_RE.search(version_output or "")
    return m.group(1) if m else None


def _is_safe_relative_path(raw: str) -> bool:
    s = str(raw or "").strip()
    if not s or "\0" in s:
        return False
    if s.startswith("/") or s.startswith("\\"):
        return False
    if re.match(r"^[a-zA-Z]:", s):
        return False
    parts = re.split(r"[\\/]+", s)
    if any(part == ".." for part in parts):
        return False
    return True


def _tar_root_and_rel(target_dir: Path) -> Tuple[Path, str]:
    """Return (tar_C_root, relative_member_path) so `/opt/rust-colab` packs/extracts from `/`."""
    resolved = target_dir.resolve() if target_dir.exists() else target_dir
    anchor = Path(resolved.anchor) if resolved.anchor else Path("/")
    try:
        rel = resolved.relative_to(anchor).as_posix()
    except ValueError:
        anchor = resolved.parent
        rel = resolved.name
    return anchor, rel


def _ensure_zstd() -> None:
    if shutil.which("zstd"):
        return
    if os.name != "posix":
        raise RuntimeError("zstd tidak ditemukan di PATH.")
    subprocess.run(
        ["bash", "-c", "apt-get update -qq && apt-get install -y -qq zstd"],
        check=True,
    )
    if not shutil.which("zstd"):
        raise RuntimeError("Gagal memasang zstd melalui apt-get.")


def _build_clean_env(ctx: Any, rust_root: Path) -> Dict[str, str]:
    clean_env = {k: v for k, v in os.environ.items() if k not in STRIPPED_SECRET_ENV_KEYS}
    clean_env["JOB_ID"] = str(ctx.job_id)
    clean_env["JOB_INPUT_DIR"] = str(ctx.input_dir)
    clean_env["JOB_OUTPUT_DIR"] = str(ctx.output_dir)
    clean_env["LAB_CACHE_DIR"] = str(ctx.cache_dir)
    clean_env["RUST_COLAB_ROOT"] = str(rust_root)
    clean_env.setdefault("SCCACHE_CACHE_SIZE", "4G")
    return clean_env


def _run_in_rust_env(
    rust_root: Path,
    cmd: str,
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
    timeout: Optional[float] = None,
) -> subprocess.CompletedProcess[str]:
    env_sh = rust_root / "env.sh"
    script = f"source '{env_sh.as_posix()}'\n{cmd}\n"
    return subprocess.run(
        ["bash", "-c", script],
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _upload_cache_file_atomic(
    drive_io: Any,
    local_path: Path,
    final_name: str,
    job_id: str,
    *,
    mime_type: str = "application/octet-stream",
    app_properties: Optional[Dict[str, str]] = None,
    on_chunk: Optional[Callable[[int, int], None]] = None,
) -> str:
    cache_folder_id = drive_io.drive_folder_ids["cache"]
    tmp_name = f"{final_name}.{job_id}.tmp"
    upload_kwargs: Dict[str, Any] = {
        "parent_id": cache_folder_id,
        "name": tmp_name,
        "mime_type": mime_type,
    }
    if app_properties:
        upload_kwargs["app_properties"] = app_properties
    if on_chunk is not None:
        upload_kwargs["on_chunk"] = on_chunk

    uploaded = drive_io.upload_file_resumable(local_path, **upload_kwargs)
    new_id = str(uploaded["id"])
    drive_io.rename_file(new_id, final_name)
    for item in drive_io.list_files(cache_folder_id, name_equals=final_name, page_size=20):
        if str(item.get("id", "")) != new_id:
            drive_io.delete_file(str(item["id"]))
    return new_id


def _restore_layer1_env(ctx: Any, rust_root: Path) -> Dict[str, Any]:
    """Restore Layer 1 toolchain (`rust_env_colab.tar.zst` + `.sha256`) unless already on disk."""
    t0 = time.monotonic()
    manifest_path = rust_root / "manifest.json"
    env_sh_path = rust_root / "env.sh"

    if manifest_path.is_file() and env_sh_path.is_file():
        return {
            "status": "local_disk_hit",
            "sidecar_name": LAYER1_SIDECAR_NAMES[0],
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    drive_io = ctx.drive_io
    cache_folder_id = drive_io.drive_folder_ids["cache"]
    matches = drive_io.list_files(cache_folder_id, name_equals=LAYER1_ARCHIVE_NAME, page_size=5)
    if not matches:
        raise FileNotFoundError(
            f"Layer 1 cache '{LAYER1_ARCHIVE_NAME}' tidak ditemukan di Drive:/Colab-Hub/cache/."
        )
    archive_meta = matches[0]
    archive_id = str(archive_meta["id"])

    expected_sha = ""
    sidecar_name = LAYER1_SIDECAR_NAMES[0]
    with tempfile.TemporaryDirectory(prefix="rust_l1_") as td:
        td_path = Path(td)
        for cand_sidecar in LAYER1_SIDECAR_NAMES:
            sc_matches = drive_io.list_files(cache_folder_id, name_equals=cand_sidecar, page_size=3)
            if sc_matches:
                sidecar_name = cand_sidecar
                sc_local = td_path / cand_sidecar
                drive_io.download_file(str(sc_matches[0]["id"]), sc_local)
                expected_sha = _parse_sha256_text(sc_local.read_text(encoding="utf-8", errors="ignore"))
                if expected_sha:
                    break
        if not expected_sha:
            expected_sha = str((archive_meta.get("appProperties") or {}).get("sha256", "")).strip().lower()

        local_arch = td_path / LAYER1_ARCHIVE_NAME
        ctx.report_progress(8, f"Mengunduh Layer 1 toolchain ({LAYER1_ARCHIVE_NAME})...")
        drive_io.download_file(archive_id, local_arch)

        actual_sha = _sha256_file(local_arch)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch untuk {LAYER1_ARCHIVE_NAME}: expected={expected_sha}, actual={actual_sha}"
            )

        extract_root, _ = _tar_root_and_rel(rust_root)
        ctx.report_progress(14, f"Mengekstrak {LAYER1_ARCHIVE_NAME} ke {rust_root}...")
        subprocess.run(
            [
                "tar",
                "--use-compress-program=zstd -d -T0",
                "-xf",
                str(local_arch),
                "-C",
                str(extract_root),
            ],
            check=True,
        )

    if not env_sh_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            f"Ekstraksi {LAYER1_ARCHIVE_NAME} selesai tetapi {env_sh_path} atau {manifest_path} tidak ditemukan."
        )

    return {
        "status": "drive_restored",
        "sidecar_name": sidecar_name,
        "sha256": actual_sha,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _ensure_warm_cache_dirs(rust_root: Path) -> None:
    for rel in WARM_CACHE_REL_DIRS:
        (rust_root / rel).mkdir(parents=True, exist_ok=True)


def _warm_cache_has_payload(rust_root: Path) -> bool:
    for rel in WARM_CACHE_REL_DIRS:
        d = rust_root / rel
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    return True
    return False


def _restore_layer2_warm_cache(ctx: Any, rust_root: Path) -> Dict[str, Any]:
    """Restore optional Layer 2 warm cache (`rust_warm_cache_colab.tar.zst`) from Drive."""
    t0 = time.monotonic()
    drive_io = ctx.drive_io
    cache_folder_id = drive_io.drive_folder_ids["cache"]
    marker_path = rust_root / WARM_CACHE_MARKER_NAME

    matches = drive_io.list_files(cache_folder_id, name_equals=LAYER2_ARCHIVE_NAME, page_size=5)
    if not matches:
        _ensure_warm_cache_dirs(rust_root)
        return {
            "status": "miss_cold_build",
            "existed_in_drive": False,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    remote = matches[0]
    remote_id = str(remote["id"])
    remote_sha = str((remote.get("appProperties") or {}).get("sha256", "")).strip().lower()
    remote_mtime = str(remote.get("modifiedTime", ""))

    if marker_path.is_file() and _warm_cache_has_payload(rust_root):
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if (
                marker.get("file_id") == remote_id
                and (not remote_sha or marker.get("sha256") == remote_sha)
                and (not remote_mtime or marker.get("modified_time") == remote_mtime)
            ):
                _ensure_warm_cache_dirs(rust_root)
                return {
                    "status": "local_disk_hit",
                    "existed_in_drive": True,
                    "file_id": remote_id,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
        except Exception:
            pass

    try:
        with tempfile.TemporaryDirectory(prefix="rust_l2_") as td:
            local_arch = Path(td) / LAYER2_ARCHIVE_NAME
            ctx.report_progress(18, f"Mengunduh Layer 2 warm cache ({LAYER2_ARCHIVE_NAME})...")
            drive_io.download_file(remote_id, local_arch)
            actual_sha = _sha256_file(local_arch)
            if remote_sha and actual_sha != remote_sha:
                raise ValueError(
                    f"SHA-256 mismatch untuk {LAYER2_ARCHIVE_NAME}: expected={remote_sha}, actual={actual_sha}"
                )
            extract_root, _ = _tar_root_and_rel(rust_root)
            subprocess.run(
                [
                    "tar",
                    "--use-compress-program=zstd -d -T0",
                    "-xf",
                    str(local_arch),
                    "-C",
                    str(extract_root),
                ],
                check=True,
            )
        _ensure_warm_cache_dirs(rust_root)
        try:
            marker_path.write_text(
                json.dumps(
                    {
                        "file_id": remote_id,
                        "sha256": actual_sha,
                        "modified_time": remote_mtime,
                        "restored_at_epoch": int(time.time()),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        return {
            "status": "drive_restored",
            "existed_in_drive": True,
            "file_id": remote_id,
            "sha256": actual_sha,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
    except Exception as exc:
        print(
            f"[rust_build] WARNING: gagal memulihkan {LAYER2_ARCHIVE_NAME}, lanjut cold build: {exc}",
            file=sys.stderr,
        )
        _ensure_warm_cache_dirs(rust_root)
        return {
            "status": "restore_failed_cold_build",
            "existed_in_drive": True,
            "warning": str(exc),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }


def _collect_tool_versions(rust_root: Path, clean_env: Dict[str, str]) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for tool_name, version_cmd in ALL_12_TOOLS:
        proc = _run_in_rust_env(rust_root, version_cmd, env=clean_env, timeout=30)
        if proc.returncode == 0:
            first_line = (proc.stdout or proc.stderr or "").strip().splitlines()
            versions[tool_name] = first_line[0].strip() if first_line else ""
        else:
            versions[tool_name] = ""
    return versions


def _fetch_crates_io_latest_version(crate_name: str, timeout: float = 10.0) -> Optional[str]:
    url = f"https://crates.io/api/v1/crates/{crate_name}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "colab-hub-rust-build/1.0 (+https://github.com/Wontclogpores/colab-hub-mcp)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        crate_obj = payload.get("crate") or {}
        ver = crate_obj.get("max_stable_version") or crate_obj.get("newest_version")
        return str(ver).strip() if ver else None
    except Exception:
        return None


def _read_manifest(rust_root: Path) -> Dict[str, Any]:
    manifest_path = rust_root / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_manifest(rust_root: Path, manifest: Dict[str, Any]) -> None:
    manifest_path = rust_root / "manifest.json"
    tmp_path = rust_root / ".manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def _pack_and_upload_layer1(
    ctx: Any,
    rust_root: Path,
    sidecar_name: str,
) -> Tuple[str, int]:
    extract_root, rel_root = _tar_root_and_rel(rust_root)
    exclude_args: List[str] = []
    for rel_excl in LAYER1_PACK_EXCLUDES:
        exclude_args.append(f"--exclude={rel_root}/{rel_excl}")

    with tempfile.TemporaryDirectory(prefix="rust_l1_pack_") as td:
        td_path = Path(td)
        arch_path = td_path / LAYER1_ARCHIVE_NAME
        sha_path = td_path / sidecar_name

        cmd = [
            "tar",
            *exclude_args,
            "--use-compress-program=zstd -T0 -9",
            "-cf",
            str(arch_path),
            "-C",
            str(extract_root),
            rel_root,
        ]
        subprocess.run(cmd, check=True)
        digest = _sha256_file(arch_path)
        size_bytes = arch_path.stat().st_size
        sha_path.write_text(f"{digest}  {LAYER1_ARCHIVE_NAME}\n", encoding="utf-8")

        _upload_cache_file_atomic(
            ctx.drive_io,
            arch_path,
            LAYER1_ARCHIVE_NAME,
            str(ctx.job_id),
            mime_type="application/zstd",
            app_properties={"sha256": digest},
        )
        _upload_cache_file_atomic(
            ctx.drive_io,
            sha_path,
            sidecar_name,
            str(ctx.job_id),
            mime_type="text/plain",
        )
    return digest, size_bytes


def _maybe_smart_auto_update(
    ctx: Any,
    rust_root: Path,
    *,
    auto_update: str,
    cooldown_hours: float,
    sidecar_name: str,
    clean_env: Dict[str, str],
    now_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Run dirty-flag + cooldown smart auto-update for rustup stable + CLI tools."""
    t0 = time.monotonic()
    now_ts = float(now_epoch if now_epoch is not None else time.time())
    manifest = _read_manifest(rust_root)

    if auto_update == "off":
        return {
            "status": "skipped_off",
            "dirty": False,
            "changed_tools": [],
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    raw_last = manifest.get("last_checked_at_epoch")
    last_checked = float(raw_last) if isinstance(raw_last, (int, float)) else 0.0
    elapsed_hours = (now_ts - last_checked) / 3600.0 if last_checked > 0 else float("inf")

    if auto_update == "smart" and elapsed_hours < cooldown_hours:
        return {
            "status": "skipped_cooldown",
            "dirty": False,
            "changed_tools": [],
            "age_hours": round(elapsed_hours, 2),
            "cooldown_hours": cooldown_hours,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    ctx.report_progress(24, f"Memeriksa pembaruan toolchain Rust (auto_update={auto_update})...")
    before_versions = _collect_tool_versions(rust_root, clean_env)

    # 1. Update rustup stable (profile minimal, components clippy + rustfmt)
    rustup_cmd = (
        "rustup set profile minimal && "
        "rustup update stable --no-self-update && "
        "rustup component add --toolchain stable clippy rustfmt"
    )
    rustup_proc = _run_in_rust_env(rust_root, rustup_cmd, env=clean_env, timeout=600)
    if rustup_proc.returncode != 0:
        print(
            f"[rust_build] WARNING: rustup update gagal (rc={rustup_proc.returncode}): "
            f"{(rustup_proc.stderr or rustup_proc.stdout or '')[-400:]}",
            file=sys.stderr,
        )

    # 2. Update CLI tools via cargo-binstall ONLY when a newer crates.io version exists
    bin_dir = (rust_root / "bin").as_posix()
    updated_crates: List[str] = []
    for tool_name, crate_name in BINSTALL_CRATES:
        installed_ver = _extract_semver(before_versions.get(tool_name, ""))
        latest_ver = _fetch_crates_io_latest_version(crate_name)
        if not latest_ver:
            continue
        if installed_ver and installed_ver == latest_ver:
            continue
        binstall_cmd = (
            f"cargo-binstall --no-confirm --force --install-path '{bin_dir}' {crate_name}"
        )
        bp = _run_in_rust_env(rust_root, binstall_cmd, env=clean_env, timeout=300)
        if bp.returncode == 0:
            updated_crates.append(f"{crate_name} ({installed_ver or '?'} -> {latest_ver})")
        else:
            print(
                f"[rust_build] WARNING: cargo-binstall {crate_name} gagal (rc={bp.returncode}): "
                f"{(bp.stderr or bp.stdout or '')[-300:]}",
                file=sys.stderr,
            )

    after_versions = _collect_tool_versions(rust_root, clean_env)
    changed_tools = [
        tool_name
        for tool_name, _ in ALL_12_TOOLS
        if before_versions.get(tool_name, "") != after_versions.get(tool_name, "")
    ]
    env_dirty = len(changed_tools) > 0

    manifest["last_checked_at_epoch"] = int(now_ts)

    if not env_dirty:
        _write_manifest(rust_root, manifest)
        return {
            "status": "checked_no_changes",
            "dirty": False,
            "changed_tools": [],
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    # Verify all 12 tools respond with valid --version before packing & uploading
    missing_tools = [name for name, _ in ALL_12_TOOLS if not after_versions.get(name)]
    if missing_tools:
        raise RuntimeError(
            f"Verifikasi tool pasca-update gagal untuk: {', '.join(missing_tools)}. "
            "Upload rust_env_colab.tar.zst dibatalkan agar cache Drive tidak rusak."
        )

    manifest["rustc_version"] = after_versions["rustc"]
    manifest["tools"] = dict(after_versions)
    manifest["updated_at_epoch"] = int(now_ts)
    _write_manifest(rust_root, manifest)

    ctx.report_progress(32, f"Mengemas & mengunggah ulang {LAYER1_ARCHIVE_NAME} (perubahan: {', '.join(changed_tools)})...")
    digest, arch_bytes = _pack_and_upload_layer1(ctx, rust_root, sidecar_name)

    return {
        "status": "updated_and_uploaded",
        "dirty": True,
        "changed_tools": changed_tools,
        "updated_crates": updated_crates,
        "sha256": digest,
        "archive_bytes": arch_bytes,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _validate_archive_member_path(member_name: str, dst_dir: Path) -> None:
    cleaned = member_name.strip()
    if not cleaned:
        return
    if cleaned.startswith("/") or cleaned.startswith("\\") or re.match(r"^[a-zA-Z]:", cleaned):
        raise ValueError(f"Archive entry path absolut terdeteksi: {member_name}")
    target = (dst_dir / cleaned).resolve()
    dst_resolved = dst_dir.resolve()
    if target != dst_resolved and not str(target).startswith(str(dst_resolved) + os.sep):
        raise ValueError(f"Archive entry path traversal terdeteksi: {member_name}")


def _extract_source_archive_safe(archive_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                _validate_archive_member_path(member.filename, dst_dir)
            zf.extractall(dst_dir)
    elif name_low.endswith(".tar.zst"):
        list_proc = subprocess.run(
            ["tar", "--use-compress-program=zstd -d -T0", "-tf", str(archive_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in list_proc.stdout.splitlines():
            _validate_archive_member_path(line, dst_dir)
        subprocess.run(
            [
                "tar",
                "--use-compress-program=zstd -d -T0",
                "-xf",
                str(archive_path),
                "-C",
                str(dst_dir),
            ],
            check=True,
        )
    elif name_low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                _validate_archive_member_path(member.name, dst_dir)
            tf.extractall(dst_dir)
    else:
        raise ValueError(f"Format arsip sumber tidak didukung: {archive_path.name}")


def _prepare_source_workspace(
    input_dir: Path,
    extract_dir: Path,
    source_subdir: Optional[str],
) -> Tuple[Path, Optional[str]]:
    """Detect & extract source archive from input_dir and resolve optional source_subdir."""
    archives = [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file()
        and p.name not in _IGNORED_INPUT_NAMES
        and p.name.lower().endswith((".tar.zst", ".tar.gz", ".tgz", ".zip"))
    ]

    extracted_archive_name: Optional[str] = None
    if archives:
        if extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)
        extract_dir.mkdir(parents=True, exist_ok=True)
        _extract_source_archive_safe(archives[0], extract_dir)
        extracted_archive_name = archives[0].name
        src_root = extract_dir
    else:
        src_root = input_dir

    visible_children = [
        p for p in sorted(src_root.iterdir()) if p.name not in _IGNORED_INPUT_NAMES and not p.name.startswith(".")
    ] if src_root.exists() else []
    single_wrapper = (
        visible_children[0]
        if len(visible_children) == 1 and visible_children[0].is_dir()
        else None
    )

    if source_subdir:
        if not _is_safe_relative_path(source_subdir):
            raise ValueError(f"source_subdir tidak aman: {source_subdir}")
        cand = (src_root / source_subdir).resolve()
        root_resolved = src_root.resolve()
        if cand != root_resolved and not str(cand).startswith(str(root_resolved) + os.sep):
            raise ValueError(f"source_subdir keluar dari direktori sumber: {source_subdir}")
        if cand.is_dir():
            return cand, extracted_archive_name
        if single_wrapper is not None:
            wrapped_cand = (single_wrapper / source_subdir).resolve()
            if (
                str(wrapped_cand).startswith(str(root_resolved) + os.sep)
                and wrapped_cand.is_dir()
            ):
                return wrapped_cand, extracted_archive_name
        raise FileNotFoundError(
            f"source_subdir '{source_subdir}' tidak ditemukan di dalam direktori sumber ({src_root})."
        )

    if (src_root / "Cargo.toml").is_file():
        return src_root, extracted_archive_name
    if single_wrapper is not None and (single_wrapper / "Cargo.toml").is_file():
        return single_wrapper, extracted_archive_name
    if single_wrapper is not None and archives:
        return single_wrapper, extracted_archive_name
    return src_root, extracted_archive_name


def _snapshot_dir_files(base_dir: Path) -> Dict[str, int]:
    snap: Dict[str, int] = {}
    if not base_dir.is_dir():
        return snap
    for p in base_dir.rglob("*"):
        if p.is_file():
            try:
                snap[p.relative_to(base_dir).as_posix()] = p.stat().st_size
            except OSError:
                pass
    return snap


def _snapshot_warm_cache(rust_root: Path) -> Dict[str, Dict[str, int]]:
    reg_git: Dict[str, int] = {}
    for rel in ("cargo/registry/cache", "cargo/registry/index", "cargo/git/db"):
        for k, sz in _snapshot_dir_files(rust_root / rel).items():
            reg_git[f"{rel}/{k}"] = sz
    sccache_files = _snapshot_dir_files(rust_root / "sccache")
    return {"registry_git": reg_git, "sccache": sccache_files}


def _parse_sccache_stats(stats_text: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "compile_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "hit_rate_pct": None,
        "raw": stats_text.strip(),
    }
    if not stats_text:
        return parsed

    def _extract_int(pattern: str) -> Optional[int]:
        m = re.search(pattern, stats_text, re.IGNORECASE | re.MULTILINE)
        return int(m.group(1)) if m else None

    reqs = _extract_int(r"^\s*Compile requests\s+(\d+)\b")
    hits = _extract_int(r"^\s*Cache hits\s+(\d+)\b")
    misses = _extract_int(r"^\s*Cache misses\s+(\d+)\b")
    if reqs is not None:
        parsed["compile_requests"] = reqs
    if hits is not None:
        parsed["cache_hits"] = hits
    if misses is not None:
        parsed["cache_misses"] = misses

    rate_m = re.search(r"^\s*Cache hits rate\s+([0-9.]+)\s*%", stats_text, re.IGNORECASE | re.MULTILINE)
    if rate_m:
        parsed["hit_rate_pct"] = round(float(rate_m.group(1)), 2)
    elif parsed["cache_hits"] + parsed["cache_misses"] > 0:
        total = parsed["cache_hits"] + parsed["cache_misses"]
        parsed["hit_rate_pct"] = round((parsed["cache_hits"] / total) * 100.0, 2)
    return parsed


def _run_build_streaming(
    rust_root: Path,
    build_cmd: str,
    *,
    workdir: Path,
    clean_env: Dict[str, str],
    tail_lines: int = 120,
) -> Tuple[int, str]:
    env_sh = rust_root / "env.sh"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".sh", prefix="rust_build_", delete=False, encoding="utf-8"
    ) as tf:
        tf.write("#!/usr/bin/env bash\n")
        tf.write("set -e\n")
        tf.write(f"source '{env_sh.as_posix()}'\n")
        tf.write(f"{build_cmd}\n")
        script_path = Path(tf.name)

    tail_buf: deque[str] = deque(maxlen=tail_lines)
    try:
        proc = subprocess.Popen(
            ["bash", str(script_path)],
            cwd=str(workdir),
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            tail_buf.append(line.rstrip("\r\n"))
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except Exception:
                pass
        rc = proc.wait()
        return int(rc), "\n".join(tail_buf)
    finally:
        script_path.unlink(missing_ok=True)


def _export_binaries(
    workdir: Path,
    output_dir: Path,
    binary_paths: Sequence[str],
) -> List[Dict[str, Any]]:
    exported: List[Dict[str, Any]] = []
    used_names: set[str] = set()
    workdir_resolved = workdir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for raw_rel in binary_paths:
        rel = str(raw_rel or "").strip()
        if not _is_safe_relative_path(rel):
            raise ValueError(f"binary_paths entry tidak aman: {raw_rel}")
        src = (workdir / rel).resolve()
        if src != workdir_resolved and not str(src).startswith(str(workdir_resolved) + os.sep):
            raise ValueError(f"binary_paths entry keluar dari direktori build: {raw_rel}")
        if not src.is_file():
            raise FileNotFoundError(
                f"Binary hasil build tidak ditemukan pada '{rel}' (resolved: {src})."
            )

        dst_name = src.name
        if dst_name in used_names:
            stem_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rel).parent.as_posix()).strip("_")
            dst_name = f"{stem_prefix}_{src.name}" if stem_prefix else f"{len(used_names)}_{src.name}"
        used_names.add(dst_name)

        dst_bin = output_dir / dst_name
        shutil.copy2(src, dst_bin)
        digest = _sha256_file(dst_bin)
        sha_file = output_dir / f"{dst_name}.sha256"
        sha_file.write_text(f"{digest}  {dst_name}\n", encoding="utf-8")

        exported.append(
            {
                "source_rel": rel,
                "output_name": dst_name,
                "sha256_file": sha_file.name,
                "size_bytes": dst_bin.stat().st_size,
                "sha256": digest,
            }
        )
    return exported


def _maybe_save_layer2_warm_cache(
    ctx: Any,
    rust_root: Path,
    *,
    save_warm_cache: bool,
    build_exit_code: int,
    warm_existed_in_drive: bool,
    before_snap: Dict[str, Dict[str, int]],
    after_snap: Dict[str, Dict[str, int]],
    sccache_stats: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    if not save_warm_cache:
        return {"status": "skipped_disabled", "elapsed_s": round(time.monotonic() - t0, 3)}
    if build_exit_code != 0:
        return {"status": "skipped_build_failed", "elapsed_s": round(time.monotonic() - t0, 3)}

    reg_changed = after_snap["registry_git"] != before_snap["registry_git"]
    new_sccache_keys = set(after_snap["sccache"].keys()) - set(before_snap["sccache"].keys())
    before_sc_bytes = sum(before_snap["sccache"].values())
    after_sc_bytes = sum(after_snap["sccache"].values())
    sccache_objects_added = bool(new_sccache_keys) or (after_sc_bytes > before_sc_bytes)
    sccache_misses = int(sccache_stats.get("cache_misses") or 0)
    has_payload = bool(after_snap["registry_git"] or after_snap["sccache"])

    if not has_payload:
        return {"status": "skipped_empty", "elapsed_s": round(time.monotonic() - t0, 3)}

    meaningful_change = (
        (not warm_existed_in_drive)
        or reg_changed
        or (sccache_misses > 0 and sccache_objects_added)
    )
    if not meaningful_change:
        return {
            "status": "skipped_unchanged",
            "registry_changed": reg_changed,
            "sccache_misses": sccache_misses,
            "sccache_objects_added": sccache_objects_added,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    extract_root, rel_root = _tar_root_and_rel(rust_root)
    existing_targets = [
        f"{rel_root}/{rel_sub}"
        for rel_sub in WARM_CACHE_REL_DIRS
        if (rust_root / rel_sub).exists()
    ]
    if not existing_targets:
        return {"status": "skipped_empty", "elapsed_s": round(time.monotonic() - t0, 3)}

    ctx.report_progress(86, f"Mengemas & mengunggah Layer 2 warm cache ({LAYER2_ARCHIVE_NAME})...")
    with tempfile.TemporaryDirectory(prefix="rust_l2_pack_") as td:
        arch_path = Path(td) / LAYER2_ARCHIVE_NAME
        subprocess.run(
            [
                "tar",
                "--use-compress-program=zstd -T0 -3",
                "-cf",
                str(arch_path),
                "-C",
                str(extract_root),
                *existing_targets,
            ],
            check=True,
        )
        digest = _sha256_file(arch_path)
        size_bytes = arch_path.stat().st_size
        new_id = _upload_cache_file_atomic(
            ctx.drive_io,
            arch_path,
            LAYER2_ARCHIVE_NAME,
            str(ctx.job_id),
            mime_type="application/zstd",
            app_properties={"sha256": digest},
        )

    try:
        (rust_root / WARM_CACHE_MARKER_NAME).write_text(
            json.dumps(
                {
                    "file_id": new_id,
                    "sha256": digest,
                    "restored_at_epoch": int(time.time()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    return {
        "status": "updated_and_uploaded",
        "file_id": new_id,
        "sha256": digest,
        "archive_bytes": size_bytes,
        "registry_changed": reg_changed,
        "sccache_misses": sccache_misses,
        "sccache_objects_added": sccache_objects_added,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _format_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.2f} MB ({n_bytes:,} B)"
    if n_bytes >= 1024:
        return f"{n_bytes / 1024:.1f} KB ({n_bytes:,} B)"
    return f"{n_bytes} B"


def _write_summary(
    output_dir: Path,
    *,
    job_id: str,
    build_cmd: str,
    workdir: Path,
    source_subdir: Optional[str],
    extracted_archive: Optional[str],
    exit_code: int,
    timings: Dict[str, float],
    layer1_restore: Dict[str, Any],
    layer2_restore: Dict[str, Any],
    update_info: Dict[str, Any],
    layer2_save: Dict[str, Any],
    sccache_stats: Dict[str, Any],
    binaries: Sequence[Dict[str, Any]],
    build_tail: str,
) -> Path:
    status_label = "SUCCESS" if exit_code == 0 else "FAILED"
    hit_rate = sccache_stats.get("hit_rate_pct")
    hit_rate_str = f"{hit_rate:.2f}%" if isinstance(hit_rate, (int, float)) else "n/a"

    lines: List[str] = [
        f"# Rust Build Summary (`{job_id}`)",
        "",
        f"- **Status:** `{status_label}` (exit code `{exit_code}`)",
        f"- **Build Command:** `{build_cmd}`",
        f"- **Workdir:** `{workdir}`"
        + (f" (`source_subdir`: `{source_subdir}`)" if source_subdir else "")
        + (f" — extracted `{extracted_archive}`" if extracted_archive else ""),
        "",
        "## Durasi per Tahap",
        "| Tahap | Durasi (detik) |",
        "| :--- | ---: |",
        f"| Restore Layer 1 (`{LAYER1_ARCHIVE_NAME}`) | {timings.get('restore_layer1_s', 0.0):.2f}s |",
        f"| Restore Layer 2 (`{LAYER2_ARCHIVE_NAME}`) | {timings.get('restore_layer2_s', 0.0):.2f}s |",
        f"| Smart Auto-Update | {timings.get('auto_update_s', 0.0):.2f}s |",
        f"| Ekstraksi Sumber | {timings.get('extract_source_s', 0.0):.2f}s |",
        f"| Build (`build_cmd`) | {timings.get('build_s', 0.0):.2f}s |",
        f"| Ekspor Binary & SHA-256 | {timings.get('export_binaries_s', 0.0):.2f}s |",
        f"| Save Layer 2 (`{LAYER2_ARCHIVE_NAME}`) | {timings.get('save_layer2_s', 0.0):.2f}s |",
        f"| **Total** | **{timings.get('total_s', 0.0):.2f}s** |",
        "",
        "## Status 2-Layer Cache",
        f"- **`{LAYER1_ARCHIVE_NAME}` (Layer 1 — Toolchain):** restore=`{layer1_restore.get('status')}`, auto_update=`{update_info.get('status')}`"
        + (
            f" (diperbarui: {', '.join(update_info.get('changed_tools') or [])})"
            if update_info.get("dirty")
            else " (skip upload)"
        ),
        f"- **`{LAYER2_ARCHIVE_NAME}` (Layer 2 — Warm Build Cache):** restore=`{layer2_restore.get('status')}`, save=`{layer2_save.get('status')}`"
        + (
            f" ({_format_size(int(layer2_save['archive_bytes']))})"
            if layer2_save.get("archive_bytes")
            else ""
        ),
        "",
        "## `sccache --show-stats`",
        f"- **Hit Rate:** `{hit_rate_str}` (hits=`{sccache_stats.get('cache_hits', 0)}`, misses=`{sccache_stats.get('cache_misses', 0)}`, requests=`{sccache_stats.get('compile_requests', 0)}`)",
        "```text",
        sccache_stats.get("raw") or "(sccache stats unavailable)",
        "```",
        "",
        "## Output Binaries & SHA-256",
    ]

    if binaries:
        lines.append("| File | Ukuran | SHA-256 | Sidecar |")
        lines.append("| :--- | ---: | :--- | :--- |")
        for b in binaries:
            lines.append(
                f"| `{b['output_name']}` | {_format_size(int(b['size_bytes']))} | `{b['sha256']}` | `{b['sha256_file']}` |"
            )
    else:
        lines.append("- (tidak ada `binary_paths` yang disalin)")

    lines.extend(
        [
            "",
            "## Build Output Tail",
            "```text",
            (build_tail or "(empty)")[-6000:],
            "```",
            "",
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "SUMMARY_FOR_GEMINI.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def run(ctx: Any) -> None:
    total_t0 = time.monotonic()

    build_cmd = str(ctx.params.get("build_cmd") or "cargo build --release").strip()
    if not build_cmd:
        build_cmd = "cargo build --release"

    raw_binaries = ctx.params.get("binary_paths")
    binary_paths: List[str] = [str(p).strip() for p in (raw_binaries or []) if str(p).strip()]

    raw_subdir = ctx.params.get("source_subdir")
    source_subdir: Optional[str] = str(raw_subdir).strip() if raw_subdir is not None and str(raw_subdir).strip() else None

    auto_update = str(ctx.params.get("auto_update") or "smart").strip().lower()
    if auto_update not in ("smart", "force", "off"):
        raise ValueError(f"auto_update tidak valid: {auto_update}")

    raw_cooldown = ctx.params.get("update_cooldown_hours")
    cooldown_hours = 168.0 if raw_cooldown is None else float(raw_cooldown)

    raw_save_warm = ctx.params.get("save_warm_cache")
    save_warm_cache = True if raw_save_warm is None else bool(raw_save_warm)

    ctx.input_dir.mkdir(parents=True, exist_ok=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)

    rust_root = RUST_ENV_ROOT
    timings: Dict[str, float] = {}

    ctx.report_progress(5, "Memastikan zstd & menyiapkan environment Rust...")
    _ensure_zstd()

    layer1_restore = _restore_layer1_env(ctx, rust_root)
    timings["restore_layer1_s"] = float(layer1_restore.get("elapsed_s", 0.0))

    layer2_restore = _restore_layer2_warm_cache(ctx, rust_root)
    timings["restore_layer2_s"] = float(layer2_restore.get("elapsed_s", 0.0))

    clean_env = _build_clean_env(ctx, rust_root)

    update_info = _maybe_smart_auto_update(
        ctx,
        rust_root,
        auto_update=auto_update,
        cooldown_hours=cooldown_hours,
        sidecar_name=str(layer1_restore.get("sidecar_name") or LAYER1_SIDECAR_NAMES[0]),
        clean_env=clean_env,
    )
    timings["auto_update_s"] = float(update_info.get("elapsed_s", 0.0))

    t_src = time.monotonic()
    ctx.report_progress(38, "Menyiapkan direktori sumber Rust...")
    extract_dir = ctx.input_dir.parent / "rust_src"
    workdir, extracted_archive = _prepare_source_workspace(
        ctx.input_dir, extract_dir, source_subdir
    )
    timings["extract_source_s"] = round(time.monotonic() - t_src, 3)

    before_warm_snap = _snapshot_warm_cache(rust_root)
    # Zero sccache counters best-effort so hit/miss stats represent this build cleanly
    try:
        _run_in_rust_env(rust_root, "sccache --zero-stats", env=clean_env, cwd=workdir, timeout=15)
    except Exception:
        pass

    ctx.report_progress(45, f"Menjalankan build_cmd: {build_cmd[:120]}")
    t_build = time.monotonic()
    exit_code, build_tail = _run_build_streaming(
        rust_root,
        build_cmd,
        workdir=workdir,
        clean_env=clean_env,
    )
    timings["build_s"] = round(time.monotonic() - t_build, 3)

    sccache_raw = ""
    try:
        sc_proc = _run_in_rust_env(
            rust_root, "sccache --show-stats", env=clean_env, cwd=workdir, timeout=15
        )
        sccache_raw = (sc_proc.stdout or sc_proc.stderr or "").strip()
    except Exception as exc:
        sccache_raw = f"(sccache --show-stats error: {exc})"
    sccache_stats = _parse_sccache_stats(sccache_raw)

    after_warm_snap = _snapshot_warm_cache(rust_root)

    exported_binaries: List[Dict[str, Any]] = []
    export_err: Optional[Exception] = None
    t_exp = time.monotonic()
    if exit_code == 0 and binary_paths:
        ctx.report_progress(80, f"Menyalin {len(binary_paths)} binary & menghitung SHA-256...")
        try:
            exported_binaries = _export_binaries(workdir, ctx.output_dir, binary_paths)
        except Exception as exc:
            export_err = exc
    timings["export_binaries_s"] = round(time.monotonic() - t_exp, 3)

    effective_exit = exit_code if export_err is None else (exit_code or 1)
    layer2_save = _maybe_save_layer2_warm_cache(
        ctx,
        rust_root,
        save_warm_cache=save_warm_cache,
        build_exit_code=effective_exit,
        warm_existed_in_drive=bool(layer2_restore.get("existed_in_drive")),
        before_snap=before_warm_snap,
        after_snap=after_warm_snap,
        sccache_stats=sccache_stats,
    )
    timings["save_layer2_s"] = float(layer2_save.get("elapsed_s", 0.0))
    timings["total_s"] = round(time.monotonic() - total_t0, 3)

    _write_summary(
        ctx.output_dir,
        job_id=str(ctx.job_id),
        build_cmd=build_cmd,
        workdir=workdir,
        source_subdir=source_subdir,
        extracted_archive=extracted_archive,
        exit_code=effective_exit,
        timings=timings,
        layer1_restore=layer1_restore,
        layer2_restore=layer2_restore,
        update_info=update_info,
        layer2_save=layer2_save,
        sccache_stats=sccache_stats,
        binaries=exported_binaries,
        build_tail=build_tail if export_err is None else f"{build_tail}\n\n[binary export error] {export_err}".strip(),
    )

    if exit_code != 0:
        raise RuntimeError(f"rust_build exit {exit_code}:\n{build_tail[-2000:]}")
    if export_err is not None:
        raise export_err

    ctx.report_progress(92, "rust_build selesai.")
