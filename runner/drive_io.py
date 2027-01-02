"""Google Drive API v3 client, token broker, atomic cache sync, and checkpoint I/O."""

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HF_MODEL_BUNDLE_SLUGS: Dict[str, str] = {
    "qwen/qwen3-embedding-4b": "qwen3-embedding-4b",
    "qwen/qwen3-reranker-4b": "qwen3-reranker-4b",
    "camel-lab/bert-base-arabic-camelbert-ca": "camelbert-ca",
    "camel-lab/bert-base-arabic-camelbert-mix": "camelbert-mix",
    "camel-lab/bert-base-arabic-camelbert-mix-ner": "camelbert-mix-ner",
    "salahalhaismawi/nuqta-arabic-ocr-4b": "ocr_nuqta",
    "qwen/qwen3-vl-8b-instruct": "vision_qwen3_vl_8b",
}

# Minimum expected unique payload size (bytes) per bundle to detect & self-heal empty/corrupt archives.
HF_MODEL_MIN_BYTES: Dict[str, int] = {
    "camelbert-ca": 200 * 1024 * 1024,          # ~436 MB real weights
    "camelbert-mix": 200 * 1024 * 1024,
    "camelbert-mix-ner": 200 * 1024 * 1024,
    "qwen3-embedding-4b": 2 * 1024 * 1024 * 1024,
    "qwen3-reranker-4b": 2 * 1024 * 1024 * 1024,
    "ocr_nuqta": 2 * 1024 * 1024 * 1024,
    "vision_qwen3_vl_8b": 4 * 1024 * 1024 * 1024,
}


def build_isolated_hf_env(
    hf_cache_dir: Path,
    hf_token: str = "",
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return an isolated HF environment overriding HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE and clearing stale TRANSFORMERS_CACHE."""
    env = dict(os.environ if base_env is None else base_env)
    hub_dir = Path(hf_cache_dir) / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(hf_cache_dir)
    env["HF_HUB_CACHE"] = str(hub_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    env["SENTENCE_TRANSFORMERS_HOME"] = str(hf_cache_dir)
    env["USE_TF"] = "0"
    env["TRANSFORMERS_NO_TF"] = "1"
    env["USE_TORCH"] = "1"
    env["USE_FLAX"] = "0"
    env.pop("TRANSFORMERS_CACHE", None)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    return env


def measure_hf_payload_bytes(root_dir: Path, rel_paths: Optional[Sequence[str]] = None) -> Tuple[int, bool]:
    """Measure unique payload bytes (resolving symlinks with inode dedup) and whether model weight files exist under root_dir."""
    if not root_dir.exists():
        return 0, False
    targets = [root_dir / rel for rel in rel_paths] if rel_paths else [root_dir]
    total_bytes = 0
    has_weights = False
    seen_inodes: set[Tuple[int, int]] = set()
    seen_paths: set[str] = set()
    weight_exts = (".safetensors", ".bin", ".pt", ".onnx", ".gguf", ".model")
    blob_dirs = {"blobs", "xet", ".xet"}
    for base in targets:
        if not base.exists():
            continue
        it = [base] if base.is_file() else base.rglob("*")
        for p in it:
            name = p.name
            if name.startswith(".colab_hub_cache_") or name.endswith(".lock"):
                continue
            if p.is_symlink():
                try:
                    target_p = p.resolve(strict=True)
                except OSError:
                    continue
                if not target_p.is_file():
                    continue
            else:
                if not p.is_file():
                    continue
                target_p = p
            try:
                st = target_p.stat()
            except OSError:
                continue
            sz = int(st.st_size)
            lower_name = name.lower()
            lower_target = target_p.name.lower()
            parts_lower = {part.lower() for part in target_p.parts} | {part.lower() for part in p.parts}
            # Recognize weight extensions on either symlink or resolved target, plus large blobs (>= 10 MiB) in blobs/ or xet/
            if (
                (sz > 0 and (lower_name.endswith(weight_exts) or lower_target.endswith(weight_exts)))
                or (bool(parts_lower & blob_dirs) and sz >= 10 * 1024 * 1024)
            ):
                has_weights = True
            ino_key = (int(st.st_dev), int(st.st_ino))
            if st.st_ino:
                if ino_key in seen_inodes:
                    continue
                seen_inodes.add(ino_key)
            else:
                resolved_key = str(target_p)
                if resolved_key in seen_paths:
                    continue
                seen_paths.add(resolved_key)
            total_bytes += sz
    return total_bytes, has_weights


def hf_model_bundle_name(model_id: str) -> str:
    """Resolve a HuggingFace model identifier to its isolated per-model cache bundle name."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        return "hf-model"
    lowered = cleaned.lower()
    if lowered in HF_MODEL_BUNDLE_SLUGS:
        return HF_MODEL_BUNDLE_SLUGS[lowered]
    tail = lowered.replace("\\", "/").strip("/").split("/")[-1]
    slug = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-")
    return slug or "hf-model"


def _find_hf_model_rel_paths(
    hf_cache_dir: Path,
    model_id: str,
    *,
    include_shared: bool = True,
) -> List[str]:
    """Return existing relative paths inside `hf_cache_dir` belonging to `model_id` (case-insensitive fallback + optional blobs/xet)."""
    cleaned = str(model_id or "").strip().replace("\\", "/")
    if not cleaned or not hf_cache_dir.exists():
        return []
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 2:
        org, repo = parts[-2], parts[-1]
        candidates = (
            f"hub/models--{org}--{repo}",
            f"models--{org}--{repo}",
            f"sentence_transformers/{org}_{repo}",
            f"sentence_transformers/models--{org}--{repo}",
            f"{org}_{repo}",
            repo,
        )
    else:
        repo = parts[0]
        candidates = (
            f"hub/models--{repo}",
            f"models--{repo}",
            f"sentence_transformers/{repo}",
            repo,
        )
    found: List[str] = []
    seen: set[str] = set()

    def _add(rel_str: str) -> None:
        norm = rel_str.replace("\\", "/")
        if norm not in seen:
            seen.add(norm)
            found.append(norm)

    for rel in candidates:
        if (hf_cache_dir / rel).exists():
            _add(rel)

    # Case-insensitive fallback (e.g. lowercase model_id vs mixed-case models--Qwen--Qwen3-Embedding-4B on Linux)
    candidate_lowers = {c.lower() for c in candidates}
    for parent_rel in ("", "hub", "sentence_transformers"):
        parent_dir = hf_cache_dir / parent_rel if parent_rel else hf_cache_dir
        if not parent_dir.is_dir():
            continue
        try:
            for child in parent_dir.iterdir():
                rel = f"{parent_rel}/{child.name}" if parent_rel else child.name
                if rel.lower() in candidate_lowers:
                    _add(rel)
        except OSError:
            continue

    if include_shared:
        for shared_rel in ("blobs", "hub/blobs", "xet", "hub/xet", ".xet", "hub/.xet"):
            if (hf_cache_dir / shared_rel).exists():
                _add(shared_rel)

    return found


class JobRevokedError(RuntimeError):
    """Raised when the Cloudflare Worker returns HTTP 401 (job cancelled/timed out)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_local_name(raw_name: str, fallback: str) -> str:
    """Sanitize untrusted Google Drive file/folder names against local path traversal."""
    cleaned = (raw_name or "").replace("/", "_").replace("\\", "_").replace("\x00", "").strip()
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip(". ")
    if not cleaned or not cleaned.strip("_"):
        return fallback
    return cleaned[:180]


def _safe_vault_entry_name(raw_name: str, fallback: str) -> str:
    """Path-traversal-safe Drive entry name that preserves legitimate leading-dot folders like .obsidian."""
    cleaned = (raw_name or "").replace("/", "_").replace("\\", "_").replace("\x00", "").strip()
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.rstrip(". ")
    if cleaned in ("", ".", "..") or not cleaned.strip("._"):
        return fallback
    return cleaned[:180]


class DriveIO:
    def __init__(
        self,
        worker_base_url: str,
        job_id: str,
        job_secret: str,
        drive_folder_ids: Dict[str, str],
        drive_api_base: str = "https://www.googleapis.com/drive/v3",
        drive_upload_base: str = "https://www.googleapis.com/upload/drive/v3",
        token_refresh_interval_sec: float = 45 * 60,
    ) -> None:
        self.worker_base_url = worker_base_url.rstrip("/")
        self.job_id = job_id
        self.job_secret = job_secret
        self.drive_folder_ids = dict(drive_folder_ids)
        self.drive_api_base = drive_api_base.rstrip("/")
        self.drive_upload_base = drive_upload_base.rstrip("/")
        self.token_refresh_interval_sec = token_refresh_interval_sec
        self._access_token: Optional[str] = None
        self._token_fetched_at: float = 0.0
        self._token_lock = threading.Lock()
        self.extra_tokens: Dict[str, str] = {}
        self.cache_events: List[Dict[str, Any]] = []
        self.use_zstd = os.name == "posix" and shutil.which("zstd") is not None
        self._sync_state_lock = threading.Lock()
        self._active_sync_state: Optional[Dict[str, Any]] = None
        self._on_cache_heartbeat: Optional[Callable[[Dict[str, Any]], None]] = None

    def set_cache_heartbeat_callback(
        self, cb: Optional[Callable[[Dict[str, Any]], None]]
    ) -> None:
        """Register a callback invoked on cache_sync progress heartbeats."""
        self._on_cache_heartbeat = cb

    def get_active_cache_sync_telemetry(self) -> Optional[Dict[str, Any]]:
        """Return a thread-safe snapshot of active cache_sync progress, or None if idle."""
        with self._sync_state_lock:
            if self._active_sync_state is None:
                return None
            snap = dict(self._active_sync_state)
        started_at = snap.pop("started_at", None)
        if isinstance(started_at, (int, float)):
            snap["elapsed_s"] = round(max(0.0, time.monotonic() - started_at), 2)
        return snap

    @property
    def archive_ext(self) -> str:
        return ".tar.zst" if self.use_zstd else ".tar.gz"

    def ensure_token(
        self,
        force_refresh: bool = False,
        max_reauth_wait_sec: float = 900.0,
    ) -> str:
        with self._token_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._access_token
                and (now - self._token_fetched_at) < self.token_refresh_interval_sec
            ):
                return self._access_token

            url = f"{self.worker_base_url}/api/jobs/{urllib.parse.quote(self.job_id)}/tokens"
            deadline = time.monotonic() + max_reauth_wait_sec

            while True:
                req = urllib.request.Request(
                    url,
                    method="POST",
                    data=b"{}",
                    headers={
                        "X-Job-Secret": self.job_secret,
                        "Content-Type": "application/json",
                        "User-Agent": "ColabHubRunner/1.0",
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                        tok = payload.get("drive_access_token")
                        if not tok:
                            raise RuntimeError("Token broker response missing drive_access_token")
                        self._access_token = tok
                        self._token_fetched_at = time.monotonic()
                        for k in (
                            "hf_token",
                            "shamela_mcp_url",
                            "shamela_mcp_token",
                            "turath_mcp_url",
                            "turath_mcp_token",
                        ):
                            if payload.get(k):
                                self.extra_tokens[k] = str(payload[k])
                        return tok
                except urllib.error.HTTPError as e:
                    body_bytes = e.read()
                    if e.code == 401:
                        raise JobRevokedError("Job secret revoked (401 Unauthorized)") from e
                    if e.code in (429, 500, 502, 503, 504):
                        retry_after = 30.0 if e.code == 503 else 5.0
                        try:
                            err_json = json.loads(body_bytes.decode("utf-8", errors="ignore"))
                            retry_after = float(err_json.get("retry_after_sec", retry_after))
                        except Exception:
                            pass
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                f"Token broker HTTP {e.code} wait window expired"
                            ) from e
                        sleep_s = min(max(0.01, retry_after), max(0.01, deadline - time.monotonic()))
                        time.sleep(sleep_s)
                        continue
                    raise RuntimeError(f"Token broker HTTP {e.code}: {body_bytes[:200]!r}") from e
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Token broker network error: {e}") from e
                    time.sleep(min(5.0, max(0.01, deadline - time.monotonic())))
                    continue

    def _drive_request(
        self,
        method: str,
        url: str,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 60,
    ) -> Tuple[int, Dict[str, str], bytes]:
        for attempt in range(4):
            tok = self.ensure_token(force_refresh=(attempt == 1))
            hdrs = {
                "Authorization": f"Bearer {tok}",
                "User-Agent": "ColabHubRunner/1.0",
            }
            if headers:
                hdrs.update(headers)
            req = urllib.request.Request(url, method=method, data=data, headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.status, dict(resp.headers.items()), resp.read()
            except urllib.error.HTTPError as e:
                if e.code == 401 and attempt == 0:
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(15.0, 2.0 * (2**attempt)))
                    continue
                return e.code, dict(e.headers.items()), e.read()
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < 3:
                    time.sleep(min(15.0, 2.0 * (2**attempt)))
                    continue
                raise
        raise RuntimeError("Drive request failed after retries")

    def list_files(
        self,
        parent_id: str,
        name_equals: Optional[str] = None,
        page_size: int = 50,
    ) -> List[Dict[str, Any]]:
        q_parts = [f"'{parent_id}' in parents", "trashed = false"]
        if name_equals:
            escaped = name_equals.replace("'", "\\'")
            q_parts.append(f"name = '{escaped}'")
        q = urllib.parse.quote(" and ".join(q_parts))
        url = (
            f"{self.drive_api_base}/files?q={q}"
            f"&orderBy=modifiedTime%20desc&pageSize={page_size}"
            f"&fields=files(id,name,mimeType,size,modifiedTime,appProperties)"
        )
        status, _, body = self._drive_request("GET", url)
        if status != 200:
            raise RuntimeError(f"Drive list_files HTTP {status}: {body[:200]!r}")
        return json.loads(body.decode("utf-8")).get("files", [])

    def get_file_meta(self, file_id: str) -> Optional[Dict[str, Any]]:
        url = (
            f"{self.drive_api_base}/files/{urllib.parse.quote(file_id)}"
            f"?fields=id,name,mimeType,size,trashed,appProperties"
        )
        status, _, body = self._drive_request("GET", url)
        if status == 404:
            return None
        if status != 200:
            raise RuntimeError(f"Drive get_file_meta HTTP {status}: {body[:200]!r}")
        return json.loads(body.decode("utf-8"))

    def download_file(
        self,
        file_id: str,
        dst_path: Path,
        *,
        chunk_size: int = 4 * 1024 * 1024,
        timeout: int = 300,
        resumable: bool = True,
        part_path: Optional[Path] = None,
        expected_total_bytes: Optional[int] = None,
        stall_timeout_sec: float = 180.0,
        on_progress: Optional[Callable[[int, Optional[int], float], None]] = None,
    ) -> Path:
        """Stream a Drive file directly to disk with HTTP Range resume and stall detection."""
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{self.drive_api_base}/files/{urllib.parse.quote(file_id)}?alt=media"
        tmp_path = (
            part_path
            if part_path is not None
            else dst_path.parent / f".{dst_path.name}.part.{os.getpid()}.{threading.get_ident()}"
        )
        read_chunk = max(64 * 1024, int(chunk_size))
        sock_timeout = min(int(timeout), max(5, int(stall_timeout_sec)))
        if int(timeout) >= 60:
            sock_timeout = min(sock_timeout, 60)

        last_progress_mono = time.monotonic()

        for attempt in range(4):
            tok = self.ensure_token(force_refresh=(attempt == 1))
            existing_bytes = 0
            if resumable and tmp_path.exists():
                try:
                    existing_bytes = tmp_path.stat().st_size
                except OSError:
                    existing_bytes = 0
                if expected_total_bytes is not None and existing_bytes > expected_total_bytes:
                    tmp_path.unlink(missing_ok=True)
                    existing_bytes = 0
                if expected_total_bytes is not None and expected_total_bytes > 0 and existing_bytes == expected_total_bytes:
                    os.replace(tmp_path, dst_path)
                    return dst_path

            hdrs = {
                "Authorization": f"Bearer {tok}",
                "User-Agent": "ColabHubRunner/1.0",
            }
            if existing_bytes > 0:
                hdrs["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, method="GET", headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=sock_timeout) as resp:
                    status = getattr(resp, "status", 200)
                    resp_headers = getattr(resp, "headers", None)
                    total_bytes: Optional[int] = expected_total_bytes
                    if status == 206 and existing_bytes > 0:
                        file_mode = "ab"
                        bytes_downloaded = existing_bytes
                        if resp_headers is not None:
                            cr = resp_headers.get("Content-Range")
                            if isinstance(cr, str):
                                m_cr = re.search(r"/(\d+)\s*$", cr)
                                if m_cr:
                                    total_bytes = int(m_cr.group(1))
                    elif status == 200:
                        file_mode = "wb"
                        bytes_downloaded = 0
                        if resp_headers is not None and total_bytes is None:
                            cl = resp_headers.get("Content-Length")
                            if cl is not None and str(cl).isdigit():
                                total_bytes = int(cl)
                    else:
                        raise RuntimeError(f"Drive download_file HTTP {status} for {file_id}")

                    win_t0 = time.monotonic()
                    win_bytes = 0
                    last_progress_mono = win_t0
                    with tmp_path.open(file_mode) as out_f:
                        while True:
                            chunk = resp.read(read_chunk)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            n_chunk = len(chunk)
                            bytes_downloaded += n_chunk
                            win_bytes += n_chunk
                            now_m = time.monotonic()
                            last_progress_mono = now_m
                            dt = max(now_m - win_t0, 1e-6)
                            mbps = (win_bytes / (1024 * 1024)) / dt
                            if dt >= 5.0:
                                win_t0 = now_m
                                win_bytes = 0
                            if on_progress is not None:
                                on_progress(bytes_downloaded, total_bytes, mbps)
                os.replace(tmp_path, dst_path)
                return dst_path
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    if (
                        expected_total_bytes is not None
                        and tmp_path.exists()
                        and tmp_path.stat().st_size == expected_total_bytes
                    ):
                        os.replace(tmp_path, dst_path)
                        return dst_path
                    tmp_path.unlink(missing_ok=True)
                    if attempt < 3:
                        continue
                if e.code == 401 and attempt == 0:
                    if not resumable:
                        tmp_path.unlink(missing_ok=True)
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    if not resumable:
                        tmp_path.unlink(missing_ok=True)
                    time.sleep(min(15.0, 2.0 * (2**attempt)))
                    continue
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"Drive download_file HTTP {e.code} for {file_id}") from e
            except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, OSError) as e:
                if time.monotonic() - last_progress_mono >= float(stall_timeout_sec):
                    if part_path is None:
                        tmp_path.unlink(missing_ok=True)
                    raise TimeoutError(
                        f"Drive download stalled (>={int(stall_timeout_sec)}s without byte progress) for {file_id}: {e}"
                    ) from e
                if not resumable:
                    tmp_path.unlink(missing_ok=True)
                if attempt < 3:
                    time.sleep(min(15.0, 2.0 * (2**attempt)))
                    continue
                if part_path is None:
                    tmp_path.unlink(missing_ok=True)
                raise
            except Exception:
                if part_path is None or not resumable:
                    tmp_path.unlink(missing_ok=True)
                raise

        if part_path is None:
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Drive download_file failed after retries for {file_id}")

    def delete_file(self, file_id: str) -> None:
        url = f"{self.drive_api_base}/files/{urllib.parse.quote(file_id)}"
        self._drive_request("DELETE", url)

    def rename_file(self, file_id: str, new_name: str) -> None:
        url = f"{self.drive_api_base}/files/{urllib.parse.quote(file_id)}?fields=id,name"
        body = json.dumps({"name": new_name}).encode("utf-8")
        status, _, resp = self._drive_request(
            "PATCH", url, data=body, headers={"Content-Type": "application/json"}
        )
        if status != 200:
            raise RuntimeError(f"Drive rename_file HTTP {status}: {resp[:200]!r}")

    def ensure_subfolder(self, parent_id: str, name: str) -> str:
        """Return existing subfolder ID under parent_id, or create it if missing."""
        folder_mime = "application/vnd.google-apps.folder"
        for item in self.list_files(parent_id, name_equals=name, page_size=10):
            if item.get("mimeType") == folder_mime:
                return str(item["id"])
        url = f"{self.drive_api_base}/files?fields=id,name"
        meta = {"name": name, "mimeType": folder_mime, "parents": [parent_id]}
        status, _, resp = self._drive_request(
            "POST",
            url,
            data=json.dumps(meta).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=UTF-8"},
        )
        if status not in (200, 201):
            raise RuntimeError(f"Drive ensure_subfolder HTTP {status}: {resp[:200]!r}")
        return str(json.loads(resp.decode("utf-8"))["id"])

    def upload_file_resumable(
        self,
        local_path: Path,
        parent_id: str,
        name: Optional[str] = None,
        mime_type: str = "application/octet-stream",
        app_properties: Optional[Dict[str, str]] = None,
        on_chunk: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "name": name or local_path.name,
            "parents": [parent_id],
        }
        if app_properties:
            meta["appProperties"] = app_properties

        init_url = f"{self.drive_upload_base}/files?uploadType=resumable&fields=id,name,size"
        status, hdrs, resp = self._drive_request(
            "POST",
            init_url,
            data=json.dumps(meta).encode("utf-8"),
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(local_path.stat().st_size),
            },
        )
        if status not in (200, 201):
            raise RuntimeError(f"Drive resumable init HTTP {status}: {resp[:200]!r}")

        upload_uri = None
        for k, v in hdrs.items():
            if k.lower() == "location":
                upload_uri = v
                break
        if not upload_uri:
            raise RuntimeError("Drive resumable upload missing Location header")

        total_size = local_path.stat().st_size
        chunk_size = 8 * 1024 * 1024  # 8 MB multiple of 256 KB per Google Drive resumable upload spec
        if total_size <= chunk_size:
            data = local_path.read_bytes()
            put_status, _, put_body = self._drive_request(
                "PUT",
                upload_uri,
                data=data,
                headers={
                    "Content-Type": mime_type,
                    "Content-Length": str(len(data)),
                },
                timeout=600,
            )
            if put_status not in (200, 201):
                raise RuntimeError(f"Drive resumable PUT HTTP {put_status}: {put_body[:200]!r}")
            if on_chunk is not None:
                on_chunk(total_size, total_size)
            return json.loads(put_body.decode("utf-8"))

        # Stream large files (e.g. multi-GB .tar.zst caches) in 8 MB chunks without blowing VM RAM
        offset = 0
        with local_path.open("rb") as f:
            while offset < total_size:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                put_status, _, put_body = self._drive_request(
                    "PUT",
                    upload_uri,
                    data=chunk,
                    headers={
                        "Content-Type": mime_type,
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total_size}",
                    },
                    timeout=600,
                )
                offset += len(chunk)
                if on_chunk is not None:
                    on_chunk(offset, total_size)
                if put_status in (200, 201):
                    return json.loads(put_body.decode("utf-8"))
                if put_status != 308:
                    raise RuntimeError(
                        f"Drive resumable chunk PUT HTTP {put_status} at {offset - len(chunk)}: {put_body[:200]!r}"
                    )
        raise RuntimeError("Drive resumable upload finished without 200/201 response")

    # ------------------------------------------------------------------
    # Input resolution contract (Spec Section 10 #2)
    # ------------------------------------------------------------------
    def resolve_and_download_input(self, drive_input: str, input_dir: Path) -> List[Path]:
        input_dir.mkdir(parents=True, exist_ok=True)
        raw = drive_input.strip()
        m_folder = re.search(r"/folders/([A-Za-z0-9_-]+)", raw)
        m_file = re.search(r"/file/d/([A-Za-z0-9_-]+)", raw)
        m_id = re.search(r"[?&]id=([A-Za-z0-9_-]+)", raw)
        if m_folder:
            raw = m_folder.group(1)
        elif m_file:
            raw = m_file.group(1)
        elif m_id and "drive.google.com" in raw:
            raw = m_id.group(1)
        target_meta: Optional[Dict[str, Any]] = None

        # Relative path like inbox/foo.pdf or corpora/openiti/bar.txt
        known_areas = ("inbox", "outputs", "cache", "corpora", "models", "custom_modules")
        parts = [p for p in raw.strip("/").split("/") if p]
        if len(parts) >= 1 and parts[0] in known_areas:
            cur_parent = self.drive_folder_ids[parts[0]]
            if len(parts) == 1:
                target_meta = {
                    "id": cur_parent,
                    "name": parts[0],
                    "mimeType": "application/vnd.google-apps.folder",
                }
            else:
                for seg in parts[1:]:
                    matches = self.list_files(cur_parent, name_equals=seg, page_size=1)
                    if not matches:
                        raise FileNotFoundError(f"Input Drive tidak ditemukan: {raw}")
                    target_meta = matches[0]
                    cur_parent = target_meta["id"]
        else:
            target_meta = self.get_file_meta(raw)
            if not target_meta or target_meta.get("trashed"):
                raise FileNotFoundError(f"File/folder Drive ID '{raw}' tidak ditemukan.")

        assert target_meta is not None
        mime = target_meta.get("mimeType", "")
        if mime.startswith("application/vnd.google-apps.") and mime != "application/vnd.google-apps.folder":
            raise ValueError(
                f"File '{target_meta.get('name')}' adalah dokumen Google native ({mime}) yang tidak bisa diunduh biner langsung. Ekspor ke PDF/DOCX/CSV lalu letakkan di inbox/."
            )

        downloaded: List[Path] = []
        max_files = 200
        if mime == "application/vnd.google-apps.folder":
            children = self.list_files(target_meta["id"], page_size=50)
            for child in children:
                if len(downloaded) >= max_files:
                    break
                cmime = child.get("mimeType", "")
                if cmime == "application/vnd.google-apps.folder":
                    sub_dir = input_dir / _safe_local_name(str(child.get("name", "")), str(child["id"]))
                    sub_children = self.list_files(child["id"], page_size=50)
                    for sub in sub_children:
                        if len(downloaded) >= max_files:
                            break
                        if str(sub.get("mimeType", "")).startswith("application/vnd.google-apps."):
                            continue
                        safe_sub = _safe_local_name(str(sub.get("name", "")), str(sub["id"]))
                        downloaded.append(self.download_file(sub["id"], sub_dir / safe_sub))
                    continue
                if cmime.startswith("application/vnd.google-apps."):
                    continue
                safe_child = _safe_local_name(str(child.get("name", "")), str(child["id"]))
                downloaded.append(self.download_file(child["id"], input_dir / safe_child))
        else:
            safe_target = _safe_local_name(str(target_meta.get("name", "")), str(target_meta["id"]))
            downloaded.append(self.download_file(target_meta["id"], input_dir / safe_target))
        return downloaded

    @staticmethod
    def normalize_drive_ref(raw_ref: str) -> str:
        """Extract canonical Google Drive ID from URLs or return trimmed relative/ID ref."""
        raw = str(raw_ref or "").strip()
        if not raw:
            return ""
        m_folder = re.search(r"/folders/([A-Za-z0-9_-]+)", raw)
        if m_folder:
            return m_folder.group(1)
        m_file = re.search(r"/file/d/([A-Za-z0-9_-]+)", raw)
        if m_file:
            return m_file.group(1)
        m_id = re.search(r"[?&]id=([A-Za-z0-9_-]+)", raw)
        if m_id and "drive.google.com" in raw:
            return m_id.group(1)
        return raw

    @classmethod
    def deduplicate_drive_refs(
        cls,
        drive_input: Optional[str],
        drive_inputs: Sequence[str],
    ) -> Tuple[Optional[str], List[str]]:
        """Deduplicate `[drive_input, *drive_inputs]` in order using canonical Drive IDs."""
        seen: set[str] = set()
        primary: Optional[str] = None
        if drive_input is not None and str(drive_input).strip():
            primary = str(drive_input).strip()
            norm_primary = cls.normalize_drive_ref(primary)
            if norm_primary:
                seen.add(norm_primary)

        deduped: List[str] = []
        for raw_ref in drive_inputs or []:
            ref = str(raw_ref or "").strip()
            if not ref:
                continue
            norm = cls.normalize_drive_ref(ref)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            deduped.append(ref)
        return primary, deduped

    def resolve_and_download_inputs(
        self,
        drive_inputs: List[str],
        input_dir: Path,
    ) -> List[Path]:
        """Download unique Drive inputs into isolated source_XX/ subdirectories to prevent collisions."""
        _, unique_inputs = self.deduplicate_drive_refs(None, drive_inputs)
        downloaded: List[Path] = []
        for idx, ref in enumerate(unique_inputs):
            sub_dir = input_dir / f"source_{idx + 1:02d}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            downloaded.extend(self.resolve_and_download_input(ref, sub_dir))
        return downloaded

    def _list_all_children(self, folder_id: str) -> List[Dict[str, Any]]:
        """List all non-trashed children of a Drive folder across all nextPageToken pages."""
        items: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        q = urllib.parse.quote(f"'{folder_id}' in parents and trashed = false")
        while True:
            url = (
                f"{self.drive_api_base}/files?q={q}"
                f"&pageSize=100"
                f"&fields=nextPageToken,files(id,name,mimeType,size)"
            )
            if page_token:
                url += f"&pageToken={urllib.parse.quote(page_token)}"
            status, _, body = self._drive_request("GET", url)
            if status != 200:
                raise RuntimeError(f"Drive list_all_children HTTP {status}: {body[:200]!r}")
            payload = json.loads(body.decode("utf-8"))
            items.extend(payload.get("files", []))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return items

    def download_folder_recursive(
        self,
        folder_ref: str,
        dest_dir: Path,
        max_files: int = 5000,
    ) -> List[Path]:
        """Recursively download a Drive folder (ID, URL, or relative path) at arbitrary depth with pagination."""
        raw = folder_ref.strip()
        if not raw:
            raise ValueError("folder_ref tidak boleh kosong.")

        # Extract folder ID if a drive.google.com URL is provided
        m_url = re.search(r"/folders/([A-Za-z0-9_-]+)", raw)
        if m_url:
            raw = m_url.group(1)

        known_areas = (
            "inbox",
            "outputs",
            "cache",
            "corpora",
            "models",
            "custom_modules",
            "assets",
            "video_projects",
        )
        parts = [p for p in raw.strip("/").split("/") if p]
        target_meta: Optional[Dict[str, Any]] = None
        if len(parts) >= 1 and parts[0] in known_areas:
            if parts[0] in self.drive_folder_ids:
                cur_parent = self.drive_folder_ids[parts[0]]
            else:
                root_id = self.drive_folder_ids.get("root")
                if not root_id:
                    raise KeyError(f"Drive folder ID untuk '{parts[0]}' dan 'root' tidak tersedia.")
                cur_parent = self.ensure_subfolder(root_id, parts[0])
                self.drive_folder_ids[parts[0]] = cur_parent
            if len(parts) == 1:
                target_meta = {
                    "id": cur_parent,
                    "name": parts[0],
                    "mimeType": "application/vnd.google-apps.folder",
                }
            else:
                for seg in parts[1:]:
                    matches = self.list_files(cur_parent, name_equals=seg, page_size=1)
                    if not matches:
                        raise FileNotFoundError(f"Folder Drive tidak ditemukan: {folder_ref}")
                    target_meta = matches[0]
                    cur_parent = target_meta["id"]
        else:
            target_meta = self.get_file_meta(raw)
            if not target_meta or target_meta.get("trashed"):
                raise FileNotFoundError(f"Folder Drive ID '{folder_ref}' tidak ditemukan.")

        assert target_meta is not None
        if target_meta.get("mimeType") != "application/vnd.google-apps.folder":
            raise ValueError(f"Target '{folder_ref}' bukan folder Drive (mimeType={target_meta.get('mimeType')}).")

        dest_dir.mkdir(parents=True, exist_ok=True)
        downloaded: List[Path] = []
        queue: List[Tuple[str, Path]] = [(str(target_meta["id"]), dest_dir)]
        visited_folders: set[str] = set()

        while queue:
            fid, cur_dir = queue.pop(0)
            if fid in visited_folders:
                continue
            visited_folders.add(fid)
            for child in self._list_all_children(fid):
                cmime = str(child.get("mimeType", ""))
                cname = _safe_vault_entry_name(str(child.get("name", "")), str(child["id"]))
                if cmime == "application/vnd.google-apps.folder":
                    queue.append((str(child["id"]), cur_dir / cname))
                elif cmime.startswith("application/vnd.google-apps."):
                    continue
                else:
                    if len(downloaded) >= max_files:
                        raise RuntimeError(
                            f"Folder Drive '{folder_ref}' melebihi batas max_files={max_files}; "
                            "dibatalkan agar vault lama tidak terpotong diam-diam."
                        )
                    downloaded.append(self.download_file(str(child["id"]), cur_dir / cname))
        return downloaded

    # ------------------------------------------------------------------
    # Duplicate-safe atomic cache sync (Spec Section 10 #4 + S1 idempotency)
    # ------------------------------------------------------------------
    @staticmethod
    def _cache_marker_path(dst_dir: Path, bundle_name: str) -> Path:
        safe_bundle = re.sub(r"[^A-Za-z0-9_.-]+", "_", bundle_name.strip()) or "bundle"
        return dst_dir / f".colab_hub_cache_{safe_bundle}.ready"

    @staticmethod
    def _is_cache_marker_name(name: str) -> bool:
        return name.startswith(".colab_hub_cache_") and (
            name.endswith(".ready") or name.endswith(".json")
        )

    @classmethod
    def _dir_has_cache_payload(cls, dst_dir: Path) -> bool:
        if not dst_dir.exists() or not dst_dir.is_dir():
            return False
        for item in dst_dir.iterdir():
            if not cls._is_cache_marker_name(item.name):
                return True
        return False

    @classmethod
    def _write_cache_marker(
        cls,
        dst_dir: Path,
        bundle_name: str,
        *,
        sha256: str,
        archive_name: str,
    ) -> None:
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            marker = cls._cache_marker_path(dst_dir, bundle_name)
            tmp_marker = dst_dir / f"{marker.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            tmp_marker.write_text(
                json.dumps(
                    {
                        "bundle": bundle_name,
                        "sha256": sha256,
                        "archive_name": archive_name,
                        "ready": True,
                        "synced_at": round(time.time(), 3),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_marker, marker)
        except OSError:
            pass

    def _record_cache_event(
        self,
        bundle_name: str,
        status: str,
        elapsed_s: float,
        dst_dir: Path,
    ) -> None:
        ev = {
            "bundle": bundle_name,
            "status": status,
            "elapsed_s": round(float(elapsed_s), 3),
            "dst_dir": str(dst_dir),
        }
        self.cache_events.append(ev)
        try:
            sys.stdout.write(
                f"[cache_sync] bundle={bundle_name} status={status} elapsed={elapsed_s:.2f}s dst={dst_dir}\n"
            )
            sys.stdout.flush()
        except Exception:
            pass

    def _compress_dir(
        self,
        src_dir: Path,
        archive_path: Path,
        proc_ref: Optional[List[Optional[subprocess.Popen[bytes]]]] = None,
        include_paths: Optional[Sequence[str]] = None,
    ) -> None:
        targets = [p for p in (include_paths or []) if p and (src_dir / p).exists()]
        tar_targets = targets if targets else ["."]
        cmd: Optional[List[str]] = None
        if self.use_zstd:
            cmd = [
                "tar",
                "--exclude=.colab_hub_cache_*",
                "-I",
                "zstd -T0 -3",
                "-cf",
                str(archive_path),
                "-C",
                str(src_dir),
                *tar_targets,
            ]
        elif os.name == "posix" and (shutil.which("pigz") or shutil.which("gzip")) and shutil.which("tar"):
            comp = "pigz -1" if shutil.which("pigz") else "gzip -1"
            cmd = [
                "tar",
                "--exclude=.colab_hub_cache_*",
                "-I",
                comp,
                "-cf",
                str(archive_path),
                "-C",
                str(src_dir),
                *tar_targets,
            ]

        if cmd is not None:
            proc = subprocess.Popen(cmd)
            if proc_ref is not None:
                proc_ref[0] = proc
            rc = proc.wait()
            if proc_ref is not None:
                proc_ref[0] = None
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
        else:
            with tarfile.open(archive_path, "w:gz", compresslevel=1) as tf:
                if targets:
                    for rel in targets:
                        item = src_dir / rel
                        if item.exists() and not self._is_cache_marker_name(item.name):
                            tf.add(item, arcname=rel)
                else:
                    for item in src_dir.iterdir():
                        if self._is_cache_marker_name(item.name):
                            continue
                        tf.add(item, arcname=item.name)

    def _extract_archive(self, archive_path: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        if archive_path.name.endswith(".tar.zst") or ".tar.zst." in archive_path.name:
            zstd_proc = subprocess.Popen(
                ["zstd", "-dc", str(archive_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            tar_proc = subprocess.Popen(
                ["tar", "-xf", "-", "-C", str(dst_dir)],
                stdin=zstd_proc.stdout,
                stderr=subprocess.PIPE,
            )
            if zstd_proc.stdout is not None:
                zstd_proc.stdout.close()
                zstd_proc.stdout = None
            _, tar_err = tar_proc.communicate()
            _, zstd_err = zstd_proc.communicate()
            if zstd_proc.returncode != 0 or tar_proc.returncode != 0:
                z_msg = (zstd_err or b"").decode("utf-8", errors="ignore").strip()
                t_msg = (tar_err or b"").decode("utf-8", errors="ignore").strip()
                raise RuntimeError(
                    f"Streaming zstd|tar extract failed (zstd={zstd_proc.returncode}, tar={tar_proc.returncode}): {z_msg} {t_msg}".strip()
                )
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                tf.extractall(dst_dir)

    def upload_cache_bundle_atomic(
        self,
        bundle_name: str,
        src_dir: Path,
        on_heartbeat: Optional[Callable[[str], None]] = None,
        heartbeat_interval_sec: float = 40.0,
        include_paths: Optional[Sequence[str]] = None,
    ) -> str:
        cache_folder_id = self.drive_folder_ids["cache"]
        final_name = f"{bundle_name}{self.archive_ext}"
        tmp_name = f"{bundle_name}.{self.job_id}{self.archive_ext}.tmp"

        stop_evt = threading.Event()
        stage_ref = ["compressing"]
        bytes_ref = [0, 0]  # [sent_bytes, total_bytes]
        proc_ref: List[Optional[subprocess.Popen[bytes]]] = [None]
        revoked_err: List[Optional[JobRevokedError]] = [None]
        hb_thread: Optional[threading.Thread] = None
        t0 = time.monotonic()

        with self._sync_state_lock:
            self._active_sync_state = {
                "bundle": bundle_name,
                "stage": "compressing",
                "bytes_downloaded": 0,
                "total_bytes": None,
                "throughput_mbps": 0.0,
                "started_at": t0,
            }

        def _set_upload_stage(stage_key: str, display_stage: Optional[str] = None) -> None:
            stage_ref[0] = display_stage or stage_key
            with self._sync_state_lock:
                if self._active_sync_state is not None:
                    self._active_sync_state["stage"] = stage_key

        effective_hb_cb = on_heartbeat if on_heartbeat is not None else self._on_cache_heartbeat
        uses_dict_cb = on_heartbeat is None and self._on_cache_heartbeat is not None
        if effective_hb_cb is not None:
            interval = max(0.05, min(float(heartbeat_interval_sec), 45.0))

            def _hb_loop() -> None:
                while not stop_evt.wait(interval):
                    elapsed = int(time.monotonic() - t0)
                    msg = f"Cache upload '{bundle_name}' ({stage_ref[0]}, {elapsed}s)..."
                    try:
                        if uses_dict_cb:
                            snap = self.get_active_cache_sync_telemetry() or {
                                "bundle": bundle_name,
                                "stage": stage_ref[0].split()[0],
                                "bytes_downloaded": bytes_ref[0],
                                "total_bytes": bytes_ref[1] or None,
                                "throughput_mbps": 0.0,
                                "elapsed_s": float(elapsed),
                            }
                            effective_hb_cb(
                                {
                                    "event": "heartbeat",
                                    "status": "running",
                                    "phase": "cache_sync",
                                    "cache_sync": snap,
                                    "message": msg,
                                }
                            )
                        else:
                            effective_hb_cb(msg)
                    except JobRevokedError as rev_exc:
                        revoked_err[0] = rev_exc
                        p = proc_ref[0]
                        if p is not None and p.poll() is None:
                            try:
                                p.terminate()
                            except Exception:
                                pass
                        return
                    except Exception:
                        pass

            hb_thread = threading.Thread(target=_hb_loop, daemon=True)
            hb_thread.start()

        def _on_chunk(sent_bytes: int, total_bytes: int) -> None:
            if revoked_err[0] is not None:
                raise revoked_err[0]
            bytes_ref[0] = int(sent_bytes)
            bytes_ref[1] = int(total_bytes)
            sent_mb = sent_bytes / (1024 * 1024)
            total_mb = max(0.1, total_bytes / (1024 * 1024))
            elapsed_u = max(0.001, time.monotonic() - t0)
            stage_ref[0] = f"uploading {sent_mb:.0f}/{total_mb:.0f} MB"
            with self._sync_state_lock:
                if self._active_sync_state is not None:
                    self._active_sync_state["stage"] = "uploading"
                    self._active_sync_state["bytes_downloaded"] = int(sent_bytes)
                    self._active_sync_state["total_bytes"] = int(total_bytes)
                    self._active_sync_state["throughput_mbps"] = round(sent_mb / elapsed_u, 3)

        try:
            with tempfile.TemporaryDirectory() as td:
                local_arch = Path(td) / final_name
                if include_paths is not None:
                    self._compress_dir(
                        src_dir, local_arch, proc_ref=proc_ref, include_paths=include_paths
                    )
                else:
                    self._compress_dir(src_dir, local_arch, proc_ref=proc_ref)
                if revoked_err[0] is not None:
                    raise revoked_err[0]
                _set_upload_stage("hashing")
                digest = _sha256_file(local_arch)
                if revoked_err[0] is not None:
                    raise revoked_err[0]
                _set_upload_stage("uploading")
                uploaded = self.upload_file_resumable(
                    local_arch,
                    parent_id=cache_folder_id,
                    name=tmp_name,
                    app_properties={"sha256": digest},
                    on_chunk=_on_chunk,
                )
                new_id = uploaded["id"]

            if revoked_err[0] is not None:
                raise revoked_err[0]
            _set_upload_stage("finalizing")
            self.rename_file(new_id, final_name)
            # Clean up older duplicates with the same filename in cache_folder_id
            for item in self.list_files(cache_folder_id, name_equals=final_name, page_size=20):
                if item["id"] != new_id:
                    self.delete_file(item["id"])
            self._write_cache_marker(src_dir, bundle_name, sha256=digest, archive_name=final_name)
            return new_id
        finally:
            stop_evt.set()
            if hb_thread is not None:
                hb_thread.join(timeout=1.0)
            with self._sync_state_lock:
                self._active_sync_state = None

    def sync_cache_bundle(
        self,
        bundle_name: str,
        dst_dir: Path,
        *,
        force: bool = False,
        verify_remote: bool = False,
        on_heartbeat: Optional[Callable[[Dict[str, Any]], None]] = None,
        heartbeat_interval_sec: float = 60.0,
        stall_timeout_sec: float = 180.0,
    ) -> bool:
        t0 = time.monotonic()
        final_name = f"{bundle_name}{self.archive_ext}"
        marker_path = self._cache_marker_path(dst_dir, bundle_name)

        if not force and marker_path.exists() and self._dir_has_cache_payload(dst_dir):
            local_sha = ""
            try:
                marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
                local_sha = str(marker_data.get("sha256", "")).strip()
            except Exception:
                local_sha = ""

            if local_sha:
                if not verify_remote:
                    self._record_cache_event(bundle_name, "cache_hit_local", time.monotonic() - t0, dst_dir)
                    return True
                cache_folder_id = self.drive_folder_ids["cache"]
                remote_matches = self.list_files(cache_folder_id, name_equals=final_name, page_size=1)
                if remote_matches:
                    remote_sha = (remote_matches[0].get("appProperties") or {}).get("sha256", "")
                    if remote_sha and remote_sha == local_sha:
                        self._record_cache_event(
                            bundle_name, "cache_hit_local", time.monotonic() - t0, dst_dir
                        )
                        return True

        cache_folder_id = self.drive_folder_ids["cache"]
        matches = self.list_files(cache_folder_id, name_equals=final_name, page_size=1)
        if not matches:
            self._record_cache_event(bundle_name, "cache_miss", time.monotonic() - t0, dst_dir)
            return False

        latest = matches[0]
        expected_sha = (latest.get("appProperties") or {}).get("sha256", "")
        raw_size = latest.get("size")
        expected_total_bytes: Optional[int] = (
            int(raw_size) if raw_size is not None and str(raw_size).isdigit() else None
        )

        safe_bundle = re.sub(r"[^A-Za-z0-9_.-]+", "_", bundle_name.strip()) or "bundle"
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        part_path = dst_dir.parent / f".{safe_bundle}{self.archive_ext}.part"
        staging_arch = dst_dir.parent / f".{safe_bundle}.staging{self.archive_ext}"

        with self._sync_state_lock:
            self._active_sync_state = {
                "bundle": bundle_name,
                "stage": "downloading",
                "bytes_downloaded": part_path.stat().st_size if part_path.exists() else 0,
                "total_bytes": expected_total_bytes,
                "throughput_mbps": 0.0,
                "started_at": t0,
            }

        effective_hb_cb = on_heartbeat if on_heartbeat is not None else self._on_cache_heartbeat
        stop_evt = threading.Event()
        revoked_err: List[Optional[JobRevokedError]] = [None]
        hb_interval = max(0.05, float(heartbeat_interval_sec))

        def _emit_sync_hb() -> None:
            snap = self.get_active_cache_sync_telemetry()
            if not snap:
                return
            b_dl = snap.get("bytes_downloaded", 0)
            b_tot = snap.get("total_bytes")
            mbps = float(snap.get("throughput_mbps") or 0.0)
            elapsed_s = float(snap.get("elapsed_s") or 0.0)
            stage = snap.get("stage", "downloading")
            try:
                sys.stdout.write(
                    f"[cache_sync] heartbeat bundle={bundle_name} stage={stage} "
                    f"bytes_downloaded={b_dl} total_bytes={b_tot} "
                    f"throughput_mbps={mbps:.2f} elapsed={elapsed_s:.1f}s\n"
                )
                sys.stdout.flush()
            except Exception:
                pass
            if effective_hb_cb is not None:
                msg = (
                    f"Cache sync '{bundle_name}' ({stage}: "
                    f"{b_dl / (1024 * 1024):.1f}"
                    + (f"/{b_tot / (1024 * 1024):.1f}" if b_tot else "")
                    + f" MB, {mbps:.2f} MB/s)..."
                )
                try:
                    effective_hb_cb(
                        {
                            "event": "heartbeat",
                            "status": "running",
                            "phase": "cache_sync",
                            "cache_sync": snap,
                            "message": msg,
                        }
                    )
                except JobRevokedError as rev_exc:
                    revoked_err[0] = rev_exc
                except Exception:
                    pass

        def _hb_loop() -> None:
            while not stop_evt.wait(hb_interval):
                _emit_sync_hb()

        hb_thread = threading.Thread(
            target=_hb_loop, name=f"cache-sync-hb-{safe_bundle}", daemon=True
        )
        hb_thread.start()

        def _on_progress(bytes_dl: int, total_b: Optional[int], mbps: float) -> None:
            if revoked_err[0] is not None:
                raise revoked_err[0]
            with self._sync_state_lock:
                if self._active_sync_state is not None:
                    self._active_sync_state["bytes_downloaded"] = int(bytes_dl)
                    if total_b is not None:
                        self._active_sync_state["total_bytes"] = int(total_b)
                    self._active_sync_state["throughput_mbps"] = round(float(mbps), 3)

        try:
            if type(self).download_file is DriveIO.download_file:
                self.download_file(
                    latest["id"],
                    staging_arch,
                    resumable=True,
                    part_path=part_path,
                    expected_total_bytes=expected_total_bytes,
                    stall_timeout_sec=stall_timeout_sec,
                    on_progress=_on_progress,
                )
            else:
                self.download_file(latest["id"], staging_arch)

            if revoked_err[0] is not None:
                raise revoked_err[0]

            with self._sync_state_lock:
                if self._active_sync_state is not None:
                    self._active_sync_state["stage"] = "verifying"
            actual_sha = _sha256_file(staging_arch)
            if not expected_sha or actual_sha != expected_sha:
                raise ValueError("SHA-256 mismatch")

            with self._sync_state_lock:
                if self._active_sync_state is not None:
                    self._active_sync_state["stage"] = "extracting"
            self._extract_archive(staging_arch, dst_dir)
            self._write_cache_marker(
                dst_dir, bundle_name, sha256=actual_sha, archive_name=final_name
            )
            staging_arch.unlink(missing_ok=True)
            part_path.unlink(missing_ok=True)
            self._record_cache_event(bundle_name, "cache_hit_drive", time.monotonic() - t0, dst_dir)
            return True
        except JobRevokedError:
            raise
        except (ValueError, tarfile.TarError, EOFError, subprocess.CalledProcessError, RuntimeError) as exc:
            # Self-heal only on archive corruption / extract failure, not transient network stalls
            if isinstance(exc, RuntimeError) and "HTTP" in str(exc):
                self._record_cache_event(bundle_name, "cache_sync_error", time.monotonic() - t0, dst_dir)
                return False
            self.delete_file(latest["id"])
            staging_arch.unlink(missing_ok=True)
            part_path.unlink(missing_ok=True)
            if dst_dir.exists():
                shutil.rmtree(dst_dir, ignore_errors=True)
            self._record_cache_event(bundle_name, "cache_miss", time.monotonic() - t0, dst_dir)
            return False
        except (TimeoutError, urllib.error.URLError, OSError):
            # Keep .part for resume on next attempt; do not delete valid Drive archive
            staging_arch.unlink(missing_ok=True)
            self._record_cache_event(bundle_name, "cache_sync_stalled", time.monotonic() - t0, dst_dir)
            return False
        finally:
            stop_evt.set()
            hb_thread.join(timeout=1.0)
            with self._sync_state_lock:
                self._active_sync_state = None

    def sync_hf_model_cache(
        self,
        model_id: str,
        hf_cache_dir: Path,
        *,
        min_bytes: Optional[int] = None,
        **kwargs: Any,
    ) -> bool:
        """Sync an individual per-model HuggingFace cache archive with corrupt/undersized self-heal guard."""
        bundle = hf_model_bundle_name(model_id)
        hit = self.sync_cache_bundle(bundle, hf_cache_dir, **kwargs)
        if not hit:
            return False
        threshold = HF_MODEL_MIN_BYTES.get(bundle, 0) if min_bytes is None else int(min_bytes)
        if threshold > 0:
            model_rel_paths = _find_hf_model_rel_paths(hf_cache_dir, model_id, include_shared=False)
            measure_rel_paths = _find_hf_model_rel_paths(hf_cache_dir, model_id, include_shared=True)
            payload_bytes, has_weights = measure_hf_payload_bytes(hf_cache_dir, measure_rel_paths or None)
            if payload_bytes < threshold or not has_weights:
                print(
                    f"[cache_sync] WARNING: restored bundle '{bundle}' invalid/undersized "
                    f"({payload_bytes / (1024 * 1024):.2f} MB < {threshold / (1024 * 1024):.0f} MB, "
                    f"has_weights={has_weights}); purging local dir for clean rebuild.",
                    file=sys.stderr,
                )
                for rel in model_rel_paths:
                    shutil.rmtree(hf_cache_dir / rel, ignore_errors=True)
                marker = hf_cache_dir / f".colab_hub_cache_{bundle}.json"
                marker.unlink(missing_ok=True)
                return False
        return True

    def upload_hf_model_cache_atomic(
        self,
        model_id: str,
        hf_cache_dir: Path,
        *,
        min_bytes: Optional[int] = None,
        force: bool = False,
        **kwargs: Any,
    ) -> str:
        """Upload only the subpaths for `model_id` into an isolated per-model cache archive (refuses empty/corrupt caches)."""
        bundle = hf_model_bundle_name(model_id)
        if not force and self._cache_marker_path(hf_cache_dir, bundle).exists():
            print(
                f"[cache_upload] SKIPPED '{bundle}': already synced/cached locally (marker present).",
                file=sys.stderr,
            )
            return ""
        model_rel_paths = _find_hf_model_rel_paths(hf_cache_dir, model_id, include_shared=False)
        measure_rel_paths = _find_hf_model_rel_paths(hf_cache_dir, model_id, include_shared=True)
        threshold = HF_MODEL_MIN_BYTES.get(bundle, 0) if min_bytes is None else int(min_bytes)
        if threshold > 0:
            if not model_rel_paths:
                print(
                    f"[cache_upload] SKIPPED '{bundle}': no matching model subpaths under {hf_cache_dir}.",
                    file=sys.stderr,
                )
                return ""
            payload_bytes, has_weights = measure_hf_payload_bytes(hf_cache_dir, measure_rel_paths)
            if payload_bytes < threshold or not has_weights:
                print(
                    f"[cache_upload] SKIPPED '{bundle}': payload too small/incomplete "
                    f"({payload_bytes / (1024 * 1024):.2f} MB < {threshold / (1024 * 1024):.0f} MB, "
                    f"has_weights={has_weights}).",
                    file=sys.stderr,
                )
                return ""
        return self.upload_cache_bundle_atomic(
            bundle,
            hf_cache_dir,
            include_paths=measure_rel_paths or None,
            **kwargs,
        )

    def upload_job_artifact(
        self,
        local_path: Path,
        name: Optional[str] = None,
        replace_existing: bool = True,
    ) -> str:
        """Upload a single artifact file (e.g. embeddings_cache.npz) into job_output on Drive."""
        out_id = self.drive_folder_ids["job_output"]
        target_name = name or local_path.name
        uploaded = self.upload_file_resumable(local_path, parent_id=out_id, name=target_name)
        new_id = str(uploaded["id"])
        if replace_existing:
            for item in self.list_files(out_id, name_equals=target_name, page_size=10):
                if item["id"] != new_id:
                    self.delete_file(item["id"])
        return new_id

    def download_job_artifact(self, name: str, dst_path: Path) -> Optional[Path]:
        """Download a named artifact from job_output on Drive if present; return None otherwise."""
        out_id = self.drive_folder_ids["job_output"]
        matches = self.list_files(out_id, name_equals=name, page_size=1)
        if not matches:
            return None
        return self.download_file(matches[0]["id"], dst_path)

    # ------------------------------------------------------------------
    # Custom modules & checkpoint helpers
    # ------------------------------------------------------------------
    def download_custom_modules(self, dst_dir: Path) -> List[Path]:
        cmod_id = self.drive_folder_ids.get("custom_modules")
        if not cmod_id:
            return []
        files = self.list_files(cmod_id, page_size=50)
        downloaded: List[Path] = []
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            raw_name = str(f.get("name", ""))
            if raw_name.endswith(".py"):
                safe_py = _safe_local_name(raw_name, f"{f['id']}.py")
                downloaded.append(self.download_file(f["id"], dst_dir / safe_py))
        return downloaded

    def load_checkpoint(self) -> Dict[str, Any]:
        out_id = self.drive_folder_ids["job_output"]
        matches = self.list_files(out_id, name_equals="_checkpoint.json", page_size=1)
        if not matches:
            return {}
        with tempfile.TemporaryDirectory() as td:
            p = self.download_file(matches[0]["id"], Path(td) / "_checkpoint.json")
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}

    def save_checkpoint(self, data: Dict[str, Any]) -> None:
        out_id = self.drive_folder_ids["job_output"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "_checkpoint.json"
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            uploaded = self.upload_file_resumable(
                p,
                parent_id=out_id,
                name="_checkpoint.json",
                mime_type="application/json",
            )
            new_id = uploaded["id"]
        for item in self.list_files(out_id, name_equals="_checkpoint.json", page_size=10):
            if item["id"] != new_id:
                self.delete_file(item["id"])

    def upload_dir_to_folder(
        self,
        local_dir: Path,
        parent_id: str,
        exclude_names: Optional[set[str]] = None,
        replace_existing: bool = False,
        preserve_subdirs: bool = False,
        exclude_prefixes: Tuple[str, ...] = (),
        exclude_suffixes: Tuple[str, ...] = (),
        exclude_dirs: Optional[set[str]] = None,
        max_workers: int = 6,
    ) -> List[Dict[str, Any]]:
        excluded = exclude_names or set()
        excluded_dirs = exclude_dirs or set()
        folder_cache: Dict[Tuple[str, ...], str] = {(): parent_id}

        def _ensure_rel_folder(rel_parts: Tuple[str, ...]) -> str:
            if rel_parts in folder_cache:
                return folder_cache[rel_parts]
            parent_folder = _ensure_rel_folder(rel_parts[:-1])
            fid = self.ensure_subfolder(parent_folder, rel_parts[-1])
            folder_cache[rel_parts] = fid
            return fid

        def _should_skip(path: Path) -> bool:
            name = path.name
            if name in excluded:
                return True
            if exclude_prefixes and any(name.startswith(pref) for pref in exclude_prefixes):
                return True
            if exclude_suffixes and any(name.endswith(suf) for suf in exclude_suffixes):
                return True
            if excluded_dirs:
                rel_parts = path.relative_to(local_dir).parts[:-1]
                if any(part in excluded_dirs for part in rel_parts):
                    return True
            return False

        files = sorted(
            (p for p in local_dir.rglob("*") if p.is_file() and not _should_skip(p)),
            key=lambda p: (len(p.relative_to(local_dir).parts) > 1, p.relative_to(local_dir).as_posix()),
        )
        if not files:
            return []

        # Pre-resolve all target folders sequentially to avoid duplicate folder creation races
        upload_plan: List[Tuple[Path, str, str, str]] = []
        target_folders: set[str] = set()
        for path in files:
            rel_path = path.relative_to(local_dir)
            if preserve_subdirs and len(rel_path.parts) > 1:
                target_parent = _ensure_rel_folder(rel_path.parts[:-1])
                upload_name = path.name
                reported_name = rel_path.as_posix()
            else:
                target_parent = parent_id
                upload_name = rel_path.as_posix().replace("/", "__")
                reported_name = upload_name
            target_folders.add(target_parent)
            upload_plan.append((path, target_parent, upload_name, reported_name))

        # Snapshot existing filenames per target folder once when replace_existing=True
        existing_by_folder: Dict[str, Dict[str, List[str]]] = {}
        if replace_existing:
            for fid in target_folders:
                by_name: Dict[str, List[str]] = {}
                try:
                    for item in self._list_all_children(fid):
                        iname = str(item.get("name", ""))
                        iid = str(item.get("id", ""))
                        if iname and iid:
                            by_name.setdefault(iname, []).append(iid)
                except Exception:
                    pass
                existing_by_folder[fid] = by_name

        def _upload_one(item: Tuple[Path, str, str, str]) -> Dict[str, Any]:
            path, target_parent, upload_name, reported_name = item
            meta = self.upload_file_resumable(path, parent_id=target_parent, name=upload_name)
            fid = str(meta["id"])
            if replace_existing:
                old_ids = existing_by_folder.get(target_parent, {}).get(upload_name, [])
                for old_id in old_ids:
                    if old_id != fid:
                        try:
                            self.delete_file(old_id)
                        except Exception:
                            pass
            return {
                "name": reported_name,
                "size_bytes": path.stat().st_size,
                "drive_id": fid,
                "url": f"https://drive.google.com/file/d/{fid}/view",
            }

        workers = max(1, min(int(max_workers), len(upload_plan)))
        if workers <= 1 or len(upload_plan) <= 2:
            return [_upload_one(item) for item in upload_plan]

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_upload_one, upload_plan))

    def upload_output_dir(self, output_dir: Path) -> List[Dict[str, Any]]:
        out_id = self.drive_folder_ids["job_output"]
        return self.upload_dir_to_folder(
            output_dir,
            parent_id=out_id,
            exclude_names={"_checkpoint.json", "partial_tashkil.jsonl"},
            exclude_prefixes=("partial_",),
            exclude_suffixes=("_ckpt.jsonl",),
            exclude_dirs={"_checkpoints", ".checkpoints", ".tmp"},
            replace_existing=True,
            preserve_subdirs=True,
        )

    # ------------------------------------------------------------------
    # HyperFrames persistent assets & video_projects helpers
    # ------------------------------------------------------------------
    def ensure_assets_tree(self) -> Dict[str, str]:
        """Ensure Drive:/Colab-Hub/assets/ and standard subfolders exist."""
        root_id = self.drive_folder_ids["root"]
        assets_id = self.drive_folder_ids.get("assets") or self.ensure_subfolder(root_id, "assets")
        self.drive_folder_ids["assets"] = assets_id
        tree: Dict[str, str] = {"assets": assets_id}
        for sub in ("templates", "voices", "models", "audio", "fonts", "references"):
            tree[sub] = self.ensure_subfolder(assets_id, sub)
        return tree

    def ensure_video_project_dirs(self, project_id: str) -> Dict[str, str]:
        """Ensure Drive:/Colab-Hub/video_projects/<project_id>/ and stage subfolders exist."""
        clean_id = (project_id or "").strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", clean_id):
            raise ValueError(
                f"project_id tidak valid ('{project_id}'). Wajib slug [a-z0-9_-], maks 80 karakter."
            )
        root_id = self.drive_folder_ids["root"]
        vp_root = self.drive_folder_ids.get("video_projects") or self.ensure_subfolder(
            root_id, "video_projects"
        )
        self.drive_folder_ids["video_projects"] = vp_root
        proj_id = self.ensure_subfolder(vp_root, clean_id)
        dirs: Dict[str, str] = {
            "video_projects": vp_root,
            "project": proj_id,
        }
        for sub in ("bundle", "custom_scenes", "audio", "snapshots", "segments", "renders"):
            dirs[sub] = self.ensure_subfolder(proj_id, sub)
        return dirs

    def sync_assets_dir(
        self,
        subpath: str,
        dest_dir: Path,
        max_files: int = 5000,
    ) -> List[Path]:
        """Recursively sync a folder under Drive:/Colab-Hub/assets/<subpath> into dest_dir."""
        cleaned_parts = [p for p in (subpath or "").strip("/").split("/") if p]
        if any(p in (".", "..") or "\\" in p for p in cleaned_parts):
            raise ValueError(f"subpath assets tidak valid: '{subpath}'")
        ref = "assets/" + "/".join(cleaned_parts) if cleaned_parts else "assets"
        return self.download_folder_recursive(ref, dest_dir, max_files=max_files)
