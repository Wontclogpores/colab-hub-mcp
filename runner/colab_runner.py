"""Detached Colab-Hub runner executed inside Google Colab Pro VM."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from drive_io import DriveIO, JobRevokedError
from reporting import truncate_utf8_bytes

# Prevent transformers from importing Colab's system TensorFlow (Python 3.13 + NumPy 2.x np.issubdtype crash)
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"

MAX_SUMMARY_BYTES = 65_536
MAX_PREVIEW_CHART_BYTES = 1_500_000
HEARTBEAT_INTERVAL_SEC = 60.0

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_GOOGLE_OAUTH_RE = re.compile(r"\bya29\.[A-Za-z0-9._\-]{10,}\b")
_GH_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b")
_BEARER_HEADER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',;\\}\])]+")
_JOB_SECRET_HEADER_RE = re.compile(r"(?i)(x-job-secret\s*[:=]\s*)[^\s\"',;\\}\])]+")


def redact_secrets(text: str, secrets: Iterable[Optional[str]] = ()) -> str:
    """Scrub runtime secrets (HF_TOKEN, job_secret, Google access tokens, Bearer headers) before webhook emission."""
    if not text:
        return text
    out = str(text)
    exact = sorted(
        {str(s) for s in secrets if isinstance(s, str) and len(s) >= 6},
        key=len,
        reverse=True,
    )
    for sec in exact:
        out = out.replace(sec, "[REDACTED]")
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    out = _GOOGLE_OAUTH_RE.sub("[REDACTED_OAUTH_TOKEN]", out)
    out = _GH_TOKEN_RE.sub("[REDACTED_GH_TOKEN]", out)
    out = _BEARER_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _JOB_SECRET_HEADER_RE.sub(r"\1[REDACTED]", out)
    return out


def _sanitize_webhook_payload(
    payload: Dict[str, Any],
    secrets: Iterable[Optional[str]],
) -> Dict[str, Any]:
    sanitized = dict(payload)
    for key in ("message", "error"):
        val = sanitized.get(key)
        if isinstance(val, str):
            sanitized[key] = redact_secrets(val, secrets)
    return sanitized


def _init_sentry(
    dsn: Optional[str],
    job_id: str,
    recipe: str,
    get_secrets: Callable[[], List[Optional[str]]],
) -> Any:
    """Initialize Sentry Python SDK if DSN is provided; returns sentry_sdk module or None."""
    clean_dsn = str(dsn).strip() if dsn else ""
    if not clean_dsn:
        return None
    try:
        import sentry_sdk  # type: ignore[import-not-found]
        from sentry_sdk.integrations.logging import LoggingIntegration  # type: ignore[import-not-found]
    except Exception:
        return None

    def _scrub_obj(obj: Any, secrets: List[Optional[str]]) -> Any:
        if isinstance(obj, str):
            return redact_secrets(obj, secrets)
        if isinstance(obj, dict):
            return {k: _scrub_obj(v, secrets) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_scrub_obj(v, secrets) for v in obj]
        return obj

    def _before_send(event: Dict[str, Any], _hint: Dict[str, Any]) -> Dict[str, Any]:
        secrets = get_secrets()
        return _scrub_obj(event, secrets)

    sentry_sdk.init(
        dsn=clean_dsn,
        traces_sample_rate=0.2,
        ignore_errors=[JobRevokedError],
        integrations=[LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
        before_send=_before_send,
    )
    sentry_sdk.set_tag("component", "colab-runner")
    sentry_sdk.set_tag("job_id", job_id)
    sentry_sdk.set_tag("recipe", recipe)
    return sentry_sdk


@dataclass
class RecipeContext:
    job_id: str
    recipe: str
    params: Dict[str, Any]
    input_dir: Path
    output_dir: Path
    cache_dir: Path
    drive_io: DriveIO
    tokens: Dict[str, str]
    checkpoint: Dict[str, Any]
    cache_hf_to_drive: bool
    save_checkpoint: Callable[[Dict[str, Any]], None]
    report_progress: Callable[[Optional[int], str, str], None]
    stage_timings: List[Dict[str, Any]] = None  # type: ignore[assignment]
    gpu_profile: Optional[str] = None

    def __post_init__(self) -> None:
        if self.stage_timings is None:
            self.stage_timings = []

    def log_stage(
        self,
        stage: str,
        *,
        elapsed_s: Optional[float] = None,
        device: Optional[str] = None,
        cache_status: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record and emit structured observability telemetry for a recipe sub-stage."""
        entry: Dict[str, Any] = {"stage": stage}
        if device is not None:
            entry["device"] = device
        if cache_status is not None:
            entry["cache_status"] = cache_status
        if elapsed_s is not None:
            entry["elapsed_s"] = round(float(elapsed_s), 3)
        if extra:
            entry.update(extra)
        self.stage_timings.append(entry)
        parts = [f"stage={stage}"]
        if device is not None:
            parts.append(f"device={device}")
        if cache_status is not None:
            parts.append(f"cache={cache_status}")
        if elapsed_s is not None:
            parts.append(f"elapsed={float(elapsed_s):.2f}s")
        try:
            sys.stdout.write(f"[stage_obs] job={self.job_id} recipe={self.recipe} {' '.join(parts)}\n")
            sys.stdout.flush()
        except Exception:
            pass
        return entry


def _post_webhook(
    worker_base_url: str,
    job_id: str,
    job_secret: str,
    payload: Dict[str, Any],
    max_attempts: int = 4,
    retry_delay_base: float = 2.0,
    secrets_to_redact: Iterable[Optional[str]] = (),
) -> None:
    url = f"{worker_base_url.rstrip('/')}/api/jobs/{urllib.parse.quote(job_id)}/webhook"
    clean_payload = _sanitize_webhook_payload(
        payload,
        [job_secret, os.environ.get("HF_TOKEN"), *secrets_to_redact],
    )
    data = json.dumps(clean_payload, ensure_ascii=False).encode("utf-8")
    is_critical = payload.get("event") in ("started", "completed", "failed", "checkpoint_yield")
    last_err: Optional[Exception] = None

    for attempt in range(max_attempts):
        req = urllib.request.Request(
            url,
            method="POST",
            data=data,
            headers={
                "X-Job-Secret": job_secret,
                "Content-Type": "application/json",
                "User-Agent": "ColabHubRunner/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise JobRevokedError("Webhook returned 401 Unauthorized (job cancelled/timed out)") from e
            last_err = e
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e

        if attempt + 1 < max_attempts:
            time.sleep(retry_delay_base * (2**attempt))

    if is_critical and last_err is not None:
        raise RuntimeError(f"Gagal mengirim webhook '{payload.get('event')}' setelah {max_attempts} percobaan: {last_err}") from last_err


def _truncate_head_tail(text: str, max_chars: int, head_chars: int = 600) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 64:
        return text[-max_chars:]
    head = min(head_chars, max_chars // 4)
    marker = f"\n... [truncated {len(text) - max_chars} chars] ...\n"
    if head + len(marker) >= max_chars:
        return text[-max_chars:]
    tail_len = max_chars - head - len(marker)
    marker = f"\n... [truncated {len(text) - head - tail_len} chars] ...\n"
    if head + len(marker) >= max_chars:
        return text[-max_chars:]
    tail_len = max_chars - head - len(marker)
    return f"{text[:head]}{marker}{text[-tail_len:]}"


def _format_failure_error(exc: BaseException, tb_text: str, max_chars: int = 6000) -> str:
    """Format concise, tail-preserving error summary without duplicating tracebacks or dumping -c inline args."""
    if isinstance(exc, subprocess.CalledProcessError):
        cmd_raw = exc.cmd
        if isinstance(cmd_raw, (list, tuple)):
            compact_tokens = []
            prev_tok = ""
            for tok in cmd_raw[:4]:
                s_tok = str(tok)
                if prev_tok == "-c" and len(s_tok) > 80:
                    s_tok = f"<inline -c script ({len(s_tok)} chars)>"
                elif len(s_tok) > 100:
                    s_tok = s_tok[:97] + "..."
                compact_tokens.append(s_tok)
                prev_tok = str(tok)
            cmd_head = " ".join(compact_tokens)
            if len(cmd_raw) > 4:
                cmd_head += f" ... (+{len(cmd_raw) - 4} args)"
        else:
            cmd_head = str(cmd_raw)[:160]
        parts = [f"CalledProcessError (exit {exc.returncode}): {cmd_head}"]
        sub_out = (
            (getattr(exc, "stderr", None) or "")
            + "\n"
            + (getattr(exc, "output", None) or getattr(exc, "stdout", None) or "")
        ).strip()
        if sub_out:
            parts.append("Subprocess tail:\n" + sub_out[-2500:])
        tb_frames = tb_text.strip()
        marker = "subprocess.CalledProcessError:"
        if marker in tb_frames:
            tb_frames = tb_frames.split(marker, 1)[0].strip()
        if tb_frames:
            parts.append("Traceback:\n" + tb_frames[-1500:])
        return _truncate_head_tail("\n\n".join(parts), max_chars, head_chars=500)

    exc_line = f"{type(exc).__name__}: {exc}".strip()
    tb_clean = tb_text.strip()
    if tb_clean and exc_line in tb_clean:
        combined = tb_clean
    elif tb_clean:
        combined = f"{exc_line}\n\n{tb_clean}"
    else:
        combined = exc_line
    return _truncate_head_tail(combined, max_chars, head_chars=600)


_EXIT_CODE_RE = re.compile(r"\bexit(?:\s+code)?\s+(-?\d+)\b", re.IGNORECASE)
_USER_SCRIPT_EXC_TYPES = (
    SyntaxError,
    NameError,
    TypeError,
    KeyError,
    IndexError,
    ValueError,
    AttributeError,
    ZeroDivisionError,
    ImportError,
    ModuleNotFoundError,
    AssertionError,
    FileNotFoundError,
)


def _classify_failure(exc: BaseException) -> Tuple[str, Optional[int]]:
    """Separate user/recipe script errors (exit_code != 0) from infrastructure failures."""
    if isinstance(exc, subprocess.CalledProcessError):
        return "user_script_error", int(exc.returncode)
    if isinstance(exc, SystemExit):
        if isinstance(exc.code, int) and exc.code != 0:
            return "user_script_error", exc.code
        if exc.code not in (None, 0):
            return "user_script_error", 1
    match = _EXIT_CODE_RE.search(str(exc))
    if match:
        rc = int(match.group(1))
        if rc != 0:
            return "user_script_error", rc
    if isinstance(exc, _USER_SCRIPT_EXC_TYPES):
        return "user_script_error", 1
    return "infra_error", None


def _read_job_log_tail(work: Path, safe_job_id: str, max_lines: int = 200) -> str:
    candidates = [
        work / "colab_hub_logs" / f"{safe_job_id}.log",
        Path(f"/tmp/colab_hub_logs/{safe_job_id}.log"),
        work / "job.log",
        Path("/tmp/job.log"),
    ]
    for cand in candidates:
        try:
            if cand.exists() and cand.is_file():
                lines = cand.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[-max_lines:])
        except OSError:
            continue
    return ""


def _cap_summary_file(output_dir: Path, job_id: str, recipe: str) -> Path:
    summary_path = output_dir / "SUMMARY_FOR_GEMINI.md"
    if not summary_path.exists():
        files = [
            f"- `{p.relative_to(output_dir).as_posix()}` ({p.stat().st_size} B)"
            for p in sorted(output_dir.rglob("*"))
            if p.is_file() and p.name != "_checkpoint.json"
        ]
        summary_path.write_text(
            f"# Summary — {recipe} ({job_id})\n\n## Output Files\n" + ("\n".join(files) or "- (none)") + "\n",
            encoding="utf-8",
        )
    raw = summary_path.read_bytes()
    if len(raw) > MAX_SUMMARY_BYTES:
        text = raw.decode("utf-8", errors="replace")
        notice = "\n\n... (truncated to 64 KB cap — open full output in Google Drive)\n"
        capped = truncate_utf8_bytes(text, MAX_SUMMARY_BYTES, notice)
        summary_path.write_bytes(capped.encode("utf-8"))
    return summary_path


def _bind_job_alias(alias_path: Path, target_dir: Path) -> bool:
    """Bind canonical <work>/job_input or <work>/job_output symlink to per-job dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        if alias_path.is_symlink() and alias_path.resolve() == target_dir.resolve():
            return True
    except OSError:
        pass
    try:
        if alias_path.is_symlink() or alias_path.is_file():
            alias_path.unlink()
        elif alias_path.is_dir():
            shutil.rmtree(alias_path, ignore_errors=True)
        alias_path.symlink_to(target_dir, target_is_directory=True)
        return True
    except OSError:
        return False


def _sync_dir_into(src_dir: Path, dst_dir: Path) -> int:
    """Copy files from a separate canonical dir (e.g. /tmp/job_output) into dst_dir."""
    if not src_dir.exists() or not src_dir.is_dir():
        return 0
    try:
        if src_dir.resolve() == dst_dir.resolve():
            return 0
    except OSError:
        pass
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


def _cleanup_job_alias(alias_path: Path, target_dir: Path) -> None:
    """Remove canonical alias symlink (or stale fallback dir) after job finishes."""
    try:
        if alias_path.is_symlink():
            try:
                points_here = alias_path.resolve() == target_dir.resolve()
            except OSError:
                points_here = os.readlink(alias_path) == str(target_dir)
            if points_here:
                alias_path.unlink()
        elif alias_path.is_dir():
            shutil.rmtree(alias_path, ignore_errors=True)
    except OSError:
        pass


def _load_recipe_module(recipe: str, recipes_dir: Path):
    safe = "".join(c for c in recipe if c.isalnum() or c == "_")
    mod_path = recipes_dir / f"{safe}.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Recipe module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(f"colab_recipe_{safe}", mod_path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot load recipe module: {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_disk_headroom(work: Path, current_job_dir: Path, cache_dir: Path) -> None:
    """Opportunistically prune stale per-job dirs or oldest HF hub cache entries when /tmp is low on space."""
    try:
        free_bytes = shutil.disk_usage(work).free
    except OSError:
        return

    min_free = 5 * 1024**3
    if free_bytes >= min_free:
        return

    jobs_root = work / "colab_hub_jobs"
    if jobs_root.exists():
        for entry in sorted(jobs_root.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0):
            if entry != current_job_dir and entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)

    try:
        free_bytes = shutil.disk_usage(work).free
    except OSError:
        return

    hard_floor = 3 * 1024**3
    if free_bytes >= hard_floor:
        return

    hf_hub = cache_dir / "hf" / "hub"
    if hf_hub.exists():
        candidates = sorted(
            (p for p in hf_hub.iterdir() if p.name.startswith("models--") or p.is_dir()),
            key=lambda p: p.stat().st_mtime if p.exists() else 0,
        )
        for entry in candidates:
            shutil.rmtree(entry, ignore_errors=True)
            try:
                if shutil.disk_usage(work).free >= hard_floor:
                    break
            except OSError:
                break


def collect_runtime_telemetry(
    work_root: str = "/tmp",
    include_gpu: bool = True,
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    """Collect lightweight, non-blocking runtime health metrics (timeout <= 2s)."""
    metrics: Dict[str, Any] = {}

    # 1. GPU VRAM via nvidia-smi (if available)
    if include_gpu and shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=min(2.0, max(0.1, float(timeout_sec))),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    metrics["vram_used_mb"] = int(float(parts[0]))
                    metrics["vram_total_mb"] = int(float(parts[1]))
        except Exception:
            pass

    # 2. System RAM via /proc/meminfo (Linux/Colab)
    try:
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.exists():
            mem_kb: Dict[str, int] = {}
            for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks and toks[0].isdigit():
                    mem_kb[k.strip()] = int(toks[0])
            total_kb = mem_kb.get("MemTotal")
            avail_kb = mem_kb.get("MemAvailable", mem_kb.get("MemFree"))
            if total_kb and total_kb > 0 and avail_kb is not None:
                used_kb = max(0, total_kb - avail_kb)
                metrics["ram_used_gb"] = round(used_kb / (1024.0 * 1024.0), 2)
                metrics["ram_total_gb"] = round(total_kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    # 3. Free disk space on work_root (/tmp)
    try:
        usage = shutil.disk_usage(work_root)
        metrics["tmp_free_gb"] = round(usage.free / (1024.0**3), 2)
    except Exception:
        pass

    return metrics


def _should_skip_drive_input_download(recipe: str, params: Dict[str, Any]) -> bool:
    """Return True when a recipe does not consume pipeline drive_input/drive_inputs."""
    if recipe == "shamela_bulk_export":
        source = str((params or {}).get("source") or "shamela_mcp").strip().lower()
        return source in ("shamela_mcp", "turath_mcp")
    return False


def run_job(
    config_path: Optional[str] = None,
    recipes_dir: str = "/tmp/colab_hub/recipes",
    work_root: str = "/tmp",
    drive_api_base: str = "https://www.googleapis.com/drive/v3",
    drive_upload_base: str = "https://www.googleapis.com/upload/drive/v3",
    heartbeat_interval_sec: float = HEARTBEAT_INTERVAL_SEC,
) -> None:
    effective_config_path = config_path or os.environ.get("COLAB_HUB_JOB_CONFIG") or "/tmp/job_config.json"
    cfg_file = Path(effective_config_path)
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    # Security (H6): unlink job_config.json immediately so job_secret never lingers on disk
    try:
        cfg_file.unlink()
    except OSError:
        pass

    job_id = str(cfg["job_id"])
    job_secret = str(cfg["job_secret"])
    worker_base_url = str(cfg["worker_base_url"])
    recipe = str(cfg["recipe"])
    params = dict(cfg.get("params") or {})
    drive_input = cfg.get("drive_input")
    raw_drive_inputs = cfg.get("drive_inputs")
    drive_inputs = (
        [str(x).strip() for x in raw_drive_inputs if isinstance(x, str) and str(x).strip()]
        if isinstance(raw_drive_inputs, list)
        else []
    )
    folder_ids = dict(cfg["drive_folder_ids"])
    resume = bool(cfg.get("resume_from_checkpoint", False))
    cache_hf = bool(cfg.get("cache_hf_to_drive", True))
    gpu_profile = str(cfg.get("gpu_profile") or "").strip().lower() or None

    # Force PyTorch-only backend in transformers before any recipe or venv worker runs
    os.environ["USE_TF"] = "0"
    os.environ["TRANSFORMERS_NO_TF"] = "1"
    os.environ["USE_TORCH"] = "1"
    os.environ["USE_FLAX"] = "0"

    # Prevent BLAS thread thrashing on 2-vCPU T4 runtimes
    if gpu_profile == "t4" or (os.cpu_count() is not None and os.cpu_count() <= 2):
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    # Immediate started heartbeat (~2s after launch, BEFORE uv/cache sync — prevents 3m false kills!)
    _post_webhook(
        worker_base_url,
        job_id,
        job_secret,
        {"event": "started", "message": f"Colab runner aktif ({recipe})"},
    )

    stop_hb = threading.Event()
    revoked_flag = threading.Event()
    started_mono = time.monotonic()
    dio_ref: List[Optional[DriveIO]] = [None]

    def _hb_loop() -> None:
        while not stop_hb.wait(heartbeat_interval_sec):
            sync_tel: Optional[Dict[str, Any]] = None
            try:
                cur_dio = dio_ref[0]
                if cur_dio is not None:
                    sync_tel = cur_dio.get_active_cache_sync_telemetry()
                hb_payload: Dict[str, Any] = {"event": "heartbeat", "status": "running"}
                if sync_tel is not None:
                    hb_payload["phase"] = "cache_sync"
                    hb_payload["cache_sync"] = sync_tel
                telemetry = collect_runtime_telemetry(
                    work_root,
                    include_gpu=(heartbeat_interval_sec >= 1.0),
                )
                if telemetry:
                    hb_payload["telemetry"] = telemetry
                _post_webhook(
                    worker_base_url,
                    job_id,
                    job_secret,
                    hb_payload,
                )
            except JobRevokedError:
                revoked_flag.set()
                # Terminate process group on POSIX before exiting so child CUDA/Python processes don't linger
                if os.name == "posix":
                    try:
                        os.killpg(0, signal.SIGTERM)
                    except Exception:
                        pass
                os._exit(0)
            except Exception:
                pass
            # Periodic stdout flush while running so headless Colab kernel/log stream never goes stale
            try:
                elapsed_s = int(time.monotonic() - started_mono)
                if sync_tel is not None:
                    sys.stdout.write(
                        f"[colab_runner] heartbeat job={job_id} phase=cache_sync "
                        f"bytes_downloaded={sync_tel.get('bytes_downloaded', 0)} "
                        f"total_bytes={sync_tel.get('total_bytes')} "
                        f"throughput_mbps={sync_tel.get('throughput_mbps', 0.0)} "
                        f"elapsed={elapsed_s}s\n"
                    )
                else:
                    sys.stdout.write(f"[colab_runner] heartbeat job={job_id} status=running elapsed={elapsed_s}s\n")
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass

    hb_thread = threading.Thread(target=_hb_loop, name="colab-runner-heartbeat", daemon=True)
    hb_thread.start()

    work = Path(work_root)
    work.mkdir(parents=True, exist_ok=True)
    pid_file = work / "colab_runner.pid"
    jid_file = work / "colab_runner.job_id"
    try:
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
        jid_file.write_text(job_id, encoding="utf-8")
    except OSError:
        pass

    safe_job_id = re.sub(r"[^A-Za-z0-9_-]", "", job_id) or "job"
    jobs_root = work / "colab_hub_jobs"
    job_work_dir = jobs_root / safe_job_id
    input_dir = job_work_dir / "input"
    output_dir = job_work_dir / "output"
    cache_dir = work / "lab_cache"
    custom_mod_dir = work / "custom_modules"

    # Strict cross-job isolation on persistent/locked VMs:
    # sweep stale sibling job dirs (e.g. from a cancelled os._exit(0) / SIGKILL run)
    # and wipe this job's local work dir before starting so resumed or sequential jobs start clean.
    prev_cwd: Optional[str] = None
    try:
        prev_cwd = os.getcwd()
    except OSError:
        prev_cwd = None
    if jobs_root.exists():
        for entry in list(jobs_root.iterdir()):
            if entry != job_work_dir:
                try:
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
    if job_work_dir.exists():
        # Move out of job_work_dir before recreating it cleanly (when bootstrap launched with cwd=job_work_dir)
        try:
            os.chdir(str(work))
        except OSError:
            pass
        shutil.rmtree(job_work_dir, ignore_errors=True)

    _ensure_disk_headroom(work, job_work_dir, cache_dir)
    for d in (input_dir, output_dir, cache_dir, custom_mod_dir):
        d.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(str(job_work_dir))
    except OSError:
        pass

    job_input_alias = work / "job_input"
    job_output_alias = work / "job_output"
    _bind_job_alias(job_input_alias, input_dir)
    _bind_job_alias(job_output_alias, output_dir)

    hf_cache_dir = cache_dir / "hf"
    hf_hub_dir = hf_cache_dir / "hub"
    st_cache_dir = hf_cache_dir / "sentence_transformers"
    camel_cache_dir = cache_dir / "camel"
    for d in (hf_cache_dir, hf_hub_dir, st_cache_dir, camel_cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_hub_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(st_cache_dir)
    os.environ["CAMEL_TOOLS_DATA"] = str(camel_cache_dir)

    dio = DriveIO(
        worker_base_url=worker_base_url,
        job_id=job_id,
        job_secret=job_secret,
        drive_folder_ids=folder_ids,
        drive_api_base=drive_api_base,
        drive_upload_base=drive_upload_base,
    )
    dio_ref[0] = dio

    def _active_secrets() -> List[Optional[str]]:
        return [
            job_secret,
            getattr(dio, "_access_token", None),
            os.environ.get("HF_TOKEN"),
            *(dio.extra_tokens.values() if isinstance(dio.extra_tokens, dict) else ()),
        ]

    def _on_cache_sync_hb(hb_payload: Dict[str, Any]) -> None:
        _post_webhook(
            worker_base_url,
            job_id,
            job_secret,
            hb_payload,
            secrets_to_redact=_active_secrets(),
        )

    dio.set_cache_heartbeat_callback(_on_cache_sync_hb)

    sentry_mod = _init_sentry(cfg.get("sentry_dsn"), job_id, recipe, _active_secrets)

    def report_progress(pct: Optional[int], message: str, level: str = "info") -> None:
        if sentry_mod is not None:
            try:
                bc_level = "error" if level == "error" else ("warning" if level == "warn" else "info")
                sentry_mod.add_breadcrumb(
                    category="job.progress",
                    message=redact_secrets(message, _active_secrets()),
                    level=bc_level,
                    data={"progress_pct": pct},
                )
            except Exception:
                pass
        _post_webhook(
            worker_base_url,
            job_id,
            job_secret,
            {
                "event": "progress",
                "progress_pct": pct,
                "message": message,
                "level": level,
            },
            secrets_to_redact=_active_secrets(),
        )
        try:
            sys.stdout.flush()
        except Exception:
            pass

    try:
        dio.ensure_token(force_refresh=True)

        # Download reusable custom user modules and add to PYTHONPATH
        try:
            mods = dio.download_custom_modules(custom_mod_dir)
            if mods and str(custom_mod_dir) not in sys.path:
                sys.path.insert(0, str(custom_mod_dir))
                os.environ["PYTHONPATH"] = (
                    f"{custom_mod_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)
                )
        except Exception as mod_err:
            if sentry_mod is not None:
                try:
                    sentry_mod.add_breadcrumb(
                        category="custom_modules",
                        message=redact_secrets(f"download_custom_modules skipped: {mod_err}", _active_secrets()),
                        level="warning",
                    )
                except Exception:
                    pass

        drive_input, drive_inputs = DriveIO.deduplicate_drive_refs(
            str(drive_input).strip() if drive_input else None,
            drive_inputs,
        )
        drive_sources_meta: List[Dict[str, str]] = []

        if _should_skip_drive_input_download(recipe, params):
            if drive_input or drive_inputs:
                src_label = str((params or {}).get("source") or "shamela_mcp").strip().lower()
                report_progress(
                    5,
                    f"Melewati unduhan drive_input untuk {recipe} (source='{src_label}' menarik langsung dari MCP).",
                )
        else:
            if drive_input:
                report_progress(5, f"Mengunduh input dari Drive ({drive_input})...")
                dio.resolve_and_download_input(str(drive_input), input_dir)
                drive_sources_meta.append(
                    {
                        "source_dir": ".",
                        "drive_ref": str(drive_input),
                        "normalized_ref": DriveIO.normalize_drive_ref(str(drive_input)),
                    }
                )

            if drive_inputs:
                report_progress(7, f"Mengunduh {len(drive_inputs)} fan-in inputs dari Drive...")
                dio.resolve_and_download_inputs(drive_inputs, input_dir)
                for idx, ref in enumerate(drive_inputs):
                    drive_sources_meta.append(
                        {
                            "source_dir": f"source_{idx + 1:02d}",
                            "drive_ref": ref,
                            "normalized_ref": DriveIO.normalize_drive_ref(ref),
                        }
                    )

            if drive_sources_meta:
                try:
                    (input_dir / ".drive_sources.json").write_text(
                        json.dumps(drive_sources_meta, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except OSError:
                    pass

        checkpoint = dio.load_checkpoint() if resume else {}

        ctx = RecipeContext(
            job_id=job_id,
            recipe=recipe,
            params=params,
            input_dir=input_dir,
            output_dir=output_dir,
            cache_dir=cache_dir,
            drive_io=dio,
            tokens=dict(dio.extra_tokens),
            checkpoint=checkpoint,
            cache_hf_to_drive=cache_hf,
            save_checkpoint=dio.save_checkpoint,
            report_progress=report_progress,
            gpu_profile=gpu_profile,
        )

        mod = _load_recipe_module(recipe, Path(recipes_dir))
        recipe_result = mod.run(ctx)

        if isinstance(recipe_result, dict) and recipe_result.get("checkpoint_yield") is True:
            yield_msg = str(
                recipe_result.get("message")
                or "Soft-slice checkpoint tersimpan — menjadwalkan lanjutan otomatis..."
            )
            yield_payload: Dict[str, Any] = {
                "event": "checkpoint_yield",
                "message": yield_msg,
            }
            if isinstance(recipe_result.get("progress_pct"), (int, float)):
                yield_payload["progress_pct"] = int(recipe_result["progress_pct"])
            _post_webhook(
                worker_base_url,
                job_id,
                job_secret,
                yield_payload,
                secrets_to_redact=_active_secrets(),
            )
            try:
                sys.stdout.write(f"[colab_runner] checkpoint_yield job={job_id} msg={yield_msg}\n")
                sys.stdout.flush()
            except Exception:
                pass
            return

        _sync_dir_into(job_output_alias, output_dir)
        _cap_summary_file(output_dir, job_id, recipe)
        report_progress(95, "Mengunggah hasil ke Google Drive...")
        uploaded = dio.upload_output_dir(output_dir)

        summary_file_id: Optional[str] = None
        preview_chart_file_id: Optional[str] = None
        for f in uploaded:
            if f["name"] == "SUMMARY_FOR_GEMINI.md":
                summary_file_id = f["drive_id"]
            if f["name"] == "preview_chart.png" and int(f["size_bytes"]) <= MAX_PREVIEW_CHART_BYTES:
                preview_chart_file_id = f["drive_id"]

        out_folder_id = folder_ids["job_output"]
        _post_webhook(
            worker_base_url,
            job_id,
            job_secret,
            {
                "event": "completed",
                "message": f"Selesai ({len(uploaded)} file diunggah)",
                "summary_file_id": summary_file_id,
                "preview_chart_file_id": preview_chart_file_id,
                "result_files": uploaded,
                "drive_output_folder_id": out_folder_id,
                "drive_output_url": f"https://drive.google.com/drive/folders/{out_folder_id}",
            },
            secrets_to_redact=_active_secrets(),
        )
    except JobRevokedError:
        return
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            return
        failure_kind, exit_code = _classify_failure(exc)
        is_user_script_error = failure_kind == "user_script_error"
        if sentry_mod is not None:
            try:
                sentry_mod.capture_exception(exc)
            except Exception:
                pass
        tb_text = traceback.format_exc()
        secrets = _active_secrets()
        err_text = redact_secrets(
            _format_failure_error(exc, tb_text, max_chars=6000),
            secrets,
        )

        # Best-effort upload redacted ERROR_LOG.txt (full traceback + /tmp job log tail)
        # and SUMMARY_FOR_GEMINI.md (if recipe wrote one before raising) before teardown
        out_folder_id = folder_ids.get("job_output")
        failed_summary_file_id: Optional[str] = None
        if out_folder_id:
            try:
                summary_path = output_dir / "SUMMARY_FOR_GEMINI.md"
                if summary_path.exists() and summary_path.is_file():
                    _cap_summary_file(output_dir, job_id, recipe)
                    summary_text = summary_path.read_text(encoding="utf-8", errors="replace")
                    summary_path.write_text(redact_secrets(summary_text, secrets), encoding="utf-8")
                    uploaded_summary = dio.upload_file_resumable(
                        summary_path,
                        parent_id=out_folder_id,
                        name="SUMMARY_FOR_GEMINI.md",
                        mime_type="text/markdown",
                    )
                    failed_summary_file_id = str(uploaded_summary.get("id") or "") or None
            except Exception as sum_upload_exc:
                if sentry_mod is not None:
                    try:
                        sentry_mod.add_breadcrumb(
                            category="error_summary_upload",
                            message=redact_secrets(f"SUMMARY_FOR_GEMINI.md upload on failure failed: {sum_upload_exc}", secrets),
                            level="warning",
                        )
                    except Exception:
                        pass
            try:
                log_tail = _read_job_log_tail(work, safe_job_id, max_lines=200)
                err_log_body = (
                    f"job_id: {job_id}\n"
                    f"recipe: {recipe}\n"
                    f"failure_kind: {failure_kind}\n"
                    f"exit_code: {exit_code if exit_code is not None else 'n/a'}\n"
                    f"error: {type(exc).__name__}: {exc}\n\n"
                    f"=== TRACEBACK ===\n{tb_text.strip()}\n\n"
                    f"=== JOB LOG TAIL (last 200 lines) ===\n{log_tail or '(unavailable)'}\n"
                )
                err_log_path = output_dir / "ERROR_LOG.txt"
                err_log_path.write_text(redact_secrets(err_log_body, secrets), encoding="utf-8")
                dio.upload_file_resumable(
                    err_log_path,
                    parent_id=out_folder_id,
                    name="ERROR_LOG.txt",
                    mime_type="text/plain",
                )
            except Exception as err_upload_exc:
                if sentry_mod is not None:
                    try:
                        sentry_mod.add_breadcrumb(
                            category="error_log_upload",
                            message=redact_secrets(f"ERROR_LOG.txt upload failed: {err_upload_exc}", secrets),
                            level="warning",
                        )
                    except Exception:
                        pass

        # Mark job failed immediately; user script errors (exit_code != 0) MUST NOT trigger auto-resume.
        failed_payload: Dict[str, Any] = {
            "event": "failed",
            "error": err_text,
            "failure_kind": failure_kind,
            "retryable": not is_user_script_error,
            "auto_resume": False,
        }
        if failed_summary_file_id:
            failed_payload["summary_file_id"] = failed_summary_file_id
        if exit_code is not None:
            failed_payload["exit_code"] = exit_code

        try:
            _post_webhook(
                worker_base_url,
                job_id,
                job_secret,
                failed_payload,
                secrets_to_redact=secrets,
            )
        except Exception as wh_err:
            if sentry_mod is not None:
                try:
                    sentry_mod.add_breadcrumb(
                        category="webhook",
                        message=redact_secrets(f"failed webhook delivery error: {wh_err}", secrets),
                        level="warning",
                    )
                except Exception:
                    pass
    finally:
        stop_hb.set()
        if sentry_mod is not None:
            try:
                sentry_mod.flush(timeout=5.0)
            except Exception:
                pass
        if prev_cwd and Path(prev_cwd).exists():
            try:
                os.chdir(prev_cwd)
            except OSError:
                pass
        else:
            try:
                os.chdir(str(work))
            except OSError:
                pass
        _cleanup_job_alias(job_input_alias, input_dir)
        _cleanup_job_alias(job_output_alias, output_dir)
        shutil.rmtree(job_work_dir, ignore_errors=True)
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink()
        except OSError:
            pass
        try:
            if jid_file.exists() and jid_file.read_text(encoding="utf-8").strip() == job_id:
                jid_file.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    run_job()
