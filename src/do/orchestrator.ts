import type {
  ActiveRuntimeRow,
  ColabRuntimeInfo,
  Env,
  GpuProfile,
  JobLogRow,
  JobRow,
  JobStatus,
  LockableCpuProfile,
  LockableGpuProfile,
  SqlStorageLike,
  TxRunner,
} from "../types";
import {
  formatGpuProfileLabel,
  GPU_PROFILES,
  LOCKABLE_CPU_PROFILES,
  LOCKABLE_GPU_PROFILES,
  profileToPool,
} from "../types";
import { randomHex, sha256Hex, signReauthUrl, timingSafeEqualFixed } from "../utils/crypto";
import { listCapabilities } from "../recipes/registry";
import { byteLen, validateAndNormalizeSubmission } from "../recipes/validator";
import {
  buildGpuHuntCandidates,
  DEFAULT_ANY_GPU_HUNT_ORDER,
  extractJobFallbackPolicy,
  extractJobRetentionMode,
  getComputePrefs,
  getFallbackExhaustedHint,
  getNextFallbackProfile,
  isCpuOnlyJob,
  isValidFallbackPolicy,
} from "./compute_prefs";
import { estimateRuntimeCu } from "./cu_ledger";
import { appendJobLog, pruneStorage } from "./schema";
import { reportWorkerError, reportWorkerEvent } from "../utils/sentry";
import { runTelegramAndRemindersStep } from "./notifications";
import { getPipelineStages, resolveStageDriveInput, resolveStageDriveInputs } from "./pipeline";
import {
  adoptExistingRuntime,
  clearCpuLockRequest,
  clearGpuLockRequest,
  closeRuntimeSession,
  findEvictableUnlockedIdleRuntime,
  getActiveRuntimeByName,
  getCpuLockRequest,
  getGpuLockRequest,
  getIdleTtlMs,
  getIdleWarnMs,
  getLiveCpuRuntime,
  getLiveGpuRuntime,
  getLockCheckinGraceMs,
  getLockCheckinIntervalMs,
  huntBackoffMs,
  IDLE_VERIFY_INTERVAL_MS,
  isLockableCpuProfile,
  isLockableGpuProfile,
  isRuntimeCompatibleForJob,
  listActiveRuntimes,
  pickReusableRuntime,
  registerActiveRuntime,
  releaseRuntimesState,
  releaseRuntimeForJob,
  requestCpuLockState,
  requestGpuLockState,
  setCpuLockRequest,
  setGpuLockRequest,
} from "./runtime_pool";
import {
  CACHE_SYNC_STALL_WATCHDOG_MS,
  cleanupBackoffMs,
  clearProvisionCooldown,
  computeNextAlarmAt,
  getAuthRow,
  getEffectiveProvisionCooldownUntil,
  getGpuProfileHealth,
  getPoolOccupancy,
  getProvisionCooldownUntil,
  HEARTBEAT_WATCHDOG_MS,
  isGoogleAuthValid,
  NON_DOWNLOAD_CACHE_SYNC_STAGES,
  pickNextEligibleJob,
  provisionBackoffMs,
  recordProfileProvisionFailure,
  recordProfileProvisionSuccess,
  setProvisionCooldown,
  START_WATCHDOG_MS,
  STARTUP_GRACE_MS,
  tgBackoffMs,
} from "./scheduler";
import {
  applyColabWebhook,
  cancelJobState,
  cascadeBlockedByFailure,
  createTgAction,
  enqueueSubmission,
  handlePreemptedRunningJob,
  resumeJobState,
  validateDependsOnJobId,
  type ColabWebhookPayload,
} from "./state";
import {
  getValidGoogleAccessToken,
  handleGoogleOAuthCallback,
  startGoogleOAuth,
} from "../auth/google";
import { DriveClient } from "../drive/client";
import { ColabClient } from "../colab/client";
import { buildBootstrapPython } from "../colab/bootstrap";
import { escapeHtml, formatDuration, TelegramClient, type InlineButton } from "../telegram/client";
import { handleTelegramWebhook } from "../telegram/webhook";

export interface AlarmAdapter {
  setAlarm(timeMs: number): void | Promise<void>;
  deleteAlarm(): void | Promise<void>;
}

export interface McpToolResult {
  isError: boolean;
  data: unknown;
  imageBlock?: {
    data: string;
    mimeType: string;
  };
}

export const MAX_IMAGE_ARTIFACT_BYTES = 262_144; // 256 KB ceiling for Worker CPU safety (<10ms)
const ALLOWED_IMAGE_MIMES: ReadonlySet<string> = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
]);

function inferImageMime(filename: string, mimeType: string): string | null {
  const lowMime = (mimeType || "").toLowerCase().split(";")[0]!.trim();
  if (ALLOWED_IMAGE_MIMES.has(lowMime)) return lowMime;
  const lowName = (filename || "").toLowerCase();
  if (lowName.endsWith(".png")) return "image/png";
  if (lowName.endsWith(".jpg") || lowName.endsWith(".jpeg")) return "image/jpeg";
  if (lowName.endsWith(".webp")) return "image/webp";
  return null;
}

function bytesToBase64Chunked(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

const REAUTH_ALERT_DEBOUNCE_MS = 3_600_000;
export const PRUNE_INTERVAL_MS = 6 * 60 * 60 * 1000;
export const MAX_QUICK_CELL_BYTES = 16_384;
const QUICK_CELL_SENTINEL = "__COLAB_HUB_QUICK_CELL_JSON__:";
const BINARY_EXTENSIONS: ReadonlySet<string> = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
  ".bmp",
  ".ico",
  ".tif",
  ".tiff",
  ".pdf",
  ".zip",
  ".gz",
  ".zst",
  ".tar",
  ".7z",
  ".rar",
  ".mp3",
  ".mp4",
  ".wav",
  ".m4a",
  ".ogg",
  ".flac",
  ".opus",
  ".mkv",
  ".webm",
  ".avi",
  ".mov",
  ".parquet",
  ".apkg",
  ".epub",
  ".bin",
  ".pt",
  ".pth",
  ".safetensors",
  ".onnx",
  ".faiss",
  ".index",
  ".sqlite",
  ".db",
  ".bok",
  ".docx",
  ".xlsx",
  ".pptx",
  ".exe",
  ".so",
  ".dll",
  ".pyc",
]);

function isBinaryArtifactMeta(name: string, mimeType: string): boolean {
  const lowerMime = (mimeType || "").toLowerCase();
  if (
    lowerMime.startsWith("image/") ||
    lowerMime.startsWith("audio/") ||
    lowerMime.startsWith("video/") ||
    lowerMime === "application/pdf" ||
    lowerMime === "application/zip" ||
    lowerMime === "application/gzip" ||
    lowerMime === "application/x-tar" ||
    lowerMime === "application/x-7z-compressed" ||
    lowerMime.startsWith("application/vnd.google-apps.")
  ) {
    return true;
  }
  const lowerName = (name || "").toLowerCase();
  const dot = lowerName.lastIndexOf(".");
  if (dot >= 0 && BINARY_EXTENSIONS.has(lowerName.slice(dot))) {
    return true;
  }
  return false;
}

function hasBinaryNullBytes(bytes: Uint8Array): boolean {
  const checkLen = Math.min(bytes.byteLength, 8192);
  for (let i = 0; i < checkLen; i++) {
    if (bytes[i] === 0) return true;
  }
  return false;
}

function encodeUtf8Base64(input: string): string {
  const bytes = new TextEncoder().encode(input);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function buildQuickCellPythonWrapper(code: string, timeoutSec: number): string {
  const codeB64 = encodeUtf8Base64(code);
  const lines = [
    "import base64, json, os, subprocess, sys",
    `_CODE = base64.b64decode("${codeB64}").decode("utf-8", errors="replace")`,
    "_BLOCKED_EXACT = {'HF_TOKEN','HUGGING_FACE_HUB_TOKEN','SHAMELA_MCP_TOKEN','SHAMELA_MCP_URL','TURATH_MCP_TOKEN','TURATH_MCP_URL','GITHUB_TOKEN','GH_TOKEN','GOOGLE_CLIENT_SECRET','ADMIN_SECRET','TELEGRAM_BOT_TOKEN','MCP_PATH_SECRET','SENTRY_DSN','SENTRY_COLAB_DSN','JOB_SECRET','COLAB_HUB_JOB_SECRET'}",
    "_CLEAN_ENV = {k: v for k, v in os.environ.items() if k.upper() not in _BLOCKED_EXACT and not any(tok in k.upper() for tok in ('TOKEN','SECRET','PASSWORD','API_KEY','CREDENTIAL'))}",
    "_RES = {'exit_code': 0, 'stdout': '', 'stderr': '', 'timed_out': False}",
    "try:",
    `    _p = subprocess.run([sys.executable, '-c', _CODE], env=_CLEAN_ENV, capture_output=True, text=True, timeout=${timeoutSec})`,
    "    _RES['exit_code'] = int(_p.returncode)",
    "    _RES['stdout'] = _p.stdout",
    "    _RES['stderr'] = _p.stderr",
    "except subprocess.TimeoutExpired as _te:",
    "    _RES['exit_code'] = 124",
    "    _RES['timed_out'] = True",
    "    _RES['stdout'] = (_te.stdout.decode('utf-8', errors='replace') if isinstance(_te.stdout, bytes) else (_te.stdout or ''))",
    "    _RES['stderr'] = (_te.stderr.decode('utf-8', errors='replace') if isinstance(_te.stderr, bytes) else (_te.stderr or ''))",
    `print("${QUICK_CELL_SENTINEL}" + json.dumps(_RES, ensure_ascii=False))`,
  ];
  return lines.join("\n");
}
const VALID_JOB_STATUSES: ReadonlySet<JobStatus> = new Set([
  "queued",
  "awaiting_auth",
  "blocked_by_failure",
  "starting",
  "running",
  "cancelling",
  "completed",
  "failed",
  "timed_out",
  "cancelled",
]);

/**
 * First-party recipes that pull public Hugging Face models and benefit from
 * authenticated HF Hub rate limits when env.HF_TOKEN is configured.
 * NON-NEGOTIABLE: `custom_script` MUST NEVER be in this allowlist (opt-in only via `needs_hf_token: true`).
 */
export const OPPORTUNISTIC_HF_TOKEN_RECIPES: ReadonlySet<string> = new Set([
  "audio_lecture_pipeline",
  "video_multimodal_intel",
  "hyperframes_render",
  "ocr_pdf_to_drive",
  "obsidian_vault_builder",
  "lab_morphology_semantics",
  "lab_acoustic_phonetics",
  "lab_arudh_stylometry",
  "query_semantic_index",
  "lab_tashkil_pipeline",
  "lab_text_alignment",
  "lab_turats_network",
  "lab_diachronic_lexicon",
  "lab_nahwu_syntax_profiler",
  "lab_vllm_linguistic_miner",
  "lab_balaghah_rhetoric",
  "lab_comparative_semitic",
  "lab_tahqiq_stemma",
  "lab_qiraat_phonology",
  "finetune_model",
  "bootstrap_hub",
]);

export function shouldInjectHfTokenForJob(
  job: Pick<JobRow, "recipe" | "needs_hf_token">
): boolean {
  if (job.needs_hf_token === 1) return true;
  if (job.recipe === "custom_script") return false;
  return OPPORTUNISTIC_HF_TOKEN_RECIPES.has(job.recipe);
}

export function redactSensitiveTokens(text: string, secrets: ReadonlyArray<string | undefined>): string {
  let out = text;
  const exact = Array.from(
    new Set(secrets.filter((s): s is string => typeof s === "string" && s.length >= 6))
  ).sort((a, b) => b.length - a.length);
  for (const s of exact) {
    out = out.split(s).join("[REDACTED]");
  }
  out = out.replace(/\bhf_[A-Za-z0-9]{10,}\b/g, "[REDACTED_HF_TOKEN]");
  out = out.replace(/\bya29\.[A-Za-z0-9._-]{10,}\b/g, "[REDACTED_OAUTH_TOKEN]");
  out = out.replace(/\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b/g, "[REDACTED_GH_TOKEN]");
  out = out.replace(/(authorization\s*[:=]\s*bearer\s+)[^\s"',;\\}\])]+/gi, "$1[REDACTED]");
  out = out.replace(/(x-job-secret\s*[:=]\s*)[^\s"',;\\}\])]+/gi, "$1[REDACTED]");
  return out;
}

export class OrchestratorCore {
  private readonly drive: DriveClient;
  private readonly colab: ColabClient;
  private readonly tg: TelegramClient;
  private baseUrl: string;
  private lastPruneAt: number | null = null;
  private scheduledAlarmAt: number | null | undefined = undefined;

  constructor(
    private readonly env: Env,
    private readonly sql: SqlStorageLike,
    private readonly tx: TxRunner,
    private readonly alarm: AlarmAdapter,
    initialBaseUrl: string,
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init),
    private readonly nowFn: () => number = () => Date.now()
  ) {
    this.drive = new DriveClient(sql, fetchImpl);
    this.colab = new ColabClient(fetchImpl);
    this.tg = new TelegramClient(env, sql, fetchImpl);
    this.baseUrl = initialBaseUrl;
  }

  setBaseUrl(origin: string): void {
    if (!origin || !origin.startsWith("http")) return;
    if (this.baseUrl === origin) return;
    this.baseUrl = origin;
    const existing = this.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'worker_base_url' LIMIT 1`)
      .toArray()[0];
    if (existing?.value === origin) return;
    this.sql.exec(
      `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('worker_base_url', ?, ?)`,
      origin,
      this.nowFn()
    );
  }

  private getBaseUrl(): string {
    if (this.baseUrl) return this.baseUrl;
    const row = this.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'worker_base_url' LIMIT 1`)
      .toArray()[0];
    return row?.value ?? "https://colab-hub.workers.dev";
  }

  private getCaps(): { gpu: number; cpu: number } {
    return {
      gpu: Math.max(1, Number(this.env.MAX_CONCURRENT_GPU) || 1),
      cpu: Math.max(1, Number(this.env.MAX_CONCURRENT_CPU) || 2),
    };
  }

  async recomputeNextAlarm(): Promise<number | null> {
    const nextAt = computeNextAlarmAt(this.sql, this.nowFn(), this.getCaps(), this.env);
    if (nextAt === this.scheduledAlarmAt) {
      return nextAt;
    }
    if (nextAt === null) {
      await this.alarm.deleteAlarm();
    } else {
      await this.alarm.setAlarm(nextAt);
    }
    this.scheduledAlarmAt = nextAt;
    return nextAt;
  }

  private async maybeSendReauthAlert(reason: string, urgentRuntime?: string): Promise<void> {
    const now = this.nowFn();
    const auth = getAuthRow(this.sql);
    if (
      auth?.reauth_alerted_at &&
      now - auth.reauth_alerted_at < REAUTH_ALERT_DEBOUNCE_MS &&
      !urgentRuntime
    ) {
      return;
    }
    const link = await signReauthUrl(this.getBaseUrl(), this.env.ADMIN_SECRET, 3600, now);
    const runtimeNote = urgentRuntime
      ? `\n🚨 <b>Runtime masih aktif:</b> <code>${escapeHtml(urgentRuntime)}</code> (menunggu OAuth untuk dimatikan).`
      : "";
    await this.tg.sendReply(
      `🔑 <b>Perlu Re-Auth Google OAuth</b>\n• Alasan: ${escapeHtml(reason)}${runtimeNote}\n\nKlik tombol di bawah untuk menyambungkan ulang (job tertunda akan lanjut otomatis):`,
      [[{ text: "🔗 Re-Auth Google 1-Klik", url: link }]],
      { nowMs: now }
    );
    if (auth) {
      this.sql.exec(
        `UPDATE oauth_tokens SET reauth_alerted_at = ? WHERE provider = 'google'`,
        now
      );
    }
  }

  // =========================================================================
  // 8 ANTI-TIMEOUT MCP TOOLS
  // =========================================================================

  async callMcpTool(name: string, args: Record<string, unknown>): Promise<McpToolResult> {
    const now = this.nowFn();

    if (name === "list_capabilities") {
      const zone = typeof args.zone === "string" ? args.zone : undefined;
      const recipe = typeof args.recipe === "string" ? args.recipe : undefined;
      return { isError: false, data: listCapabilities(zone, recipe) };
    }

    if (name === "list_gpu_profiles") {
      const refresh = args.refresh === true;
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      const specs = await this.colab.listRuntimeSpecs(
        tok.ok ? tok.accessToken : null,
        this.sql,
        { refresh, nowMs: now }
      );
      return {
        isError: false,
        data: {
          available_profiles: specs.available_profiles,
          compute_prefs: getComputePrefs(this.sql),
          stale: specs.stale,
          oauth_connected: tok.ok,
          oauth_note: tok.ok ? undefined : tok.message,
          specs: specs.specs,
        },
      };
    }

    if (name === "list_drive_files") {
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) {
        return { isError: true, data: { error: tok.message } };
      }
      try {
        const area = typeof args.area === "string" ? args.area : "inbox";
        const subpath = typeof args.subpath === "string" ? args.subpath : undefined;
        const query = typeof args.query === "string" ? args.query : undefined;
        const limit =
          typeof args.limit === "number" && Number.isFinite(args.limit) ? args.limit : 20;
        const res = await this.drive.listDriveFiles(tok.accessToken, {
          area,
          subpath,
          query,
          limit,
          nowMs: now,
        });
        return { isError: false, data: res };
      } catch (err) {
        reportWorkerError(err, { tool: "list_drive_files" });
        return { isError: true, data: { error: String(err) } };
      }
    }

    if (name === "submit_colab_job") {
      return this.handleSubmitColabJob(args, now);
    }

    if (name === "get_job_status") {
      const jobId = typeof args.job_id === "string" ? args.job_id : undefined;
      const pipelineId = typeof args.pipeline_id === "string" ? args.pipeline_id : undefined;
      if (jobId) {
        const job = this.sql
          .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
          .toArray()[0];
        if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };
        return { isError: false, data: this.sanitizeJobForMcp(job) };
      }
      if (pipelineId) {
        const stages = getPipelineStages(this.sql, pipelineId);
        if (stages.length === 0) {
          return { isError: true, data: { error: `Pipeline ${pipelineId} tidak ditemukan.` } };
        }
        return {
          isError: false,
          data: {
            pipeline_id: pipelineId,
            stages: stages.map((j) => this.sanitizeJobForMcp(j)),
          },
        };
      }
      const rawLimit =
        typeof args.limit === "number" && Number.isFinite(args.limit) ? args.limit : 10;
      const limit = Math.max(1, Math.min(100, Math.floor(rawLimit)));
      const rawOffset =
        typeof args.offset === "number" && Number.isFinite(args.offset) ? args.offset : 0;
      const offset = Math.max(0, Math.floor(rawOffset));
      const statusFilter =
        typeof args.status === "string" && args.status.trim()
          ? args.status.trim().toLowerCase()
          : undefined;
      if (statusFilter && !VALID_JOB_STATUSES.has(statusFilter as JobStatus)) {
        return {
          isError: true,
          data: {
            error: `Status '${statusFilter}' tidak valid. Pilih: ${Array.from(VALID_JOB_STATUSES).join(", ")}.`,
          },
        };
      }

      const totalJobs = statusFilter
        ? this.sql
            .exec<{ c: number }>(`SELECT COUNT(*) as c FROM jobs WHERE status = ?`, statusFilter)
            .one().c
        : this.sql.exec<{ c: number }>(`SELECT COUNT(*) as c FROM jobs`).one().c;

      const recent = statusFilter
        ? this.sql
            .exec<JobRow>(
              `SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?`,
              statusFilter,
              limit,
              offset
            )
            .toArray()
        : this.sql
            .exec<JobRow>(`SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?`, limit, offset)
            .toArray();
      const activeRuntimes = listActiveRuntimes(this.sql, [
        "idle",
        "busy",
        "busy_probe",
        "draining",
        "pending_delete",
      ]).map((rt) => ({
        runtime_name: rt.runtime_name,
        gpu_profile: rt.gpu_profile,
        pool: rt.pool,
        state: rt.state,
        locked: rt.locked === 1,
        retention_mode: rt.retention_mode,
        current_job_id: rt.current_job_id,
        uptime_sec: Math.max(0, Math.round((now - rt.acquired_at) / 1000)),
        idle_sec:
          rt.state === "idle" || rt.state === "draining" || rt.state === "busy_probe"
            ? Math.max(0, Math.round((now - rt.last_active_at) / 1000))
            : 0,
        estimated_cu: estimateRuntimeCu(rt.gpu_profile, rt.acquired_at, now, now),
        vram_used_mb: rt.vram_used_mb ?? null,
        vram_total_mb: rt.vram_total_mb ?? null,
        ram_used_gb: rt.ram_used_gb ?? null,
        ram_total_gb: rt.ram_total_gb ?? null,
        tmp_free_gb: rt.tmp_free_gb ?? null,
        last_telemetry_at: rt.last_telemetry_at ?? null,
      }));
      return {
        isError: false,
        data: {
          pool_occupancy: getPoolOccupancy(this.sql),
          pool_caps: this.getCaps(),
          active_runtimes: activeRuntimes,
          pending_gpu_lock: getGpuLockRequest(this.sql),
          pending_cpu_lock: getCpuLockRequest(this.sql),
          total_jobs: Number(totalJobs),
          limit,
          offset,
          status_filter: statusFilter ?? null,
          recent_jobs: recent.map((j) => this.sanitizeJobForMcp(j)),
        },
      };
    }

    if (name === "get_job_logs") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const rawLimit =
        typeof args.limit === "number" && Number.isFinite(args.limit) ? args.limit : 30;
      const limit = Math.max(1, Math.min(100, Math.floor(rawLimit)));
      const liveTail = args.live_tail === true;
      const job = this.sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
        .toArray()[0];
      if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };

      let liveOutput: string | null = null;
      if (liveTail && job.status === "running" && job.runtime_name) {
        liveOutput = await this.fetchLiveLogTail(job);
      }
      const rows = this.sql
        .exec<JobLogRow>(
          `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT ?`,
          jobId,
          limit
        )
        .toArray()
        .reverse();
      return {
        isError: false,
        data: {
          job_id: jobId,
          status: job.status,
          live_tail: liveOutput,
          logs: rows,
        },
      };
    }

    if (name === "read_job_summary") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const job = this.sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
        .toArray()[0];
      if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };

      if (!job.summary_file_id) {
        const logs = this.sql
          .exec<JobLogRow>(
            `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 20`,
            jobId
          )
          .toArray()
          .reverse();
        return {
          isError: false,
          data: {
            job_id: jobId,
            status: job.status,
            summary_available: false,
            error_msg: job.error_msg,
            drive_output_url: job.drive_output_url,
            recent_logs: logs,
          },
        };
      }

      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) {
        return { isError: true, data: { error: tok.message } };
      }
      try {
        const summary = await this.drive.readDriveFileRange(tok.accessToken, job.summary_file_id, 65_536, 8000);
        return {
          isError: false,
          data: {
            job_id: jobId,
            status: job.status,
            summary_available: true,
            drive_output_url: job.drive_output_url,
            summary_markdown: summary,
          },
        };
      } catch (err) {
        reportWorkerError(err, { tool: "get_job_result", job_id: jobId });
        return { isError: true, data: { error: `Gagal membaca summary dari Drive: ${String(err)}` } };
      }
    }

    if (name === "read_drive_artifact") {
      return this.handleReadDriveArtifact(args, now);
    }

    if (name === "run_quick_cell") {
      return this.handleRunQuickCell(args, now);
    }

    if (name === "control_job") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const action = typeof args.action === "string" ? args.action : "";
      if (action === "cancel") {
        const res = cancelJobState(this.sql, this.tx, jobId, now);
        if (!res.ok) return { isError: true, data: { error: res.error } };
        await this.recomputeNextAlarm();
        return {
          isError: false,
          data: {
            job_id: jobId,
            action: "cancel",
            already_terminal: Boolean(res.already_terminal),
            status: res.job?.status,
          },
        };
      }
      if (action === "resume") {
        const res = resumeJobState(this.sql, this.tx, jobId, now);
        if (!res.ok) return { isError: true, data: { error: res.error, code: res.code } };
        await this.recomputeNextAlarm();
        return {
          isError: false,
          data: {
            job_id: jobId,
            action: "resume",
            status: res.job?.status,
            unblocked_stages: res.unblocked_stages ?? 0,
          },
        };
      }
      return {
        isError: true,
        data: { error: `Action '${action}' tidak valid. Gunakan 'cancel' atau 'resume'.` },
      };
    }

    if (name === "release_runtime") {
      const runtimeName = typeof args.runtime_name === "string" ? args.runtime_name.trim() : undefined;
      const rawPool = typeof args.pool === "string" ? args.pool.toLowerCase() : "gpu";
      const pool: "gpu" | "cpu" | "all" =
        rawPool === "cpu" || rawPool === "all" ? rawPool : "gpu";
      const force = args.force === true;

      const rel = releaseRuntimesState(
        this.sql,
        this.tx,
        {
          runtime_name: runtimeName || undefined,
          pool,
          force,
          requireForceForLocked: true,
          reason: "manual_release",
          cancelBusyJob: (jId) => {
            cancelJobState(this.sql, this.tx, jId, now, { forceDeleteRuntime: true });
          },
        },
        now
      );

      if (!rel.ok) {
        if (rel.lockedRuntime) {
          return {
            isError: true,
            data: {
              error: `Runtime ${rel.lockedRuntime.runtime_name} sedang terkunci (locked: true). Penghapusan runtime terkunci hanya diizinkan dengan release_runtime(force: true).`,
              runtime_name: rel.lockedRuntime.runtime_name,
              locked: true,
            },
          };
        }
        const busyRt = rel.busyRuntime!;
        return {
          isError: true,
          data: {
            error: `Runtime ${busyRt.runtime_name} sedang menjalankan job ${busyRt.current_job_id}. Batalkan job dulu atau kirim force: true.`,
            runtime_name: busyRt.runtime_name,
            current_job_id: busyRt.current_job_id,
          },
        };
      }

      if (rel.released.length > 0) {
        // Eagerly invoke Colab delete_runtime right away; transient failures stay queued in pending_delete for alarm retry.
        await this.alarmStepTeardown(now);
      }
      await this.recomputeNextAlarm();
      const cancelledParts: string[] = [];
      if (rel.cancelledLockProfile) {
        cancelledParts.push(`GPU ${formatGpuProfileLabel(rel.cancelledLockProfile)}`);
      }
      if (rel.cancelledCpuLockProfile) {
        cancelledParts.push(`CPU ${formatGpuProfileLabel(rel.cancelledCpuLockProfile)}`);
      }
      return {
        isError: false,
        data: {
          released_count: rel.released.length,
          released: rel.released,
          cancelled_pending_lock_profile: rel.cancelledLockProfile,
          cancelled_pending_cpu_lock_profile: rel.cancelledCpuLockProfile,
          message:
            rel.released.length > 0
              ? `${rel.released.length} runtime telah dilepas dan dimatikan.`
              : cancelledParts.length > 0
                ? `Permintaan kunci ${cancelledParts.join(" & ")} dibatalkan.`
                : "Tidak ada runtime aktif yang perlu dimatikan.",
        },
      };
    }

    if (name === "lock_runtime") {
      const rawGpu = typeof args.gpu_profile === "string" ? args.gpu_profile.trim().toLowerCase() : "";
      const anyGpu = rawGpu === "any";
      const isCpuLock = isLockableCpuProfile(rawGpu);
      if (!anyGpu && !isCpuLock && !isLockableGpuProfile(rawGpu)) {
        return {
          isError: true,
          data: {
            error: `gpu_profile harus "any" (GPU) atau salah satu dari: ${[...LOCKABLE_CPU_PROFILES, ...LOCKABLE_GPU_PROFILES].join(", ")}.`,
          },
        };
      }
      if (!isGoogleAuthValid(this.sql)) {
        return {
          isError: true,
          data: {
            error: "Google OAuth belum terhubung atau kedaluwarsa. Lakukan /auth di Telegram terlebih dahulu.",
          },
        };
      }
      const huntMinutes =
        typeof args.hunt_minutes === "number" ? args.hunt_minutes : undefined;

      if (isCpuLock) {
        const targetCpu: LockableCpuProfile = rawGpu;
        const cpuLabel = formatGpuProfileLabel(targetCpu);
        const outcome = requestCpuLockState(this.sql, this.tx, targetCpu, now, {
          hunt_minutes: huntMinutes,
        });
        if (outcome.kind === "conflict") {
          const activeLabel = formatGpuProfileLabel(outcome.activeRuntime.gpu_profile);
          return {
            isError: true,
            data: {
              status: "conflict",
              pool: "cpu",
              active_runtime: outcome.activeRuntime.runtime_name,
              active_profile: outcome.activeRuntime.gpu_profile,
              error: `Saat ini sudah ada CPU ${activeLabel} aktif (${outcome.activeRuntime.runtime_name}). Matikan dulu lewat release_runtime(pool: "cpu", force: true) sebelum mengunci ${cpuLabel}.`,
            },
          };
        }
        await this.recomputeNextAlarm();
        if (outcome.kind === "locked_existing") {
          return {
            isError: false,
            data: {
              status: "locked",
              pool: "cpu",
              runtime_name: outcome.runtime.runtime_name,
              gpu_profile: outcome.runtime.gpu_profile,
              message: `Runtime ${formatGpuProfileLabel(outcome.runtime.gpu_profile)} yang sudah menyala berhasil dikunci (tetap aktif sampai dimatikan manual).`,
            },
          };
        }
        return {
          isError: false,
          data: {
            status: "acquiring",
            pool: "cpu",
            gpu_profile: targetCpu,
            hunt_until: outcome.hunt_until,
            message: `Sedang menyalakan dan mengunci runtime ${cpuLabel} secara permanen (tetap aktif sampai dimatikan manual).`,
          },
        };
      }

      const targetProfile: LockableGpuProfile = anyGpu
        ? DEFAULT_ANY_GPU_HUNT_ORDER[0]!
        : (rawGpu as LockableGpuProfile);
      const outcome = requestGpuLockState(this.sql, this.tx, targetProfile, now, {
        any_gpu: anyGpu,
        hunt_minutes: huntMinutes,
        ...(anyGpu ? { candidate_profiles: [...DEFAULT_ANY_GPU_HUNT_ORDER] } : {}),
      });
      const gpuLabel = anyGpu ? "GPU Apa Saja (Auto-Hunt)" : formatGpuProfileLabel(targetProfile);
      if (outcome.kind === "conflict") {
        const activeLabel = formatGpuProfileLabel(outcome.activeRuntime.gpu_profile);
        return {
          isError: true,
          data: {
            status: "conflict",
            active_runtime: outcome.activeRuntime.runtime_name,
            active_profile: outcome.activeRuntime.gpu_profile,
            error: `Saat ini sudah ada GPU ${activeLabel} aktif (${outcome.activeRuntime.runtime_name}). Matikan dulu lewat release_runtime sebelum mengunci ${gpuLabel}.`,
          },
        };
      }
      await this.recomputeNextAlarm();
      if (outcome.kind === "locked_existing") {
        return {
          isError: false,
          data: {
            status: "locked",
            runtime_name: outcome.runtime.runtime_name,
            gpu_profile: outcome.runtime.gpu_profile,
            message: `GPU ${formatGpuProfileLabel(outcome.runtime.gpu_profile)} yang sudah menyala berhasil dikunci.`,
          },
        };
      }
      return {
        isError: false,
        data: {
          status: "acquiring",
          gpu_profile: anyGpu ? "any" : targetProfile,
          hunt_until: outcome.hunt_until,
          message: anyGpu
            ? `Sedang berburu GPU apa saja yang tersedia (${DEFAULT_ANY_GPU_HUNT_ORDER.join(" → ")}) untuk dikunci.`
            : `Sedang mencarikan dan menyalakan GPU ${gpuLabel} untuk dikunci.`,
        },
      };
    }

    if (name === "list_caches") {
      return this.handleListCaches(args, now);
    }

    if (name === "prune_caches") {
      return this.handlePruneCaches(args, now);
    }

    return { isError: true, data: { error: `Unknown MCP tool: ${name}` } };
  }

  private async handleListCaches(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    const rawArea = typeof args.area === "string" ? args.area.trim().toLowerCase() : "models";
    if (rawArea !== "models" && rawArea !== "corpora" && rawArea !== "all") {
      return {
        isError: true,
        data: { error: `Parameter area '${rawArea}' tidak valid. Pilih: models, corpora, atau all.` },
      };
    }
    const pattern = typeof args.pattern === "string" && args.pattern.trim() ? args.pattern.trim() : undefined;
    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      return { isError: true, data: { error: tok.message } };
    }

    const areasToScan: Array<"models" | "corpora"> =
      rawArea === "all" ? ["models", "corpora"] : [rawArea];

    try {
      const folders: Record<string, string> = {};
      const items: Array<{
        name: string;
        drive_id: string;
        area: "models" | "corpora";
        source_folder: "models" | "cache" | "corpora";
        path: string;
        kind: "folder" | "file";
        mime_type: string;
        size_mb: number;
        modified_time: string | null;
        web_view_link: string | null;
      }> = [];
      let totalBytes = 0;
      const seenDriveIds = new Set<string>();
      const lowerPattern = pattern ? pattern.toLowerCase() : undefined;

      for (const areaKey of areasToScan) {
        if (areaKey === "models") {
          const modelsFolderId = await this.drive.resolveAreaFolderId(tok.accessToken, "models", now);
          const cacheFolderId = await this.drive.resolveAreaFolderId(tok.accessToken, "cache", now);
          folders["models"] = modelsFolderId;
          folders["cache"] = cacheFolderId;

          const modelEntries = await this.drive.listFolderRecursive(
            tok.accessToken,
            modelsFolderId,
            { includeRootFolders: true }
          );
          const cacheEntries =
            cacheFolderId !== modelsFolderId
              ? await this.drive.listFolderRecursive(tok.accessToken, cacheFolderId, {
                  includeRootFolders: false,
                })
              : [];

          const combined: Array<{
            file: (typeof modelEntries)[number];
            sourceFolder: "models" | "cache";
          }> = [
            ...modelEntries.map((file) => ({ file, sourceFolder: "models" as const })),
            ...cacheEntries.map((file) => ({ file, sourceFolder: "cache" as const })),
          ];

          for (const { file: f, sourceFolder } of combined) {
            if (seenDriveIds.has(f.id)) continue;
            seenDriveIds.add(f.id);
            if (
              lowerPattern &&
              !f.name.toLowerCase().includes(lowerPattern) &&
              !f.relativePath.toLowerCase().includes(lowerPattern)
            ) {
              continue;
            }
            const parsedSize = f.size ? Number(f.size) : 0;
            const bytes = Number.isFinite(parsedSize) && parsedSize > 0 ? parsedSize : 0;
            totalBytes += bytes;
            const isFolder = f.mimeType === "application/vnd.google-apps.folder";
            items.push({
              name: f.name,
              drive_id: f.id,
              area: "models",
              source_folder: sourceFolder,
              path: f.relativePath,
              kind: isFolder ? "folder" : "file",
              mime_type: f.mimeType,
              size_mb: Math.round((bytes / (1024 * 1024)) * 100) / 100,
              modified_time: f.modifiedTime ?? null,
              web_view_link: f.webViewLink ?? null,
            });
          }
        } else {
          const folderId = await this.drive.resolveAreaFolderId(tok.accessToken, areaKey, now);
          folders[areaKey] = folderId;
          const files = await this.drive.listAllFolderChildren(tok.accessToken, folderId, {
            pattern,
          });
          for (const f of files) {
            if (seenDriveIds.has(f.id)) continue;
            seenDriveIds.add(f.id);
            const parsedSize = f.size ? Number(f.size) : 0;
            const bytes = Number.isFinite(parsedSize) && parsedSize > 0 ? parsedSize : 0;
            totalBytes += bytes;
            const isFolder = f.mimeType === "application/vnd.google-apps.folder";
            items.push({
              name: f.name,
              drive_id: f.id,
              area: areaKey,
              source_folder: "corpora",
              path: f.name,
              kind: isFolder ? "folder" : "file",
              mime_type: f.mimeType,
              size_mb: Math.round((bytes / (1024 * 1024)) * 100) / 100,
              modified_time: f.modifiedTime ?? null,
              web_view_link: f.webViewLink ?? null,
            });
          }
        }
      }

      const totalMb = Math.round((totalBytes / (1024 * 1024)) * 100) / 100;
      const totalGb = Math.round((totalBytes / (1024 * 1024 * 1024)) * 1000) / 1000;

      return {
        isError: false,
        data: {
          area: rawArea,
          pattern: pattern ?? null,
          folders,
          count: items.length,
          total_mb: totalMb,
          total_gb: totalGb,
          items,
        },
      };
    } catch (err) {
      reportWorkerError(err, { tool: "list_caches" });
      return { isError: true, data: { error: String(err) } };
    }
  }

  private async handlePruneCaches(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    if (!Array.isArray(args.targets) || args.targets.length === 0) {
      return {
        isError: true,
        data: { error: "Parameter targets wajib berupa array string minimal 1 item." },
      };
    }
    if (args.targets.length > 100) {
      return {
        isError: true,
        data: { error: "Maksimal 100 target per pemanggilan prune_caches." },
      };
    }

    const normalizedTargets: string[] = [];
    const seenRaw = new Set<string>();
    for (const raw of args.targets) {
      if (typeof raw !== "string" || !raw.trim()) {
        return {
          isError: true,
          data: { error: "Setiap elemen di targets wajib berupa string non-kosong." },
        };
      }
      const trimmed = raw.trim();
      if (!seenRaw.has(trimmed)) {
        seenRaw.add(trimmed);
        normalizedTargets.push(trimmed);
      }
    }

    const dryRun = args.dry_run === false ? false : true;
    const confirmDelete = args.confirm_delete === true;

    if (!dryRun && !confirmDelete) {
      return {
        isError: true,
        data: {
          error:
            "Operasi penghapusan ditolak: confirm_delete: true wajib disertakan ketika dry_run: false.",
          dry_run: false,
          confirm_delete: false,
          freed_mb: 0,
        },
      };
    }

    // Immediate path-traversal guard before any Drive API call
    const traversalBlocked: Array<{ target: string; reason: string }> = [];
    for (const t of normalizedTargets) {
      if (t === "." || t === ".." || t.includes("/") || t.includes("\\") || t.includes("..")) {
        traversalBlocked.push({
          target: t,
          reason: "Target mengandung karakter path traversal (/, \\, atau ..) dan ditolak.",
        });
      }
    }
    if (traversalBlocked.length > 0) {
      return {
        isError: true,
        data: {
          error:
            "Permintaan ditolak: target mengandung path traversal dan hanya item langsung di dalam Colab-Hub/models/ atau Colab-Hub/cache/ yang diizinkan.",
          dry_run: dryRun,
          blocked: traversalBlocked,
          trashed: [],
          freed_mb: 0,
        },
      };
    }

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      return { isError: true, data: { error: tok.message } };
    }

    try {
      const modelsFolderId = await this.drive.resolveAreaFolderId(tok.accessToken, "models", now);
      const cacheFolderId = await this.drive.resolveAreaFolderId(tok.accessToken, "cache", now);
      const allowedParentIds = new Set<string>([modelsFolderId, cacheFolderId]);

      const modelChildren = await this.drive.listAllFolderChildren(tok.accessToken, modelsFolderId);
      const cacheChildren =
        cacheFolderId !== modelsFolderId
          ? await this.drive.listAllFolderChildren(tok.accessToken, cacheFolderId)
          : [];
      const children = [...modelChildren, ...cacheChildren];
      const byId = new Map(children.map((f) => [f.id, f]));
      const byName = new Map(children.map((f) => [f.name, f]));

      const matchedById = new Map<string, (typeof children)[number]>();
      const blocked: Array<{ target: string; drive_id?: string; reason: string }> = [];
      const notFound: string[] = [];

      for (const target of normalizedTargets) {
        if (allowedParentIds.has(target)) {
          blocked.push({
            target,
            drive_id: target,
            reason: "Tidak diizinkan menghapus folder akar Colab-Hub/models/ atau Colab-Hub/cache/.",
          });
          continue;
        }

        const direct = byId.get(target) ?? byName.get(target);
        if (direct) {
          let parents = direct.parents;
          if (!Array.isArray(parents)) {
            const meta = await this.drive.getDriveFileMeta(tok.accessToken, direct.id);
            parents = meta?.parents;
          }
          if (!Array.isArray(parents) || !parents.some((pid) => allowedParentIds.has(pid))) {
            blocked.push({
              target,
              drive_id: direct.id,
              reason: `Verifikasi parent folder ID gagal: item '${direct.name}' bukan anak langsung Colab-Hub/models/ atau Colab-Hub/cache/.`,
            });
            continue;
          }
          matchedById.set(direct.id, direct);
          continue;
        }

        // Not in models/ or cache/ listing: check if it is a Drive ID belonging to another folder
        const meta = await this.drive.getDriveFileMeta(tok.accessToken, target);
        if (meta && !meta.trashed) {
          if (Array.isArray(meta.parents) && meta.parents.some((pid) => allowedParentIds.has(pid))) {
            matchedById.set(meta.id, meta);
          } else {
            blocked.push({
              target,
              drive_id: meta.id,
              reason: `Akses ditolak: '${meta.name}' (${meta.id}) berada di luar folder Colab-Hub/models/ dan Colab-Hub/cache/ (verifikasi parent folder ID gagal).`,
            });
          }
        } else {
          notFound.push(target);
        }
      }

      if (blocked.length > 0) {
        return {
          isError: true,
          data: {
            error:
              "Permintaan dibatalkan demi keamanan: terdapat target di luar folder Colab-Hub/models/ dan Colab-Hub/cache/.",
            models_folder_id: modelsFolderId,
            cache_folder_id: cacheFolderId,
            dry_run: dryRun,
            blocked,
            not_found: notFound,
            trashed: [],
            freed_mb: 0,
          },
        };
      }

      const matched = Array.from(matchedById.values());
      let totalBytes = 0;
      const results: Array<{
        drive_id: string;
        name: string;
        mime_type: string;
        size_mb: number;
        modified_time: string | null;
        action: "would_trash" | "trashed";
      }> = [];

      for (const item of matched) {
        const parsedSize = item.size ? Number(item.size) : 0;
        const bytes = Number.isFinite(parsedSize) && parsedSize > 0 ? parsedSize : 0;
        if (!dryRun) {
          await this.drive.trashDriveFile(tok.accessToken, item.id);
        }
        totalBytes += bytes;
        results.push({
          drive_id: item.id,
          name: item.name,
          mime_type: item.mimeType,
          size_mb: Math.round((bytes / (1024 * 1024)) * 100) / 100,
          modified_time: item.modifiedTime ?? null,
          action: dryRun ? "would_trash" : "trashed",
        });
      }

      const freedMb = Math.round((totalBytes / (1024 * 1024)) * 100) / 100;
      const freedGb = Math.round((totalBytes / (1024 * 1024 * 1024)) * 1000) / 1000;

      return {
        isError: false,
        data: {
          dry_run: dryRun,
          models_folder_id: modelsFolderId,
          cache_folder_id: cacheFolderId,
          items: results,
          not_found: notFound,
          freed_mb: freedMb,
          freed_gb: freedGb,
          message: dryRun
            ? `DRY RUN: ${results.length} item (~${freedMb.toFixed(2)} MB) akan dipindahkan ke Drive Trash. Jalankan ulang dengan dry_run: false dan confirm_delete: true untuk mengeksekusi.`
            : `${results.length} item (~${freedMb.toFixed(2)} MB) berhasil dipindahkan ke Drive Trash.`,
        },
      };
    } catch (err) {
      reportWorkerError(err, { tool: "prune_caches" });
      return { isError: true, data: { error: String(err) } };
    }
  }

  private sanitizeJobForMcp(job: JobRow): Record<string, unknown> {
    let safeParams: Record<string, unknown> = {};
    try {
      const parsed = JSON.parse(job.params_json) as Record<string, unknown>;
      const { custom_code: _omitted, ...rest } = parsed;
      safeParams = rest;
      if (typeof _omitted === "string") {
        safeParams.custom_code_bytes = byteLen(_omitted);
      }
    } catch {
      safeParams = {};
    }
    return {
      job_id: job.id,
      pipeline_id: job.pipeline_id,
      stage_index: job.stage_index,
      depends_on_job_id: job.depends_on_job_id,
      name: job.name,
      recipe: job.recipe,
      gpu_profile: job.gpu_profile,
      pool: job.pool,
      status: job.status,
      runtime_cleanup_state: job.runtime_cleanup_state,
      progress_pct: job.progress_pct,
      progress_msg: job.progress_msg,
      params: safeParams,
      drive_input: job.drive_input,
      drive_inputs: (() => {
        if (!job.drive_inputs_json) return [];
        try {
          const arr = JSON.parse(job.drive_inputs_json);
          return Array.isArray(arr) ? arr : [];
        } catch {
          return [];
        }
      })(),
      drive_output_folder: job.drive_output_folder,
      drive_output_url: job.drive_output_url,
      result_files: job.result_files_json ? JSON.parse(job.result_files_json) : [],
      error_msg: job.error_msg,
      created_at: job.created_at,
      started_at: job.started_at,
      finished_at: job.finished_at,
    };
  }

  private async handleSubmitColabJob(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    const prefs = getComputePrefs(this.sql);
    const validated = validateAndNormalizeSubmission(args, {
      defaultMaxRuntimeMinutes: Number(this.env.DEFAULT_MAX_RUNTIME_MINUTES) || 90,
      hasHfToken: Boolean(this.env.HF_TOKEN),
      defaultGpuPref: prefs.default_gpu,
    });

    if (!validated.ok) {
      if (validated.isError) {
        return { isError: true, data: { error: validated.error } };
      }
      return {
        isError: false,
        data: {
          requires_confirmation: true,
          message: validated.message,
        },
      };
    }

    if (validated.dependsOnJobId) {
      const depCheck = validateDependsOnJobId(this.sql, validated.dependsOnJobId);
      if (!depCheck.ok) {
        return { isError: true, data: { error: depCheck.error } };
      }
    }

    if (validated.onlyExistingLocked) {
      const firstStage = validated.stages[0]!;
      const firstPool = profileToPool(firstStage.gpu_profile);
      const isExplicitProfile = firstStage.params?._explicit_gpu_profile === true;
      const isCpuOnly = isCpuOnlyJob(firstStage.recipe, firstStage.params);
      const hasAnyLockedCpu =
        this.sql
          .exec<{ c: number }>(
            `SELECT COUNT(*) AS c FROM active_runtimes WHERE pool = 'cpu' AND locked = 1`
          )
          .one().c > 0;
      // Pool resolution for only_existing_locked:
      // - GPU-pool stage -> strictly 'gpu' (never leaks to locked CPU)
      // - CPU-only recipe (e.g. rust_build) or explicit CPU-pool stage -> strictly 'cpu' (never leaks to locked GPU)
      // - Implicit CPU-default recipe (e.g. custom_script without gpu_profile):
      //   use 'cpu' when a locked CPU exists; otherwise check 'gpu' for backward compatibility
      const targetPool: "cpu" | "gpu" =
        firstPool === "gpu"
          ? "gpu"
          : isCpuOnly || isExplicitProfile || hasAnyLockedCpu
            ? "cpu"
            : "gpu";
      const isCpuStage = targetPool === "cpu";
      const poolLabel = isCpuStage ? "CPU" : "GPU";
      const lockedIdle =
        this.sql
          .exec<ActiveRuntimeRow>(
            `SELECT * FROM active_runtimes
             WHERE pool = ? AND locked = 1 AND state = 'idle'
             ORDER BY last_active_at DESC
             LIMIT 1`,
            targetPool
          )
          .toArray()[0] ?? null;

      if (!lockedIdle) {
        const lockedAny =
          this.sql
            .exec<ActiveRuntimeRow>(
              `SELECT * FROM active_runtimes
               WHERE pool = ? AND locked = 1
               ORDER BY last_active_at DESC
               LIMIT 1`,
              targetPool
            )
            .toArray()[0] ?? null;
        return {
          isError: true,
          data: {
            code: isCpuStage ? "no_locked_idle_cpu" : "no_locked_idle_gpu",
            error: lockedAny
              ? `${poolLabel} ter-lock (${lockedAny.gpu_profile}, ${lockedAny.runtime_name}) sedang berstatus '${lockedAny.state}'. Job ditolak karena only_existing_locked=true.`
              : `Tidak ada ${poolLabel} Colab yang sedang ter-lock dan idle. Job ditolak karena only_existing_locked=true (tidak akan menyalakan runtime baru).`,
            locked_runtime: lockedAny
              ? {
                  runtime_name: lockedAny.runtime_name,
                  gpu_profile: lockedAny.gpu_profile,
                  state: lockedAny.state,
                  current_job_id: lockedAny.current_job_id,
                }
              : null,
          },
        };
      }

      const stageParamsJson = JSON.stringify(
        firstStage.custom_code !== undefined
          ? { ...(firstStage.params ?? {}), custom_code: firstStage.custom_code }
          : (firstStage.params ?? {})
      );
      const stageFallback = extractJobFallbackPolicy(stageParamsJson, prefs.fallback_policy);
      const probeJob = {
        recipe: firstStage.recipe,
        gpu_profile: firstStage.gpu_profile,
        pool: firstPool,
        params_json: stageParamsJson,
      } as JobRow;
      if (!isRuntimeCompatibleForJob(lockedIdle, probeJob, stageFallback, this.sql)) {
        return {
          isError: true,
          data: {
            code: isCpuStage ? "locked_cpu_incompatible" : "locked_gpu_incompatible",
            error: `${poolLabel} ter-lock (${lockedIdle.gpu_profile}) tidak kompatibel dengan stage '${firstStage.recipe}' (profil diminta: ${firstStage.gpu_profile}, fallback: ${stageFallback}).`,
            locked_runtime: {
              runtime_name: lockedIdle.runtime_name,
              gpu_profile: lockedIdle.gpu_profile,
              state: lockedIdle.state,
            },
          },
        };
      }
    }

    const res = enqueueSubmission(
      this.sql,
      this.tx,
      {
        name: validated.jobName,
        depends_on_job_id: validated.dependsOnJobId,
        stages: validated.stages,
        default_max_runtime_minutes: validated.defaultMaxRuntimeMinutes,
      },
      now
    );

    await this.recomputeNextAlarm();

    const first = res.jobs[0]!;
    return {
      isError: false,
      data: {
        job_id: first.id,
        pipeline_id: res.pipeline_id,
        status: first.status,
        drive_output_folder: first.drive_output_folder,
        auth_warning: res.auth_warning
          ? "Google OAuth belum aktif/kedaluwarsa — job ditahan di awaiting_auth. Klik link Re-Auth di Telegram (/auth)."
          : undefined,
        jobs: res.jobs.map((j) => ({
          job_id: j.id,
          stage_index: j.stage_index,
          depends_on_job_id: j.depends_on_job_id,
          name: j.name,
          recipe: j.recipe,
          gpu_profile: j.gpu_profile,
          status: j.status,
          drive_output_folder: j.drive_output_folder,
        })),
      },
    };
  }

  private async handleReadDriveArtifact(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    const jobId = typeof args.job_id === "string" ? args.job_id.trim() : "";
    if (!jobId) {
      return { isError: true, data: { error: "Parameter job_id wajib diisi." } };
    }
    const job = this.sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
      .toArray()[0];
    if (!job) {
      return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };
    }

    const filename = typeof args.filename === "string" ? args.filename.trim() : "";
    const explicitFileId = typeof args.file_id === "string" ? args.file_id.trim() : "";
    if (!filename && !explicitFileId) {
      return {
        isError: true,
        data: { error: "Salah satu dari filename atau file_id wajib diisi." },
      };
    }

    const rawOffset =
      typeof args.offset_bytes === "number" && Number.isFinite(args.offset_bytes)
        ? args.offset_bytes
        : 0;
    if (rawOffset < 0) {
      return { isError: true, data: { error: "offset_bytes harus >= 0." } };
    }
    const offsetBytes = Math.floor(rawOffset);

    const rawMax =
      typeof args.max_bytes === "number" && Number.isFinite(args.max_bytes)
        ? args.max_bytes
        : 32_768;
    const maxBytes = Math.max(1, Math.min(65_536, Math.floor(rawMax)));

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      return { isError: true, data: { error: tok.message } };
    }

    try {
      let targetFileId = explicitFileId;
      let matchedName = filename;
      let matchedMime = "";
      let matchedSize: number | null = null;

      if (!targetFileId && job.result_files_json) {
        try {
          const rf = JSON.parse(job.result_files_json) as Array<{
            name?: string;
            drive_id?: string;
            size_bytes?: number;
          }>;
          const hit = rf.find((f) => f.name === filename && typeof f.drive_id === "string");
          if (hit?.drive_id) {
            targetFileId = hit.drive_id;
            if (typeof hit.size_bytes === "number" && Number.isFinite(hit.size_bytes)) {
              matchedSize = hit.size_bytes;
            }
          }
        } catch {
          // fallback to Drive folder lookup
        }
      }

      if (!targetFileId) {
        if (!job.drive_output_folder_id) {
          return {
            isError: true,
            data: {
              error: `Job ${jobId} belum memiliki folder output Drive (drive_output_folder_id kosong).`,
            },
          };
        }
        const found = await this.drive.findFileInFolder(
          tok.accessToken,
          job.drive_output_folder_id,
          filename,
          8000
        );
        if (!found) {
          return {
            isError: true,
            data: {
              error: `File '${filename}' tidak ditemukan di folder output job ${jobId}.`,
            },
          };
        }
        targetFileId = found.id;
        matchedName = found.name;
        matchedMime = found.mimeType;
        if (found.size && Number.isFinite(Number(found.size))) {
          matchedSize = Number(found.size);
        }
      }

      if (!matchedMime || !matchedName) {
        const meta = await this.drive.getDriveFileMeta(tok.accessToken, targetFileId);
        if (!meta || meta.trashed) {
          return {
            isError: true,
            data: { error: `File '${filename || targetFileId}' tidak ditemukan atau sudah dihapus di Drive.` },
          };
        }
        matchedName = matchedName || meta.name;
        matchedMime = matchedMime || meta.mimeType;
        if (matchedSize === null && meta.size && Number.isFinite(Number(meta.size))) {
          matchedSize = Number(meta.size);
        }
      }

      const asImage = args.as_image === true;
      if (asImage) {
        const imageMime = inferImageMime(matchedName, matchedMime);
        if (!imageMime) {
          return {
            isError: true,
            data: {
              error: `File '${matchedName}' (${matchedMime || "unknown"}) bukan gambar PNG/JPEG/WebP yang didukung untuk as_image: true.`,
              file_id: targetFileId,
              filename: matchedName,
              mime_type: matchedMime,
            },
          };
        }
        // Guard 1: reject oversized images BEFORE fetching body to keep Worker CPU < 10ms
        if (matchedSize !== null && matchedSize > MAX_IMAGE_ARTIFACT_BYTES) {
          return {
            isError: true,
            data: {
              error: `Gambar '${matchedName}' berukuran ${matchedSize} byte melebihi batas as_image (${MAX_IMAGE_ARTIFACT_BYTES} byte / 256 KB). Gunakan link Drive atau Telegram preview.`,
              file_id: targetFileId,
              filename: matchedName,
              size_bytes: matchedSize,
              max_image_bytes: MAX_IMAGE_ARTIFACT_BYTES,
            },
          };
        }
        const imgSlice = await this.drive.readDriveFileSlice(tok.accessToken, targetFileId, {
          offsetBytes: 0,
          maxBytes: MAX_IMAGE_ARTIFACT_BYTES + 1,
          timeoutMs: 8000,
        });
        const actualTotal = imgSlice.totalBytes ?? imgSlice.bytes.byteLength;
        if (actualTotal > MAX_IMAGE_ARTIFACT_BYTES || imgSlice.bytes.byteLength > MAX_IMAGE_ARTIFACT_BYTES) {
          return {
            isError: true,
            data: {
              error: `Gambar '${matchedName}' berukuran ${actualTotal} byte melebihi batas as_image (${MAX_IMAGE_ARTIFACT_BYTES} byte / 256 KB).`,
              file_id: targetFileId,
              filename: matchedName,
              size_bytes: actualTotal,
              max_image_bytes: MAX_IMAGE_ARTIFACT_BYTES,
            },
          };
        }
        // Guard 2 & 3: chunked Base64 encoding placed ONLY in imageBlock (never inside result.data)
        const base64Data = bytesToBase64Chunked(imgSlice.bytes);
        return {
          isError: false,
          data: {
            job_id: jobId,
            file_id: targetFileId,
            filename: matchedName,
            mime_type: imageMime,
            size_bytes: imgSlice.bytes.byteLength,
            as_image: true,
          },
          imageBlock: {
            data: base64Data,
            mimeType: imageMime,
          },
        };
      }

      if (isBinaryArtifactMeta(matchedName, matchedMime)) {
        return {
          isError: true,
          data: {
            error: `File '${matchedName}' (${matchedMime || "binary"}) adalah file biner dan tidak dapat dibaca sebagai teks oleh read_drive_artifact.`,
            file_id: targetFileId,
            filename: matchedName,
            mime_type: matchedMime,
          },
        };
      }

      const slice = await this.drive.readDriveFileSlice(tok.accessToken, targetFileId, {
        offsetBytes,
        maxBytes,
        timeoutMs: 8000,
      });

      if (hasBinaryNullBytes(slice.bytes)) {
        return {
          isError: true,
          data: {
            error: `File '${matchedName}' terdeteksi berisi data biner (NUL bytes) dan ditolak oleh read_drive_artifact.`,
            file_id: targetFileId,
            filename: matchedName,
            mime_type: matchedMime,
          },
        };
      }

      const content = new TextDecoder("utf-8").decode(slice.bytes);
      const bytesRead = slice.bytes.byteLength;
      const totalBytes = slice.totalBytes ?? matchedSize ?? offsetBytes + bytesRead;
      const nextOffsetRaw = offsetBytes + bytesRead;
      const truncated = nextOffsetRaw < totalBytes;

      return {
        isError: false,
        data: {
          job_id: jobId,
          file_id: targetFileId,
          filename: matchedName,
          mime_type: matchedMime || "text/plain",
          offset_bytes: offsetBytes,
          bytes_read: bytesRead,
          total_bytes: totalBytes,
          truncated,
          next_offset: truncated ? nextOffsetRaw : null,
          content,
        },
      };
    } catch (err) {
      reportWorkerError(err, { tool: "read_drive_artifact", job_id: jobId });
      return {
        isError: true,
        data: { error: `Gagal membaca artifak dari Drive: ${String(err)}` },
      };
    }
  }

  private async handleRunQuickCell(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    const code = typeof args.code === "string" ? args.code : "";
    if (!code.trim()) {
      return { isError: true, data: { error: "Parameter code wajib diisi." } };
    }
    const codeBytes = byteLen(code);
    if (codeBytes > MAX_QUICK_CELL_BYTES) {
      return {
        isError: true,
        data: {
          error: `Ukuran code melebihi batas 16 KB (${codeBytes} B > ${MAX_QUICK_CELL_BYTES} B).`,
        },
      };
    }

    const rawTimeout =
      typeof args.timeout_sec === "number" && Number.isFinite(args.timeout_sec)
        ? args.timeout_sec
        : 20;
    const timeoutSec = Math.max(1, Math.min(45, Math.floor(rawTimeout)));

    const requestedRuntime =
      typeof args.runtime_name === "string" && args.runtime_name.trim()
        ? args.runtime_name.trim()
        : null;

    let targetRt: ActiveRuntimeRow | null = null;
    if (requestedRuntime) {
      targetRt = getActiveRuntimeByName(this.sql, requestedRuntime);
      if (!targetRt) {
        return {
          isError: true,
          data: { error: `Runtime '${requestedRuntime}' tidak ditemukan di active_runtimes.` },
        };
      }
      if (targetRt.state !== "idle") {
        return {
          isError: true,
          data: {
            error: `Runtime '${targetRt.runtime_name}' sedang berstatus '${targetRt.state}'${targetRt.current_job_id ? ` (job ${targetRt.current_job_id})` : ""}. run_quick_cell hanya diizinkan pada runtime idle.`,
            runtime_name: targetRt.runtime_name,
            state: targetRt.state,
            current_job_id: targetRt.current_job_id,
          },
        };
      }
    } else {
      const idleRows = this.sql
        .exec<ActiveRuntimeRow>(
          `SELECT * FROM active_runtimes
           WHERE state = 'idle'
           ORDER BY locked DESC, CASE WHEN pool = 'gpu' THEN 0 ELSE 1 END, last_active_at DESC
           LIMIT 1`
        )
        .toArray();
      targetRt = idleRows[0] ?? null;
      if (!targetRt) {
        const busyRow = this.sql
          .exec<ActiveRuntimeRow>(
            `SELECT * FROM active_runtimes WHERE state = 'busy' ORDER BY last_active_at DESC LIMIT 1`
          )
          .toArray()[0];
        if (busyRow) {
          return {
            isError: true,
            data: {
              error: `Tidak ada runtime idle — runtime aktif '${busyRow.runtime_name}' sedang busy (job ${busyRow.current_job_id ?? "-"}). Tunggu job selesai agar tidak menabrak eksekusi berjalan.`,
              runtime_name: busyRow.runtime_name,
              state: busyRow.state,
              current_job_id: busyRow.current_job_id,
            },
          };
        }
        return {
          isError: true,
          data: { error: "Tidak ada runtime idle di active_runtimes. Kunci atau jalankan runtime terlebih dahulu." },
        };
      }
    }

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      return { isError: true, data: { error: tok.message } };
    }

    const wrapper = buildQuickCellPythonWrapper(code, timeoutSec);
    const execRes = await this.colab.executeCode(
      tok.accessToken,
      targetRt.runtime_name,
      wrapper,
      (timeoutSec + 5) * 1000
    );

    const secretsToScrub = [
      this.env.HF_TOKEN,
      this.env.SHAMELA_MCP_URL,
      this.env.SHAMELA_MCP_TOKEN,
      this.env.TURATH_MCP_URL,
      this.env.TURATH_MCP_TOKEN,
      this.env.GITHUB_TOKEN,
      this.env.ADMIN_SECRET,
      this.env.TELEGRAM_BOT_TOKEN,
      this.env.MCP_PATH_SECRET,
      this.env.GOOGLE_CLIENT_SECRET,
      tok.accessToken,
    ];

    if (!execRes.ok) {
      const errMsg = redactSensitiveTokens(execRes.error ?? "executeCode gagal", secretsToScrub);
      return {
        isError: true,
        data: {
          runtime_name: targetRt.runtime_name,
          error: errMsg,
          not_found: Boolean(execRes.notFound),
          timed_out: Boolean(execRes.timedOut),
        },
      };
    }

    const doneNow = this.nowFn();
    this.sql.exec(
      `UPDATE active_runtimes
       SET last_active_at = ?, idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL
       WHERE runtime_name = ? AND state = 'idle'`,
      doneNow,
      targetRt.runtime_name
    );
    await this.recomputeNextAlarm();

    const rawOut = execRes.output ?? "";
    let unwrappedOut = rawOut;
    try {
      const maybeObj = JSON.parse(rawOut) as Record<string, unknown>;
      if (maybeObj && typeof maybeObj === "object") {
        if (typeof maybeObj.stdout === "string") {
          unwrappedOut = maybeObj.stdout;
        } else if (typeof maybeObj.text === "string") {
          unwrappedOut = maybeObj.text;
        } else if (typeof maybeObj.output === "string") {
          unwrappedOut = maybeObj.output;
        } else if (Array.isArray(maybeObj.outputs)) {
          const texts = maybeObj.outputs
            .map((o) =>
              o && typeof o === "object" && typeof (o as Record<string, unknown>).text === "string"
                ? String((o as Record<string, unknown>).text)
                : ""
            )
            .filter(Boolean);
          if (texts.length > 0) unwrappedOut = texts.join("\n");
        }
      }
    } catch {
      // rawOut is already plain text
    }

    let stdout = unwrappedOut;
    let stderr = "";
    let exitCode = 0;
    let timedOut = false;

    const sentinelIdx = unwrappedOut.lastIndexOf(QUICK_CELL_SENTINEL);
    if (sentinelIdx >= 0) {
      const jsonPart = unwrappedOut.slice(sentinelIdx + QUICK_CELL_SENTINEL.length).trim();
      const firstLine = jsonPart.split(/\r?\n/, 1)[0] ?? jsonPart;
      try {
        const parsed = JSON.parse(firstLine) as {
          exit_code?: number;
          stdout?: string;
          stderr?: string;
          timed_out?: boolean;
        };
        exitCode = typeof parsed.exit_code === "number" ? parsed.exit_code : 0;
        stdout = typeof parsed.stdout === "string" ? parsed.stdout : "";
        stderr = typeof parsed.stderr === "string" ? parsed.stderr : "";
        timedOut = parsed.timed_out === true;
      } catch {
        // Fallback to raw output
      }
    }

    return {
      isError: false,
      data: {
        runtime_name: targetRt.runtime_name,
        gpu_profile: targetRt.gpu_profile,
        exit_code: exitCode,
        timed_out: timedOut,
        stdout: redactSensitiveTokens(stdout, secretsToScrub),
        stderr: redactSensitiveTokens(stderr, secretsToScrub),
        last_active_at: doneNow,
      },
    };
  }

  // =========================================================================
  // COLAB WEBHOOK (PURE SQLITE, 0 SUBREQUESTS!) & TOKEN BROKER
  // =========================================================================

  private async verifyJobSecret(jobId: string, rawSecret: string | null): Promise<JobRow | null> {
    if (!rawSecret) return null;
    const job = this.sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
      .toArray()[0];
    if (!job || !job.job_secret_hash) return null;
    const hash = await sha256Hex(rawSecret);
    if (!timingSafeEqualFixed(hash, job.job_secret_hash)) return null;
    return job;
  }

  async handleColabWebhook(
    jobId: string,
    rawSecret: string | null,
    payload: ColabWebhookPayload
  ): Promise<Response> {
    const job = await this.verifyJobSecret(jobId, rawSecret);
    if (!job) {
      return new Response(JSON.stringify({ error: "unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }

    const applied = applyColabWebhook(this.sql, this.tx, jobId, payload, this.nowFn());
    if (payload.event === "failed") {
      reportWorkerEvent(
        payload.error ?? "Colab job failed",
        "error",
        { job_id: jobId, recipe: job.recipe, source: "colab-webhook" }
      );
    }
    await this.recomputeNextAlarm();
    return new Response(JSON.stringify(applied), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleTokenBroker(jobId: string, rawSecret: string | null): Promise<Response> {
    const now = this.nowFn();
    const job = await this.verifyJobSecret(jobId, rawSecret);
    if (!job || (job.status !== "running" && job.status !== "starting")) {
      return new Response(JSON.stringify({ error: "unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }

    // Refresh heartbeat on EVERY authenticated token broker call (prevents 10m watchdog killing 15m re-auth rescue!)
    this.sql.exec(`UPDATE jobs SET last_heartbeat_at = ? WHERE id = ?`, now, jobId);

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        this.sql.exec(
          `UPDATE jobs SET progress_msg = '⏸️ Menunggu Re-Auth Google (klik link di Telegram)', tg_notify_pending = 1 WHERE id = ?`,
          jobId
        );
        await this.maybeSendReauthAlert("Token Google kedaluwarsa di tengah job aktif — job menunggu hingga 15 menit");
        await this.recomputeNextAlarm();
        return new Response(
          JSON.stringify({ error: "google_reauth_required", retry_after_sec: 30 }),
          { status: 503, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({ error: "transient_oauth_error", retry_after_sec: 15 }),
        { status: 503, headers: { "Content-Type": "application/json" } }
      );
    }

    const body: Record<string, string> = {
      drive_access_token: tok.accessToken,
    };
    const hfToken = this.env.HF_TOKEN?.trim();
    if (hfToken && shouldInjectHfTokenForJob(job)) {
      body.hf_token = hfToken;
    }
    if (job.needs_shamela_creds === 1) {
      if (this.env.SHAMELA_MCP_URL) {
        body.shamela_mcp_url = this.env.SHAMELA_MCP_URL;
        if (this.env.SHAMELA_MCP_TOKEN) {
          body.shamela_mcp_token = this.env.SHAMELA_MCP_TOKEN;
        }
      }
      if (this.env.TURATH_MCP_URL) {
        body.turath_mcp_url = this.env.TURATH_MCP_URL;
        if (this.env.TURATH_MCP_TOKEN) {
          body.turath_mcp_token = this.env.TURATH_MCP_TOKEN;
        }
      }
    }

    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
    });
  }

  // =========================================================================
  // OAUTH, ADMIN & TELEGRAM WEBHOOK BRIDGES
  // =========================================================================

  async handleOAuthStart(req: Request): Promise<Response> {
    this.setBaseUrl(new URL(req.url).origin);
    return startGoogleOAuth(req, this.env, this.sql, this.nowFn());
  }

  async handleOAuthCallback(req: Request): Promise<Response> {
    const now = this.nowFn();
    this.setBaseUrl(new URL(req.url).origin);
    const { response, resumedJobs } = await handleGoogleOAuthCallback(
      req,
      this.env,
      this.sql,
      this.tx,
      now,
      this.fetchImpl
    );
    if (response.status === 200) {
      await this.recomputeNextAlarm();
      await this.tg.sendReply(
        `✅ <b>Re-Auth Google Berhasil!</b>\n${resumedJobs > 0 ? `Melanjutkan <b>${resumedJobs}</b> job tertunda secara otomatis.` : "Colab-Hub siap digunakan."}`,
        undefined,
        { nowMs: now }
      );
    }
    return response;
  }

  async handleAdminSetup(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const setup = await this.tg.setupBotWebhookAndCommands(origin);
    if (!setup.ok) {
      return new Response(JSON.stringify(setup), {
        status: 502,
        headers: { "Content-Type": "application/json" },
      });
    }
    const authLink = await signReauthUrl(origin, this.env.ADMIN_SECRET, 3600, this.nowFn());
    await this.tg.sendReply(
      `🚀 <b>Colab-Hub Telegram Control Center Aktif!</b>\nGunakan <code>/menu</code> kapan saja.\n\nJika belum menghubungkan Google OAuth, klik tombol di bawah:`,
      [[{ text: "🔗 Hubungkan Google OAuth (1-Klik)", url: authLink }]],
      { nowMs: this.nowFn() }
    );
    return new Response(JSON.stringify({ ok: true, webhook_registered: true, auth_link: authLink }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleAdminAuthLink(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const authLink = await signReauthUrl(origin, this.env.ADMIN_SECRET, 3600, this.nowFn());
    await this.tg.sendReply(
      `🔑 <b>Link Re-Auth Google (Berlaku 60 Menit)</b>`,
      [[{ text: "🔗 Login / Re-Auth Google (1-Klik)", url: authLink }]],
      { nowMs: this.nowFn() }
    );
    return new Response(JSON.stringify({ ok: true, auth_link: authLink }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleTelegram(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const now = this.nowFn();
    return handleTelegramWebhook(req, this.env, {
      sql: this.sql,
      tx: this.tx,
      tg: this.tg,
      baseUrl: origin,
      scheduleAlarm: async () => {
        await this.recomputeNextAlarm();
      },
      teardownPendingRuntimes: async () => {
        await this.alarmStepTeardown(this.nowFn());
      },
      listInboxFiles: async (folderId?: string) => {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) throw new Error(tok.message);
        const res = await this.drive.listDriveFiles(tok.accessToken, {
          area: "inbox",
          folderId,
          limit: 50,
          timeoutMs: 4000,
          nowMs: now,
        });
        return res.files;
      },
      readSummaryText: async (summaryFileId: string) => {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) throw new Error(tok.message);
        return this.drive.readDriveFileRange(tok.accessToken, summaryFileId, 8192, 4000);
      },
      fetchLiveLogTail: async (job: JobRow) => this.fetchLiveLogTail(job, 4000),
      getColabSubscription: async () => {
        try {
          const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
          if (!tok.ok) return { ok: false };
          const sub = await this.colab.getSubscription(tok.accessToken);
          return sub.ok ? { ok: true, tier: sub.tier } : { ok: false };
        } catch {
          return { ok: false };
        }
      },
      getAvailableProfiles: async () => {
        try {
          const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
          const specs = await this.colab.listRuntimeSpecs(
            tok.ok ? tok.accessToken : null,
            this.sql,
            { nowMs: now }
          );
          return specs.available_profiles;
        } catch {
          return [...GPU_PROFILES];
        }
      },
      deleteColabRuntimes: async (names: string[]) => {
        const deleted: string[] = [];
        const failed: string[] = [];
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) return { deleted, failed: names };
        for (const rtName of names) {
          const r = await this.colab.deleteRuntime(tok.accessToken, rtName);
          if (r === "deleted") deleted.push(rtName);
          else failed.push(rtName);
        }
        return { deleted, failed };
      },
      nowMs: now,
    });
  }

  private async fetchLiveLogTail(job: JobRow, timeoutMs = 5000): Promise<string | null> {
    if (!job.runtime_name) return null;
    const tok = await getValidGoogleAccessToken(this.env, this.sql, this.nowFn(), this.fetchImpl);
    if (!tok.ok) return null;
    const safeJobId = job.id.replace(/[^a-z0-9_-]/gi, "") || "job";
    const code =
      `import os\np='/tmp/colab_hub_logs/${safeJobId}.log'\nif not os.path.exists(p): p='/tmp/job.log'\nprint(''.join(open(p,errors='ignore').readlines()[-40:]) if os.path.exists(p) else '(no log yet)')`;
    const res = await this.colab.executeCode(tok.accessToken, job.runtime_name, code, timeoutMs);
    if (!res.ok || res.output === null) return null;
    return redactSensitiveTokens(res.output, [
      this.env.HF_TOKEN,
      this.env.SHAMELA_MCP_URL,
      this.env.SHAMELA_MCP_TOKEN,
      this.env.TURATH_MCP_URL,
      this.env.TURATH_MCP_TOKEN,
      this.env.GITHUB_TOKEN,
      this.env.ADMIN_SECRET,
      this.env.TELEGRAM_BOT_TOKEN,
      tok.accessToken,
    ]);
  }

  // =========================================================================
  // DETERMINISTIC 5-STEP ALARM ENGINE
  // =========================================================================

  async runAlarmTick(): Promise<void> {
    // Cloudflare clears the current alarm upon firing; force recomputeNextAlarm() to write the next schedule
    this.scheduledAlarmAt = undefined;
    const now = this.nowFn();
    try {
      // STEP 1: Teardown First (max 2 due pending_delete runtimes/jobs when auth_state = 'valid')
      await this.alarmStepTeardown(now);

      // STEP 2: Watchdogs (stuck starting/cancelling, running, draining->idle, liveness, check-ins, idle TTL)
      await this.alarmStepWatchdogs(now);

      // STEP 3: Fulfill pending manual GPU lock request if any
      await this.alarmStepAcquireLockedRuntime(now);

      // STEP 4: Provision AT MOST 1 eligible queued job (or reuse idle VM)
      await this.alarmStepProvisionOne(now);

      // STEP 5: Pending Telegram Cards (max 2), Pending Photo (max 1), Day-6 Reminder
      await this.alarmStepTelegramAndReminders(now);
    } finally {
      // STEP 6: Throttled opportunistic prune (max 1x per 6h) + deterministic reschedule even on error
      try {
        this.maybePruneStorage(this.nowFn());
      } catch {
        // ignore prune failure
      }
      await this.recomputeNextAlarm();
    }
  }

  private maybePruneStorage(now: number): void {
    if (this.lastPruneAt !== null && now - this.lastPruneAt < PRUNE_INTERVAL_MS) {
      return;
    }
    if (this.lastPruneAt === null) {
      const row = this.sql
        .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'last_prune_at' LIMIT 1`)
        .toArray()[0];
      const persisted = row ? Number(row.value) : Number.NaN;
      if (Number.isFinite(persisted)) {
        this.lastPruneAt = persisted;
        if (now - persisted < PRUNE_INTERVAL_MS) {
          return;
        }
      }
    }
    pruneStorage(this.sql, now);
    this.lastPruneAt = now;
    this.sql.exec(
      `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('last_prune_at', ?, ?)`,
      String(now),
      now
    );
  }

  private async alarmStepTeardown(now: number): Promise<void> {
    const auth = getAuthRow(this.sql);
    if (!auth || auth.auth_state !== "valid") return;

    const dueRuntimes = this.sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes
         WHERE state = 'pending_delete'
           AND (next_cleanup_at IS NULL OR next_cleanup_at <= ?)
         ORDER BY next_cleanup_at ASC LIMIT 2`,
        now
      )
      .toArray();

    const remainingBudget = Math.max(0, 2 - dueRuntimes.length);
    const dueLegacyJobs =
      remainingBudget > 0
        ? this.sql
            .exec<JobRow>(
              `SELECT * FROM jobs
               WHERE runtime_cleanup_state = 'pending_delete'
                 AND (next_cleanup_at IS NULL OR next_cleanup_at <= ?)
                 AND (runtime_name IS NULL OR runtime_name NOT IN (SELECT runtime_name FROM active_runtimes))
               ORDER BY next_cleanup_at ASC LIMIT ?`,
              now,
              remainingBudget
            )
            .toArray()
        : [];

    if (dueRuntimes.length === 0 && dueLegacyJobs.length === 0) return;

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant") {
        // Do NOT increment cleanup_attempts! Pause until re-auth.
        const urgent = dueRuntimes[0]?.runtime_name ?? dueLegacyJobs[0]?.runtime_name ?? undefined;
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat mematikan runtime Colab", urgent);
      } else {
        // Transient OAuth error: back off 30s to prevent 250ms alarm spin loop
        for (const rt of dueRuntimes) {
          this.sql.exec(
            `UPDATE active_runtimes SET next_cleanup_at = ? WHERE runtime_name = ?`,
            now + 30_000,
            rt.runtime_name
          );
        }
        for (const job of dueLegacyJobs) {
          this.sql.exec(`UPDATE jobs SET next_cleanup_at = ? WHERE id = ?`, now + 30_000, job.id);
        }
      }
      return;
    }

    for (const rt of dueRuntimes) {
      // Defense-in-depth: never invoke Colab delete_runtime on a locked runtime
      if (rt.locked === 1) {
        this.sql.exec(
          `UPDATE active_runtimes
           SET state = 'idle', next_cleanup_at = NULL, drain_until_at = NULL
           WHERE runtime_name = ?`,
          rt.runtime_name
        );
        continue;
      }
      const res = await this.colab.deleteRuntime(tok.accessToken, rt.runtime_name);
      if (res === "deleted") {
        this.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = ?`, rt.runtime_name);
        closeRuntimeSession(this.sql, rt.runtime_name, "teardown", now);
        this.sql.exec(
          `UPDATE jobs
           SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL
           WHERE runtime_name = ? AND runtime_cleanup_state = 'pending_delete'`,
          rt.runtime_name
        );
      } else if (res === "auth_expired") {
        this.sql.exec(
          `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
          now
        );
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat delete_runtime", rt.runtime_name);
        return;
      } else {
        const listed = await this.colab.listRuntimes(tok.accessToken);
        if (listed.ok && !listed.runtimes.includes(rt.runtime_name)) {
          this.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = ?`, rt.runtime_name);
          closeRuntimeSession(this.sql, rt.runtime_name, "already_gone", now);
          this.sql.exec(
            `UPDATE jobs
             SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL
             WHERE runtime_name = ? AND runtime_cleanup_state = 'pending_delete'`,
            rt.runtime_name
          );
          continue;
        }
        const nextAttempts = rt.cleanup_attempts + 1;
        if (nextAttempts >= 5) {
          this.sql.exec(
            `UPDATE active_runtimes
             SET state = 'leaked_alerted', cleanup_attempts = ?, next_cleanup_at = NULL
             WHERE runtime_name = ?`,
            nextAttempts,
            rt.runtime_name
          );
          this.sql.exec(
            `UPDATE jobs
             SET runtime_cleanup_state = 'leaked_alerted', cleanup_attempts = ?, next_cleanup_at = NULL
             WHERE runtime_name = ? AND runtime_cleanup_state = 'pending_delete'`,
            nextAttempts,
            rt.runtime_name
          );
          await this.tg.sendReply(
            `🚨 <b>PERINGATAN: GPU Gagal Dimatikan!</b>\nSudah dicoba 5x namun gagal mematikan ${rt.gpu_profile.toUpperCase()} (<code>${escapeHtml(rt.runtime_name)}</code>).\nHarap matikan manual dari halaman Google Colab agar kuota tidak terus terpotong.`,
            undefined,
            { nowMs: now }
          );
        } else {
          const delay = cleanupBackoffMs(nextAttempts);
          this.sql.exec(
            `UPDATE active_runtimes SET cleanup_attempts = ?, next_cleanup_at = ? WHERE runtime_name = ?`,
            nextAttempts,
            now + delay,
            rt.runtime_name
          );
        }
      }
    }

    for (const job of dueLegacyJobs) {
      if (!job.runtime_name) {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
        continue;
      }

      const res = await this.colab.deleteRuntime(tok.accessToken, job.runtime_name);
      if (res === "deleted") {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
        appendJobLog(this.sql, job.id, "info", `Runtime ${job.runtime_name} berhasil dimatikan`, now);
      } else if (res === "auth_expired") {
        this.sql.exec(
          `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
          now
        );
        await this.maybeSendReauthAlert(
          "OAuth kedaluwarsa saat delete_runtime",
          job.runtime_name
        );
        return;
      } else {
        // Verify via list_runtimes before retrying
        const listed = await this.colab.listRuntimes(tok.accessToken);
        if (listed.ok && !listed.runtimes.includes(job.runtime_name)) {
          this.sql.exec(
            `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
            job.id
          );
          continue;
        }
        const nextAttempts = job.cleanup_attempts + 1;
        if (nextAttempts >= 5) {
          this.sql.exec(
            `UPDATE jobs SET runtime_cleanup_state = 'leaked_alerted', cleanup_attempts = ?, next_cleanup_at = NULL WHERE id = ?`,
            nextAttempts,
            job.id
          );
          await this.tg.sendReply(
            `🚨 <b>PERINGATAN GPU LEAK!</b>\nGagal mematikan runtime Colab 5x berturut-turut:\n• Job: <code>${job.id}</code>\n• Runtime: <code>${escapeHtml(job.runtime_name)}</code>\nHarap matikan manual dari halaman Google Colab untuk menghemat Compute Units!`,
            undefined,
            { nowMs: now }
          );
        } else {
          const delay = cleanupBackoffMs(nextAttempts);
          this.sql.exec(
            `UPDATE jobs SET cleanup_attempts = ?, next_cleanup_at = ? WHERE id = ?`,
            nextAttempts,
            now + delay,
            job.id
          );
        }
      }
    }
  }

  private async findUnownedColabRuntimes(accessToken: string): Promise<ColabRuntimeInfo[]> {
    const listed = await this.colab.listRuntimesDetailed(accessToken);
    if (!listed.ok || listed.details.length === 0) return [];
    const trackedLegacy = this.sql
      .exec<{ runtime_name: string }>(
        `SELECT runtime_name FROM jobs
         WHERE runtime_name IS NOT NULL
           AND (status IN ('starting','running','cancelling') OR runtime_cleanup_state IN ('active','pending_delete'))`
      )
      .toArray()
      .map((r) => r.runtime_name);
    const trackedPool = this.sql
      .exec<{ runtime_name: string }>(
        `SELECT runtime_name FROM active_runtimes
         WHERE state IN ('idle', 'busy', 'busy_probe', 'draining', 'pending_delete')`
      )
      .toArray()
      .map((r) => r.runtime_name);
    const tracked = new Set([...trackedLegacy, ...trackedPool]);
    return listed.details.filter((d) => !tracked.has(d.name));
  }

  private async sendUnownedCleanupPrompt(
    unowned: ColabRuntimeInfo[],
    context: string,
    now: number
  ): Promise<void> {
    if (unowned.length === 0) return;
    const names = unowned.map((u) => u.name);
    const tok = createTgAction(this.sql, {
      action_type: "cleanup_unowned_and_retry",
      payload: { runtime_names: names },
      one_time: true,
      ttl_ms: 3_600_000,
      nowMs: now,
    });
    const listText = unowned
      .map(
        (u) =>
          `• <code>${escapeHtml(u.name)}</code>${u.gpu_profile ? ` (${formatGpuProfileLabel(u.gpu_profile)})` : ""}`
      )
      .join("\n");
    await this.tg.sendReply(
      `⚠️ <b>Terdeteksi Runtime Colab Nyasar (${escapeHtml(context)})</b>\n` +
        `Runtime di luar Colab-Hub ini kemungkinan menyumbat kuota GPU akun Anda:\n${listText}\n` +
        `Tekan tombol di bawah untuk menghapusnya dan langsung coba lagi:`,
      [[{ text: "🗑️ Hapus Runtime Nyasar & Coba Lagi", callback_data: `a:${tok}` }]],
      { nowMs: now }
    );
  }

  private async alertUnownedRuntimes(accessToken: string, now: number, context: string): Promise<void> {
    const unowned = await this.findUnownedColabRuntimes(accessToken);
    if (unowned.length > 0) {
      await this.sendUnownedCleanupPrompt(unowned, context, now);
    }
  }

  private async alarmStepWatchdogs(now: number): Promise<void> {
    let probes = 0;

    // 1. Overdue starting (> 90s, BOTH runtime_name IS NULL and NOT NULL)
    const stuckStarting = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE status = 'starting'
           AND COALESCE(provision_started_at, created_at) + ? <= ?
         LIMIT 2`,
        START_WATCHDOG_MS,
        now
      )
      .toArray();

    for (const j of stuckStarting) {
      if (j.runtime_name !== null) {
        const rel = releaseRuntimeForJob(
          this.sql,
          j,
          "bootstrap_failed",
          now,
          "Bootstrap Colab gagal / DO restart setelah create_runtime"
        );
        this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Bootstrap Colab gagal / DO restart setelah create_runtime',
               runtime_cleanup_state = ?, next_cleanup_at = ?, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          rel.cleanupState,
          rel.nextCleanupAt,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index, j.id);
      } else if (j.provision_attempts < 3) {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'queued', next_provision_at = ?, progress_msg = 'Mencoba ulang provision (idempotent)...'
           WHERE id = ?`,
          now + provisionBackoffMs(j.provision_attempts),
          j.id
        );
      } else {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Provision Colab gagal 3x (timeout/DO restart)',
               tg_notify_pending = 1
           WHERE id = ?`,
          now,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index, j.id);
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (tok.ok && probes < 2) {
          probes++;
          await this.alertUnownedRuntimes(tok.accessToken, now, `Provision 3x gagal ${j.id}`);
        }
      }
    }

    // 2. Overdue cancelling (> 90s with runtime_name IS NULL)
    const stuckCancelling = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE status = 'cancelling'
           AND COALESCE(provision_started_at, created_at) + ? <= ?
         LIMIT 2`,
        START_WATCHDOG_MS,
        now
      )
      .toArray();

    for (const j of stuckCancelling) {
      if (j.runtime_name !== null) {
        const rel = releaseRuntimeForJob(this.sql, j, "cancelled", now);
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = ?, job_secret_hash = NULL,
               runtime_cleanup_state = ?, next_cleanup_at = ?, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          rel.cleanupState,
          rel.nextCleanupAt,
          j.id
        );
      } else {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (tok.ok && probes < 2) {
          probes++;
          await this.alertUnownedRuntimes(tok.accessToken, now, `Cancel mid-provision ${j.id}`);
        }
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = ?, job_secret_hash = NULL, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          j.id
        );
      }
    }

    // 3. Running jobs: hard max_runtime_sec, 3m startup grace, 10m heartbeat silence
    const running = this.sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE status = 'running'`)
      .toArray();

    for (const j of running) {
      const started = j.started_at ?? j.provision_started_at ?? j.created_at;
      const isCacheSyncPhase = j.phase === "cache_sync";

      if (isCacheSyncPhase) {
        const stageNorm =
          typeof j.cache_sync_stage === "string" ? j.cache_sync_stage.trim().toLowerCase() : "";
        const isNonDownloadStage = NON_DOWNLOAD_CACHE_SYNC_STAGES.has(stageNorm);
        const lastProgress = j.cache_sync_last_progress_at ?? j.last_heartbeat_at ?? started;
        const cacheSyncStalled =
          !isNonDownloadStage && now >= lastProgress + CACHE_SYNC_STALL_WATCHDOG_MS;
        const hbCompletelyDead =
          j.last_heartbeat_at !== null && now >= j.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS;
        if ((!cacheSyncStalled && !hbCompletelyDead) || probes >= 2) continue;

        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) continue;
        probes++;

        const listed = await this.colab.listRuntimes(tok.accessToken);
        if (listed.ok && j.runtime_name && !listed.runtimes.includes(j.runtime_name)) {
          const prevRt = getActiveRuntimeByName(this.sql, j.runtime_name);
          const wasLockedCpu = Boolean(prevRt && prevRt.locked === 1 && prevRt.pool === "cpu");
          const rec = handlePreemptedRunningJob(this.sql, this.tx, j, now);
          if (wasLockedCpu && prevRt) {
            await this.notifyLockedCpuDisconnected(prevRt.gpu_profile, prevRt.acquired_at, now);
          } else if (rec.recovered) {
            await this.tg.sendReply(
              `♻️ <b>Preempted — Auto-Recovery #${rec.attempt}/${rec.max_attempts}</b>\n• Job: <code>${escapeHtml(j.id)}</code> (${escapeHtml(j.name)})\n• GPU: <b>${escapeHtml(formatGpuProfileLabel(j.gpu_profile))}</b> (strict, tanpa downgrade)\n• Aksi: Auto-Hunter 60m aktif &amp; lanjut dari checkpoint otomatis.`,
              undefined,
              { nowMs: now }
            );
          }
          continue;
        }

        const tail = await this.fetchLiveLogTail(j, 5000);
        if (tail) {
          appendJobLog(this.sql, j.id, "warn", `Watchdog tail: ${tail.slice(-600)}`, now);
        }
        const fresh = this.sql
          .exec<
            Pick<
              JobRow,
              "status" | "phase" | "last_heartbeat_at" | "cache_sync_last_progress_at" | "cache_sync_stage"
            >
          >(
            `SELECT status, phase, last_heartbeat_at, cache_sync_last_progress_at, cache_sync_stage FROM jobs WHERE id = ? LIMIT 1`,
            j.id
          )
          .toArray()[0];
        if (!fresh || fresh.status !== "running" || fresh.phase !== "cache_sync") {
          continue;
        }
        const freshStage =
          typeof fresh.cache_sync_stage === "string"
            ? fresh.cache_sync_stage.trim().toLowerCase()
            : "";
        const freshIsNonDownload = NON_DOWNLOAD_CACHE_SYNC_STAGES.has(freshStage);
        const freshLastProgress = fresh.cache_sync_last_progress_at ?? fresh.last_heartbeat_at ?? started;
        const stillStalled =
          !freshIsNonDownload && now >= freshLastProgress + CACHE_SYNC_STALL_WATCHDOG_MS;
        const stillDead =
          fresh.last_heartbeat_at !== null && now >= fresh.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS;
        if (!stillStalled && !stillDead) {
          continue;
        }

        const timeoutErr = stillStalled
          ? "Cache sync macet: byte counter stagnan >180 detik (throughput 0 MB/s)"
          : "Runner tidak mengirim heartbeat selama >10 menit saat cache_sync";
        const rel = releaseRuntimeForJob(this.sql, j, "timed_out", now, timeoutErr);
        const upd = stillStalled
          ? this.sql.exec(
              `UPDATE jobs
               SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
                   error_msg = ?,
                   runtime_cleanup_state = ?,
                   next_cleanup_at = ?,
                   tg_notify_pending = 1
               WHERE id = ? AND status = 'running' AND phase = 'cache_sync'
                 AND COALESCE(cache_sync_last_progress_at, last_heartbeat_at, 0) + ? <= ?`,
              now,
              timeoutErr,
              rel.cleanupState,
              rel.nextCleanupAt,
              j.id,
              CACHE_SYNC_STALL_WATCHDOG_MS,
              now
            )
          : this.sql.exec(
              `UPDATE jobs
               SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
                   error_msg = ?,
                   runtime_cleanup_state = ?,
                   next_cleanup_at = ?,
                   tg_notify_pending = 1
               WHERE id = ? AND status = 'running' AND phase = 'cache_sync'
                 AND last_heartbeat_at IS NOT NULL AND last_heartbeat_at + ? <= ?`,
              now,
              timeoutErr,
              rel.cleanupState,
              rel.nextCleanupAt,
              j.id,
              HEARTBEAT_WATCHDOG_MS,
              now
            );
        if (upd.rowsWritten > 0) {
          cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index, j.id);
        }
        continue;
      }

      if (now >= started + j.max_runtime_sec * 1000) {
        const rel = releaseRuntimeForJob(
          this.sql,
          j,
          "timed_out",
          now,
          "Melewati batas durasi maksimum (max_runtime_sec)"
        );
        this.sql.exec(
          `UPDATE jobs
           SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Melewati batas durasi maksimum (max_runtime_sec)',
               runtime_cleanup_state = ?,
               next_cleanup_at = ?,
               tg_notify_pending = 1
           WHERE id = ?`,
          now,
          rel.cleanupState,
          rel.nextCleanupAt,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index, j.id);
        appendJobLog(this.sql, j.id, "error", "Job dihentikan oleh hard timeout watchdog", now);
        continue;
      }

      const startupSilent = j.last_heartbeat_at === null && now >= started + STARTUP_GRACE_MS;
      const hbSilent = j.last_heartbeat_at !== null && now >= j.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS;
      if ((!startupSilent && !hbSilent) || probes >= 2) continue;

      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) continue;
      probes++;

      const listed = await this.colab.listRuntimes(tok.accessToken);
      if (listed.ok && j.runtime_name && !listed.runtimes.includes(j.runtime_name)) {
        const prevRt = getActiveRuntimeByName(this.sql, j.runtime_name);
        const wasLockedCpu = Boolean(prevRt && prevRt.locked === 1 && prevRt.pool === "cpu");
        const rec = handlePreemptedRunningJob(this.sql, this.tx, j, now);
        if (wasLockedCpu && prevRt) {
          await this.notifyLockedCpuDisconnected(prevRt.gpu_profile, prevRt.acquired_at, now);
        } else if (rec.recovered) {
          await this.tg.sendReply(
            `♻️ <b>Preempted — Auto-Recovery #${rec.attempt}/${rec.max_attempts}</b>\n• Job: <code>${escapeHtml(j.id)}</code> (${escapeHtml(j.name)})\n• GPU: <b>${escapeHtml(formatGpuProfileLabel(j.gpu_profile))}</b> (strict, tanpa downgrade)\n• Aksi: Auto-Hunter 60m aktif &amp; lanjut dari checkpoint otomatis.`,
            undefined,
            { nowMs: now }
          );
        }
        continue;
      }

      // Runtime still exists: grab 5s tail then terminate hung job (guarded by AND status = 'running')
      const tail = await this.fetchLiveLogTail(j, 5000);
      if (tail) {
        appendJobLog(this.sql, j.id, "warn", `Watchdog tail: ${tail.slice(-600)}`, now);
      }
      // Re-check fresh SQLite state after async probes so an active job that just
      // reported a heartbeat is never mistakenly marked timed_out.
      const fresh = this.sql
        .exec<Pick<JobRow, "status" | "last_heartbeat_at">>(
          `SELECT status, last_heartbeat_at FROM jobs WHERE id = ? LIMIT 1`,
          j.id
        )
        .toArray()[0];
      if (!fresh || fresh.status !== "running") {
        continue;
      }
      const stillStartupSilent =
        fresh.last_heartbeat_at === null && now >= started + STARTUP_GRACE_MS;
      const stillHbSilent =
        fresh.last_heartbeat_at !== null &&
        now >= fresh.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS;
      if (!stillStartupSilent && !stillHbSilent) {
        continue;
      }

      const timeoutErr = stillStartupSilent
        ? "Runner tidak mengirim heartbeat awal dalam 3 menit (crash/bootstrap gagal)"
        : "Runner tidak mengirim heartbeat selama >10 menit (hung/OOM)";
      const rel = releaseRuntimeForJob(this.sql, j, "timed_out", now, timeoutErr);
      const upd = this.sql.exec(
        `UPDATE jobs
         SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
             error_msg = ?,
             runtime_cleanup_state = ?,
             next_cleanup_at = ?,
             tg_notify_pending = 1
         WHERE id = ? AND status = 'running'
           AND (last_heartbeat_at IS NULL OR last_heartbeat_at + ? <= ?)`,
        now,
        timeoutErr,
        rel.cleanupState,
        rel.nextCleanupAt,
        j.id,
        HEARTBEAT_WATCHDOG_MS,
        now
      );
      if (upd.rowsWritten > 0) {
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index, j.id);
      }
    }

    // 4. Promote draining / busy_probe pooled runtimes to idle after grace period
    this.sql.exec(
      `UPDATE active_runtimes
       SET state = 'idle', drain_until_at = NULL
       WHERE state IN ('draining', 'busy_probe') AND COALESCE(drain_until_at, 0) <= ?`,
      now
    );

    // 5. Periodic liveness verification for idle runtimes (detect silent Colab preemption)
    const staleIdle = this.sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes
         WHERE state = 'idle'
           AND COALESCE(last_verified_at, acquired_at) + ? <= ?`,
        IDLE_VERIFY_INTERVAL_MS,
        now
      )
      .toArray();
    if (staleIdle.length > 0 && probes < 2 && isGoogleAuthValid(this.sql)) {
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (tok.ok) {
        probes++;
        const listed = await this.colab.listRuntimes(tok.accessToken);
        if (listed.ok) {
          const allIdle = listActiveRuntimes(this.sql, ["idle"]);
          for (const rt of allIdle) {
            let alive = listed.runtimes.includes(rt.runtime_name);
            // Active Kernel Keep-Alive Ping for locked idle runtimes (GPU & CPU) to prevent Colab idle drop.
            // Strictly guarded by state === 'idle' && current_job_id === null so running jobs are never disturbed.
            if (alive && rt.locked === 1 && rt.state === "idle" && rt.current_job_id === null && probes < 4) {
              probes++;
              const ping = await this.colab.executeCode(
                tok.accessToken,
                rt.runtime_name,
                "pass",
                5_000
              );
              if (!ping.ok && ping.notFound) {
                alive = false;
              }
            }
            if (alive) {
              this.sql.exec(
                `UPDATE active_runtimes SET last_verified_at = ? WHERE runtime_name = ?`,
                now,
                rt.runtime_name
              );
            } else {
              this.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = ?`, rt.runtime_name);
              closeRuntimeSession(this.sql, rt.runtime_name, "preempted_while_idle", now);
              if (rt.locked === 1) {
                if (rt.pool === "cpu") {
                  await this.notifyLockedCpuDisconnected(rt.gpu_profile, rt.acquired_at, now);
                } else {
                  const usedCu = estimateRuntimeCu(rt.gpu_profile, rt.acquired_at, now, now);
                  const retryLockTok = createTgAction(this.sql, {
                    action_type: "lock_gpu_select",
                    payload: { gpu_profile: rt.gpu_profile },
                    one_time: true,
                    ttl_ms: 86_400_000,
                    nowMs: now,
                  });
                  const rtLabel = formatGpuProfileLabel(rt.gpu_profile);
                  await this.tg.sendReply(
                    `⚠️ <b>GPU ${rtLabel} Terputus oleh Google Colab</b>\n` +
                      `Google Colab menutup GPU yang sedang dikunci. Hitungan kuota sudah berhenti.\n` +
                      `• Lama menyala: ${formatDuration(rt.acquired_at, now)} (~${usedCu.toFixed(2)} CU)`,
                    [[{ text: `🔒 Kunci ${rtLabel} Lagi`, callback_data: `a:${retryLockTok}` }]],
                    { nowMs: now }
                  );
                }
              }
            }
          }
        }
      }
    }

    // 6. Locked check-in prompts ("Masih dipakai?" — GPU only) & unlocked Dead-Man's Switch
    const currentIdle = listActiveRuntimes(this.sql, ["idle"]);
    for (const rt of currentIdle) {
      const usedCu = estimateRuntimeCu(rt.gpu_profile, rt.acquired_at, now, now);
      const durText = formatDuration(rt.acquired_at, now);

      if (rt.locked === 1) {
        // Locked CPU stays locked indefinitely until manually released by the user (or Colab server disconnect).
        if (rt.pool === "cpu") {
          continue;
        }
        if (rt.checkin_deadline_at !== null && now >= rt.checkin_deadline_at) {
          this.sql.exec(
            `UPDATE active_runtimes
             SET state = 'pending_delete', locked = 0, next_cleanup_at = ?,
                 checkin_prompted_at = NULL, checkin_deadline_at = NULL
             WHERE runtime_name = ?`,
            now,
            rt.runtime_name
          );
          this.sql.exec(
            `UPDATE runtime_sessions
             SET release_reason = COALESCE(release_reason, 'locked_checkin_timeout')
             WHERE runtime_name = ? AND released_at IS NULL`,
            rt.runtime_name
          );
          await this.tg.sendReply(
            `🔌 <b>GPU ${formatGpuProfileLabel(rt.gpu_profile)} Dimatikan Otomatis</b>\n` +
              `Tidak ada jawaban saat GPU menganggur, jadi GPU dimatikan supaya kuota Anda tidak habis sia-sia.\n` +
              `• Total menyala: ${durText} (perkiraan ~${usedCu.toFixed(2)} CU)`,
            undefined,
            { nowMs: now }
          );
          continue;
        }

        const intervalMs = getLockCheckinIntervalMs(rt.gpu_profile, this.env);
        if (rt.checkin_prompted_at === null && now >= rt.last_active_at + intervalMs) {
          const graceMs = getLockCheckinGraceMs(this.env);
          const graceMin = Math.max(1, Math.round(graceMs / 60_000));
          const idleMin = Math.max(1, Math.round((now - rt.last_active_at) / 60_000));
          this.sql.exec(
            `UPDATE active_runtimes
             SET checkin_prompted_at = ?, checkin_deadline_at = ?
             WHERE runtime_name = ?`,
            now,
            now + graceMs,
            rt.runtime_name
          );
          const keepTok = createTgAction(this.sql, {
            action_type: "lock_checkin_keep",
            payload: { runtime_name: rt.runtime_name },
            one_time: true,
            ttl_ms: graceMs + 300_000,
            nowMs: now,
          });
          const offTok = createTgAction(this.sql, {
            action_type: "release_runtime_confirm",
            payload: { runtime_name: rt.runtime_name },
            one_time: true,
            ttl_ms: graceMs + 300_000,
            nowMs: now,
          });
          await this.tg.sendReply(
            `🔔 <b>GPU ${formatGpuProfileLabel(rt.gpu_profile)} Terkunci — Masih Dipakai?</b>\n` +
              `GPU sudah menganggur <b>${idleMin} menit</b> (total menyala ${durText}, perkiraan ~${usedCu.toFixed(2)} CU).\n` +
              `Jika tidak dijawab dalam <b>${graceMin} menit</b>, GPU akan dimatikan otomatis.`,
            [
              [
                { text: "✅ Masih Dipakai", callback_data: `a:${keepTok}` },
                { text: "🔌 Matikan GPU", callback_data: `a:${offTok}` },
              ],
            ],
            { nowMs: now }
          );
        }
        continue;
      }

      // Unlocked persistent runtime: Dead-Man's Switch (warn then auto-teardown)
      const warnMs = getIdleWarnMs(rt.gpu_profile, this.env);
      const ttlMs = getIdleTtlMs(rt.gpu_profile, this.env);
      if (now >= rt.last_active_at + ttlMs) {
        this.sql.exec(
          `UPDATE active_runtimes
           SET state = 'pending_delete', next_cleanup_at = ?
           WHERE runtime_name = ?`,
          now,
          rt.runtime_name
        );
        this.sql.exec(
          `UPDATE runtime_sessions
           SET release_reason = COALESCE(release_reason, 'idle_ttl_timeout')
           WHERE runtime_name = ? AND released_at IS NULL`,
          rt.runtime_name
        );
        await this.tg.sendReply(
          `🔌 <b>GPU ${formatGpuProfileLabel(rt.gpu_profile)} Dimatikan Otomatis</b>\n` +
            `GPU sudah terlalu lama menganggur tanpa pekerjaan baru.\n` +
            `• Total menyala: ${durText} (perkiraan ~${usedCu.toFixed(2)} CU)`,
          undefined,
          { nowMs: now }
        );
      } else if (rt.idle_warned_at === null && now >= rt.last_active_at + warnMs) {
        const remainMin = Math.max(1, Math.round((rt.last_active_at + ttlMs - now) / 60_000));
        this.sql.exec(
          `UPDATE active_runtimes SET idle_warned_at = ? WHERE runtime_name = ?`,
          now,
          rt.runtime_name
        );
        const offTok = createTgAction(this.sql, {
          action_type: "release_runtime_confirm",
          payload: { runtime_name: rt.runtime_name },
          one_time: true,
          ttl_ms: ttlMs,
          nowMs: now,
        });
        await this.tg.sendReply(
          `⏳ <b>GPU ${formatGpuProfileLabel(rt.gpu_profile)} Masih Menyala (Menganggur)</b>\n` +
            `• Lama menyala: ${durText} (perkiraan ~${usedCu.toFixed(2)} CU)\n` +
            `• Akan dimatikan otomatis dalam ~<b>${remainMin} menit</b> jika tidak ada pekerjaan baru.`,
          [[{ text: "🔌 Matikan GPU Sekarang", callback_data: `a:${offTok}` }]],
          { nowMs: now }
        );
      }
    }
  }

  private buildAlternativeGpuButtons(
    availableProfiles: readonly GpuProfile[],
    excludeProfile: GpuProfile,
    nowMs: number
  ): InlineButton[][] {
    const gpuAlternatives = availableProfiles.filter(
      (p) => profileToPool(p) === "gpu" && p !== excludeProfile && isLockableGpuProfile(p)
    );
    if (gpuAlternatives.length === 0) return [];
    const buttons = gpuAlternatives.map((p) => {
      const tok = createTgAction(this.sql, {
        action_type: "lock_gpu_select",
        payload: { gpu_profile: p },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      return { text: `🔒 Kunci ${formatGpuProfileLabel(p)}`, callback_data: `a:${tok}` };
    });
    const rows: InlineButton[][] = [];
    for (let i = 0; i < buttons.length; i += 3) {
      rows.push(buttons.slice(i, i + 3));
    }
    return rows;
  }

  private async notifyLockedCpuDisconnected(
    profile: GpuProfile,
    acquiredAt: number,
    now: number
  ): Promise<void> {
    const usedCu = estimateRuntimeCu(profile, acquiredAt, now, now);
    const rtLabel = formatGpuProfileLabel(profile);
    const retryProfile: LockableCpuProfile = isLockableCpuProfile(profile) ? profile : "cpu";
    const retryLockTok = createTgAction(this.sql, {
      action_type: "lock_cpu_select",
      payload: { gpu_profile: retryProfile },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs: now,
    });
    await this.tg.sendReply(
      `⚠️ <b>CPU ${rtLabel} Terputus oleh Google Colab</b>\n` +
        `Google Colab menutup runtime CPU yang sedang dikunci (mis. batas sesi server tercapai atau koneksi terputus).\n` +
        `• Lama menyala: ${formatDuration(acquiredAt, now)} (~${usedCu.toFixed(2)} CU)`,
      [[{ text: `🖥️ Kunci ${rtLabel} Lagi`, callback_data: `a:${retryLockTok}` }]],
      { nowMs: now }
    );
  }

  private async alarmStepAcquireLockedRuntime(now: number): Promise<void> {
    await this.alarmStepAcquireLockedGpuRuntime(now);
    await this.alarmStepAcquireLockedCpuRuntime(now);
  }

  private async alarmStepAcquireLockedCpuRuntime(now: number): Promise<void> {
    const req = getCpuLockRequest(this.sql);
    if (!req || now < req.next_try_at || now < getProvisionCooldownUntil(this.sql)) return;

    const targetProfile: LockableCpuProfile = req.profile;
    const targetLabel = formatGpuProfileLabel(targetProfile);
    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      clearCpuLockRequest(this.sql);
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        await this.maybeSendReauthAlert(
          `OAuth diperlukan untuk menyalakan & mengunci ${targetLabel}`
        );
      } else {
        await this.tg.sendReply(
          `⚠️ Gagal menyalakan ${targetLabel} karena koneksi Google sementara bermasalah. Silakan coba /kunci_cpu lagi.`,
          undefined,
          { nowMs: now }
        );
      }
      return;
    }

    const existing = getLiveCpuRuntime(this.sql);
    if (existing) {
      clearCpuLockRequest(this.sql);
      if (existing.gpu_profile === targetProfile) {
        this.sql.exec(
          `UPDATE active_runtimes
           SET locked = 1, retention_mode = 'persistent', last_active_at = ?,
               idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL
           WHERE runtime_name = ?`,
          now,
          existing.runtime_name
        );
        this.sql.exec(
          `UPDATE runtime_sessions SET locked = 1, retention_mode = 'persistent'
           WHERE runtime_name = ? AND released_at IS NULL`,
          existing.runtime_name
        );
        await this.tg.sendReply(
          `🖥️🔒 <b>Runtime ${formatGpuProfileLabel(existing.gpu_profile)} Terkunci untuk Anda!</b>`,
          undefined,
          { nowMs: now }
        );
      } else {
        await this.tg.sendReply(
          `⚠️ Saat ini sudah ada CPU <b>${formatGpuProfileLabel(existing.gpu_profile)}</b> yang menyala. Matikan dulu lewat /lepas_cpu sebelum mengunci ${targetLabel}.`,
          undefined,
          { nowMs: now }
        );
      }
      return;
    }

    const hasHuntTime = typeof req.hunt_until === "number" && now < req.hunt_until;
    const effCd = getEffectiveProvisionCooldownUntil(this.sql, targetProfile, now);
    if (effCd > now && hasHuntTime) {
      setCpuLockRequest(
        this.sql,
        { ...req, next_try_at: Math.min(req.hunt_until!, Math.max(now + 10_000, effCd)) },
        now
      );
      return;
    }

    const specRes = await this.colab.resolveRuntimeSpec(targetProfile, tok.accessToken, this.sql, now);
    if (!specRes.ok) {
      clearCpuLockRequest(this.sql);
      const altCpuButtons: InlineButton[][] = [];
      const cpuAlts = specRes.available_profiles.filter(
        (p): p is LockableCpuProfile => isLockableCpuProfile(p) && p !== targetProfile
      );
      if (cpuAlts.length > 0) {
        altCpuButtons.push(
          cpuAlts.map((p) => {
            const altTok = createTgAction(this.sql, {
              action_type: "lock_cpu_select",
              payload: { gpu_profile: p },
              one_time: true,
              ttl_ms: 86_400_000,
              nowMs: now,
            });
            return { text: `🖥️ Lock ${formatGpuProfileLabel(p)}`, callback_data: `a:${altTok}` };
          })
        );
      }
      await this.tg.sendReply(
        `⚠️ <b>Runtime ${targetLabel} sedang tidak tersedia di akun Colab Anda.</b>\n` +
          `Saya tidak menggantinya diam-diam.${cpuAlts.length > 0 ? " Anda bisa memilih profil CPU lain di bawah:" : ""}`,
        altCpuButtons,
        { nowMs: now }
      );
      return;
    }

    // Smart Adoption: only adopt an unowned CPU runtime matching the exact requested CPU profile.
    if (req.attempts > 0) {
      const unownedBefore = await this.findUnownedColabRuntimes(tok.accessToken).catch(() => []);
      const adoptable = unownedBefore.find((u) => u.gpu_profile === targetProfile);
      if (adoptable) {
        adoptExistingRuntime(this.sql, this.tx, {
          runtime_name: adoptable.name,
          gpu_profile: targetProfile,
          locked: 1,
          nowMs: now,
        });
        clearCpuLockRequest(this.sql);
        clearProvisionCooldown(this.sql);
        recordProfileProvisionSuccess(this.sql, targetProfile, now);
        const releaseTok = createTgAction(this.sql, {
          action_type: "release_runtime_confirm",
          payload: { runtime_name: adoptable.name, pool: "cpu" },
          one_time: true,
          ttl_ms: 86_400_000,
          nowMs: now,
        });
        await this.tg.sendReply(
          `⚡ <b>Runtime ${targetLabel} Berhasil Diadopsi &amp; Dikunci!</b>\n` +
            `• Menemukan runtime aktif <code>${escapeHtml(adoptable.name)}</code> di akun Colab Anda dan langsung mengamankannya untuk pool CPU.`,
          [[{ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${releaseTok}` }]],
          { nowMs: now }
        );
        return;
      }
    }

    const created = await this.colab.createRuntime(tok.accessToken, specRes.spec, req.request_id);
    if (!created.ok) {
      if (created.authExpired) {
        this.sql.exec(
          `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
          now
        );
        clearCpuLockRequest(this.sql);
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat menyalakan CPU terkunci");
        return;
      }

      if (
        created.errorKind === "precondition" ||
        created.errorKind === "capacity" ||
        created.errorKind === "rate_limited"
      ) {
        this.colab.invalidateRuntimeSpecsCache(this.sql);
      }

      const nextAttempts = req.attempts + 1;
      const nextRequestId =
        created.errorKind === "deadline" ? req.request_id : crypto.randomUUID();
      let unownedAlertedAt = req.unowned_alerted_at;

      if (created.errorKind === "rate_limited") {
        setProvisionCooldown(this.sql, now);
        recordProfileProvisionFailure(this.sql, targetProfile, now);
      } else if (created.errorKind === "precondition" || created.errorKind === "capacity" || created.retryable) {
        recordProfileProvisionFailure(this.sql, targetProfile, now);
      }

      if (created.errorKind === "precondition") {
        const unowned = await this.findUnownedColabRuntimes(tok.accessToken).catch(() => []);
        const adoptable = unowned.find((u) => u.gpu_profile === targetProfile);
        if (adoptable) {
          adoptExistingRuntime(this.sql, this.tx, {
            runtime_name: adoptable.name,
            gpu_profile: targetProfile,
            locked: 1,
            nowMs: now,
          });
          clearCpuLockRequest(this.sql);
          clearProvisionCooldown(this.sql);
          recordProfileProvisionSuccess(this.sql, targetProfile, now);
          const releaseTok = createTgAction(this.sql, {
            action_type: "release_runtime_confirm",
            payload: { runtime_name: adoptable.name, pool: "cpu" },
            one_time: true,
            ttl_ms: 86_400_000,
            nowMs: now,
          });
          await this.tg.sendReply(
            `⚡ <b>Runtime ${targetLabel} Berhasil Diadopsi &amp; Dikunci!</b>\n` +
              `• Runtime aktif <code>${escapeHtml(adoptable.name)}</code> sudah menyala di akun Anda dan langsung diamankan.`,
            [[{ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${releaseTok}` }]],
            { nowMs: now }
          );
          return;
        }
        if (unowned.length > 0 && !unownedAlertedAt) {
          unownedAlertedAt = now;
          await this.sendUnownedCleanupPrompt(unowned, `412 saat mengunci ${targetLabel}`, now);
        }
      }

      if (hasHuntTime) {
        const cdUntil = getEffectiveProvisionCooldownUntil(this.sql, targetProfile, now);
        const backoff = huntBackoffMs(nextAttempts);
        const nextTryAt = Math.min(req.hunt_until!, Math.max(now + backoff, cdUntil));
        setCpuLockRequest(
          this.sql,
          {
            ...req,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: nextTryAt,
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      }

      if (
        (created.errorKind === "precondition" || created.errorKind === "rate_limited") &&
        req.attempts < 2
      ) {
        const cdUntil = getEffectiveProvisionCooldownUntil(this.sql, targetProfile, now);
        setCpuLockRequest(
          this.sql,
          {
            ...req,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: Math.max(now + 15_000, cdUntil),
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      } else if (created.retryable && req.attempts < 1) {
        setCpuLockRequest(
          this.sql,
          {
            ...req,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: now + 10_000,
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      }

      clearCpuLockRequest(this.sql);
      const retryTok = createTgAction(this.sql, {
        action_type: "lock_cpu_select",
        payload: { gpu_profile: targetProfile },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs: now,
      });
      await this.tg.sendReply(
        `⚠️ <b>Gagal menyalakan &amp; mengunci ${targetLabel} (${nextAttempts} percobaan).</b>\n` +
          `Slot dari Google Colab sedang penuh atau sibuk. Anda bisa coba lagi:`,
        [[{ text: `🔄 Coba Lock ${targetLabel} Lagi`, callback_data: `a:${retryTok}` }]],
        { nowMs: now }
      );
      return;
    }

    clearProvisionCooldown(this.sql);
    recordProfileProvisionSuccess(this.sql, targetProfile, now);

    // Check if user cancelled the CPU lock while createRuntime was in-flight
    const stillPending = getCpuLockRequest(this.sql);
    if (!stillPending || stillPending.request_id !== req.request_id) {
      await this.colab.deleteRuntime(tok.accessToken, created.runtimeName);
      return;
    }

    this.tx(() => {
      registerActiveRuntime(this.sql, {
        runtime_name: created.runtimeName,
        gpu_profile: targetProfile,
        pool: "cpu",
        state: "idle",
        current_job_id: null,
        retention_mode: "persistent",
        locked: 1,
        nowMs: now,
      });
      clearCpuLockRequest(this.sql);
    });

    const releaseTok = createTgAction(this.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: created.runtimeName, pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs: now,
    });
    const sent = await this.tg.sendReply(
      `🖥️🔒 <b>Runtime ${targetLabel} Berhasil Dinyalakan &amp; Dikunci!</b>\n` +
        `• Semua pekerjaan CPU berikutnya akan memakai ulang VM ini tanpa perlu boot ulang.\n` +
        `• Runtime CPU tetap terkunci &amp; tidak dimatikan otomatis saat idle sampai Anda mematikannya sendiri.`,
      [[{ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${releaseTok}` }]],
      { nowMs: now }
    );
    if (sent.ok && sent.messageId) {
      this.sql.exec(
        `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('last_cpu_lock_card_message_id', ?, ?)`,
        String(sent.messageId),
        now
      );
    }
  }

  private async alarmStepAcquireLockedGpuRuntime(now: number): Promise<void> {
    const req = getGpuLockRequest(this.sql);
    if (!req || now < req.next_try_at || now < getProvisionCooldownUntil(this.sql)) return;

    const reqLabel = req.any_gpu ? "GPU Apa Saja" : formatGpuProfileLabel(req.profile);
    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      clearGpuLockRequest(this.sql);
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        await this.maybeSendReauthAlert(
          `OAuth diperlukan untuk menyalakan & mengunci ${reqLabel}`
        );
      } else {
        await this.tg.sendReply(
          `⚠️ Gagal menyalakan ${reqLabel} karena koneksi Google sementara bermasalah. Silakan coba /kunci_gpu lagi.`,
          undefined,
          { nowMs: now }
        );
      }
      return;
    }

    const existing = getLiveGpuRuntime(this.sql);
    if (existing) {
      clearGpuLockRequest(this.sql);
      if (req.any_gpu || existing.gpu_profile === req.profile) {
        this.sql.exec(
          `UPDATE active_runtimes
           SET locked = 1, retention_mode = 'persistent', last_active_at = ?,
               idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL
           WHERE runtime_name = ?`,
          now,
          existing.runtime_name
        );
        this.sql.exec(
          `UPDATE runtime_sessions SET locked = 1, retention_mode = 'persistent'
           WHERE runtime_name = ? AND released_at IS NULL`,
          existing.runtime_name
        );
        await this.tg.sendReply(
          `🔒 <b>GPU ${formatGpuProfileLabel(existing.gpu_profile)} Terkunci untuk Anda!</b>`,
          undefined,
          { nowMs: now }
        );
      } else {
        await this.tg.sendReply(
          `⚠️ Saat ini sudah ada GPU <b>${formatGpuProfileLabel(existing.gpu_profile)}</b> yang menyala. Matikan dulu lewat /lepas_gpu sebelum mengunci ${reqLabel}.`,
          undefined,
          { nowMs: now }
        );
      }
      return;
    }

    const specsInfo = await this.colab.listRuntimeSpecs(tok.accessToken, this.sql, { nowMs: now });
    const health = getGpuProfileHealth(this.sql, now);
    const candidates: LockableGpuProfile[] = req.any_gpu
      ? buildGpuHuntCandidates("any", specsInfo.available_profiles, health, now)
      : [req.profile];

    // Pick first candidate not currently in per-profile cooldown
    const readyCandidate = candidates.find(
      (c) => getEffectiveProvisionCooldownUntil(this.sql, c, now) <= now
    );
    const hasHuntTime = typeof req.hunt_until === "number" && now < req.hunt_until;
    if (!readyCandidate) {
      if (hasHuntTime) {
        const earliestCd = Math.min(
          ...candidates.map((c) => getEffectiveProvisionCooldownUntil(this.sql, c, now))
        );
        setGpuLockRequest(
          this.sql,
          { ...req, next_try_at: Math.min(req.hunt_until!, Math.max(now + 10_000, earliestCd)) },
          now
        );
        return;
      }
    }

    const targetProfile: LockableGpuProfile = readyCandidate ?? req.profile;
    const targetLabel = formatGpuProfileLabel(targetProfile);

    // Strict check for single-profile lock: never silently downgrade user's chosen GPU profile!
    const specRes = await this.colab.resolveRuntimeSpec(targetProfile, tok.accessToken, this.sql, now);
    if (!specRes.ok) {
      clearGpuLockRequest(this.sql);
      const altBtns = this.buildAlternativeGpuButtons(specRes.available_profiles, targetProfile, now);
      await this.tg.sendReply(
        `⚠️ <b>GPU ${targetLabel} sedang tidak tersedia di akun Colab Anda.</b>\n` +
          `Saya tidak menggantinya diam-diam. Silakan pilih jenis GPU lain yang tersedia di bawah ini:`,
        altBtns,
        { nowMs: now }
      );
      return;
    }

    // Smart Adoption: if an unowned live GPU matching our candidate list already exists on Colab, adopt it in 0s!
    if (req.any_gpu || req.attempts > 0) {
      const unownedBefore = await this.findUnownedColabRuntimes(tok.accessToken).catch(() => []);
      const adoptable = unownedBefore.find(
        (u) =>
          u.gpu_profile &&
          isLockableGpuProfile(u.gpu_profile) &&
          candidates.includes(u.gpu_profile)
      );
      if (adoptable && adoptable.gpu_profile && isLockableGpuProfile(adoptable.gpu_profile)) {
        const adoptedProfile = adoptable.gpu_profile;
        adoptExistingRuntime(this.sql, this.tx, {
          runtime_name: adoptable.name,
          gpu_profile: adoptedProfile,
          locked: 1,
          nowMs: now,
        });
        clearGpuLockRequest(this.sql);
        clearProvisionCooldown(this.sql);
        recordProfileProvisionSuccess(this.sql, adoptedProfile, now);
        const adoptedLabel = formatGpuProfileLabel(adoptedProfile);
        const releaseTok = createTgAction(this.sql, {
          action_type: "release_runtime_confirm",
          payload: { runtime_name: adoptable.name },
          one_time: true,
          ttl_ms: 86_400_000,
          nowMs: now,
        });
        await this.tg.sendReply(
          `⚡ <b>GPU ${adoptedLabel} Berhasil Diadopsi &amp; Dikunci (0 detik)!</b>\n` +
            `• Menemukan runtime aktif <code>${escapeHtml(adoptable.name)}</code> di akun Colab Anda dan langsung mengamankannya untuk Colab-Hub.`,
          [[{ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${releaseTok}` }]],
          { nowMs: now }
        );
        return;
      }
    }

    const created = await this.colab.createRuntime(tok.accessToken, specRes.spec, req.request_id);
    if (!created.ok) {
      if (created.authExpired) {
        this.sql.exec(
          `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
          now
        );
        clearGpuLockRequest(this.sql);
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat menyalakan GPU terkunci");
        return;
      }

      if (
        created.errorKind === "precondition" ||
        created.errorKind === "capacity" ||
        created.errorKind === "rate_limited"
      ) {
        this.colab.invalidateRuntimeSpecsCache(this.sql);
      }

      const nextAttempts = req.attempts + 1;
      const nextRequestId =
        created.errorKind === "deadline" ? req.request_id : crypto.randomUUID();
      let unownedAlertedAt = req.unowned_alerted_at;

      if (created.errorKind === "rate_limited") {
        setProvisionCooldown(this.sql, now);
        recordProfileProvisionFailure(this.sql, targetProfile, now);
      } else if (created.errorKind === "precondition" || created.errorKind === "capacity" || created.retryable) {
        recordProfileProvisionFailure(this.sql, targetProfile, now);
      }

      // On HTTP 412, inspect unowned runtimes: adopt if matching, else offer 1-click cleanup once
      if (created.errorKind === "precondition") {
        const unowned = await this.findUnownedColabRuntimes(tok.accessToken).catch(() => []);
        const adoptable = unowned.find(
          (u) =>
            u.gpu_profile &&
            isLockableGpuProfile(u.gpu_profile) &&
            candidates.includes(u.gpu_profile)
        );
        if (adoptable && adoptable.gpu_profile && isLockableGpuProfile(adoptable.gpu_profile)) {
          const adoptedProfile = adoptable.gpu_profile;
          adoptExistingRuntime(this.sql, this.tx, {
            runtime_name: adoptable.name,
            gpu_profile: adoptedProfile,
            locked: 1,
            nowMs: now,
          });
          clearGpuLockRequest(this.sql);
          clearProvisionCooldown(this.sql);
          recordProfileProvisionSuccess(this.sql, adoptedProfile, now);
          const adoptedLabel = formatGpuProfileLabel(adoptedProfile);
          const releaseTok = createTgAction(this.sql, {
            action_type: "release_runtime_confirm",
            payload: { runtime_name: adoptable.name },
            one_time: true,
            ttl_ms: 86_400_000,
            nowMs: now,
          });
          await this.tg.sendReply(
            `⚡ <b>GPU ${adoptedLabel} Berhasil Diadopsi &amp; Dikunci (0 detik)!</b>\n` +
              `• Runtime aktif <code>${escapeHtml(adoptable.name)}</code> sudah menyala di akun Anda dan langsung diamankan.`,
            [[{ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${releaseTok}` }]],
            { nowMs: now }
          );
          return;
        }
        if (unowned.length > 0 && !unownedAlertedAt) {
          unownedAlertedAt = now;
          await this.sendUnownedCleanupPrompt(unowned, `412 saat mengunci ${targetLabel}`, now);
        }
      }

      // If another candidate in any_gpu hunt is immediately ready, switch in 1s!
      const nextReadyCandidate =
        created.errorKind !== "rate_limited"
          ? candidates.find(
              (c) => c !== targetProfile && getEffectiveProvisionCooldownUntil(this.sql, c, now) <= now
            )
          : undefined;
      if (nextReadyCandidate) {
        setGpuLockRequest(
          this.sql,
          {
            ...req,
            profile: nextReadyCandidate,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: now + 1_000,
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      }

      // Auto-Hunter mode: keep polling politely until hunt_until
      if (hasHuntTime) {
        const earliestCd = Math.min(
          ...candidates.map((c) => getEffectiveProvisionCooldownUntil(this.sql, c, now))
        );
        const backoff = huntBackoffMs(nextAttempts);
        const nextTryAt = Math.min(req.hunt_until!, Math.max(now + backoff, earliestCd));
        setGpuLockRequest(
          this.sql,
          {
            ...req,
            profile: targetProfile,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: nextTryAt,
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      }

      // Non-hunt fallback (hunt_minutes === 0 or legacy request): max 2 retries
      if (
        (created.errorKind === "precondition" || created.errorKind === "rate_limited") &&
        req.attempts < 2
      ) {
        const cdUntil = getEffectiveProvisionCooldownUntil(this.sql, targetProfile, now);
        setGpuLockRequest(
          this.sql,
          {
            ...req,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: Math.max(now + 15_000, cdUntil),
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      } else if (created.retryable && req.attempts < 1) {
        setGpuLockRequest(
          this.sql,
          {
            ...req,
            request_id: nextRequestId,
            attempts: nextAttempts,
            next_try_at: now + 10_000,
            ...(unownedAlertedAt ? { unowned_alerted_at: unownedAlertedAt } : {}),
          },
          now
        );
        return;
      }

      clearGpuLockRequest(this.sql);
      const specs = await this.colab.listRuntimeSpecs(tok.accessToken, this.sql, { nowMs: now });
      const altBtns = this.buildAlternativeGpuButtons(specs.available_profiles, targetProfile, now);
      const retryTok = createTgAction(this.sql, {
        action_type: "lock_gpu_select",
        payload: { gpu_profile: req.any_gpu ? "any" : targetProfile },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs: now,
      });
      await this.tg.sendReply(
        `⚠️ <b>Perburuan ${reqLabel} berakhir tanpa slot tersedia (${nextAttempts} percobaan).</b>\n` +
          `Slot dari Google Colab sedang penuh atau sibuk. Anda bisa mulai berburu lagi atau pilih jenis GPU lain:`,
        [[{ text: `🔄 Coba ${reqLabel} Lagi`, callback_data: `a:${retryTok}` }], ...altBtns],
        { nowMs: now }
      );
      return;
    }

    clearProvisionCooldown(this.sql);
    recordProfileProvisionSuccess(this.sql, targetProfile, now);

    // Check if user cancelled the lock while createRuntime was in-flight
    const stillPending = getGpuLockRequest(this.sql);
    if (!stillPending || stillPending.request_id !== req.request_id) {
      await this.colab.deleteRuntime(tok.accessToken, created.runtimeName);
      return;
    }

    this.tx(() => {
      registerActiveRuntime(this.sql, {
        runtime_name: created.runtimeName,
        gpu_profile: targetProfile,
        pool: "gpu",
        state: "idle",
        current_job_id: null,
        retention_mode: "persistent",
        locked: 1,
        nowMs: now,
      });
      clearGpuLockRequest(this.sql);
    });

    const intervalMin = Math.round(getLockCheckinIntervalMs(targetProfile, this.env) / 60_000);
    const releaseTok = createTgAction(this.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: created.runtimeName },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs: now,
    });
    const sent = await this.tg.sendReply(
      `🔒 <b>GPU ${targetLabel} Berhasil Dinyalakan &amp; Dikunci!</b>\n` +
        `• Semua pekerjaan Anda berikutnya akan langsung berjalan tanpa menunggu lama.\n` +
        `• GPU tidak akan mati otomatis setelah pekerjaan selesai atau dibatalkan.\n` +
        `• Jika menganggur ${intervalMin} menit, saya akan mengirim pertanyaan "Masih dipakai?" sebagai pengaman kuota.`,
      [[{ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${releaseTok}` }]],
      { nowMs: now }
    );
    if (sent.ok && sent.messageId) {
      this.sql.exec(
        `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('last_lock_card_message_id', ?, ?)`,
        String(sent.messageId),
        now
      );
    }
  }

  private async ensureJobDriveFolders(
    accessToken: string,
    job: JobRow,
    now: number
  ): Promise<
    | {
        ok: true;
        folders: Awaited<ReturnType<DriveClient["ensureDriveFolders"]>>;
        outFolderId: string;
        outFolderUrl: string | null;
      }
    | { ok: false; err: unknown }
  > {
    try {
      const folders = await this.drive.ensureDriveFolders(accessToken, now);
      let outFolderId = job.drive_output_folder_id;
      let outFolderUrl = job.drive_output_url;
      if (!outFolderId) {
        const created = await this.drive.createJobOutputFolder(
          accessToken,
          job.drive_output_folder,
          now
        );
        outFolderId = created.id;
        outFolderUrl = created.url;
        this.sql.exec(
          `UPDATE jobs SET drive_output_folder_id = ?, drive_output_url = ? WHERE id = ?`,
          outFolderId,
          outFolderUrl,
          job.id
        );
      }
      return { ok: true, folders, outFolderId, outFolderUrl };
    } catch (err) {
      return { ok: false, err };
    }
  }

  private async alarmStepProvisionOne(now: number): Promise<void> {
    const job = pickNextEligibleJob(this.sql, now, this.getCaps());
    if (!job) return;

    const prefs = getComputePrefs(this.sql);
    let fallbackPolicy = extractJobFallbackPolicy(job.params_json, prefs.fallback_policy);
    const lockReq = getGpuLockRequest(this.sql);
    const liveLocked = getLiveGpuRuntime(this.sql);
    const cpuLockReq = getCpuLockRequest(this.sql);
    const liveLockedCpu = getLiveCpuRuntime(this.sql);
    const hasExplicitFallback = (() => {
      try {
        const p = JSON.parse(job.params_json) as Record<string, unknown>;
        return isValidFallbackPolicy(p._fallback_policy);
      } catch {
        return false;
      }
    })();
    if (
      !hasExplicitFallback &&
      ((lockReq && !lockReq.any_gpu && lockReq.profile === job.gpu_profile) ||
        (liveLocked && liveLocked.locked === 1 && liveLocked.gpu_profile === job.gpu_profile) ||
        (cpuLockReq && cpuLockReq.profile === job.gpu_profile) ||
        (liveLockedCpu && liveLockedCpu.locked === 1 && liveLockedCpu.gpu_profile === job.gpu_profile))
    ) {
      fallbackPolicy = "strict";
    }
    const retentionMode = extractJobRetentionMode(
      job.params_json,
      job.gpu_profile,
      prefs.retention_mode,
      job.recipe
    );
    const reusable = pickReusableRuntime(this.sql, job, fallbackPolicy, now);

    const parsedJobParams = (() => {
      try {
        return JSON.parse(job.params_json) as Record<string, unknown>;
      } catch {
        return {} as Record<string, unknown>;
      }
    })();
    const onlyExistingLocked = parsedJobParams._only_existing_locked === true;
    const isCpuOnly = isCpuOnlyJob(job.recipe, parsedJobParams);

    const onlyExistingLockedPoolMismatch = (() => {
      if (!reusable || reusable.locked !== 1) return true;
      if (job.pool === "gpu") return reusable.pool !== "gpu";
      if (isCpuOnly || parsedJobParams._explicit_gpu_profile === true) {
        return reusable.pool !== "cpu";
      }
      return false;
    })();

    if (onlyExistingLocked && onlyExistingLockedPoolMismatch) {
      const poolLbl =
        isCpuOnly || (job.pool === "cpu" && liveLockedCpu)
          ? "CPU"
          : job.pool === "gpu"
            ? "GPU"
            : "CPU/GPU";
      this.tx(() => {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled',
               progress_msg = ?,
               error_msg = ?,
               finished_at = ?,
               tg_notify_pending = 1
           WHERE id = ?`,
          `Dibatalkan: ${poolLbl} ter-lock tidak tersedia (only_existing_locked)`,
          `Dibatalkan: only_existing_locked=true tetapi tidak ada ${poolLbl} ter-lock idle yang kompatibel.`,
          now,
          job.id
        );
        this.sql.exec(
          `UPDATE jobs
           SET status = 'blocked_by_failure',
               progress_msg = 'Diblokir: tahap sebelumnya dibatalkan (only_existing_locked)'
           WHERE pipeline_id = ? AND stage_index > ? AND status = 'queued'`,
          job.pipeline_id,
          job.stage_index
        );
      });
      return;
    }

    // If no reusable runtime is available and pool is at cap because of an unlocked idle runtime,
    // evict that incompatible unlocked idle runtime first so the next tick provisions cleanly.
    if (!reusable) {
      if (now < getEffectiveProvisionCooldownUntil(this.sql, job.gpu_profile, now)) return;
      const occ = getPoolOccupancy(this.sql);
      if (occ[job.pool] >= this.getCaps()[job.pool]) {
        const evictable = findEvictableUnlockedIdleRuntime(this.sql, job.pool);
        if (evictable) {
          this.sql.exec(
            `UPDATE active_runtimes
             SET state = 'pending_delete', next_cleanup_at = ?, drain_until_at = NULL
             WHERE runtime_name = ?`,
            now,
            evictable.runtime_name
          );
          this.sql.exec(
            `UPDATE runtime_sessions
             SET release_reason = COALESCE(release_reason, 'evicted_for_queued_job')
             WHERE runtime_name = ? AND released_at IS NULL`,
            evictable.runtime_name
          );
        }
        return;
      }
    }

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        this.sql.exec(
          `UPDATE jobs SET status = 'awaiting_auth', progress_msg = 'Menunggu re-auth Google OAuth', tg_notify_pending = 1 WHERE id = ?`,
          job.id
        );
        await this.maybeSendReauthAlert(tok.message);
      } else {
        this.sql.exec(`UPDATE jobs SET next_provision_at = ? WHERE id = ?`, now + 30_000, job.id);
      }
      return;
    }

    // Resolve $PREV_OUTPUT / $STAGE_N / $JOB:<id> or drive.google.com URL before provisioning
    const resolvedInput = resolveStageDriveInput(this.sql, job);
    const resolvedInputs = resolveStageDriveInputs(this.sql, job, resolvedInput);

    let parsedParams: Record<string, unknown> = {};
    try {
      parsedParams = JSON.parse(job.params_json) as Record<string, unknown>;
    } catch {
      parsedParams = {};
    }

    const makeBootstrap = (
      rawJobSecret: string,
      folders: Awaited<ReturnType<DriveClient["ensureDriveFolders"]>>,
      outFolderId: string
    ) =>
      buildBootstrapPython(
        {
          job_id: job.id,
          job_secret: rawJobSecret,
          worker_base_url: this.getBaseUrl(),
          recipe: job.recipe,
          params: parsedParams,
          drive_input: resolvedInput,
          ...(resolvedInputs.length > 0 ? { drive_inputs: resolvedInputs } : {}),
          drive_folder_ids: {
            ...folders,
            job_output: outFolderId,
          },
          resume_from_checkpoint: job.resume_from_checkpoint === 1,
          max_runtime_sec: job.max_runtime_sec,
          cache_hf_to_drive: this.env.CACHE_HF_TO_DRIVE !== "false",
          recipe_repo_raw_url: this.env.RECIPE_REPO_RAW_URL,
          gpu_profile: job.gpu_profile,
          ...(this.env.SENTRY_COLAB_DSN?.trim()
            ? { sentry_dsn: this.env.SENTRY_COLAB_DSN.trim() }
            : {}),
        },
        {
          recipeRepoRawUrl: this.env.RECIPE_REPO_RAW_URL,
          githubToken: this.env.GITHUB_TOKEN,
        }
      );

    // BRANCH A: Fast reuse of an idle/drained runtime from the persistent pool (0 create_runtime calls!)
    if (reusable) {
      const driveRes = await this.ensureJobDriveFolders(tok.accessToken, job, now);
      if (!driveRes.ok) {
        reportWorkerError(driveRes.err, {
          job_id: job.id,
          recipe: job.recipe,
          stage: "ensure_drive_folders",
        });
        this.sql.exec(
          `UPDATE jobs SET next_provision_at = ?, progress_msg = ? WHERE id = ?`,
          now + 30_000,
          `Menunggu Google Drive siap: ${String(driveRes.err).slice(0, 120)}`,
          job.id
        );
        return;
      }

      const rawJobSecret = randomHex(32);
      const jobSecretHash = await sha256Hex(rawJobSecret);
      const nextAttempt = job.provision_attempts + 1;

      const claimed = this.tx(() => {
        const rtUpd = this.sql.exec(
          `UPDATE active_runtimes
           SET state = 'busy', current_job_id = ?, last_active_at = ?,
               idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
               drain_until_at = NULL
           WHERE runtime_name = ?
             AND (state = 'idle' OR (state IN ('draining', 'busy_probe') AND COALESCE(drain_until_at, 0) <= ?))`,
          job.id,
          now,
          reusable.runtime_name,
          now
        );
        if (rtUpd.rowsWritten === 0) return false;

        const jobUpd = this.sql.exec(
          `UPDATE jobs
           SET status = 'starting', provision_started_at = ?, started_at = NULL, last_heartbeat_at = NULL,
               provision_attempts = ?, next_provision_at = NULL, runtime_name = ?,
               runtime_cleanup_state = 'active', job_secret_hash = ?,
               progress_msg = ?
           WHERE id = ? AND status = 'queued'`,
          now,
          nextAttempt,
          reusable.runtime_name,
          jobSecretHash,
          reusable.pool === "cpu"
            ? "Memakai ulang CPU yang sudah siap..."
            : "Memakai ulang GPU yang sudah siap...",
          job.id
        );
        if (jobUpd.rowsWritten === 0) {
          this.sql.exec(
            `UPDATE active_runtimes
             SET state = 'idle', current_job_id = NULL
             WHERE runtime_name = ? AND current_job_id = ?`,
            reusable.runtime_name,
            job.id
          );
          return false;
        }
        return true;
      });
      if (!claimed) return;

      let execRes = await this.colab.executeCode(
        tok.accessToken,
        reusable.runtime_name,
        makeBootstrap(rawJobSecret, driveRes.folders, driveRes.outFolderId),
        35_000
      );
      if (!execRes.ok && execRes.timedOut === true) {
        const hbCheck = this.sql
          .exec<{ last_heartbeat_at: number | null }>(`SELECT last_heartbeat_at FROM jobs WHERE id = ?`, job.id)
          .one();
        if (hbCheck?.last_heartbeat_at) {
          execRes = { ok: true, output: "BOOTSTRAP_OK (heartbeat_received)" };
        } else {
          appendJobLog(
            this.sql,
            job.id,
            "warn",
            `Bootstrap timeout pada reuse ${reusable.runtime_name}; mencoba ulang 1x...`,
            now
          );
          execRes = await this.colab.executeCode(
            tok.accessToken,
            reusable.runtime_name,
            makeBootstrap(rawJobSecret, driveRes.folders, driveRes.outFolderId),
            35_000
          );
        }
      }

      if (!execRes.ok && execRes.notFound) {
        // Preempted while idle: drop stale runtime row and re-queue job for fresh VM creation.
        // If the lost runtime was locked and the user did not explicitly permit downgrade,
        // pin _explicit_gpu_profile so Branch B honors the profile instead of silently stepping down.
        const requeueParams =
          reusable.locked === 1 && !isValidFallbackPolicy(parsedParams._fallback_policy)
            ? JSON.stringify({ ...parsedParams, _explicit_gpu_profile: true })
            : job.params_json;
        this.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = ?`, reusable.runtime_name);
        closeRuntimeSession(this.sql, reusable.runtime_name, "preempted_on_reuse", now);
        this.sql.exec(
          `UPDATE jobs
           SET status = 'queued', runtime_name = NULL, runtime_cleanup_state = 'none',
               job_secret_hash = NULL, next_provision_at = ?,
               params_json = ?,
               progress_msg = ?
           WHERE id = ? AND status = 'starting'`,
          now + 1000,
          requeueParams,
          reusable.pool === "cpu"
            ? "CPU lama terputus, menyiapkan yang baru..."
            : "GPU lama terputus, menyiapkan yang baru...",
          job.id
        );
        appendJobLog(
          this.sql,
          job.id,
          "warn",
          `Runtime reuse ${reusable.runtime_name} not_found (preempted); antri ulang`,
          now
        );
        if (reusable.locked === 1 && reusable.pool === "cpu") {
          await this.notifyLockedCpuDisconnected(reusable.gpu_profile, reusable.acquired_at, now);
        }
        return;
      }

      const bootstrapSucceeded = execRes.ok && execRes.output.includes("BOOTSTRAP_OK");
      if (!bootstrapSucceeded) {
        const detail = execRes.ok
          ? `Bootstrap Python error: ${execRes.output.slice(0, 450)}`
          : `Bootstrap execute_code gagal: ${execRes.error ?? "unknown"}`;
        const rel = releaseRuntimeForJob(
          this.sql,
          { id: job.id, runtime_name: reusable.runtime_name },
          "bootstrap_failed",
          now,
          detail,
          { isTimeout: execRes.timedOut === true }
        );
        const failExec = this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = ?, runtime_cleanup_state = ?, next_cleanup_at = ?,
               tg_notify_pending = 1
           WHERE id = ? AND status = 'starting'`,
          now,
          detail.slice(0, 500),
          rel.cleanupState,
          rel.nextCleanupAt,
          job.id
        );
        if (failExec.rowsWritten > 0) {
          cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index, job.id);
          appendJobLog(this.sql, job.id, "error", detail.slice(0, 1000), now);
        }
        return;
      }

      const startedUpd = this.sql.exec(
        `UPDATE jobs
         SET status = 'running', started_at = ?, progress_msg = 'Menjalankan Colab runner...', tg_notify_pending = 0
         WHERE id = ? AND status = 'starting'`,
        now,
        job.id
      );
      if (startedUpd.rowsWritten === 0) return;
      appendJobLog(
        this.sql,
        job.id,
        "info",
        `Runtime ${reusable.runtime_name} dipakai ulang (${reusable.gpu_profile}), bootstrap terkirim`,
        now
      );

      const freshRow = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
      const tgRes = await this.tg.upsertJobCard(freshRow, now);
      if (!tgRes.ok) {
        this.sql.exec(
          `UPDATE jobs SET tg_notify_pending = 1, tg_notify_attempts = 1, next_tg_notify_at = ? WHERE id = ?`,
          now + tgBackoffMs(1),
          job.id
        );
      }
      return;
    }

    // BRANCH B: Resolve Colab runtime spec & allocate new VM via create_runtime
    const specRes = await this.colab.resolveRuntimeSpec(job.gpu_profile, tok.accessToken, this.sql, now);
    if (!specRes.ok) {
      const nextProfile = getNextFallbackProfile(
        job.gpu_profile,
        job.recipe,
        fallbackPolicy,
        specRes.available_profiles,
        parsedParams
      );
      if (nextProfile) {
        const msg = `⚠️ ${formatGpuProfileLabel(job.gpu_profile)} tidak tersedia → fallback otomatis ke ${formatGpuProfileLabel(nextProfile)}...`;
        this.sql.exec(
          `UPDATE jobs
           SET gpu_profile = ?, pool = ?, request_id = ?, provision_attempts = 0,
               next_provision_at = ?, progress_msg = ?, tg_notify_pending = 1
           WHERE id = ? AND status = 'queued'`,
          nextProfile,
          profileToPool(nextProfile),
          crypto.randomUUID(),
          now,
          msg,
          job.id
        );
        appendJobLog(
          this.sql,
          job.id,
          "warn",
          `Fallback otomatis: ${job.gpu_profile} tidak tersedia -> ${nextProfile} (policy=${fallbackPolicy})`,
          now
        );
        return;
      }
      const hint = getFallbackExhaustedHint(job.recipe, parsedParams);
      const errMsg = hint ? `${specRes.message} ${hint}` : specRes.message;
      this.sql.exec(
        `UPDATE jobs SET status = 'failed', finished_at = ?, error_msg = ?, tg_notify_pending = 1 WHERE id = ?`,
        now,
        errMsg.slice(0, 600),
        job.id
      );
      appendJobLog(this.sql, job.id, "error", errMsg.slice(0, 500), now);
      cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index, job.id);
      return;
    }

    // Mark starting BEFORE create_runtime, guarded by AND status = 'queued' (prevents resurrecting a job cancelled during Drive/spec await!)
    const nextAttempt = job.provision_attempts + 1;
    const claimed = this.sql.exec(
      `UPDATE jobs
       SET status = 'starting', provision_started_at = ?, started_at = NULL, last_heartbeat_at = NULL,
           provision_attempts = ?, next_provision_at = NULL,
           progress_msg = 'Menyalakan runtime Colab...'
       WHERE id = ? AND status = 'queued'`,
      now,
      nextAttempt,
      job.id
    );
    if (claimed.rowsWritten === 0) {
      return;
    }

    const created = await this.colab.createRuntime(tok.accessToken, specRes.spec, job.request_id);
    if (!created.ok) {
      if (created.message.includes("412") || created.message.toUpperCase().includes("PRECONDITION")) {
        const unowned = await this.findUnownedColabRuntimes(tok.accessToken).catch(() => []);
        const snap = unowned.map((u) => u.name).join(", ") || "(none unowned)";
        appendJobLog(this.sql, job.id, "warn", `Snapshot list_runtimes saat 412: ${snap}`, now);
        if (unowned.length > 0 && nextAttempt === 1) {
          await this.sendUnownedCleanupPrompt(
            unowned,
            `412 pada job ${job.name}`,
            now
          );
        }
      }

      if (
        created.errorKind === "precondition" ||
        created.errorKind === "capacity" ||
        created.errorKind === "rate_limited"
      ) {
        this.colab.invalidateRuntimeSpecsCache(this.sql);
      }

      // CRITICAL RACE CHECK: re-read status before writing retry/failed state so a concurrent cancel is NEVER resurrected!
      const cur = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
      if (cur.status === "cancelling" || cur.status === "cancelled") {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = COALESCE(finished_at, ?), job_secret_hash = NULL, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          job.id
        );
        return;
      }

      const health = getGpuProfileHealth(this.sql, now);
      const cooledDown = new Set<GpuProfile>(
        (Object.entries(health) as Array<[GpuProfile, { cooldown_until: number } | undefined]>)
          .filter(([, h]) => h && h.cooldown_until > now)
          .map(([p]) => p)
      );
      const fallbackProfile =
        getNextFallbackProfile(
          job.gpu_profile,
          job.recipe,
          fallbackPolicy,
          undefined,
          parsedParams,
          cooledDown
        ) ??
        getNextFallbackProfile(
          job.gpu_profile,
          job.recipe,
          fallbackPolicy,
          undefined,
          parsedParams
        );

      const isAccountThrottle =
        created.errorKind === "precondition" || created.errorKind === "rate_limited";
      const maxRetriesOnCurrent = isAccountThrottle ? (fallbackProfile ? 2 : 4) : fallbackProfile ? 2 : 3;
      const freshRequestId =
        created.errorKind === "deadline" ? job.request_id : crypto.randomUUID();
      if (created.authExpired) {
        this.sql.exec(`UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`, now);
        this.sql.exec(`UPDATE jobs SET status = 'awaiting_auth', tg_notify_pending = 1 WHERE id = ? AND status = 'starting'`, job.id);
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat create_runtime");
      } else if (isAccountThrottle) {
        const cd =
          created.errorKind === "rate_limited"
            ? (recordProfileProvisionFailure(this.sql, job.gpu_profile, now),
              setProvisionCooldown(this.sql, now))
            : recordProfileProvisionFailure(this.sql, job.gpu_profile, now);
        if (nextAttempt < maxRetriesOnCurrent) {
          const delaySec = Math.round(cd.delayMs / 1000);
          this.sql.exec(
            `UPDATE jobs SET status = 'queued', request_id = ?, next_provision_at = ?, progress_msg = ? WHERE id = ? AND status = 'starting'`,
            freshRequestId,
            cd.until,
            `Colab 412/429 cooldown ${delaySec}d, mencoba ulang ${formatGpuProfileLabel(job.gpu_profile)}...`,
            job.id
          );
          appendJobLog(
            this.sql,
            job.id,
            "warn",
            `Per-profile/account cooldown ${delaySec}s (streak=${cd.streak}, attempt ${nextAttempt}/${maxRetriesOnCurrent}) pada ${job.gpu_profile}: ${created.message.slice(0, 300)}`,
            now
          );
        } else if (fallbackProfile) {
          const msg = `⚠️ ${formatGpuProfileLabel(job.gpu_profile)} kena 412/429 → fallback otomatis ke ${formatGpuProfileLabel(fallbackProfile)}...`;
          this.sql.exec(
            `UPDATE jobs
             SET status = 'queued', gpu_profile = ?, pool = ?, request_id = ?,
                 provision_attempts = 0, next_provision_at = ?, progress_msg = ?, tg_notify_pending = 1
             WHERE id = ? AND status = 'starting'`,
            fallbackProfile,
            profileToPool(fallbackProfile),
            crypto.randomUUID(),
            now + 1_000,
            msg,
            job.id
          );
          appendJobLog(
            this.sql,
            job.id,
            "warn",
            `Fallback otomatis setelah 412/429 pada ${job.gpu_profile} -> ${fallbackProfile} (policy=${fallbackPolicy})`,
            now
          );
        } else {
          const failErr = `Colab menolak provisioning (HTTP 412/429 account cooldown/concurrency limit) pada ${formatGpuProfileLabel(job.gpu_profile)} setelah ${nextAttempt} percobaan: ${created.message.slice(0, 350)}`;
          const failedUpd = this.sql.exec(
            `UPDATE jobs SET status = 'failed', finished_at = ?, error_msg = ?, tg_notify_pending = 1 WHERE id = ? AND status = 'starting'`,
            now,
            failErr.slice(0, 600),
            job.id
          );
          appendJobLog(
            this.sql,
            job.id,
            "error",
            `Provision gagal permanen (${job.gpu_profile}, account throttle): ${failErr.slice(0, 480)}`,
            now
          );
          if (failedUpd.rowsWritten > 0) {
            cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index, job.id);
          }
        }
      } else if (created.retryable && nextAttempt < maxRetriesOnCurrent) {
        const backoff = provisionBackoffMs(nextAttempt);
        recordProfileProvisionFailure(this.sql, job.gpu_profile, now, backoff);
        this.sql.exec(
          `UPDATE jobs SET status = 'queued', request_id = ?, next_provision_at = ?, progress_msg = ? WHERE id = ? AND status = 'starting'`,
          freshRequestId,
          now + backoff,
          `Colab sibuk (${created.message.slice(0, 100)}), mencoba ulang...`,
          job.id
        );
        appendJobLog(
          this.sql,
          job.id,
          "warn",
          `Provision attempt ${nextAttempt}/${maxRetriesOnCurrent} gagal sementara: ${created.message.slice(0, 300)}`,
          now
        );
      } else if (fallbackProfile) {
        const msg = `⚠️ ${formatGpuProfileLabel(job.gpu_profile)} sibuk → fallback otomatis ke ${formatGpuProfileLabel(fallbackProfile)}...`;
        this.sql.exec(
          `UPDATE jobs
           SET status = 'queued', gpu_profile = ?, pool = ?, request_id = ?,
               provision_attempts = 0, next_provision_at = ?, progress_msg = ?, tg_notify_pending = 1
           WHERE id = ? AND status = 'starting'`,
          fallbackProfile,
          profileToPool(fallbackProfile),
          crypto.randomUUID(),
          now + 2_000,
          msg,
          job.id
        );
        appendJobLog(
          this.sql,
          job.id,
          "warn",
          `Fallback otomatis setelah ${job.gpu_profile} sibuk (${created.message.slice(0, 160)}) -> ${fallbackProfile} (policy=${fallbackPolicy})`,
          now
        );
      } else {
        const hint = getFallbackExhaustedHint(job.recipe, parsedParams);
        const failErr = hint ? `${created.message.slice(0, 320)} ${hint}` : created.message.slice(0, 500);
        const failedUpd = this.sql.exec(
          `UPDATE jobs SET status = 'failed', finished_at = ?, error_msg = ?, tg_notify_pending = 1 WHERE id = ? AND status = 'starting'`,
          now,
          failErr.slice(0, 600),
          job.id
        );
        appendJobLog(
          this.sql,
          job.id,
          "error",
          `Provision gagal permanen (${job.gpu_profile}): ${failErr.slice(0, 480)}`,
          now
        );
        if (failedUpd.rowsWritten > 0) {
          cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index, job.id);
        }
      }
      return;
    }

    const runtimeName = created.runtimeName;
    clearProvisionCooldown(this.sql);
    recordProfileProvisionSuccess(this.sql, job.gpu_profile, now);

    // CRITICAL RACE CHECK: synchronously re-read status right after createRuntime resolves!
    const afterCreate = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
    if (afterCreate.status === "cancelling" || afterCreate.status === "cancelled") {
      this.sql.exec(
        `UPDATE jobs
         SET status = 'cancelled', finished_at = COALESCE(finished_at, ?),
             runtime_name = ?, runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?,
             job_secret_hash = NULL, tg_notify_pending = 1
         WHERE id = ?`,
        now,
        runtimeName,
        now,
        job.id
      );
      // Immediately attempt delete_runtime right here
      const delRes = await this.colab.deleteRuntime(tok.accessToken, runtimeName);
      if (delRes === "deleted") {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
      }
      return;
    }

    // Create Drive output folder ONLY after createRuntime succeeds (prevents orphaned empty folders on provision failure!)
    const driveRes = await this.ensureJobDriveFolders(tok.accessToken, job, now);
    if (!driveRes.ok) {
      reportWorkerError(driveRes.err, {
        job_id: job.id,
        recipe: job.recipe,
        stage: "ensure_drive_folders",
      });
      this.tx(() => {
        const isEphemeral = retentionMode === "ephemeral";
        registerActiveRuntime(this.sql, {
          runtime_name: runtimeName,
          gpu_profile: job.gpu_profile,
          pool: job.pool,
          state: isEphemeral ? "pending_delete" : "idle",
          current_job_id: null,
          retention_mode: retentionMode,
          locked: 0,
          nowMs: now,
        });
        if (isEphemeral) {
          this.sql.exec(
            `UPDATE active_runtimes SET next_cleanup_at = ? WHERE runtime_name = ?`,
            now,
            runtimeName
          );
        }
        this.sql.exec(
          `UPDATE jobs
           SET status = 'queued', runtime_name = NULL, runtime_cleanup_state = 'none',
               job_secret_hash = NULL, next_provision_at = ?, progress_msg = ?
           WHERE id = ? AND status = 'starting'`,
          now + 30_000,
          `Menunggu Google Drive siap: ${String(driveRes.err).slice(0, 120)}`,
          job.id
        );
      });
      return;
    }

    // Generate raw 32-byte job_secret ONLY here in memory; commit SHA-256 hash & register runtime in pool before execute_code
    const rawJobSecret = randomHex(32);
    const jobSecretHash = await sha256Hex(rawJobSecret);
    this.tx(() => {
      registerActiveRuntime(this.sql, {
        runtime_name: runtimeName,
        gpu_profile: job.gpu_profile,
        pool: job.pool,
        state: "busy",
        current_job_id: job.id,
        retention_mode: retentionMode,
        locked: 0,
        nowMs: now,
      });
      this.sql.exec(
        `UPDATE jobs
         SET runtime_name = ?, runtime_cleanup_state = 'active', job_secret_hash = ?
         WHERE id = ?`,
        runtimeName,
        jobSecretHash,
        job.id
      );
    });

    let execRes = await this.colab.executeCode(
      tok.accessToken,
      runtimeName,
      makeBootstrap(rawJobSecret, driveRes.folders, driveRes.outFolderId),
      20_000
    );
    if (!execRes.ok && execRes.timedOut === true) {
      appendJobLog(
        this.sql,
        job.id,
        "warn",
        `Bootstrap timeout pada ${runtimeName}; mencoba ulang 1x...`,
        now
      );
      execRes = await this.colab.executeCode(
        tok.accessToken,
        runtimeName,
        makeBootstrap(rawJobSecret, driveRes.folders, driveRes.outFolderId),
        20_000
      );
    }
    const bootstrapSucceeded = execRes.ok && execRes.output.includes("BOOTSTRAP_OK");
    if (!bootstrapSucceeded) {
      const detail = execRes.ok
        ? `Bootstrap Python error: ${execRes.output.slice(0, 450)}`
        : `Bootstrap execute_code gagal: ${execRes.error ?? "unknown"}`;
      const rel = releaseRuntimeForJob(
        this.sql,
        { id: job.id, runtime_name: runtimeName },
        "bootstrap_failed",
        now,
        detail,
        { isTimeout: execRes.timedOut === true }
      );
      const failExec = this.sql.exec(
        `UPDATE jobs
         SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
             error_msg = ?, runtime_cleanup_state = ?, next_cleanup_at = ?,
             tg_notify_pending = 1
         WHERE id = ? AND status = 'starting'`,
        now,
        detail.slice(0, 500),
        rel.cleanupState,
        rel.nextCleanupAt,
        job.id
      );
      if (failExec.rowsWritten > 0) {
        cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index, job.id);
        appendJobLog(this.sql, job.id, "error", detail.slice(0, 1000), now);
      }
      return;
    }

    // Guard against concurrent cancel during 20s execute_code await!
    const startedUpd = this.sql.exec(
      `UPDATE jobs
       SET status = 'running', started_at = ?, progress_msg = 'Menjalankan Colab runner...', tg_notify_pending = 0
       WHERE id = ? AND status = 'starting'`,
      now,
      job.id
    );
    if (startedUpd.rowsWritten === 0) {
      return;
    }
    appendJobLog(this.sql, job.id, "info", `Runtime ${runtimeName} aktif, bootstrap terkirim`, now);

    // Upsert live Telegram card directly (avoids queued->starting flicker)
    const freshRow = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
    const tgRes = await this.tg.upsertJobCard(freshRow, now);
    if (!tgRes.ok) {
      this.sql.exec(
        `UPDATE jobs SET tg_notify_pending = 1, tg_notify_attempts = 1, next_tg_notify_at = ? WHERE id = ?`,
        now + tgBackoffMs(1),
        job.id
      );
    }
  }

  private async alarmStepTelegramAndReminders(now: number): Promise<void> {
    await runTelegramAndRemindersStep(
      {
        env: this.env,
        sql: this.sql,
        drive: this.drive,
        tg: this.tg,
        fetchImpl: this.fetchImpl,
        baseUrl: this.getBaseUrl(),
      },
      now
    );
  }
}
