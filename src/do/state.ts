import type {
  JobRow,
  PreemptRecoveryMode,
  ResultFileMeta,
  RuntimeTelemetry,
  SqlStorageLike,
  TgActionRow,
  TgActionType,
  TxRunner,
} from "../types";
import { formatGpuProfileLabel, isTerminalStatus, profileToPool } from "../types";
import { randomBase62 } from "../utils/crypto";
import { computeStageNeedsHfToken, type StageSubmitInput } from "../recipes/validator";
import { cascadeBlockedByFailure, unblockDownstreamStages } from "./pipeline";
import {
  clearCpuLockRequest,
  clearGpuLockRequest,
  getActiveRuntimeByName,
  isLockableGpuProfile,
  releaseRuntimeForJob,
  requestGpuLockState,
} from "./runtime_pool";
import { appendJobLog, truncateHeadTail } from "./schema";
import { isGoogleAuthValid } from "./scheduler";
import { extractJobFallbackPolicy, getComputePrefs } from "./compute_prefs";

export { cascadeBlockedByFailure };
export type { StageSubmitInput };

export const MAX_PREEMPT_RECOVERIES = 3;

export interface SubmissionInput extends Partial<StageSubmitInput> {
  name: string;
  depends_on_job_id?: string | null;
  stages?: StageSubmitInput[];
  default_max_runtime_minutes?: number;
}

export function validateDependsOnJobId(
  sql: SqlStorageLike,
  dependsOnJobId: string
): { ok: true; parent: JobRow } | { ok: false; error: string } {
  const trimmed = dependsOnJobId.trim();
  if (!trimmed) {
    return { ok: false, error: "depends_on_job_id harus berupa string job_id yang valid." };
  }
  const parent = sql
    .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, trimmed)
    .toArray()[0];
  if (!parent) {
    return { ok: false, error: `Parent job '${trimmed}' tidak ditemukan.` };
  }
  if (
    parent.status === "failed" ||
    parent.status === "cancelled" ||
    parent.status === "timed_out" ||
    parent.status === "cancelling" ||
    parent.status === "blocked_by_failure"
  ) {
    return {
      ok: false,
      error: `Parent job '${trimmed}' berstatus '${parent.status}' — tidak dapat dijadikan dependency.`,
    };
  }
  return { ok: true, parent };
}

export interface SubmissionResult {
  pipeline_id: string | null;
  jobs: JobRow[];
  auth_warning: boolean;
}

function slugify(name: string): string {
  const ascii = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 32);
  return ascii || "job";
}

function formatDatePrefix(nowMs: number): string {
  return new Date(nowMs).toISOString().slice(0, 10);
}

function clampMaxRuntimeSec(minutes: number | undefined, fallbackMinutes: number): number {
  const raw = typeof minutes === "number" && Number.isFinite(minutes) ? minutes : fallbackMinutes;
  const clampedMin = Math.max(5, Math.min(360, Math.round(raw)));
  return clampedMin * 60;
}

export function enqueueSubmission(
  sql: SqlStorageLike,
  tx: TxRunner,
  input: SubmissionInput,
  nowMs = Date.now()
): SubmissionResult {
  const defaultMin = input.default_max_runtime_minutes ?? 90;
  const stages: StageSubmitInput[] =
    input.stages && input.stages.length > 0
      ? input.stages
      : [
          {
            name: input.name,
            recipe: input.recipe!,
            gpu_profile: input.gpu_profile!,
            params: input.params,
            custom_code: input.custom_code,
            needs_hf_token: input.needs_hf_token,
            needs_shamela_creds: input.needs_shamela_creds,
            drive_input: input.drive_input,
            drive_inputs: input.drive_inputs,
            output_subpath: input.output_subpath,
            max_runtime_minutes: input.max_runtime_minutes,
          },
        ];

  return tx(() => {
    const authValid = isGoogleAuthValid(sql);
    const isPipeline = stages.length > 1;
    const pipelineId = isPipeline ? `pipe_${randomBase62(10)}` : null;

    if (pipelineId) {
      sql.exec(
        `INSERT INTO pipelines (id, name, total_stages, created_at) VALUES (?, ?, ?, ?)`,
        pipelineId,
        input.name,
        stages.length,
        nowMs
      );
    }

    const inserted: JobRow[] = [];
    let prevJobId: string | null = input.depends_on_job_id?.trim() || null;
    const datePrefix = formatDatePrefix(nowMs);

    for (let i = 0; i < stages.length; i++) {
      const s = stages[i]!;
      const shortId = randomBase62(8);
      const jobId = `job_${shortId}`;
      const requestId = crypto.randomUUID();
      const pool = profileToPool(s.gpu_profile);
      const mergedParams: Record<string, unknown> = { ...(s.params ?? {}) };
      if (s.recipe === "custom_script" && typeof s.custom_code === "string") {
        mergedParams.custom_code = s.custom_code;
      }
      const needsHf = computeStageNeedsHfToken({
        recipe: s.recipe,
        needs_hf_token: s.needs_hf_token === true,
        params: mergedParams,
      })
        ? 1
        : 0;
      const needsShamela =
        s.needs_shamela_creds === true ||
        (s.recipe === "shamela_bulk_export" &&
          (mergedParams.source === undefined ||
            mergedParams.source === "shamela_mcp" ||
            mergedParams.source === "turath_mcp"))
          ? 1
          : 0;

      const driveInput =
        s.drive_input !== undefined
          ? s.drive_input
          : i > 0
            ? "$PREV_OUTPUT"
            : null;
      const driveInputsJson =
        s.drive_inputs && s.drive_inputs.length > 0 ? JSON.stringify(s.drive_inputs) : null;

      const outputFolder = s.output_subpath
        ? `Colab-Hub/outputs/${s.output_subpath.replace(/^\/+|\/+$/g, "")}`
        : `Colab-Hub/outputs/${datePrefix}_${slugify(s.name)}_${shortId}`;

      const status = i === 0 && !authValid ? "awaiting_auth" : "queued";
      const progressMsg =
        status === "awaiting_auth"
          ? "Menunggu koneksi / re-auth Google OAuth"
          : i > 0
            ? `Menunggu tahap ${i} selesai`
            : prevJobId
              ? `Menunggu job parent (${prevJobId}) selesai`
              : "Dalam antrian";

      sql.exec(
        `INSERT INTO jobs (
          id, pipeline_id, stage_index, depends_on_job_id, name, recipe, gpu_profile, pool,
          request_id, provision_attempts, runtime_cleanup_state, status, progress_msg,
          params_json, needs_hf_token, needs_shamela_creds, resume_from_checkpoint,
          drive_input, drive_inputs_json, drive_output_folder, job_secret_hash, max_runtime_sec,
          tg_notify_pending, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'none', ?, ?, ?, ?, ?, 0, ?, ?, ?, NULL, ?, 1, ?)`,
        jobId,
        pipelineId,
        i,
        prevJobId,
        s.name,
        s.recipe,
        s.gpu_profile,
        pool,
        requestId,
        status,
        progressMsg,
        JSON.stringify(mergedParams),
        needsHf,
        needsShamela,
        driveInput,
        driveInputsJson,
        outputFolder,
        clampMaxRuntimeSec(s.max_runtime_minutes, defaultMin),
        nowMs + i
      );

      appendJobLog(sql, jobId, "info", `Job dibuat (${s.recipe} @ ${s.gpu_profile})`, nowMs);
      inserted.push(sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one());
      prevJobId = jobId;
    }

    return {
      pipeline_id: pipelineId,
      jobs: inserted,
      auth_warning: !authValid,
    };
  });
}

export interface CancelResult {
  ok: boolean;
  error?: string;
  already_terminal?: boolean;
  job?: JobRow;
}

export function cancelJobState(
  sql: SqlStorageLike,
  tx: TxRunner,
  jobId: string,
  nowMs = Date.now(),
  opts?: { forceDeleteRuntime?: boolean }
): CancelResult {
  return tx(() => {
    const rows = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray();
    const job = rows[0];
    if (!job) return { ok: false, error: `Job ${jobId} tidak ditemukan.` };

    if (isTerminalStatus(job.status)) {
      return { ok: true, already_terminal: true, job };
    }

    if (
      job.status === "queued" ||
      job.status === "awaiting_auth" ||
      job.status === "blocked_by_failure"
    ) {
      sql.exec(
        `UPDATE jobs
         SET status = 'cancelled',
             finished_at = ?,
             job_secret_hash = NULL,
             progress_msg = 'Dibatalkan oleh pengguna',
             tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE 0 END
         WHERE id = ?`,
        nowMs,
        jobId
      );
    } else if (
      job.status === "running" ||
      (job.status === "starting" && job.runtime_name !== null)
    ) {
      const rel = releaseRuntimeForJob(
        sql,
        job,
        opts?.forceDeleteRuntime ? "stop_all" : "cancelled",
        nowMs
      );
      const msg =
        rel.cleanupState === "released_to_pool"
          ? job.pool === "cpu"
            ? "Dibatalkan — CPU tetap menyala (siap pakai)"
            : "Dibatalkan — GPU tetap menyala (siap pakai)"
          : "Dibatalkan — mematikan runtime Colab...";
      sql.exec(
        `UPDATE jobs
         SET status = 'cancelled',
             finished_at = ?,
             job_secret_hash = NULL,
             runtime_cleanup_state = ?,
             next_cleanup_at = ?,
             progress_msg = ?,
             tg_notify_pending = 1
         WHERE id = ?`,
        nowMs,
        rel.cleanupState,
        rel.nextCleanupAt,
        msg,
        jobId
      );
    } else if (job.status === "starting" && job.runtime_name === null) {
      sql.exec(
        `UPDATE jobs
         SET status = 'cancelling',
             job_secret_hash = NULL,
             progress_msg = 'Membatalkan proses pembuatan runtime...',
             tg_notify_pending = 1
         WHERE id = ?`,
        jobId
      );
    }
    // If already 'cancelling', leave as 'cancelling' (idempotent)

    cascadeBlockedByFailure(sql, job.pipeline_id, job.stage_index, jobId);
    appendJobLog(sql, jobId, "warn", "Pembatalan diminta oleh pengguna", nowMs);
    const updated = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    return { ok: true, job: updated };
  });
}

export function stopAllJobsState(
  sql: SqlStorageLike,
  tx: TxRunner,
  nowMs = Date.now()
): {
  cancelled_count: number;
  blocked_downstream_count: number;
  released_runtimes_count: number;
} {
  return tx(() => {
    clearGpuLockRequest(sql);
    clearCpuLockRequest(sql);

    // Process in ascending stage_index order so cancelling root/active stage blocks never-started downstream stages cleanly
    const targets = sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE status IN ('starting', 'running', 'queued', 'awaiting_auth')
         ORDER BY stage_index ASC, created_at ASC`
      )
      .toArray();

    let cancelled = 0;
    let blockedDownstream = 0;

    for (const row of targets) {
      // Re-read current status in case an earlier stage in the same pipeline already blocked this downstream stage
      const current = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, row.id).one();
      if (
        current.status === "blocked_by_failure" ||
        isTerminalStatus(current.status) ||
        current.status === "cancelling"
      ) {
        continue;
      }

      if (current.status === "queued" || current.status === "awaiting_auth") {
        sql.exec(
          `UPDATE jobs
           SET status = 'cancelled',
               finished_at = ?,
               job_secret_hash = NULL,
               progress_msg = 'Dihentikan via STOP ALL GPUs',
               tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE 0 END
           WHERE id = ?`,
          nowMs,
          current.id
        );
      } else if (
        current.status === "running" ||
        (current.status === "starting" && current.runtime_name !== null)
      ) {
        const rel = releaseRuntimeForJob(sql, current, "stop_all", nowMs);
        sql.exec(
          `UPDATE jobs
           SET status = 'cancelled',
               finished_at = ?,
               job_secret_hash = NULL,
               runtime_cleanup_state = ?,
               next_cleanup_at = ?,
               progress_msg = 'Dihentikan via STOP ALL GPUs — mematikan runtime...',
               tg_notify_pending = 1
           WHERE id = ?`,
          nowMs,
          rel.cleanupState,
          rel.nextCleanupAt,
          current.id
        );
      } else if (current.status === "starting" && current.runtime_name === null) {
        sql.exec(
          `UPDATE jobs
           SET status = 'cancelling',
               job_secret_hash = NULL,
               progress_msg = 'Dihentikan via STOP ALL GPUs — membatalkan provision...',
               tg_notify_pending = 1
           WHERE id = ?`,
          current.id
        );
      }

      cancelled++;
      appendJobLog(sql, current.id, "warn", "Dihentikan via STOP ALL GPUs", nowMs);
      blockedDownstream += cascadeBlockedByFailure(sql, current.pipeline_id, current.stage_index, current.id);
    }

    // Also mark ALL remaining pooled active/idle/locked/draining/busy_probe runtimes for immediate teardown
    const markAll = sql.exec(
      `UPDATE active_runtimes
       SET state = 'pending_delete', locked = 0, current_job_id = NULL,
           next_cleanup_at = ?, drain_until_at = NULL,
           checkin_prompted_at = NULL, checkin_deadline_at = NULL
       WHERE state IN ('idle', 'busy', 'busy_probe', 'draining')`,
      nowMs
    );
    sql.exec(
      `UPDATE runtime_sessions
       SET release_reason = COALESCE(release_reason, 'stop_all')
       WHERE released_at IS NULL`
    );

    return {
      cancelled_count: cancelled,
      blocked_downstream_count: blockedDownstream,
      released_runtimes_count: markAll.rowsWritten,
    };
  });
}

export interface ResumeResult {
  ok: boolean;
  code?:
    | "not_found"
    | "invalid_status"
    | "cleanup_in_progress"
    | "parent_not_completed";
  error?: string;
  job?: JobRow;
  unblocked_stages?: number;
}

export function resumeJobState(
  sql: SqlStorageLike,
  tx: TxRunner,
  jobId: string,
  nowMs = Date.now()
): ResumeResult {
  return tx(() => {
    const rows = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray();
    const job = rows[0];
    if (!job) {
      return { ok: false, code: "not_found", error: `Job ${jobId} tidak ditemukan.` };
    }
    if (job.depends_on_job_id) {
      const parent = sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.depends_on_job_id)
        .toArray()[0];
      if (!parent || parent.status !== "completed") {
        return {
          ok: false,
          code: "parent_not_completed",
          error: `Tahap sebelumnya (${job.depends_on_job_id}) belum selesai (status: ${parent?.status ?? "hilang"}). Resume tahap sebelumnya terlebih dahulu.`,
        };
      }
    }
    if (!["failed", "timed_out", "cancelled"].includes(job.status)) {
      return {
        ok: false,
        code: "invalid_status",
        error: `Job ${jobId} berstatus '${job.status}' — hanya job failed/timed_out/cancelled yang bisa di-resume.`,
      };
    }
    if (!["none", "deleted", "released_to_pool"].includes(job.runtime_cleanup_state)) {
      return {
        ok: false,
        code: "cleanup_in_progress",
        error: `Runtime lama untuk ${jobId} masih dalam proses teardown (${job.runtime_cleanup_state}). Tunggu beberapa detik lalu coba lagi.`,
      };
    }

    const authValid = isGoogleAuthValid(sql);
    const nextStatus = authValid ? "queued" : "awaiting_auth";
    const freshReqId = crypto.randomUUID();

    sql.exec(
      `UPDATE jobs
       SET status = ?,
           request_id = ?,
           job_secret_hash = NULL,
           resume_from_checkpoint = 1,
           provision_attempts = 0,
           provision_started_at = NULL,
           next_provision_at = NULL,
           runtime_name = NULL,
           runtime_cleanup_state = 'none',
           cleanup_attempts = 0,
           next_cleanup_at = NULL,
           error_msg = NULL,
           progress_msg = ?,
           finished_at = NULL,
           started_at = NULL,
           last_heartbeat_at = NULL,
           tg_notify_pending = 1,
           tg_notify_attempts = 0,
           next_tg_notify_at = NULL,
           tg_photo_pending = 0
       WHERE id = ?`,
      nextStatus,
      freshReqId,
      nextStatus === "awaiting_auth"
        ? "Resume tertunda — menunggu re-auth Google OAuth"
        : "Melanjutkan dari checkpoint...",
      jobId
    );

    const unblocked = unblockDownstreamStages(sql, job.pipeline_id, job.stage_index, jobId);

    appendJobLog(sql, jobId, "info", "Job di-resume dari checkpoint Drive", nowMs);
    const updated = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    return { ok: true, job: updated, unblocked_stages: unblocked };
  });
}

export interface ColabWebhookPayload {
  event: "started" | "progress" | "heartbeat" | "checkpoint_yield" | "completed" | "failed";
  status?: string;
  progress_pct?: number;
  message?: string;
  level?: "info" | "warn" | "error";
  error?: string;
  failure_kind?: "user_script_error" | "infra_error";
  exit_code?: number | null;
  retryable?: boolean;
  auto_resume?: boolean;
  summary_file_id?: string | null;
  preview_chart_file_id?: string | null;
  result_files?: ResultFileMeta[];
  drive_output_folder_id?: string;
  drive_output_url?: string;
  telemetry?: RuntimeTelemetry;
  phase?: string;
  cache_sync?: {
    bundle?: string;
    stage?: string;
    bytes_downloaded?: number;
    total_bytes?: number | null;
    throughput_mbps?: number;
  };
}

function finiteNumOrNull(v: unknown, roundInt = false): number | null {
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0) return null;
  return roundInt ? Math.round(v) : Math.round(v * 100) / 100;
}

export function resolveEffectivePreemptRecovery(
  sql: SqlStorageLike,
  job: Pick<JobRow, "params_json" | "runtime_name">
): PreemptRecoveryMode {
  let params: Record<string, unknown> = {};
  try {
    params = JSON.parse(job.params_json) as Record<string, unknown>;
  } catch {
    params = {};
  }
  if (params._preempt_recovery === "none") return "none";
  if (params._preempt_recovery === "rehunt_strict") return "rehunt_strict";

  const rt = job.runtime_name ? getActiveRuntimeByName(sql, job.runtime_name) : null;
  if (rt && rt.locked === 1 && rt.pool === "gpu") {
    const prefs = getComputePrefs(sql);
    const policy = extractJobFallbackPolicy(job.params_json, prefs.fallback_policy);
    if (policy === "strict") {
      return "rehunt_strict";
    }
  }
  return "none";
}

export interface PreemptRecoveryResult {
  recovered: boolean;
  attempt?: number;
  max_attempts: number;
  limit_reached?: boolean;
  hunt_activated?: boolean;
}

export function handlePreemptedRunningJob(
  sql: SqlStorageLike,
  tx: TxRunner,
  job: JobRow,
  nowMs = Date.now()
): PreemptRecoveryResult {
  return tx(() => {
    const mode = resolveEffectivePreemptRecovery(sql, job);
    let params: Record<string, unknown> = {};
    try {
      params = JSON.parse(job.params_json) as Record<string, unknown>;
    } catch {
      params = {};
    }
    const prevCount =
      typeof params._preempt_recovery_count === "number" &&
      Number.isFinite(params._preempt_recovery_count) &&
      params._preempt_recovery_count >= 0
        ? Math.floor(params._preempt_recovery_count)
        : 0;

    if (mode === "rehunt_strict" && prevCount < MAX_PREEMPT_RECOVERIES) {
      const nextCount = prevCount + 1;
      params._preempt_recovery_count = nextCount;
      releaseRuntimeForJob(sql, job, "preempted", nowMs);

      const authValid = isGoogleAuthValid(sql);
      const nextStatus = authValid ? "queued" : "awaiting_auth";
      const freshReqId = crypto.randomUUID();
      const gpuLabel = formatGpuProfileLabel(job.gpu_profile);
      const progressMsg =
        nextStatus === "awaiting_auth"
          ? `Runtime preempted — menunggu re-auth untuk Auto-Rehunt ${gpuLabel} (#${nextCount}/${MAX_PREEMPT_RECOVERIES})`
          : `Runtime preempted — Auto-Rehunt ${gpuLabel} (#${nextCount}/${MAX_PREEMPT_RECOVERIES}) & resume dari checkpoint...`;

      const upd = sql.exec(
        `UPDATE jobs
         SET status = ?,
             request_id = ?,
             job_secret_hash = NULL,
             resume_from_checkpoint = 1,
             params_json = ?,
             provision_attempts = 0,
             provision_started_at = NULL,
             next_provision_at = ?,
             runtime_name = NULL,
             runtime_cleanup_state = 'none',
             cleanup_attempts = 0,
             next_cleanup_at = NULL,
             error_msg = NULL,
             progress_msg = ?,
             finished_at = NULL,
             started_at = NULL,
             last_heartbeat_at = NULL,
             phase = NULL,
             cache_sync_stage = NULL,
             cache_sync_bytes = NULL,
             cache_sync_total_bytes = NULL,
             cache_sync_throughput_mbps = NULL,
             cache_sync_last_progress_at = NULL,
             tg_notify_pending = 1,
             tg_notify_attempts = 0,
             next_tg_notify_at = NULL
         WHERE id = ? AND status = 'running'`,
        nextStatus,
        freshReqId,
        JSON.stringify(params),
        nextStatus === "queued" ? nowMs + 5000 : null,
        progressMsg,
        job.id
      );

      if (upd.rowsWritten === 0) {
        return { recovered: false, max_attempts: MAX_PREEMPT_RECOVERIES };
      }

      let huntActivated = false;
      if (isLockableGpuProfile(job.gpu_profile)) {
        // Strict single-profile Auto-Hunter (60m), never downgrading to T4/CPU
        const lockOutcome = requestGpuLockState(sql, (fn) => fn(), job.gpu_profile, nowMs, {
          any_gpu: false,
          hunt_minutes: 60,
        });
        huntActivated = lockOutcome.kind === "acquiring" || lockOutcome.kind === "locked_existing";
      }

      appendJobLog(
        sql,
        job.id,
        "warn",
        `Runtime ${job.runtime_name ?? "(unknown)"} preempted — auto-recovery #${nextCount}/${MAX_PREEMPT_RECOVERIES}: re-queue dengan resume_from_checkpoint=1 & Auto-Hunter ${gpuLabel} (strict, 60m)`,
        nowMs
      );
      return {
        recovered: true,
        attempt: nextCount,
        max_attempts: MAX_PREEMPT_RECOVERIES,
        hunt_activated: huntActivated,
      };
    }

    const limitReached = mode === "rehunt_strict" && prevCount >= MAX_PREEMPT_RECOVERIES;
    const errMsg = limitReached
      ? `Colab runtime preempted / terputus (batas auto-recovery ${MAX_PREEMPT_RECOVERIES}/${MAX_PREEMPT_RECOVERIES} tercapai)`
      : "Colab runtime preempted / terputus";
    const rel = releaseRuntimeForJob(sql, job, "preempted", nowMs);
    const upd = sql.exec(
      `UPDATE jobs
       SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
           error_msg = ?,
           runtime_cleanup_state = ?, next_cleanup_at = ?, tg_notify_pending = 1
       WHERE id = ? AND status = 'running'`,
      nowMs,
      errMsg,
      rel.cleanupState,
      rel.nextCleanupAt,
      job.id
    );
    if (upd.rowsWritten > 0) {
      cascadeBlockedByFailure(sql, job.pipeline_id, job.stage_index, job.id);
      appendJobLog(sql, job.id, "error", errMsg, nowMs);
    }
    return {
      recovered: false,
      limit_reached: limitReached,
      max_attempts: MAX_PREEMPT_RECOVERIES,
    };
  });
}

function isUserScriptFailurePayload(payload: ColabWebhookPayload, errText: string): boolean {
  if (payload.failure_kind === "user_script_error") return true;
  if (typeof payload.exit_code === "number" && payload.exit_code !== 0) return true;
  if (payload.retryable === false) return true;
  return /\b(?:custom_script\s+exit|CalledProcessError\s*\(exit)\s+-?[1-9]\d*/i.test(errText);
}

export function applyColabWebhook(
  sql: SqlStorageLike,
  tx: TxRunner,
  jobId: string,
  payload: ColabWebhookPayload,
  nowMs = Date.now()
): { accepted: boolean; reason?: string } {
  return tx(() => {
    const rows = sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray();
    const job = rows[0];
    if (!job) return { accepted: false, reason: "not_found" };
    if (job.status !== "running" && job.status !== "starting") {
      return { accepted: false, reason: `invalid_state:${job.status}` };
    }

    if (payload.event === "started" || payload.event === "heartbeat" || payload.event === "progress") {
      const pct =
        typeof payload.progress_pct === "number"
          ? Math.max(0, Math.min(100, Math.round(payload.progress_pct)))
          : job.progress_pct;
      const msg = payload.message ? payload.message.slice(0, 500) : job.progress_msg;
      const shouldUpdateTg =
        payload.event === "started" ||
        (payload.event === "progress" &&
          (job.last_tg_edit_at === null || nowMs - job.last_tg_edit_at >= 5000));

      const isCacheSync = payload.phase === "cache_sync" || Boolean(payload.cache_sync);
      const shouldClearCacheSync =
        !isCacheSync &&
        (payload.event === "progress" ||
          payload.event === "started" ||
          (typeof payload.phase === "string" && payload.phase !== "cache_sync"));

      if (isCacheSync) {
        const bytes = finiteNumOrNull(payload.cache_sync?.bytes_downloaded, true);
        const total = finiteNumOrNull(payload.cache_sync?.total_bytes, true);
        const mbps = finiteNumOrNull(payload.cache_sync?.throughput_mbps, false);
        const stage =
          typeof payload.cache_sync?.stage === "string"
            ? payload.cache_sync.stage.trim().toLowerCase()
            : null;
        const entering = job.phase !== "cache_sync";
        const bytesAdvanced =
          bytes !== null &&
          (job.cache_sync_bytes === null ||
            job.cache_sync_bytes === undefined ||
            bytes > job.cache_sync_bytes);
        const nonDownloadStage =
          stage === "extracting" ||
          stage === "verifying" ||
          stage === "compressing" ||
          stage === "hashing" ||
          stage === "finalizing";
        const activeFlow = (mbps !== null && mbps > 0) || nonDownloadStage;
        const nextLastProgressAt =
          entering || bytesAdvanced || activeFlow
            ? nowMs
            : (job.cache_sync_last_progress_at ?? nowMs);

        sql.exec(
          `UPDATE jobs
           SET status = 'running',
               started_at = COALESCE(started_at, ?),
               last_heartbeat_at = ?,
               progress_pct = ?,
               progress_msg = ?,
               phase = 'cache_sync',
               cache_sync_stage = COALESCE(?, cache_sync_stage),
               cache_sync_bytes = COALESCE(?, cache_sync_bytes),
               cache_sync_total_bytes = COALESCE(?, cache_sync_total_bytes),
               cache_sync_throughput_mbps = COALESCE(?, cache_sync_throughput_mbps),
               cache_sync_last_progress_at = ?,
               tg_notify_pending = CASE WHEN ? = 1 THEN 1 ELSE tg_notify_pending END
           WHERE id = ?`,
          nowMs,
          nowMs,
          pct,
          msg,
          stage,
          bytes,
          total,
          mbps,
          nextLastProgressAt,
          shouldUpdateTg ? 1 : 0,
          jobId
        );
      } else if (shouldClearCacheSync) {
        sql.exec(
          `UPDATE jobs
           SET status = 'running',
               started_at = COALESCE(started_at, ?),
               last_heartbeat_at = ?,
               progress_pct = ?,
               progress_msg = ?,
               phase = NULL,
               cache_sync_stage = NULL,
               cache_sync_bytes = NULL,
               cache_sync_total_bytes = NULL,
               cache_sync_throughput_mbps = NULL,
               cache_sync_last_progress_at = NULL,
               tg_notify_pending = CASE WHEN ? = 1 THEN 1 ELSE tg_notify_pending END
           WHERE id = ?`,
          nowMs,
          nowMs,
          pct,
          msg,
          shouldUpdateTg ? 1 : 0,
          jobId
        );
      } else {
        sql.exec(
          `UPDATE jobs
           SET status = 'running',
               started_at = COALESCE(started_at, ?),
               last_heartbeat_at = ?,
               progress_pct = ?,
               progress_msg = ?,
               tg_notify_pending = CASE WHEN ? = 1 THEN 1 ELSE tg_notify_pending END
           WHERE id = ?`,
          nowMs,
          nowMs,
          pct,
          msg,
          shouldUpdateTg ? 1 : 0,
          jobId
        );
      }

      if (job.runtime_name) {
        const tel =
          payload.telemetry && typeof payload.telemetry === "object"
            ? payload.telemetry
            : null;
        if (tel) {
          const vramUsed = finiteNumOrNull(tel.vram_used_mb, true);
          const vramTotal = finiteNumOrNull(tel.vram_total_mb, true);
          const ramUsed = finiteNumOrNull(tel.ram_used_gb, false);
          const ramTotal = finiteNumOrNull(tel.ram_total_gb, false);
          const tmpFree = finiteNumOrNull(tel.tmp_free_gb, false);
          sql.exec(
            `UPDATE active_runtimes
             SET last_active_at = ?,
                 vram_used_mb = COALESCE(?, vram_used_mb),
                 vram_total_mb = COALESCE(?, vram_total_mb),
                 ram_used_gb = COALESCE(?, ram_used_gb),
                 ram_total_gb = COALESCE(?, ram_total_gb),
                 tmp_free_gb = COALESCE(?, tmp_free_gb),
                 last_telemetry_at = ?
             WHERE runtime_name = ? AND current_job_id = ?`,
            nowMs,
            vramUsed,
            vramTotal,
            ramUsed,
            ramTotal,
            tmpFree,
            nowMs,
            job.runtime_name,
            jobId
          );
        } else {
          sql.exec(
            `UPDATE active_runtimes
             SET last_active_at = ?
             WHERE runtime_name = ? AND current_job_id = ?`,
            nowMs,
            job.runtime_name,
            jobId
          );
        }
      }

      if (payload.message) {
        appendJobLog(sql, jobId, payload.level ?? "info", payload.message, nowMs);
      } else if (payload.event === "started") {
        appendJobLog(sql, jobId, "info", "Colab runner aktif (started heartbeat diterima)", nowMs);
      }
      return { accepted: true };
    }

    if (payload.event === "checkpoint_yield") {
      // Soft-slice auto-continuation: release runtime back to idle pool (preserving locked GPU)
      // and re-queue the same job with resume_from_checkpoint = 1.
      releaseRuntimeForJob(sql, job, "checkpoint_yield", nowMs);
      const authValid = isGoogleAuthValid(sql);
      const nextStatus = authValid ? "queued" : "awaiting_auth";
      const freshReqId = crypto.randomUUID();
      const pct =
        typeof payload.progress_pct === "number"
          ? Math.max(0, Math.min(99, Math.round(payload.progress_pct)))
          : job.progress_pct;
      const msg = (
        payload.message ??
        (nextStatus === "awaiting_auth"
          ? "Soft-slice checkpoint tersimpan — menunggu re-auth Google OAuth"
          : "Soft-slice checkpoint tersimpan — menjadwalkan lanjutan otomatis...")
      ).slice(0, 500);

      sql.exec(
        `UPDATE jobs
         SET status = ?,
             request_id = ?,
             job_secret_hash = NULL,
             resume_from_checkpoint = 1,
             provision_attempts = 0,
             provision_started_at = NULL,
             next_provision_at = ?,
             runtime_name = NULL,
             runtime_cleanup_state = 'none',
             cleanup_attempts = 0,
             next_cleanup_at = NULL,
             error_msg = NULL,
             progress_pct = ?,
             progress_msg = ?,
             finished_at = NULL,
             started_at = NULL,
             last_heartbeat_at = NULL,
             phase = NULL,
             cache_sync_stage = NULL,
             cache_sync_bytes = NULL,
             cache_sync_total_bytes = NULL,
             cache_sync_throughput_mbps = NULL,
             cache_sync_last_progress_at = NULL,
             tg_notify_pending = 1,
             tg_notify_attempts = 0,
             next_tg_notify_at = NULL
         WHERE id = ?`,
        nextStatus,
        freshReqId,
        nextStatus === "queued" ? nowMs + 2000 : null,
        pct,
        msg,
        jobId
      );
      appendJobLog(sql, jobId, "info", `Checkpoint yield: ${msg}`, nowMs);
      return { accepted: true };
    }

    if (payload.event === "completed") {
      const rel = releaseRuntimeForJob(sql, job, "completed", nowMs);
      const hasPhoto = Boolean(payload.preview_chart_file_id);
      sql.exec(
        `UPDATE jobs
         SET status = 'completed',
             progress_pct = 100,
             progress_msg = ?,
             finished_at = ?,
             last_heartbeat_at = ?,
             job_secret_hash = NULL,
             summary_file_id = COALESCE(?, summary_file_id),
             preview_chart_file_id = COALESCE(?, preview_chart_file_id),
             result_files_json = ?,
             drive_output_folder_id = COALESCE(?, drive_output_folder_id),
             drive_output_url = COALESCE(?, drive_output_url),
             runtime_cleanup_state = ?,
             next_cleanup_at = ?,
             tg_notify_pending = 1,
             tg_notify_attempts = 0,
             next_tg_notify_at = NULL,
             tg_photo_pending = CASE WHEN ? = 1 THEN 1 ELSE 0 END,
             tg_photo_attempts = 0,
             next_tg_photo_at = NULL
         WHERE id = ?`,
        payload.message?.slice(0, 500) ?? "Selesai",
        nowMs,
        nowMs,
        payload.summary_file_id ?? null,
        payload.preview_chart_file_id ?? null,
        payload.result_files ? JSON.stringify(payload.result_files) : job.result_files_json,
        payload.drive_output_folder_id ?? null,
        payload.drive_output_url ?? null,
        rel.cleanupState,
        rel.nextCleanupAt,
        hasPhoto ? 1 : 0,
        jobId
      );
      appendJobLog(sql, jobId, "info", "Job selesai (completed webhook)", nowMs);
      return { accepted: true };
    }

    // payload.event === "failed"
    const errText = truncateHeadTail(
      payload.error ?? payload.message ?? "Job gagal di Colab",
      8000,
      500
    );
    const isUserScriptError = isUserScriptFailurePayload(payload, errText);
    const rel = releaseRuntimeForJob(sql, job, "failed", nowMs, errText, {
      isUserScriptError,
    });
    sql.exec(
      `UPDATE jobs
       SET status = 'failed',
           error_msg = ?,
           progress_msg = ?,
           finished_at = ?,
           last_heartbeat_at = ?,
           job_secret_hash = NULL,
           resume_from_checkpoint = 0,
           next_provision_at = NULL,
           summary_file_id = COALESCE(?, summary_file_id),
           runtime_cleanup_state = ?,
           next_cleanup_at = ?,
           tg_notify_pending = 1,
           tg_notify_attempts = 0,
           next_tg_notify_at = NULL
       WHERE id = ?`,
      errText,
      truncateHeadTail(errText, 300, 80),
      nowMs,
      nowMs,
      payload.summary_file_id ?? null,
      rel.cleanupState,
      rel.nextCleanupAt,
      jobId
    );
    cascadeBlockedByFailure(sql, job.pipeline_id, job.stage_index, jobId);
    appendJobLog(
      sql,
      jobId,
      "error",
      isUserScriptError
        ? `[user_script_error${typeof payload.exit_code === "number" ? ` exit=${payload.exit_code}` : ""}] ${errText}`
        : errText,
      nowMs,
      { skipSentry: true }
    );
    return { accepted: true };
  });
}

export function createTgAction(
  sql: SqlStorageLike,
  opts: {
    token?: string;
    action_type: TgActionType;
    payload: Record<string, unknown>;
    one_time: boolean;
    ttl_ms: number;
    nowMs?: number;
  }
): string {
  const now = opts.nowMs ?? Date.now();
  const token = opts.token ?? randomBase62(10);
  sql.exec(
    `INSERT OR REPLACE INTO tg_actions (token, action_type, payload_json, one_time, expires_at, created_at)
     VALUES (?, ?, ?, ?, ?, ?)`,
    token,
    opts.action_type,
    JSON.stringify(opts.payload),
    opts.one_time ? 1 : 0,
    now + opts.ttl_ms,
    now
  );
  return token;
}

export function readTgAction(
  sql: SqlStorageLike,
  token: string,
  nowMs = Date.now()
): TgActionRow | null {
  const rows = sql
    .exec<TgActionRow>(
      `SELECT * FROM tg_actions WHERE token = ? AND expires_at > ? LIMIT 1`,
      token,
      nowMs
    )
    .toArray();
  return rows[0] ?? null;
}

export function consumeOneTimeAction(
  sql: SqlStorageLike,
  tx: TxRunner,
  token: string,
  expectedType: TgActionType,
  nowMs = Date.now()
): TgActionRow | null {
  return tx(() => {
    const rows = sql
      .exec<TgActionRow>(
        `SELECT * FROM tg_actions
         WHERE token = ? AND action_type = ? AND one_time = 1 AND expires_at > ? LIMIT 1`,
        token,
        expectedType,
        nowMs
      )
      .toArray();
    const row = rows[0];
    if (!row) return null;
    const del = sql.exec(`DELETE FROM tg_actions WHERE token = ?`, token);
    if (del.rowsWritten === 0) return null;
    return row;
  });
}
