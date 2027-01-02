import {
  LOCKABLE_CPU_PROFILES,
  LOCKABLE_GPU_PROFILES,
  isHighVramProfile,
  profileToPool,
  type ActiveRuntimeRow,
  type ActiveRuntimeState,
  type CleanupState,
  type CpuLockRequest,
  type Env,
  type GpuLockRequest,
  type GpuProfile,
  type JobRow,
  type LockableCpuProfile,
  type LockableGpuProfile,
  type LockableRuntimeProfile,
  type PoolType,
  type RuntimeRetentionMode,
  type SqlStorageLike,
  type TxRunner,
} from "../types";
import {
  isCpuOnlyJob,
  isCudaOnlyJob,
  isHighVramOnlyJob,
  type FallbackPolicy,
} from "./compute_prefs";
import { estimateRuntimeCu } from "./cu_ledger";

export {
  LOCKABLE_CPU_PROFILES,
  LOCKABLE_GPU_PROFILES,
  type LockableCpuProfile,
  type LockableGpuProfile,
  type LockableRuntimeProfile,
};
export const GPU_LOCK_REQUEST_KEY = "gpu_lock_request";
export const CPU_LOCK_REQUEST_KEY = "cpu_lock_request";
export const IDLE_VERIFY_INTERVAL_MS = 10 * 60_000;
export const DRAIN_GRACE_MS = 5_000;

export function isLockableCpuProfile(value: unknown): value is LockableCpuProfile {
  return (
    typeof value === "string" &&
    (LOCKABLE_CPU_PROFILES as readonly string[]).includes(value)
  );
}

export function isLockableGpuProfile(value: unknown): value is LockableGpuProfile {
  return (
    typeof value === "string" &&
    (LOCKABLE_GPU_PROFILES as readonly string[]).includes(value)
  );
}

const DEFAULT_IDLE_WARN_MIN: Record<GpuProfile, number> = {
  t4: 45,
  t4_highmem: 45,
  l4: 30,
  l4_highmem: 30,
  g4: 20,
  a100: 15,
  a100_highmem: 15,
  cpu: 15,
  cpu_highram: 15,
};

const DEFAULT_IDLE_TTL_MIN: Record<GpuProfile, number> = {
  t4: 90,
  t4_highmem: 90,
  l4: 60,
  l4_highmem: 60,
  g4: 40,
  a100: 30,
  a100_highmem: 30,
  cpu: 30,
  cpu_highram: 30,
};

const DEFAULT_LOCK_CHECKIN_MIN: Record<GpuProfile, number> = {
  a100: 30,
  a100_highmem: 30,
  g4: 30,
  l4: 60,
  l4_highmem: 60,
  t4: 60,
  t4_highmem: 60,
  cpu: 60,
  cpu_highram: 60,
};

const GPU_TIER_RANK: Record<GpuProfile, number> = {
  cpu: 0,
  cpu_highram: 1,
  t4: 2,
  t4_highmem: 3,
  l4: 4,
  l4_highmem: 5,
  g4: 6,
  a100: 7,
  a100_highmem: 8,
};

function parsePositiveMinutes(raw?: string): number | null {
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : null;
}

export function getIdleWarnMs(profile: GpuProfile, env?: Partial<Env>): number {
  const customMin = parsePositiveMinutes(env?.IDLE_GPU_WARN_MINUTES);
  const mins = customMin ?? DEFAULT_IDLE_WARN_MIN[profile];
  return Math.round(mins * 60_000);
}

export function getIdleTtlMs(profile: GpuProfile, env?: Partial<Env>): number {
  const warnMs = getIdleWarnMs(profile, env);
  const customMin = parsePositiveMinutes(env?.IDLE_GPU_TTL_MINUTES);
  const rawTtlMs = Math.round((customMin ?? DEFAULT_IDLE_TTL_MIN[profile]) * 60_000);
  if (customMin !== null) {
    return rawTtlMs;
  }
  return Math.max(rawTtlMs, warnMs + 60_000);
}

export function getLockCheckinIntervalMs(profile: GpuProfile, env?: Partial<Env>): number {
  const customMin = parsePositiveMinutes(env?.LOCK_CHECKIN_INTERVAL_MINUTES);
  const mins = customMin ?? DEFAULT_LOCK_CHECKIN_MIN[profile];
  return Math.round(mins * 60_000);
}

export function getLockCheckinGraceMs(env?: Partial<Env>): number {
  const customMin = parsePositiveMinutes(env?.LOCK_CHECKIN_GRACE_MINUTES);
  return Math.round((customMin ?? 15) * 60_000);
}

// =========================================================================
// PENDING GPU LOCK REQUEST (tg_state)
// =========================================================================

export const DEFAULT_HUNT_MINUTES = 60;
export const MAX_HUNT_MINUTES = 180;
export const HUNT_BACKOFF_STEPS_MS = [45_000, 90_000, 180_000] as const;

export function huntBackoffMs(attempts: number): number {
  const idx = Math.max(0, Math.min(attempts - 1, HUNT_BACKOFF_STEPS_MS.length - 1));
  return HUNT_BACKOFF_STEPS_MS[idx]!;
}

export function clampHuntMinutes(raw?: unknown): number {
  if (raw === undefined || raw === null) return DEFAULT_HUNT_MINUTES;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0) return DEFAULT_HUNT_MINUTES;
  return Math.min(MAX_HUNT_MINUTES, Math.round(n));
}

export function getGpuLockRequest(sql: SqlStorageLike): GpuLockRequest | null {
  const row = sql
    .exec<{ value: string }>(
      `SELECT value FROM tg_state WHERE key = ? LIMIT 1`,
      GPU_LOCK_REQUEST_KEY
    )
    .toArray()[0];
  if (!row) return null;
  try {
    const parsed = JSON.parse(row.value) as Partial<GpuLockRequest>;
    if (
      isLockableGpuProfile(parsed.profile) &&
      typeof parsed.request_id === "string" &&
      typeof parsed.requested_at === "number" &&
      typeof parsed.attempts === "number" &&
      typeof parsed.next_try_at === "number"
    ) {
      return parsed as GpuLockRequest;
    }
  } catch {
    // ignore malformed json
  }
  return null;
}

export function setGpuLockRequest(
  sql: SqlStorageLike,
  req: GpuLockRequest,
  nowMs = Date.now()
): void {
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    GPU_LOCK_REQUEST_KEY,
    JSON.stringify(req),
    nowMs
  );
}

export function clearGpuLockRequest(sql: SqlStorageLike): boolean {
  const res = sql.exec(`DELETE FROM tg_state WHERE key = ?`, GPU_LOCK_REQUEST_KEY);
  return res.rowsWritten > 0;
}

export function getCpuLockRequest(sql: SqlStorageLike): CpuLockRequest | null {
  const row = sql
    .exec<{ value: string }>(
      `SELECT value FROM tg_state WHERE key = ? LIMIT 1`,
      CPU_LOCK_REQUEST_KEY
    )
    .toArray()[0];
  if (!row) return null;
  try {
    const parsed = JSON.parse(row.value) as Partial<CpuLockRequest>;
    if (
      isLockableCpuProfile(parsed.profile) &&
      typeof parsed.request_id === "string" &&
      typeof parsed.requested_at === "number" &&
      typeof parsed.attempts === "number" &&
      typeof parsed.next_try_at === "number"
    ) {
      return parsed as CpuLockRequest;
    }
  } catch {
    // ignore malformed json
  }
  return null;
}

export function setCpuLockRequest(
  sql: SqlStorageLike,
  req: CpuLockRequest,
  nowMs = Date.now()
): void {
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    CPU_LOCK_REQUEST_KEY,
    JSON.stringify(req),
    nowMs
  );
}

export function clearCpuLockRequest(sql: SqlStorageLike): boolean {
  const res = sql.exec(`DELETE FROM tg_state WHERE key = ?`, CPU_LOCK_REQUEST_KEY);
  return res.rowsWritten > 0;
}

// =========================================================================
// ACTIVE RUNTIMES & RUNTIME SESSIONS CRUD
// =========================================================================

export function listActiveRuntimes(
  sql: SqlStorageLike,
  states?: readonly ActiveRuntimeState[]
): ActiveRuntimeRow[] {
  if (!states || states.length === 0) {
    return sql
      .exec<ActiveRuntimeRow>(`SELECT * FROM active_runtimes ORDER BY acquired_at ASC`)
      .toArray();
  }
  const placeholders = states.map(() => "?").join(", ");
  return sql
    .exec<ActiveRuntimeRow>(
      `SELECT * FROM active_runtimes WHERE state IN (${placeholders}) ORDER BY acquired_at ASC`,
      ...states
    )
    .toArray();
}

export function getActiveRuntimeByName(
  sql: SqlStorageLike,
  runtimeName: string
): ActiveRuntimeRow | null {
  return (
    sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes WHERE runtime_name = ? LIMIT 1`,
        runtimeName
      )
      .toArray()[0] ?? null
  );
}

export function getLiveGpuRuntime(sql: SqlStorageLike): ActiveRuntimeRow | null {
  return (
    sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes
         WHERE pool = 'gpu' AND state IN ('idle', 'busy', 'busy_probe', 'draining')
         ORDER BY locked DESC, acquired_at ASC
         LIMIT 1`
      )
      .toArray()[0] ?? null
  );
}

export function getLiveCpuRuntime(sql: SqlStorageLike): ActiveRuntimeRow | null {
  return (
    sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes
         WHERE pool = 'cpu' AND state IN ('idle', 'busy', 'busy_probe', 'draining')
         ORDER BY locked DESC, acquired_at ASC
         LIMIT 1`
      )
      .toArray()[0] ?? null
  );
}

export function registerActiveRuntime(
  sql: SqlStorageLike,
  opts: {
    runtime_name: string;
    gpu_profile: GpuProfile;
    pool: PoolType;
    state: ActiveRuntimeState;
    current_job_id: string | null;
    retention_mode: RuntimeRetentionMode;
    locked: 0 | 1;
    nowMs: number;
  }
): void {
  sql.exec(
    `INSERT OR REPLACE INTO active_runtimes (
      runtime_name, gpu_profile, pool, state, current_job_id, retention_mode,
      locked, acquired_at, last_active_at, last_verified_at, idle_warned_at,
      checkin_prompted_at, checkin_deadline_at, drain_until_at, cleanup_attempts, next_cleanup_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, 0, NULL)`,
    opts.runtime_name,
    opts.gpu_profile,
    opts.pool,
    opts.state,
    opts.current_job_id,
    opts.retention_mode,
    opts.locked,
    opts.nowMs,
    opts.nowMs,
    opts.nowMs
  );

  sql.exec(
    `INSERT INTO runtime_sessions (
      runtime_name, gpu_profile, retention_mode, locked, acquired_at, released_at, release_reason
    ) VALUES (?, ?, ?, ?, ?, NULL, NULL)`,
    opts.runtime_name,
    opts.gpu_profile,
    opts.retention_mode,
    opts.locked,
    opts.nowMs
  );
}

export function closeRuntimeSession(
  sql: SqlStorageLike,
  runtimeName: string,
  reason: string,
  nowMs: number
): void {
  sql.exec(
    `UPDATE runtime_sessions
     SET released_at = COALESCE(released_at, ?),
         release_reason = COALESCE(release_reason, ?)
     WHERE runtime_name = ? AND released_at IS NULL`,
    nowMs,
    reason,
    runtimeName
  );
}

// =========================================================================
// REUSE & EVICTION SELECTION
// =========================================================================

function hasWaitingDownstreamGpuStage(sql: SqlStorageLike, job: JobRow): boolean {
  if (job.pipeline_id) {
    const count = sql
      .exec<{ c: number }>(
        `SELECT COUNT(*) as c FROM jobs
         WHERE pipeline_id = ?
           AND stage_index > ?
           AND pool = 'gpu'
           AND status IN ('queued', 'awaiting_auth')`,
        job.pipeline_id,
        job.stage_index
      )
      .one().c;
    if (count > 0) return true;
  }
  const crossCount = sql
    .exec<{ c: number }>(
      `SELECT COUNT(*) as c FROM jobs
       WHERE depends_on_job_id = ?
         AND pool = 'gpu'
         AND status IN ('queued', 'awaiting_auth')`,
      job.id
    )
    .one().c;
  return crossCount > 0;
}

export function isRuntimeCompatibleForJob(
  rt: ActiveRuntimeRow,
  job: JobRow,
  fallbackPolicy: FallbackPolicy,
  sql: SqlStorageLike
): boolean {
  let params: Record<string, unknown> = {};
  try {
    params = JSON.parse(job.params_json) as Record<string, unknown>;
  } catch {
    params = {};
  }

  if (isHighVramOnlyJob(job.recipe, params)) {
    if (!isHighVramProfile(rt.gpu_profile)) return false;
  }
  if (isCudaOnlyJob(job.recipe, params)) {
    if (rt.pool !== "gpu") return false;
  }
  if (isCpuOnlyJob(job.recipe, params)) {
    if (rt.pool !== "cpu") return false;
  }

  // Hard pool isolation: a CPU runtime (locked or unlocked) can NEVER run a GPU-pool job.
  if (rt.pool === "cpu" && job.pool === "gpu") {
    return false;
  }

  // Hard guard for only_existing_locked:
  // - GPU jobs NEVER cross into CPU pool (already blocked above)
  // - Explicit CPU jobs NEVER cross into GPU pool
  if (
    params._only_existing_locked === true &&
    job.pool === "cpu" &&
    rt.pool === "gpu" &&
    params._explicit_gpu_profile === true
  ) {
    return false;
  }

  // 1. Exact profile match
  if (rt.gpu_profile === job.gpu_profile) {
    return true;
  }

  // 1b. Locked CPU pool reuse (within CPU pool only):
  //     - locked cpu_highram can safely run standard cpu jobs (prevents deadlock under MAX_CONCURRENT_CPU=1)
  //     - locked cpu rejects strict/explicit cpu_highram jobs, only allowing step-down if non-strict
  if (rt.locked === 1 && rt.pool === "cpu" && job.pool === "cpu") {
    if (GPU_TIER_RANK[rt.gpu_profile] >= GPU_TIER_RANK[job.gpu_profile]) return true;
    return fallbackPolicy !== "strict";
  }

  // Respect explicit CPU profile: never divert a job with explicit gpu_profile="cpu"/"cpu_highram"
  // (_explicit_gpu_profile === true) onto a GPU runtime (locked or standalone unlocked),
  // unless an unlocked GPU is shared with a waiting downstream GPU stage in the same pipeline.
  if (
    job.pool === "cpu" &&
    rt.pool === "gpu" &&
    params._explicit_gpu_profile === true &&
    (rt.locked === 1 || !hasWaitingDownstreamGpuStage(sql, job))
  ) {
    return false;
  }

  // 2. Locked GPU: user explicitly locked this GPU to handle incoming jobs immediately,
  //    except when a CPU runtime or pending CPU lock exists (keep CPU jobs isolated in CPU pool).
  if (rt.locked === 1 && rt.pool === "gpu") {
    if (job.pool === "cpu") {
      return getLiveCpuRuntime(sql) === null && getCpuLockRequest(sql) === null;
    }
    if (GPU_TIER_RANK[rt.gpu_profile] >= GPU_TIER_RANK[job.gpu_profile]) return true;
    return fallbackPolicy !== "strict";
  }

  // 3. Unlocked GPU: reuse for a CPU stage ONLY when a GPU stage is waiting downstream
  if (rt.locked === 0 && rt.pool === "gpu" && job.pool === "cpu") {
    return hasWaitingDownstreamGpuStage(sql, job);
  }

  // 4. Unlocked GPU: anti-self-sabotage reuse — reuse any live GPU that meets VRAM requirements
  //    (already checked above via isHighVramOnlyJob) unless strict policy forbids profile mismatch.
  //    Prevents evicting a live T4 just to gamble on creating an L4 that may fail with 412/capacity.
  if (rt.locked === 0 && rt.pool === "gpu" && job.pool === "gpu") {
    return fallbackPolicy !== "strict";
  }

  return false;
}

export function pickReusableRuntime(
  sql: SqlStorageLike,
  job: JobRow,
  fallbackPolicy: FallbackPolicy,
  nowMs: number
): ActiveRuntimeRow | null {
  const candidates = sql
    .exec<ActiveRuntimeRow>(
      `SELECT * FROM active_runtimes
       WHERE state = 'idle'
          OR (state IN ('draining', 'busy_probe') AND COALESCE(drain_until_at, 0) <= ?)
       ORDER BY CASE WHEN pool = ? THEN 0 ELSE 1 END,
                locked DESC,
                CASE WHEN gpu_profile = ? THEN 0 ELSE 1 END,
                last_active_at DESC`,
      nowMs,
      job.pool,
      job.gpu_profile
    )
    .toArray();

  for (const rt of candidates) {
    if (isRuntimeCompatibleForJob(rt, job, fallbackPolicy, sql)) {
      return rt;
    }
  }
  return null;
}

export function findEvictableUnlockedIdleRuntime(
  sql: SqlStorageLike,
  pool: PoolType
): ActiveRuntimeRow | null {
  return (
    sql
      .exec<ActiveRuntimeRow>(
        `SELECT * FROM active_runtimes
         WHERE pool = ? AND locked = 0 AND state IN ('idle', 'draining', 'busy_probe')
         ORDER BY last_active_at ASC
         LIMIT 1`,
        pool
      )
      .toArray()[0] ?? null
  );
}

// =========================================================================
// CENTRALIZED JOB-TO-RUNTIME RELEASE
// =========================================================================

export type JobReleaseReason =
  | "completed"
  | "checkpoint_yield"
  | "failed"
  | "cancelled"
  | "timed_out"
  | "bootstrap_failed"
  | "preempted"
  | "stop_all";

export function isFatalUnhealthyError(errMsg?: string | null): boolean {
  if (!errMsg) return false;
  return /out of memory|cuda error|device-side assert|no space left on device|bus error|segmentation fault/i.test(
    errMsg
  );
}

export interface ReleaseRuntimeForJobOptions {
  isTimeout?: boolean;
  isUserScriptError?: boolean;
}

export function releaseRuntimeForJob(
  sql: SqlStorageLike,
  job: Pick<JobRow, "id" | "runtime_name">,
  reason: JobReleaseReason,
  nowMs: number,
  errorMsg?: string | null,
  opts?: ReleaseRuntimeForJobOptions
): { cleanupState: CleanupState; nextCleanupAt: number | null } {
  if (!job.runtime_name) {
    return { cleanupState: "none", nextCleanupAt: null };
  }

  const rt = getActiveRuntimeByName(sql, job.runtime_name);
  if (!rt) {
    // Legacy job not tracked in active_runtimes
    if (reason === "preempted") {
      return { cleanupState: "deleted", nextCleanupAt: null };
    }
    if (reason === "checkpoint_yield") {
      return { cleanupState: "none", nextCleanupAt: null };
    }
    const delay = reason === "completed" || reason === "failed" ? 2000 : 0;
    return { cleanupState: "pending_delete", nextCleanupAt: nowMs + delay };
  }

  // Ownership guard: if a newer job has already claimed this runtime, ignore stale webhook/watchdog
  if (rt.current_job_id !== null && rt.current_job_id !== job.id) {
    return { cleanupState: "released_to_pool", nextCleanupAt: null };
  }

  // Soft-slice checkpoint yield: NEVER stop, unlock, or delete the runtime;
  // immediately return it to 'idle' so the re-queued continuation slice reuses it.
  if (reason === "checkpoint_yield") {
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'idle', current_job_id = NULL, last_active_at = ?,
           idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
           drain_until_at = NULL
       WHERE runtime_name = ?`,
      nowMs,
      rt.runtime_name
    );
    return { cleanupState: "released_to_pool", nextCleanupAt: null };
  }

  if (reason === "preempted") {
    sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = ?`, rt.runtime_name);
    closeRuntimeSession(sql, rt.runtime_name, "preempted", nowMs);
    return { cleanupState: "deleted", nextCleanupAt: null };
  }

  if (reason === "stop_all") {
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'pending_delete', locked = 0, current_job_id = NULL,
           next_cleanup_at = ?, drain_until_at = NULL
       WHERE runtime_name = ?`,
      nowMs,
      rt.runtime_name
    );
    sql.exec(
      `UPDATE runtime_sessions
       SET release_reason = COALESCE(release_reason, 'stop_all')
       WHERE runtime_name = ? AND released_at IS NULL`,
      rt.runtime_name
    );
    return { cleanupState: "pending_delete", nextCleanupAt: nowMs };
  }

  // Hard guard: NEVER auto-delete locked runtimes, and NEVER auto-delete persistent
  // runtimes on execute_code/bootstrap errors, timeouts, or user script failures.
  // Locked VMs may only be deleted via explicit release_runtime(force=true) / stop_all.
  const isProtected = rt.locked === 1 || rt.retention_mode === "persistent";
  const shouldDelete =
    !isProtected ||
    (rt.locked === 0 &&
      reason === "failed" &&
      !opts?.isUserScriptError &&
      isFatalUnhealthyError(errorMsg));

  if (shouldDelete) {
    const delay = reason === "completed" || reason === "failed" ? 2000 : 0;
    const nextCleanupAt = nowMs + delay;
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'pending_delete', locked = 0, current_job_id = NULL,
           next_cleanup_at = ?, drain_until_at = NULL
       WHERE runtime_name = ?`,
      nextCleanupAt,
      rt.runtime_name
    );
    sql.exec(
      `UPDATE runtime_sessions
       SET release_reason = COALESCE(release_reason, ?)
       WHERE runtime_name = ? AND released_at IS NULL`,
      reason,
      rt.runtime_name
    );
    return { cleanupState: "pending_delete", nextCleanupAt };
  }

  const isExecTimeout =
    opts?.isTimeout === true ||
    (reason === "bootstrap_failed" && Boolean(errorMsg && /timed?\s*out/i.test(errorMsg)));

  if (reason === "completed") {
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'idle', current_job_id = NULL, last_active_at = ?,
           idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
           drain_until_at = NULL
       WHERE runtime_name = ?`,
      nowMs,
      rt.runtime_name
    );
  } else if (isExecTimeout) {
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'busy_probe', current_job_id = NULL, last_active_at = ?,
           idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
           drain_until_at = ?
       WHERE runtime_name = ?`,
      nowMs,
      nowMs + DRAIN_GRACE_MS,
      rt.runtime_name
    );
  } else {
    sql.exec(
      `UPDATE active_runtimes
       SET state = 'draining', current_job_id = NULL, last_active_at = ?,
           idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
           drain_until_at = ?
       WHERE runtime_name = ?`,
      nowMs,
      nowMs + DRAIN_GRACE_MS,
      rt.runtime_name
    );
  }

  return { cleanupState: "released_to_pool", nextCleanupAt: null };
}

// =========================================================================
// LOCK / CHECK-IN / MANUAL RELEASE STATE MUTATIONS
// =========================================================================

export interface RequestGpuLockOptions {
  any_gpu?: boolean;
  hunt_minutes?: number;
  candidate_profiles?: LockableGpuProfile[];
}

export type RequestGpuLockOutcome =
  | { kind: "locked_existing"; runtime: ActiveRuntimeRow }
  | { kind: "conflict"; activeRuntime: ActiveRuntimeRow }
  | { kind: "acquiring"; profile: LockableGpuProfile; any_gpu: boolean; hunt_until: number };

export function requestGpuLockState(
  sql: SqlStorageLike,
  tx: TxRunner,
  profile: LockableGpuProfile,
  nowMs = Date.now(),
  opts: RequestGpuLockOptions = {}
): RequestGpuLockOutcome {
  const anyGpu = opts.any_gpu === true;
  const huntMin = clampHuntMinutes(opts.hunt_minutes);
  const huntUntil = huntMin > 0 ? nowMs + huntMin * 60_000 : nowMs;

  return tx(() => {
    const existing = getLiveGpuRuntime(sql);
    if (existing) {
      if (anyGpu || existing.gpu_profile === profile) {
        sql.exec(
          `UPDATE active_runtimes
           SET locked = 1, retention_mode = 'persistent', last_active_at = ?,
               idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL
           WHERE runtime_name = ?`,
          nowMs,
          existing.runtime_name
        );
        sql.exec(
          `UPDATE runtime_sessions
           SET locked = 1, retention_mode = 'persistent'
           WHERE runtime_name = ? AND released_at IS NULL`,
          existing.runtime_name
        );
        clearGpuLockRequest(sql);
        const updated = getActiveRuntimeByName(sql, existing.runtime_name)!;
        return { kind: "locked_existing", runtime: updated };
      }
      return { kind: "conflict", activeRuntime: existing };
    }

    const req: GpuLockRequest = {
      profile,
      ...(anyGpu ? { any_gpu: true } : {}),
      ...(opts.candidate_profiles && opts.candidate_profiles.length > 0
        ? { candidate_profiles: opts.candidate_profiles }
        : {}),
      request_id: crypto.randomUUID(),
      requested_at: nowMs,
      hunt_until: huntUntil,
      attempts: 0,
      next_try_at: nowMs,
    };
    setGpuLockRequest(sql, req, nowMs);
    return { kind: "acquiring", profile, any_gpu: anyGpu, hunt_until: huntUntil };
  });
}

export interface RequestCpuLockOptions {
  hunt_minutes?: number;
}

export type RequestCpuLockOutcome =
  | { kind: "locked_existing"; runtime: ActiveRuntimeRow }
  | { kind: "conflict"; activeRuntime: ActiveRuntimeRow }
  | { kind: "acquiring"; profile: LockableCpuProfile; hunt_until: number };

export function requestCpuLockState(
  sql: SqlStorageLike,
  tx: TxRunner,
  profile: LockableCpuProfile,
  nowMs = Date.now(),
  opts: RequestCpuLockOptions = {}
): RequestCpuLockOutcome {
  const huntMin = clampHuntMinutes(opts.hunt_minutes);
  const huntUntil = huntMin > 0 ? nowMs + huntMin * 60_000 : nowMs;

  return tx(() => {
    const existing = getLiveCpuRuntime(sql);
    if (existing) {
      if (existing.gpu_profile === profile) {
        sql.exec(
          `UPDATE active_runtimes
           SET locked = 1, retention_mode = 'persistent', last_active_at = ?,
               idle_warned_at = NULL, checkin_prompted_at = NULL, checkin_deadline_at = NULL
           WHERE runtime_name = ?`,
          nowMs,
          existing.runtime_name
        );
        sql.exec(
          `UPDATE runtime_sessions
           SET locked = 1, retention_mode = 'persistent'
           WHERE runtime_name = ? AND released_at IS NULL`,
          existing.runtime_name
        );
        clearCpuLockRequest(sql);
        const updated = getActiveRuntimeByName(sql, existing.runtime_name)!;
        return { kind: "locked_existing", runtime: updated };
      }
      return { kind: "conflict", activeRuntime: existing };
    }

    // Idempotent: if an acquisition request for the same CPU profile is already in-flight,
    // keep its existing request_id intact so an in-flight createRuntime is never aborted.
    const existingReq = getCpuLockRequest(sql);
    if (existingReq && existingReq.profile === profile) {
      const nextHuntUntil = Math.max(existingReq.hunt_until ?? 0, huntUntil);
      if (nextHuntUntil !== existingReq.hunt_until) {
        setCpuLockRequest(sql, { ...existingReq, hunt_until: nextHuntUntil }, nowMs);
      }
      return { kind: "acquiring", profile, hunt_until: nextHuntUntil };
    }

    const req: CpuLockRequest = {
      profile,
      request_id: crypto.randomUUID(),
      requested_at: nowMs,
      hunt_until: huntUntil,
      attempts: 0,
      next_try_at: nowMs,
    };
    setCpuLockRequest(sql, req, nowMs);
    return { kind: "acquiring", profile, hunt_until: huntUntil };
  });
}

export function adoptExistingRuntime(
  sql: SqlStorageLike,
  tx: TxRunner,
  opts: {
    runtime_name: string;
    gpu_profile: LockableRuntimeProfile;
    locked: 0 | 1;
    nowMs: number;
  }
): ActiveRuntimeRow {
  return tx(() => {
    registerActiveRuntime(sql, {
      runtime_name: opts.runtime_name,
      gpu_profile: opts.gpu_profile,
      pool: profileToPool(opts.gpu_profile),
      retention_mode: "persistent",
      locked: opts.locked,
      state: "idle",
      current_job_id: null,
      nowMs: opts.nowMs,
    });
    return getActiveRuntimeByName(sql, opts.runtime_name)!;
  });
}

export function confirmLockedCheckinState(
  sql: SqlStorageLike,
  tx: TxRunner,
  runtimeName: string,
  nowMs = Date.now()
): { ok: boolean; runtime?: ActiveRuntimeRow } {
  return tx(() => {
    const upd = sql.exec(
      `UPDATE active_runtimes
       SET last_active_at = ?, checkin_prompted_at = NULL, checkin_deadline_at = NULL,
           idle_warned_at = NULL
       WHERE runtime_name = ? AND state IN ('idle', 'draining') AND locked = 1`,
      nowMs,
      runtimeName
    );
    if (upd.rowsWritten === 0) return { ok: false };
    return { ok: true, runtime: getActiveRuntimeByName(sql, runtimeName) ?? undefined };
  });
}

export function unlockAfterCurrentJobState(
  sql: SqlStorageLike,
  tx: TxRunner,
  runtimeName: string
): { ok: boolean; runtime?: ActiveRuntimeRow } {
  return tx(() => {
    const upd = sql.exec(
      `UPDATE active_runtimes
       SET locked = 0, retention_mode = 'ephemeral',
           checkin_prompted_at = NULL, checkin_deadline_at = NULL
       WHERE runtime_name = ? AND state = 'busy'`,
      runtimeName
    );
    if (upd.rowsWritten === 0) return { ok: false };
    sql.exec(
      `UPDATE runtime_sessions
       SET locked = 0, retention_mode = 'ephemeral'
       WHERE runtime_name = ? AND released_at IS NULL`,
      runtimeName
    );
    return { ok: true, runtime: getActiveRuntimeByName(sql, runtimeName) ?? undefined };
  });
}

export interface ReleasedRuntimeSummary {
  runtime_name: string;
  gpu_profile: GpuProfile;
  pool: PoolType;
  acquired_at: number;
  duration_sec: number;
  estimated_cu: number;
}

export type ReleaseRuntimesResult =
  | {
      ok: false;
      busyRuntime?: ActiveRuntimeRow;
      lockedRuntime?: ActiveRuntimeRow;
      cancelledLockProfile: LockableGpuProfile | null;
      cancelledCpuLockProfile: LockableCpuProfile | null;
    }
  | {
      ok: true;
      released: ReleasedRuntimeSummary[];
      cancelledLockProfile: LockableGpuProfile | null;
      cancelledCpuLockProfile: LockableCpuProfile | null;
    };

export function releaseRuntimesState(
  sql: SqlStorageLike,
  tx: TxRunner,
  opts: {
    runtime_name?: string;
    pool?: "gpu" | "cpu" | "all";
    force?: boolean;
    requireForceForLocked?: boolean;
    reason: string;
    cancelBusyJob: (jobId: string) => void;
  },
  nowMs = Date.now()
): ReleaseRuntimesResult {
  return tx(() => {
    const pool = opts.pool ?? "gpu";
    let cancelledLockProfile: LockableGpuProfile | null = null;
    let cancelledCpuLockProfile: LockableCpuProfile | null = null;
    if (!opts.runtime_name && (pool === "gpu" || pool === "all")) {
      const pending = getGpuLockRequest(sql);
      if (pending) {
        cancelledLockProfile = pending.profile;
        clearGpuLockRequest(sql);
      }
    }
    if (!opts.runtime_name && (pool === "cpu" || pool === "all")) {
      const pendingCpu = getCpuLockRequest(sql);
      if (pendingCpu) {
        cancelledCpuLockProfile = pendingCpu.profile;
        clearCpuLockRequest(sql);
      }
    }

    let targets: ActiveRuntimeRow[];
    if (opts.runtime_name) {
      targets = sql
        .exec<ActiveRuntimeRow>(
          `SELECT * FROM active_runtimes
           WHERE runtime_name = ? AND state IN ('idle', 'busy', 'busy_probe', 'draining')`,
          opts.runtime_name
        )
        .toArray();
    } else if (pool === "all") {
      targets = sql
        .exec<ActiveRuntimeRow>(
          `SELECT * FROM active_runtimes
           WHERE state IN ('idle', 'busy', 'busy_probe', 'draining')
           ORDER BY acquired_at ASC`
        )
        .toArray();
    } else {
      targets = sql
        .exec<ActiveRuntimeRow>(
          `SELECT * FROM active_runtimes
           WHERE pool = ? AND state IN ('idle', 'busy', 'busy_probe', 'draining')
           ORDER BY acquired_at ASC`,
          pool
        )
        .toArray();
    }

    const busy = targets.find((rt) => rt.state === "busy");
    if (busy && opts.force !== true) {
      return { ok: false, busyRuntime: busy, cancelledLockProfile, cancelledCpuLockProfile };
    }

    const locked = targets.find((rt) => rt.locked === 1);
    if (locked && opts.requireForceForLocked === true && opts.force !== true) {
      return { ok: false, lockedRuntime: locked, cancelledLockProfile, cancelledCpuLockProfile };
    }

    const released: ReleasedRuntimeSummary[] = [];
    for (const rt of targets) {
      if (rt.state === "busy" && rt.current_job_id) {
        opts.cancelBusyJob(rt.current_job_id);
      }
      sql.exec(
        `UPDATE active_runtimes
         SET state = 'pending_delete', locked = 0, current_job_id = NULL,
             next_cleanup_at = ?, drain_until_at = NULL,
             checkin_prompted_at = NULL, checkin_deadline_at = NULL
         WHERE runtime_name = ?`,
        nowMs,
        rt.runtime_name
      );
      sql.exec(
        `UPDATE runtime_sessions
         SET release_reason = COALESCE(release_reason, ?)
         WHERE runtime_name = ? AND released_at IS NULL`,
        opts.reason,
        rt.runtime_name
      );
      released.push({
        runtime_name: rt.runtime_name,
        gpu_profile: rt.gpu_profile,
        pool: rt.pool,
        acquired_at: rt.acquired_at,
        duration_sec: Math.max(0, Math.round((nowMs - rt.acquired_at) / 1000)),
        estimated_cu: estimateRuntimeCu(rt.gpu_profile, rt.acquired_at, nowMs, nowMs),
      });
    }

    return { ok: true, released, cancelledLockProfile, cancelledCpuLockProfile };
  });
}
