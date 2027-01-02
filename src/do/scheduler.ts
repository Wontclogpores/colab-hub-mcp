import type {
  ActiveRuntimeRow,
  Env,
  GpuProfile,
  GpuProfileHealthMap,
  JobRow,
  OAuthTokenRow,
  SqlStorageLike,
} from "../types";
import {
  COMPUTE_PREFS_KEY,
  extractJobFallbackPolicy,
  getComputePrefs,
  isValidFallbackPolicy,
  type FallbackPolicy,
} from "./compute_prefs";
import { PARENT_STAGE_READY_SQL } from "./pipeline";
import {
  CPU_LOCK_REQUEST_KEY,
  findEvictableUnlockedIdleRuntime,
  GPU_LOCK_REQUEST_KEY,
  getIdleTtlMs,
  getIdleWarnMs,
  getLockCheckinIntervalMs,
  IDLE_VERIFY_INTERVAL_MS,
  isLockableCpuProfile,
  isLockableGpuProfile,
  pickReusableRuntime,
} from "./runtime_pool";

export const CLEANUP_BACKOFF_MS = [30_000, 60_000, 120_000, 300_000, 600_000] as const;
export const START_WATCHDOG_MS = 90_000;
export const STARTUP_GRACE_MS = 180_000;
export const HEARTBEAT_WATCHDOG_MS = 600_000;
export const CACHE_SYNC_STALL_WATCHDOG_MS = 180_000;
export const NON_DOWNLOAD_CACHE_SYNC_STAGES: ReadonlySet<string> = new Set([
  "verifying",
  "extracting",
  "compressing",
  "hashing",
  "finalizing",
]);
export const DAY_6_MS = 6 * 86_400_000;

export function isDay6ReminderEnabled(
  env?: Pick<Env, "OAUTH_DAY6_REMINDER_ENABLED">
): boolean {
  const raw = env?.OAUTH_DAY6_REMINDER_ENABLED?.trim().toLowerCase();
  return raw !== "false" && raw !== "0" && raw !== "no" && raw !== "off";
}
export const PROVISION_COOLDOWN_UNTIL_KEY = "provision_cooldown_until";
export const PROVISION_COOLDOWN_STREAK_KEY = "provision_cooldown_streak";
export const GPU_PROFILE_HEALTH_KEY = "gpu_profile_health";
export const PROVISION_COOLDOWN_STEPS_MS = [15_000, 30_000, 60_000] as const;
export const PROFILE_COOLDOWN_STEPS_MS = [30_000, 60_000, 120_000] as const;
const PROVISION_COOLDOWN_STREAK_RESET_MS = 300_000;
const PROFILE_HEALTH_DECAY_MS = 900_000; // 15 minutes

export function cleanupBackoffMs(attempts: number): number {
  const idx = Math.max(0, Math.min(attempts - 1, CLEANUP_BACKOFF_MS.length - 1));
  return CLEANUP_BACKOFF_MS[idx]!;
}

export function tgBackoffMs(attempts: number): number {
  return 15_000 * Math.pow(2, Math.max(0, Math.min(attempts, 5)));
}

export function provisionBackoffMs(attempts: number): number {
  return 15_000 * Math.max(1, attempts);
}

export function getProvisionCooldownUntil(sql: SqlStorageLike): number {
  const row = sql
    .exec<{ value: string }>(
      `SELECT value FROM tg_state WHERE key = ? LIMIT 1`,
      PROVISION_COOLDOWN_UNTIL_KEY
    )
    .toArray()[0];
  const parsed = row ? Number(row.value) : 0;
  return Number.isFinite(parsed) ? parsed : 0;
}

export function setProvisionCooldown(
  sql: SqlStorageLike,
  nowMs: number
): { until: number; delayMs: number; streak: number } {
  const prevRow = sql
    .exec<{ value: string; updated_at: number }>(
      `SELECT value, updated_at FROM tg_state WHERE key = ? LIMIT 1`,
      PROVISION_COOLDOWN_STREAK_KEY
    )
    .toArray()[0];
  const prevUntil = getProvisionCooldownUntil(sql);
  const prevStreak = prevRow ? Number(prevRow.value) : 0;
  const streakBase =
    Number.isFinite(prevStreak) &&
    prevStreak > 0 &&
    nowMs - Math.max(prevUntil, prevRow?.updated_at ?? 0) <= PROVISION_COOLDOWN_STREAK_RESET_MS
      ? prevStreak
      : 0;
  const streak = streakBase + 1;
  const delayMs =
    PROVISION_COOLDOWN_STEPS_MS[Math.min(streak - 1, PROVISION_COOLDOWN_STEPS_MS.length - 1)]!;
  const until = nowMs + delayMs;
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    PROVISION_COOLDOWN_UNTIL_KEY,
    String(until),
    nowMs
  );
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    PROVISION_COOLDOWN_STREAK_KEY,
    String(streak),
    nowMs
  );
  return { until, delayMs, streak };
}

export function clearProvisionCooldown(sql: SqlStorageLike): void {
  sql.exec(
    `DELETE FROM tg_state WHERE key IN (?, ?)`,
    PROVISION_COOLDOWN_UNTIL_KEY,
    PROVISION_COOLDOWN_STREAK_KEY
  );
}

function readTgStateBatch(sql: SqlStorageLike, keys: readonly string[]): Map<string, string> {
  const placeholders = keys.map(() => "?").join(", ");
  const rows = sql
    .exec<{ key: string; value: string }>(
      `SELECT key, value FROM tg_state WHERE key IN (${placeholders})`,
      ...keys
    )
    .toArray();
  const map = new Map<string, string>();
  for (const r of rows) {
    map.set(r.key, r.value);
  }
  return map;
}

function parseFiniteNum(raw: string | undefined): number {
  const n = raw !== undefined ? Number(raw) : 0;
  return Number.isFinite(n) ? n : 0;
}

function parseFallbackPolicyFromRaw(raw: string | undefined): FallbackPolicy {
  if (!raw) return "smart_gpu";
  try {
    const parsed = JSON.parse(raw) as { fallback_policy?: unknown };
    return isValidFallbackPolicy(parsed.fallback_policy) ? parsed.fallback_policy : "smart_gpu";
  } catch {
    return "smart_gpu";
  }
}

function parseGpuProfileHealthFromRaw(
  raw: string | undefined,
  nowMs: number
): GpuProfileHealthMap {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw) as GpuProfileHealthMap;
    const cleaned: GpuProfileHealthMap = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (!v || typeof v !== "object") continue;
      const decayedStreak =
        nowMs - (v.last_fail_at ?? 0) > PROFILE_HEALTH_DECAY_MS ? 0 : (v.fail_streak ?? 0);
      cleaned[k as GpuProfile] = {
        cooldown_until: Number.isFinite(v.cooldown_until) ? v.cooldown_until : 0,
        fail_streak: decayedStreak,
        last_fail_at: Number.isFinite(v.last_fail_at) ? v.last_fail_at : 0,
        last_ok_at: Number.isFinite(v.last_ok_at) ? v.last_ok_at : 0,
      };
    }
    return cleaned;
  } catch {
    return {};
  }
}

function parseGpuLockRequestFromRaw(raw: string | undefined): { next_try_at: number } | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as {
      profile?: unknown;
      request_id?: unknown;
      requested_at?: unknown;
      attempts?: unknown;
      next_try_at?: unknown;
    };
    if (
      isLockableGpuProfile(parsed.profile) &&
      typeof parsed.request_id === "string" &&
      typeof parsed.requested_at === "number" &&
      typeof parsed.attempts === "number" &&
      typeof parsed.next_try_at === "number"
    ) {
      return { next_try_at: parsed.next_try_at };
    }
  } catch {
    // ignore malformed json
  }
  return null;
}

function parseCpuLockRequestFromRaw(raw: string | undefined): { next_try_at: number } | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as {
      profile?: unknown;
      request_id?: unknown;
      requested_at?: unknown;
      attempts?: unknown;
      next_try_at?: unknown;
    };
    if (
      isLockableCpuProfile(parsed.profile) &&
      typeof parsed.request_id === "string" &&
      typeof parsed.requested_at === "number" &&
      typeof parsed.attempts === "number" &&
      typeof parsed.next_try_at === "number"
    ) {
      return { next_try_at: parsed.next_try_at };
    }
  } catch {
    // ignore malformed json
  }
  return null;
}

export function getGpuProfileHealth(sql: SqlStorageLike, nowMs = Date.now()): GpuProfileHealthMap {
  const row = sql
    .exec<{ value: string }>(
      `SELECT value FROM tg_state WHERE key = ? LIMIT 1`,
      GPU_PROFILE_HEALTH_KEY
    )
    .toArray()[0];
  return parseGpuProfileHealthFromRaw(row?.value, nowMs);
}

function saveGpuProfileHealth(
  sql: SqlStorageLike,
  map: GpuProfileHealthMap,
  nowMs: number
): void {
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    GPU_PROFILE_HEALTH_KEY,
    JSON.stringify(map),
    nowMs
  );
}

export function getProfileCooldownUntil(
  sql: SqlStorageLike,
  profile: GpuProfile,
  nowMs = Date.now()
): number {
  const health = getGpuProfileHealth(sql, nowMs);
  const until = health[profile]?.cooldown_until ?? 0;
  return Number.isFinite(until) ? until : 0;
}

export function getEffectiveProvisionCooldownUntil(
  sql: SqlStorageLike,
  profile: GpuProfile,
  nowMs = Date.now()
): number {
  return Math.max(getProvisionCooldownUntil(sql), getProfileCooldownUntil(sql, profile, nowMs));
}

export function recordProfileProvisionFailure(
  sql: SqlStorageLike,
  profile: GpuProfile,
  nowMs: number,
  delayMsOverride?: number
): { until: number; delayMs: number; streak: number } {
  const health = getGpuProfileHealth(sql, nowMs);
  const prev = health[profile];
  const prevStreak =
    prev && nowMs - Math.max(prev.cooldown_until, prev.last_fail_at) <= PROVISION_COOLDOWN_STREAK_RESET_MS
      ? prev.fail_streak
      : 0;
  const streak = prevStreak + 1;
  const delayMs =
    typeof delayMsOverride === "number" && delayMsOverride >= 0
      ? delayMsOverride
      : PROFILE_COOLDOWN_STEPS_MS[Math.min(streak - 1, PROFILE_COOLDOWN_STEPS_MS.length - 1)]!;
  const until = nowMs + delayMs;
  health[profile] = {
    cooldown_until: until,
    fail_streak: streak,
    last_fail_at: nowMs,
    last_ok_at: prev?.last_ok_at ?? 0,
  };
  saveGpuProfileHealth(sql, health, nowMs);
  return { until, delayMs, streak };
}

export function recordProfileProvisionSuccess(
  sql: SqlStorageLike,
  profile: GpuProfile,
  nowMs: number
): void {
  const health = getGpuProfileHealth(sql, nowMs);
  health[profile] = {
    cooldown_until: 0,
    fail_streak: 0,
    last_fail_at: health[profile]?.last_fail_at ?? 0,
    last_ok_at: nowMs,
  };
  saveGpuProfileHealth(sql, health, nowMs);
}

export function clearAllProfileCooldowns(sql: SqlStorageLike, nowMs = Date.now()): void {
  const health = getGpuProfileHealth(sql, nowMs);
  let changed = false;
  for (const entry of Object.values(health)) {
    if (entry && (entry.cooldown_until > 0 || entry.fail_streak > 0)) {
      entry.cooldown_until = 0;
      entry.fail_streak = 0;
      changed = true;
    }
  }
  if (changed) {
    saveGpuProfileHealth(sql, health, nowMs);
  }
}

export function getAuthRow(sql: SqlStorageLike): OAuthTokenRow | null {
  const rows = sql
    .exec<OAuthTokenRow>(`SELECT * FROM oauth_tokens WHERE provider = 'google' LIMIT 1`)
    .toArray();
  return rows[0] ?? null;
}

export function isGoogleAuthValid(sql: SqlStorageLike): boolean {
  const row = getAuthRow(sql);
  return row !== null && row.auth_state === "valid";
}

export function getTgRateLimitedUntil(sql: SqlStorageLike): number {
  const rows = sql
    .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'tg_rate_limited_until' LIMIT 1`)
    .toArray();
  const parsed = rows[0] ? Number(rows[0].value) : 0;
  return Number.isFinite(parsed) ? parsed : 0;
}

export function getPoolOccupancy(sql: SqlStorageLike): { gpu: number; cpu: number } {
  let gpu = 0;
  let cpu = 0;

  // 1. Pooled active runtimes (idle, busy, busy_probe, draining, pending_delete)
  const pooledRows = sql
    .exec<{ pool: string; c: number }>(
      `SELECT pool, COUNT(*) as c FROM active_runtimes
       WHERE state IN ('idle', 'busy', 'busy_probe', 'draining', 'pending_delete')
       GROUP BY pool`
    )
    .toArray();
  for (const r of pooledRows) {
    if (r.pool === "gpu") gpu += Number(r.c);
    if (r.pool === "cpu") cpu += Number(r.c);
  }

  // 2. Jobs currently in-flight inside create_runtime (runtime_name IS NULL)
  const inflightRows = sql
    .exec<{ pool: string; c: number }>(
      `SELECT pool, COUNT(*) as c FROM jobs
       WHERE status IN ('starting', 'cancelling')
         AND runtime_name IS NULL
       GROUP BY pool`
    )
    .toArray();
  for (const r of inflightRows) {
    if (r.pool === "gpu") gpu += Number(r.c);
    if (r.pool === "cpu") cpu += Number(r.c);
  }

  // 3. Legacy untracked jobs (not yet in active_runtimes)
  const legacyRows = sql
    .exec<{ pool: string; c: number }>(
      `SELECT pool, COUNT(*) as c FROM jobs
       WHERE runtime_name IS NOT NULL
         AND (status IN ('starting', 'running', 'cancelling')
              OR runtime_cleanup_state IN ('active', 'pending_delete'))
         AND runtime_name NOT IN (SELECT runtime_name FROM active_runtimes)
       GROUP BY pool`
    )
    .toArray();
  for (const r of legacyRows) {
    if (r.pool === "gpu") gpu += Number(r.c);
    if (r.pool === "cpu") cpu += Number(r.c);
  }

  return { gpu, cpu };
}

function isJobProvisionEligible(
  sql: SqlStorageLike,
  job: JobRow,
  nowMs: number,
  occ: { gpu: number; cpu: number },
  caps: { gpu: number; cpu: number },
  globalFallbackPolicy: ReturnType<typeof getComputePrefs>["fallback_policy"],
  globalCooldownUntil = getProvisionCooldownUntil(sql),
  profileHealth = getGpuProfileHealth(sql, nowMs)
): boolean {
  const policy = extractJobFallbackPolicy(job.params_json, globalFallbackPolicy);
  if (pickReusableRuntime(sql, job, policy, nowMs)) return true;
  const effectiveCooldown = Math.max(
    globalCooldownUntil,
    profileHealth[job.gpu_profile]?.cooldown_until ?? 0
  );
  if (nowMs < effectiveCooldown) return false;
  if (occ[job.pool] < caps[job.pool]) return true;
  if (findEvictableUnlockedIdleRuntime(sql, job.pool)) return true;
  return false;
}

export function pickNextEligibleJob(
  sql: SqlStorageLike,
  nowMs: number,
  caps: { gpu: number; cpu: number }
): JobRow | null {
  if (!isGoogleAuthValid(sql)) return null;
  const occ = getPoolOccupancy(sql);
  const stateMap = readTgStateBatch(sql, [
    COMPUTE_PREFS_KEY,
    PROVISION_COOLDOWN_UNTIL_KEY,
    GPU_PROFILE_HEALTH_KEY,
  ]);
  const globalPolicy = parseFallbackPolicyFromRaw(stateMap.get(COMPUTE_PREFS_KEY));
  const globalCooldownUntil = parseFiniteNum(stateMap.get(PROVISION_COOLDOWN_UNTIL_KEY));
  const profileHealth = parseGpuProfileHealthFromRaw(stateMap.get(GPU_PROFILE_HEALTH_KEY), nowMs);

  const candidates = sql
    .exec<JobRow>(
      `SELECT j.* FROM jobs j
       WHERE j.status = 'queued'
         AND (j.next_provision_at IS NULL OR j.next_provision_at <= ?)
         AND ${PARENT_STAGE_READY_SQL}
       ORDER BY j.created_at ASC
       LIMIT 20`,
      nowMs
    )
    .toArray();

  for (const j of candidates) {
    if (
      isJobProvisionEligible(
        sql,
        j,
        nowMs,
        occ,
        caps,
        globalPolicy,
        globalCooldownUntil,
        profileHealth
      )
    ) {
      return j;
    }
  }
  return null;
}

export function computeNextAlarmAt(
  sql: SqlStorageLike,
  nowMs: number,
  caps: { gpu: number; cpu: number },
  env?: Partial<Env>
): number | null {
  const candidates: number[] = [];
  const push = (t: number | null | undefined) => {
    if (typeof t === "number" && Number.isFinite(t)) {
      candidates.push(t);
    }
  };

  const authRow = getAuthRow(sql);
  const authValid = authRow !== null && authRow.auth_state === "valid";
  const stateMap = readTgStateBatch(sql, [
    "tg_rate_limited_until",
    PROVISION_COOLDOWN_UNTIL_KEY,
    GPU_LOCK_REQUEST_KEY,
    CPU_LOCK_REQUEST_KEY,
    COMPUTE_PREFS_KEY,
    GPU_PROFILE_HEALTH_KEY,
    "day6_retry_after",
  ]);
  const tgRateUntil = parseFiniteNum(stateMap.get("tg_rate_limited_until"));
  const cooldownUntil = parseFiniteNum(stateMap.get(PROVISION_COOLDOWN_UNTIL_KEY));

  // 1. Pending teardown (only when auth_state = 'valid'; paused when expired to prevent spin loops)
  if (authValid) {
    const rtCleanup = sql
      .exec<{ t: number | null }>(
        `SELECT MIN(COALESCE(next_cleanup_at, ?)) as t FROM active_runtimes WHERE state = 'pending_delete'`,
        nowMs + 250
      )
      .one().t;
    if (rtCleanup !== null) {
      push(Math.max(nowMs + 250, rtCleanup));
    }

    const legacyCleanup = sql
      .exec<{ t: number | null }>(
        `SELECT MIN(COALESCE(next_cleanup_at, ?)) as t FROM jobs WHERE runtime_cleanup_state = 'pending_delete'`,
        nowMs + 250
      )
      .one().t;
    if (legacyCleanup !== null) {
      push(Math.max(nowMs + 250, legacyCleanup));
    }
  }

  // 2. Pending GPU/CPU lock acquisition requests & active runtime pool timers
  if (authValid) {
    const lockReq = parseGpuLockRequestFromRaw(stateMap.get(GPU_LOCK_REQUEST_KEY));
    if (lockReq) {
      push(Math.max(nowMs + 250, lockReq.next_try_at, cooldownUntil));
    }
    const cpuLockReq = parseCpuLockRequestFromRaw(stateMap.get(CPU_LOCK_REQUEST_KEY));
    if (cpuLockReq) {
      push(Math.max(nowMs + 250, cpuLockReq.next_try_at, cooldownUntil));
    }

    const drainingRows = sql
      .exec<{ drain_until_at: number | null }>(
        `SELECT drain_until_at FROM active_runtimes WHERE state IN ('draining', 'busy_probe')`
      )
      .toArray();
    for (const r of drainingRows) {
      push(Math.max(nowMs + 250, r.drain_until_at ?? nowMs + 250));
    }

    const idleRows = sql
      .exec<ActiveRuntimeRow>(`SELECT * FROM active_runtimes WHERE state = 'idle'`)
      .toArray();
    for (const r of idleRows) {
      // Periodic 10-minute liveness check against Colab list_runtimes (+ keepalive ping for locked runtimes)
      push(Math.max(nowMs + 250, (r.last_verified_at ?? r.acquired_at) + IDLE_VERIFY_INTERVAL_MS));
      if (r.locked === 1) {
        // Locked CPU remains locked indefinitely until manually released by user (no local check-in timeout)
        if (r.pool === "cpu") continue;
        if (r.checkin_deadline_at !== null) {
          push(Math.max(nowMs + 250, r.checkin_deadline_at));
        } else {
          push(
            Math.max(
              nowMs + 250,
              r.last_active_at + getLockCheckinIntervalMs(r.gpu_profile, env)
            )
          );
        }
      } else {
        if (r.idle_warned_at === null) {
          push(Math.max(nowMs + 250, r.last_active_at + getIdleWarnMs(r.gpu_profile, env)));
        }
        push(Math.max(nowMs + 250, r.last_active_at + getIdleTtlMs(r.gpu_profile, env)));
      }
    }
  }

  // 3. Stuck starting / cancelling watchdog (ALL starting rows regardless of runtime_name!)
  const startingAt = sql
    .exec<{ t: number | null }>(
      `SELECT MIN(COALESCE(provision_started_at, created_at) + ?) as t
       FROM jobs WHERE status IN ('starting', 'cancelling')`,
      START_WATCHDOG_MS
    )
    .one().t;
  push(startingAt);

  // 4. Running watchdogs (hard deadline, 3m startup grace, 10m heartbeat watchdog, 180s cache_sync stall)
  const runningRows = sql
    .exec<{
      started_at: number | null;
      last_heartbeat_at: number | null;
      max_runtime_sec: number;
      created_at: number;
      phase: string | null;
      cache_sync_stage: string | null;
      cache_sync_last_progress_at: number | null;
    }>(
      `SELECT started_at, last_heartbeat_at, max_runtime_sec, created_at, phase, cache_sync_stage, cache_sync_last_progress_at
       FROM jobs WHERE status = 'running'`
    )
    .toArray();
  for (const r of runningRows) {
    const start = r.started_at ?? r.created_at;
    if (r.phase === "cache_sync") {
      if (authValid) {
        const stageNorm = typeof r.cache_sync_stage === "string" ? r.cache_sync_stage.trim().toLowerCase() : "";
        if (NON_DOWNLOAD_CACHE_SYNC_STAGES.has(stageNorm)) {
          push((r.last_heartbeat_at ?? start) + HEARTBEAT_WATCHDOG_MS);
        } else {
          const lastProgress = r.cache_sync_last_progress_at ?? r.last_heartbeat_at ?? start;
          push(lastProgress + CACHE_SYNC_STALL_WATCHDOG_MS);
        }
      }
      continue;
    }
    push(start + r.max_runtime_sec * 1000);
    // Heartbeat & startup-grace probes require valid Google OAuth; pause when expired to prevent spin loops
    if (authValid) {
      if (r.last_heartbeat_at === null) {
        push(start + STARTUP_GRACE_MS);
      } else {
        push(r.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS);
      }
    }
  }

  // 5. Eligible queued provisioning (when auth_state = 'valid' and a slot/reusable/evictable runtime exists)
  if (authValid) {
    const occ = getPoolOccupancy(sql);
    const globalPolicy = parseFallbackPolicyFromRaw(stateMap.get(COMPUTE_PREFS_KEY));
    const profileHealth = parseGpuProfileHealthFromRaw(
      stateMap.get(GPU_PROFILE_HEALTH_KEY),
      nowMs
    );
    const queuedReady = sql
      .exec<JobRow>(
        `SELECT j.* FROM jobs j
         WHERE j.status = 'queued'
           AND ${PARENT_STAGE_READY_SQL}
         ORDER BY j.created_at ASC
         LIMIT 20`
      )
      .toArray();
    for (const j of queuedReady) {
      const policy = extractJobFallbackPolicy(j.params_json, globalPolicy);
      if (pickReusableRuntime(sql, j, policy, nowMs)) {
        push(Math.max(nowMs + 250, j.next_provision_at ?? nowMs + 250));
      } else if (occ[j.pool] < caps[j.pool] || findEvictableUnlockedIdleRuntime(sql, j.pool)) {
        const effCd = Math.max(cooldownUntil, profileHealth[j.gpu_profile]?.cooldown_until ?? 0);
        push(Math.max(nowMs + 250, j.next_provision_at ?? nowMs + 250, effCd));
      }
    }
  }

  // 5. Pending Telegram card & photo deliveries
  const nextTgCard = sql
    .exec<{ t: number | null }>(
      `SELECT MIN(COALESCE(next_tg_notify_at, ?)) as t FROM jobs WHERE tg_notify_pending = 1`,
      nowMs + 250
    )
    .one().t;
  if (nextTgCard !== null) {
    push(Math.max(nowMs + 250, tgRateUntil, nextTgCard));
  }

  if (authValid) {
    const nextTgPhoto = sql
      .exec<{ t: number | null }>(
        `SELECT MIN(COALESCE(next_tg_photo_at, ?)) as t FROM jobs WHERE tg_photo_pending = 1`,
        nowMs + 250
      )
      .one().t;
    if (nextTgPhoto !== null) {
      push(Math.max(nowMs + 250, tgRateUntil, nextTgPhoto));
    }
  }

  // 6. Idle-safe proactive Day-6 OAuth reminder (respects retry backoff if TG send failed)
  if (
    isDay6ReminderEnabled(env) &&
    authRow &&
    authRow.auth_state === "valid" &&
    authRow.reauth_warned_at === null
  ) {
    const retryAfter = parseFiniteNum(stateMap.get("day6_retry_after"));
    push(
      Math.max(
        nowMs + 250,
        retryAfter,
        authRow.refresh_token_issued_at + DAY_6_MS
      )
    );
  }

  if (candidates.length === 0) return null;
  let minAt = candidates[0]!;
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i]! < minAt) minAt = candidates[i]!;
  }
  return minAt;
}
