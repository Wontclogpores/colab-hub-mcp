import type { JobRow, OAuthTokenRow, SqlStorageLike } from "../types";

export const CLEANUP_BACKOFF_MS = [30_000, 60_000, 120_000, 300_000, 600_000] as const;
export const START_WATCHDOG_MS = 90_000;
export const STARTUP_GRACE_MS = 180_000;
export const HEARTBEAT_WATCHDOG_MS = 600_000;
export const DAY_6_MS = 6 * 86_400_000;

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
  const rows = sql
    .exec<{ pool: string; c: number }>(
      `SELECT pool, COUNT(*) as c FROM jobs
       WHERE status IN ('starting', 'running', 'cancelling')
          OR runtime_cleanup_state IN ('active', 'pending_delete')
       GROUP BY pool`
    )
    .toArray();
  let gpu = 0;
  let cpu = 0;
  for (const r of rows) {
    if (r.pool === "gpu") gpu = Number(r.c);
    if (r.pool === "cpu") cpu = Number(r.c);
  }
  return { gpu, cpu };
}

export function pickNextEligibleJob(
  sql: SqlStorageLike,
  nowMs: number,
  caps: { gpu: number; cpu: number }
): JobRow | null {
  if (!isGoogleAuthValid(sql)) return null;
  const occ = getPoolOccupancy(sql);
  const freePools: string[] = [];
  if (occ.gpu < caps.gpu) freePools.push("gpu");
  if (occ.cpu < caps.cpu) freePools.push("cpu");
  if (freePools.length === 0) return null;

  const placeholders = freePools.map(() => "?").join(", ");
  const rows = sql
    .exec<JobRow>(
      `SELECT j.* FROM jobs j
       WHERE j.status = 'queued'
         AND j.pool IN (${placeholders})
         AND (j.next_provision_at IS NULL OR j.next_provision_at <= ?)
         AND (
           j.depends_on_job_id IS NULL
           OR EXISTS (
             SELECT 1 FROM jobs p
             WHERE p.id = j.depends_on_job_id AND p.status = 'completed'
           )
         )
       ORDER BY j.created_at ASC
       LIMIT 1`,
      ...freePools,
      nowMs
    )
    .toArray();
  return rows[0] ?? null;
}

export function computeNextAlarmAt(
  sql: SqlStorageLike,
  nowMs: number,
  caps: { gpu: number; cpu: number }
): number | null {
  const candidates: number[] = [];
  const push = (t: number | null | undefined) => {
    if (typeof t === "number" && Number.isFinite(t)) {
      candidates.push(t);
    }
  };

  const authRow = getAuthRow(sql);
  const authValid = authRow !== null && authRow.auth_state === "valid";
  const tgRateUntil = getTgRateLimitedUntil(sql);

  // 1. Pending teardown (only when auth_state = 'valid'; paused when expired to prevent spin loops)
  if (authValid) {
    const cleanup = sql
      .exec<{ t: number | null }>(
        `SELECT MIN(COALESCE(next_cleanup_at, ?)) as t FROM jobs WHERE runtime_cleanup_state = 'pending_delete'`,
        nowMs + 250
      )
      .one().t;
    if (cleanup !== null) {
      push(Math.max(nowMs + 250, cleanup));
    }
  }

  // 2. Stuck starting / cancelling watchdog (ALL starting rows regardless of runtime_name!)
  const startingAt = sql
    .exec<{ t: number | null }>(
      `SELECT MIN(COALESCE(provision_started_at, created_at) + ?) as t
       FROM jobs WHERE status IN ('starting', 'cancelling')`,
      START_WATCHDOG_MS
    )
    .one().t;
  push(startingAt);

  // 3. Running watchdogs (hard deadline, 3m startup grace, 10m heartbeat watchdog)
  const runningRows = sql
    .exec<{
      started_at: number | null;
      last_heartbeat_at: number | null;
      max_runtime_sec: number;
      created_at: number;
    }>(
      `SELECT started_at, last_heartbeat_at, max_runtime_sec, created_at
       FROM jobs WHERE status = 'running'`
    )
    .toArray();
  for (const r of runningRows) {
    const start = r.started_at ?? r.created_at;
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

  // 4. Eligible queued provisioning (when auth_state = 'valid' and pool has free slot)
  if (authValid) {
    const occ = getPoolOccupancy(sql);
    const freePools: string[] = [];
    if (occ.gpu < caps.gpu) freePools.push("gpu");
    if (occ.cpu < caps.cpu) freePools.push("cpu");
    if (freePools.length > 0) {
      const placeholders = freePools.map(() => "?").join(", ");
      const nextProv = sql
        .exec<{ t: number | null }>(
          `SELECT MIN(COALESCE(j.next_provision_at, ?)) as t FROM jobs j
           WHERE j.status = 'queued'
             AND j.pool IN (${placeholders})
             AND (
               j.depends_on_job_id IS NULL
               OR EXISTS (
                 SELECT 1 FROM jobs p
                 WHERE p.id = j.depends_on_job_id AND p.status = 'completed'
               )
             )`,
          nowMs + 250,
          ...freePools
        )
        .one().t;
      if (nextProv !== null) {
        push(Math.max(nowMs + 250, nextProv));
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
  if (authRow && authRow.auth_state === "valid" && authRow.reauth_warned_at === null) {
    const day6RetryRow = sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'day6_retry_after' LIMIT 1`)
      .toArray()[0];
    const retryAfter = day6RetryRow ? Number(day6RetryRow.value) : 0;
    push(
      Math.max(
        nowMs + 250,
        Number.isFinite(retryAfter) ? retryAfter : 0,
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
