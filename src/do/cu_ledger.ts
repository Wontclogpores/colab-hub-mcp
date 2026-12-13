import type { GpuProfile, JobRow, JobStatus, RuntimeSessionRow, SqlStorageLike } from "../types";
import type { TelegramClient } from "../telegram/client";
import { getComputePrefs, setComputePrefs } from "./compute_prefs";

export const CU_BASELINE_KEY = "cu_balance_baseline";
export const CU_DAILY_ALERT_STATE_KEY = "cu_daily_alert_last_date";

/**
 * Approximate Google Colab Pro Compute Units consumption rates per hour.
 */
export const CU_RATE_PER_HOUR: Record<GpuProfile, number> = {
  cpu: 0.08,
  cpu_highram: 0.14,
  t4: 1.96,
  t4_highmem: 2.09,
  l4: 4.82,
  l4_highmem: 5.04,
  g4: 9.5,
  a100: 13.08,
  a100_highmem: 13.45,
};

export interface CuBaseline {
  balance_cu: number;
  updated_at: number;
}

export interface CuLedgerEntry {
  id: string;
  name: string;
  recipe: string;
  gpu_profile: GpuProfile;
  status: JobStatus;
  duration_sec: number;
  estimated_cu: number;
  started_at: number;
  finished_at: number | null;
}

export interface CuUsageSummary {
  baseline: CuBaseline | null;
  used_since_baseline_cu: number;
  estimated_remaining_cu: number | null;
  used_today_cu: number;
  daily_cu_alert_threshold: number | null;
  used_7d_cu: number;
  used_30d_cu: number;
  total_all_time_cu: number;
  recent_entries: CuLedgerEntry[];
}

export interface DailyCuAlertResult {
  sent: boolean;
  reason: "disabled" | "below_threshold" | "already_sent_today" | "sent" | "telegram_failed";
  used_today_cu: number;
  threshold_cu: number | null;
  utc_date: string;
}

function getUtcDayBounds(nowMs: number): { utcDate: string; dayStartMs: number } {
  const d = new Date(nowMs);
  const utcDate = d.toISOString().slice(0, 10);
  const dayStartMs = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
  return { utcDate, dayStartMs };
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function estimateWindowCu(
  gpuProfile: GpuProfile,
  startedAt: number | null,
  finishedAt: number | null,
  windowStartMs: number,
  nowMs: number
): number {
  if (startedAt === null) return 0;
  const endMs = finishedAt ?? nowMs;
  const effectiveStart = Math.max(startedAt, windowStartMs);
  if (endMs <= effectiveStart) return 0;
  const rate = CU_RATE_PER_HOUR[gpuProfile] ?? 0;
  return round2(((endMs - effectiveStart) / 3_600_000) * rate);
}

/**
 * Estimates Compute Units consumed by a single job based on its GPU profile
 * and execution duration (`finished_at ?? nowMs - started_at`).
 */
export function estimateJobCu(
  job: Pick<JobRow, "gpu_profile" | "started_at" | "finished_at" | "status">,
  nowMs = Date.now()
): number {
  return estimateWindowCu(job.gpu_profile, job.started_at, job.finished_at, 0, nowMs);
}

/**
 * Estimates Compute Units consumed by a pooled runtime session from its
 * acquisition timestamp until release (or `nowMs` if still active).
 */
export function estimateRuntimeCu(
  gpuProfile: GpuProfile,
  acquiredAt: number,
  releasedAt: number | null,
  nowMs = Date.now()
): number {
  return estimateWindowCu(gpuProfile, acquiredAt, releasedAt, 0, nowMs);
}

export function getCuBaseline(sql: SqlStorageLike): CuBaseline | null {
  const row = sql
    .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = ? LIMIT 1`, CU_BASELINE_KEY)
    .toArray()[0];
  if (!row) return null;
  try {
    const parsed = JSON.parse(row.value) as Partial<CuBaseline>;
    if (
      typeof parsed.balance_cu === "number" &&
      Number.isFinite(parsed.balance_cu) &&
      typeof parsed.updated_at === "number" &&
      Number.isFinite(parsed.updated_at)
    ) {
      return { balance_cu: round2(parsed.balance_cu), updated_at: parsed.updated_at };
    }
  } catch {
    // ignore malformed json
  }
  return null;
}

export function setCuBaseline(
  sql: SqlStorageLike,
  balanceCu: number,
  nowMs = Date.now()
): CuBaseline {
  const normalized = round2(Math.max(0, balanceCu));
  const payload: CuBaseline = { balance_cu: normalized, updated_at: nowMs };
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    CU_BASELINE_KEY,
    JSON.stringify(payload),
    nowMs
  );
  return payload;
}

export function getDailyCuAlertThreshold(sql: SqlStorageLike): number | null {
  return getComputePrefs(sql).daily_cu_alert_threshold;
}

export function setDailyCuAlertThreshold(
  sql: SqlStorageLike,
  threshold: number | null,
  nowMs = Date.now()
): number | null {
  const saved = setComputePrefs(sql, { daily_cu_alert_threshold: threshold }, nowMs);
  return saved.daily_cu_alert_threshold;
}

/**
 * Estimates Compute Units consumed during the current UTC day across active/released
 * pooled runtime sessions and standalone jobs (deduplicated by `runtime_name`).
 */
export function getDailyCuUsage(sql: SqlStorageLike, nowMs = Date.now()): number {
  const { dayStartMs } = getUtcDayBounds(nowMs);
  const sessions = sql
    .exec<RuntimeSessionRow>(`SELECT * FROM runtime_sessions ORDER BY acquired_at DESC`)
    .toArray();
  const sessionRuntimeNames = new Set(sessions.map((s) => s.runtime_name));

  const rows = sql
    .exec<Pick<JobRow, "gpu_profile" | "runtime_name" | "started_at" | "finished_at">>(
      `SELECT gpu_profile, runtime_name, started_at, finished_at
       FROM jobs
       WHERE started_at IS NOT NULL`
    )
    .toArray();

  let usedToday = 0;
  for (const s of sessions) {
    usedToday += estimateWindowCu(s.gpu_profile, s.acquired_at, s.released_at, dayStartMs, nowMs);
  }
  for (const r of rows) {
    if (r.runtime_name && sessionRuntimeNames.has(r.runtime_name)) {
      continue;
    }
    usedToday += estimateWindowCu(r.gpu_profile, r.started_at, r.finished_at, dayStartMs, nowMs);
  }
  return round2(usedToday);
}

/**
 * Optional informational daily CU alert (disabled by default when `daily_cu_alert_threshold` is null).
 * Sends at most 1 informational Telegram notification per UTC day when daily CU usage exceeds
 * the configured threshold, WITHOUT blocking jobs or shutting down any GPU runtime.
 */
export async function maybeSendDailyCuAlert(
  sql: SqlStorageLike,
  tg: Pick<TelegramClient, "sendReply">,
  nowMs = Date.now()
): Promise<DailyCuAlertResult> {
  const { utcDate } = getUtcDayBounds(nowMs);
  const threshold = getDailyCuAlertThreshold(sql);
  if (threshold === null || threshold <= 0) {
    return {
      sent: false,
      reason: "disabled",
      used_today_cu: 0,
      threshold_cu: null,
      utc_date: utcDate,
    };
  }

  const lastRow = sql
    .exec<{ value: string }>(
      `SELECT value FROM tg_state WHERE key = ? LIMIT 1`,
      CU_DAILY_ALERT_STATE_KEY
    )
    .toArray()[0];

  const usedToday = getDailyCuUsage(sql, nowMs);

  if (lastRow?.value === utcDate) {
    return {
      sent: false,
      reason: "already_sent_today",
      used_today_cu: usedToday,
      threshold_cu: threshold,
      utc_date: utcDate,
    };
  }

  if (usedToday < threshold) {
    return {
      sent: false,
      reason: "below_threshold",
      used_today_cu: usedToday,
      threshold_cu: threshold,
      utc_date: utcDate,
    };
  }

  const msg = [
    `ℹ️ <b>Info Pemakaian CU Harian</b>`,
    `• Tanggal (UTC): <code>${utcDate}</code>`,
    `• Estimasi Pemakaian Hari Ini: <b>~${usedToday.toFixed(2)} CU</b>`,
    `• Ambang Notifikasi: <code>${threshold.toFixed(2)} CU</code>`,
    `<i>Notifikasi ini hanya bersifat informasi — runtime GPU dan antrean job tidak diblokir atau dimatikan.</i>`,
  ].join("\n");

  const res = await tg.sendReply(msg, undefined, { nowMs });
  if (!res.ok) {
    return {
      sent: false,
      reason: "telegram_failed",
      used_today_cu: usedToday,
      threshold_cu: threshold,
      utc_date: utcDate,
    };
  }

  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    CU_DAILY_ALERT_STATE_KEY,
    utcDate,
    nowMs
  );
  return {
    sent: true,
    reason: "sent",
    used_today_cu: usedToday,
    threshold_cu: threshold,
    utc_date: utcDate,
  };
}

/**
 * Aggregates CU usage rollups (since calibration, 7d, 30d, all-time) plus
 * the 10 most recent started/finished jobs from the `jobs` table.
 */
export function getCuUsageSummary(sql: SqlStorageLike, nowMs = Date.now()): CuUsageSummary {
  const baseline = getCuBaseline(sql);
  const dailyAlertThreshold = getDailyCuAlertThreshold(sql);
  const { dayStartMs } = getUtcDayBounds(nowMs);
  const sessions = sql
    .exec<RuntimeSessionRow>(
      `SELECT * FROM runtime_sessions ORDER BY acquired_at DESC`
    )
    .toArray();
  const sessionRuntimeNames = new Set(sessions.map((s) => s.runtime_name));

  const rows = sql
    .exec<
      Pick<
        JobRow,
        "id" | "name" | "recipe" | "gpu_profile" | "status" | "runtime_name" | "started_at" | "finished_at"
      >
    >(
      `SELECT id, name, recipe, gpu_profile, status, runtime_name, started_at, finished_at
       FROM jobs
       WHERE started_at IS NOT NULL
       ORDER BY COALESCE(finished_at, started_at) DESC, created_at DESC`
    )
    .toArray();

  const cut7d = nowMs - 7 * 86_400_000;
  const cut30d = nowMs - 30 * 86_400_000;

  let usedSinceBaseline = 0;
  let usedToday = 0;
  let used7d = 0;
  let used30d = 0;
  let totalAll = 0;

  for (const s of sessions) {
    totalAll += estimateWindowCu(s.gpu_profile, s.acquired_at, s.released_at, 0, nowMs);
    usedToday += estimateWindowCu(s.gpu_profile, s.acquired_at, s.released_at, dayStartMs, nowMs);
    used7d += estimateWindowCu(s.gpu_profile, s.acquired_at, s.released_at, cut7d, nowMs);
    used30d += estimateWindowCu(s.gpu_profile, s.acquired_at, s.released_at, cut30d, nowMs);
    if (baseline) {
      usedSinceBaseline += estimateWindowCu(
        s.gpu_profile,
        s.acquired_at,
        s.released_at,
        baseline.updated_at,
        nowMs
      );
    }
  }

  for (const r of rows) {
    if (r.runtime_name && sessionRuntimeNames.has(r.runtime_name)) {
      continue;
    }
    const totalJobCu = estimateJobCu(r, nowMs);
    totalAll += totalJobCu;
    usedToday += estimateWindowCu(r.gpu_profile, r.started_at, r.finished_at, dayStartMs, nowMs);
    used7d += estimateWindowCu(r.gpu_profile, r.started_at, r.finished_at, cut7d, nowMs);
    used30d += estimateWindowCu(r.gpu_profile, r.started_at, r.finished_at, cut30d, nowMs);
    if (baseline) {
      usedSinceBaseline += estimateWindowCu(
        r.gpu_profile,
        r.started_at,
        r.finished_at,
        baseline.updated_at,
        nowMs
      );
    }
  }

  const recent_entries: CuLedgerEntry[] = rows.slice(0, 10).map((r) => {
    const started = r.started_at!;
    const endMs = r.finished_at ?? nowMs;
    const durationSec = Math.max(0, Math.round((endMs - started) / 1000));
    return {
      id: r.id,
      name: r.name,
      recipe: r.recipe,
      gpu_profile: r.gpu_profile,
      status: r.status,
      duration_sec: durationSec,
      estimated_cu: estimateJobCu(r, nowMs),
      started_at: started,
      finished_at: r.finished_at,
    };
  });

  const usedBaselineRounded = round2(usedSinceBaseline);
  const estimatedRemaining = baseline
    ? round2(Math.max(0, baseline.balance_cu - usedBaselineRounded))
    : null;

  return {
    baseline,
    used_since_baseline_cu: usedBaselineRounded,
    estimated_remaining_cu: estimatedRemaining,
    used_today_cu: round2(usedToday),
    daily_cu_alert_threshold: dailyAlertThreshold,
    used_7d_cu: round2(used7d),
    used_30d_cu: round2(used30d),
    total_all_time_cu: round2(totalAll),
    recent_entries,
  };
}
