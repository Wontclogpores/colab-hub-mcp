import type { SqlStorageLike } from "../types";
import { reportWorkerEvent } from "../utils/sentry";

export const SCHEMA_DDL = `
CREATE TABLE IF NOT EXISTS oauth_tokens (
  provider                TEXT PRIMARY KEY,
  access_token            TEXT NOT NULL,
  refresh_token           TEXT NOT NULL,
  expires_at              INTEGER NOT NULL,
  refresh_token_issued_at INTEGER NOT NULL,
  auth_state              TEXT NOT NULL DEFAULT 'valid',
  reauth_warned_at        INTEGER,
  reauth_alerted_at       INTEGER,
  scopes                  TEXT NOT NULL,
  updated_at              INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS drive_folders (
  key        TEXT PRIMARY KEY,
  folder_id  TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_specs_cache (
  id         TEXT PRIMARY KEY,
  specs_json TEXT NOT NULL,
  fetched_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS pipelines (
  id           TEXT PRIMARY KEY,
  name         TEXT NOT NULL,
  total_stages INTEGER NOT NULL,
  created_at   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
  id                     TEXT PRIMARY KEY,
  pipeline_id            TEXT,
  stage_index            INTEGER NOT NULL DEFAULT 0,
  depends_on_job_id      TEXT,
  name                   TEXT NOT NULL,
  recipe                 TEXT NOT NULL,
  gpu_profile            TEXT NOT NULL,
  pool                   TEXT NOT NULL,
  request_id             TEXT NOT NULL,
  provision_attempts     INTEGER NOT NULL DEFAULT 0,
  provision_started_at   INTEGER,
  next_provision_at      INTEGER,
  runtime_name           TEXT,
  runtime_cleanup_state  TEXT NOT NULL DEFAULT 'none',
  cleanup_attempts       INTEGER NOT NULL DEFAULT 0,
  next_cleanup_at        INTEGER,
  status                 TEXT NOT NULL,
  progress_pct           INTEGER,
  progress_msg           TEXT,
  params_json            TEXT NOT NULL,
  needs_hf_token         INTEGER NOT NULL DEFAULT 0,
  needs_shamela_creds    INTEGER NOT NULL DEFAULT 0,
  resume_from_checkpoint INTEGER NOT NULL DEFAULT 0,
  drive_input            TEXT,
  drive_inputs_json      TEXT,
  drive_output_folder    TEXT NOT NULL,
  drive_output_folder_id TEXT,
  drive_output_url       TEXT,
  summary_file_id        TEXT,
  preview_chart_file_id  TEXT,
  result_files_json      TEXT,
  error_msg              TEXT,
  job_secret_hash        TEXT,
  max_runtime_sec        INTEGER NOT NULL,
  telegram_message_id    INTEGER,
  last_tg_edit_at        INTEGER,
  tg_notify_pending      INTEGER NOT NULL DEFAULT 0,
  tg_notify_attempts     INTEGER NOT NULL DEFAULT 0,
  next_tg_notify_at      INTEGER,
  tg_photo_pending       INTEGER NOT NULL DEFAULT 0,
  tg_photo_attempts      INTEGER NOT NULL DEFAULT 0,
  next_tg_photo_at       INTEGER,
  created_at             INTEGER NOT NULL,
  started_at             INTEGER,
  last_heartbeat_at      INTEGER,
  finished_at            INTEGER,
  phase                  TEXT,
  cache_sync_stage       TEXT,
  cache_sync_bytes       INTEGER,
  cache_sync_total_bytes INTEGER,
  cache_sync_throughput_mbps REAL,
  cache_sync_last_progress_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_cleanup ON jobs(runtime_cleanup_state, next_cleanup_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_pipeline ON jobs(pipeline_id, stage_index ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_depends ON jobs(depends_on_job_id);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_tg_notify ON jobs(next_tg_notify_at) WHERE tg_notify_pending = 1;
CREATE INDEX IF NOT EXISTS idx_jobs_tg_photo ON jobs(next_tg_photo_at) WHERE tg_photo_pending = 1;
CREATE INDEX IF NOT EXISTS idx_jobs_runtime_name ON jobs(runtime_name) WHERE runtime_name IS NOT NULL;

CREATE TABLE IF NOT EXISTS job_logs (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id  TEXT NOT NULL,
  ts      INTEGER NOT NULL,
  level   TEXT NOT NULL,
  message TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_job_logs_job_id ON job_logs(job_id, id DESC);

CREATE TABLE IF NOT EXISTS tg_state (
  key        TEXT PRIMARY KEY,
  value      TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tg_actions (
  token        TEXT PRIMARY KEY,
  action_type  TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  one_time     INTEGER NOT NULL DEFAULT 0,
  expires_at   INTEGER NOT NULL,
  created_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tg_actions_expires ON tg_actions(expires_at ASC);

CREATE TABLE IF NOT EXISTS active_runtimes (
  runtime_name        TEXT PRIMARY KEY,
  gpu_profile         TEXT NOT NULL,
  pool                TEXT NOT NULL,
  state               TEXT NOT NULL DEFAULT 'idle',
  current_job_id      TEXT,
  retention_mode      TEXT NOT NULL DEFAULT 'persistent',
  locked              INTEGER NOT NULL DEFAULT 0,
  acquired_at         INTEGER NOT NULL,
  last_active_at      INTEGER NOT NULL,
  last_verified_at    INTEGER,
  idle_warned_at      INTEGER,
  checkin_prompted_at INTEGER,
  checkin_deadline_at INTEGER,
  drain_until_at      INTEGER,
  cleanup_attempts    INTEGER NOT NULL DEFAULT 0,
  next_cleanup_at     INTEGER,
  vram_used_mb        INTEGER,
  vram_total_mb       INTEGER,
  ram_used_gb         REAL,
  ram_total_gb        REAL,
  tmp_free_gb         REAL,
  last_telemetry_at   INTEGER
);

CREATE INDEX IF NOT EXISTS idx_active_runtimes_state
  ON active_runtimes(state, pool, last_active_at ASC);

CREATE TABLE IF NOT EXISTS runtime_sessions (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  runtime_name   TEXT NOT NULL,
  gpu_profile    TEXT NOT NULL,
  retention_mode TEXT NOT NULL,
  locked         INTEGER NOT NULL DEFAULT 0,
  acquired_at    INTEGER NOT NULL,
  released_at    INTEGER,
  release_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_runtime_sessions_acquired
  ON runtime_sessions(acquired_at DESC);
`;

const SCHEMA_VERSION = "5";

const V3_MIGRATIONS: readonly string[] = [
  `ALTER TABLE jobs ADD COLUMN drive_inputs_json TEXT`,
  `ALTER TABLE active_runtimes ADD COLUMN vram_used_mb INTEGER`,
  `ALTER TABLE active_runtimes ADD COLUMN vram_total_mb INTEGER`,
  `ALTER TABLE active_runtimes ADD COLUMN ram_used_gb REAL`,
  `ALTER TABLE active_runtimes ADD COLUMN ram_total_gb REAL`,
  `ALTER TABLE active_runtimes ADD COLUMN tmp_free_gb REAL`,
  `ALTER TABLE active_runtimes ADD COLUMN last_telemetry_at INTEGER`,
];

const V4_MIGRATIONS: readonly string[] = [
  `ALTER TABLE jobs ADD COLUMN phase TEXT`,
  `ALTER TABLE jobs ADD COLUMN cache_sync_bytes INTEGER`,
  `ALTER TABLE jobs ADD COLUMN cache_sync_total_bytes INTEGER`,
  `ALTER TABLE jobs ADD COLUMN cache_sync_throughput_mbps REAL`,
  `ALTER TABLE jobs ADD COLUMN cache_sync_last_progress_at INTEGER`,
];

const V5_MIGRATIONS: readonly string[] = [
  `ALTER TABLE jobs ADD COLUMN cache_sync_stage TEXT`,
];

export function initSchema(sql: SqlStorageLike): void {
  try {
    const row = sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'schema_version' LIMIT 1`)
      .toArray()[0];
    if (row?.value === SCHEMA_VERSION) {
      return;
    }
  } catch {
    // Fresh DO database: tg_state table does not exist yet
  }
  sql.exec(SCHEMA_DDL);
  for (const ddl of [...V3_MIGRATIONS, ...V4_MIGRATIONS, ...V5_MIGRATIONS]) {
    try {
      sql.exec(ddl);
    } catch {
      // Column already exists on fresh DB or re-run migration
    }
  }
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('schema_version', ?, ?)`,
    SCHEMA_VERSION,
    Date.now()
  );
}

export function truncateHeadTail(text: string, maxLen: number, headLen = 400): string {
  if (text.length <= maxLen) return text;
  if (maxLen <= 64) return text.slice(-maxLen);
  const head = Math.min(headLen, Math.floor(maxLen * 0.25));
  const preliminaryOmitted = text.length - maxLen;
  const markerTemplate = `\n... [truncated ${preliminaryOmitted} chars] ...\n`;
  if (head + markerTemplate.length >= maxLen) {
    return text.slice(-maxLen);
  }
  const tailLen = maxLen - head - markerTemplate.length;
  const omitted = text.length - head - tailLen;
  const marker = `\n... [truncated ${omitted} chars] ...\n`;
  if (head + marker.length >= maxLen) {
    return text.slice(-maxLen);
  }
  const finalTailLen = maxLen - head - marker.length;
  return `${text.slice(0, head)}${marker}${text.slice(-finalTailLen)}`;
}

export function appendJobLog(
  sql: SqlStorageLike,
  jobId: string,
  level: "info" | "warn" | "error",
  message: string,
  nowMs = Date.now(),
  opts?: { skipSentry?: boolean }
): void {
  const truncated = truncateHeadTail(message, 4000, 400);
  sql.exec(
    `INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, ?, ?)`,
    jobId,
    nowMs,
    level,
    truncated
  );
  if (level === "error" && !opts?.skipSentry) {
    reportWorkerEvent(truncated, "error", { job_id: jobId, source: "job_log" });
  }
  // Keep at most 100 latest entries per job using idx_job_logs_job_id without materializing NOT IN list
  sql.exec(
    `DELETE FROM job_logs
     WHERE job_id = ?
       AND id <= (
         SELECT id FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 1 OFFSET 100
       )`,
    jobId,
    jobId
  );
}

export function pruneStorage(sql: SqlStorageLike, nowMs = Date.now()): void {
  sql.exec(`DELETE FROM tg_actions WHERE expires_at < ?`, nowMs);
  const ninetyDaysAgo = nowMs - 90 * 86_400_000;
  sql.exec(
    `DELETE FROM job_logs WHERE job_id IN (
       SELECT id FROM jobs
       WHERE status IN ('completed', 'failed', 'timed_out', 'cancelled')
         AND finished_at IS NOT NULL
         AND finished_at < ?
     )`,
    ninetyDaysAgo
  );
  sql.exec(
    `DELETE FROM jobs
     WHERE status IN ('completed', 'failed', 'timed_out', 'cancelled')
       AND runtime_cleanup_state IN ('none', 'deleted', 'leaked_alerted', 'released_to_pool')
       AND finished_at IS NOT NULL
       AND finished_at < ?`,
    ninetyDaysAgo
  );
  sql.exec(
    `DELETE FROM runtime_sessions
     WHERE released_at IS NOT NULL
       AND released_at < ?`,
    ninetyDaysAgo
  );
  sql.exec(
    `DELETE FROM pipelines WHERE id NOT IN (SELECT DISTINCT pipeline_id FROM jobs WHERE pipeline_id IS NOT NULL)`
  );
}
