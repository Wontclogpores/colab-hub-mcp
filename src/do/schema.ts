import type { SqlStorageLike } from "../types";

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
  finished_at            INTEGER
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_cleanup ON jobs(runtime_cleanup_state, next_cleanup_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_pipeline ON jobs(pipeline_id, stage_index ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_depends ON jobs(depends_on_job_id);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);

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
`;

export function initSchema(sql: SqlStorageLike): void {
  sql.exec(SCHEMA_DDL);
}

export function appendJobLog(
  sql: SqlStorageLike,
  jobId: string,
  level: "info" | "warn" | "error",
  message: string,
  nowMs = Date.now()
): void {
  const truncated = message.length > 2000 ? message.slice(0, 2000) : message;
  sql.exec(
    `INSERT INTO job_logs (job_id, ts, level, message) VALUES (?, ?, ?, ?)`,
    jobId,
    nowMs,
    level,
    truncated
  );
  // Keep at most 100 latest entries per job
  sql.exec(
    `DELETE FROM job_logs
     WHERE job_id = ?
       AND id NOT IN (
         SELECT id FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 100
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
       AND runtime_cleanup_state IN ('none', 'deleted', 'leaked_alerted')
       AND finished_at IS NOT NULL
       AND finished_at < ?`,
    ninetyDaysAgo
  );
  sql.exec(
    `DELETE FROM pipelines WHERE id NOT IN (SELECT DISTINCT pipeline_id FROM jobs WHERE pipeline_id IS NOT NULL)`
  );
}
