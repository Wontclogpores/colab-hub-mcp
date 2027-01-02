export const GPU_PROFILES = [
  "cpu",
  "cpu_highram",
  "t4",
  "t4_highmem",
  "l4",
  "l4_highmem",
  "g4",
  "a100",
  "a100_highmem",
] as const;
export type GpuProfile = (typeof GPU_PROFILES)[number];
export const LOCKABLE_CPU_PROFILES = ["cpu", "cpu_highram"] as const;
export type LockableCpuProfile = (typeof LOCKABLE_CPU_PROFILES)[number];
export const LOCKABLE_GPU_PROFILES = [
  "t4",
  "t4_highmem",
  "l4",
  "l4_highmem",
  "g4",
  "a100",
  "a100_highmem",
] as const;
export type LockableGpuProfile = (typeof LOCKABLE_GPU_PROFILES)[number];
export type LockableRuntimeProfile = LockableCpuProfile | LockableGpuProfile;
export type PoolType = "cpu" | "gpu";

export type JobStatus =
  | "queued"
  | "awaiting_auth"
  | "blocked_by_failure"
  | "starting"
  | "running"
  | "cancelling"
  | "completed"
  | "failed"
  | "timed_out"
  | "cancelled";

export type RuntimeRetentionMode = "persistent" | "ephemeral";

export type PreemptRecoveryMode = "none" | "rehunt_strict";

export interface RuntimeTelemetry {
  vram_used_mb?: number | null;
  vram_total_mb?: number | null;
  ram_used_gb?: number | null;
  ram_total_gb?: number | null;
  tmp_free_gb?: number | null;
}

export type ActiveRuntimeState =
  | "idle"
  | "busy"
  | "busy_probe"
  | "draining"
  | "pending_delete"
  | "leaked_alerted";

export type CleanupState =
  | "none"
  | "active"
  | "pending_delete"
  | "deleted"
  | "released_to_pool"
  | "leaked_alerted";

export type AuthState = "valid" | "expired";

export type RecipeZone = "media" | "docs" | "turats" | "ai";

export type TgActionType =
  | "menu_nav"
  | "job_action"
  | "inbox_select"
  | "quick_run_preview"
  | "quick_run_config"
  | "quick_run_confirm"
  | "stop_all_confirm"
  | "compute_pref_set"
  | "oauth_state"
  | "release_runtime_confirm"
  | "lock_gpu_select"
  | "lock_cpu_select"
  | "lock_checkin_keep"
  | "cleanup_unowned_and_retry";

export interface Env {
  ORCHESTRATOR: DurableObjectNamespace;

  // Worker secrets
  MCP_PATH_SECRET: string;
  ADMIN_SECRET: string;
  GOOGLE_CLIENT_ID: string;
  GOOGLE_CLIENT_SECRET: string;
  TELEGRAM_BOT_TOKEN: string;
  TELEGRAM_CHAT_ID: string;
  TELEGRAM_WEBHOOK_SECRET: string;
  HF_TOKEN?: string;
  SHAMELA_MCP_URL?: string;
  SHAMELA_MCP_TOKEN?: string;
  TURATH_MCP_URL?: string;
  TURATH_MCP_TOKEN?: string;
  GITHUB_TOKEN?: string;
  SENTRY_DSN?: string;
  SENTRY_COLAB_DSN?: string;

  // Cloudflare bindings
  CF_VERSION_METADATA?: { id: string; tag?: string };

  // Worker vars (wrangler.jsonc)
  RECIPE_REPO_RAW_URL: string;
  MAX_CONCURRENT_GPU: string;
  MAX_CONCURRENT_CPU: string;
  DEFAULT_MAX_RUNTIME_MINUTES: string;
  CACHE_HF_TO_DRIVE: string;
  IDLE_GPU_WARN_MINUTES?: string;
  IDLE_GPU_TTL_MINUTES?: string;
  LOCK_CHECKIN_INTERVAL_MINUTES?: string;
  LOCK_CHECKIN_GRACE_MINUTES?: string;
  OAUTH_DAY6_REMINDER_ENABLED?: string;
}

export interface SqlCursorLike<T = Record<string, unknown>> {
  toArray(): T[];
  one(): T;
  rowsWritten: number;
}

export interface SqlStorageLike {
  exec<T = Record<string, unknown>>(
    query: string,
    ...bindings: unknown[]
  ): SqlCursorLike<T>;
}

export type TxRunner = <T>(fn: () => T) => T;

export interface OAuthTokenRow {
  provider: string;
  access_token: string;
  refresh_token: string;
  expires_at: number;
  refresh_token_issued_at: number;
  auth_state: AuthState;
  reauth_warned_at: number | null;
  reauth_alerted_at: number | null;
  scopes: string;
  updated_at: number;
}

export interface DriveFolderRow {
  key: string;
  folder_id: string;
  updated_at: number;
}

export interface RuntimeSpecsCacheRow {
  id: string;
  specs_json: string;
  fetched_at: number;
}

export interface PipelineRow {
  id: string;
  name: string;
  total_stages: number;
  created_at: number;
}

export interface JobRow {
  id: string;
  pipeline_id: string | null;
  stage_index: number;
  depends_on_job_id: string | null;
  name: string;
  recipe: string;
  gpu_profile: GpuProfile;
  pool: PoolType;
  request_id: string;
  provision_attempts: number;
  provision_started_at: number | null;
  next_provision_at: number | null;
  runtime_name: string | null;
  runtime_cleanup_state: CleanupState;
  cleanup_attempts: number;
  next_cleanup_at: number | null;
  status: JobStatus;
  progress_pct: number | null;
  progress_msg: string | null;
  params_json: string;
  needs_hf_token: number;
  needs_shamela_creds: number;
  resume_from_checkpoint: number;
  drive_input: string | null;
  drive_inputs_json?: string | null;
  drive_output_folder: string;
  drive_output_folder_id: string | null;
  drive_output_url: string | null;
  summary_file_id: string | null;
  preview_chart_file_id: string | null;
  result_files_json: string | null;
  error_msg: string | null;
  job_secret_hash: string | null;
  max_runtime_sec: number;
  telegram_message_id: number | null;
  last_tg_edit_at: number | null;
  tg_notify_pending: number;
  tg_notify_attempts: number;
  next_tg_notify_at: number | null;
  tg_photo_pending: number;
  tg_photo_attempts: number;
  next_tg_photo_at: number | null;
  created_at: number;
  started_at: number | null;
  last_heartbeat_at: number | null;
  finished_at: number | null;
  phase?: string | null;
  cache_sync_stage?: string | null;
  cache_sync_bytes?: number | null;
  cache_sync_total_bytes?: number | null;
  cache_sync_throughput_mbps?: number | null;
  cache_sync_last_progress_at?: number | null;
}

export interface JobLogRow {
  id: number;
  job_id: string;
  ts: number;
  level: "info" | "warn" | "error";
  message: string;
}

export interface TgActionRow {
  token: string;
  action_type: TgActionType;
  payload_json: string;
  one_time: number;
  expires_at: number;
  created_at: number;
}

export interface ActiveRuntimeRow {
  runtime_name: string;
  gpu_profile: GpuProfile;
  pool: PoolType;
  state: ActiveRuntimeState;
  current_job_id: string | null;
  retention_mode: RuntimeRetentionMode;
  locked: number;
  acquired_at: number;
  last_active_at: number;
  last_verified_at: number | null;
  idle_warned_at: number | null;
  checkin_prompted_at: number | null;
  checkin_deadline_at: number | null;
  drain_until_at: number | null;
  cleanup_attempts: number;
  next_cleanup_at: number | null;
  vram_used_mb?: number | null;
  vram_total_mb?: number | null;
  ram_used_gb?: number | null;
  ram_total_gb?: number | null;
  tmp_free_gb?: number | null;
  last_telemetry_at?: number | null;
}

export interface RuntimeSessionRow {
  id: number;
  runtime_name: string;
  gpu_profile: GpuProfile;
  retention_mode: RuntimeRetentionMode;
  locked: number;
  acquired_at: number;
  released_at: number | null;
  release_reason: string | null;
}

export interface GpuLockRequest {
  profile: LockableGpuProfile;
  candidate_profiles?: LockableGpuProfile[];
  any_gpu?: boolean;
  request_id: string;
  requested_at: number;
  hunt_until?: number;
  unowned_alerted_at?: number;
  attempts: number;
  next_try_at: number;
}

export interface CpuLockRequest {
  profile: LockableCpuProfile;
  request_id: string;
  requested_at: number;
  hunt_until?: number;
  unowned_alerted_at?: number;
  attempts: number;
  next_try_at: number;
}

export interface ColabRuntimeInfo {
  name: string;
  gpu_profile?: GpuProfile;
  raw?: unknown;
}

export interface GpuProfileHealthEntry {
  cooldown_until: number;
  fail_streak: number;
  last_fail_at: number;
  last_ok_at: number;
}

export type GpuProfileHealthMap = Partial<Record<GpuProfile, GpuProfileHealthEntry>>;

export interface ResultFileMeta {
  name: string;
  size_bytes: number;
  drive_id: string;
  url: string;
}

export function profileToPool(profile: GpuProfile): PoolType {
  return profile === "cpu" || profile === "cpu_highram" ? "cpu" : "gpu";
}

export function isValidGpuProfile(value: string): value is GpuProfile {
  return (GPU_PROFILES as readonly string[]).includes(value);
}

export function isA100Profile(profile: GpuProfile): boolean {
  return profile === "a100" || profile === "a100_highmem";
}

export function isHighCostGpuProfile(profile: GpuProfile): boolean {
  return profile === "g4" || isA100Profile(profile);
}

export function isHighVramProfile(profile: GpuProfile): boolean {
  return (
    profile === "l4" ||
    profile === "l4_highmem" ||
    profile === "g4" ||
    profile === "a100" ||
    profile === "a100_highmem"
  );
}

const GPU_PROFILE_LABELS: Partial<Record<GpuProfile, string>> = {
  cpu_highram: "CPU-HR",
  t4_highmem: "T4-HM",
  l4_highmem: "L4-HM",
  a100_highmem: "A100-HM",
};

/**
 * Formats a GpuProfile into a compact UI label (e.g. "T4-HM", "CPU-HR").
 */
export function formatGpuProfileLabel(profile: GpuProfile): string {
  return GPU_PROFILE_LABELS[profile] ?? profile.toUpperCase();
}

export const TERMINAL_STATUSES: ReadonlySet<JobStatus> = new Set([
  "completed",
  "failed",
  "timed_out",
  "cancelled",
]);

export function isTerminalStatus(status: JobStatus): boolean {
  return TERMINAL_STATUSES.has(status);
}
