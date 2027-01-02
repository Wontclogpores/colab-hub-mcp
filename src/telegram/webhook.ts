import type {
  Env,
  GpuProfile,
  JobLogRow,
  JobRow,
  RuntimeRetentionMode,
  SqlStorageLike,
  TxRunner,
} from "../types";
import {
  formatGpuProfileLabel,
  GPU_PROFILES,
  isHighCostGpuProfile,
  isValidGpuProfile,
} from "../types";
import { signReauthUrl, timingSafeEqualStr } from "../utils/crypto";
import {
  clearAllProfileCooldowns,
  clearProvisionCooldown,
  getAuthRow,
  getPoolOccupancy,
  isDay6ReminderEnabled,
  isGoogleAuthValid,
} from "../do/scheduler";
import {
  DEFAULT_ANY_GPU_HUNT_ORDER,
  formatDefaultGpuLabel,
  formatFallbackPolicyLabel,
  formatRetentionModeLabel,
  getComputePrefs,
  isValidDefaultGpuPref,
  isValidFallbackPolicy,
  isValidRetentionMode,
  setComputePrefs,
  type DefaultGpuPref,
  type FallbackPolicy,
} from "../do/compute_prefs";
import { CU_RATE_PER_HOUR, estimateRuntimeCu, getCuUsageSummary, setCuBaseline } from "../do/cu_ledger";
import {
  confirmLockedCheckinState,
  getCpuLockRequest,
  getGpuLockRequest,
  getLiveCpuRuntime,
  getLiveGpuRuntime,
  getLockCheckinIntervalMs,
  isLockableCpuProfile,
  isLockableGpuProfile,
  listActiveRuntimes,
  releaseRuntimesState,
  requestCpuLockState,
  requestGpuLockState,
  setCpuLockRequest,
  setGpuLockRequest,
  unlockAfterCurrentJobState,
  type LockableCpuProfile,
  type LockableGpuProfile,
} from "../do/runtime_pool";
import {
  cancelJobState,
  consumeOneTimeAction,
  createTgAction,
  enqueueSubmission,
  readTgAction,
  resumeJobState,
  stopAllJobsState,
} from "../do/state";
import { getRecipe, inferRecipeFromFilename, RECIPES } from "../recipes/registry";
import type { DriveFileItem } from "../drive/client";
import {
  escapeHtml,
  formatDuration,
  truncateLabel,
  type InlineButton,
  type TelegramClient,
} from "./client";

export interface InboxTrailEntry {
  id: string;
  name: string;
}

export interface TelegramWebhookDeps {
  sql: SqlStorageLike;
  tx: TxRunner;
  tg: TelegramClient;
  baseUrl: string;
  scheduleAlarm: () => void | Promise<void>;
  teardownPendingRuntimes?: () => Promise<void>;
  listInboxFiles?: (folderId?: string) => Promise<DriveFileItem[]>;
  readSummaryText?: (summaryFileId: string) => Promise<string>;
  fetchLiveLogTail?: (job: JobRow) => Promise<string | null>;
  getColabSubscription?: () => Promise<{ ok: boolean; tier?: string }>;
  getAvailableProfiles?: () => Promise<GpuProfile[]>;
  deleteColabRuntimes?: (names: string[]) => Promise<{ deleted: string[]; failed: string[] }>;
  nowMs?: number;
}

interface TgUpdate {
  message?: {
    message_id?: number;
    chat?: { id?: number | string };
    text?: string;
  };
  callback_query?: {
    id: string;
    data?: string;
    message?: {
      message_id?: number;
      chat?: { id?: number | string };
    };
  };
}

export const QUICK_RUN_TASK_LABELS: Record<string, string> = {
  ocr_pdf_to_drive: "📄 Salin Teks PDF",
  obsidian_vault_builder: "🗺️ Buat Vault Obsidian",
  audio_lecture_pipeline: "🎙️ Transkrip Audio",
  media_restore_upscale: "✨ Jernihkan Media",
  hyperframes_render: "🎬 Render Video HyperFrames",
  publish_document: "📖 Cetak PDF Rapi",
  data_crunch: "📊 Olah Data Tabel",
  shamela_bulk_export: "📚 Ambil Kitab",
  merge_corpora: "📚 Gabung Korpus",
  lab_morphology_semantics: "🔍 Teliti Kata Arab",
  lab_acoustic_phonetics: "🔊 Ukur Suara Arab",
  lab_arudh_stylometry: "✍️ Cek Syair Arab",
  query_semantic_index: "🔎 Cari Makna Kitab",
  lab_tashkil_pipeline: "✨ Harakati Kitab",
  lab_text_alignment: "🔗 Cek Intertekstual",
  lab_turats_network: "🕸️ Jejaring Tokoh",
  lab_diachronic_lexicon: "🧭 Geser Makna Arab",
  lab_nahwu_syntax_profiler: "📐 Profil Nahwu UD",
  lab_balaghah_rhetoric: "🎨 Lab Balaghah Arab",
  lab_comparative_semitic: "🧬 Komparasi Semitik",
  lab_tahqiq_stemma: "📜 Kolasi & Stemma Taḥqīq",
  lab_qiraat_phonology: "🎙️ Fonologi Qirāʾāt",
  lab_vllm_linguistic_miner: "⛏️ Tambang 'Ilal vLLM",
};

export function quickRunTaskLabel(recipe: string): string {
  return QUICK_RUN_TASK_LABELS[recipe] ?? recipe;
}

interface LiveGpuStatus {
  profile: GpuProfile;
  source: "running" | "starting";
}

function resolveLiveGpuStatus(sql: SqlStorageLike): LiveGpuStatus | null {
  const liveGpu = getLiveGpuRuntime(sql);
  if (liveGpu) return { profile: liveGpu.gpu_profile, source: "running" };
  const lockReq = getGpuLockRequest(sql);
  if (lockReq) return { profile: lockReq.profile, source: "starting" };
  return null;
}

function getQuickRunRecipes(): string[] {
  return RECIPES.filter((r) => r.runnable && r.quick_runnable !== false).map((r) => r.name);
}

function gpuButtonLabel(g: GpuProfile): string {
  return formatGpuProfileLabel(g);
}

const GPU_ARG_ALIASES: Record<string, string> = {
  "cpu-hr": "cpu_highram",
  cpuhr: "cpu_highram",
  cpu_highmem: "cpu_highram",
  "cpu-highmem": "cpu_highram",
  "cpu-highram": "cpu_highram",
  "t4-hm": "t4_highmem",
  t4hm: "t4_highmem",
  t4_hm: "t4_highmem",
  "t4-highmem": "t4_highmem",
  t4_highram: "t4_highmem",
  "t4-highram": "t4_highmem",
  "l4-hm": "l4_highmem",
  l4hm: "l4_highmem",
  l4_hm: "l4_highmem",
  "l4-highmem": "l4_highmem",
  l4_highram: "l4_highmem",
  "l4-highram": "l4_highmem",
  "a100-hm": "a100_highmem",
  a100hm: "a100_highmem",
  a100_hm: "a100_highmem",
  "a100-highmem": "a100_highmem",
  a100_highram: "a100_highmem",
  "a100-highram": "a100_highmem",
};

function normalizeGpuArg(raw: string): string {
  const lower = raw.trim().toLowerCase();
  return GPU_ARG_ALIASES[lower] ?? lower;
}

async function resolveUiProfileSet(deps: TelegramWebhookDeps): Promise<ReadonlySet<GpuProfile>> {
  if (deps.getAvailableProfiles) {
    try {
      const list = await deps.getAvailableProfiles();
      if (list.length > 0) return new Set(list);
    } catch {
      // fall back to static GPU_PROFILES
    }
  }
  return new Set(GPU_PROFILES);
}

function chunkButtons(buttons: InlineButton[], size: number): InlineButton[][] {
  const rows: InlineButton[][] = [];
  for (let i = 0; i < buttons.length; i += size) {
    rows.push(buttons.slice(i, i + size));
  }
  return rows;
}

const LOCK_CPU_ORDER: readonly LockableCpuProfile[] = ["cpu", "cpu_highram"];

const LOCK_CPU_HINTS: Record<LockableCpuProfile, string> = {
  cpu: "standar (~12 GB RAM), hemat untuk unduhan/korpus/dokumen",
  cpu_highram: "High-RAM (~51 GB RAM), cocok untuk olah data & korpus besar",
};

const LOCK_GPU_ORDER: readonly LockableGpuProfile[] = [
  "t4",
  "l4",
  "g4",
  "a100",
  "t4_highmem",
  "l4_highmem",
  "a100_highmem",
];

const LOCK_GPU_HINTS: Record<LockableGpuProfile, string> = {
  t4: "hemat, cocok untuk kerja standar",
  t4_highmem: "T4 + HighMem RAM",
  l4: "kencang & 24 GB VRAM",
  l4_highmem: "L4 + HighMem RAM",
  g4: "RTX PRO 6000 96 GB VRAM",
  a100: "sangat cepat, kuota cepat terpakai",
  a100_highmem: "A100 + HighMem RAM",
};

function formatOAuthStatus(
  sql: SqlStorageLike,
  nowMs: number,
  env?: Pick<Env, "OAUTH_DAY6_REMINDER_ENABLED">
): string {
  const auth = getAuthRow(sql);
  if (!auth) return "Belum terhubung ❌";
  if (auth.auth_state === "expired") return "Kedaluwarsa (Perlu Re-Auth) ⚠️";
  const elapsedDays = Math.max(1, Math.floor((nowMs - auth.refresh_token_issued_at) / 86_400_000) + 1);
  if (!isDay6ReminderEnabled(env)) {
    return `Aktif (${elapsedDays} hari) ✅`;
  }
  const days = Math.min(7, elapsedDays);
  return `Hari ke-${days}/7 ✅`;
}

const FOLDER_MIME = "application/vnd.google-apps.folder";
const INBOX_PAGE_SIZE = 10;
const INBOX_MAX_MULTI_SELECT = 20;

export interface QuickRunFileItem {
  file_id: string;
  name: string;
  mime_type?: string;
}

interface InboxSelectState {
  active: boolean;
  selected: QuickRunFileItem[];
}

function parseQuickRunFiles(raw: unknown): QuickRunFileItem[] {
  if (!Array.isArray(raw)) return [];
  const out: QuickRunFileItem[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    if (out.length >= INBOX_MAX_MULTI_SELECT) break;
    if (!item || typeof item !== "object") continue;
    const rec = item as { file_id?: unknown; id?: unknown; name?: unknown; mime_type?: unknown };
    const fid =
      typeof rec.file_id === "string"
        ? rec.file_id.trim()
        : typeof rec.id === "string"
          ? rec.id.trim()
          : "";
    const name = typeof rec.name === "string" ? rec.name : "";
    if (!fid || !name || seen.has(fid)) continue;
    seen.add(fid);
    out.push({
      file_id: fid,
      name,
      mime_type: typeof rec.mime_type === "string" ? rec.mime_type : undefined,
    });
  }
  return out;
}

function parseRecipeList(raw: unknown): string[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

function resolveQuickRunFiles(payload: {
  file_id?: unknown;
  name?: unknown;
  mime_type?: unknown;
  files?: unknown;
}): QuickRunFileItem[] {
  const parsed = parseQuickRunFiles(payload.files);
  if (parsed.length > 0) return parsed;
  const fid = typeof payload.file_id === "string" ? payload.file_id.trim() : "";
  const name = typeof payload.name === "string" ? payload.name : "";
  if (!fid) return [];
  return [
    {
      file_id: fid,
      name: name || fid,
      mime_type: typeof payload.mime_type === "string" ? payload.mime_type : undefined,
    },
  ];
}

function resolveQuickRunRecipes(payload: { recipe?: unknown; recipes?: unknown }): string[] {
  const parsed = parseRecipeList(payload.recipes);
  if (parsed !== undefined) return parsed;
  if (typeof payload.recipe === "string" && payload.recipe.trim()) {
    return [payload.recipe.trim()];
  }
  return [];
}

function formatQuickRunTargetSummary(files: QuickRunFileItem[]): {
  label: string;
  valueHtml: string;
} {
  if (files.length <= 1) {
    const f = files[0];
    const kind = f?.mime_type === FOLDER_MIME ? "Folder" : "File";
    return {
      label: kind,
      valueHtml: `<code>${escapeHtml(truncateLabel(f?.name ?? "-", 120))}</code>`,
    };
  }
  const previewNames = files
    .slice(0, 3)
    .map((f) => `<code>${escapeHtml(truncateLabel(f.name, 36))}</code>`)
    .join(", ");
  const moreSuffix = files.length > 3 ? ` +${files.length - 3} lainnya` : "";
  return {
    label: "Target",
    valueHtml: `<b>${files.length} item</b> (${previewNames}${moreSuffix})`,
  };
}

function deriveQuickRunTargetName(files: QuickRunFileItem[]): string {
  if (files.length === 0) return "Quick Run";
  if (files.length === 1) return files[0]!.name;
  const first = files[0]!.name.replace(/\.[^.]+$/, "").trim() || files[0]!.name;
  return `${truncateLabel(first, 32)} +${files.length - 1} item`;
}

function buildQuickRunStageParams(
  recipe: string,
  derivedVaultName: string
): Record<string, unknown> {
  if (recipe === "shamela_bulk_export") {
    return { source: "drive_dump" };
  }
  if (recipe === "obsidian_vault_builder") {
    return {
      vault_name: derivedVaultName,
      mode: "new",
      export_zip: true,
      rtl: true,
    };
  }
  return {};
}

function inferMultiFileDefaultRecipe(files: QuickRunFileItem[]): {
  recipe: string;
  gpu_profile: GpuProfile;
} {
  if (files.length === 0) return { recipe: "ocr_pdf_to_drive", gpu_profile: "t4" };
  if (files.length === 1) {
    return inferRecipeFromFilename(files[0]!.name, files[0]!.mime_type ?? "");
  }
  const allFolders = files.every((f) => f.mime_type === FOLDER_MIME);
  if (allFolders) {
    return { recipe: "merge_corpora", gpu_profile: "cpu" };
  }
  return inferRecipeFromFilename(files[0]!.name, files[0]!.mime_type ?? "");
}

function makeInboxSelectBtn(
  sql: SqlStorageLike,
  label: string,
  payload: Record<string, unknown>,
  nowMs: number
): InlineButton {
  const tok = createTgAction(sql, {
    action_type: "inbox_select",
    payload,
    one_time: false,
    ttl_ms: 3_600_000,
    nowMs,
  });
  return { text: truncateLabel(label, 48), callback_data: `a:${tok}` };
}

function parseInboxTrail(raw: unknown): InboxTrailEntry[] {
  if (!Array.isArray(raw)) return [];
  const out: InboxTrailEntry[] = [];
  for (const item of raw.slice(0, 12)) {
    if (
      item &&
      typeof item === "object" &&
      typeof (item as { id?: unknown }).id === "string" &&
      typeof (item as { name?: unknown }).name === "string"
    ) {
      const id = (item as { id: string }).id.trim();
      const name = (item as { name: string }).name;
      if (id) out.push({ id, name });
    }
  }
  return out;
}

function parsePageIndex(raw: unknown): number {
  return typeof raw === "number" && Number.isFinite(raw) ? Math.max(0, Math.floor(raw)) : 0;
}

function formatInboxPath(trail: InboxTrailEntry[]): string {
  if (trail.length === 0) return "Drive:/Colab-Hub/inbox/";
  const joined = trail.map((t) => t.name).join("/");
  if (joined.length <= 90) return `Drive:/Colab-Hub/inbox/${joined}/`;
  const last = trail[trail.length - 1]!.name;
  return `Drive:/Colab-Hub/inbox/.../${truncateLabel(last, 60)}/`;
}

function makeNavBtn(
  sql: SqlStorageLike,
  label: string,
  view: string,
  nowMs: number
): InlineButton {
  const tok = createTgAction(sql, {
    action_type: "menu_nav",
    payload: { view },
    one_time: false,
    ttl_ms: 86_400_000,
    nowMs,
  });
  return { text: truncateLabel(label, 48), callback_data: `a:${tok}` };
}

function makeInboxNavBtn(
  sql: SqlStorageLike,
  label: string,
  trail: InboxTrailEntry[],
  page: number,
  nowMs: number
): InlineButton {
  const tok = createTgAction(sql, {
    action_type: "menu_nav",
    payload: { view: "inbox", trail, page },
    one_time: false,
    ttl_ms: 3_600_000,
    nowMs,
  });
  return { text: truncateLabel(label, 48), callback_data: `a:${tok}` };
}

function formatRuntimeTelemetryBadge(rt: {
  vram_used_mb?: number | null;
  vram_total_mb?: number | null;
  ram_used_gb?: number | null;
  ram_total_gb?: number | null;
  tmp_free_gb?: number | null;
}): string {
  const parts: string[] = [];
  if (
    typeof rt.vram_used_mb === "number" &&
    typeof rt.vram_total_mb === "number" &&
    rt.vram_total_mb > 0
  ) {
    parts.push(`VRAM ${(rt.vram_used_mb / 1024).toFixed(1)}/${(rt.vram_total_mb / 1024).toFixed(1)} GB`);
  }
  if (
    typeof rt.ram_used_gb === "number" &&
    typeof rt.ram_total_gb === "number" &&
    rt.ram_total_gb > 0
  ) {
    parts.push(`RAM ${rt.ram_used_gb.toFixed(1)}/${rt.ram_total_gb.toFixed(1)} GB`);
  }
  if (typeof rt.tmp_free_gb === "number") {
    parts.push(`/tmp ${rt.tmp_free_gb.toFixed(1)} GB`);
  }
  return parts.length > 0 ? ` — ${parts.join(" · ")}` : "";
}

function formatActiveRuntimesLines(sql: SqlStorageLike, nowMs: number): string[] {
  const lines: string[] = [];
  const lockReq = getGpuLockRequest(sql);
  if (lockReq) {
    lines.push(`• ⏳ <b>Sedang menyalakan GPU ${gpuButtonLabel(lockReq.profile)}</b> untuk dikunci...`);
  }
  const cpuLockReq = getCpuLockRequest(sql);
  if (cpuLockReq) {
    lines.push(`• ⏳ <b>Sedang menyalakan CPU ${gpuButtonLabel(cpuLockReq.profile)}</b> untuk dikunci...`);
  }

  const runtimes = listActiveRuntimes(sql, [
    "idle",
    "busy",
    "busy_probe",
    "draining",
    "pending_delete",
  ]);
  for (const rt of runtimes) {
    const dur = formatDuration(rt.acquired_at, nowMs);
    const cu = estimateRuntimeCu(rt.gpu_profile, rt.acquired_at, nowMs, nowMs).toFixed(2);
    const gpuName = gpuButtonLabel(rt.gpu_profile);
    const telBadge = formatRuntimeTelemetryBadge(rt);
    if (rt.state === "pending_delete") {
      lines.push(`• 🔌 <b>${gpuName}</b> sedang dimatikan... (~${cu} CU)`);
    } else if (rt.locked === 1 && rt.pool === "cpu") {
      const statusText = rt.state === "busy" ? "sedang dipakai kerja" : "siap dipakai";
      lines.push(
        `• 🖥️🔒 <b>CPU ${gpuName} Terkunci</b> (${statusText}, permanen s/d dimatikan) • Nyala ${dur} (~${cu} CU)${telBadge}`
      );
    } else if (rt.locked === 1) {
      const statusText = rt.state === "busy" ? "sedang dipakai kerja" : "siap dipakai";
      lines.push(`• 🔒 <b>GPU ${gpuName} Terkunci</b> (${statusText}) • Nyala ${dur} (~${cu} CU)${telBadge}`);
    } else if (rt.state === "busy") {
      lines.push(`• ⚙️ <b>${gpuName}</b> sedang dipakai kerja • Nyala ${dur} (~${cu} CU)${telBadge}`);
    } else {
      lines.push(`• 🟢 <b>${gpuName} Stand-by</b> (siap pakai) • Nyala ${dur} (~${cu} CU)${telBadge}`);
    }
  }
  return lines;
}

async function renderMainMenu(
  env: Env,
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const occ = getPoolOccupancy(deps.sql);
  const queued = deps.sql
    .exec<{ c: number }>(`SELECT COUNT(*) as c FROM jobs WHERE status IN ('queued', 'awaiting_auth')`)
    .one().c;
  const authTxt = formatOAuthStatus(deps.sql, nowMs, env);
  const prefs = getComputePrefs(deps.sql);
  const rtLines = formatActiveRuntimesLines(deps.sql, nowMs);
  const liveGpu = getLiveGpuRuntime(deps.sql);
  const lockReq = getGpuLockRequest(deps.sql);
  const liveCpu = getLiveCpuRuntime(deps.sql);
  const cpuLockReq = getCpuLockRequest(deps.sql);

  const gpuLockSummary =
    liveGpu && liveGpu.locked === 1
      ? `🔒 <b>${gpuButtonLabel(liveGpu.gpu_profile)}</b> (${liveGpu.state === "busy" ? "sibuk" : "siap pakai"})`
      : lockReq
        ? `⏳ <b>Sedang mencari ${lockReq.any_gpu ? "GPU Apa Saja" : gpuButtonLabel(lockReq.profile)}</b>`
        : liveGpu
          ? `🟢 ${gpuButtonLabel(liveGpu.gpu_profile)} aktif (tidak dikunci)`
          : `⚪ Mati / Tidak terkunci`;

  const cpuLockSummary =
    liveCpu && liveCpu.locked === 1
      ? `🖥️🔒 <b>${gpuButtonLabel(liveCpu.gpu_profile)}</b> (${liveCpu.state === "busy" ? "sibuk" : "siap pakai"}, permanen)`
      : cpuLockReq
        ? `⏳ <b>Sedang menyalakan ${gpuButtonLabel(cpuLockReq.profile)}</b>`
        : liveCpu
          ? `🟢 ${gpuButtonLabel(liveCpu.gpu_profile)} aktif (tidak dikunci)`
          : `⚪ Mati / Tidak terkunci`;

  const textLines = [
    `🎛️ <b>Colab-Hub Control Center</b>`,
    `• Pemakaian Mesin: <b>GPU ${occ.gpu}/${env.MAX_CONCURRENT_GPU}</b> | <b>CPU ${occ.cpu}/${env.MAX_CONCURRENT_CPU}</b>`,
    `• Status GPU Lock: ${gpuLockSummary}`,
    `• Status CPU Lock: ${cpuLockSummary}`,
    ...rtLines,
    `• Antrian/Tertunda: <b>${queued}</b>`,
    `• Hardware: <b>${escapeHtml(formatDefaultGpuLabel(prefs.default_gpu))}</b> | Fallback: <b>${escapeHtml(formatFallbackPolicyLabel(prefs.fallback_policy))}</b>`,
    `• Mode Tahan GPU: <b>${escapeHtml(formatRetentionModeLabel(prefs.retention_mode))}</b>`,
    `• Google OAuth: ${authTxt}`,
  ];

  const keyboard = deps.tx<InlineButton[][]>(() => {
    const gpuControlRow: InlineButton[] = [];
    if (liveGpu && liveGpu.locked === 1) {
      const relTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { runtime_name: liveGpu.runtime_name, pool: "gpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      gpuControlRow.push({ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${relTok}` });
      gpuControlRow.push(makeNavBtn(deps.sql, "🔒 Status Kunci GPU", "lock_gpu", nowMs));
    } else if (liveGpu) {
      gpuControlRow.push(makeNavBtn(deps.sql, `🔒 Kunci ${gpuButtonLabel(liveGpu.gpu_profile)}`, "lock_gpu", nowMs));
      const relTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { runtime_name: liveGpu.runtime_name, pool: "gpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      gpuControlRow.push({ text: "🔌 Matikan GPU", callback_data: `a:${relTok}` });
    } else if (lockReq) {
      const relTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { pool: "gpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      gpuControlRow.push(makeNavBtn(deps.sql, "⏳ Cek Status Kunci", "lock_gpu", nowMs));
      gpuControlRow.push({ text: "❌ Batalkan Kunci", callback_data: `a:${relTok}` });
    } else {
      gpuControlRow.push(makeNavBtn(deps.sql, "🔒 Kunci GPU (T4/L4/G4/A100)", "lock_gpu", nowMs));
    }

    const cpuControlRow: InlineButton[] = [];
    if (liveCpu && liveCpu.locked === 1) {
      const relCpuTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { runtime_name: liveCpu.runtime_name, pool: "cpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      cpuControlRow.push({ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${relCpuTok}` });
      cpuControlRow.push(makeNavBtn(deps.sql, "🖥️ Status Kunci CPU", "lock_cpu", nowMs));
    } else if (liveCpu) {
      cpuControlRow.push(makeNavBtn(deps.sql, `🖥️ Kunci ${gpuButtonLabel(liveCpu.gpu_profile)}`, "lock_cpu", nowMs));
      const relCpuTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { runtime_name: liveCpu.runtime_name, pool: "cpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      cpuControlRow.push({ text: "🔌 Matikan CPU", callback_data: `a:${relCpuTok}` });
    } else if (cpuLockReq) {
      const relCpuTok = createTgAction(deps.sql, {
        action_type: "release_runtime_confirm",
        payload: { pool: "cpu" },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      cpuControlRow.push(makeNavBtn(deps.sql, "⏳ Status Kunci CPU", "lock_cpu", nowMs));
      cpuControlRow.push({ text: "❌ Batal Kunci CPU", callback_data: `a:${relCpuTok}` });
    } else {
      cpuControlRow.push(makeNavBtn(deps.sql, "🖥️ Lock CPU (Permanen)", "lock_cpu", nowMs));
    }

    return [
      gpuControlRow,
      cpuControlRow,
      [
        makeNavBtn(deps.sql, "📊 Job Aktif & Antrian", "active", nowMs),
        makeNavBtn(deps.sql, "📥 Inbox Quick Run", "inbox", nowMs),
      ],
      [
        makeNavBtn(deps.sql, "📚 Lab Turats (Zone 3)", "turats", nowMs),
        makeNavBtn(deps.sql, "🕒 Riwayat Terakhir", "history", nowMs),
      ],
      [
        makeNavBtn(deps.sql, "💳 Saldo & Riwayat CU", "cu", nowMs),
        makeNavBtn(deps.sql, "🎛️ GPU & Fallback", "gpu", nowMs),
      ],
      [
        makeNavBtn(deps.sql, "🔑 Status OAuth", "auth", nowMs),
        makeNavBtn(deps.sql, "🚨 STOP ALL GPUs", "stopall", nowMs),
      ],
    ];
  });

  await deps.tg.upsertMenuMessage(textLines.join("\n"), keyboard, { forceNew, nowMs });
}

async function renderTuratsLabPanel(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const turatsRecipes = RECIPES.filter((r) => r.zone === "turats" && r.runnable);
  const byName = new Map(turatsRecipes.map((r) => [r.name, r]));
  const corpusGroup = [
    "shamela_bulk_export",
    "merge_corpora",
    "lab_tashkil_pipeline",
    "query_semantic_index",
  ];
  const researchGroup = [
    "lab_morphology_semantics",
    "lab_acoustic_phonetics",
    "lab_arudh_stylometry",
    "lab_diachronic_lexicon",
    "lab_balaghah_rhetoric",
    "lab_nahwu_syntax_profiler",
    "lab_comparative_semitic",
    "lab_tahqiq_stemma",
    "lab_qiraat_phonology",
    "lab_vllm_linguistic_miner",
    "lab_text_alignment",
    "lab_turats_network",
  ];
  const mejaTags: Record<string, string> = {
    lab_morphology_semantics: "Meja A",
    lab_acoustic_phonetics: "Meja B",
    lab_arudh_stylometry: "Meja C",
    lab_diachronic_lexicon: "Meja E",
    lab_balaghah_rhetoric: "Meja F",
    lab_nahwu_syntax_profiler: "Meja G",
    lab_comparative_semitic: "Meja H",
    lab_tahqiq_stemma: "Meja I",
    lab_qiraat_phonology: "Meja J",
    lab_vllm_linguistic_miner: "Meja K",
  };
  const renderLine = (r: (typeof turatsRecipes)[number]): string => {
    const label = quickRunTaskLabel(r.name);
    const gpu = gpuButtonLabel(r.default_gpu_profile);
    const modeTag = r.quick_runnable === false ? "MCP / Parameter" : "Quick Run";
    const meja = mejaTags[r.name] ? `[${mejaTags[r.name]}] ` : "";
    return `• ${meja}<b>${escapeHtml(label)}</b> (<code>${escapeHtml(r.name)}</code>) — ${gpu} · <i>${modeTag}</i>`;
  };

  const lines: string[] = [
    `📚 <b>Lab Turats & Riset Arab (Zone 3 — ${turatsRecipes.length} Recipe)</b>`,
    `<i>Pilih korpus (.jsonl / folder kitab) lewat Inbox Quick Run, atau jalankan recipe berparameter via MCP.</i>`,
    ``,
    `<b>🗂️ Korpus, Tashkil & Pencarian</b>`,
  ];
  const shown = new Set<string>();
  for (const name of corpusGroup) {
    const r = byName.get(name);
    if (r) {
      lines.push(renderLine(r));
      shown.add(name);
    }
  }
  lines.push(``, `<b>🔬 Meja Riset Linguistik & Filologi</b>`);
  for (const name of researchGroup) {
    const r = byName.get(name);
    if (r) {
      lines.push(renderLine(r));
      shown.add(name);
    }
  }
  for (const r of turatsRecipes) {
    if (!shown.has(r.name)) {
      lines.push(renderLine(r));
    }
  }
  lines.push(
    ``,
    `<i>Tip: Meja E (<code>target_terms</code>), Meja H (<code>target_roots</code>), Meja I (<code>witness_labels</code>), Meja K (<code>task_preset</code>), &amp; <code>query_semantic_index</code> (<code>queries</code>) dipicu lewat MCP; Meja F, Meja G &amp; lainnya tersedia langsung di Inbox Quick Run.</i>`
  );
  const keyboard: InlineButton[][] = [
    [makeNavBtn(deps.sql, "📥 Pilih Korpus di Inbox", "inbox", nowMs)],
    [
      makeNavBtn(deps.sql, "📊 Job Aktif", "active", nowMs),
      makeNavBtn(deps.sql, "🏠 Menu Utama", "main", nowMs),
    ],
  ];
  await deps.tg.upsertMenuMessage(lines.join("\n"), keyboard, { forceNew, nowMs });
}

async function renderLockGpuPanel(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  const liveGpu = getLiveGpuRuntime(deps.sql);
  const lockReq = getGpuLockRequest(deps.sql);
  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }

  lines.push(`🔒 <b>Kunci GPU Khusus untuk Anda</b>`);

  const keyboard: InlineButton[][] = [];

  if (liveGpu && liveGpu.locked === 1) {
    const dur = formatDuration(liveGpu.acquired_at, nowMs);
    const cu = estimateRuntimeCu(liveGpu.gpu_profile, liveGpu.acquired_at, nowMs, nowMs).toFixed(2);
    const intervalMin = Math.round(getLockCheckinIntervalMs(liveGpu.gpu_profile) / 60_000);
    lines.push(
      `• Status: <b>Terkunci (${gpuButtonLabel(liveGpu.gpu_profile)})</b>`,
      `• Lama menyala: ${dur} (perkiraan ~${cu} CU)`,
      `• Pengaman kuota: jika menganggur ${intervalMin} menit, saya akan tanya "Masih dipakai?".`
    );
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: liveGpu.runtime_name },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${relTok}` }]);
  } else if (liveGpu) {
    const dur = formatDuration(liveGpu.acquired_at, nowMs);
    const gpuLbl = gpuButtonLabel(liveGpu.gpu_profile);
    lines.push(
      `• Saat ini sudah ada GPU <b>${gpuLbl}</b> yang sedang menyala (${dur}).`,
      `• Anda bisa langsung mengunci GPU ini, atau matikan dulu jika ingin ganti jenis lain.`
    );
    if (isLockableGpuProfile(liveGpu.gpu_profile)) {
      const lockSameTok = createTgAction(deps.sql, {
        action_type: "lock_gpu_select",
        payload: { gpu_profile: liveGpu.gpu_profile },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      keyboard.push([{ text: `🔒 Kunci ${gpuLbl} Sekarang`, callback_data: `a:${lockSameTok}` }]);
    }
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: liveGpu.runtime_name },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: `🔌 Matikan ${gpuLbl} Dulu`, callback_data: `a:${relTok}` }]);
  } else if (lockReq) {
    const huntLabel = lockReq.any_gpu
      ? `GPU Apa Saja (sedang coba ${gpuButtonLabel(lockReq.profile)})`
      : gpuButtonLabel(lockReq.profile);
    const remainMin =
      typeof lockReq.hunt_until === "number" && lockReq.hunt_until > nowMs
        ? Math.max(1, Math.round((lockReq.hunt_until - nowMs) / 60_000))
        : null;
    lines.push(
      `• 🎯 <b>Auto-Hunter Aktif:</b> ${huntLabel}`,
      `• Percobaan ke-${Math.max(1, lockReq.attempts + 1)}${remainMin !== null ? ` · sisa waktu berburu ~${remainMin} menit` : ""}`,
      `• Anda akan langsung mendapat pesan begitu GPU berhasil dikunci.`
    );
    const cancelTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { pool: "gpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: "🛑 Batalkan Perburuan", callback_data: `a:${cancelTok}` }]);
  } else {
    const availSet = await resolveUiProfileSet(deps);
    const availableLockables = LOCK_GPU_ORDER.filter((p) => availSet.has(p));
    lines.push(
      `Pilih <b>Buru GPU Apa Saja</b> (paling cepat dapat slot) atau pilih jenis GPU spesifik:`
    );
    for (const p of availableLockables) {
      lines.push(
        `• <b>${gpuButtonLabel(p)}</b> (~${CU_RATE_PER_HOUR[p].toFixed(2)} CU/jam) — ${LOCK_GPU_HINTS[p]}`
      );
    }
    lines.push(
      "",
      `<i>Auto-Hunter akan terus berburu otomatis di background (hingga 60 menit) sampai slot GPU terbuka lalu menguncinya.</i>`
    );
    const anyTok = createTgAction(deps.sql, {
      action_type: "lock_gpu_select",
      payload: { gpu_profile: "any" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: "🎯 Buru GPU Apa Saja (Cepat)", callback_data: `a:${anyTok}` }]);
    const lockButtons = availableLockables.map((p) => {
      const tok = createTgAction(deps.sql, {
        action_type: "lock_gpu_select",
        payload: { gpu_profile: p },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      return { text: `🔒 Kunci ${gpuButtonLabel(p)}`, callback_data: `a:${tok}` };
    });
    for (const row of chunkButtons(lockButtons, 3)) {
      keyboard.push(row);
    }
  }

  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(lines.join("\n"), keyboard, { forceNew, nowMs });
}

async function handleLockGpuSelection(
  deps: TelegramWebhookDeps,
  selection: LockableGpuProfile | "any",
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const anyGpu = selection === "any";
  const profile: LockableGpuProfile = anyGpu ? DEFAULT_ANY_GPU_HUNT_ORDER[0]! : selection;
  const profileLabel = anyGpu ? "GPU Apa Saja (Auto-Hunt)" : gpuButtonLabel(profile);
  if (!isGoogleAuthValid(deps.sql)) {
    const msg =
      `🔑 <b>Belum bisa mengunci ${profileLabel}</b>\n` +
      `Sambungan akun Google belum aktif atau sudah habis masa berlakunya. Silakan tekan /auth untuk login ulang dulu.`;
    if (forceNew) {
      await deps.tg.sendReply(msg, [[makeNavBtn(deps.sql, "🔑 Buka /auth", "auth", nowMs)]], { nowMs });
    } else {
      await deps.tg.upsertMenuMessage(
        msg,
        [[makeNavBtn(deps.sql, "🔑 Buka /auth", "auth", nowMs)]],
        { forceNew: false, nowMs }
      );
    }
    return;
  }

  const outcome = requestGpuLockState(deps.sql, deps.tx, profile, nowMs, {
    any_gpu: anyGpu,
    ...(anyGpu ? { candidate_profiles: [...DEFAULT_ANY_GPU_HUNT_ORDER] } : {}),
  });
  if (outcome.kind === "conflict") {
    const curLabel = gpuButtonLabel(outcome.activeRuntime.gpu_profile);
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: outcome.activeRuntime.runtime_name },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const text =
      `⚠️ <b>Sudah Ada GPU ${curLabel} yang Sedang Menyala</b>\n` +
      `Matikan GPU yang sekarang dulu sebelum mengunci <b>${profileLabel}</b>.`;
    const kb: InlineButton[][] = [
      [{ text: `🔌 Matikan ${curLabel} Sekarang`, callback_data: `a:${relTok}` }],
      [makeNavBtn(deps.sql, "⬅️ Kembali", "lock_gpu", nowMs)],
    ];
    if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
    else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
    return;
  }

  await deps.scheduleAlarm();

  if (outcome.kind === "locked_existing") {
    const lockedLabel = gpuButtonLabel(outcome.runtime.gpu_profile);
    const intervalMin = Math.round(getLockCheckinIntervalMs(outcome.runtime.gpu_profile) / 60_000);
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: outcome.runtime.runtime_name },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const text =
      `🔒 <b>GPU ${lockedLabel} Sekarang Terkunci untuk Anda!</b>\n` +
      `• GPU ini tidak akan dimatikan otomatis setelah pekerjaan selesai atau dibatalkan.\n` +
      `• Jika menganggur ${intervalMin} menit, saya akan mengirim pertanyaan "Masih dipakai?".`;
    const kb: InlineButton[][] = [
      [{ text: "🔓 Lepas & Matikan GPU", callback_data: `a:${relTok}` }],
      [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
    ];
    if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
    else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
    return;
  }

  const cancelTok = createTgAction(deps.sql, {
    action_type: "release_runtime_confirm",
    payload: { pool: "gpu" },
    one_time: true,
    ttl_ms: 86_400_000,
    nowMs,
  });
  const text = anyGpu
    ? `🎯 <b>Auto-Hunter Aktif: Berburu GPU Apa Saja...</b>\n` +
      `• Urutan prioritas: L4 → L4-HM → T4-HM → T4 (maks 60 menit).\n` +
      `• Anda akan langsung diberi tahu begitu slot terbuka & terkunci.`
    : `🎯 <b>Auto-Hunter Aktif: Mencari GPU ${profileLabel}...</b>\n` +
      `• Akan terus mencoba otomatis di background (maks 60 menit) sampai slot tersedia & terkunci.`;
  const kb: InlineButton[][] = [
    [{ text: "🛑 Batalkan Perburuan", callback_data: `a:${cancelTok}` }],
    [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
  ];
  if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
  else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
}

async function renderLockCpuPanel(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  const liveCpu = getLiveCpuRuntime(deps.sql);
  const cpuLockReq = getCpuLockRequest(deps.sql);
  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }

  lines.push(`🖥️ <b>Kunci Runtime CPU Permanen</b>`);

  const keyboard: InlineButton[][] = [];

  if (liveCpu && liveCpu.locked === 1) {
    const dur = formatDuration(liveCpu.acquired_at, nowMs);
    const cu = estimateRuntimeCu(liveCpu.gpu_profile, liveCpu.acquired_at, nowMs, nowMs).toFixed(2);
    lines.push(
      `• Status: <b>Terkunci (${gpuButtonLabel(liveCpu.gpu_profile)}) — Permanen</b>`,
      `• Kondisi: ${liveCpu.state === "busy" ? "sedang dipakai kerja" : "siap dipakai"}`,
      `• Lama menyala: ${dur} (perkiraan ~${cu} CU)`,
      `• Mode: Tidak akan auto-delete saat idle; tetap menyala &amp; dipakai ulang lintas job CPU sampai Anda mematikannya sendiri.`
    );
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: liveCpu.runtime_name, pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${relTok}` }]);
  } else if (liveCpu) {
    const dur = formatDuration(liveCpu.acquired_at, nowMs);
    const cpuLbl = gpuButtonLabel(liveCpu.gpu_profile);
    lines.push(
      `• Saat ini sudah ada runtime <b>${cpuLbl}</b> yang sedang menyala (${dur}).`,
      `• Anda bisa langsung mengunci CPU ini agar tetap hidup permanen, atau matikan dulu jika ingin ganti profil.`
    );
    if (isLockableCpuProfile(liveCpu.gpu_profile)) {
      const lockSameTok = createTgAction(deps.sql, {
        action_type: "lock_cpu_select",
        payload: { gpu_profile: liveCpu.gpu_profile },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      keyboard.push([{ text: `🖥️ Lock ${cpuLbl} Sekarang`, callback_data: `a:${lockSameTok}` }]);
    }
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: liveCpu.runtime_name, pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: `🔌 Matikan ${cpuLbl} Dulu`, callback_data: `a:${relTok}` }]);
  } else if (cpuLockReq) {
    const cpuLbl = gpuButtonLabel(cpuLockReq.profile);
    const remainMin =
      typeof cpuLockReq.hunt_until === "number" && cpuLockReq.hunt_until > nowMs
        ? Math.max(1, Math.round((cpuLockReq.hunt_until - nowMs) / 60_000))
        : null;
    lines.push(
      `• ⏳ <b>Sedang Menyalakan &amp; Mengunci:</b> ${cpuLbl}`,
      `• Percobaan ke-${Math.max(1, cpuLockReq.attempts + 1)}${remainMin !== null ? ` · sisa waktu tunggu ~${remainMin} menit` : ""}`,
      `• Anda akan langsung diberi tahu begitu runtime CPU berhasil terkunci.`
    );
    const cancelTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    keyboard.push([{ text: "🛑 Batalkan Kunci CPU", callback_data: `a:${cancelTok}` }]);
  } else {
    const availSet = await resolveUiProfileSet(deps);
    const availableCpus = LOCK_CPU_ORDER.filter((p) => availSet.has(p));
    lines.push(`Pilih profil CPU yang ingin dikunci secara permanen (independen dari GPU Lock):`);
    for (const p of availableCpus) {
      lines.push(
        `• <b>${gpuButtonLabel(p)}</b> (~${CU_RATE_PER_HOUR[p].toFixed(2)} CU/jam) — ${LOCK_CPU_HINTS[p]}`
      );
    }
    lines.push(
      "",
      `<i>Runtime CPU yang dikunci tetap hidup &amp; dipakai ulang lintas job CPU sampai Anda mematikannya sendiri (atau sesi diputus oleh server Google Colab).</i>`
    );
    const cpuBtns = availableCpus.map((p) => {
      const tok = createTgAction(deps.sql, {
        action_type: "lock_cpu_select",
        payload: { gpu_profile: p },
        one_time: true,
        ttl_ms: 86_400_000,
        nowMs,
      });
      const label = p === "cpu_highram" ? "🖥️ Lock CPU High-RAM" : "🖥️ Lock CPU";
      return { text: label, callback_data: `a:${tok}` };
    });
    for (const row of chunkButtons(cpuBtns, 2)) {
      keyboard.push(row);
    }
  }

  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(lines.join("\n"), keyboard, { forceNew, nowMs });
}

async function handleLockCpuSelection(
  deps: TelegramWebhookDeps,
  profile: LockableCpuProfile,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const profileLabel = gpuButtonLabel(profile);
  if (!isGoogleAuthValid(deps.sql)) {
    const msg =
      `🔑 <b>Belum bisa mengunci ${profileLabel}</b>\n` +
      `Sambungan akun Google belum aktif atau sudah habis masa berlakunya. Silakan tekan /auth untuk login ulang dulu.`;
    if (forceNew) {
      await deps.tg.sendReply(msg, [[makeNavBtn(deps.sql, "🔑 Buka /auth", "auth", nowMs)]], { nowMs });
    } else {
      await deps.tg.upsertMenuMessage(
        msg,
        [[makeNavBtn(deps.sql, "🔑 Buka /auth", "auth", nowMs)]],
        { forceNew: false, nowMs }
      );
    }
    return;
  }

  const outcome = requestCpuLockState(deps.sql, deps.tx, profile, nowMs);
  if (outcome.kind === "conflict") {
    const curLabel = gpuButtonLabel(outcome.activeRuntime.gpu_profile);
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: outcome.activeRuntime.runtime_name, pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const text =
      `⚠️ <b>Sudah Ada CPU ${curLabel} yang Sedang Menyala</b>\n` +
      `Matikan CPU yang sekarang dulu sebelum mengunci <b>${profileLabel}</b> (GPU Lock tidak terpengaruh).`;
    const kb: InlineButton[][] = [
      [{ text: `🔌 Matikan ${curLabel} Sekarang`, callback_data: `a:${relTok}` }],
      [makeNavBtn(deps.sql, "⬅️ Kembali", "lock_cpu", nowMs)],
    ];
    if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
    else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
    return;
  }

  await deps.scheduleAlarm();

  if (outcome.kind === "locked_existing") {
    const lockedLabel = gpuButtonLabel(outcome.runtime.gpu_profile);
    const relTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: outcome.runtime.runtime_name, pool: "cpu" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const text =
      `🖥️🔒 <b>Runtime ${lockedLabel} Sekarang Terkunci Permanen!</b>\n` +
      `• Runtime CPU ini akan dipakai ulang untuk job CPU berikutnya.\n` +
      `• Tidak akan dimatikan otomatis saat idle sampai Anda mematikannya sendiri.`;
    const kb: InlineButton[][] = [
      [{ text: "🔓 Lepas & Matikan CPU", callback_data: `a:${relTok}` }],
      [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
    ];
    if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
    else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
    return;
  }

  const cancelTok = createTgAction(deps.sql, {
    action_type: "release_runtime_confirm",
    payload: { pool: "cpu" },
    one_time: true,
    ttl_ms: 86_400_000,
    nowMs,
  });
  const text =
    `⏳ <b>Menyalakan &amp; Mengunci ${profileLabel}...</b>\n` +
    `• Anda akan langsung diberi tahu begitu runtime CPU aktif &amp; terkunci permanen.\n` +
    `• Pool GPU tetap terpisah dan tidak terpengaruh.`;
  const kb: InlineButton[][] = [
    [{ text: "🛑 Batalkan Kunci CPU", callback_data: `a:${cancelTok}` }],
    [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
  ];
  if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
  else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
}

async function handleReleaseRuntimeRequest(
  deps: TelegramWebhookDeps,
  opts: { runtime_name?: string; pool?: "gpu" | "cpu" | "all"; force?: boolean; mode?: string },
  forceNew: boolean,
  nowMs: number,
  clickedMessageId?: number
): Promise<void> {
  const menuRow = deps.sql
    .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'menu_message_id' LIMIT 1`)
    .toArray()[0];
  const menuMessageId = menuRow ? Number(menuRow.value) : null;
  const isExternalCard =
    typeof clickedMessageId === "number" &&
    Number.isFinite(clickedMessageId) &&
    clickedMessageId !== menuMessageId;

  const deliver = async (text: string, kb: InlineButton[][]): Promise<void> => {
    if (isExternalCard && typeof clickedMessageId === "number") {
      const edited = await deps.tg.editMessage(clickedMessageId, text, kb, nowMs);
      if (edited.ok) return;
    }
    if (forceNew) await deps.tg.sendReply(text, kb, { nowMs });
    else await deps.tg.upsertMenuMessage(text, kb, { forceNew: false, nowMs });
  };

  if (opts.mode === "after_job" && opts.runtime_name) {
    const res = unlockAfterCurrentJobState(deps.sql, deps.tx, opts.runtime_name);
    const kindLbl = res.runtime?.pool === "cpu" || opts.pool === "cpu" ? "CPU" : "GPU";
    const text = res.ok
      ? `🔓 <b>Kunci ${kindLbl} Dilepas</b>\n${kindLbl} akan tetap menyelesaikan pekerjaan yang sedang berjalan, lalu dimatikan otomatis setelah selesai.`
      : `ℹ️ Pekerjaan sudah selesai atau ${kindLbl} sudah dilepas sebelumnya.`;
    const kb: InlineButton[][] = [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]];
    await deliver(text, kb);
    return;
  }

  const rel = releaseRuntimesState(
    deps.sql,
    deps.tx,
    {
      runtime_name: opts.runtime_name,
      pool: opts.pool ?? "gpu",
      force: opts.force === true,
      reason: "manual_telegram",
      cancelBusyJob: (jobId) => {
        cancelJobState(deps.sql, deps.tx, jobId, nowMs, { forceDeleteRuntime: true });
      },
    },
    nowMs
  );

  if (!rel.ok) {
    const rt = (rel.busyRuntime ?? rel.lockedRuntime)!;
    const rtKindLbl = rt.pool === "cpu" ? "CPU" : "GPU";
    const afterJobTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: rt.runtime_name, pool: rt.pool, mode: "after_job" },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const forceTok = createTgAction(deps.sql, {
      action_type: "release_runtime_confirm",
      payload: { runtime_name: rt.runtime_name, pool: rt.pool, force: true },
      one_time: true,
      ttl_ms: 86_400_000,
      nowMs,
    });
    const text =
      `⚙️ <b>${rtKindLbl} ${gpuButtonLabel(rt.gpu_profile)} Sedang Dipakai Kerja</b>\n` +
      `Ada pekerjaan yang sedang berjalan (<code>${escapeHtml(rt.current_job_id ?? "-")}</code>). Pilih tindakan yang Anda mau:`;
    const kb: InlineButton[][] = [
      [{ text: "🔓 Lepas Kunci (Matikan Setelah Selesai)", callback_data: `a:${afterJobTok}` }],
      [{ text: "🛑 Hentikan Kerja & Matikan Sekarang", callback_data: `a:${forceTok}` }],
      [makeNavBtn(deps.sql, "❌ Batal", "main", nowMs)],
    ];
    await deliver(text, kb);
    return;
  }

  if (rel.released.length > 0 && deps.teardownPendingRuntimes) {
    await deps.teardownPendingRuntimes();
  }
  await deps.scheduleAlarm();

  const touchedGpu =
    rel.released.some((r) => r.pool === "gpu") ||
    Boolean(rel.cancelledLockProfile) ||
    (!opts.runtime_name && (opts.pool === undefined || opts.pool === "gpu" || opts.pool === "all"));
  const touchedCpu =
    rel.released.some((r) => r.pool === "cpu") ||
    Boolean(rel.cancelledCpuLockProfile) ||
    opts.pool === "cpu" ||
    opts.pool === "all";

  const cardsToClear: number[] = [];
  if (touchedGpu) {
    const lockCardRow = deps.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'last_lock_card_message_id' LIMIT 1`)
      .toArray()[0];
    const id = lockCardRow ? Number(lockCardRow.value) : null;
    if (id !== null) {
      deps.sql.exec(`DELETE FROM tg_state WHERE key = 'last_lock_card_message_id'`);
      if (Number.isFinite(id)) cardsToClear.push(id);
    }
  }
  if (touchedCpu) {
    const cpuCardRow = deps.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'last_cpu_lock_card_message_id' LIMIT 1`)
      .toArray()[0];
    const id = cpuCardRow ? Number(cpuCardRow.value) : null;
    if (id !== null) {
      deps.sql.exec(`DELETE FROM tg_state WHERE key = 'last_cpu_lock_card_message_id'`);
      if (Number.isFinite(id)) cardsToClear.push(id);
    }
  }

  let text: string;
  if (rel.released.length > 0) {
    const allCpu = rel.released.every((r) => r.pool === "cpu");
    const allGpu = rel.released.every((r) => r.pool === "gpu");
    const heading = allCpu
      ? "CPU Dimatikan"
      : allGpu
        ? "GPU Dimatikan"
        : "Runtime Dimatikan (GPU &amp; CPU)";
    const summaryLines = rel.released.map((r) => {
      const dur = formatDuration(r.acquired_at, nowMs);
      return `• <b>${gpuButtonLabel(r.gpu_profile)}</b>: nyala ${dur} (perkiraan ~${r.estimated_cu.toFixed(2)} CU)`;
    });
    text =
      `🔌 <b>${heading}</b>\n` +
      `${summaryLines.join("\n")}\n` +
      `Pemakaian kuota sudah dihentikan.`;
  } else if (rel.cancelledLockProfile && rel.cancelledCpuLockProfile) {
    text = `❌ Pencarian GPU <b>${gpuButtonLabel(rel.cancelledLockProfile)}</b> dan kunci CPU <b>${gpuButtonLabel(rel.cancelledCpuLockProfile)}</b> dibatalkan.`;
  } else if (rel.cancelledLockProfile) {
    text = `❌ Pencarian GPU <b>${gpuButtonLabel(rel.cancelledLockProfile)}</b> dibatalkan.`;
  } else if (rel.cancelledCpuLockProfile) {
    text = `❌ Permintaan kunci CPU <b>${gpuButtonLabel(rel.cancelledCpuLockProfile)}</b> dibatalkan.`;
  } else {
    text =
      opts.pool === "cpu"
        ? `ℹ️ Tidak ada runtime CPU yang sedang menyala.`
        : `ℹ️ Tidak ada GPU atau mesin yang sedang menyala.`;
  }

  const kb: InlineButton[][] = [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]];
  await deliver(text, kb);

  for (const cardId of cardsToClear) {
    if (cardId !== clickedMessageId && (forceNew || cardId !== menuMessageId)) {
      await deps.tg.clearMessageKeyboard(cardId, nowMs);
    }
  }
}

async function renderActiveJobs(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const rows = deps.sql
    .exec<JobRow>(
      `SELECT * FROM jobs
       WHERE status IN ('running', 'starting', 'cancelling', 'queued', 'awaiting_auth')
       ORDER BY created_at ASC LIMIT 8`
    )
    .toArray();

  const keyboard: InlineButton[][] = [];
  const rtLines = formatActiveRuntimesLines(deps.sql, nowMs);
  let text = `📊 <b>Job Aktif & Antrian (${rows.length})</b>\n`;
  if (rtLines.length > 0) {
    text += `\n${rtLines.join("\n")}\n`;
  }
  if (rows.length === 0) {
    text += `\n<i>Tidak ada job yang sedang berjalan atau antri.</i>`;
  } else {
    for (const j of rows) {
      const pct = typeof j.progress_pct === "number" ? ` [${j.progress_pct}%]` : "";
      text += `\n• <b>${escapeHtml(j.name)}</b> (<code>${j.id}</code>)\n  ${j.status}${pct} · ${escapeHtml(j.recipe)} @ ${gpuButtonLabel(j.gpu_profile)}`;
      const logTok = createTgAction(deps.sql, {
        action_type: "job_action",
        payload: { job_id: j.id, op: "logs" },
        one_time: false,
        ttl_ms: 86_400_000,
        nowMs,
      });
      const stopTok = createTgAction(deps.sql, {
        action_type: "job_action",
        payload: { job_id: j.id, op: "cancel" },
        one_time: false,
        ttl_ms: 86_400_000,
        nowMs,
      });
      keyboard.push([
        { text: truncateLabel(`📜 Log ${j.name}`, 24), callback_data: `a:${logTok}` },
        { text: truncateLabel(`🛑 Stop ${j.name}`, 24), callback_data: `a:${stopTok}` },
      ]);
    }
  }
  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderHistory(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const rows = deps.sql
    .exec<JobRow>(
      `SELECT * FROM jobs
       WHERE status IN ('completed', 'failed', 'timed_out', 'cancelled')
       ORDER BY COALESCE(finished_at, created_at) DESC LIMIT 5`
    )
    .toArray();

  const keyboard: InlineButton[][] = [];
  let text = `🕒 <b>Riwayat Terakhir (${rows.length})</b>\n`;
  if (rows.length === 0) {
    text += `\n<i>Belum ada riwayat job selesai.</i>`;
  } else {
    for (const j of rows) {
      const icon = j.status === "completed" ? "✅" : j.status === "cancelled" ? "🛑" : "❌";
      text += `\n${icon} <b>${escapeHtml(j.name)}</b> (<code>${j.id}</code>) · ${j.status}`;
      const rowBtns: InlineButton[] = [];
      if (j.drive_output_url) {
        rowBtns.push({ text: truncateLabel(`📂 ${j.name}`, 24), url: j.drive_output_url });
      }
      if (j.status !== "completed") {
        const resTok = createTgAction(deps.sql, {
          action_type: "job_action",
          payload: { job_id: j.id, op: "resume" },
          one_time: false,
          ttl_ms: 86_400_000,
          nowMs,
        });
        rowBtns.push({ text: "🔁 Resume", callback_data: `a:${resTok}` });
      }
      if (rowBtns.length > 0) keyboard.push(rowBtns);
    }
  }
  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

interface QuickRunPayload {
  file_id: string;
  name: string;
  mime_type?: string;
  files?: QuickRunFileItem[];
  recipe: string;
  recipes?: string[];
  multi_action?: boolean;
  gpu_profile: GpuProfile;
  gpu_overridden?: boolean;
  inbox_trail?: InboxTrailEntry[];
  inbox_page?: number;
}

async function renderInboxList(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  trail: InboxTrailEntry[] = [],
  page = 0,
  selectState?: InboxSelectState
): Promise<void> {
  if (!deps.listInboxFiles) {
    await deps.tg.upsertMenuMessage(
      `📥 <b>Inbox Quick Run</b>\n\n⚠️ Google Drive belum terhubung. Gunakan /auth terlebih dahulu.`,
      [[makeNavBtn(deps.sql, "🔑 Hubungkan Google OAuth", "auth", nowMs)]],
      { forceNew, nowMs }
    );
    return;
  }

  const currentFolder = trail.length > 0 ? trail[trail.length - 1]! : null;
  const pathLabel = formatInboxPath(trail);
  const selectActive = selectState?.active === true;
  const selectedItems = selectActive ? parseQuickRunFiles(selectState?.selected) : [];
  const selectedIdSet = new Set(selectedItems.map((s) => s.file_id));

  let files: DriveFileItem[];
  try {
    files = await deps.listInboxFiles(currentFolder?.id);
  } catch (err) {
    const errKeyboard: InlineButton[][] = [];
    if (trail.length > 0) {
      const parentName = trail.length > 1 ? trail[trail.length - 2]!.name : "Inbox";
      errKeyboard.push([
        makeInboxNavBtn(deps.sql, `⬅️ Kembali ke ${parentName}`, trail.slice(0, -1), 0, nowMs),
        makeNavBtn(deps.sql, "🏠 Menu Utama", "main", nowMs),
      ]);
    } else {
      errKeyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
    }
    await deps.tg.upsertMenuMessage(
      `📥 <b>Inbox Quick Run</b>\n\n❌ Gagal membaca <code>${escapeHtml(pathLabel)}</code>: ${escapeHtml(String(err).slice(0, 200))}`,
      errKeyboard,
      { forceNew, nowMs }
    );
    return;
  }

  const sorted = [
    ...files.filter((f) => f.mimeType === FOLDER_MIME),
    ...files.filter((f) => f.mimeType !== FOLDER_MIME),
  ];

  const keyboard: InlineButton[][] = [];
  let text = `📥 <b>Inbox Quick Run (${escapeHtml(pathLabel)})</b>\n`;
  if (sorted.length === 0) {
    text += currentFolder
      ? `\n<i>Folder ini kosong.</i>`
      : `\n<i>Inbox kosong. Upload PDF/audio/dataset ke folder Colab-Hub/inbox di Google Drive.</i>`;
  } else {
    const totalPages = Math.max(1, Math.ceil(sorted.length / INBOX_PAGE_SIZE));
    const safePage = Math.max(0, Math.min(page, totalPages - 1));
    const pageItems = sorted.slice(
      safePage * INBOX_PAGE_SIZE,
      (safePage + 1) * INBOX_PAGE_SIZE
    );
    if (selectActive) {
      text += `\n☑️ <b>Mode Pilih Banyak</b> — tap file/folder untuk pilih/batal (<b>${selectedItems.length}/${INBOX_MAX_MULTI_SELECT}</b> dipilih):`;
    } else {
      text += `\nPilih folder untuk dibuka atau file untuk dijalankan cepat:`;
    }
    if (totalPages > 1) {
      text += `\n<i>Halaman ${safePage + 1}/${totalPages} • ${sorted.length} item</i>`;
    }

    const prefs = getComputePrefs(deps.sql);
    const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
    for (const f of pageItems) {
      const isFolder = f.mimeType === FOLDER_MIME;
      if (selectActive) {
        const isPicked = selectedIdSet.has(f.id);
        const icon = isFolder ? "📁" : "📄";
        const mark = isPicked ? "☑️" : "⬜";
        keyboard.push([
          makeInboxSelectBtn(
            deps.sql,
            `${mark} ${icon} ${f.name}`,
            {
              op: "toggle",
              item: { file_id: f.id, name: f.name, mime_type: f.mimeType },
              trail,
              page: safePage,
              selected: selectedItems,
            },
            nowMs
          ),
        ]);
      } else if (isFolder) {
        keyboard.push([
          makeInboxNavBtn(
            deps.sql,
            `📁 ${f.name}`,
            [...trail, { id: f.id, name: f.name }],
            0,
            nowMs
          ),
        ]);
      } else {
        const inferred = inferRecipeFromFilename(f.name, f.mimeType);
        const initialGpu =
          liveGpuStatus?.profile ??
          (prefs.default_gpu !== "auto" ? prefs.default_gpu : inferred.gpu_profile);
        const tok = createTgAction(deps.sql, {
          action_type: "quick_run_preview",
          payload: {
            file_id: f.id,
            name: f.name,
            mime_type: f.mimeType,
            recipe: inferred.recipe,
            gpu_profile: initialGpu,
            inbox_trail: trail,
            inbox_page: safePage,
          },
          one_time: false,
          ttl_ms: 3_600_000,
          nowMs,
        });
        keyboard.push([{ text: truncateLabel(`📄 ${f.name}`, 48), callback_data: `a:${tok}` }]);
      }
    }

    if (totalPages > 1) {
      const pageRow: InlineButton[] = [];
      if (safePage > 0) {
        pageRow.push(
          selectActive
            ? makeInboxSelectBtn(
                deps.sql,
                "⬅️ Sebelumnya",
                { op: "page", trail, page: safePage - 1, selected: selectedItems },
                nowMs
              )
            : makeInboxNavBtn(deps.sql, "⬅️ Sebelumnya", trail, safePage - 1, nowMs)
        );
      }
      if (safePage + 1 < totalPages) {
        pageRow.push(
          selectActive
            ? makeInboxSelectBtn(
                deps.sql,
                "Berikutnya ➡️",
                { op: "page", trail, page: safePage + 1, selected: selectedItems },
                nowMs
              )
            : makeInboxNavBtn(deps.sql, "Berikutnya ➡️", trail, safePage + 1, nowMs)
        );
      }
      if (pageRow.length > 0) keyboard.push(pageRow);
    }

    if (selectActive) {
      if (selectedItems.length > 0) {
        const inferred = inferMultiFileDefaultRecipe(selectedItems);
        const initialGpu =
          liveGpuStatus?.profile ??
          (prefs.default_gpu !== "auto" ? prefs.default_gpu : inferred.gpu_profile);
        const first = selectedItems[0]!;
        const proceedTok = createTgAction(deps.sql, {
          action_type: "quick_run_preview",
          payload: {
            file_id: first.file_id,
            name: deriveQuickRunTargetName(selectedItems),
            mime_type: selectedItems.length === 1 ? first.mime_type : undefined,
            files: selectedItems,
            recipe: inferred.recipe,
            recipes: [inferred.recipe],
            gpu_profile: initialGpu,
            inbox_trail: trail,
            inbox_page: safePage,
          },
          one_time: false,
          ttl_ms: 3_600_000,
          nowMs,
        });
        keyboard.push([
          {
            text: `⚡ Lanjut Pilih Aksi (${selectedItems.length} item)`,
            callback_data: `a:${proceedTok}`,
          },
        ]);
      }

      const pageSelectItems: QuickRunFileItem[] = pageItems.map((f) => ({
        file_id: f.id,
        name: f.name,
        mime_type: f.mimeType,
      }));
      const allOnPageSelected =
        pageSelectItems.length > 0 && pageSelectItems.every((it) => selectedIdSet.has(it.file_id));
      const selectControlRow: InlineButton[] = [];
      if (!allOnPageSelected) {
        selectControlRow.push(
          makeInboxSelectBtn(
            deps.sql,
            "☑️ Pilih Halaman",
            {
              op: "select_page",
              page_items: pageSelectItems,
              trail,
              page: safePage,
              selected: selectedItems,
            },
            nowMs
          )
        );
      }
      if (selectedItems.length > 0) {
        selectControlRow.push(
          makeInboxSelectBtn(
            deps.sql,
            "🧹 Kosongkan",
            { op: "clear", trail, page: safePage, selected: [] },
            nowMs
          )
        );
      }
      selectControlRow.push(
        makeInboxSelectBtn(
          deps.sql,
          "❌ Batal Pilih",
          { op: "exit", trail, page: safePage, selected: [] },
          nowMs
        )
      );
      keyboard.push(selectControlRow);
    } else {
      const actionRow: InlineButton[] = [
        makeInboxSelectBtn(
          deps.sql,
          "☑️ Pilih Banyak",
          { op: "enter", trail, page: safePage, selected: [] },
          nowMs
        ),
      ];
      if (currentFolder) {
        const inferred = inferRecipeFromFilename(currentFolder.name, FOLDER_MIME);
        const initialGpu =
          liveGpuStatus?.profile ??
          (prefs.default_gpu !== "auto" ? prefs.default_gpu : inferred.gpu_profile);
        const runFolderTok = createTgAction(deps.sql, {
          action_type: "quick_run_preview",
          payload: {
            file_id: currentFolder.id,
            name: currentFolder.name,
            mime_type: FOLDER_MIME,
            recipe: inferred.recipe,
            gpu_profile: initialGpu,
            inbox_trail: trail,
            inbox_page: safePage,
          },
          one_time: false,
          ttl_ms: 3_600_000,
          nowMs,
        });
        actionRow.push({ text: "⚡ Jalankan Folder Ini", callback_data: `a:${runFolderTok}` });
      }
      keyboard.push(actionRow);
    }
  }

  if (trail.length > 0) {
    const parentName = trail.length > 1 ? trail[trail.length - 2]!.name : "Inbox";
    keyboard.push([
      makeInboxNavBtn(deps.sql, `⬅️ Kembali ke ${parentName}`, trail.slice(0, -1), 0, nowMs),
      makeNavBtn(deps.sql, "🏠 Menu Utama", "main", nowMs),
    ]);
  } else {
    keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  }
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderQuickRunPreview(
  deps: TelegramWebhookDeps,
  payload: QuickRunPayload,
  nowMs: number
): Promise<void> {
  const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
  const selectedFiles = resolveQuickRunFiles(payload);
  const multiAction = payload.multi_action === true;
  const selectedRecipes = resolveQuickRunRecipes(payload);
  const primaryRecipe = selectedRecipes[0] ?? payload.recipe;

  const effectivePayload: QuickRunPayload = {
    ...payload,
    file_id: selectedFiles[0]?.file_id ?? payload.file_id,
    name: selectedFiles.length > 1 ? deriveQuickRunTargetName(selectedFiles) : (selectedFiles[0]?.name ?? payload.name),
    mime_type: selectedFiles.length === 1 ? selectedFiles[0]?.mime_type : undefined,
    files: selectedFiles.length > 1 ? selectedFiles : undefined,
    recipe: primaryRecipe,
    recipes: multiAction ? selectedRecipes : selectedRecipes.length > 0 ? [primaryRecipe] : [],
    multi_action: multiAction,
    gpu_profile: liveGpuStatus ? liveGpuStatus.profile : payload.gpu_profile,
    gpu_overridden: liveGpuStatus ? false : payload.gpu_overridden === true,
  };

  const activeRecipes = multiAction
    ? selectedRecipes
    : primaryRecipe
      ? [primaryRecipe]
      : [];
  const invalidRecipes = activeRecipes.filter((r) => !getRecipe(r)?.runnable);
  const runnable = activeRecipes.length > 0 && invalidRecipes.length === 0;

  const wave2Notice =
    invalidRecipes.length > 0
      ? `\n⚠️ <b>Tugas belum aktif:</b> <code>${escapeHtml(invalidRecipes.join(", "))}</code> belum aktif. Pilih tugas lain di bawah.\n`
      : activeRecipes.length === 0
        ? `\n⚠️ <b>Belum ada aksi dipilih.</b> Tap minimal 1 aksi di bawah.\n`
        : "";

  const stageGpus: GpuProfile[] = activeRecipes.map((r) =>
    liveGpuStatus
      ? liveGpuStatus.profile
      : effectivePayload.gpu_overridden
        ? effectivePayload.gpu_profile
        : multiAction && activeRecipes.length > 1
          ? (getRecipe(r)?.default_gpu_profile ?? effectivePayload.gpu_profile)
          : effectivePayload.gpu_profile
  );
  const gpuLabel =
    multiAction && activeRecipes.length > 1 && !liveGpuStatus && !effectivePayload.gpu_overridden
      ? stageGpus.map((g) => gpuButtonLabel(g)).join(" → ")
      : gpuButtonLabel(effectivePayload.gpu_profile);
  const liveGpuHint = liveGpuStatus
    ? liveGpuStatus.source === "running"
      ? " <i>(pakai yang sudah menyala)</i>"
      : " <i>(pakai yang sedang dinyalakan)</i>"
    : "";
  const highCostProfiles = Array.from(new Set(stageGpus.filter((g) => isHighCostGpuProfile(g))));
  const highCostBanner =
    highCostProfiles.length > 0
      ? `\n⚠️ <b>HIGH COST (${highCostProfiles.map((g) => gpuButtonLabel(g)).join(", ")}):</b> Memakai Compute Units tinggi — pastikan benar-benar diperlukan!\n`
      : "";

  const targetSummary = formatQuickRunTargetSummary(selectedFiles);
  const taskLine = multiAction
    ? activeRecipes.length > 0
      ? `• Urutan Aksi (${activeRecipes.length}): <b>${activeRecipes
          .map((r, i) => `${i + 1}. ${escapeHtml(quickRunTaskLabel(r))}`)
          .join(" → ")}</b>\n<i>Tap tombol aksi untuk tambah/hapus dari urutan.</i>`
      : `• Urutan Aksi: <i>(kosong — tap aksi di bawah)</i>`
    : `• Tugas: <b>${escapeHtml(quickRunTaskLabel(primaryRecipe))}</b>`;

  const text =
    `⚡ <b>Pilih Tugas &amp; Jalankan</b>\n` +
    `• ${targetSummary.label}: ${targetSummary.valueHtml}\n` +
    `${taskLine}\n` +
    `• GPU: <b>${gpuLabel}</b>${liveGpuHint}` +
    wave2Notice +
    highCostBanner;

  const quickRecipes = getQuickRunRecipes();
  const taskButtons: InlineButton[] = quickRecipes.map((r) => {
    const tok = createTgAction(deps.sql, {
      action_type: "quick_run_config",
      payload: multiAction
        ? { ...effectivePayload, toggle_recipe: r }
        : { ...effectivePayload, set_recipe: r },
      one_time: false,
      ttl_ms: 900_000,
      nowMs,
    });
    const label = quickRunTaskLabel(r);
    if (multiAction) {
      const idx = activeRecipes.indexOf(r);
      const btnText = idx >= 0 ? `${idx + 1}. ${label}` : label;
      return { text: truncateLabel(btnText, 24), callback_data: `a:${tok}` };
    }
    return {
      text: truncateLabel(r === primaryRecipe ? `✓ ${label}` : label, 24),
      callback_data: `a:${tok}`,
    };
  });
  const keyboard: InlineButton[][] = chunkButtons(taskButtons, 2);

  const toggleMultiTok = createTgAction(deps.sql, {
    action_type: "quick_run_config",
    payload: { ...effectivePayload, toggle_multi_action: true },
    one_time: false,
    ttl_ms: 900_000,
    nowMs,
  });
  const multiRow: InlineButton[] = [
    {
      text: multiAction ? "🔗 Multi-Aksi Berurutan: ON" : "🔗 Multi-Aksi Berurutan: OFF",
      callback_data: `a:${toggleMultiTok}`,
    },
  ];
  if (multiAction && activeRecipes.length > 0) {
    const clearRecipesTok = createTgAction(deps.sql, {
      action_type: "quick_run_config",
      payload: { ...effectivePayload, clear_recipes: true },
      one_time: false,
      ttl_ms: 900_000,
      nowMs,
    });
    multiRow.push({ text: "🧹 Reset Aksi", callback_data: `a:${clearRecipesTok}` });
  }
  keyboard.push(multiRow);

  if (runnable) {
    const confirmTok = createTgAction(deps.sql, {
      action_type: "quick_run_confirm",
      payload: { ...effectivePayload, recipes: activeRecipes },
      one_time: true,
      ttl_ms: 900_000,
      nowMs,
    });
    const confirmLabel =
      activeRecipes.length > 1
        ? `✅ Konfirmasi Jalankan (${activeRecipes.length} Aksi Berurutan)`
        : "✅ Konfirmasi Jalankan";
    keyboard.push([{ text: confirmLabel, callback_data: `a:${confirmTok}` }]);
  }
  const backTrail = effectivePayload.inbox_trail ?? [];
  const backPage = effectivePayload.inbox_page ?? 0;
  if (liveGpuStatus) {
    keyboard.push([makeInboxNavBtn(deps.sql, "❌ Batal", backTrail, backPage, nowMs)]);
  } else {
    const cfgTok = createTgAction(deps.sql, {
      action_type: "quick_run_config",
      payload: { ...effectivePayload },
      one_time: false,
      ttl_ms: 900_000,
      nowMs,
    });
    keyboard.push([
      { text: "⚙️ Pilih GPU", callback_data: `a:${cfgTok}` },
      makeInboxNavBtn(deps.sql, "❌ Batal", backTrail, backPage, nowMs),
    ]);
  }
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew: false, nowMs });
}

async function renderQuickRunConfig(
  deps: TelegramWebhookDeps,
  payload: QuickRunPayload,
  nowMs: number
): Promise<void> {
  const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
  if (liveGpuStatus) {
    await renderQuickRunPreview(
      deps,
      { ...payload, gpu_profile: liveGpuStatus.profile, gpu_overridden: false },
      nowMs
    );
    return;
  }

  const selectedFiles = resolveQuickRunFiles(payload);
  const selectedRecipes = resolveQuickRunRecipes(payload);
  const targetSummary = formatQuickRunTargetSummary(selectedFiles);
  const taskSummary =
    selectedRecipes.length > 1
      ? selectedRecipes.map((r, i) => `${i + 1}. ${escapeHtml(quickRunTaskLabel(r))}`).join(" → ")
      : escapeHtml(quickRunTaskLabel(selectedRecipes[0] ?? payload.recipe));
  const text =
    `⚙️ <b>Pilih GPU untuk Quick Run</b>\n` +
    `• ${targetSummary.label}: ${targetSummary.valueHtml}\n` +
    `• Tugas: <b>${taskSummary}</b> • GPU: <b>${gpuButtonLabel(payload.gpu_profile)}</b>`;

  const availSet = await resolveUiProfileSet(deps);
  const rawGpuGroups: GpuProfile[][] = [
    ["cpu", "cpu_highram"],
    ["t4", "l4", "g4", "a100"],
    ["t4_highmem", "l4_highmem", "a100_highmem"],
  ];
  const gpuGroups = rawGpuGroups
    .map((group) => group.filter((g) => availSet.has(g)))
    .filter((group) => group.length > 0);
  const gpuRows: InlineButton[][] = gpuGroups.map((group) =>
    group.map((g) => {
      const tok = createTgAction(deps.sql, {
        action_type: "quick_run_config",
        payload: { ...payload, set_gpu: g },
        one_time: false,
        ttl_ms: 900_000,
        nowMs,
      });
      const lbl = gpuButtonLabel(g);
      return { text: g === payload.gpu_profile ? `✓ ${lbl}` : lbl, callback_data: `a:${tok}` };
    })
  );

  const backTok = createTgAction(deps.sql, {
    action_type: "quick_run_preview",
    payload: { ...payload },
    one_time: false,
    ttl_ms: 900_000,
    nowMs,
  });

  await deps.tg.upsertMenuMessage(
    text,
    [...gpuRows, [{ text: "⬅️ Kembali ke Konfirmasi", callback_data: `a:${backTok}` }]],
    { forceNew: false, nowMs }
  );
}

async function renderAuthStatus(
  env: Env,
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const link = await signReauthUrl(deps.baseUrl, env.ADMIN_SECRET, 3600, nowMs);
  const status = formatOAuthStatus(deps.sql, nowMs, env);
  const text =
    `🔑 <b>Status Google OAuth</b>\n` +
    `• Status: ${status}\n` +
    `• Link re-auth 1-klik berlaku 60 menit (menggunakan proteksi CSRF state).`;

  await deps.tg.upsertMenuMessage(
    text,
    [
      [{ text: "🔗 Login / Re-Auth Google (1-Klik)", url: link }],
      [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
    ],
    { forceNew, nowMs }
  );
}

async function renderCuDashboard(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  let tierText = "Belum terbaca (OAuth belum aktif / MCP offline)";
  if (deps.getColabSubscription) {
    try {
      const sub = await deps.getColabSubscription();
      if (sub.ok && sub.tier) {
        tierText = sub.tier;
      }
    } catch {
      // keep fallback text cleanly
    }
  }

  const summary = getCuUsageSummary(deps.sql, nowMs);
  const rtLines = formatActiveRuntimesLines(deps.sql, nowMs);
  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }
  lines.push(`💳 <b>Saldo &amp; Riwayat Compute Units (CU)</b>`);
  lines.push(`• Paket Colab: <b>${escapeHtml(tierText)}</b>`);
  for (const l of rtLines) {
    lines.push(l);
  }

  if (summary.baseline) {
    const calDate = new Date(summary.baseline.updated_at).toISOString().slice(0, 16).replace("T", " ") + " UTC";
    lines.push(
      `• Kalibrasi Awal: <b>${summary.baseline.balance_cu.toFixed(2)} CU</b> <i>(${calDate})</i>`
    );
    lines.push(`• Pemakaian Pasca-Kalibrasi: <code>-${summary.used_since_baseline_cu.toFixed(2)} CU</code>`);
    lines.push(
      `• Estimasi Sisa Saldo: <b>~${(summary.estimated_remaining_cu ?? 0).toFixed(2)} CU</b>`
    );
  } else {
    lines.push(
      `• Estimasi Sisa Saldo: <i>Belum dikalibrasi.</i> Kirim <code>/setcu &lt;angka&gt;</code> (mis. <code>/setcu 95.5</code> sesuai Colab → Resources).`
    );
  }

  lines.push(
    `• Pemakaian 7 Hari: <code>~${summary.used_7d_cu.toFixed(2)} CU</code> | 30 Hari: <code>~${summary.used_30d_cu.toFixed(2)} CU</code>`
  );

  const recent = summary.recent_entries.slice(0, 8);
  if (recent.length === 0) {
    lines.push("", `<i>Belum ada riwayat eksekusi job tercatat.</i>`);
  } else {
    lines.push("", `<b>Riwayat Pemakaian Terakhir (${recent.length}):</b>`);
    const iconMap: Record<string, string> = {
      completed: "✅",
      running: "⚙️",
      starting: "🚀",
      failed: "❌",
      timed_out: "⏱️",
      cancelled: "🛑",
    };
    for (const e of recent) {
      const icon = iconMap[e.status] ?? "•";
      const dur = formatDuration(e.started_at, e.finished_at ?? nowMs);
      lines.push(
        `• ${icon} <b>${escapeHtml(truncateLabel(e.name, 34))}</b> [${gpuButtonLabel(e.gpu_profile)} • ${dur}] → <code>~${e.estimated_cu.toFixed(2)} CU</code>`
      );
    }
  }

  lines.push(
    "",
    `<i>ℹ️ Colab MCP tidak menyediakan API angka saldo CU exact; estimasi dihitung dari durasi eksekusi × tarif profil GPU.</i>`
  );

  await deps.tg.upsertMenuMessage(
    lines.join("\n"),
    [
      [
        makeNavBtn(deps.sql, "🔄 Refresh", "cu", nowMs),
        makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs),
      ],
    ],
    { forceNew, nowMs }
  );
}

async function renderComputePrefs(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  const prefs = getComputePrefs(deps.sql);
  const availSet = await resolveUiProfileSet(deps);
  const rtLines = formatActiveRuntimesLines(deps.sql, nowMs);
  const makePrefBtn = (
    label: string,
    active: boolean,
    patch: {
      default_gpu?: DefaultGpuPref;
      fallback_policy?: FallbackPolicy;
      retention_mode?: RuntimeRetentionMode;
    }
  ): InlineButton => {
    const tok = createTgAction(deps.sql, {
      action_type: "compute_pref_set",
      payload: patch,
      one_time: false,
      ttl_ms: 86_400_000,
      nowMs,
    });
    return { text: truncateLabel(active ? `✓ ${label}` : label, 30), callback_data: `a:${tok}` };
  };

  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }
  lines.push(`🎛️ <b>Pengaturan GPU/CPU &amp; Fallback Otomatis</b>`);
  for (const l of rtLines) {
    lines.push(l);
  }
  const unavailableNote =
    prefs.default_gpu !== "auto" && !availSet.has(prefs.default_gpu)
      ? ` <i>(tidak tersedia di akun Colab saat ini)</i>`
      : "";
  lines.push(
    `• Default Hardware: <b>${escapeHtml(formatDefaultGpuLabel(prefs.default_gpu))}</b>${unavailableNote}`
  );
  lines.push(`• Mode Fallback: <b>${escapeHtml(formatFallbackPolicyLabel(prefs.fallback_policy))}</b>`);
  lines.push(`• Mode Tahan GPU: <b>${escapeHtml(formatRetentionModeLabel(prefs.retention_mode))}</b>`);
  lines.push(
    "",
    `<b>Prioritas:</b> Prompt eksplisit di Gemini <b>&gt;</b> Setting Telegram ini <b>&gt;</b> Default Recipe.`,
    `<b>Keamanan CU:</b> Fallback <b>hanya turun tingkat</b> (A100-HM → A100 → L4-HM → L4 → T4-HM → T4), tidak pernah auto-upgrade ke GPU lebih mahal.`,
    "",
    `<i>Tip cepat: ketik <code>/gpu t4</code>, <code>/gpu g4</code>, <code>/gpu t4-hm</code>, <code>/gpu strict</code>, atau <code>/kunci_gpu g4</code>.</i>`
  );

  const keyboard = deps.tx<InlineButton[][]>(() => {
    const cpuRow: InlineButton[] = [
      makePrefBtn("🤖 Auto", prefs.default_gpu === "auto", { default_gpu: "auto" }),
      ...(["cpu", "cpu_highram"] as GpuProfile[])
        .filter((g) => availSet.has(g))
        .map((g) => makePrefBtn(gpuButtonLabel(g), prefs.default_gpu === g, { default_gpu: g })),
    ];
    const stdGpuRow: InlineButton[] = (["t4", "l4", "g4", "a100"] as GpuProfile[])
      .filter((g) => availSet.has(g))
      .map((g) => makePrefBtn(gpuButtonLabel(g), prefs.default_gpu === g, { default_gpu: g }));
    const hmGpuRow: InlineButton[] = (["t4_highmem", "l4_highmem", "a100_highmem"] as GpuProfile[])
      .filter((g) => availSet.has(g))
      .map((g) => makePrefBtn(gpuButtonLabel(g), prefs.default_gpu === g, { default_gpu: g }));

    return [
      cpuRow,
      ...(stdGpuRow.length > 0 ? [stdGpuRow] : []),
      ...(hmGpuRow.length > 0 ? [hmGpuRow] : []),
      [
        makePrefBtn("⬇️ Smart GPU", prefs.fallback_policy === "smart_gpu", {
          fallback_policy: "smart_gpu",
        }),
        makePrefBtn("🔄 + CPU", prefs.fallback_policy === "step_down_cpu", {
          fallback_policy: "step_down_cpu",
        }),
        makePrefBtn("🔒 Strict", prefs.fallback_policy === "strict", {
          fallback_policy: "strict",
        }),
      ],
      [
        makePrefBtn("♻️ Tahan GPU", prefs.retention_mode === "persistent", {
          retention_mode: "persistent",
        }),
        makePrefBtn("⚡ Matikan Tiap Selesai", prefs.retention_mode === "ephemeral", {
          retention_mode: "ephemeral",
        }),
      ],
      [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
    ];
  });

  await deps.tg.upsertMenuMessage(lines.join("\n"), keyboard, { forceNew, nowMs });
}

async function renderStopAllConfirm(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const count = deps.sql
    .exec<{ c: number }>(
      `SELECT COUNT(*) as c FROM jobs WHERE status IN ('starting', 'running', 'queued', 'awaiting_auth')`
    )
    .one().c;
  const rtCount = listActiveRuntimes(deps.sql, ["idle", "busy", "draining"]).length;

  const confirmTok = createTgAction(deps.sql, {
    action_type: "stop_all_confirm",
    payload: { count, rtCount },
    one_time: true,
    ttl_ms: 900_000,
    nowMs,
  });

  const text =
    `🚨 <b>Konfirmasi STOP ALL GPUs</b>\n` +
    `Yakin hentikan semua <b>${count}</b> pekerjaan aktif/antrian dan matikan <b>${rtCount}</b> GPU/mesin yang menyala?`;

  await deps.tg.upsertMenuMessage(
    text,
    [
      [{ text: "🚨 YA, MATIKAN SEMUA", callback_data: `a:${confirmTok}` }],
      [makeNavBtn(deps.sql, "❌ Batal", "main", nowMs)],
    ],
    { forceNew, nowMs }
  );
}

export async function handleTelegramWebhook(
  req: Request,
  env: Env,
  deps: TelegramWebhookDeps
): Promise<Response> {
  const nowMs = deps.nowMs ?? Date.now();
  const secretHdr = req.headers.get("X-Telegram-Bot-Api-Secret-Token") ?? "";
  if (!(await timingSafeEqualStr(secretHdr, env.TELEGRAM_WEBHOOK_SECRET))) {
    return new Response("Unauthorized", { status: 401 });
  }

  let update: TgUpdate;
  try {
    update = (await req.json()) as TgUpdate;
  } catch {
    return new Response("OK", { status: 200 });
  }

  const chatId =
    update.message?.chat?.id ?? update.callback_query?.message?.chat?.id ?? null;
  if (chatId === null || String(chatId) !== String(env.TELEGRAM_CHAT_ID)) {
    // Silently ignore foreign chats
    return new Response("OK", { status: 200 });
  }

  try {
    if (update.message?.text) {
      const parts = update.message.text.trim().split(/\s+/);
      const cmd = (parts[0] ?? "").toLowerCase().split("@")[0] ?? "";
      if (cmd === "/menu" || cmd === "/start") {
        await renderMainMenu(env, deps, true, nowMs);
      } else if (cmd === "/kunci_gpu") {
        const arg1 = normalizeGpuArg(parts[1] ?? "");
        if (!arg1) {
          await renderLockGpuPanel(deps, true, nowMs);
        } else if (isLockableGpuProfile(arg1)) {
          const availSet = await resolveUiProfileSet(deps);
          if (!availSet.has(arg1)) {
            const availStr = LOCK_GPU_ORDER.filter((p) => availSet.has(p))
              .map((p) => `<code>${p}</code>`)
              .join(", ");
            await deps.tg.sendReply(
              `⚠️ GPU <b>${gpuButtonLabel(arg1)}</b> saat ini tidak tersedia di akun Colab Anda.\nPilihan tersedia: ${availStr}`,
              undefined,
              { nowMs }
            );
          } else {
            await handleLockGpuSelection(deps, arg1, true, nowMs);
          }
        } else {
          const availSet = await resolveUiProfileSet(deps);
          const availStr = LOCK_GPU_ORDER.filter((p) => availSet.has(p))
            .map((p) => `<code>${p}</code>`)
            .join(", ");
          await deps.tg.sendReply(
            `⚠️ Pilihan GPU tidak dikenal. Gunakan <code>/kunci_gpu</code> lalu pilih tombol, atau ketik: ${availStr}`,
            undefined,
            { nowMs }
          );
        }
      } else if (cmd === "/kunci_cpu") {
        const arg1 = normalizeGpuArg(parts[1] ?? "");
        if (!arg1) {
          await renderLockCpuPanel(deps, true, nowMs);
        } else if (isLockableCpuProfile(arg1)) {
          const availSet = await resolveUiProfileSet(deps);
          if (!availSet.has(arg1)) {
            const availStr = LOCK_CPU_ORDER.filter((p) => availSet.has(p))
              .map((p) => `<code>${p}</code>`)
              .join(", ");
            await deps.tg.sendReply(
              `⚠️ Runtime <b>${gpuButtonLabel(arg1)}</b> saat ini tidak tersedia di akun Colab Anda.\nPilihan tersedia: ${availStr}`,
              undefined,
              { nowMs }
            );
          } else {
            await handleLockCpuSelection(deps, arg1, true, nowMs);
          }
        } else {
          await deps.tg.sendReply(
            `⚠️ Pilihan CPU tidak dikenal. Gunakan <code>/kunci_cpu</code> lalu pilih tombol, atau ketik: <code>cpu</code>, <code>cpu_highram</code> (<code>cpu-hr</code>).`,
            undefined,
            { nowMs }
          );
        }
      } else if (cmd === "/lepas_cpu" || cmd === "/cpu_off") {
        const force = parts.some((p) => p.toLowerCase() === "force" || p.toLowerCase() === "paksa");
        await handleReleaseRuntimeRequest(deps, { pool: "cpu", force }, true, nowMs);
      } else if (cmd === "/lepas_gpu" || cmd === "/gpu_off") {
        const arg1 = (parts[1] ?? "").toLowerCase();
        const pool: "gpu" | "cpu" | "all" =
          arg1 === "all" || arg1 === "semua" ? "all" : arg1 === "cpu" ? "cpu" : "gpu";
        const force = parts.some((p) => p.toLowerCase() === "force" || p.toLowerCase() === "paksa");
        await handleReleaseRuntimeRequest(deps, { pool, force }, true, nowMs);
      } else if (cmd === "/status") {
        await renderActiveJobs(deps, true, nowMs);
      } else if (cmd === "/gpu") {
        const arg1 = (parts[1] ?? "").toLowerCase();
        const arg2 = (parts[2] ?? "").toLowerCase();
        if (!arg1) {
          await renderComputePrefs(deps, true, nowMs);
        } else if (isValidRetentionMode(arg1)) {
          const saved = setComputePrefs(deps.sql, { retention_mode: arg1 }, nowMs);
          await renderComputePrefs(
            deps,
            true,
            nowMs,
            `✅ <b>Mode Tahan GPU diubah ke:</b> ${escapeHtml(formatRetentionModeLabel(saved.retention_mode))}`
          );
        } else if (arg1 === "fallback" && isValidFallbackPolicy(arg2)) {
          const saved = setComputePrefs(deps.sql, { fallback_policy: arg2 }, nowMs);
          await renderComputePrefs(
            deps,
            true,
            nowMs,
            `✅ <b>Mode fallback diubah ke:</b> ${escapeHtml(formatFallbackPolicyLabel(saved.fallback_policy))}`
          );
        } else if (isValidFallbackPolicy(arg1)) {
          const saved = setComputePrefs(deps.sql, { fallback_policy: arg1 }, nowMs);
          await renderComputePrefs(
            deps,
            true,
            nowMs,
            `✅ <b>Mode fallback diubah ke:</b> ${escapeHtml(formatFallbackPolicyLabel(saved.fallback_policy))}`
          );
        } else {
          const normGpu = normalizeGpuArg(arg1);
          const availSet = await resolveUiProfileSet(deps);
          if (isValidDefaultGpuPref(normGpu)) {
            if (normGpu !== "auto" && !availSet.has(normGpu)) {
              const availStr = ["auto", ...GPU_PROFILES.filter((p) => availSet.has(p))]
                .map((p) => `<code>${p}</code>`)
                .join(", ");
              await deps.tg.sendReply(
                `⚠️ Hardware <b>${escapeHtml(formatDefaultGpuLabel(normGpu))}</b> saat ini tidak tersedia di akun Colab Anda.\nPilihan tersedia: ${availStr}`,
                undefined,
                { nowMs }
              );
            } else {
              const saved = setComputePrefs(deps.sql, { default_gpu: normGpu }, nowMs);
              await renderComputePrefs(
                deps,
                true,
                nowMs,
                `✅ <b>Default hardware diubah ke:</b> ${escapeHtml(formatDefaultGpuLabel(saved.default_gpu))}`
              );
            }
          } else {
            const availStr = ["auto", ...GPU_PROFILES.filter((p) => availSet.has(p))]
              .map((p) => `<code>${p}</code>`)
              .join(", ");
            await deps.tg.sendReply(
              `⚠️ <b>Argumen /gpu tidak dikenal.</b>\nPilihan hardware: ${availStr}\nPilihan fallback: <code>smart_gpu</code>, <code>step_down_cpu</code>, <code>strict</code>\nMode tahan GPU: <code>persistent</code>, <code>ephemeral</code>\nContoh: <code>/gpu t4_highmem</code> (atau <code>/gpu t4-hm</code>) atau <code>/gpu strict</code>`,
              undefined,
              { nowMs }
            );
          }
        }
      } else if (cmd === "/cu") {
        await renderCuDashboard(deps, true, nowMs);
      } else if (cmd === "/turats") {
        await renderTuratsLabPanel(deps, true, nowMs);
      } else if (cmd === "/setcu") {
        const rawArg = (parts[1] ?? "").replace(",", ".");
        const parsed = rawArg ? Number(rawArg) : Number.NaN;
        if (!rawArg || !Number.isFinite(parsed) || parsed < 0 || parsed > 10_000) {
          await deps.tg.sendReply(
            `⚠️ <b>Format kalibrasi tidak valid.</b>\nGunakan <code>/setcu &lt;angka&gt;</code> (0–10000).\nContoh: <code>/setcu 95.5</code>`,
            undefined,
            { nowMs }
          );
        } else {
          const saved = setCuBaseline(deps.sql, parsed, nowMs);
          await renderCuDashboard(
            deps,
            true,
            nowMs,
            `✅ <b>Kalibrasi saldo disimpan:</b> <code>${saved.balance_cu.toFixed(2)} CU</code>`
          );
        }
      } else if (cmd === "/inbox") {
        await renderInboxList(deps, true, nowMs);
      } else if (cmd === "/stopall") {
        await renderStopAllConfirm(deps, true, nowMs);
      } else if (cmd === "/auth") {
        await renderAuthStatus(env, deps, true, nowMs);
      }
      return new Response("OK", { status: 200 });
    }

    if (update.callback_query) {
      const cq = update.callback_query;
      const rawData = cq.data ?? "";
      if (!rawData.startsWith("a:")) {
        await deps.tg.answerCallbackQuery(cq.id, "Tombol tidak dikenal.");
        return new Response("OK", { status: 200 });
      }
      const token = rawData.slice(2);

      // Peek first to handle one_time atomically for confirm tokens
      const peek = readTgAction(deps.sql, token, nowMs);
      if (!peek) {
        // Distinguish already-consumed one-time vs expired cleanly
        await deps.tg.answerCallbackQuery(
          cq.id,
          "Tombol kedaluwarsa / Sudah diproses. Ketik /menu untuk refresh."
        );
        return new Response("OK", { status: 200 });
      }

      const payload = JSON.parse(peek.payload_json) as Record<string, unknown>;

      if (peek.action_type === "quick_run_confirm") {
        // Atomic double-tap defense + runnable Wave 1 guard inside ONE transactionSync
        const outcome = deps.tx(() => {
          const consumed = consumeOneTimeAction(
            deps.sql,
            deps.tx,
            token,
            "quick_run_confirm",
            nowMs
          );
          if (!consumed) return { kind: "duplicate" as const };
          const p = JSON.parse(consumed.payload_json) as {
            file_id?: string;
            name?: string;
            mime_type?: string;
            files?: QuickRunFileItem[];
            recipe?: string;
            recipes?: string[];
            multi_action?: boolean;
            gpu_profile: GpuProfile;
            gpu_overridden?: boolean;
          };
          const selectedFiles = resolveQuickRunFiles(p);
          if (selectedFiles.length === 0) {
            return { kind: "not_runnable" as const, recipe: "(tidak ada file)" };
          }
          const selectedRecipes = resolveQuickRunRecipes(p);
          if (selectedRecipes.length === 0) {
            return { kind: "not_runnable" as const, recipe: "(tidak ada aksi)" };
          }
          for (const r of selectedRecipes) {
            const def = getRecipe(r);
            if (!def || !def.runnable) {
              return { kind: "not_runnable" as const, recipe: r };
            }
          }

          const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
          const allPdfFiles =
            selectedFiles.length > 0 &&
            selectedFiles.every(
              (f) => f.mime_type !== FOLDER_MIME && f.name.toLowerCase().endsWith(".pdf")
            );
          const isAutoPdfToObsidian =
            selectedRecipes.length === 1 &&
            selectedRecipes[0] === "obsidian_vault_builder" &&
            allPdfFiles;
          const effectiveRecipes = isAutoPdfToObsidian
            ? ["ocr_pdf_to_drive", "obsidian_vault_builder"]
            : selectedRecipes;

          const targetName =
            selectedFiles.length === 1
              ? selectedFiles[0]!.name
              : deriveQuickRunTargetName(selectedFiles);
          const derivedVaultName =
            (selectedFiles[0]!.name.replace(/\.[^.]+$/, "").trim() || "ColabHub_Vault");
          const defaultMin = Number(env.DEFAULT_MAX_RUNTIME_MINUTES) || 90;

          const firstStageInput =
            selectedFiles.length === 1
              ? { drive_input: selectedFiles[0]!.file_id }
              : { drive_inputs: selectedFiles.map((f) => f.file_id) };

          if (effectiveRecipes.length === 1) {
            const r = effectiveRecipes[0]!;
            const effectiveGpu = liveGpuStatus?.profile ?? p.gpu_profile;
            const sub = enqueueSubmission(
              deps.sql,
              deps.tx,
              {
                name: targetName,
                recipe: r,
                gpu_profile: effectiveGpu,
                ...firstStageInput,
                params: buildQuickRunStageParams(r, derivedVaultName),
                default_max_runtime_minutes: defaultMin,
              },
              nowMs
            );
            return {
              kind: "ok" as const,
              result: sub,
              selectedFiles,
              effectiveRecipes,
              isAutoPdfToObsidian: false,
            };
          }

          const stages = effectiveRecipes.map((r, idx) => {
            const stageGpu =
              liveGpuStatus?.profile ??
              (p.gpu_overridden || isAutoPdfToObsidian
                ? p.gpu_profile
                : (getRecipe(r)?.default_gpu_profile ?? p.gpu_profile));
            const cleanTask =
              quickRunTaskLabel(r).replace(/^[^\p{L}\p{N}]+/u, "").trim() || r;
            const stageName = isAutoPdfToObsidian
              ? idx === 0
                ? `${targetName} (OCR)`
                : `${derivedVaultName} (Vault Obsidian)`
              : `${targetName} (${idx + 1}/${effectiveRecipes.length}: ${cleanTask})`;
            return {
              name: stageName,
              recipe: r,
              gpu_profile: stageGpu,
              ...(idx === 0 ? firstStageInput : { drive_input: "$PREV_OUTPUT" }),
              params: buildQuickRunStageParams(r, derivedVaultName),
            };
          });

          const pipelineName = isAutoPdfToObsidian
            ? `${derivedVaultName} → Vault Obsidian`
            : `${targetName} (${effectiveRecipes.length} Aksi Berurutan)`;

          const sub = enqueueSubmission(
            deps.sql,
            deps.tx,
            {
              name: pipelineName,
              stages,
              default_max_runtime_minutes: defaultMin,
            },
            nowMs
          );
          return {
            kind: "ok" as const,
            result: sub,
            selectedFiles,
            effectiveRecipes,
            isAutoPdfToObsidian,
          };
        });

        if (outcome.kind === "duplicate") {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        if (outcome.kind === "not_runnable") {
          await deps.tg.answerCallbackQuery(
            cq.id,
            `Recipe ${outcome.recipe} belum aktif di Wave 1. Pilih recipe Wave 1.`,
            true
          );
          return new Response("OK", { status: 200 });
        }

        await deps.scheduleAlarm();
        await deps.tg.answerCallbackQuery(
          cq.id,
          outcome.result.jobs.length > 1
            ? `Pipeline ${outcome.result.jobs.length} tahap masuk antrian!`
            : "Job masuk antrian!"
        );
        const j = outcome.result.jobs[0]!;
        const targetSummary = formatQuickRunTargetSummary(outcome.selectedFiles);
        const pipelineNote =
          outcome.result.jobs.length > 1
            ? outcome.isAutoPdfToObsidian
              ? `\n• Alur: <b>Pipeline ${outcome.result.jobs.length} tahap</b> (OCR PDF → Vault Obsidian)`
              : `\n• Alur: <b>Pipeline ${outcome.result.jobs.length} tahap berurutan</b> (${outcome.effectiveRecipes
                  .map((r, i) => `${i + 1}. ${escapeHtml(quickRunTaskLabel(r))}`)
                  .join(" → ")})`
            : "";
        const machineSummary =
          outcome.result.jobs.length > 1
            ? Array.from(new Set(outcome.result.jobs.map((job) => gpuButtonLabel(job.gpu_profile)))).join(" → ")
            : gpuButtonLabel(j.gpu_profile);
        await deps.tg.upsertMenuMessage(
          `✅ <b>Quick Run Dimulai!</b>\n• ${targetSummary.label}: ${targetSummary.valueHtml}\n• Job: <b>${escapeHtml(truncateLabel(j.name, 120))}</b> (<code>${j.id}</code>)\n• Tugas: <b>${escapeHtml(quickRunTaskLabel(j.recipe))}</b>${pipelineNote}\n• Mesin: <b>${machineSummary}</b>\n• Status: <code>${j.status}</code>`,
          [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]],
          { forceNew: false, nowMs }
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "stop_all_confirm") {
        const stopRes = deps.tx(() => {
          const consumed = consumeOneTimeAction(
            deps.sql,
            deps.tx,
            token,
            "stop_all_confirm",
            nowMs
          );
          if (!consumed) return null;
          return stopAllJobsState(deps.sql, deps.tx, nowMs);
        });

        if (!stopRes) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }

        await deps.scheduleAlarm();
        await deps.tg.answerCallbackQuery(cq.id, `Menghentikan ${stopRes.cancelled_count} job.`);
        await deps.tg.upsertMenuMessage(
          `🛑 <b>STOP ALL GPUs Dieksekusi</b>\n• Pekerjaan dihentikan: <b>${stopRes.cancelled_count}</b>\n• Tahap lanjutan ditahan: <b>${stopRes.blocked_downstream_count}</b>\n• GPU/mesin dimatikan: <b>${stopRes.released_runtimes_count}</b>`,
          [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]],
          { forceNew: false, nowMs }
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "lock_gpu_select") {
        const consumed = consumeOneTimeAction(
          deps.sql,
          deps.tx,
          token,
          "lock_gpu_select",
          nowMs
        );
        if (!consumed) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        const p = JSON.parse(consumed.payload_json) as { gpu_profile?: string };
        const rawSel = (p.gpu_profile ?? "").trim().toLowerCase();
        if (rawSel === "any") {
          await deps.tg.answerCallbackQuery(cq.id, "Memulai Auto-Hunter GPU apa saja...");
          await handleLockGpuSelection(deps, "any", false, nowMs);
          return new Response("OK", { status: 200 });
        }
        const profile = normalizeGpuArg(rawSel);
        if (!isLockableGpuProfile(profile)) {
          await deps.tg.answerCallbackQuery(cq.id, "Jenis GPU tidak valid.", true);
          return new Response("OK", { status: 200 });
        }
        await deps.tg.answerCallbackQuery(
          cq.id,
          `Memproses kunci GPU ${gpuButtonLabel(profile)}...`
        );
        await handleLockGpuSelection(deps, profile, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "lock_cpu_select") {
        const consumed = consumeOneTimeAction(
          deps.sql,
          deps.tx,
          token,
          "lock_cpu_select",
          nowMs
        );
        if (!consumed) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        const p = JSON.parse(consumed.payload_json) as { gpu_profile?: string };
        const profile = normalizeGpuArg(p.gpu_profile ?? "");
        if (!isLockableCpuProfile(profile)) {
          await deps.tg.answerCallbackQuery(cq.id, "Profil CPU tidak valid.", true);
          return new Response("OK", { status: 200 });
        }
        await deps.tg.answerCallbackQuery(
          cq.id,
          `Memproses kunci ${gpuButtonLabel(profile)}...`
        );
        await handleLockCpuSelection(deps, profile, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "cleanup_unowned_and_retry") {
        const consumed = consumeOneTimeAction(
          deps.sql,
          deps.tx,
          token,
          "cleanup_unowned_and_retry",
          nowMs
        );
        if (!consumed) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        const p = JSON.parse(consumed.payload_json) as { runtime_names?: string[] };
        const names = Array.isArray(p.runtime_names) ? p.runtime_names.filter(Boolean) : [];
        await deps.tg.answerCallbackQuery(cq.id, "Menghapus runtime nyasar & reset antrean...");
        const delRes = deps.deleteColabRuntimes
          ? await deps.deleteColabRuntimes(names)
          : { deleted: [], failed: names };
        clearProvisionCooldown(deps.sql);
        clearAllProfileCooldowns(deps.sql, nowMs);
        const pendingLock = getGpuLockRequest(deps.sql);
        if (pendingLock) {
          setGpuLockRequest(
            deps.sql,
            {
              ...pendingLock,
              next_try_at: nowMs,
              request_id: crypto.randomUUID(),
              unowned_alerted_at: undefined,
            },
            nowMs
          );
        }
        const pendingCpuLock = getCpuLockRequest(deps.sql);
        if (pendingCpuLock) {
          setCpuLockRequest(
            deps.sql,
            {
              ...pendingCpuLock,
              next_try_at: nowMs,
              request_id: crypto.randomUUID(),
              unowned_alerted_at: undefined,
            },
            nowMs
          );
        }
        deps.sql.exec(
          `UPDATE jobs SET next_provision_at = ? WHERE status = 'queued'`,
          nowMs
        );
        await deps.scheduleAlarm();
        await deps.tg.sendReply(
          `🧹 <b>Pembersihan Runtime Nyasar Selesai</b>\n` +
            `• Terhapus: <b>${delRes.deleted.length}</b>${delRes.failed.length > 0 ? ` · Gagal: <b>${delRes.failed.length}</b>` : ""}\n` +
            `• Cooldown direset &amp; percobaan GPU langsung dilanjutkan sekarang.`,
          undefined,
          { nowMs }
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "lock_checkin_keep") {
        const consumed = consumeOneTimeAction(
          deps.sql,
          deps.tx,
          token,
          "lock_checkin_keep",
          nowMs
        );
        if (!consumed) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        const p = JSON.parse(consumed.payload_json) as { runtime_name?: string };
        const res = p.runtime_name
          ? confirmLockedCheckinState(deps.sql, deps.tx, p.runtime_name, nowMs)
          : { ok: false };
        await deps.scheduleAlarm();
        if (res.ok && res.runtime) {
          const gpuName = gpuButtonLabel(res.runtime.gpu_profile);
          await deps.tg.answerCallbackQuery(cq.id, `Siap! GPU ${gpuName} tetap terkunci.`);
          await deps.tg.sendReply(
            `✅ <b>Siap! GPU ${gpuName} tetap terkunci untuk Anda.</b>`,
            undefined,
            { nowMs }
          );
        } else {
          await deps.tg.answerCallbackQuery(cq.id, "GPU sudah dimatikan atau terputus.");
        }
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "release_runtime_confirm") {
        const consumed = consumeOneTimeAction(
          deps.sql,
          deps.tx,
          token,
          "release_runtime_confirm",
          nowMs
        );
        if (!consumed) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        const p = JSON.parse(consumed.payload_json) as {
          runtime_name?: string;
          pool?: "gpu" | "cpu" | "all";
          force?: boolean;
          mode?: string;
        };
        await deps.tg.answerCallbackQuery(cq.id, "Memproses...");
        await handleReleaseRuntimeRequest(deps, p, false, nowMs, cq.message?.message_id);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "menu_nav") {
        const view = String(payload.view ?? "main");
        const trail = view === "inbox" ? parseInboxTrail(payload.trail) : [];
        const page = view === "inbox" ? parsePageIndex(payload.page) : 0;
        await deps.tg.answerCallbackQuery(
          cq.id,
          view === "inbox"
            ? trail.length > 0
              ? `⏳ Membuka ${truncateLabel(trail[trail.length - 1]!.name, 24)}...`
              : "⏳ Memuat Inbox..."
            : view === "cu"
              ? "⏳ Memuat Saldo CU..."
              : undefined
        );
        if (view === "active") await renderActiveJobs(deps, false, nowMs);
        else if (view === "inbox") await renderInboxList(deps, false, nowMs, trail, page);
        else if (view === "turats") await renderTuratsLabPanel(deps, false, nowMs);
        else if (view === "history") await renderHistory(deps, false, nowMs);
        else if (view === "cu") await renderCuDashboard(deps, false, nowMs);
        else if (view === "gpu") await renderComputePrefs(deps, false, nowMs);
        else if (view === "lock_gpu") await renderLockGpuPanel(deps, false, nowMs);
        else if (view === "lock_cpu") await renderLockCpuPanel(deps, false, nowMs);
        else if (view === "auth") await renderAuthStatus(env, deps, false, nowMs);
        else if (view === "stopall") await renderStopAllConfirm(deps, false, nowMs);
        else await renderMainMenu(env, deps, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "compute_pref_set") {
        const patch: Partial<{
          default_gpu: DefaultGpuPref;
          fallback_policy: FallbackPolicy;
          retention_mode: RuntimeRetentionMode;
        }> = {};
        if (isValidDefaultGpuPref(payload.default_gpu)) {
          patch.default_gpu = payload.default_gpu;
        }
        if (isValidFallbackPolicy(payload.fallback_policy)) {
          patch.fallback_policy = payload.fallback_policy;
        }
        if (isValidRetentionMode(payload.retention_mode)) {
          patch.retention_mode = payload.retention_mode;
        }
        setComputePrefs(deps.sql, patch, nowMs);
        await deps.tg.answerCallbackQuery(cq.id, "Pengaturan GPU/Fallback disimpan.");
        await renderComputePrefs(deps, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "inbox_select") {
        const op = String(payload.op ?? "enter");
        const trail = parseInboxTrail(payload.trail);
        const page = parsePageIndex(payload.page);
        let selected = parseQuickRunFiles(payload.selected);
        let toast: string | undefined;

        if (op === "exit") {
          await deps.tg.answerCallbackQuery(cq.id, "Mode pilih banyak ditutup.");
          await renderInboxList(deps, false, nowMs, trail, page);
          return new Response("OK", { status: 200 });
        }

        if (op === "enter") {
          toast = "Mode pilih banyak aktif.";
        } else if (op === "clear") {
          selected = [];
          toast = "Pilihan dikosongkan.";
        } else if (op === "toggle") {
          const items = parseQuickRunFiles([payload.item]);
          const item = items[0];
          if (item) {
            const exists = selected.some((s) => s.file_id === item.file_id);
            if (exists) {
              selected = selected.filter((s) => s.file_id !== item.file_id);
              toast = `Dihapus (${selected.length} dipilih)`;
            } else if (selected.length >= INBOX_MAX_MULTI_SELECT) {
              toast = `Maksimal ${INBOX_MAX_MULTI_SELECT} item dipilih.`;
            } else {
              selected = [...selected, item];
              toast = `Dipilih (${selected.length} item)`;
            }
          }
        } else if (op === "select_page") {
          const pageItems = parseQuickRunFiles(payload.page_items);
          const seen = new Set(selected.map((s) => s.file_id));
          const merged = [...selected];
          let capped = false;
          for (const it of pageItems) {
            if (seen.has(it.file_id)) continue;
            if (merged.length >= INBOX_MAX_MULTI_SELECT) {
              capped = true;
              break;
            }
            seen.add(it.file_id);
            merged.push(it);
          }
          selected = merged;
          toast = capped
            ? `Dipilih ${selected.length} item (batas maks ${INBOX_MAX_MULTI_SELECT}).`
            : `${selected.length} item dipilih.`;
        } else if (op === "page") {
          toast = `Halaman ${page + 1}...`;
        }

        await deps.tg.answerCallbackQuery(cq.id, toast);
        await renderInboxList(deps, false, nowMs, trail, page, {
          active: true,
          selected,
        });
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "quick_run_preview") {
        await deps.tg.answerCallbackQuery(cq.id);
        const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
        const fallbackGpu = isValidGpuProfile(String(payload.gpu_profile))
          ? (String(payload.gpu_profile) as GpuProfile)
          : "t4";
        const files = resolveQuickRunFiles(payload);
        const recipes = resolveQuickRunRecipes(payload);
        await renderQuickRunPreview(
          deps,
          {
            file_id: files[0]?.file_id ?? String(payload.file_id),
            name: files.length > 1 ? deriveQuickRunTargetName(files) : (files[0]?.name ?? String(payload.name)),
            mime_type: files.length === 1 ? files[0]?.mime_type : undefined,
            files: files.length > 1 ? files : undefined,
            recipe: recipes[0] ?? String(payload.recipe),
            recipes: recipes.length > 0 ? recipes : undefined,
            multi_action: payload.multi_action === true,
            gpu_profile: liveGpuStatus?.profile ?? fallbackGpu,
            gpu_overridden: liveGpuStatus ? false : payload.gpu_overridden === true,
            inbox_trail: parseInboxTrail(payload.inbox_trail),
            inbox_page: parsePageIndex(payload.inbox_page),
          },
          nowMs
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "quick_run_config") {
        const liveGpuStatus = resolveLiveGpuStatus(deps.sql);
        const files = resolveQuickRunFiles(payload);
        const prevMultiAction = payload.multi_action === true;
        const prevRecipes = resolveQuickRunRecipes(payload);
        const hasToggleMulti = payload.toggle_multi_action === true;
        const hasClearRecipes = payload.clear_recipes === true;
        const hasToggleRecipe = typeof payload.toggle_recipe === "string" && payload.toggle_recipe.trim().length > 0;
        const hasSetRecipe = typeof payload.set_recipe === "string" && payload.set_recipe.trim().length > 0;

        let nextMultiAction = hasToggleMulti ? !prevMultiAction : prevMultiAction;
        let nextRecipes = [...prevRecipes];
        let toast: string | undefined;

        if (hasToggleMulti) {
          if (nextMultiAction) {
            nextRecipes = prevRecipes.length > 0 ? prevRecipes : [String(payload.recipe)];
            toast = "Mode multi-aksi berurutan aktif.";
          } else {
            const first = prevRecipes[0] ?? String(payload.recipe);
            nextRecipes = first ? [first] : [];
            toast = "Mode aksi tunggal aktif.";
          }
        } else if (hasClearRecipes) {
          nextRecipes = [];
          toast = "Urutan aksi dikosongkan.";
        } else if (hasToggleRecipe) {
          const targetRecipe = String(payload.toggle_recipe).trim();
          nextMultiAction = true;
          if (nextRecipes.includes(targetRecipe)) {
            nextRecipes = nextRecipes.filter((r) => r !== targetRecipe);
            toast = `Aksi dihapus (${nextRecipes.length} tersisa)`;
          } else {
            nextRecipes = [...nextRecipes, targetRecipe];
            toast = `Aksi #${nextRecipes.length} ditambahkan`;
          }
        } else if (hasSetRecipe) {
          nextRecipes = [String(payload.set_recipe).trim()];
        }

        await deps.tg.answerCallbackQuery(cq.id, toast);

        const updatedRecipe = nextRecipes[0] ?? String(payload.recipe);
        const hasExplicitSetGpu =
          typeof payload.set_gpu === "string" && isValidGpuProfile(payload.set_gpu);
        const gpuOverridden = liveGpuStatus
          ? false
          : hasExplicitSetGpu
            ? true
            : payload.gpu_overridden === true;
        const fallbackGpu = isValidGpuProfile(String(payload.gpu_profile))
          ? (String(payload.gpu_profile) as GpuProfile)
          : "t4";
        const updatedGpu: GpuProfile = liveGpuStatus
          ? liveGpuStatus.profile
          : hasExplicitSetGpu
            ? (payload.set_gpu as GpuProfile)
            : (hasSetRecipe || hasToggleRecipe) && !gpuOverridden && updatedRecipe
              ? (getRecipe(updatedRecipe)?.default_gpu_profile ?? fallbackGpu)
              : fallbackGpu;

        const nextPayload: QuickRunPayload = {
          file_id: files[0]?.file_id ?? String(payload.file_id),
          name: files.length > 1 ? deriveQuickRunTargetName(files) : (files[0]?.name ?? String(payload.name)),
          mime_type: files.length === 1 ? files[0]?.mime_type : undefined,
          files: files.length > 1 ? files : undefined,
          recipe: updatedRecipe,
          recipes: nextRecipes,
          multi_action: nextMultiAction,
          gpu_profile: updatedGpu,
          gpu_overridden: gpuOverridden,
          inbox_trail: parseInboxTrail(payload.inbox_trail),
          inbox_page: parsePageIndex(payload.inbox_page),
        };

        if (
          liveGpuStatus ||
          payload.set_gpu ||
          hasSetRecipe ||
          hasToggleRecipe ||
          hasToggleMulti ||
          hasClearRecipes
        ) {
          await renderQuickRunPreview(deps, nextPayload, nowMs);
        } else {
          await renderQuickRunConfig(deps, nextPayload, nowMs);
        }
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "job_action") {
        const jobId = String(payload.job_id ?? "");
        const op = String(payload.op ?? "");
        const job = deps.sql
          .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
          .toArray()[0];
        if (!job) {
          await deps.tg.answerCallbackQuery(cq.id, "Job tidak ditemukan.");
          return new Response("OK", { status: 200 });
        }

        if (op === "refresh") {
          await deps.tg.answerCallbackQuery(cq.id, "Diperbarui.");
          await deps.tg.upsertJobCard(job, nowMs);
        } else if (op === "cancel") {
          const c = cancelJobState(deps.sql, deps.tx, jobId, nowMs);
          await deps.scheduleAlarm();
          await deps.tg.answerCallbackQuery(
            cq.id,
            c.already_terminal ? "Job sudah selesai/dibatalkan." : "Pembatalan dikirim."
          );
          if (c.job) await deps.tg.upsertJobCard(c.job, nowMs);
        } else if (op === "resume") {
          const r = resumeJobState(deps.sql, deps.tx, jobId, nowMs);
          if (r.ok) {
            await deps.scheduleAlarm();
            await deps.tg.answerCallbackQuery(cq.id, "Melanjutkan dari checkpoint!");
            if (r.job) await deps.tg.upsertJobCard(r.job, nowMs);
          } else {
            await deps.tg.answerCallbackQuery(cq.id, r.error ?? "Gagal resume.", true);
          }
        } else if (op === "summary") {
          await deps.tg.answerCallbackQuery(cq.id, "⏳ Memuat ringkasan...");
          if (!job.summary_file_id || !deps.readSummaryText) {
            await deps.tg.sendReply(
              `📄 <b>Ringkasan (${escapeHtml(truncateLabel(job.name, 100))})</b>\n<i>File SUMMARY_FOR_GEMINI.md tidak tersedia.</i>`,
              undefined,
              { nowMs }
            );
          } else {
            try {
              const raw = await deps.readSummaryText(job.summary_file_id);
              // Budget escaped length <= 3500 chars cleanly without splitting HTML entities/tags
              const rawChars = Array.from(raw);
              let sliceLen = Math.min(rawChars.length, 3200);
              let escapedBody = escapeHtml(rawChars.slice(0, sliceLen).join(""));
              while (escapedBody.length > 3400 && sliceLen > 200) {
                sliceLen = Math.floor(sliceLen * 0.75);
                escapedBody = escapeHtml(rawChars.slice(0, sliceLen).join(""));
              }
              const truncated = sliceLen < rawChars.length;
              const footer = truncated
                ? `\n\n<i>… (dipotong — baca penuh di Drive${job.drive_output_url ? `: ${escapeHtml(job.drive_output_url)}` : ""})</i>`
                : "";
              await deps.tg.sendReply(
                `📄 <b>Ringkasan: ${escapeHtml(truncateLabel(job.name, 100))}</b>\n\n${escapedBody}${footer}`,
                undefined,
                { plainTextFallback: true, nowMs }
              );
            } catch (err) {
              await deps.tg.sendReply(
                `❌ <b>Gagal memuat ringkasan</b> (${escapeHtml(truncateLabel(job.name, 100))}): ${escapeHtml(String(err).slice(0, 200))}`,
                undefined,
                { nowMs }
              );
            }
          }
        } else if (op === "logs") {
          await deps.tg.answerCallbackQuery(cq.id, "⏳ Mengambil log...");
          let logText = "";
          if (job.status === "running" && deps.fetchLiveLogTail) {
            const tail = await deps.fetchLiveLogTail(job).catch(() => null);
            if (tail) logText = tail;
          }
          if (!logText) {
            const rows = deps.sql
              .exec<JobLogRow>(
                `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 20`,
                jobId
              )
              .toArray()
              .reverse();
            logText =
              rows.length > 0
                ? rows.map((l) => `[${l.level}] ${l.message}`).join("\n")
                : "(Belum ada log tercatat)";
          }
          const rawChars = Array.from(logText);
          let take = Math.min(rawChars.length, 3200);
          let escapedLog = escapeHtml(rawChars.slice(-take).join(""));
          while (escapedLog.length > 3400 && take > 200) {
            take = Math.floor(take * 0.75);
            escapedLog = escapeHtml(rawChars.slice(-take).join(""));
          }
          await deps.tg.sendReply(
            `📜 <b>Log: ${escapeHtml(truncateLabel(job.name, 100))}</b> (<code>${job.id}</code>)\n<pre>${escapedLog}</pre>`,
            undefined,
            { plainTextFallback: true, nowMs }
          );
        }
        return new Response("OK", { status: 200 });
      }
    }
  } catch {
    // Always return 200 OK post-auth so Telegram never enters retry storms
    return new Response("OK", { status: 200 });
  }

  return new Response("OK", { status: 200 });
}
