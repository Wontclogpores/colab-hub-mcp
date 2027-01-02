import type {
  GpuProfile,
  GpuProfileHealthMap,
  LockableGpuProfile,
  RuntimeRetentionMode,
  SqlStorageLike,
} from "../types";
import {
  formatGpuProfileLabel,
  isHighVramProfile,
  isValidGpuProfile,
  LOCKABLE_GPU_PROFILES,
} from "../types";
import { getRecipe } from "../recipes/registry";

export const COMPUTE_PREFS_KEY = "compute_prefs";

export const FALLBACK_POLICIES = ["smart_gpu", "step_down_cpu", "strict"] as const;
export type FallbackPolicy = (typeof FALLBACK_POLICIES)[number];
export type DefaultGpuPref = "auto" | GpuProfile;
export const RETENTION_MODES = ["persistent", "ephemeral"] as const;

export interface ComputePrefs {
  default_gpu: DefaultGpuPref;
  fallback_policy: FallbackPolicy;
  retention_mode: RuntimeRetentionMode;
  daily_cu_alert_threshold: number | null;
  updated_at: number;
}

const DEFAULT_PREFS: ComputePrefs = {
  default_gpu: "auto",
  fallback_policy: "smart_gpu",
  retention_mode: "persistent",
  daily_cu_alert_threshold: null,
  updated_at: 0,
};

export function normalizeDailyCuAlertThreshold(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.round(value * 100) / 100;
  }
  return null;
}

/**
 * Recipes that strictly require CUDA GPU and must never auto-fallback to CPU.
 */
const CUDA_ONLY_RECIPES: ReadonlySet<string> = new Set(["finetune_model"]);

/**
 * Recipes that strictly run on the CPU pool (cpu_highram / cpu) and must NEVER
 * cross into the GPU pool under any default preference, lock fallback, or pipeline sharing.
 */
const CPU_ONLY_RECIPES: ReadonlySet<string> = new Set(["rust_build"]);

/**
 * CPU recipes whose warm persistent runtime should default to `persistent` retention
 * when `retention_mode` is not explicitly specified (explicit values still win).
 */
const PERSISTENT_DEFAULT_CPU_RECIPES: ReadonlySet<string> = new Set(["rust_build"]);

export function isCpuOnlyJob(recipe: string, _params?: Record<string, unknown>): boolean {
  return CPU_ONLY_RECIPES.has(recipe);
}

export const VIDEO_VISUAL_MODES = ["slides_ocr", "scene_vlm", "hybrid", "omni"] as const;
export type VideoVisualMode = (typeof VIDEO_VISUAL_MODES)[number];

export const VIDEO_SAMPLING_STRATEGIES = ["smart_hybrid", "scene_only", "interval"] as const;
export type VideoSamplingStrategy = (typeof VIDEO_SAMPLING_STRATEGIES)[number];

export const HYPERFRAMES_MODES = ["audio_only", "snapshot_qa", "render_mp4"] as const;
export type HyperFramesMode = (typeof HYPERFRAMES_MODES)[number];

export const HYPERFRAMES_SOURCES = ["drive_bundle", "template_manifest"] as const;
export type HyperFramesSource = (typeof HYPERFRAMES_SOURCES)[number];

export const HYPERFRAMES_RESOLUTIONS = ["portrait", "landscape", "square", "from_project"] as const;
export const HYPERFRAMES_QUALITIES = ["draft", "looks", "delivery"] as const;
export const HYPERFRAMES_CHUNK_STRATEGIES = ["by_seconds", "by_composition", "single"] as const;
export const HYPERFRAMES_TTS_ENGINES = ["fireredtts3", "prebuilt_assets", "edge_tts"] as const;
export const HYPERFRAMES_BGM_SOURCES = ["prebuilt_assets", "ace_step", "drive_asset", "none"] as const;

export function resolveHyperFramesMode(params?: Record<string, unknown>): string {
  const raw = params?.mode;
  if (typeof raw === "string" && raw.trim()) {
    return raw.trim().toLowerCase();
  }
  return "snapshot_qa";
}

export function resolveHyperFramesTtsEngine(params?: Record<string, unknown>): string {
  const tts = params?.tts;
  if (tts && typeof tts === "object" && !Array.isArray(tts)) {
    const eng = (tts as Record<string, unknown>).engine;
    if (typeof eng === "string" && eng.trim()) {
      return eng.trim().toLowerCase();
    }
  }
  return "fireredtts3";
}

export function resolveHyperFramesBgmSource(params?: Record<string, unknown>): string {
  const bgm = params?.bgm;
  if (bgm && typeof bgm === "object" && !Array.isArray(bgm)) {
    const src = (bgm as Record<string, unknown>).source;
    if (typeof src === "string" && src.trim()) {
      return src.trim().toLowerCase();
    }
  }
  return "none";
}

export function resolveOcrEngine(params?: Record<string, unknown>): string {
  const raw = params?.engine;
  if (typeof raw === "string" && raw.trim()) {
    return raw.trim().toLowerCase();
  }
  return "nuqta";
}

export function resolveVideoVisualMode(params?: Record<string, unknown>): string {
  const raw = params?.visual_mode;
  if (typeof raw === "string" && raw.trim()) {
    return raw.trim().toLowerCase();
  }
  return "hybrid";
}

/**
 * Determines whether a recipe + params combination requires high-VRAM GPU (>= L4 24GB)
 * and must NEVER auto-step-down to T4 (15GB) or CPU to prevent CUDA OOM.
 */
export function isHighVramOnlyJob(recipe: string, params?: Record<string, unknown>): boolean {
  if (recipe === "video_multimodal_intel") {
    return resolveVideoVisualMode(params) === "omni";
  }
  return false;
}

/**
 * Determines whether a recipe + params combination strictly requires CUDA GPU
 * and must NEVER auto-step-down to CPU / CPU-HighRAM (even under `step_down_cpu`).
 */
export function isCudaOnlyJob(recipe: string, params?: Record<string, unknown>): boolean {
  if (CUDA_ONLY_RECIPES.has(recipe)) return true;
  if (recipe === "video_multimodal_intel") {
    const mode = resolveVideoVisualMode(params);
    return mode === "scene_vlm" || mode === "hybrid" || mode === "omni";
  }
  if (recipe === "hyperframes_render") {
    const mode = resolveHyperFramesMode(params);
    const engine = resolveHyperFramesTtsEngine(params);
    const bgmSource = resolveHyperFramesBgmSource(params);
    return mode === "audio_only" && (engine === "fireredtts3" || bgmSource === "ace_step");
  }
  if (recipe === "ocr_pdf_to_drive") {
    return resolveOcrEngine(params) === "nuqta";
  }
  if (recipe === "lab_tahqiq_stemma") {
    return params?.enable_llm_ocr_cleanup === true;
  }
  return false;
}

/**
 * Returns an actionable hint when GPU fallback is blocked/exhausted for a recipe.
 */
export function getFallbackExhaustedHint(
  recipe: string,
  params?: Record<string, unknown>
): string | null {
  if (recipe === "video_multimodal_intel") {
    const mode = resolveVideoVisualMode(params);
    if (mode === "omni") {
      return (
        `Mode visual 'omni' (Qwen2.5-Omni-7B) memerlukan GPU L4 (24GB) atau A100 ` +
        `dan memblokir step-down ke T4/CPU agar tidak OOM. ` +
        `Jika L4/A100 habis, gunakan visual_mode: 'hybrid' atau 'scene_vlm' (mendukung T4), atau beralih ke 'audio_lecture_pipeline'.`
      );
    }
    if (mode === "scene_vlm" || mode === "hybrid") {
      return (
        `Mode visual '${mode}' pada video_multimodal_intel memerlukan GPU CUDA (T4/L4/A100) ` +
        `dan memblokir step-down ke CPU agar tidak hang. ` +
        `Jika kuota GPU habis, beralihlah ke 'audio_lecture_pipeline' atau gunakan visual_mode: 'slides_ocr'.`
      );
    }
  }
  if (recipe === "hyperframes_render") {
    const mode = resolveHyperFramesMode(params);
    const engine = resolveHyperFramesTtsEngine(params);
    const bgmSource = resolveHyperFramesBgmSource(params);
    if (mode === "audio_only" && (engine === "fireredtts3" || bgmSource === "ace_step")) {
      return (
        `Mode 'audio_only' dengan FireRedTTS3 / ACE-Step 1.5 pada hyperframes_render memerlukan GPU CUDA (L4 atau t4_highmem) ` +
        `dan memblokir step-down ke CPU. Gunakan profil 'l4' / 't4_highmem', atau beralih ke tts.engine: 'edge_tts' / bgm.source: 'none'.`
      );
    }
  }
  if (recipe === "ocr_pdf_to_drive" && resolveOcrEngine(params) === "nuqta") {
    return (
      `Engine OCR 'nuqta' (Nuqta-Arabic-OCR-4B) memerlukan GPU CUDA (L4/T4/A100) ` +
      `dan memblokir step-down ke CPU. Jika kuota GPU habis, gunakan engine: 'waraqa' (CPU ONNX).`
    );
  }
  if (recipe === "lab_tahqiq_stemma" && params?.enable_llm_ocr_cleanup === true) {
    return (
      `Mode enable_llm_ocr_cleanup pada lab_tahqiq_stemma memerlukan GPU L4 atau A100 untuk /tmp/venv_vllm ` +
      `dan memblokir step-down ke CPU/T4. Gunakan profil 'l4' / 'a100', atau set enable_llm_ocr_cleanup: false untuk berjalan di CPU.`
    );
  }
  return null;
}

/**
 * Strict step-down chains (NEVER auto-upgrade to a more expensive GPU tier).
 */
const STEP_DOWN_CHAINS: Record<GpuProfile, readonly GpuProfile[]> = {
  a100_highmem: ["a100", "l4_highmem", "l4", "t4_highmem", "t4", "cpu_highram", "cpu"],
  a100: ["l4", "l4_highmem", "t4", "t4_highmem", "cpu_highram", "cpu"],
  g4: ["l4_highmem", "l4", "t4_highmem", "t4", "cpu_highram", "cpu"],
  l4_highmem: ["l4", "t4_highmem", "t4", "cpu_highram", "cpu"],
  l4: ["t4", "t4_highmem", "cpu_highram", "cpu"],
  t4_highmem: ["t4", "cpu_highram", "cpu"],
  t4: ["cpu_highram", "cpu"],
  cpu_highram: ["cpu"],
  cpu: [],
};

/**
 * Default priority order when hunting for "any" available GPU (avoids expensive A100/G4 unless explicitly requested).
 */
export const DEFAULT_ANY_GPU_HUNT_ORDER: readonly LockableGpuProfile[] = [
  "l4",
  "l4_highmem",
  "t4_highmem",
  "t4",
];

/**
 * Orders candidate GPU profiles for Auto-Hunter mode using availability + health score.
 * Profiles not currently in cooldown are always tried before cooled-down profiles.
 */
export function buildGpuHuntCandidates(
  preferred: LockableGpuProfile | "any",
  availableProfiles?: readonly GpuProfile[],
  health: GpuProfileHealthMap = {},
  nowMs = Date.now()
): LockableGpuProfile[] {
  const lockableSet = new Set<string>(LOCKABLE_GPU_PROFILES);
  const base: LockableGpuProfile[] =
    preferred === "any"
      ? [...DEFAULT_ANY_GPU_HUNT_ORDER]
      : [
          preferred,
          ...(STEP_DOWN_CHAINS[preferred] ?? []).filter((p): p is LockableGpuProfile =>
            lockableSet.has(p)
          ),
        ];

  const deduped = Array.from(new Set(base));
  const filtered =
    availableProfiles && availableProfiles.length > 0
      ? deduped.filter((p) => availableProfiles.includes(p))
      : deduped;
  const candidates = filtered.length > 0 ? filtered : deduped;

  // Sort: ready (not in cooldown) first; among ready, prefer lower fail_streak and preserve priority order.
  const indexMap = new Map<LockableGpuProfile, number>(candidates.map((p, i) => [p, i]));
  return [...candidates].sort((a, b) => {
    const ha = health[a];
    const hb = health[b];
    const aCd = ha && ha.cooldown_until > nowMs ? ha.cooldown_until : 0;
    const bCd = hb && hb.cooldown_until > nowMs ? hb.cooldown_until : 0;
    if ((aCd === 0) !== (bCd === 0)) return aCd === 0 ? -1 : 1;
    if (aCd > 0 && bCd > 0 && aCd !== bCd) return aCd - bCd;
    const aStreak = ha?.fail_streak ?? 0;
    const bStreak = hb?.fail_streak ?? 0;
    if (aStreak !== bStreak) return aStreak - bStreak;
    return (indexMap.get(a) ?? 0) - (indexMap.get(b) ?? 0);
  });
}

export function isValidFallbackPolicy(value: unknown): value is FallbackPolicy {
  return typeof value === "string" && (FALLBACK_POLICIES as readonly string[]).includes(value);
}

export function isValidDefaultGpuPref(value: unknown): value is DefaultGpuPref {
  return value === "auto" || (typeof value === "string" && isValidGpuProfile(value));
}

export function isValidRetentionMode(value: unknown): value is RuntimeRetentionMode {
  return typeof value === "string" && (RETENTION_MODES as readonly string[]).includes(value);
}

export function isCpuProfile(profile: GpuProfile): boolean {
  return profile === "cpu" || profile === "cpu_highram";
}

export function isCpuFriendlyRecipe(recipe: string, params?: Record<string, unknown>): boolean {
  if (CUDA_ONLY_RECIPES.has(recipe)) return false;
  if (recipe === "ocr_pdf_to_drive") {
    const engine = resolveOcrEngine(params);
    return engine === "waraqa";
  }
  const def = getRecipe(recipe);
  if (!def) return false;
  return (
    def.recommended_profiles.includes("cpu") || def.recommended_profiles.includes("cpu_highram")
  );
}

export function getComputePrefs(sql: SqlStorageLike): ComputePrefs {
  const row = sql
    .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = ? LIMIT 1`, COMPUTE_PREFS_KEY)
    .toArray()[0];
  if (!row) return { ...DEFAULT_PREFS };
  try {
    const parsed = JSON.parse(row.value) as Partial<ComputePrefs>;
    return {
      default_gpu: isValidDefaultGpuPref(parsed.default_gpu)
        ? parsed.default_gpu
        : DEFAULT_PREFS.default_gpu,
      fallback_policy: isValidFallbackPolicy(parsed.fallback_policy)
        ? parsed.fallback_policy
        : DEFAULT_PREFS.fallback_policy,
      retention_mode: isValidRetentionMode(parsed.retention_mode)
        ? parsed.retention_mode
        : DEFAULT_PREFS.retention_mode,
      daily_cu_alert_threshold: normalizeDailyCuAlertThreshold(parsed.daily_cu_alert_threshold),
      updated_at: typeof parsed.updated_at === "number" ? parsed.updated_at : 0,
    };
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export function setComputePrefs(
  sql: SqlStorageLike,
  patch: Partial<
    Pick<
      ComputePrefs,
      "default_gpu" | "fallback_policy" | "retention_mode" | "daily_cu_alert_threshold"
    >
  >,
  nowMs = Date.now()
): ComputePrefs {
  const current = getComputePrefs(sql);
  const next: ComputePrefs = {
    default_gpu:
      patch.default_gpu !== undefined && isValidDefaultGpuPref(patch.default_gpu)
        ? patch.default_gpu
        : current.default_gpu,
    fallback_policy:
      patch.fallback_policy !== undefined && isValidFallbackPolicy(patch.fallback_policy)
        ? patch.fallback_policy
        : current.fallback_policy,
    retention_mode:
      patch.retention_mode !== undefined && isValidRetentionMode(patch.retention_mode)
        ? patch.retention_mode
        : current.retention_mode,
    daily_cu_alert_threshold:
      patch.daily_cu_alert_threshold !== undefined
        ? normalizeDailyCuAlertThreshold(patch.daily_cu_alert_threshold)
        : current.daily_cu_alert_threshold,
    updated_at: nowMs,
  };
  sql.exec(
    `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES (?, ?, ?)`,
    COMPUTE_PREFS_KEY,
    JSON.stringify(next),
    nowMs
  );
  return next;
}

export function resolveJobRetentionMode(
  jobGpuProfile: GpuProfile,
  explicitParam?: unknown,
  globalPref?: RuntimeRetentionMode,
  recipe?: string
): RuntimeRetentionMode {
  if (isValidRetentionMode(explicitParam)) {
    return explicitParam;
  }
  if (recipe && PERSISTENT_DEFAULT_CPU_RECIPES.has(recipe)) {
    return "persistent";
  }
  if (isCpuProfile(jobGpuProfile)) {
    return "ephemeral";
  }
  return globalPref ?? "persistent";
}

export function extractJobRetentionMode(
  paramsJson: string,
  jobGpuProfile: GpuProfile,
  globalPref: RuntimeRetentionMode,
  recipe?: string
): RuntimeRetentionMode {
  try {
    const parsed = JSON.parse(paramsJson) as Record<string, unknown>;
    return resolveJobRetentionMode(jobGpuProfile, parsed._retention_mode, globalPref, recipe);
  } catch {
    return resolveJobRetentionMode(jobGpuProfile, undefined, globalPref, recipe);
  }
}

/**
 * Selects the next lower-cost fallback profile when `current` is unavailable or busy.
 * Guarantees we NEVER auto-upgrade to a more expensive GPU tier.
 */
export function getNextFallbackProfile(
  current: GpuProfile,
  recipe: string,
  policy: FallbackPolicy,
  availableProfiles?: readonly GpuProfile[],
  params?: Record<string, unknown>,
  excludeProfiles?: ReadonlySet<GpuProfile>
): GpuProfile | null {
  if (policy === "strict") return null;

  const chain = STEP_DOWN_CHAINS[current] ?? [];
  const highVramOnly = isHighVramOnlyJob(recipe, params);
  const allowCpu =
    !isCudaOnlyJob(recipe, params) &&
    (policy === "step_down_cpu" || (policy === "smart_gpu" && isCpuFriendlyRecipe(recipe, params)));

  const allowed = chain.filter((candidate) => {
    if (excludeProfiles?.has(candidate)) return false;
    if (highVramOnly && !isHighVramProfile(candidate)) return false;
    return !isCpuProfile(candidate) ? true : allowCpu;
  });
  if (allowed.length === 0) return null;

  if (availableProfiles && availableProfiles.length > 0) {
    const availSet = new Set(availableProfiles);
    return allowed.find((c) => availSet.has(c)) ?? null;
  }
  return allowed[0] ?? null;
}

/**
 * Extracts per-job `_fallback_policy` from `jobs.params_json` if explicitly set.
 * When the user explicitly specified `gpu_profile` (`_explicit_gpu_profile === true`)
 * without an explicit `fallback_policy`, returns `"strict"` so we NEVER silently
 * downgrade to a lower GPU tier (e.g. `t4_highmem` -> `t4`).
 * Otherwise returns the global Telegram fallback policy.
 */
export function extractJobFallbackPolicy(
  paramsJson: string,
  globalPolicy: FallbackPolicy
): FallbackPolicy {
  try {
    const parsed = JSON.parse(paramsJson) as Record<string, unknown>;
    if (isValidFallbackPolicy(parsed._fallback_policy)) {
      return parsed._fallback_policy;
    }
    if (parsed._explicit_gpu_profile === true) {
      return "strict";
    }
  } catch {
    // fallback to global policy
  }
  return globalPolicy;
}

export function formatDefaultGpuLabel(pref: DefaultGpuPref): string {
  if (pref === "auto") return "Auto (Ikut Recipe)";
  return formatGpuProfileLabel(pref);
}

export function formatFallbackPolicyLabel(policy: FallbackPolicy): string {
  if (policy === "smart_gpu") return "Smart Step-Down (GPU)";
  if (policy === "step_down_cpu") return "Step-Down + CPU";
  return "Strict (Tanpa Fallback)";
}

export function formatRetentionModeLabel(mode: RuntimeRetentionMode): string {
  return mode === "persistent" ? "Tahan GPU (Siap Pakai)" : "Matikan Tiap Selesai";
}
