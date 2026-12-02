import type { GpuProfile, SqlStorageLike } from "../types";
import { isValidGpuProfile } from "../types";
import { getRecipe } from "../recipes/registry";

export const COMPUTE_PREFS_KEY = "compute_prefs";

export const FALLBACK_POLICIES = ["smart_gpu", "step_down_cpu", "strict"] as const;
export type FallbackPolicy = (typeof FALLBACK_POLICIES)[number];
export type DefaultGpuPref = "auto" | GpuProfile;

export interface ComputePrefs {
  default_gpu: DefaultGpuPref;
  fallback_policy: FallbackPolicy;
  updated_at: number;
}

const DEFAULT_PREFS: ComputePrefs = {
  default_gpu: "auto",
  fallback_policy: "smart_gpu",
  updated_at: 0,
};

/**
 * Recipes that strictly require CUDA GPU and must never auto-fallback to CPU.
 */
const CUDA_ONLY_RECIPES: ReadonlySet<string> = new Set(["finetune_model"]);

/**
 * Strict step-down chains (NEVER auto-upgrade to a more expensive GPU tier).
 */
const STEP_DOWN_CHAINS: Record<GpuProfile, readonly GpuProfile[]> = {
  a100: ["l4", "t4", "cpu_highram", "cpu"],
  l4: ["t4", "cpu_highram", "cpu"],
  t4: ["cpu_highram", "cpu"],
  cpu_highram: ["cpu"],
  cpu: [],
};

export function isValidFallbackPolicy(value: unknown): value is FallbackPolicy {
  return typeof value === "string" && (FALLBACK_POLICIES as readonly string[]).includes(value);
}

export function isValidDefaultGpuPref(value: unknown): value is DefaultGpuPref {
  return value === "auto" || (typeof value === "string" && isValidGpuProfile(value));
}

export function isCpuProfile(profile: GpuProfile): boolean {
  return profile === "cpu" || profile === "cpu_highram";
}

export function isCpuFriendlyRecipe(recipe: string): boolean {
  if (CUDA_ONLY_RECIPES.has(recipe)) return false;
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
      updated_at: typeof parsed.updated_at === "number" ? parsed.updated_at : 0,
    };
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export function setComputePrefs(
  sql: SqlStorageLike,
  patch: Partial<Pick<ComputePrefs, "default_gpu" | "fallback_policy">>,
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

/**
 * Selects the next lower-cost fallback profile when `current` is unavailable or busy.
 * Guarantees we NEVER auto-upgrade to a more expensive GPU tier.
 */
export function getNextFallbackProfile(
  current: GpuProfile,
  recipe: string,
  policy: FallbackPolicy,
  availableProfiles?: readonly GpuProfile[]
): GpuProfile | null {
  if (policy === "strict") return null;

  const chain = STEP_DOWN_CHAINS[current] ?? [];
  const allowCpu =
    !CUDA_ONLY_RECIPES.has(recipe) &&
    (policy === "step_down_cpu" || (policy === "smart_gpu" && isCpuFriendlyRecipe(recipe)));

  const allowed = chain.filter((candidate) => (!isCpuProfile(candidate) ? true : allowCpu));
  if (allowed.length === 0) return null;

  if (availableProfiles && availableProfiles.length > 0) {
    const availSet = new Set(availableProfiles);
    return allowed.find((c) => availSet.has(c)) ?? null;
  }
  return allowed[0] ?? null;
}

/**
 * Extracts per-job `_fallback_policy` from `jobs.params_json` if explicitly set,
 * otherwise returns the global Telegram fallback policy.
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
  } catch {
    // fallback to global policy
  }
  return globalPolicy;
}

export function formatDefaultGpuLabel(pref: DefaultGpuPref): string {
  if (pref === "auto") return "Auto (Ikut Recipe)";
  if (pref === "cpu_highram") return "CPU-HR";
  return pref.toUpperCase();
}

export function formatFallbackPolicyLabel(policy: FallbackPolicy): string {
  if (policy === "smart_gpu") return "Smart Step-Down (GPU)";
  if (policy === "step_down_cpu") return "Step-Down + CPU";
  return "Strict (Tanpa Fallback)";
}
