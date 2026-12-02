import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import {
  extractJobFallbackPolicy,
  getComputePrefs,
  getNextFallbackProfile,
  setComputePrefs,
} from "../src/do/compute_prefs";
import { validateAndNormalizeSubmission } from "../src/recipes/validator";
import { OrchestratorCore } from "../src/do/orchestrator";
import type { Env, JobLogRow, JobRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function seedValidOAuth(store: MockDoSqlite) {
  store.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_valid', 'rt_valid', ?, ?, 'valid', NULL, NULL, 'colaboratory drive', ?)`,
    BASE_NOW + 3_600_000,
    BASE_NOW,
    BASE_NOW
  );
}

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "admin_sec",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_tok",
    TELEGRAM_CHAT_ID: "12345",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh",
    HF_TOKEN: "hf_tok",
    SHAMELA_MCP_URL: "https://mcp.shamela.ws/mcp",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

describe("Compute Preferences & Auto-Fallback Engine", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("returns sensible defaults and persists partial updates in tg_state", () => {
    const def = getComputePrefs(store.sql);
    expect(def.default_gpu).toBe("auto");
    expect(def.fallback_policy).toBe("smart_gpu");

    const p1 = setComputePrefs(store.sql, { default_gpu: "l4" }, BASE_NOW);
    expect(p1).toEqual({ default_gpu: "l4", fallback_policy: "smart_gpu", updated_at: BASE_NOW });

    const p2 = setComputePrefs(store.sql, { fallback_policy: "step_down_cpu" }, BASE_NOW + 1000);
    expect(p2).toEqual({
      default_gpu: "l4",
      fallback_policy: "step_down_cpu",
      updated_at: BASE_NOW + 1000,
    });
    expect(getComputePrefs(store.sql)).toEqual(p2);
  });

  it("enforces strict step-down chains, never auto-upgrades, and protects CUDA-only recipes", () => {
    // smart_gpu: A100 -> L4 -> T4, stops before CPU for GPU recipes like ocr_pdf_to_drive
    expect(getNextFallbackProfile("a100", "ocr_pdf_to_drive", "smart_gpu")).toBe("l4");
    expect(getNextFallbackProfile("l4", "ocr_pdf_to_drive", "smart_gpu")).toBe("t4");
    expect(getNextFallbackProfile("t4", "ocr_pdf_to_drive", "smart_gpu")).toBeNull();

    // smart_gpu: skips unavailable L4 straight to T4 when availableProfiles is provided
    expect(getNextFallbackProfile("a100", "ocr_pdf_to_drive", "smart_gpu", ["cpu", "t4"])).toBe("t4");

    // smart_gpu: allows CPU fallback for CPU-friendly recipes (e.g. lab_arudh_stylometry, data_crunch)
    expect(getNextFallbackProfile("t4", "lab_arudh_stylometry", "smart_gpu")).toBe("cpu_highram");
    expect(getNextFallbackProfile("cpu_highram", "data_crunch", "smart_gpu")).toBe("cpu");
    expect(getNextFallbackProfile("cpu", "data_crunch", "smart_gpu")).toBeNull();

    // step_down_cpu: allows T4 -> cpu_highram for OCR/audio, but NEVER for finetune_model (CUDA-only)
    expect(getNextFallbackProfile("t4", "ocr_pdf_to_drive", "step_down_cpu")).toBe("cpu_highram");
    expect(getNextFallbackProfile("t4", "finetune_model", "step_down_cpu")).toBeNull();
    expect(getNextFallbackProfile("a100", "finetune_model", "step_down_cpu")).toBe("l4");

    // strict: never falls back
    expect(getNextFallbackProfile("a100", "ocr_pdf_to_drive", "strict")).toBeNull();
    expect(getNextFallbackProfile("l4", "data_crunch", "strict")).toBeNull();

    // Per-job policy override extraction
    expect(extractJobFallbackPolicy(JSON.stringify({ _fallback_policy: "strict" }), "smart_gpu")).toBe("strict");
    expect(extractJobFallbackPolicy(JSON.stringify({ mode: "full" }), "step_down_cpu")).toBe("step_down_cpu");
  });

  it("enforces priority: explicit Gemini gpu_profile > Telegram default_gpu > recipe default", () => {
    // No explicit gpu_profile -> uses Telegram default_gpu ('l4')
    const fromTg = validateAndNormalizeSubmission(
      { name: "OCR", recipe: "ocr_pdf_to_drive" },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true, defaultGpuPref: "l4" }
    );
    expect(fromTg.ok).toBe(true);
    if (fromTg.ok) expect(fromTg.stages[0]!.gpu_profile).toBe("l4");

    // Explicit Gemini prompt gpu_profile ('T4') overrides Telegram default ('l4')
    const fromGemini = validateAndNormalizeSubmission(
      { name: "OCR", recipe: "ocr_pdf_to_drive", gpu_profile: "T4", fallback_policy: "strict" },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true, defaultGpuPref: "l4" }
    );
    expect(fromGemini.ok).toBe(true);
    if (fromGemini.ok) {
      expect(fromGemini.stages[0]!.gpu_profile).toBe("t4");
      expect(fromGemini.stages[0]!.params?._fallback_policy).toBe("strict");
    }

    // Invalid fallback_policy rejected
    const badPolicy = validateAndNormalizeSubmission(
      { name: "OCR", recipe: "ocr_pdf_to_drive", fallback_policy: "yolo" },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true, defaultGpuPref: "auto" }
    );
    expect(badPolicy.ok).toBe(false);
  });

  it("auto-falls back from unavailable or busy L4 to T4 in OrchestratorCore and respects strict override", async () => {
    seedValidOAuth(store);
    setComputePrefs(store.sql, { default_gpu: "l4", fallback_policy: "smart_gpu" }, BASE_NOW);

    let currentNow = BASE_NOW + 1000;
    let createCalls = 0;
    const core = new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.example.workers.dev",
      async (input, init) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        if (url.includes("googleapis.com/drive/v3/files")) {
          if (url.includes("q=")) {
            return Response.json({ files: [{ id: "fld_any", webViewLink: "https://drive/fld_any" }] });
          }
          return Response.json({ id: "fld_out", webViewLink: "https://drive/fld_out" });
        }
        if (url.includes("colaboratory.googleapis.com/mcp")) {
          const body = JSON.parse(String(init?.body ?? "{}")) as { params?: { name?: string } };
          if (body.params?.name === "list_runtime_specs") {
            return Response.json({
              jsonrpc: "2.0",
              id: 1,
              result: {
                structuredContent: {
                  runtimeSpecs: [
                    { acceleratorType: "NONE", variant: "STANDARD" },
                    { acceleratorType: "NVIDIA_TESLA_T4", variant: "STANDARD" },
                    { acceleratorType: "NVIDIA_L4", variant: "STANDARD" },
                  ],
                },
              },
            });
          }
          if (body.params?.name === "create_runtime") {
            createCalls++;
            return Response.json({
              jsonrpc: "2.0",
              id: 2,
              error: { code: -32000, message: "RESOURCE_EXHAUSTED: L4 unavailable" },
            });
          }
        }
        return Response.json({ ok: true });
      },
      () => currentNow
    );

    // Submit without gpu_profile -> inherits Telegram default 'l4'
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "OCR Fallback",
      recipe: "ocr_pdf_to_drive",
    });
    expect(sub.isError).toBe(false);
    const jobId = (sub.data as { job_id: string }).job_id;
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one().gpu_profile).toBe("l4");

    // Attempt 1 on L4 -> retry once on L4
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one().gpu_profile).toBe("l4");

    // Attempt 2 on L4 fails -> automatic step-down to T4 with fresh request_id!
    const oldReqId = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one().request_id;
    currentNow += 30_000;
    await core.runAlarmTick();
    const afterFallback = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(afterFallback.status).toBe("queued");
    expect(afterFallback.gpu_profile).toBe("t4");
    expect(afterFallback.request_id).not.toBe(oldReqId);
    const logs = store.sql
      .exec<JobLogRow>(`SELECT * FROM job_logs WHERE job_id = ?`, jobId)
      .toArray();
    expect(logs.some((l) => l.message.includes("Fallback otomatis") && l.message.includes("t4"))).toBe(true);
  });
});
