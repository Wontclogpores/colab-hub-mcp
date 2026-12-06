import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import {
  buildGpuHuntCandidates,
  getNextFallbackProfile,
} from "../src/do/compute_prefs";
import {
  getEffectiveProvisionCooldownUntil,
  getGpuProfileHealth,
  pickNextEligibleJob,
  recordProfileProvisionFailure,
  recordProfileProvisionSuccess,
  setProvisionCooldown,
} from "../src/do/scheduler";
import {
  getActiveRuntimeByName,
  getGpuLockRequest,
  isRuntimeCompatibleForJob,
  registerActiveRuntime,
} from "../src/do/runtime_pool";
import { enqueueSubmission } from "../src/do/state";
import type { ActiveRuntimeRow, Env, JobRow } from "../src/types";

const BASE_NOW = 1_700_100_000_000;

function makeEnv(overrides: Partial<Env> = {}): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "adm_sec",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_bot_tok",
    TELEGRAM_CHAT_ID: "998877",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh_sec",
    HF_TOKEN: "hf_live",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
    ...overrides,
  };
}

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

describe("GPU Priority Acquisition & Retention Optimizations", () => {
  let store: MockDoSqlite;
  let now: number;
  let alarmAt: number | null;
  let tgMessages: Array<{ text: string; keyboard?: unknown }>;
  let createRequests: Array<{ spec: Record<string, unknown>; requestId: string }>;
  let executeCodes: Array<{ runtime: string; code: string }>;
  let deletedRuntimes: string[];
  let listRuntimesPayload: Array<string | { name: string; runtimeSpec?: Record<string, unknown> }>;
  let createResponder: (
    spec: Record<string, unknown>,
    requestId: string
  ) => Response | null;
  let executeResponder: ((runtime: string, code: string) => Response | null) | null;
  let rtSeq: number;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    seedValidOAuth(store);
    now = BASE_NOW;
    alarmAt = null;
    tgMessages = [];
    createRequests = [];
    executeCodes = [];
    deletedRuntimes = [];
    listRuntimesPayload = [];
    createResponder = () => null;
    executeResponder = null;
    rtSeq = 0;
  });

  function makeCore() {
    const fetchMock: typeof fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const bodyStr = typeof init?.body === "string" ? init.body : "";

      if (url.includes("api.telegram.org")) {
        const parsed = bodyStr ? (JSON.parse(bodyStr) as Record<string, unknown>) : {};
        if (url.includes("sendMessage") || url.includes("editMessageText")) {
          tgMessages.push({
            text: String(parsed.text ?? ""),
            keyboard: (parsed.reply_markup as { inline_keyboard?: unknown } | undefined)?.inline_keyboard,
          });
        }
        return Response.json({ ok: true, result: { message_id: tgMessages.length + 10 } });
      }

      if (url.includes("googleapis.com/drive/v3/files")) {
        if (url.includes("q=")) {
          return Response.json({ files: [{ id: "fld_1", webViewLink: "https://drive/fld_1" }] });
        }
        return Response.json({ id: "fld_out", webViewLink: "https://drive/fld_out" });
      }

      if (url.includes("colaboratory.googleapis.com/mcp")) {
        const rpc = JSON.parse(bodyStr) as {
          id?: number;
          method?: string;
          params?: { name?: string; arguments?: Record<string, unknown> };
        };
        const tool = rpc.params?.name;
        const args = rpc.params?.arguments ?? {};

        if (tool === "list_runtime_specs") {
          return Response.json({
            jsonrpc: "2.0",
            id: rpc.id ?? 1,
            result: {
              structuredContent: {
                runtimeSpecs: [
                  { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" } },
                  { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_HIGHMEM" } },
                  { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_HIGHMEM" } },
                  { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
                  { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
                ],
              },
            },
          });
        }

        if (tool === "list_runtimes") {
          return Response.json({
            jsonrpc: "2.0",
            id: rpc.id ?? 1,
            result: { structuredContent: { runtimes: listRuntimesPayload } },
          });
        }

        if (tool === "create_runtime") {
          const runtimeObj = (args.runtime ?? {}) as { runtimeSpec?: Record<string, unknown> };
          const spec = runtimeObj.runtimeSpec ?? {};
          const requestId = String(args.requestId ?? "");
          createRequests.push({ spec, requestId });
          const custom = createResponder(spec, requestId);
          if (custom) return custom;
          rtSeq++;
          const name = `runtimes/r-gpu-${rtSeq}`;
          listRuntimesPayload.push({ name, runtimeSpec: spec });
          return Response.json({
            jsonrpc: "2.0",
            id: rpc.id ?? 1,
            result: { structuredContent: { name } },
          });
        }

        if (tool === "execute_code") {
          const runtime = String(args.runtime ?? "");
          const code = String(args.code ?? "");
          executeCodes.push({ runtime, code });
          if (executeResponder) {
            const custom = executeResponder(runtime, code);
            if (custom) return custom;
          }
          return Response.json({
            jsonrpc: "2.0",
            id: rpc.id ?? 1,
            result: { structuredContent: { stdout: "BOOTSTRAP_OK" } },
          });
        }

        if (tool === "delete_runtime") {
          const name = String(args.name ?? "");
          deletedRuntimes.push(name);
          listRuntimesPayload = listRuntimesPayload.filter((item) =>
            typeof item === "string" ? item !== name : item.name !== name
          );
          return Response.json({
            jsonrpc: "2.0",
            id: rpc.id ?? 1,
            result: { structuredContent: {} },
          });
        }
      }

      return Response.json({ ok: true });
    };

    return new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      {
        setAlarm: (t) => {
          alarmAt = t;
        },
        deleteAlarm: () => {
          alarmAt = null;
        },
      },
      "https://hub.example.workers.dev",
      fetchMock,
      () => now
    );
  }

  it("1. isolates per-profile cooldown (L4 412 does not block T4) and orders hunt candidates by health", () => {
    recordProfileProvisionFailure(store.sql, "l4", now);
    expect(getEffectiveProvisionCooldownUntil(store.sql, "l4", now)).toBe(now + 30_000);
    expect(getEffectiveProvisionCooldownUntil(store.sql, "t4", now)).toBe(0);

    // Enqueue L4 job first, then T4 job: L4 is on cooldown, so T4 is picked immediately!
    enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "JobL4",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "l4",
        params: {},
        max_runtime_minutes: 30,
      },
      now
    );
    const t4Sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "JobT4",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
        params: {},
        max_runtime_minutes: 30,
      },
      now + 1
    );

    const picked = pickNextEligibleJob(store.sql, now + 5_000, { gpu: 1, cpu: 2 });
    expect(picked?.id).toBe(t4Sub.jobs[0]!.id);

    // Adaptive health ordering puts healthy profiles ahead of cooled-down L4
    const health = getGpuProfileHealth(store.sql, now + 5_000);
    const ordered = buildGpuHuntCandidates(
      "any",
      ["l4", "l4_highmem", "t4_highmem", "t4"],
      health,
      now + 5_000
    );
    expect(ordered[0]).toBe("l4_highmem");
    expect(ordered[ordered.length - 1]).toBe("l4");

    // STEP_DOWN_CHAINS includes l4_highmem & t4_highmem when primary is excluded/unavailable
    expect(
      getNextFallbackProfile("a100", "ocr_pdf_to_drive", "smart_gpu", ["l4_highmem", "t4"])
    ).toBe("l4_highmem");
    expect(
      getNextFallbackProfile("l4", "ocr_pdf_to_drive", "smart_gpu", ["t4_highmem"])
    ).toBe("t4_highmem");

    // Global 429 cooldown applies across profiles (shorter 15s)
    setProvisionCooldown(store.sql, now);
    expect(getEffectiveProvisionCooldownUntil(store.sql, "t4", now)).toBe(now + 15_000);

    // Success clears per-profile cooldown
    recordProfileProvisionSuccess(store.sql, "l4", now + 20_000);
    expect(getGpuProfileHealth(store.sql, now + 20_000).l4?.fail_streak).toBe(0);
  });

  it("2. anti-self-sabotage reuse: unlocked idle T4 is reused for L4 job under smart_gpu, not evicted", () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/r-t4-live",
      gpu_profile: "t4",
      pool: "gpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 0,
      nowMs: now,
    });
    const rt = getActiveRuntimeByName(store.sql, "runtimes/r-t4-live")!;

    const l4Job = {
      id: "job_l4",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
      pool: "gpu",
      params_json: "{}",
      pipeline_id: null,
      stage_index: 0,
    } as JobRow;

    // smart_gpu reuses live T4 instead of evicting it
    expect(isRuntimeCompatibleForJob(rt, l4Job, "smart_gpu", store.sql)).toBe(true);
    // strict policy still requires exact L4
    expect(isRuntimeCompatibleForJob(rt, l4Job, "strict", store.sql)).toBe(false);
    // High-VRAM-only job (omni) still rejects T4
    const omniJob = {
      ...l4Job,
      recipe: "video_multimodal_intel",
      params_json: JSON.stringify({ visual_mode: "omni" }),
    } as JobRow;
    expect(isRuntimeCompatibleForJob(rt, omniJob, "smart_gpu", store.sql)).toBe(false);
  });

  it("3. Auto-Hunter 'any' mode rotates candidates with fresh requestId and locks first available GPU", async () => {
    const core = makeCore();
    // L4 and L4-HM return 412, T4-HM succeeds!
    createResponder = (spec) => {
      const accel = String(spec.accelerator ?? "");
      if (accel === "L4") {
        return new Response('{"text":"Precondition check failed."}', { status: 412 });
      }
      return null;
    };

    const lockRes = await core.callMcpTool("lock_runtime", {
      gpu_profile: "any",
      hunt_minutes: 60,
    });
    expect(lockRes.isError).toBe(false);
    expect((lockRes.data as { status: string }).status).toBe("acquiring");

    // Tick 1: tries L4 -> 412 -> switches immediately to L4-HM (+1s) with fresh requestId
    await core.runAlarmTick();
    expect(createRequests.length).toBe(1);
    expect(createRequests[0]!.spec.accelerator).toBe("L4");
    const reqAfter1 = getGpuLockRequest(store.sql)!;
    expect(reqAfter1.profile).toBe("l4_highmem");
    expect(reqAfter1.request_id).not.toBe(createRequests[0]!.requestId);

    // Tick 2 (+1.1s): tries L4-HM -> 412 -> switches immediately to T4-HM (+1s)
    now += 1_100;
    await core.runAlarmTick();
    expect(createRequests.length).toBe(2);
    const reqAfter2 = getGpuLockRequest(store.sql)!;
    expect(reqAfter2.profile).toBe("t4_highmem");

    // Tick 3 (+1.1s): tries T4-HM -> SUCCEEDS & LOCKS!
    now += 1_100;
    await core.runAlarmTick();
    expect(createRequests.length).toBe(3);
    expect(getGpuLockRequest(store.sql)).toBeNull();
    const locked = getActiveRuntimeByName(store.sql, "runtimes/r-gpu-1");
    expect(locked?.gpu_profile).toBe("t4_highmem");
    expect(locked?.locked).toBe(1);
  });

  it("4. Smart Adoption adopts an existing unowned GPU from list_runtimes in 0 seconds", async () => {
    const core = makeCore();
    listRuntimesPayload = [
      {
        name: "runtimes/r-existing-l4",
        runtimeSpec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      },
    ];

    await core.callMcpTool("lock_runtime", { gpu_profile: "any", hunt_minutes: 30 });
    await core.runAlarmTick();

    // Adopted without calling create_runtime at all!
    expect(createRequests.length).toBe(0);
    const adopted = getActiveRuntimeByName(store.sql, "runtimes/r-existing-l4");
    expect(adopted?.gpu_profile).toBe("l4");
    expect(adopted?.locked).toBe(1);
    expect(tgMessages.some((m) => m.text.includes("Diadopsi"))).toBe(true);
  });

  it("5. Active Keep-Alive Ping sends execute_code('pass') every 10m on locked GPU and detects preemption", async () => {
    const core = makeCore();
    listRuntimesPayload = ["runtimes/r-locked-l4"];
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/r-locked-l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
    });

    // Advance 10 minutes -> triggers liveness + active kernel ping
    now += 600_000;
    await core.runAlarmTick();
    expect(executeCodes.some((e) => e.runtime === "runtimes/r-locked-l4" && e.code === "pass")).toBe(true);
    expect(getActiveRuntimeByName(store.sql, "runtimes/r-locked-l4")?.last_verified_at).toBe(now);

    // Advance another 10 minutes with NOT_FOUND on ping -> detected as preempted immediately
    executeResponder = () => new Response("NOT_FOUND", { status: 404 });
    now += 600_000;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/r-locked-l4")).toBeNull();
    expect(tgMessages.some((m) => m.text.includes("Terputus oleh Google Colab"))).toBe(true);
  });

  it("6. Job provisioning falls back from L4 to T4 after repeated 412 and offers 1-click unowned cleanup", async () => {
    const core = makeCore();
    listRuntimesPayload = ["runtimes/r-zombie-other"];
    createResponder = (spec) => {
      if (String(spec.accelerator ?? "") === "L4") {
        return new Response('{"text":"Precondition check failed."}', { status: 412 });
      }
      return null;
    };

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "Fallback412Job",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
      fallback_policy: "smart_gpu",
    });
    const jobId = (sub.data as { job_id: string }).job_id;

    // Attempt 1 on L4 -> 412 -> stays on L4 with 30s per-profile cooldown + sends 1-click unowned cleanup prompt
    now += 300;
    await core.runAlarmTick();
    const after1 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(after1.status).toBe("queued");
    expect(after1.gpu_profile).toBe("l4");
    expect(tgMessages.some((m) => m.text.includes("Runtime Colab Nyasar"))).toBe(true);

    // Attempt 2 on L4 (+31s) -> 412 again -> falls back to T4 immediately (+1s) with fresh requestId!
    now += 31_000;
    await core.runAlarmTick();
    const after2 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(after2.status).toBe("queued");
    expect(after2.gpu_profile).toBe("t4");

    // Attempt 1 on T4 (+1.1s) -> SUCCEEDS!
    now += 1_100;
    await core.runAlarmTick();
    const running = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(running.status).toBe("running");
    expect(running.gpu_profile).toBe("t4");
  });

  it("7. 1-click cleanup_unowned_and_retry deletes unowned runtime, clears cooldowns, and retries immediately", async () => {
    const core = makeCore();
    listRuntimesPayload = ["runtimes/r-zombie-99"];
    createResponder = () => new Response('{"text":"Precondition check failed."}', { status: 412 });

    await core.callMcpTool("lock_runtime", { gpu_profile: "l4", hunt_minutes: 60 });
    await core.runAlarmTick();

    // Extract callback_data for cleanup_unowned_and_retry from TG message
    const promptMsg = tgMessages.find((m) => m.text.includes("Runtime Colab Nyasar"));
    expect(promptMsg).toBeDefined();
    const rows = promptMsg!.keyboard as Array<Array<{ callback_data?: string }>>;
    const cbData = rows[0]![0]!.callback_data!;
    expect(cbData.startsWith("a:")).toBe(true);

    // Now unblock create_runtime and simulate user tapping the 1-click cleanup button
    createResponder = () => null;
    const req = new Request("https://hub.example.workers.dev/telegram/webhook", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Telegram-Bot-Api-Secret-Token": "tg_wh_sec",
      },
      body: JSON.stringify({
        callback_query: {
          id: "cq_cleanup_1",
          data: cbData,
          message: { message_id: 11, chat: { id: 998877 } },
        },
      }),
    });
    const res = await core.handleTelegram(req);
    expect(res.status).toBe(200);
    expect(deletedRuntimes).toContain("runtimes/r-zombie-99");
    expect(getEffectiveProvisionCooldownUntil(store.sql, "l4", now)).toBe(0);
    expect(alarmAt).not.toBeNull();

    // Next tick acquires & locks L4 cleanly!
    now += 300;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/r-gpu-1")?.locked).toBe(1);
  });
});
