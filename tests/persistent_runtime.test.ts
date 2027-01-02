import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import { getCuUsageSummary } from "../src/do/cu_ledger";
import { getPoolOccupancy, pickNextEligibleJob } from "../src/do/scheduler";
import { applyColabWebhook, cancelJobState, enqueueSubmission, resumeJobState } from "../src/do/state";
import {
  getActiveRuntimeByName,
  getCpuLockRequest,
  getGpuLockRequest,
  listActiveRuntimes,
} from "../src/do/runtime_pool";
import { TelegramClient, type InlineButton } from "../src/telegram/client";
import { handleTelegramWebhook } from "../src/telegram/webhook";
import type { ActiveRuntimeRow, Env, JobRow, RuntimeSessionRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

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

function extractSecretFromBootstrap(
  fetchCalls: Array<{ url: string; body?: string }>,
  indexFromEnd = 1
): string {
  const execCalls = fetchCalls.filter(
    (c) => c.url.includes("colaboratory") && c.body?.includes("execute_code")
  );
  const call = execCalls[execCalls.length - indexFromEnd]!;
  const rpcBody = JSON.parse(call.body!) as { params: { arguments: { code: string } } };
  const b64Match = rpcBody.params.arguments.code.match(/_CFG_B64\s*=\s*"([A-Za-z0-9+/=]+)"/);
  const cfg = JSON.parse(Buffer.from(b64Match![1]!, "base64").toString("utf-8")) as {
    job_secret: string;
  };
  return cfg.job_secret;
}

describe("Persistent Runtime Pool, Manual Teardown, Watchdog & Kunci GPU", () => {
  let store: MockDoSqlite;
  let env: Env;
  let alarmAt: number | null;
  let now: number;
  let fetchCalls: Array<{ url: string; method: string; body?: string }>;
  let tgMessages: Array<{ method: string; text: string; keyboard?: InlineButton[][] }>;
  let colabRuntimesOnServer: string[];
  let eligibleSpecs: Array<Record<string, unknown>>;
  let createCalls: number;
  let deleteCalls: number;
  let executeCodeOverride:
    | ((runtime: string, code: string) => Response | null)
    | null;
  let createRuntimeOverride: ((spec: unknown) => Response | null) | null;

  function makeCore(customEnv?: Env): OrchestratorCore {
    return new OrchestratorCore(
      customEnv ?? env,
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
      async (input, init) => {
        const url =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.toString()
              : input.url;
        const bodyStr = typeof init?.body === "string" ? init.body : undefined;
        fetchCalls.push({ url, method: init?.method ?? "GET", body: bodyStr });

        if (url.includes("oauth2.googleapis.com/token")) {
          return Response.json({
            access_token: "at_refreshed",
            expires_in: 3600,
            token_type: "Bearer",
          });
        }

        if (url.includes("colaboratory.googleapis.com/mcp")) {
          const rpc = JSON.parse(String(bodyStr)) as {
            id: number;
            params: { name: string; arguments: Record<string, unknown> };
          };
          const tool = rpc.params.name;
          if (tool === "list_runtime_specs") {
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [{ type: "text", text: JSON.stringify({ runtimeSpecs: eligibleSpecs }) }],
              },
            });
          }
          if (tool === "create_runtime") {
            createCalls++;
            if (createRuntimeOverride) {
              const custom = createRuntimeOverride(rpc.params.arguments);
              if (custom) return custom;
            }
            const name = `runtimes/rt_${createCalls}`;
            colabRuntimesOnServer.push(name);
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: JSON.stringify({ name }) }] },
            });
          }
          if (tool === "execute_code") {
            const rt = String(rpc.params.arguments.runtime ?? "");
            const code = String(rpc.params.arguments.code ?? "");
            if (executeCodeOverride) {
              const custom = executeCodeOverride(rt, code);
              if (custom) return custom;
            }
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: "BOOTSTRAP_OK" }] },
            });
          }
          if (tool === "delete_runtime") {
            deleteCalls++;
            const rt = String(rpc.params.arguments.name ?? "");
            colabRuntimesOnServer = colabRuntimesOnServer.filter((x) => x !== rt);
            return Response.json({ jsonrpc: "2.0", id: rpc.id, result: { content: [] } });
          }
          if (tool === "list_runtimes") {
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [
                  {
                    type: "text",
                    text: JSON.stringify({
                      runtimes: colabRuntimesOnServer.map((n) => ({ name: n })),
                    }),
                  },
                ],
              },
            });
          }
        }

        if (url.includes("googleapis.com/drive/v3/files")) {
          if ((init?.method ?? "GET") === "POST") {
            return Response.json({ id: "fld_out" });
          }
          if (url.includes("fields=id,trashed")) {
            return Response.json({ id: "fld_ok", trashed: false });
          }
          return Response.json({ files: [] });
        }

        if (url.includes("api.telegram.org/bot")) {
          const parsedBody = bodyStr ? (JSON.parse(bodyStr) as Record<string, unknown>) : {};
          if (url.endsWith("/sendMessage") || url.endsWith("/editMessageText")) {
            tgMessages.push({
              method: url.endsWith("/sendMessage") ? "sendMessage" : "editMessageText",
              text: String(parsedBody.text ?? ""),
              keyboard: (
                parsedBody.reply_markup as { inline_keyboard?: InlineButton[][] } | undefined
              )?.inline_keyboard,
            });
          }
          return Response.json({ ok: true, result: { message_id: 100 + tgMessages.length } });
        }

        return new Response("Not Found", { status: 404 });
      },
      () => now
    );
  }

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
    alarmAt = null;
    now = BASE_NOW;
    fetchCalls = [];
    tgMessages = [];
    colabRuntimesOnServer = [];
    createCalls = 0;
    deleteCalls = 0;
    executeCodeOverride = null;
    createRuntimeOverride = null;
    eligibleSpecs = [
      { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_HIGHMEM" } },
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" } },
    ];
  });

  it("1. keeps persistent GPU idle after job completion & reuses same runtime_name without create_runtime", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    const sub1 = await core.callMcpTool("submit_colab_job", {
      name: "OCR 1",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const j1Id = (sub1.data as { job_id: string }).job_id;

    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    const j1After = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j1Id).one();
    expect(j1After.runtime_name).toBe("runtimes/rt_1");

    const sec1 = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(j1Id, sec1, { event: "completed", summary_file_id: "s1" });

    // Released to pool instead of pending_delete!
    const j1Done = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j1Id).one();
    expect(j1Done.runtime_cleanup_state).toBe("released_to_pool");
    const rt = getActiveRuntimeByName(store.sql, "runtimes/rt_1")!;
    expect(rt.state).toBe("idle");
    expect(rt.current_job_id).toBeNull();
    expect(getPoolOccupancy(store.sql).gpu).toBe(1);

    // Advance 3s: alarm runs, 0 delete_runtime calls!
    now += 3_000;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(0);
    expect(tgMessages.some((m) => m.text.includes("tetap menyala (siap pakai)"))).toBe(true);

    // Job 2 on L4 immediately reuses runtimes/rt_1 with 0 create_runtime calls
    const sub2 = await core.callMcpTool("submit_colab_job", {
      name: "OCR 2",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const j2Id = (sub2.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();

    expect(createCalls).toBe(1);
    const j2After = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j2Id).one();
    expect(j2After.status).toBe("running");
    expect(j2After.runtime_name).toBe("runtimes/rt_1");
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("busy");
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.current_job_id).toBe(j2Id);

    // Stale webhook from Job 1 is rejected AND cannot overwrite Job 2's busy runtime
    const staleRes = applyColabWebhook(store.sql, store.tx, j1Id, { event: "completed" }, now + 100);
    expect(staleRes.accepted).toBe(false);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("busy");
  });

  it("2. handles cancel -> draining -> idle, allows resume on released_to_pool, and tears down fatal CUDA OOM", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    const sub1 = await core.callMcpTool("submit_colab_job", {
      name: "CancelMe",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const j1Id = (sub1.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();

    // Cancel running job on persistent T4 -> goes to 'draining', NOT pending_delete
    await core.callMcpTool("control_job", { job_id: j1Id, action: "cancel" });
    const j1Cancelled = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j1Id).one();
    expect(j1Cancelled.status).toBe("cancelled");
    expect(j1Cancelled.runtime_cleanup_state).toBe("released_to_pool");
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("draining");

    // Resume works even when runtime_cleanup_state = 'released_to_pool'
    const res1 = resumeJobState(store.sql, store.tx, j1Id, now + 500);
    expect(res1.ok).toBe(true);

    // After 5s drain grace, draining promotes to idle and reuses VM for resumed job
    now += 6_000;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(0);
    expect(createCalls).toBe(1);
    const j1Resumed = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j1Id).one();
    expect(j1Resumed.status).toBe("running");
    expect(j1Resumed.runtime_name).toBe("runtimes/rt_1");

    // Fatal CUDA OOM on unlocked persistent VM triggers teardown instead of keeping unhealthy VM
    const sec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(j1Id, sec, {
      event: "failed",
      error: "torch.OutOfMemoryError: CUDA out of memory",
    });
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("pending_delete");
    now += 2_500;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")).toBeNull();
  });

  it("3. recovers from silent Colab preemption on reuse (execute_code 404 -> re-queue -> new VM)", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    const sub1 = await core.callMcpTool("submit_colab_job", {
      name: "J1",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const j1Id = (sub1.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const sec1 = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(j1Id, sec1, { event: "completed" });

    // Simulate Google Colab silently reaping runtimes/rt_1 while idle
    executeCodeOverride = (rt) => {
      if (rt === "runtimes/rt_1") {
        return new Response("Not Found", { status: 404 });
      }
      return null;
    };

    const sub2 = await core.callMcpTool("submit_colab_job", {
      name: "J2",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const j2Id = (sub2.data as { job_id: string }).job_id;

    // Tick 1 tries reuse -> gets 404 -> cleans up stale runtime and re-queues job
    now += 300;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")).toBeNull();
    const j2Requeued = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j2Id).one();
    expect(j2Requeued.status).toBe("queued");
    expect(j2Requeued.runtime_name).toBeNull();

    // Tick 2 creates fresh runtimes/rt_2
    now += 1_500;
    await core.runAlarmTick();
    expect(createCalls).toBe(2);
    const j2Running = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j2Id).one();
    expect(j2Running.status).toBe("running");
    expect(j2Running.runtime_name).toBe("runtimes/rt_2");
  });

  it("4. enforces cross-pool CPU reuse only with downstream GPU stage, PARENT_STAGE_READY_SQL, and unlocked eviction", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // Seed an unlocked idle L4 runtime
    const subInit = await core.callMcpTool("submit_colab_job", {
      name: "WarmL4",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const warmId = (subInit.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const warmSec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(warmId, warmSec, { event: "completed" });
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("idle");

    // Standalone CPU job should NOT hijack unlocked L4 (provisions separate CPU VM)
    const subCpu = await core.callMcpTool("submit_colab_job", {
      name: "StandaloneCPU",
      recipe: "download_to_drive",
      gpu_profile: "cpu",
      recipe_params: { urls: ["https://example.com/a.pdf"] },
    });
    const cpuId = (subCpu.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(2);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, cpuId).one().runtime_name).toBe("runtimes/rt_2");

    // Clean up CPU VM
    const cpuSec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(cpuId, cpuSec, { event: "completed" });
    now += 2_500;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1); // ephemeral CPU VM deleted

    // Pipeline CPU -> GPU stage: Stage 1 (CPU) DOES reuse idle L4, then Stage 2 runs on same L4 immediately!
    const pipe = await core.callMcpTool("submit_colab_job", {
      name: "PipeDL+OCR",
      stages: [
        { name: "DL", recipe: "download_to_drive", gpu_profile: "cpu", params: { urls: ["https://x"] } },
        { name: "OCR", recipe: "ocr_pdf_to_drive", gpu_profile: "l4", params: {} },
      ],
    });
    const [s0Id, s1Id] = (pipe.data as { jobs: Array<{ job_id: string }> }).jobs.map((j) => j.job_id);
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(2); // still 2! reused L4!
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, s0Id).one().runtime_name).toBe("runtimes/rt_1");

    const s0Sec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(s0Id!, s0Sec, { event: "completed", drive_output_folder_id: "fld_s0" });
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, s0Id).one().runtime_cleanup_state).toBe("released_to_pool");

    // Stage 2 is immediately eligible despite Stage 1 having released_to_pool (PARENT_STAGE_READY_SQL)
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(2);
    const s1Row = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, s1Id).one();
    expect(s1Row.status).toBe("running");
    expect(s1Row.runtime_name).toBe("runtimes/rt_1");

    // Complete Stage 2, then submit strict T4 job -> unlocked idle L4 gets evicted (when strict)
    const s1Sec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(s1Id!, s1Sec, { event: "completed" });
    await core.callMcpTool("submit_colab_job", {
      name: "StrictT4",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
      fallback_policy: "strict",
    });

    // Tick 1 evicts incompatible unlocked L4
    now += 300;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("pending_delete");
    // Tick 2 deletes L4 and provisions T4
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(3);
  });

  it("5. Kunci GPU (/kunci_gpu + lock_runtime): acquires GPU, enforces no silent downgrade, periodic check-in & auto-teardown", async () => {
    seedValidOAuth(store);
    const core = makeCore();
    const tg = new TelegramClient(env, store.sql, async (input, init) => {
      const url = String(input);
      const bodyStr = typeof init?.body === "string" ? init.body : undefined;
      const body = bodyStr ? (JSON.parse(bodyStr) as Record<string, unknown>) : {};
      if (url.endsWith("/sendMessage") || url.endsWith("/editMessageText")) {
        tgMessages.push({
          method: url.endsWith("/sendMessage") ? "sendMessage" : "editMessageText",
          text: String(body.text ?? ""),
          keyboard: (body.reply_markup as { inline_keyboard?: InlineButton[][] } | undefined)?.inline_keyboard,
        });
      }
      return Response.json({ ok: true, result: { message_id: 200 + tgMessages.length } });
    });

    const sendTgText = (text: string) =>
      handleTelegramWebhook(
        new Request("https://hub.example.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text } }),
        }),
        env,
        {
          sql: store.sql,
          tx: store.tx,
          tg,
          baseUrl: "https://hub.example.workers.dev",
          scheduleAlarm: async () => {
            await core.recomputeNextAlarm();
          },
          nowMs: now,
        }
      );

    // Case A: A100 unavailable -> strict NO silent downgrade; offers available T4/L4 buttons
    eligibleSpecs = [
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_HIGHMEM" } },
    ];
    await sendTgText("/kunci_gpu a100");
    expect(getGpuLockRequest(store.sql)?.profile).toBe("a100");
    await core.runAlarmTick();
    expect(createCalls).toBe(0);
    expect(getGpuLockRequest(store.sql)).toBeNull();
    const unavailMsg = tgMessages[tgMessages.length - 1]!;
    expect(unavailMsg.text).toContain("tidak tersedia");
    expect(unavailMsg.keyboard?.flat().some((b) => b.text.includes("Kunci L4"))).toBe(true);

    // Case B: User taps [Kunci L4] -> alarm creates and locks runtimes/rt_1
    const l4Btn = unavailMsg.keyboard!.flat().find((b) => b.text.includes("Kunci L4"))!;
    await handleTelegramWebhook(
      new Request("https://hub.example.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_lock_l4",
            data: l4Btn.callback_data,
            message: { message_id: 201, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.example.workers.dev",
        scheduleAlarm: async () => {
          await core.recomputeNextAlarm();
        },
        nowMs: now,
      }
    );

    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    const lockedRt = getActiveRuntimeByName(store.sql, "runtimes/rt_1")!;
    expect(lockedRt.locked).toBe(1);
    expect(lockedRt.state).toBe("idle");
    expect(lockedRt.gpu_profile).toBe("l4");
    expect(tgMessages.some((m) => m.text.includes("Berhasil Dinyalakan &amp; Dikunci"))).toBe(true);

    // Locked L4 runs an implicit-CPU job immediately without eviction or create_runtime!
    const cpuOnLocked = await core.callMcpTool("submit_colab_job", {
      name: "QuickDL",
      recipe: "download_to_drive",
      recipe_params: { urls: ["https://x"] },
    });
    const cpuJobId = (cpuOnLocked.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, cpuJobId).one().runtime_name).toBe("runtimes/rt_1");
    const cpuSec = extractSecretFromBootstrap(fetchCalls, 1);

    // Advance 63m while BUSY with periodic heartbeats -> check-in prompt MUST NOT fire while busy!
    for (let step = 0; step < 7; step++) {
      now += 9 * 60_000;
      await core.handleColabWebhook(cpuJobId, cpuSec, { event: "heartbeat" });
      await core.runAlarmTick();
    }
    expect(tgMessages.some((m) => m.text.includes("Masih Dipakai?"))).toBe(false);

    // Finish CPU job -> runtime returns to idle, last_active_at updated
    await core.handleColabWebhook(cpuJobId, cpuSec, { event: "completed" });

    // Advance 60m idle -> bot sends "Masih Dipakai?" check-in with [Masih Dipakai] and [Matikan GPU]
    now += 60 * 60_000 + 100;
    await core.runAlarmTick();
    const checkinMsg = tgMessages.find((m) => m.text.includes("Masih Dipakai?"))!;
    expect(checkinMsg).toBeDefined();
    const keepBtn = checkinMsg.keyboard!.flat().find((b) => b.text.includes("Masih Dipakai"))!;

    // User taps [Masih Dipakai] -> resets checkin_deadline_at and keeps GPU locked!
    now += 5 * 60_000;
    await handleTelegramWebhook(
      new Request("https://hub.example.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_keep",
            data: keepBtn.callback_data,
            message: { message_id: 210, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.example.workers.dev",
        scheduleAlarm: async () => {
          await core.recomputeNextAlarm();
        },
        nowMs: now,
      }
    );
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.checkin_deadline_at).toBeNull();
    expect(deleteCalls).toBe(0);

    // Advance 60m -> second check-in sent; user ignores for 15m -> watchdog marks pending_delete -> next tick deletes!
    now += 60 * 60_000 + 100;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.checkin_deadline_at).not.toBeNull();
    now += 15 * 60_000 + 100;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("pending_delete");
    now += 300;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")).toBeNull();
    const closedSession = store.sql
      .exec<RuntimeSessionRow>(`SELECT * FROM runtime_sessions WHERE runtime_name = 'runtimes/rt_1'`)
      .one();
    expect(closedSession.release_reason).toBe("locked_checkin_timeout");
  });

  it("6. unlocked Dead-Man's Switch per-profile timers (A100 15m warn / 30m TTL) & idle liveness preemption check", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "A100Work",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "a100",
      confirm_high_cost: true,
    });
    const jobId = (sub.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const sec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(jobId, sec, { event: "completed" });

    // A100 warn at 15m
    now += 15 * 60_000 + 100;
    await core.runAlarmTick();
    expect(tgMessages.some((m) => m.text.includes("A100") && m.text.includes("Menganggur"))).toBe(true);
    expect(deleteCalls).toBe(0);

    // A100 hard teardown at 30m -> watchdog marks pending_delete, next tick deletes
    now += 15 * 60_000 + 100;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("pending_delete");
    now += 300;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")).toBeNull();

    // Test 10m idle liveness check detecting preemption while idle
    const sub2 = await core.callMcpTool("submit_colab_job", {
      name: "L4Preempt",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const j2Id = (sub2.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const sec2 = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(j2Id, sec2, { event: "completed" });

    // Lock it, then remove from colabRuntimesOnServer
    await core.callMcpTool("lock_runtime", { gpu_profile: "l4" });
    colabRuntimesOnServer = [];
    now += 10 * 60_000 + 100;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_2")).toBeNull();
    expect(tgMessages.some((m) => m.text.includes("Terputus oleh Google Colab"))).toBe(true);
  });

  it("7. supports MCP release_runtime, /lepas_gpu on busy GPU, /stopall, accurate CU ledger, and HTTP 412 global cooldown without tier downgrade", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // 412 Precondition check failed on create_runtime triggers global 30s cooldown & blocks a 2nd queued GPU job without downgrading L4 -> T4
    let fail412Once = true;
    createRuntimeOverride = () => {
      if (fail412Once) {
        fail412Once = false;
        return new Response('{"text":"Precondition check failed."}', { status: 412 });
      }
      return null;
    };

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "Job412",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const jId = (sub.data as { job_id: string }).job_id;

    const subSibling = await core.callMcpTool("submit_colab_job", {
      name: "Sibling412",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const siblingId = (subSibling.data as { job_id: string }).job_id;

    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    const after412 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jId).one();
    expect(after412.status).toBe("queued");
    expect(after412.gpu_profile).toBe("l4");

    // At +20s (< 30s cooldown), NEITHER Job412 NOR Sibling412 may call create_runtime (prevents retry storm!)
    now += 20_000;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, siblingId).one().status).toBe("queued");

    // Advance past 30s cooldown -> Job412 provisions cleanly on L4 (never downgraded!)
    now += 15_000;
    await core.runAlarmTick();
    const running412 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jId).one();
    expect(running412.status).toBe("running");
    expect(running412.gpu_profile).toBe("l4");
    await core.callMcpTool("control_job", { job_id: siblingId, action: "cancel" });

    // release_runtime without force rejects while busy
    const relBusy = await core.callMcpTool("release_runtime", { pool: "gpu" });
    expect(relBusy.isError).toBe(true);

    // release_runtime with force: true cancels job & tears down runtime
    const relForce = await core.callMcpTool("release_runtime", { pool: "gpu", force: true });
    expect(relForce.isError).toBe(false);
    now += 300;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jId).one().status).toBe("cancelled");

    // CU Ledger tracks runtime_sessions without double-counting multiple jobs on one VM
    const subA = await core.callMcpTool("submit_colab_job", {
      name: "CuA",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const jA = (subA.data as { job_id: string }).job_id;
    now += 1000;
    await core.runAlarmTick();
    const secA = extractSecretFromBootstrap(fetchCalls, 1);
    now += 30 * 60_000;
    await core.handleColabWebhook(jA, secA, { event: "completed" });
    const subB = await core.callMcpTool("submit_colab_job", {
      name: "CuB",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const jB = (subB.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const secB = extractSecretFromBootstrap(fetchCalls, 1);
    now += 30 * 60_000;
    await core.handleColabWebhook(jB, secB, { event: "completed" });

    // Lock + verify CU ledger & Telegram /lepas_gpu release
    await core.callMcpTool("lock_runtime", { gpu_profile: "l4" });
    const cuSummary = getCuUsageSummary(store.sql, now);
    // rt_1 (cancelled quickly ~0 CU) + rt_3 (~1h L4 = ~4.82 CU)
    expect(cuSummary.total_all_time_cu).toBeGreaterThan(4.5);
    expect(cuSummary.total_all_time_cu).toBeLessThan(5.2);

    // alertUnownedRuntimes ignores tracked idle runtimes
    expect(listActiveRuntimes(store.sql, ["idle"]).length).toBe(1);
    expect(pickNextEligibleJob(store.sql, now, { gpu: 1, cpu: 2 })).toBeNull();

    // /lepas_gpu releases locked idle GPU cleanly via Telegram
    const tg = new TelegramClient(env, store.sql, async (input, init) => {
      const url = String(input);
      const bodyStr = typeof init?.body === "string" ? init.body : undefined;
      const body = bodyStr ? (JSON.parse(bodyStr) as Record<string, unknown>) : {};
      if (url.endsWith("/sendMessage") || url.endsWith("/editMessageText")) {
        tgMessages.push({
          method: url.endsWith("/sendMessage") ? "sendMessage" : "editMessageText",
          text: String(body.text ?? ""),
          keyboard: (body.reply_markup as { inline_keyboard?: InlineButton[][] } | undefined)?.inline_keyboard,
        });
      }
      return Response.json({ ok: true, result: { message_id: 300 + tgMessages.length } });
    });
    await handleTelegramWebhook(
      new Request("https://hub.example.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 9, chat: { id: 998877 }, text: "/lepas_gpu" } }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.example.workers.dev",
        scheduleAlarm: async () => {
          await core.recomputeNextAlarm();
        },
        nowMs: now,
      }
    );
    expect(tgMessages.some((m) => m.text.includes("GPU Dimatikan"))).toBe(true);
    now += 300;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(2);
    expect(listActiveRuntimes(store.sql)).toHaveLength(0);
  });

  it("8. NEVER auto-deletes locked or persistent runtime on execute_code timeout/error; marks busy_probe -> idle and requires force=true for locked release_runtime", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // Provision and lock an L4 runtime
    const sub1 = await core.callMcpTool("submit_colab_job", {
      name: "WarmLock",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const j1Id = (sub1.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    const sec1 = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(j1Id, sec1, { event: "completed" });
    await core.callMcpTool("lock_runtime", { gpu_profile: "l4" });
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.locked).toBe(1);

    // Simulate execute_code timeout on reused locked runtime
    executeCodeOverride = () => {
      throw new DOMException("The operation was aborted", "AbortError");
    };
    const sub2 = await core.callMcpTool("submit_colab_job", {
      name: "ExecTimeoutLocked",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "l4",
    });
    const j2Id = (sub2.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();

    const j2After = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j2Id).one();
    expect(j2After.status).toBe("failed");
    expect(j2After.runtime_cleanup_state).toBe("released_to_pool");

    const rtAfterTimeout = getActiveRuntimeByName(store.sql, "runtimes/rt_1")!;
    expect(rtAfterTimeout.state).toBe("busy_probe");
    expect(rtAfterTimeout.locked).toBe(1);
    expect(rtAfterTimeout.current_job_id).toBeNull();

    // Advance past grace period -> promotes back to idle with ZERO delete_runtime calls
    executeCodeOverride = null;
    now += 6_000;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(0);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("idle");

    // MCP release_runtime without force=true MUST reject on locked idle runtime
    const relNoForce = await core.callMcpTool("release_runtime", { pool: "gpu" });
    expect(relNoForce.isError).toBe(true);
    expect(deleteCalls).toBe(0);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.locked).toBe(1);

    // MCP release_runtime with force=true explicitly deletes the locked runtime
    const relForce = await core.callMcpTool("release_runtime", { pool: "gpu", force: true });
    expect(relForce.isError).toBe(false);
    now += 300;
    await core.runAlarmTick();
    expect(deleteCalls).toBe(1);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")).toBeNull();
  });

  it("9. separates user script errors (exit 1) from infra failures: marks failed without auto-resume and preserves persistent/locked VM", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "BadUserScript",
      recipe: "custom_script",
      gpu_profile: "t4",
      custom_code: "import sys; sys.exit(1)",
    });
    const jId = (sub.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    await core.callMcpTool("lock_runtime", { gpu_profile: "t4" });
    const execCountBefore = fetchCalls.filter((c) => c.body?.includes("execute_code")).length;

    const sec = extractSecretFromBootstrap(fetchCalls, 1);
    await core.handleColabWebhook(jId, sec, {
      event: "failed",
      error: "custom_script exit 1:\nZeroDivisionError: division by zero",
      failure_kind: "user_script_error",
      exit_code: 1,
      retryable: false,
      auto_resume: false,
    });

    const jobRow = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jId).one();
    expect(jobRow.status).toBe("failed");
    expect(jobRow.resume_from_checkpoint).toBe(0);
    expect(jobRow.next_provision_at).toBeNull();
    expect(jobRow.runtime_cleanup_state).toBe("released_to_pool");

    // Next alarm tick must NOT auto-resume or fire a second execute_code or delete the locked VM
    now += 6_000;
    await core.runAlarmTick();
    const execCountAfter = fetchCalls.filter((c) => c.body?.includes("execute_code")).length;
    expect(execCountAfter).toBe(execCountBefore);
    expect(deleteCalls).toBe(0);
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("idle");
  });

  it("10. honors explicit gpu_profile (t4_highmem) and lost locked profile without silent downgrade to t4 unless fallback_policy explicitly allows it", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // Only standard T4 and CPU available; t4_highmem is NOT available
    eligibleSpecs = [
      { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
    ];

    // Case A: Explicit gpu_profile: "t4_highmem" WITHOUT fallback_policy -> must NOT silently downgrade to t4
    const subStrict = await core.callMcpTool("submit_colab_job", {
      name: "ExplicitHighMem",
      recipe: "custom_script",
      gpu_profile: "t4_highmem",
      custom_code: "print('hi')",
    });
    const jStrictId = (subStrict.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();

    const jStrict = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jStrictId).one();
    expect(jStrict.status).toBe("failed");
    expect(jStrict.gpu_profile).toBe("t4_highmem");
    expect(createCalls).toBe(0);

    // Case B: Explicit gpu_profile: "t4_highmem" WITH explicit fallback_policy: "smart_gpu" -> step-down to t4 IS permitted
    const subFallback = await core.callMcpTool("submit_colab_job", {
      name: "ExplicitAllowFallback",
      recipe: "custom_script",
      gpu_profile: "t4_highmem",
      fallback_policy: "smart_gpu",
      custom_code: "print('hi')",
    });
    const jFbId = (subFallback.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();

    const jFb = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jFbId).one();
    expect(jFb.status).toBe("queued");
    expect(jFb.gpu_profile).toBe("t4");
  });

  it("11. respects explicit gpu_profile='cpu' (_explicit_gpu_profile=true) and never diverts to locked L4", async () => {
    seedValidOAuth(store);
    const { registerActiveRuntime } = await import("../src/do/runtime_pool");
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
    });

    const core = makeCore();
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "ExplicitCpuMerge",
      recipe: "merge_corpora",
      gpu_profile: "cpu",
      drive_input: "drv_1",
      drive_inputs: ["drv_1", "drv_2"],
    });
    expect(sub.isError).toBe(false);
    const jobId = (sub.data as { job_id: string }).job_id;

    now += 300;
    await core.runAlarmTick();

    const job = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(job.gpu_profile).toBe("cpu");
    expect(job.pool).toBe("cpu");
    // Must provision a separate CPU runtime rather than reusing locked_l4
    expect(createCalls).toBe(1);
    expect(job.runtime_name).toBe("runtimes/rt_1");
    expect(job.runtime_name).not.toBe("runtimes/locked_l4");
  });

  it("12. Persistent CPU Lock: locks CPU once, reuses across 2+ CPU jobs with only 1x create_runtime, never auto-deletes on idle, and sends lightweight idle keepalive", async () => {
    seedValidOAuth(store);
    eligibleSpecs.push({
      eligible: true,
      key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_HIGHMEM" },
    });
    const core = makeCore();

    // Lock CPU via MCP lock_runtime
    const lockRes = await core.callMcpTool("lock_runtime", { gpu_profile: "cpu" });
    expect(lockRes.isError).toBe(false);
    expect((lockRes.data as { status: string; pool: string }).status).toBe("acquiring");
    expect((lockRes.data as { pool: string }).pool).toBe("cpu");
    expect(getCpuLockRequest(store.sql)?.profile).toBe("cpu");
    expect(getGpuLockRequest(store.sql)).toBeNull();

    // Alarm acquires and locks runtimes/rt_1 in pool='cpu'
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    expect(getCpuLockRequest(store.sql)).toBeNull();
    const lockedCpu = getActiveRuntimeByName(store.sql, "runtimes/rt_1")!;
    expect(lockedCpu.pool).toBe("cpu");
    expect(lockedCpu.gpu_profile).toBe("cpu");
    expect(lockedCpu.locked).toBe(1);
    expect(lockedCpu.retention_mode).toBe("persistent");
    expect(lockedCpu.state).toBe("idle");

    // Job 1 (CPU) reuses runtimes/rt_1 with 0 new create_runtime calls
    const sub1 = await core.callMcpTool("submit_colab_job", {
      name: "CPU Job 1",
      recipe: "download_to_drive",
      gpu_profile: "cpu",
      recipe_params: { urls: ["https://example.com/1.pdf"] },
    });
    const j1Id = (sub1.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j1Id).one().runtime_name).toBe("runtimes/rt_1");

    // While BUSY, advance 10m with heartbeat: lightweight keepalive "pass" MUST NOT fire while busy!
    const sec1 = extractSecretFromBootstrap(fetchCalls, 1);
    const passCountBeforeBusy = fetchCalls.filter(
      (c) => c.body?.includes("execute_code") && c.body?.includes('"code":"pass"')
    ).length;
    now += 10 * 60_000;
    await core.handleColabWebhook(j1Id, sec1, { event: "heartbeat" });
    await core.runAlarmTick();
    const passCountAfterBusy = fetchCalls.filter(
      (c) => c.body?.includes("execute_code") && c.body?.includes('"code":"pass"')
    ).length;
    expect(passCountAfterBusy).toBe(passCountBeforeBusy);

    // Complete Job 1 -> CPU returns to idle (NOT pending_delete!)
    await core.handleColabWebhook(j1Id, sec1, { event: "completed" });
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.state).toBe("idle");
    expect(getActiveRuntimeByName(store.sql, "runtimes/rt_1")!.locked).toBe(1);

    // Advance 3 hours idle in 30m increments:
    // - lightweight keepalive execute_code("pass") fires
    // - ZERO check-in "Masih Dipakai?" prompts
    // - ZERO auto-delete!
    for (let i = 0; i < 6; i++) {
      now += 30 * 60_000;
      await core.runAlarmTick();
    }
    expect(deleteCalls).toBe(0);
    expect(tgMessages.some((m) => m.text.includes("Masih Dipakai?"))).toBe(false);
    expect(
      fetchCalls.some((c) => c.body?.includes("execute_code") && c.body?.includes('"code":"pass"'))
    ).toBe(true);
    const stillLocked = getActiveRuntimeByName(store.sql, "runtimes/rt_1")!;
    expect(stillLocked.state).toBe("idle");
    expect(stillLocked.locked).toBe(1);

    // Job 2 (CPU) reuses the exact same locked CPU VM (still only 1x create_runtime!)
    const sub2 = await core.callMcpTool("submit_colab_job", {
      name: "CPU Job 2",
      recipe: "merge_corpora",
      gpu_profile: "cpu",
      drive_input: "drv_1",
      drive_inputs: ["drv_1", "drv_2"],
    });
    const j2Id = (sub2.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(1);
    const j2 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j2Id).one();
    expect(j2.status).toBe("running");
    expect(j2.runtime_name).toBe("runtimes/rt_1");
  });

  it("13. Coexistence & isolated release: locked GPU and locked CPU live independently; release_runtime(pool:'cpu') never touches GPU and default release never touches CPU", async () => {
    seedValidOAuth(store);
    eligibleSpecs.push({
      eligible: true,
      key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_HIGHMEM" },
    });
    const core = makeCore();

    // Lock both GPU (L4) and CPU (cpu_highram) at the same time
    const lockGpu = await core.callMcpTool("lock_runtime", { gpu_profile: "l4" });
    const lockCpu = await core.callMcpTool("lock_runtime", { gpu_profile: "cpu_highram" });
    expect(lockGpu.isError).toBe(false);
    expect(lockCpu.isError).toBe(false);
    expect(getGpuLockRequest(store.sql)?.profile).toBe("l4");
    expect(getCpuLockRequest(store.sql)?.profile).toBe("cpu_highram");

    // Status exposes both pending locks
    const statusPending = await core.callMcpTool("get_job_status", {});
    const pendingData = statusPending.data as {
      pending_gpu_lock: { profile: string } | null;
      pending_cpu_lock: { profile: string } | null;
    };
    expect(pendingData.pending_gpu_lock?.profile).toBe("l4");
    expect(pendingData.pending_cpu_lock?.profile).toBe("cpu_highram");

    // Alarm acquires BOTH runtimes independently
    now += 300;
    await core.runAlarmTick();
    expect(createCalls).toBe(2);
    const active = listActiveRuntimes(store.sql, ["idle"]);
    const gpuRt = active.find((r) => r.pool === "gpu")!;
    const cpuRt = active.find((r) => r.pool === "cpu")!;
    expect(gpuRt.gpu_profile).toBe("l4");
    expect(gpuRt.locked).toBe(1);
    expect(cpuRt.gpu_profile).toBe("cpu_highram");
    expect(cpuRt.locked).toBe(1);

    // release_runtime(pool:'cpu') without force rejects on locked CPU (anti-accident guard)
    const relNoForce = await core.callMcpTool("release_runtime", { pool: "cpu" });
    expect(relNoForce.isError).toBe(true);
    expect(deleteCalls).toBe(0);

    // release_runtime(pool:'cpu', force:true) immediately calls delete_runtime ONLY on CPU; GPU L4 stays untouched!
    const relCpu = await core.callMcpTool("release_runtime", { pool: "cpu", force: true });
    expect(relCpu.isError).toBe(false);
    expect(deleteCalls).toBe(1);
    expect(getActiveRuntimeByName(store.sql, cpuRt.runtime_name)).toBeNull();
    expect(getActiveRuntimeByName(store.sql, gpuRt.runtime_name)?.locked).toBe(1);

    // Re-lock CPU, then call legacy release_runtime({ force: true }) WITHOUT pool -> defaults to 'gpu' and leaves CPU untouched!
    await core.callMcpTool("lock_runtime", { gpu_profile: "cpu" });
    now += 300;
    await core.runAlarmTick();
    const cpuRt2 = listActiveRuntimes(store.sql, ["idle"]).find((r) => r.pool === "cpu")!;
    expect(cpuRt2.locked).toBe(1);

    const relDefault = await core.callMcpTool("release_runtime", { force: true });
    expect(relDefault.isError).toBe(false);
    expect(deleteCalls).toBe(2);
    expect(getActiveRuntimeByName(store.sql, gpuRt.runtime_name)).toBeNull();
    expect(getActiveRuntimeByName(store.sql, cpuRt2.runtime_name)?.locked).toBe(1);
  });

  it("14. Colab server disconnect on locked CPU: detects cleanly on idle & on reuse, notifies Telegram, and re-queues without freezing queue", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // Case A: Disconnect while idle (10m liveness check)
    await core.callMcpTool("lock_runtime", { gpu_profile: "cpu" });
    now += 300;
    await core.runAlarmTick();
    const cpuRt1 = listActiveRuntimes(store.sql, ["idle"]).find((r) => r.pool === "cpu")!;
    expect(cpuRt1.locked).toBe(1);

    // Simulate Google Colab dropping CPU VM server-side (e.g. 12h limit)
    colabRuntimesOnServer = [];
    now += 10 * 60_000 + 100;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, cpuRt1.runtime_name)).toBeNull();
    expect(tgMessages.some((m) => m.text.includes("CPU") && m.text.includes("Terputus oleh Google Colab"))).toBe(true);

    // Case B: Disconnect detected on Branch A job reuse (404 Not Found) -> notifies Telegram & re-queues job cleanly!
    tgMessages = [];
    await core.callMcpTool("lock_runtime", { gpu_profile: "cpu" });
    now += 300;
    await core.runAlarmTick();
    const cpuRt2 = listActiveRuntimes(store.sql, ["idle"]).find((r) => r.pool === "cpu")!;

    executeCodeOverride = (rt) => {
      if (rt === cpuRt2.runtime_name) return new Response("Not Found", { status: 404 });
      return null;
    };

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "AfterDropCpu",
      recipe: "download_to_drive",
      gpu_profile: "cpu",
      recipe_params: { urls: ["https://example.com/b.pdf"] },
    });
    const jobId = (sub.data as { job_id: string }).job_id;

    // Tick 1: tries reuse -> 404 -> marks runtime dead, notifies Telegram, re-queues job
    now += 300;
    await core.runAlarmTick();
    expect(getActiveRuntimeByName(store.sql, cpuRt2.runtime_name)).toBeNull();
    expect(tgMessages.some((m) => m.text.includes("CPU") && m.text.includes("Terputus oleh Google Colab"))).toBe(true);
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one().status).toBe("queued");

    // Tick 2 (+1.5s): provisions fresh CPU VM without freezing queue!
    executeCodeOverride = null;
    now += 1_500;
    await core.runAlarmTick();
    const running = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(running.status).toBe("running");
    expect(running.runtime_name).not.toBe(cpuRt2.runtime_name);
  });
});
