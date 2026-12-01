import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { computeNextAlarmAt } from "../src/do/scheduler";
import { OrchestratorCore } from "../src/do/orchestrator";
import { handleMcpRequest } from "../src/mcp/handler";
import { handleGoogleOAuthCallback } from "../src/auth/google";
import { DriveClient } from "../src/drive/client";
import { TelegramClient, truncateLabel } from "../src/telegram/client";
import { handleTelegramWebhook } from "../src/telegram/webhook";
import { createTgAction } from "../src/do/state";
import { handleWorkerFetch } from "../src/router";
import type { Env, JobRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec_123",
    ADMIN_SECRET: "adm_sec_123",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_tok",
    TELEGRAM_CHAT_ID: "998877",
    TELEGRAM_WEBHOOK_SECRET: "wh_sec",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

function seedOAuth(store: MockDoSqlite, state: "valid" | "expired" = "valid") {
  store.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_1', 'rt_1', ?, ?, ?, NULL, NULL, 'colaboratory drive', ?)`,
    BASE_NOW + 3_600_000,
    BASE_NOW,
    state,
    BASE_NOW
  );
}

describe("Final Review Fixes (Critical #1-#6 & Important #1-#7)", () => {
  let store: MockDoSqlite;
  let env: Env;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
  });

  it("C1: does not resurrect a job cancelled while createRuntime fails or while executeCode is in-flight", async () => {
    seedOAuth(store);
    let now = BASE_NOW;
    let mode: "fail_create" | "cancel_during_exec" = "fail_create";
    let jobId = "";

    const core = new OrchestratorCore(
      env,
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.workers.dev",
      async (input, init) => {
        const url = String(input);
        if (url.includes("drive/v3/files")) {
          if ((init?.method ?? "GET") === "POST") return new Response(JSON.stringify({ id: "fld_1" }));
          if (url.includes("fields=id,trashed")) return new Response(JSON.stringify({ id: "fld_1", trashed: false }));
          return new Response(JSON.stringify({ files: [{ id: "fld_1" }] }));
        }
        if (url.includes("colaboratory")) {
          const body = String(init?.body ?? "");
          if (body.includes("list_runtime_specs")) {
            return new Response(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: JSON.stringify({ specs: [{ variant: "GPU", accelerator: "NVIDIA_TESLA_T4" }] }) }] } }));
          }
          if (body.includes("create_runtime")) {
            if (mode === "fail_create") {
              await core.callMcpTool("control_job", { job_id: jobId, action: "cancel" });
              return new Response("503", { status: 503 });
            }
            return new Response(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: JSON.stringify({ name: "runtimes/rt_exec" }) }] } }));
          }
          if (body.includes("execute_code")) {
            if (mode === "cancel_during_exec") {
              await core.callMcpTool("control_job", { job_id: jobId, action: "cancel" });
            }
            return new Response(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: "BOOTSTRAP_OK" }] } }));
          }
          return new Response(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [] } }));
        }
        return new Response(JSON.stringify({ ok: true, result: { message_id: 1 } }));
      },
      () => now
    );

    // Case 1: Cancelled during failing create_runtime -> must finalize to 'cancelled', NEVER back to 'queued'!
    const s1 = await core.callMcpTool("submit_colab_job", { name: "J1", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" });
    jobId = (s1.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one().status).toBe("cancelled");

    // Case 2: Cancelled during execute_code -> must stay 'cancelled', NEVER overwritten to 'running'!
    mode = "cancel_during_exec";
    const s2 = await core.callMcpTool("submit_colab_job", { name: "J2", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" });
    jobId = (s2.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one().status).toBe("cancelled");
  });

  it("C2: prevents 250ms spin loops on expired photo auth, transient teardown auth, and failed Day-6 send", async () => {
    seedOAuth(store, "expired");
    // Photo pending with expired auth -> computeNextAlarmAt must NOT return now+250
    store.sql.exec(
      `INSERT INTO jobs (id, name, recipe, gpu_profile, pool, request_id, status, params_json, drive_output_folder, preview_chart_file_id, max_runtime_sec, tg_photo_pending, created_at)
       VALUES ('j_p', 'P', 'ocr_pdf_to_drive', 't4', 'gpu', 'r1', 'completed', '{}', 'out', 'png1', 3600, 1, ?)`,
      BASE_NOW
    );
    expect(computeNextAlarmAt(store.sql, BASE_NOW + 1000, { gpu: 1, cpu: 2 })).toBeNull();

    // Failed Day-6 reminder -> backs off at least 60s (no 250ms spin)
    seedOAuth(store, "valid");
    store.sql.exec(`DELETE FROM jobs`);
    store.sql.exec(`UPDATE oauth_tokens SET refresh_token_issued_at = ?`, BASE_NOW - 6 * 86_400_000 - 5000);
    let scheduledAt: number | null = null;
    const core = new OrchestratorCore(
      env,
      store.sql,
      store.tx,
      { setAlarm: (t) => { scheduledAt = t; }, deleteAlarm: () => { scheduledAt = null; } },
      "https://hub.workers.dev",
      async () => new Response("500 error", { status: 500 }),
      () => BASE_NOW
    );
    await core.runAlarmTick();
    expect(scheduledAt).toBeGreaterThanOrEqual(BASE_NOW + 60_000);
  });

  it("C3: escapes reflected XSS in /auth/google/callback?error=...", async () => {
    const req = new Request("https://hub.workers.dev/auth/google/callback?error=%3Cscript%3Ealert(1)%3C/script%3E");
    const { response } = await handleGoogleOAuthCallback(req, env, store.sql, store.tx, BASE_NOW);
    const html = await response.text();
    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;script&gt;");
  });

  it("C4: truncateLabel never splits emoji surrogate pairs and editMessageText falls back to plain text on 400 parse entities", async () => {
    // 46 ASCII chars + 2-code-unit emoji '📁' at index 46..47 -> slicing at 47 UTF-16 would leave lone high surrogate!
    const emojiStr = "a".repeat(46) + "📁extra";
    const truncated = truncateLabel(emojiStr, 48);
    // Must not contain any lone surrogate (0xD800..0xDFFF unpaired)
    expect(truncated).not.toMatch(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/);

    let editAttempts = 0;
    const tg = new TelegramClient(env, store.sql, async (input, init) => {
      const url = String(input);
      if (url.endsWith("/editMessageText")) {
        editAttempts++;
        const body = JSON.parse(String(init?.body)) as { parse_mode?: string };
        if (body.parse_mode === "HTML") {
          return new Response(
            JSON.stringify({ ok: false, error_code: 400, description: "Bad Request: can't parse entities" }),
            { status: 400 }
          );
        }
        return new Response(JSON.stringify({ ok: true, result: { message_id: 55 } }), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true, result: { message_id: 55 } }), { status: 200 });
    });
    store.sql.exec(`INSERT INTO tg_state (key, value, updated_at) VALUES ('menu_message_id', '55', ?)`, BASE_NOW);
    const res = await tg.upsertMenuMessage("<b>broken", [], { nowMs: BASE_NOW });
    expect(res.ok).toBe(true);
    expect(editAttempts).toBe(2);
  });

  it("C6: blocks non-runnable Wave 2 recipe in Telegram Inbox Quick Run confirm while allowing runnable data_crunch", async () => {
    const tg = new TelegramClient(env, store.sql, async () =>
      new Response(JSON.stringify({ ok: true, result: { message_id: 10 } }), { status: 200 })
    );
    const lockedTok = createTgAction(store.sql, {
      action_type: "quick_run_confirm",
      payload: { file_id: "f_ft", name: "train.jsonl", recipe: "finetune_model", gpu_profile: "l4" },
      one_time: true,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: { id: "cq_w2", data: `a:${lockedTok}`, message: { message_id: 10, chat: { id: 998877 } } },
        }),
      }),
      env,
      { sql: store.sql, tx: store.tx, tg, baseUrl: "https://hub.workers.dev", scheduleAlarm: async () => {}, nowMs: BASE_NOW }
    );
    expect(store.sql.exec("SELECT * FROM jobs").toArray()).toHaveLength(0);

    const dcTok = createTgAction(store.sql, {
      action_type: "quick_run_confirm",
      payload: { file_id: "f_csv", name: "big.csv", recipe: "data_crunch", gpu_profile: "cpu_highram" },
      one_time: true,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: { id: "cq_dc", data: `a:${dcTok}`, message: { message_id: 10, chat: { id: 998877 } } },
        }),
      }),
      env,
      { sql: store.sql, tx: store.tx, tg, baseUrl: "https://hub.workers.dev", scheduleAlarm: async () => {}, nowMs: BASE_NOW }
    );
    expect(store.sql.exec("SELECT * FROM jobs").toArray()).toHaveLength(1);
  });

  it("I1 & I2 & I5: Drive findOrCreateFolder throws on 5xx, listDriveFiles supports subpath, and fetchDriveFileBytes streams with cap", async () => {
    const failListDrive = new DriveClient(store.sql, async () => new Response("502", { status: 502 }));
    await expect(failListDrive.ensureDriveFolders("at_1", BASE_NOW)).rejects.toThrow();

    // Streaming cap when Content-Length and size are omitted
    const streamDrive = new DriveClient(store.sql, async (input) => {
      const url = String(input);
      if (url.includes("fields=id,name,size,mimeType,trashed")) {
        return new Response(JSON.stringify({ id: "s1", name: "x.png", mimeType: "image/png", trashed: false }), { status: 200 });
      }
      const stream = new ReadableStream<Uint8Array>({
        start(ctrl) {
          ctrl.enqueue(new Uint8Array(1000));
          ctrl.enqueue(new Uint8Array(1000));
          ctrl.close();
        },
      });
      return new Response(stream, { status: 200 });
    });
    const capped = await streamDrive.fetchDriveFileBytes("at_1", "s1", 1500);
    expect(capped.ok).toBe(false);
    if (!capped.ok) expect(capped.reason).toBe("too_large");

    // subpath traversal in listDriveFiles
    store.sql.exec(`INSERT INTO drive_folders (key, folder_id, updated_at) VALUES ('root','r',1),('inbox','i',1),('outputs','o',1),('cache','c',1),('corpora','corp_root',1),('models','m',1),('custom_modules','cm',1)`);
    let seenSubQuery = "";
    const subDrive = new DriveClient(store.sql, async (input) => {
      const url = decodeURIComponent(String(input));
      if (url.includes("fields=id,trashed")) return new Response(JSON.stringify({ id: "corp_root", trashed: false }));
      if (url.includes("name = 'openiti'")) return new Response(JSON.stringify({ files: [{ id: "fld_openiti" }] }));
      seenSubQuery = url;
      return new Response(JSON.stringify({ files: [{ id: "f1", name: "meta.csv", mimeType: "text/csv" }] }));
    });
    const listRes = await subDrive.listDriveFiles("at_1", { area: "corpora", subpath: "openiti" });
    expect(listRes.folder_id).toBe("fld_openiti");
    expect(seenSubQuery).toContain("'fld_openiti' in parents");
  });

  it("I4: handles malformed /mcp/%ZZ with 401 and JSON null body with -32600 instead of uncaught exceptions", async () => {
    const badUriRes = await handleWorkerFetch(
      new Request("https://hub.workers.dev/mcp/%ZZ", { method: "POST", body: "{}" }),
      env
    );
    expect(badUriRes.status).toBe(401);

    const nullBodyRes = await handleMcpRequest(
      new Request("https://hub.workers.dev/mcp", {
        method: "POST",
        headers: { Authorization: `Bearer ${env.MCP_PATH_SECRET}`, "Content-Type": "application/json" },
        body: "null",
      }),
      env,
      { callMcpTool: async () => ({ isError: false, data: {} }) }
    );
    const j = (await nullBodyRes.json()) as { error?: { code?: number } };
    expect(j.error?.code).toBe(-32600);

    // Removed diagnostic endpoint /admin/colab-probe must stay 404
    const probeRes = await handleWorkerFetch(
      new Request("https://hub.workers.dev/admin/colab-probe", {
        method: "POST",
        headers: { Authorization: `Bearer ${env.ADMIN_SECRET}` },
      }),
      env
    );
    expect(probeRes.status).toBe(404);
  });

  it("L1: fails job, schedules teardown, revokes secret, and cascades pipeline when bootstrap lacks BOOTSTRAP_OK", async () => {
    seedOAuth(store);
    const core = new OrchestratorCore(
      env,
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.workers.dev",
      async (input, init) => {
        const url = String(input);
        if (url.includes("drive/v3/files")) {
          if ((init?.method ?? "GET") === "POST") return new Response(JSON.stringify({ id: "fld_1" }));
          if (url.includes("fields=id,trashed")) return new Response(JSON.stringify({ id: "fld_1", trashed: false }));
          return new Response(JSON.stringify({ files: [{ id: "fld_1" }] }));
        }
        if (url.includes("colaboratory")) {
          const body = String(init?.body ?? "");
          if (body.includes("list_runtime_specs")) {
            return new Response(
              JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                result: {
                  content: [
                    {
                      type: "text",
                      text: JSON.stringify({
                        runtimeSpecs: [
                          { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
                        ],
                      }),
                    },
                  ],
                },
              })
            );
          }
          if (body.includes("create_runtime")) {
            return new Response(
              JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                result: { content: [{ type: "text", text: JSON.stringify({ name: "runtimes/r-boot-fail" }) }] },
              })
            );
          }
          if (body.includes("execute_code")) {
            // HTTP 200 & JSON-RPC ok, but Python raised HTTPError 404 before printing BOOTSTRAP_OK
            return new Response(
              JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                result: { content: [{ type: "text", text: "urllib.error.HTTPError: HTTP Error 404: Not Found" }] },
              })
            );
          }
        }
        return new Response(JSON.stringify({ ok: true, result: { message_id: 1 } }));
      },
      () => BASE_NOW
    );

    const sub = await core.callMcpTool("submit_colab_job", {
      name: "PipeBootFail",
      stages: [
        { name: "S1", recipe: "bootstrap_hub", gpu_profile: "cpu" },
        { name: "S2", recipe: "bootstrap_hub", gpu_profile: "cpu" },
      ],
    });
    expect(sub.isError).toBe(false);
    const jobs = (sub.data as { jobs: Array<{ job_id: string }> }).jobs;
    const s1Id = jobs[0]!.job_id;
    const s2Id = jobs[1]!.job_id;

    await core.runAlarmTick();

    const s1 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, s1Id).one();
    const s2 = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, s2Id).one();
    expect(s1.status).toBe("failed");
    expect(s1.error_msg).toContain("Bootstrap Python error");
    expect(s1.job_secret_hash).toBeNull();
    expect(s1.runtime_cleanup_state).toBe("pending_delete");
    expect(s2.status).toBe("blocked_by_failure");
  });
});
