import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore, shouldInjectHfTokenForJob } from "../src/do/orchestrator";
import { handleMcpRequest } from "../src/mcp/handler";
import type { Env, JobRow, OAuthTokenRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function makeEnv(overrides: Partial<Env> = {}): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_secret_path_xyz",
    ADMIN_SECRET: "admin_secret_abc",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_bot_tok",
    TELEGRAM_CHAT_ID: "998877",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh_sec",
    HF_TOKEN: "hf_live_secret",
    SHAMELA_MCP_URL: "https://mcp.shamela.ws/mcp",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
    ...overrides,
  };
}

function seedValidOAuth(store: MockDoSqlite, issuedAt = BASE_NOW, expiresAt = BASE_NOW + 3_600_000) {
  store.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_valid', 'rt_valid', ?, ?, 'valid', NULL, NULL, 'colaboratory drive', ?)`,
    expiresAt,
    issuedAt,
    BASE_NOW
  );
}

describe("OrchestratorCore, Alarm Engine, 8-Tool Streamable HTTP MCP & Token Broker", () => {
  let store: MockDoSqlite;
  let env: Env;
  let alarmAt: number | null;
  let now: number;
  let fetchCalls: Array<{ url: string; method: string; body?: string }>;
  let mockFetchHandler: (url: string, init?: RequestInit) => Promise<Response>;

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
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        fetchCalls.push({
          url,
          method: init?.method ?? "GET",
          body: typeof init?.body === "string" ? init.body : undefined,
        });
        return mockFetchHandler(url, init);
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
    let folderSeq = 1;
    let tgMsgSeq = 1000;
    let runtimeSeq = 1;

    mockFetchHandler = async (url, init) => {
      if (url.includes("colaboratory.googleapis.com/mcp")) {
        const rpc = JSON.parse(String(init?.body)) as {
          id: number;
          params: { name: string; arguments: Record<string, unknown> };
        };
        const tool = rpc.params.name;
        if (tool === "list_runtime_specs") {
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [
                  {
                    type: "text",
                    text: JSON.stringify({
                      specs: [
                        { variant: "DEFAULT", accelerator: "NONE", shape: "STANDARD" },
                        { variant: "GPU", accelerator: "NVIDIA_TESLA_T4", shape: "STANDARD" },
                        { variant: "GPU", accelerator: "NVIDIA_L4", shape: "HIGHMEM" },
                        { variant: "GPU", accelerator: "NVIDIA_A100_80GB", shape: "HIGHMEM" },
                      ],
                    }),
                  },
                ],
              },
            }),
            { status: 200 }
          );
        }
        if (tool === "create_runtime") {
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: JSON.stringify({ name: `runtimes/rt_${runtimeSeq++}` }) }] },
            }),
            { status: 200 }
          );
        }
        if (tool === "execute_code") {
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: "BOOTSTRAP_OK" }] },
            }),
            { status: 200 }
          );
        }
        if (tool === "delete_runtime") {
          return new Response(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result: { content: [] } }), { status: 200 });
        }
        if (tool === "list_runtimes") {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result: { content: [{ type: "text", text: JSON.stringify({ runtimes: [] }) }] } }),
            { status: 200 }
          );
        }
      }
      if (url.includes("googleapis.com/drive/v3/files")) {
        if ((init?.method ?? "GET") === "POST") {
          return new Response(JSON.stringify({ id: `fld_${folderSeq++}` }), { status: 200 });
        }
        if (url.includes("fields=id,trashed")) {
          return new Response(JSON.stringify({ id: "fld_ok", trashed: false }), { status: 200 });
        }
        if (url.includes("fields=id,name,size,mimeType,trashed")) {
          const isBig = url.includes("big_png");
          return new Response(
            JSON.stringify({
              id: isBig ? "big_png" : "ok_png",
              name: "preview_chart.png",
              size: isBig ? "2200000" : "4",
              mimeType: "image/png",
              trashed: false,
            }),
            { status: 200 }
          );
        }
        if (url.includes("alt=media")) {
          return new Response(new Uint8Array([137, 80, 78, 71]), {
            status: 200,
            headers: { "Content-Length": "4" },
          });
        }
        return new Response(JSON.stringify({ files: [] }), { status: 200 });
      }
      if (url.includes("api.telegram.org/bot")) {
        if (url.endsWith("/sendMessage")) {
          return new Response(JSON.stringify({ ok: true, result: { message_id: tgMsgSeq++ } }), { status: 200 });
        }
        return new Response(JSON.stringify({ ok: true, result: true }), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    };
  });

  it("handles Streamable HTTP MCP auth and protocol status codes (202/405/204/OPTIONS/401)", async () => {
    const core = makeCore();
    const badAuth = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp/wrong", { method: "POST", body: "{}" }),
      env,
      core,
      "wrong"
    );
    expect(badAuth.status).toBe(401);

    const optRes = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp/mcp_secret_path_xyz", { method: "OPTIONS" }),
      env,
      core,
      env.MCP_PATH_SECRET
    );
    expect(optRes.status).toBe(204);

    const getRes = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp/mcp_secret_path_xyz", { method: "GET" }),
      env,
      core,
      env.MCP_PATH_SECRET
    );
    expect(getRes.status).toBe(405);

    const delRes = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp/mcp_secret_path_xyz", { method: "DELETE" }),
      env,
      core,
      env.MCP_PATH_SECRET
    );
    expect(delRes.status).toBe(204);

    const notifRes = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp", {
        method: "POST",
        headers: { Authorization: `Bearer ${env.MCP_PATH_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }),
      }),
      env,
      core
    );
    expect(notifRes.status).toBe(202);

    const toolsListRes = await handleMcpRequest(
      new Request("https://hub.example.workers.dev/mcp", {
        method: "POST",
        headers: { Authorization: `Bearer ${env.MCP_PATH_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
      }),
      env,
      core
    );
    const toolsJson = (await toolsListRes.json()) as { result: { tools: Array<{ name: string }> } };
    expect(toolsJson.result.tools.map((t) => t.name)).toEqual([
      "list_capabilities",
      "list_gpu_profiles",
      "list_drive_files",
      "submit_colab_job",
      "get_job_status",
      "get_job_logs",
      "read_job_summary",
      "read_drive_artifact",
      "run_quick_cell",
      "control_job",
      "release_runtime",
      "lock_runtime",
      "list_caches",
      "prune_caches",
    ]);
  });

  it("enforces confirm_high_cost (isError: false), payload caps, HF_TOKEN check, and omits custom_code in get_job_status", async () => {
    seedValidOAuth(store);
    const core = makeCore(makeEnv({ HF_TOKEN: undefined }));

    // A100 without confirm_high_cost -> isError: false confirmation prompt, 0 rows inserted
    const hc = await core.callMcpTool("submit_colab_job", {
      name: "Heavy A100",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "a100",
    });
    expect(hc.isError).toBe(false);
    expect(JSON.stringify(hc.data)).toContain("confirm_high_cost");
    expect(store.sql.exec("SELECT * FROM jobs").toArray()).toHaveLength(0);

    // Oversized custom_code > 64KB rejected
    const bigCode = await core.callMcpTool("submit_colab_job", {
      name: "Big",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "x".repeat(70_000),
    });
    expect(bigCode.isError).toBe(true);

    // enable_diarization: true (default) without HF_TOKEN rejected
    const noHf = await core.callMcpTool("submit_colab_job", {
      name: "Audio",
      recipe: "audio_lecture_pipeline",
      gpu_profile: "t4",
      recipe_params: { enable_diarization: true },
    });
    expect(noHf.isError).toBe(true);

    // Valid custom_script -> get_job_status omits custom_code
    const okSub = await core.callMcpTool("submit_colab_job", {
      name: "MyScript",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "print('SECRET_CODE_BODY')",
    });
    expect(okSub.isError).toBe(false);
    const statusRes = await core.callMcpTool("get_job_status", {});
    expect(JSON.stringify(statusRes.data)).not.toContain("SECRET_CODE_BODY");
  });

  it("runs full async lifecycle: provision-time job_secret, pure-SQLite completion (0 subreq), async delete_runtime + sendPhoto cap", async () => {
    seedValidOAuth(store);
    const core = makeCore();

    // 1. Submit with explicit ephemeral retention -> 0 external calls, job_secret_hash = NULL, alarm scheduled
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "OCR Book",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
      retention_mode: "ephemeral",
    });
    expect(sub.isError).toBe(false);
    expect(fetchCalls).toHaveLength(0);
    expect(alarmAt).toBe(BASE_NOW + 250);
    const jobId = (sub.data as { job_id: string }).job_id;
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one().job_secret_hash).toBeNull();

    // 2. First alarm provisions job, generates job_secret in memory -> embeds in base64 bootstrap
    now += 300;
    await core.runAlarmTick();
    const afterProv = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one();
    expect(afterProv.status).toBe("running");
    expect(afterProv.runtime_name).toBe("runtimes/rt_1");
    expect(afterProv.job_secret_hash).toBeTruthy();

    // Extract raw job_secret from the execute_code bootstrap call
    const execCall = fetchCalls.find(
      (c) => c.url.includes("colaboratory") && c.body?.includes("execute_code")
    );
    const rpcBody = JSON.parse(execCall!.body!) as { params: { arguments: { code: string } } };
    const b64Match = rpcBody.params.arguments.code.match(/_CFG_B64\s*=\s*"([A-Za-z0-9+/=]+)"/);
    const cfg = JSON.parse(Buffer.from(b64Match![1]!, "base64").toString("utf-8")) as { job_secret: string };
    expect(cfg.job_secret.length).toBeGreaterThanOrEqual(32);

    // 3. Pure-SQLite completion webhook -> 0 subrequests!
    const callsBeforeWebhook = fetchCalls.length;
    const whRes = await core.handleColabWebhook(
      jobId,
      cfg.job_secret,
      {
        event: "completed",
        summary_file_id: "sum_1",
        preview_chart_file_id: "ok_png",
        result_files: [{ name: "out.md", size_bytes: 100, drive_id: "d1", url: "https://drive/d1" }],
      }
    );
    expect(whRes.status).toBe(200);
    expect(fetchCalls.length).toBe(callsBeforeWebhook); // STRICTLY 0 subrequests!

    // Late webhook after completion -> 401 Unauthorized
    const lateWh = await core.handleColabWebhook(jobId, cfg.job_secret, { event: "heartbeat" });
    expect(lateWh.status).toBe(401);

    // 4. Advance 2.5s -> alarm executes delete_runtime, edits TG card, sends sendPhoto
    now += 2500;
    await core.runAlarmTick();
    const afterDone = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one();
    expect(afterDone.runtime_cleanup_state).toBe("deleted");
    expect(afterDone.tg_notify_pending).toBe(0);
    expect(afterDone.tg_photo_pending).toBe(0);
    expect(fetchCalls.some((c) => c.url.includes("colaboratory") && c.body?.includes("delete_runtime"))).toBe(true);
    expect(fetchCalls.some((c) => c.url.endsWith("/sendPhoto"))).toBe(true);
  });

  it("prevents zombie GPU on mid-provision cancel race (never calls execute_code)", async () => {
    seedValidOAuth(store);
    const core = makeCore();
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "RaceJob",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const jobId = (sub.data as { job_id: string }).job_id;

    // Intercept create_runtime to simulate user clicking Cancel WHILE create_runtime is in-flight!
    const origHandler = mockFetchHandler;
    mockFetchHandler = async (url, init) => {
      if (url.includes("colaboratory") && String(init?.body).includes("create_runtime")) {
        await core.callMcpTool("control_job", { job_id: jobId, action: "cancel" });
      }
      return origHandler(url, init);
    };

    now += 300;
    await core.runAlarmTick();

    const row = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one();
    expect(row.status).toBe("cancelled");
    expect(row.runtime_cleanup_state).toBe("deleted");
    expect(fetchCalls.some((c) => c.url.includes("colaboratory") && c.body?.includes("execute_code"))).toBe(false);
    expect(fetchCalls.some((c) => c.url.includes("colaboratory") && c.body?.includes("delete_runtime"))).toBe(true);
  });

  it("returns HTTP 503 google_reauth_required (not 401) on mid-job OAuth expiry, refreshes heartbeat, and isolates secrets", async () => {
    seedValidOAuth(store, BASE_NOW, BASE_NOW - 1000); // access token expired -> forces refresh
    const core = makeCore();

    // Seed running job with known job_secret
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "LongAudio",
      recipe: "audio_lecture_pipeline",
      gpu_profile: "t4",
      recipe_params: { enable_diarization: true },
    });
    const jobId = (sub.data as { job_id: string }).job_id;
    const rawSec = "test_job_secret_999";
    const { sha256Hex } = await import("../src/utils/crypto");
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/r_long', runtime_cleanup_state = 'active', job_secret_hash = ?, started_at = ? WHERE id = ?`,
      await sha256Hex(rawSec),
      BASE_NOW,
      jobId
    );

    // 1. Token refresh returns invalid_grant -> HTTP 503 + heartbeat updated!
    const origHandler = mockFetchHandler;
    mockFetchHandler = async (url, init) => {
      if (url.includes("oauth2.googleapis.com/token")) {
        return new Response(JSON.stringify({ error: "invalid_grant" }), { status: 400 });
      }
      return origHandler(url, init);
    };

    now = BASE_NOW + 60_000;
    const res503 = await core.handleTokenBroker(jobId, rawSec);
    expect(res503.status).toBe(503);
    const body503 = (await res503.json()) as { error: string; retry_after_sec: number };
    expect(body503.error).toBe("google_reauth_required");
    expect(body503.retry_after_sec).toBe(30);
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one().last_heartbeat_at).toBe(now);

    // 2. Restore valid OAuth -> HTTP 200 with hf_token (since diarize: true) and ZERO Worker secrets
    seedValidOAuth(store, BASE_NOW, BASE_NOW + 3_600_000);
    const res200 = await core.handleTokenBroker(jobId, rawSec);
    expect(res200.status).toBe(200);
    const body200 = (await res200.json()) as Record<string, unknown>;
    expect(body200.drive_access_token).toBe("at_valid");
    expect(body200.hf_token).toBe("hf_live_secret");
    expect(body200.refresh_token).toBeUndefined();
    expect(body200.telegram_bot_token).toBeUndefined();
  });

  it("chains CPU -> GPU pipeline resolving $PREV_OUTPUT, falls back read_job_summary on failed job, and fires Day-6 idle reminder", async () => {
    seedValidOAuth(store, BASE_NOW - 6 * 86_400_000 - 1000, BASE_NOW + 3_600_000);
    const core = makeCore();

    // Submit 2-stage pipeline
    const sub = await core.callMcpTool("submit_colab_job", {
      name: "DL+OCR",
      stages: [
        { name: "DL", recipe: "download_to_drive", gpu_profile: "cpu", params: { urls: ["https://x"] } },
        { name: "OCR", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      ],
    });
    const jobs = (sub.data as { jobs: Array<{ job_id: string }> }).jobs;
    const [s0Id, s1Id] = [jobs[0]!.job_id, jobs[1]!.job_id];

    // Tick 1 provisions Stage 0 AND sends Day-6 reminder
    now += 300;
    await core.runAlarmTick();
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s0Id).one().status).toBe("running");
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1Id).one().status).toBe("queued");
    expect(store.sql.exec<OAuthTokenRow>("SELECT * FROM oauth_tokens").one().reauth_warned_at).toBe(now);

    // Complete Stage 0 -> Stage 0 has drive_output_folder_id
    const s0Row = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s0Id).one();
    store.sql.exec(`UPDATE jobs SET status = 'completed', runtime_cleanup_state = 'deleted', job_secret_hash = NULL WHERE id = ?`, s0Id);

    // Tick 2 provisions Stage 1 and resolves $PREV_OUTPUT to Stage 0's drive_output_folder_id
    now += 300;
    await core.runAlarmTick();
    const s1Row = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1Id).one();
    expect(s1Row.status).toBe("running");
    expect(s1Row.drive_input).toBe(s0Row.drive_output_folder_id);

    // Failed job read_job_summary fallback (no summary_file_id)
    store.sql.exec(`UPDATE jobs SET status = 'failed', error_msg = 'CUDA OOM', summary_file_id = NULL WHERE id = ?`, s1Id);
    const sumRes = await core.callMcpTool("read_job_summary", { job_id: s1Id });
    expect(sumRes.isError).toBe(false);
    expect(JSON.stringify(sumRes.data)).toContain("CUDA OOM");
  });

  it("honors params.needs_hf_token === true for fail-fast validation and SQLite needs_hf_token flag", async () => {
    seedValidOAuth(store);
    const noHfCore = makeCore(makeEnv({ HF_TOKEN: undefined }));
    const blocked = await noHfCore.callMcpTool("submit_colab_job", {
      name: "Gated HF via params",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "print('hi')",
      recipe_params: { needs_hf_token: true },
    });
    expect(blocked.isError).toBe(true);
    expect(JSON.stringify(blocked.data)).toContain("HF_TOKEN");

    const okCore = makeCore(makeEnv({ HF_TOKEN: "hf_secret_ok" }));
    const ok = await okCore.callMcpTool("submit_colab_job", {
      name: "Gated HF via params ok",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "print('hi')",
      recipe_params: { needs_hf_token: true },
    });
    expect(ok.isError).toBe(false);
    const jobId = (ok.data as { jobs: Array<{ job_id: string }> }).jobs[0]!.job_id;
    const row = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", jobId).one();
    expect(row.needs_hf_token).toBe(1);
  });

  it("B1: enforces opportunistic HF_TOKEN allowlist (blocks custom_script & non-HF recipes) and redacts live_tail secrets", async () => {
    seedValidOAuth(store);
    const core = makeCore();
    const { sha256Hex } = await import("../src/utils/crypto");
    const { RECIPES } = await import("../src/recipes/registry");
    const { OPPORTUNISTIC_HF_TOKEN_RECIPES } = await import("../src/do/orchestrator");

    // Exhaustive matrix across all 14 recipes with needs_hf_token = 0 when env.HF_TOKEN is configured
    let idx = 0;
    for (const r of RECIPES) {
      idx++;
      const jobId = `job_hf_mat_${idx}`;
      const rawSec = `secret_matrix_${idx}_abcdef`;
      store.sql.exec(
        `INSERT INTO jobs (id, name, recipe, gpu_profile, pool, status, params_json, needs_hf_token, needs_shamela_creds, request_id, drive_output_folder, max_runtime_sec, runtime_name, runtime_cleanup_state, job_secret_hash, created_at, started_at)
         VALUES (?, ?, ?, 'cpu', 'cpu', 'running', '{}', 0, 0, ?, 'outputs/test', 3600, ?, 'active', ?, ?, ?)`,
        jobId,
        r.name,
        r.name,
        `req_m_${idx}`,
        `runtimes/rt_m_${idx}`,
        await sha256Hex(rawSec),
        BASE_NOW,
        BASE_NOW
      );

      const res = await core.handleTokenBroker(jobId, rawSec);
      expect(res.status).toBe(200);
      const body = (await res.json()) as Record<string, unknown>;
      expect(body.drive_access_token).toBe("at_valid");
      if (OPPORTUNISTIC_HF_TOKEN_RECIPES.has(r.name)) {
        expect(body.hf_token, `Allowlisted recipe ${r.name} should receive opportunistic HF_TOKEN`).toBe(
          "hf_live_secret"
        );
      } else {
        expect(body.hf_token, `Non-allowlisted recipe ${r.name} MUST NOT receive HF_TOKEN`).toBeUndefined();
      }
    }

    // Explicit opt-in on custom_script (needs_hf_token = 1) still receives hf_token
    const csSec = "secret_custom_explicit_123456";
    store.sql.exec(
      `INSERT INTO jobs (id, name, recipe, gpu_profile, pool, status, params_json, needs_hf_token, needs_shamela_creds, request_id, drive_output_folder, max_runtime_sec, runtime_name, runtime_cleanup_state, job_secret_hash, created_at, started_at)
       VALUES ('job_cs_optin', 'CS OptIn', 'custom_script', 'cpu', 'cpu', 'running', '{}', 1, 0, 'req_cs_optin', 'outputs/cs', 3600, 'runtimes/rt_cs', 'active', ?, ?, ?)`,
      await sha256Hex(csSec),
      BASE_NOW,
      BASE_NOW
    );
    const csRes = await core.handleTokenBroker("job_cs_optin", csSec);
    expect(((await csRes.json()) as Record<string, unknown>).hf_token).toBe("hf_live_secret");

    // Allowlisted recipe still succeeds when env.HF_TOKEN is absent (non-gated)
    const noHfCore = makeCore(makeEnv({ HF_TOKEN: undefined }));
    const subNoHf = await noHfCore.callMcpTool("submit_colab_job", {
      name: "Bootstrap No HF",
      recipe: "bootstrap_hub",
      gpu_profile: "cpu",
    });
    expect(subNoHf.isError).toBe(false);

    // Server-side live_tail log redaction scrubs HF_TOKEN, OAuth tokens, Bearer headers, and Worker secrets
    const origHandler = mockFetchHandler;
    mockFetchHandler = async (url, init) => {
      if (url.includes("colaboratory") && String(init?.body).includes("execute_code")) {
        const rpc = JSON.parse(String(init?.body)) as { id: number };
        const leakyLog = [
          "Downloading with hf_live_secret and hf_AnotherFakeToken999999",
          "Authorization: Bearer super_secret_bearer_token",
          "X-Job-Secret: raw_job_secret_987654",
          "OAuth ya29.a0AfH6SMFakeOAuthToken12345",
          "Admin admin_secret_abc and tg_bot_tok",
        ].join("\n");
        return new Response(
          JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result: { content: [{ type: "text", text: leakyLog }] } }),
          { status: 200 }
        );
      }
      return origHandler(url, init);
    };

    const logRes = await core.callMcpTool("get_job_logs", { job_id: "job_cs_optin", live_tail: true });
    expect(logRes.isError).toBe(false);
    const tail = String((logRes.data as { live_tail: string }).live_tail);
    expect(tail).not.toContain("hf_live_secret");
    expect(tail).not.toContain("hf_AnotherFakeToken999999");
    expect(tail).not.toContain("super_secret_bearer_token");
    expect(tail).not.toContain("raw_job_secret_987654");
    expect(tail).not.toContain("ya29.a0AfH6SMFakeOAuthToken12345");
    expect(tail).not.toContain("admin_secret_abc");
    expect(tail).not.toContain("tg_bot_tok");
    expect(tail).toContain("[REDACTED");
  });

  it("supports get_job_status pagination/status filtering and defers Drive output folder creation until runtime succeeds", async () => {
    seedValidOAuth(store);
    const core = makeCore();
    const countDriveFolderPosts = () =>
      fetchCalls.filter((c) => c.url.includes("googleapis.com/drive/v3/files") && c.method === "POST").length;

    // 1. When create_runtime fails permanently, 0 Drive output folders are created (prevents orphaned empty folders!)
    const origHandler = mockFetchHandler;
    mockFetchHandler = async (url, init) => {
      if (url.includes("colaboratory") && String(init?.body).includes("create_runtime")) {
        return new Response(
          JSON.stringify({ jsonrpc: "2.0", id: 1, error: { code: -32000, message: "FATAL_SPEC_ERROR" } }),
          { status: 200 }
        );
      }
      return origHandler(url, init);
    };

    const failSub = await core.callMcpTool("submit_colab_job", {
      name: "FailCreate",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const failJobId = (failSub.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, failJobId).one().status).toBe("failed");
    expect(countDriveFolderPosts()).toBe(0);

    // 2. Restore normal create_runtime -> successful job creates Drive folders and appears in paginated/filtered get_job_status
    mockFetchHandler = origHandler;
    const okSub = await core.callMcpTool("submit_colab_job", {
      name: "OkRun",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    const okJobId = (okSub.data as { job_id: string }).job_id;
    now += 300;
    await core.runAlarmTick();
    expect(countDriveFolderPosts()).toBeGreaterThan(0);

    const failedList = await core.callMcpTool("get_job_status", { status: "failed", limit: 5, offset: 0 });
    expect(failedList.isError).toBe(false);
    const failedData = failedList.data as { total_jobs: number; recent_jobs: Array<{ job_id: string }> };
    expect(failedData.total_jobs).toBe(1);
    expect(failedData.recent_jobs.map((j) => j.job_id)).toEqual([failJobId]);

    const paged = await core.callMcpTool("get_job_status", { limit: 1, offset: 1 });
    expect(paged.isError).toBe(false);
    const pagedData = paged.data as { total_jobs: number; recent_jobs: Array<{ job_id: string }> };
    expect(pagedData.total_jobs).toBe(2);
    expect(pagedData.recent_jobs).toHaveLength(1);
    expect(pagedData.recent_jobs[0]!.job_id).not.toBe(okJobId);
  });

  it("includes obsidian_vault_builder and hyperframes_render in opportunistic HF_TOKEN allowlist", () => {
    expect(shouldInjectHfTokenForJob({ recipe: "obsidian_vault_builder", needs_hf_token: 0 })).toBe(true);
    expect(shouldInjectHfTokenForJob({ recipe: "hyperframes_render", needs_hf_token: 0 })).toBe(true);
    expect(shouldInjectHfTokenForJob({ recipe: "custom_script", needs_hf_token: 0 })).toBe(false);
  });

  it("supports read_drive_artifact as_image (<= 256 KB) returning MCP image content block and rejects > 256 KB", async () => {
    seedValidOAuth(store);
    const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01]);
    const origFetch = mockFetchHandler;
    mockFetchHandler = async (url, init) => {
      if (url.includes("/drive/v3/files/f_img_ok") && url.includes("alt=media")) {
        return new Response(pngBytes, {
          status: 206,
          headers: {
            "Content-Type": "image/png",
            "Content-Range": `bytes 0-${pngBytes.byteLength - 1}/${pngBytes.byteLength}`,
          },
        });
      }
      if (url.includes("/drive/v3/files/f_img_ok")) {
        return new Response(
          JSON.stringify({
            id: "f_img_ok",
            name: "preview_chart.png",
            mimeType: "image/png",
            size: String(pngBytes.byteLength),
            trashed: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.includes("/drive/v3/files/f_img_big")) {
        return new Response(
          JSON.stringify({
            id: "f_img_big",
            name: "huge.png",
            mimeType: "image/png",
            size: String(300_000),
            trashed: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return origFetch(url, init);
    };

    const core = makeCore();
    store.sql.exec(
      `INSERT INTO jobs (id, name, recipe, gpu_profile, pool, request_id, status, params_json, drive_output_folder, drive_output_folder_id, result_files_json, max_runtime_sec, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      "job_hf_img",
      "HF QA",
      "hyperframes_render",
      "l4",
      "gpu",
      "req_hf_img",
      "completed",
      "{}",
      "2026-12-13_hf_qa",
      "fld_out_hf",
      JSON.stringify([
        { name: "preview_chart.png", drive_id: "f_img_ok", size_bytes: pngBytes.byteLength },
        { name: "huge.png", drive_id: "f_img_big", size_bytes: 300_000 },
      ]),
      5400,
      BASE_NOW
    );

    const okRes = await core.callMcpTool("read_drive_artifact", {
      job_id: "job_hf_img",
      filename: "preview_chart.png",
      as_image: true,
    });
    expect(okRes.isError).toBe(false);
    expect(okRes.imageBlock?.mimeType).toBe("image/png");
    expect(okRes.imageBlock?.data).toBeTruthy();
    // Base64 must NOT leak into structured data (CPU guard)
    expect((okRes.data as Record<string, unknown>).data).toBeUndefined();

    // Verify handleMcpRequest emits MCP image content block alongside text metadata
    const mcpReq = new Request(`https://hub.example.workers.dev/mcp/${env.MCP_PATH_SECRET}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 77,
        method: "tools/call",
        params: {
          name: "read_drive_artifact",
          arguments: { job_id: "job_hf_img", filename: "preview_chart.png", as_image: true },
        },
      }),
    });
    const mcpHttp = await handleMcpRequest(mcpReq, env, core, env.MCP_PATH_SECRET);
    const mcpJson = (await mcpHttp.json()) as {
      result: { content: Array<{ type: string; mimeType?: string; data?: string }> };
    };
    expect(mcpJson.result.content).toHaveLength(2);
    expect(mcpJson.result.content[0]!.type).toBe("text");
    expect(mcpJson.result.content[1]!.type).toBe("image");
    expect(mcpJson.result.content[1]!.mimeType).toBe("image/png");

    // Oversized image (> 256 KB) must be rejected before body fetch
    const bigRes = await core.callMcpTool("read_drive_artifact", {
      job_id: "job_hf_img",
      filename: "huge.png",
      as_image: true,
    });
    expect(bigRes.isError).toBe(true);
    expect(String((bigRes.data as { error: string }).error)).toContain("256 KB");
    mockFetchHandler = origFetch;
  });
});
