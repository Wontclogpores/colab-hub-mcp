import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import { registerActiveRuntime } from "../src/do/runtime_pool";
import type { Env, JobRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function makeEnv(): Env {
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

describe("submit_colab_job only_existing_locked guard", () => {
  let store: MockDoSqlite;
  let now: number;
  let createCalls: number;
  let executeRuntimes: string[];

  function makeCore(): OrchestratorCore {
    return new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      {
        setAlarm: () => {},
        deleteAlarm: () => {},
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

        if (url.includes("colaboratory.googleapis.com/mcp")) {
          const rpc = JSON.parse(String(bodyStr)) as {
            id: number;
            params: { name: string; arguments: Record<string, unknown> };
          };
          const tool = rpc.params.name;
          if (tool === "create_runtime") {
            createCalls++;
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: JSON.stringify({ name: `runtimes/new_${createCalls}` }) }] },
            });
          }
          if (tool === "execute_code") {
            executeRuntimes.push(String(rpc.params.arguments.runtime ?? ""));
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: { content: [{ type: "text", text: "BOOTSTRAP_OK" }] },
            });
          }
          if (tool === "list_runtimes") {
            return Response.json({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [{ type: "text", text: JSON.stringify({ runtimes: [{ name: "runtimes/locked_l4" }] }) }],
              },
            });
          }
          return Response.json({ jsonrpc: "2.0", id: rpc.id, result: { content: [] } });
        }

        if (url.includes("googleapis.com/drive/v3/files")) {
          if ((init?.method ?? "GET") === "POST") {
            return Response.json({ id: "fld_out" });
          }
          return Response.json({ files: [{ id: "fld_root", name: "Colab-Hub" }] });
        }

        if (url.includes("api.telegram.org")) {
          return Response.json({ ok: true, result: { message_id: 101 } });
        }

        return Response.json({ ok: true });
      },
      () => now
    );
  }

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    seedValidOAuth(store);
    now = BASE_NOW;
    createCalls = 0;
    executeRuntimes = [];
  });

  it("rejects submission with no_locked_idle_gpu when no locked GPU exists", async () => {
    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "azure-offload",
      recipe: "custom_script",
      custom_code: "print('hi')",
      only_existing_locked: true,
    });

    expect(res.isError).toBe(true);
    const data = res.data as Record<string, unknown>;
    expect(data.code).toBe("no_locked_idle_gpu");
    const count = store.sql.exec<{ c: number }>(`SELECT COUNT(*) AS c FROM jobs`).toArray()[0]!.c;
    expect(count).toBe(0);
    expect(createCalls).toBe(0);
  });

  it("rejects submission when locked GPU is busy", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "busy",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: "job_other",
    });

    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "azure-offload",
      recipe: "custom_script",
      custom_code: "print('hi')",
      only_existing_locked: true,
    });

    expect(res.isError).toBe(true);
    const data = res.data as { code: string; locked_runtime: { state: string } };
    expect(data.code).toBe("no_locked_idle_gpu");
    expect(data.locked_runtime.state).toBe("busy");
    expect(createCalls).toBe(0);
  });

  it("reuses locked idle GPU immediately with zero create_runtime calls", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "azure-offload",
      recipe: "custom_script",
      gpu_profile: "t4",
      custom_code: "print('gpu ok')",
      only_existing_locked: true,
    });

    expect(res.isError).toBe(false);
    const jobId = String((res.data as { job_id: string }).job_id);
    now += 1000;
    await core.runAlarmTick();

    const job = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray()[0]!;
    expect(job.status).toBe("running");
    expect(job.runtime_name).toBe("runtimes/locked_l4");
    expect(createCalls).toBe(0);
    expect(executeRuntimes).toContain("runtimes/locked_l4");
  });

  it("cancels job on alarm instead of spawning if locked GPU disappears before provisioning", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "azure-race",
      recipe: "custom_script",
      gpu_profile: "t4",
      custom_code: "print('race')",
      only_existing_locked: true,
    });

    expect(res.isError).toBe(false);
    const jobId = String((res.data as { job_id: string }).job_id);

    // Simulate race: locked runtime disappears before alarm runs
    store.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = 'runtimes/locked_l4'`);

    now += 1000;
    await core.runAlarmTick();

    const job = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray()[0]!;
    expect(job.status).toBe("cancelled");
    expect(job.error_msg).toContain("only_existing_locked=true");
    expect(createCalls).toBe(0);
  });

  it("NEVER routes a GPU job (with or without only_existing_locked) to a locked CPU runtime", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_cpu",
      gpu_profile: "cpu",
      pool: "cpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();

    // 1. GPU job with only_existing_locked=true MUST be rejected with no_locked_idle_gpu
    const gpuOnlyLocked = await core.callMcpTool("submit_colab_job", {
      name: "gpu-strict-locked",
      recipe: "custom_script",
      gpu_profile: "t4",
      custom_code: "print('need gpu')",
      only_existing_locked: true,
    });
    expect(gpuOnlyLocked.isError).toBe(true);
    expect((gpuOnlyLocked.data as { code: string }).code).toBe("no_locked_idle_gpu");
    expect(createCalls).toBe(0);

    // 2. Normal GPU job MUST NOT reuse locked CPU; it provisions a separate GPU runtime
    const gpuNormal = await core.callMcpTool("submit_colab_job", {
      name: "gpu-normal",
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    expect(gpuNormal.isError).toBe(false);
    const gpuJobId = String((gpuNormal.data as { job_id: string }).job_id);
    now += 1000;
    await core.runAlarmTick();

    const gpuJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, gpuJobId).toArray()[0]!;
    expect(gpuJob.status).toBe("running");
    expect(gpuJob.runtime_name).not.toBe("runtimes/locked_cpu");
    expect(createCalls).toBe(1);
    expect(executeRuntimes).not.toContain("runtimes/locked_cpu");
  });

  it("isolates CPU only_existing_locked: rejects when only GPU is locked, reuses matching locked CPU, and rejects incompatible cpu_highram on standard cpu", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();

    // Explicit CPU job with only_existing_locked=true MUST NOT jump onto locked L4 GPU
    const cpuWithoutCpuLock = await core.callMcpTool("submit_colab_job", {
      name: "cpu-only-locked",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "print('cpu only')",
      only_existing_locked: true,
    });
    expect(cpuWithoutCpuLock.isError).toBe(true);
    expect((cpuWithoutCpuLock.data as { code: string }).code).toBe("no_locked_idle_cpu");
    expect(createCalls).toBe(0);

    // Now lock a standard CPU runtime alongside locked L4
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_cpu",
      gpu_profile: "cpu",
      pool: "cpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    // Strict cpu_highram job on locked standard cpu -> rejected as locked_cpu_incompatible
    const highramMismatch = await core.callMcpTool("submit_colab_job", {
      name: "cpu-hr-mismatch",
      recipe: "custom_script",
      gpu_profile: "cpu_highram",
      custom_code: "print('need 51gb')",
      only_existing_locked: true,
    });
    expect(highramMismatch.isError).toBe(true);
    expect((highramMismatch.data as { code: string }).code).toBe("locked_cpu_incompatible");

    // Matching cpu job reuses locked_cpu directly with 0 create_runtime calls (never touches locked_l4!)
    const cpuMatch = await core.callMcpTool("submit_colab_job", {
      name: "cpu-match",
      recipe: "custom_script",
      gpu_profile: "cpu",
      custom_code: "print('cpu ok')",
      only_existing_locked: true,
    });
    expect(cpuMatch.isError).toBe(false);
    const cpuJobId = String((cpuMatch.data as { job_id: string }).job_id);
    now += 1000;
    await core.runAlarmTick();

    const cpuJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, cpuJobId).toArray()[0]!;
    expect(cpuJob.status).toBe("running");
    expect(cpuJob.runtime_name).toBe("runtimes/locked_cpu");
    expect(createCalls).toBe(0);
    expect(executeRuntimes).toContain("runtimes/locked_cpu");
    expect(executeRuntimes).not.toContain("runtimes/locked_l4");
  });
});
