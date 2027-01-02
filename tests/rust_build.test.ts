import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import {
  isRuntimeCompatibleForJob,
  registerActiveRuntime,
  getActiveRuntimeByName,
} from "../src/do/runtime_pool";
import { isCpuOnlyJob, resolveJobRetentionMode, setComputePrefs } from "../src/do/compute_prefs";
import { validateAndNormalizeSubmission } from "../src/recipes/validator";
import { getRecipe, listCapabilities } from "../src/recipes/registry";
import { applyColabWebhook } from "../src/do/state";
import type { ActiveRuntimeRow, Env, JobRow } from "../src/types";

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
    MAX_CONCURRENT_CPU: "1",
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

describe("rust_build recipe registry, validator, and strict CPU lifecycle", () => {
  let store: MockDoSqlite;
  let now: number;
  let createCalls: number;
  let executeRuntimes: string[];
  let deleteCalls: string[];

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
              result: {
                content: [{ type: "text", text: JSON.stringify({ name: `runtimes/new_${createCalls}` }) }],
              },
            });
          }
          if (tool === "delete_runtime") {
            deleteCalls.push(String(rpc.params.arguments.runtime ?? ""));
            return Response.json({ jsonrpc: "2.0", id: rpc.id, result: { content: [] } });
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
                content: [
                  {
                    type: "text",
                    text: JSON.stringify({
                      runtimes: [
                        { name: "runtimes/locked_cpu_hr" },
                        { name: "runtimes/locked_l4" },
                      ],
                    }),
                  },
                ],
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
    deleteCalls = [];
  });

  it("exposes rust_build in list_capabilities with cpu_highram default and strict CPU profiles", () => {
    const def = getRecipe("rust_build");
    expect(def).toBeDefined();
    expect(def!.default_gpu_profile).toBe("cpu_highram");
    expect(def!.recommended_profiles).toEqual(["cpu_highram", "cpu"]);
    expect(isCpuOnlyJob("rust_build")).toBe(true);

    const byRecipe = listCapabilities(undefined, "rust_build");
    expect(byRecipe.recipes).toHaveLength(1);
    expect(byRecipe.recipes[0]!.name).toBe("rust_build");

    const byZone = listCapabilities("ai");
    expect(byZone.recipes.some((r) => r.name === "rust_build")).toBe(true);
  });

  it("defaults to cpu_highram even when defaultGpuPref is a GPU profile, and rejects explicit GPU profiles", () => {
    const valid = validateAndNormalizeSubmission(
      {
        name: "azure-mcp-rs release",
        recipe: "rust_build",
        recipe_params: {
          build_cmd: "cargo test && cargo build --release",
          binary_paths: ["target/release/azure-mcp-rs"],
          source_subdir: "crates/server",
          auto_update: "SMART",
          update_cooldown_hours: 168,
          save_warm_cache: true,
        },
      },
      {
        defaultMaxRuntimeMinutes: 90,
        hasHfToken: true,
        defaultGpuPref: "l4",
      }
    );
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.stages[0]!.gpu_profile).toBe("cpu_highram");
      expect(valid.stages[0]!.params?.auto_update).toBe("smart");
    }

    for (const gpu of ["t4", "l4", "a100", "g4"]) {
      const rejected = validateAndNormalizeSubmission(
        {
          name: "bad-gpu",
          recipe: "rust_build",
          gpu_profile: gpu,
        },
        { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
      );
      expect(rejected.ok).toBe(false);
      if (!rejected.ok && rejected.isError) {
        expect(rejected.error).toContain("pool CPU");
      }
    }
  });

  it("validates rust_build recipe_params and rejects path traversal or invalid options", () => {
    const cases: Array<Record<string, unknown>> = [
      { build_cmd: "   " },
      { build_cmd: 123 },
      { binary_paths: "target/release/app" },
      { binary_paths: ["/etc/passwd"] },
      { binary_paths: ["../escape"] },
      { source_subdir: "/abs/dir" },
      { source_subdir: "sub/../../escape" },
      { auto_update: "always" },
      { update_cooldown_hours: -1 },
      { update_cooldown_hours: 99999 },
      { save_warm_cache: "yes" },
    ];
    for (const badParams of cases) {
      const res = validateAndNormalizeSubmission(
        { name: "bad-params", recipe: "rust_build", recipe_params: badParams },
        { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
      );
      expect(res.ok, `expected rejection for ${JSON.stringify(badParams)}`).toBe(false);
    }
  });

  it("defaults retention_mode to persistent for rust_build while honoring explicit overrides", () => {
    expect(resolveJobRetentionMode("cpu_highram", undefined, "ephemeral", "rust_build")).toBe(
      "persistent"
    );
    expect(resolveJobRetentionMode("cpu_highram", "persistent", "ephemeral", "rust_build")).toBe(
      "persistent"
    );
    expect(resolveJobRetentionMode("cpu_highram", "ephemeral", "persistent", "rust_build")).toBe(
      "ephemeral"
    );
  });

  it("NEVER routes rust_build to a GPU runtime even when only a locked GPU exists", async () => {
    // User had global default_gpu set to L4 AND an idle locked L4 GPU exists
    setComputePrefs(store.sql, { default_gpu: "l4" }, now);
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

    const gpuRt = getActiveRuntimeByName(store.sql, "runtimes/locked_l4") as ActiveRuntimeRow;
    const probeJob = {
      id: "job_probe",
      recipe: "rust_build",
      gpu_profile: "cpu_highram",
      pool: "cpu",
      params_json: "{}",
    } as JobRow;
    expect(isRuntimeCompatibleForJob(gpuRt, probeJob, "smart_gpu", store.sql)).toBe(false);

    const core = makeCore();
    // Submit rust_build with only_existing_locked=true and NO explicit gpu_profile
    const res = await core.callMcpTool("submit_colab_job", {
      name: "vmfree-mcp-check",
      recipe: "rust_build",
      only_existing_locked: true,
      retention_mode: "persistent",
      recipe_params: { build_cmd: "cargo test" },
    });

    expect(res.isError).toBe(true);
    expect((res.data as { code: string }).code).toBe("no_locked_idle_cpu");
    expect(createCalls).toBe(0);
    expect(executeRuntimes).toHaveLength(0);
  });

  it("reuses locked cpu_highram runtime with 0 auto-spawn and NEVER auto-releases on success or build exit != 0", async () => {
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_cpu_hr",
      gpu_profile: "cpu_highram",
      pool: "cpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "vmfree-mcp-release",
      recipe: "rust_build",
      only_existing_locked: true,
      retention_mode: "persistent",
      recipe_params: {
        build_cmd: "cargo build --release",
        binary_paths: ["target/release/vmfree-mcp"],
      },
    });

    expect(res.isError).toBe(false);
    const jobId = String((res.data as { job_id: string }).job_id);

    now += 1000;
    await core.runAlarmTick();

    const runningJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray()[0]!;
    expect(runningJob.status).toBe("running");
    expect(runningJob.gpu_profile).toBe("cpu_highram");
    expect(runningJob.pool).toBe("cpu");
    expect(runningJob.runtime_name).toBe("runtimes/locked_cpu_hr");
    expect(createCalls).toBe(0);
    expect(executeRuntimes).toEqual(["runtimes/locked_cpu_hr"]);

    // Simulate failed cargo build (exit 101, user_script_error) with uploaded summary_file_id
    now += 5000;
    const wh = applyColabWebhook(
      store.sql,
      store.tx,
      jobId,
      {
        event: "failed",
        error: "rust_build exit 101:\nerror[E0425]: cannot find value `x`",
        failure_kind: "user_script_error",
        exit_code: 101,
        retryable: false,
        summary_file_id: "sum_fail_123",
      },
      now
    );
    expect(wh.accepted).toBe(true);

    const failedJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray()[0]!;
    expect(failedJob.status).toBe("failed");
    expect(failedJob.summary_file_id).toBe("sum_fail_123");
    expect(failedJob.runtime_cleanup_state).toBe("released_to_pool");

    // Locked persistent CPU runtime MUST remain protected (never pending_delete / deleted)
    const rtAfter = getActiveRuntimeByName(store.sql, "runtimes/locked_cpu_hr")!;
    expect(rtAfter.locked).toBe(1);
    expect(rtAfter.retention_mode).toBe("persistent");
    expect(rtAfter.state).not.toBe("pending_delete");
    expect(deleteCalls).toHaveLength(0);
  });

  it("cancels rust_build on alarm if locked CPU disappears before provisioning (never crosses to locked GPU)", async () => {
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
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_cpu_hr",
      gpu_profile: "cpu_highram",
      pool: "cpu",
      state: "idle",
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
      current_job_id: null,
    });

    const core = makeCore();
    const res = await core.callMcpTool("submit_colab_job", {
      name: "azure-race",
      recipe: "rust_build",
      only_existing_locked: true,
      retention_mode: "persistent",
    });
    expect(res.isError).toBe(false);
    const jobId = String((res.data as { job_id: string }).job_id);

    // Locked CPU disappears before alarm tick while locked L4 still exists
    store.sql.exec(`DELETE FROM active_runtimes WHERE runtime_name = 'runtimes/locked_cpu_hr'`);

    now += 1000;
    await core.runAlarmTick();

    const job = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).toArray()[0]!;
    expect(job.status).toBe("cancelled");
    expect(job.error_msg).toContain("CPU ter-lock");
    expect(createCalls).toBe(0);
    expect(executeRuntimes).not.toContain("runtimes/locked_l4");
  });
});
