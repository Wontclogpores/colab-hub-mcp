import { describe, expect, it } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import { applyColabWebhook, enqueueSubmission } from "../src/do/state";
import { computeNextAlarmAt, HEARTBEAT_WATCHDOG_MS } from "../src/do/scheduler";
import { getActiveRuntimeByName, registerActiveRuntime } from "../src/do/runtime_pool";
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

function seedValidOAuth(store: MockDoSqlite, nowMs = BASE_NOW) {
  store.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_valid', 'rt_valid', ?, ?, 'valid', NULL, NULL, 'colaboratory drive', ?)`,
    nowMs + 3_600_000,
    nowMs,
    nowMs
  );
}

describe("Long-running heartbeat & checkpoint_yield auto-continuation", () => {
  it("active heartbeat updates last_heartbeat_at & last_active_at and prevents watchdog timeout", async () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);
    let now = BASE_NOW;
    seedValidOAuth(store, now);

    const orch = new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      {
        setAlarm: () => {},
        deleteAlarm: () => {},
      },
      "https://hub.example.workers.dev",
      async () => new Response(JSON.stringify({ ok: true, result: { message_id: 1 } }), { status: 200 }),
      () => now
    );

    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Long Shamela",
        recipe: "shamela_bulk_export",
        gpu_profile: "t4",
        params: { source: "shamela_mcp", book_ids: ["23018"] },
        max_runtime_minutes: 120,
      },
      now
    );
    const jobId = sub.jobs[0]!.id;

    registerActiveRuntime(store.sql, {
      runtime_name: "rt-long-1",
      gpu_profile: "t4",
      pool: "gpu",
      state: "busy",
      current_job_id: jobId,
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
    });
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'rt-long-1', started_at = ?, last_heartbeat_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      now,
      now,
      jobId
    );

    // Advance 9 minutes -> send active heartbeat -> advance another 5 minutes (14 min total > 10 min watchdog)
    now = BASE_NOW + 9 * 60_000;
    const hb = applyColabWebhook(store.sql, store.tx, jobId, { event: "heartbeat", status: "running" }, now);
    expect(hb.accepted).toBe(true);

    const rtAfterHb = getActiveRuntimeByName(store.sql, "rt-long-1")!;
    expect(rtAfterHb.last_active_at).toBe(now);

    now = BASE_NOW + 14 * 60_000;
    await orch.runAlarmTick();

    const jobAfter = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(jobAfter.status).toBe("running");
    expect(jobAfter.last_heartbeat_at).toBe(BASE_NOW + 9 * 60_000);

    // Next alarm should be anchored to last_heartbeat_at + HEARTBEAT_WATCHDOG_MS
    const nextAlarm = computeNextAlarmAt(store.sql, now, { gpu: 1, cpu: 2 });
    expect(nextAlarm).toBe(BASE_NOW + 9 * 60_000 + HEARTBEAT_WATCHDOG_MS);
    store.close();
  });

  it("checkpoint_yield re-queues job with resume_from_checkpoint=1 and keeps locked GPU runtime alive", () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);
    const t0 = BASE_NOW;
    seedValidOAuth(store, t0);

    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Shamela Slice",
        recipe: "shamela_bulk_export",
        gpu_profile: "a100",
        params: { source: "shamela_mcp", book_ids: ["23018", "23019"] },
      },
      t0
    );
    const jobId = sub.jobs[0]!.id;

    registerActiveRuntime(store.sql, {
      runtime_name: "rt-locked-a100",
      gpu_profile: "a100",
      pool: "gpu",
      state: "busy",
      current_job_id: jobId,
      retention_mode: "persistent",
      locked: 1,
      nowMs: t0,
    });
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'rt-locked-a100', started_at = ?, last_heartbeat_at = ?, job_secret_hash = 'hash123' WHERE id = ?`,
      t0,
      t0,
      jobId
    );

    const tYield = t0 + 45 * 60_000;
    const res = applyColabWebhook(
      store.sql,
      store.tx,
      jobId,
      {
        event: "checkpoint_yield",
        progress_pct: 55,
        message: "Soft-slice 45m tercapai — menjadwalkan lanjutan...",
      },
      tYield
    );
    expect(res.accepted).toBe(true);

    const job = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(job.status).toBe("queued");
    expect(job.resume_from_checkpoint).toBe(1);
    expect(job.progress_pct).toBe(55);
    expect(job.next_provision_at).toBe(tYield + 2000);
    expect(job.job_secret_hash).toBeNull();
    expect(job.runtime_cleanup_state).toBe("none");

    // Locked GPU runtime must remain alive, locked, and idle for immediate reuse
    const rt = getActiveRuntimeByName(store.sql, "rt-locked-a100")!;
    expect(rt).not.toBeNull();
    expect(rt.state).toBe("idle");
    expect(rt.locked).toBe(1);
    expect(rt.current_job_id).toBeNull();
    expect(rt.next_cleanup_at).toBeNull();

    // Alarm should be scheduled for continuation (or immediate TG notification at +250ms)
    const nextAlarm = computeNextAlarmAt(store.sql, tYield, { gpu: 1, cpu: 2 });
    expect(nextAlarm).not.toBeNull();
    expect(nextAlarm!).toBeLessThanOrEqual(tYield + 2000);
    store.close();
  });
});
