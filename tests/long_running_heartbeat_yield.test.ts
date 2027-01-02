import { describe, expect, it } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import { applyColabWebhook, enqueueSubmission } from "../src/do/state";
import {
  CACHE_SYNC_STALL_WATCHDOG_MS,
  computeNextAlarmAt,
  HEARTBEAT_WATCHDOG_MS,
} from "../src/do/scheduler";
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

  it("cache_sync phase decouples from hard wall-clock while bytes advance and only stalls after >180s zero progress", async () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);
    let now = BASE_NOW;
    seedValidOAuth(store, now);

    const orch = new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.example.workers.dev",
      async (input) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        if (url.includes("list_runtimes") || url.includes("colaboratory")) {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: JSON.stringify(["rt-cache-1"]) }] } }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ ok: true, result: { message_id: 1 } }), { status: 200 });
      },
      () => now
    );

    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Cache Sync Test",
        recipe: "lab_comparative_semitic",
        gpu_profile: "t4",
        params: { target_roots: ["قلب"] },
        max_runtime_minutes: 10, // 10 min hard wall-clock (must NOT kill active cache_sync at min 12!)
      },
      now
    );
    const jobId = sub.jobs[0]!.id;

    registerActiveRuntime(store.sql, {
      runtime_name: "rt-cache-1",
      gpu_profile: "t4",
      pool: "gpu",
      state: "busy",
      current_job_id: jobId,
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
    });
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'rt-cache-1', started_at = ?, last_heartbeat_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      now,
      now,
      jobId
    );

    // Send advancing cache_sync heartbeats every 60s for 12 minutes (> 10m max_runtime_sec and > 11m!)
    for (let m = 1; m <= 12; m++) {
      now = BASE_NOW + m * 60_000;
      const hb = applyColabWebhook(
        store.sql,
        store.tx,
        jobId,
        {
          event: "heartbeat",
          status: "running",
          phase: "cache_sync",
          cache_sync: {
            bundle: "bge-m3",
            stage: "downloading",
            bytes_downloaded: m * 150_000_000,
            total_bytes: 2_200_000_000,
            throughput_mbps: 2.5,
          },
        },
        now
      );
      expect(hb.accepted).toBe(true);
      await orch.runAlarmTick();
      const j = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
      expect(j.status).toBe("running");
      expect(j.phase).toBe("cache_sync");
    }

    // Now simulate byte counter stagnation (throughput_mbps = 0, same bytes_downloaded) for >180s
    const stallStart = now;
    now = stallStart + 60_000;
    applyColabWebhook(
      store.sql,
      store.tx,
      jobId,
      {
        event: "heartbeat",
        status: "running",
        phase: "cache_sync",
        cache_sync: {
          bundle: "bge-m3",
          stage: "downloading",
          bytes_downloaded: 12 * 150_000_000,
          total_bytes: 2_200_000_000,
          throughput_mbps: 0,
        },
      },
      now
    );
    await orch.runAlarmTick();
    expect(store.sql.exec<JobRow>(`SELECT status FROM jobs WHERE id = ?`, jobId).one().status).toBe("running");

    now = stallStart + CACHE_SYNC_STALL_WATCHDOG_MS + 1000;
    await orch.runAlarmTick();
    const stalledJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, jobId).one();
    expect(stalledJob.status).toBe("timed_out");
    expect(stalledJob.error_msg).toContain("stagnan >180 detik");
    store.close();
  });

  it("exempts non-download cache_sync stages (verifying/extracting/compressing/hashing) from 180s byte-stall watchdog", async () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);
    let now = BASE_NOW;
    seedValidOAuth(store, now);

    const orch = new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.example.workers.dev",
      async (input) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        if (url.includes("list_runtimes") || url.includes("colaboratory")) {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: JSON.stringify(["rt-non-dl"]) }] } }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ ok: true, result: { message_id: 1 } }), { status: 200 });
      },
      () => now
    );

    const { jobs } = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Big Bundle Verify/Extract/Compress",
        recipe: "query_semantic_index",
        gpu_profile: "l4",
        params: { queries: ["النظم"] },
      },
      now
    );
    const jobId = jobs[0]!.id;
    registerActiveRuntime(store.sql, {
      runtime_name: "rt-non-dl",
      gpu_profile: "l4",
      pool: "gpu",
      state: "busy",
      current_job_id: jobId,
      retention_mode: "persistent",
      locked: 1,
      nowMs: now,
    });
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'rt-non-dl', started_at = ?, last_heartbeat_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      now,
      now,
      jobId
    );

    for (const stage of ["verifying", "extracting", "compressing", "hashing"] as const) {
      applyColabWebhook(
        store.sql,
        store.tx,
        jobId,
        {
          event: "heartbeat",
          status: "running",
          phase: "cache_sync",
          cache_sync: {
            bundle: "qwen3-reranker-4b",
            stage,
            bytes_downloaded: 6_170_000_000,
            total_bytes: 6_170_000_000,
            throughput_mbps: 0,
          },
        },
        now
      );
      // Advance >180s (240s) with zero byte movement while still within 600s heartbeat window
      now += CACHE_SYNC_STALL_WATCHDOG_MS + 60_000;
      await orch.runAlarmTick();
      const row = store.sql.exec<JobRow>(`SELECT status, cache_sync_stage FROM jobs WHERE id = ?`, jobId).one();
      expect(row.status).toBe("running");
      expect(row.cache_sync_stage).toBe(stage);
    }

    store.close();
  });
});
