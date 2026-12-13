import { describe, expect, it, vi } from "vitest";
import { DriveClient } from "../src/drive/client";
import { OrchestratorCore } from "../src/do/orchestrator";
import { initSchema } from "../src/do/schema";
import { createMockSqlStorage } from "./helpers/sqlite_do";
import type { Env } from "../src/types";

function makeTestEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    TELEGRAM_BOT_TOKEN: "tg_test_token",
    TELEGRAM_CHAT_ID: "123456",
    TELEGRAM_WEBHOOK_SECRET: "tg_secret",
    ADMIN_SECRET: "admin_secret_123456",
    MCP_PATH_SECRET: "mcp_secret_123456",
    GOOGLE_CLIENT_ID: "google_cid",
    GOOGLE_CLIENT_SECRET: "google_csec",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/example/repo/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

describe("Phase 1 Shared Fixes (S4 & S5)", () => {
  it("S4: DriveClient.readDriveFileSlice reads PNGs > 64 KiB up to 256 KiB without 65536-byte truncation", async () => {
    const pngBytes = new Uint8Array(72_500);
    pngBytes[0] = 0x89;
    pngBytes[1] = 0x50;
    pngBytes[2] = 0x4e;
    pngBytes[3] = 0x47;
    let seenRangeHeader = "";

    const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      seenRangeHeader = headers.get("Range") ?? "";
      return new Response(pngBytes, {
        status: 206,
        headers: {
          "Content-Range": `bytes 0-${pngBytes.byteLength - 1}/${pngBytes.byteLength}`,
        },
      });
    });

    const store = createMockSqlStorage();
    initSchema(store.sql);
    const drive = new DriveClient(store.sql, fetchMock as typeof fetch);
    const slice = await drive.readDriveFileSlice("at_test", "img_72k", {
      offsetBytes: 0,
      maxBytes: 256 * 1024 + 1,
      timeoutMs: 5000,
    });

    expect(seenRangeHeader).toBe("bytes=0-262144");
    expect(slice.bytes.byteLength).toBe(72_500);
    expect(slice.totalBytes).toBe(72_500);
  });

  it("S5: hard-timeout watchdog uses provision_started_at fallback so 65m queue wait does not revoke job_secret", async () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);
    const createdAt = 1_000_000;
    const provisionStartedAt = createdAt + 65 * 60 * 1000; // queued 65 minutes
    const now = provisionStartedAt + 5 * 60 * 1000; // running only 5 minutes

    const orch = new OrchestratorCore(
      makeTestEnv(),
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.example.workers.dev",
      vi.fn() as unknown as typeof fetch,
      () => now
    );

    store.sql.exec(
      `INSERT INTO jobs (
        id, request_id, name, recipe, gpu_profile, pool, status, params_json,
        drive_output_folder, max_runtime_sec, created_at, provision_started_at,
        started_at, last_heartbeat_at, runtime_name, job_secret_hash
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      "job_queued_long",
      "req_queued_long",
      "Long Queue Job",
      "lab_vllm_linguistic_miner",
      "gpu_l4",
      "gpu",
      "running",
      "{}",
      "outputs/job_queued_long",
      3600, // 60 min max runtime < 65 min queue wait!
      createdAt,
      provisionStartedAt,
      null,
      now - 10_000,
      "projects/p/locations/us/runtimes/rt-1",
      "hash_keep_alive"
    );

    await (orch as unknown as { alarmStepWatchdogs: (t: number) => Promise<void> }).alarmStepWatchdogs(now);

    const row = store.sql.exec<{ status: string; job_secret_hash: string | null }>(
      `SELECT status, job_secret_hash FROM jobs WHERE id = ?`,
      "job_queued_long"
    ).one();
    expect(row.status).toBe("running");
    expect(row.job_secret_hash).toBe("hash_keep_alive");
  });
});
