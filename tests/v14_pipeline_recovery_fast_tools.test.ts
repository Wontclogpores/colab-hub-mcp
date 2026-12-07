import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import {
  applyColabWebhook,
  enqueueSubmission,
  handlePreemptedRunningJob,
  MAX_PREEMPT_RECOVERIES,
} from "../src/do/state";
import {
  cascadeBlockedByFailure,
  resolveStageDriveInput,
  resolveStageDriveInputs,
  unblockDownstreamStages,
} from "../src/do/pipeline";
import { pickNextEligibleJob } from "../src/do/scheduler";
import {
  getActiveRuntimeByName,
  getGpuLockRequest,
  registerActiveRuntime,
} from "../src/do/runtime_pool";
import { validateAndNormalizeSubmission } from "../src/recipes/validator";
import { TelegramClient } from "../src/telegram/client";
import type { Env, JobRow } from "../src/types";

const BASE_NOW = 1_760_000_000_000;

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp-secret-v14-xyz",
    ADMIN_SECRET: "admin-secret-v14-xyz",
    GOOGLE_CLIENT_ID: "cid",
    GOOGLE_CLIENT_SECRET: "csec-secret-value",
    TELEGRAM_BOT_TOKEN: "tg-bot-token-123456",
    TELEGRAM_CHAT_ID: "999999",
    TELEGRAM_WEBHOOK_SECRET: "tg-wh-sec",
    HF_TOKEN: "hf_superSecretTokenValue12345",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/org/repo/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

function seedValidAuth(sql: ReturnType<typeof createMockSqlStorage>["sql"], nowMs = BASE_NOW) {
  sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, scopes, updated_at)
     VALUES ('google', 'ya29.valid_access_token_xyz', 'rt_valid', ?, ?, 'valid', 'drive', ?)`,
    nowMs + 3_600_000,
    nowMs,
    nowMs
  );
}

describe("v1.4 Pipeline Recovery, Fan-In, Telemetry & Fast Tools", () => {
  let store: ReturnType<typeof createMockSqlStorage>;
  let env: Env;
  let now: number;
  let alarmAt: number | null;
  let tgMessages: string[];
  let colabListRuntimes: string[];
  let lastExecuteCodePayload: string | null;
  let executeCodeOutput: string;
  let driveFiles: Record<
    string,
    { id: string; name: string; mimeType: string; bytes: Uint8Array; parentId?: string }
  >;
  let core: OrchestratorCore;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
    now = BASE_NOW;
    alarmAt = null;
    tgMessages = [];
    colabListRuntimes = [];
    lastExecuteCodePayload = null;
    executeCodeOutput = "";
    driveFiles = {};
    seedValidAuth(store.sql, BASE_NOW);

    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;

      if (url.includes("api.telegram.org")) {
        const body = init?.body ? JSON.parse(String(init.body)) : {};
        if (typeof body.text === "string") tgMessages.push(body.text);
        return new Response(JSON.stringify({ ok: true, result: { message_id: 42 } }), {
          status: 200,
        });
      }

      if (url.includes("colaboratory.googleapis.com/mcp")) {
        const rpc = JSON.parse(String(init?.body)) as {
          id: number;
          params: { name: string; arguments: Record<string, unknown> };
        };
        const tool = rpc.params.name;
        if (tool === "list_runtimes") {
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [
                  {
                    type: "text",
                    text: JSON.stringify({
                      runtimes: colabListRuntimes.map((name) => ({ name })),
                    }),
                  },
                ],
              },
            }),
            { status: 200 }
          );
        }
        if (tool === "execute_code") {
          lastExecuteCodePayload = String(rpc.params.arguments.code ?? "");
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: rpc.id,
              result: {
                content: [{ type: "text", text: executeCodeOutput }],
              },
            }),
            { status: 200 }
          );
        }
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: rpc.id,
            result: { content: [{ type: "text", text: "{}" }] },
          }),
          { status: 200 }
        );
      }

      if (url.includes("www.googleapis.com/drive/v3/files")) {
        // Range / media download
        const mediaMatch = url.match(/\/files\/([^/?]+)\?alt=media/);
        if (mediaMatch) {
          const fid = decodeURIComponent(mediaMatch[1]!);
          const item = driveFiles[fid];
          if (!item) return new Response("Not Found", { status: 404 });
          const rangeHdr =
            init?.headers && !Array.isArray(init.headers)
              ? (init.headers as Record<string, string>).Range ??
                (init.headers as Record<string, string>).range
              : undefined;
          const total = item.bytes.byteLength;
          if (rangeHdr) {
            const rm = rangeHdr.match(/bytes=(\d+)-(\d+)/);
            if (rm) {
              const start = Number(rm[1]);
              const end = Math.min(Number(rm[2]), total - 1);
              if (start >= total) {
                return new Response("", {
                  status: 416,
                  headers: { "Content-Range": `bytes */${total}` },
                });
              }
              const slice = item.bytes.subarray(start, end + 1);
              return new Response(slice, {
                status: 206,
                headers: {
                  "Content-Range": `bytes ${start}-${end}/${total}`,
                  "Content-Length": String(slice.byteLength),
                },
              });
            }
          }
          return new Response(item.bytes, {
            status: 200,
            headers: { "Content-Length": String(total) },
          });
        }

        // Metadata lookup
        const metaMatch = url.match(/\/files\/([^/?]+)\?fields=/);
        if (metaMatch) {
          const fid = decodeURIComponent(metaMatch[1]!);
          const item = driveFiles[fid];
          if (!item) return new Response("Not Found", { status: 404 });
          return new Response(
            JSON.stringify({
              id: item.id,
              name: item.name,
              mimeType: item.mimeType,
              size: String(item.bytes.byteLength),
              trashed: false,
            }),
            { status: 200 }
          );
        }

        // Folder search / list
        if (url.includes("?q=")) {
          const u = new URL(url);
          const q = u.searchParams.get("q") ?? "";
          const matches = Object.values(driveFiles).filter((f) => {
            if (f.parentId && !q.includes(`'${f.parentId}' in parents`)) return false;
            const nameMatch = q.match(/name = '([^']+)'/);
            if (nameMatch && f.name !== nameMatch[1]) return false;
            return true;
          });
          return new Response(
            JSON.stringify({
              files: matches.map((m) => ({
                id: m.id,
                name: m.name,
                mimeType: m.mimeType,
                size: String(m.bytes.byteLength),
              })),
            }),
            { status: 200 }
          );
        }
      }

      return new Response("Not mocked", { status: 500 });
    };

    core = new OrchestratorCore(
      env,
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
      mockFetch,
      () => now
    );
  });

  // -------------------------------------------------------------------------
  // 1. Cross-Pipeline Chaining (depends_on_job_id)
  // -------------------------------------------------------------------------
  describe("1. Cross-Pipeline Chaining (depends_on_job_id)", () => {
    it("allows submitting a job or pipeline stage[0] depending on a parent job from another pipeline", async () => {
      const parentRes = await core.callMcpTool("submit_colab_job", {
        name: "Parent Pipeline",
        recipe: "shamela_bulk_export",
        gpu_profile: "cpu",
      });
      expect(parentRes.isError).toBe(false);
      const parentId = (parentRes.data as { job_id: string }).job_id;

      const childRes = await core.callMcpTool("submit_colab_job", {
        name: "Downstream Pipeline",
        depends_on_job_id: parentId,
        stages: [
          { name: "Merge", recipe: "merge_corpora", gpu_profile: "cpu", drive_input: "$PREV_OUTPUT" },
          { name: "Analyze", recipe: "lab_arudh_stylometry", gpu_profile: "cpu" },
        ],
      });
      expect(childRes.isError).toBe(false);
      const childJobs = (childRes.data as { jobs: Array<{ job_id: string; depends_on_job_id: string | null }> }).jobs;
      expect(childJobs).toHaveLength(2);
      expect(childJobs[0]!.depends_on_job_id).toBe(parentId);
      expect(childJobs[1]!.depends_on_job_id).toBe(childJobs[0]!.job_id);

      // Scheduler must NOT pick child before parent completes
      const picked1 = pickNextEligibleJob(store.sql, now, { gpu: 1, cpu: 2 });
      expect(picked1?.id).toBe(parentId);

      // Mark parent running -> child still not eligible
      store.sql.exec(`UPDATE jobs SET status = 'running' WHERE id = ?`, parentId);
      expect(pickNextEligibleJob(store.sql, now, { gpu: 1, cpu: 2 })).toBeNull();

      // Complete parent with runtime cleanup done -> child[0] becomes eligible
      store.sql.exec(
        `UPDATE jobs SET status = 'completed', runtime_cleanup_state = 'deleted', drive_output_folder_id = 'drv_parent_out' WHERE id = ?`,
        parentId
      );
      const picked2 = pickNextEligibleJob(store.sql, now, { gpu: 1, cpu: 2 });
      expect(picked2?.id).toBe(childJobs[0]!.job_id);
      expect(resolveStageDriveInput(store.sql, picked2!)).toBe("drv_parent_out");
    });

    it("rejects nonexistent or failed/cancelled parent job_id", async () => {
      const missing = await core.callMcpTool("submit_colab_job", {
        name: "Bad Dep",
        recipe: "merge_corpora",
        depends_on_job_id: "job_does_not_exist",
      });
      expect(missing.isError).toBe(true);

      const parent = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "Failed Parent", recipe: "shamela_bulk_export", gpu_profile: "cpu" },
        now
      ).jobs[0]!;
      store.sql.exec(`UPDATE jobs SET status = 'failed' WHERE id = ?`, parent.id);

      const failedDep = await core.callMcpTool("submit_colab_job", {
        name: "Depends on Failed",
        recipe: "merge_corpora",
        depends_on_job_id: parent.id,
      });
      expect(failedDep.isError).toBe(true);
    });

    it("cascades blocked_by_failure and unblocks across pipeline boundaries", () => {
      const p1 = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "Root Job", recipe: "shamela_bulk_export", gpu_profile: "cpu" },
        now
      ).jobs[0]!;
      const p2 = enqueueSubmission(
        store.sql,
        store.tx,
        {
          name: "Chained Pipeline",
          depends_on_job_id: p1.id,
          stages: [
            { name: "Stage A", recipe: "merge_corpora", gpu_profile: "cpu" },
            { name: "Stage B", recipe: "lab_arudh_stylometry", gpu_profile: "cpu" },
          ],
        },
        now + 10
      ).jobs;

      const blocked = cascadeBlockedByFailure(store.sql, p1.pipeline_id, p1.stage_index, p1.id);
      expect(blocked).toBe(2);
      for (const j of p2) {
        const row = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j.id).one();
        expect(row.status).toBe("blocked_by_failure");
      }

      const unblocked = unblockDownstreamStages(store.sql, p1.pipeline_id, p1.stage_index, p1.id);
      expect(unblocked).toBe(2);
      for (const j of p2) {
        const row = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, j.id).one();
        expect(row.status).toBe("queued");
      }
    });
  });

  // -------------------------------------------------------------------------
  // 2. Multi-Stage Fan-In (drive_inputs / $STAGE_N / $JOB:<id>)
  // -------------------------------------------------------------------------
  describe("2. Multi-Stage Fan-In (drive_inputs & $STAGE_N)", () => {
    it("validates drive_inputs count and forward $STAGE_N references", () => {
      const badForward = validateAndNormalizeSubmission(
        {
          name: "Bad Fan-In",
          stages: [
            { name: "S0", recipe: "shamela_bulk_export" },
            { name: "S1", recipe: "merge_corpora", drive_inputs: ["$STAGE_0", "$STAGE_1"] },
          ],
        },
        { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
      );
      expect(badForward.ok).toBe(false);

      const tooMany = validateAndNormalizeSubmission(
        {
          name: "Too Many Inputs",
          recipe: "merge_corpora",
          drive_inputs: Array.from({ length: 21 }, (_, i) => `drv_${i}`),
        },
        { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
      );
      expect(tooMany.ok).toBe(false);
    });

    it("resolves $STAGE_0, $STAGE_1, $JOB:<id>, and Drive URLs in resolveStageDriveInputs", () => {
      const extJob = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "External", recipe: "shamela_bulk_export", gpu_profile: "cpu" },
        now
      ).jobs[0]!;
      store.sql.exec(
        `UPDATE jobs SET drive_output_folder_id = 'drv_ext_999' WHERE id = ?`,
        extJob.id
      );

      const pipe = enqueueSubmission(
        store.sql,
        store.tx,
        {
          name: "Fan-In Pipeline",
          stages: [
            { name: "Batch 1", recipe: "shamela_bulk_export", gpu_profile: "cpu" },
            { name: "Batch 2", recipe: "shamela_bulk_export", gpu_profile: "cpu" },
            {
              name: "Merge All",
              recipe: "merge_corpora",
              gpu_profile: "l4",
              drive_inputs: [
                "$STAGE_0",
                "$STAGE_1",
                `$JOB:${extJob.id}`,
                "https://drive.google.com/drive/folders/drv_url_folder_77",
              ],
            },
          ],
        },
        now + 50
      ).jobs;

      store.sql.exec(
        `UPDATE jobs SET drive_output_folder_id = 'drv_stage_0' WHERE id = ?`,
        pipe[0]!.id
      );
      store.sql.exec(
        `UPDATE jobs SET drive_output_folder_id = 'drv_stage_1' WHERE id = ?`,
        pipe[1]!.id
      );

      const mergeJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, pipe[2]!.id).one();
      const resolved = resolveStageDriveInputs(store.sql, mergeJob);
      expect(resolved).toEqual([
        "drv_stage_0",
        "drv_stage_1",
        "drv_ext_999",
        "drv_url_folder_77",
      ]);

      // Verify persisted back to jobs.drive_inputs_json
      const refreshed = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, pipe[2]!.id).one();
      expect(JSON.parse(refreshed.drive_inputs_json!)).toEqual(resolved);
    });
  });

  // -------------------------------------------------------------------------
  // 3. Auto-Reacquire & Auto-Resume saat Preempted (preempt_recovery: "rehunt_strict")
  // -------------------------------------------------------------------------
  describe("3. Preempt Recovery (rehunt_strict)", () => {
    it("re-queues job with resume_from_checkpoint=1, activates strict 60m Auto-Hunter, and notifies Telegram on preemption", async () => {
      registerActiveRuntime(store.sql, {
        runtime_name: "runtimes/l4_locked_1",
        gpu_profile: "l4",
        pool: "gpu",
        state: "busy",
        current_job_id: null,
        retention_mode: "persistent",
        locked: 1,
        nowMs: now - 300_000,
      });

      const sub = enqueueSubmission(
        store.sql,
        store.tx,
        {
          name: "Strict L4 Job",
          recipe: "video_multimodal_intel",
          gpu_profile: "l4",
          params: { _fallback_policy: "strict" }, // locked:1 + strict => auto-defaults to rehunt_strict!
        },
        now - 200_000
      );
      const job = sub.jobs[0]!;
      store.sql.exec(
        `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/l4_locked_1', started_at = ?, last_heartbeat_at = ? WHERE id = ?`,
        now - 700_000,
        now - 650_000, // > 10m heartbeat watchdog
        job.id
      );
      store.sql.exec(
        `UPDATE active_runtimes SET current_job_id = ? WHERE runtime_name = 'runtimes/l4_locked_1'`,
        job.id
      );

      // listRuntimes returns [] -> runtime preempted!
      colabListRuntimes = [];
      await core.runAlarmTick();

      // Runtime entry deleted from active_runtimes
      expect(getActiveRuntimeByName(store.sql, "runtimes/l4_locked_1")).toBeNull();

      // Job re-queued with resume_from_checkpoint=1
      const updated = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
      expect(updated.status).toBe("queued");
      expect(updated.resume_from_checkpoint).toBe(1);
      expect(updated.runtime_name).toBeNull();

      // pending_gpu_lock Auto-Hunter activated for exact profile 'l4', strict (no any_gpu), 60m
      const lockReq = getGpuLockRequest(store.sql);
      expect(lockReq).not.toBeNull();
      expect(lockReq!.profile).toBe("l4");
      expect(lockReq!.any_gpu).toBeUndefined();
      expect(lockReq!.hunt_until).toBe(now + 60 * 60_000);

      // Telegram notification sent
      expect(tgMessages.some((m) => m.includes("Auto-Recovery #1/3"))).toBe(true);
      expect(alarmAt).not.toBeNull();
    });

    it("caps auto-recovery at 3 attempts and marks permanently failed on 4th preemption", () => {
      const sub = enqueueSubmission(
        store.sql,
        store.tx,
        {
          name: "Preempt Cap Job",
          recipe: "finetune_model",
          gpu_profile: "l4",
          params: {
            _preempt_recovery: "rehunt_strict",
            _preempt_recovery_count: MAX_PREEMPT_RECOVERIES,
          },
        },
        now
      );
      const job = sub.jobs[0]!;
      store.sql.exec(
        `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/l4_dead' WHERE id = ?`,
        job.id
      );
      const fresh = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();

      const res = handlePreemptedRunningJob(store.sql, store.tx, fresh, now);
      expect(res.recovered).toBe(false);
      expect(res.limit_reached).toBe(true);

      const failed = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
      expect(failed.status).toBe("failed");
      expect(failed.error_msg).toContain("3/3");
    });
  });

  // -------------------------------------------------------------------------
  // 4. Active Heartbeat Runtime Telemetry
  // -------------------------------------------------------------------------
  describe("4. Runtime Health Telemetry on Heartbeat", () => {
    it("persists telemetry via applyColabWebhook (0 subrequests) and exposes it in get_job_status", async () => {
      const sub = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "Telemetry Job", recipe: "ocr_pdf_to_drive", gpu_profile: "l4" },
        now
      );
      const job = sub.jobs[0]!;
      registerActiveRuntime(store.sql, {
        runtime_name: "runtimes/l4_tel",
        gpu_profile: "l4",
        pool: "gpu",
        state: "busy",
        current_job_id: job.id,
        retention_mode: "persistent",
        locked: 1,
        nowMs: now,
      });
      store.sql.exec(
        `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/l4_tel' WHERE id = ?`,
        job.id
      );

      const hbAt = now + 60_000;
      const applied = applyColabWebhook(
        store.sql,
        store.tx,
        job.id,
        {
          event: "heartbeat",
          status: "running",
          telemetry: {
            vram_used_mb: 14320,
            vram_total_mb: 23034,
            ram_used_gb: 18.42,
            ram_total_gb: 53.0,
            tmp_free_gb: 82.15,
          },
        },
        hbAt
      );
      expect(applied.accepted).toBe(true);

      const statusRes = await core.callMcpTool("get_job_status", {});
      expect(statusRes.isError).toBe(false);
      const rts = (statusRes.data as { active_runtimes: Array<Record<string, unknown>> }).active_runtimes;
      expect(rts).toHaveLength(1);
      expect(rts[0]!.vram_used_mb).toBe(14320);
      expect(rts[0]!.vram_total_mb).toBe(23034);
      expect(rts[0]!.ram_used_gb).toBe(18.42);
      expect(rts[0]!.ram_total_gb).toBe(53);
      expect(rts[0]!.tmp_free_gb).toBe(82.15);
      expect(rts[0]!.last_telemetry_at).toBe(hbAt);
    });
  });

  // -------------------------------------------------------------------------
  // 5. MCP Tool read_drive_artifact
  // -------------------------------------------------------------------------
  describe("5. MCP Tool read_drive_artifact", () => {
    it("reads sliced JSON artifacts with Range headers and returns truncated/total_bytes/next_offset", async () => {
      const sub = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "Artifact Job", recipe: "lab_arudh_stylometry", gpu_profile: "cpu" },
        now
      );
      const job = sub.jobs[0]!;
      const jsonText = JSON.stringify({ verses: 120, bahr: "الطويل", details: "x".repeat(100) });
      const rawBytes = new TextEncoder().encode(jsonText);

      driveFiles["file_analysis_1"] = {
        id: "file_analysis_1",
        name: "analysis.json",
        mimeType: "application/json",
        bytes: rawBytes,
        parentId: "folder_out_1",
      };
      store.sql.exec(
        `UPDATE jobs SET status = 'completed', drive_output_folder_id = 'folder_out_1' WHERE id = ?`,
        job.id
      );

      // First chunk
      const r1 = await core.callMcpTool("read_drive_artifact", {
        job_id: job.id,
        filename: "analysis.json",
        offset_bytes: 0,
        max_bytes: 50,
      });
      expect(r1.isError).toBe(false);
      const d1 = r1.data as {
        truncated: boolean;
        total_bytes: number;
        next_offset: number | null;
        content: string;
      };
      expect(d1.truncated).toBe(true);
      expect(d1.total_bytes).toBe(rawBytes.byteLength);
      expect(d1.next_offset).toBe(50);
      expect(d1.content).toBe(new TextDecoder("utf-8").decode(rawBytes.subarray(0, 50)));

      // Second chunk to end
      const r2 = await core.callMcpTool("read_drive_artifact", {
        job_id: job.id,
        filename: "analysis.json",
        offset_bytes: 50,
        max_bytes: 1000,
      });
      expect(r2.isError).toBe(false);
      const d2 = r2.data as { truncated: boolean; next_offset: number | null; content: string };
      expect(d2.truncated).toBe(false);
      expect(d2.next_offset).toBeNull();
      expect(d1.content + d2.content).toBe(jsonText);
    });

    it("rejects pure binary files by extension/mimeType and by NUL bytes", async () => {
      const sub = enqueueSubmission(
        store.sql,
        store.tx,
        { name: "Binary Job", recipe: "data_crunch", gpu_profile: "cpu" },
        now
      );
      const job = sub.jobs[0]!;
      driveFiles["file_png"] = {
        id: "file_png",
        name: "preview_chart.png",
        mimeType: "image/png",
        bytes: new Uint8Array([0x89, 0x50, 0x4e, 0x47]),
        parentId: "folder_bin",
      };
      driveFiles["file_sneaky"] = {
        id: "file_sneaky",
        name: "mystery.dat",
        mimeType: "application/octet-stream",
        bytes: new Uint8Array([0x41, 0x42, 0x00, 0x43]),
        parentId: "folder_bin",
      };
      store.sql.exec(
        `UPDATE jobs SET status = 'completed', drive_output_folder_id = 'folder_bin' WHERE id = ?`,
        job.id
      );

      const pngRes = await core.callMcpTool("read_drive_artifact", {
        job_id: job.id,
        filename: "preview_chart.png",
      });
      expect(pngRes.isError).toBe(true);
      expect(String((pngRes.data as { error: string }).error)).toContain("biner");

      const sneakyRes = await core.callMcpTool("read_drive_artifact", {
        job_id: job.id,
        filename: "mystery.dat",
      });
      expect(sneakyRes.isError).toBe(true);
      expect(String((sneakyRes.data as { error: string }).error)).toContain("biner");
    });
  });

  // -------------------------------------------------------------------------
  // 6. MCP Tool run_quick_cell
  // -------------------------------------------------------------------------
  describe("6. MCP Tool run_quick_cell", () => {
    it("rejects busy runtimes to avoid colliding with running jobs", async () => {
      registerActiveRuntime(store.sql, {
        runtime_name: "runtimes/l4_busy",
        gpu_profile: "l4",
        pool: "gpu",
        state: "busy",
        current_job_id: "job_active_1",
        retention_mode: "persistent",
        locked: 1,
        nowMs: now,
      });

      const res = await core.callMcpTool("run_quick_cell", {
        code: "print(1+1)",
        runtime_name: "runtimes/l4_busy",
      });
      expect(res.isError).toBe(true);
      expect(String((res.data as { error: string }).error)).toContain("busy");
    });

    it("executes on idle runtime with clean env wrapper, scrubs secrets, and resets last_active_at", async () => {
      registerActiveRuntime(store.sql, {
        runtime_name: "runtimes/l4_idle",
        gpu_profile: "l4",
        pool: "gpu",
        state: "idle",
        current_job_id: null,
        retention_mode: "persistent",
        locked: 1,
        nowMs: now - 120_000,
      });

      executeCodeOutput =
        "__COLAB_HUB_QUICK_CELL_JSON__:" +
        JSON.stringify({
          exit_code: 0,
          stdout: `ok hf_superSecretTokenValue12345 ya29.valid_access_token_xyz`,
          stderr: `warn ghp_abcd1234567890efgh`,
          timed_out: false,
        });

      const res = await core.callMcpTool("run_quick_cell", {
        code: "print('hello')",
        timeout_sec: 15,
      });
      expect(res.isError).toBe(false);
      const data = res.data as {
        runtime_name: string;
        exit_code: number;
        stdout: string;
        stderr: string;
        last_active_at: number;
      };
      expect(data.runtime_name).toBe("runtimes/l4_idle");
      expect(data.exit_code).toBe(0);
      expect(data.stdout).not.toContain("hf_superSecretTokenValue12345");
      expect(data.stdout).not.toContain("ya29.valid_access_token_xyz");
      expect(data.stderr).not.toContain("ghp_abcd1234567890efgh");
      expect(data.stdout).toContain("[REDACTED]");
      expect(data.stderr).toContain("[REDACTED_GH_TOKEN]");

      // Wrapper must strip sensitive env vars
      expect(lastExecuteCodePayload).toContain("_CLEAN_ENV");
      expect(lastExecuteCodePayload).toContain("HF_TOKEN");

      // active_runtimes.last_active_at must be reset to now
      const rt = getActiveRuntimeByName(store.sql, "runtimes/l4_idle")!;
      expect(rt.last_active_at).toBe(now);
    });

    it("rejects code exceeding 16 KB", async () => {
      const res = await core.callMcpTool("run_quick_cell", {
        code: "x = '" + "a".repeat(17_000) + "'",
      });
      expect(res.isError).toBe(true);
      expect(String((res.data as { error: string }).error)).toContain("16 KB");
    });
  });

  // -------------------------------------------------------------------------
  // 7. Telegram Card Telemetry & Dependency Display
  // -------------------------------------------------------------------------
  describe("7. Telegram Card Telemetry & Dependency Display", () => {
    it("renders runtime telemetry on running job card and depends_on_job_id on queued card", () => {
      const tg = new TelegramClient(env, store.sql);
      registerActiveRuntime(store.sql, {
        runtime_name: "runtimes/l4_tg",
        gpu_profile: "l4",
        pool: "gpu",
        state: "busy",
        current_job_id: "job_run_tg",
        retention_mode: "persistent",
        locked: 1,
        nowMs: now - 60_000,
      });
      store.sql.exec(
        `UPDATE active_runtimes
         SET vram_used_mb = 15360, vram_total_mb = 23040, ram_used_gb = 18.4, ram_total_gb = 53.0, tmp_free_gb = 82.1, last_telemetry_at = ?
         WHERE runtime_name = 'runtimes/l4_tg'`,
        now
      );

      const runningCard = tg.renderJobCard(
        {
          id: "job_run_tg",
          pipeline_id: null,
          stage_index: 0,
          depends_on_job_id: null,
          name: "Video Job",
          recipe: "video_multimodal_intel",
          gpu_profile: "l4",
          pool: "gpu",
          request_id: "req_1",
          provision_attempts: 1,
          provision_started_at: now - 60_000,
          next_provision_at: null,
          runtime_name: "runtimes/l4_tg",
          runtime_cleanup_state: "active",
          cleanup_attempts: 0,
          next_cleanup_at: null,
          status: "running",
          progress_pct: 45,
          progress_msg: "Analyzing keyframes",
          params_json: "{}",
          needs_hf_token: 0,
          needs_shamela_creds: 0,
          resume_from_checkpoint: 0,
          drive_input: null,
          drive_output_folder: "Colab-Hub/outputs/x",
          drive_output_folder_id: null,
          drive_output_url: null,
          summary_file_id: null,
          preview_chart_file_id: null,
          result_files_json: null,
          error_msg: null,
          job_secret_hash: null,
          max_runtime_sec: 5400,
          telegram_message_id: null,
          last_tg_edit_at: null,
          tg_notify_pending: 0,
          tg_notify_attempts: 0,
          next_tg_notify_at: null,
          tg_photo_pending: 0,
          tg_photo_attempts: 0,
          next_tg_photo_at: null,
          created_at: now - 60_000,
          started_at: now - 55_000,
          last_heartbeat_at: now,
          finished_at: null,
        },
        now
      );
      expect(runningCard.text).toContain("VRAM 15.0/22.5 GB");
      expect(runningCard.text).toContain("RAM 18.4/53.0 GB");
      expect(runningCard.text).toContain("/tmp 82.1 GB");

      const queuedCard = tg.renderJobCard(
        {
          id: "job_q_tg",
          pipeline_id: null,
          stage_index: 0,
          depends_on_job_id: "job_parent_abc",
          name: "Chained Merge",
          recipe: "merge_corpora",
          gpu_profile: "cpu",
          pool: "cpu",
          request_id: "req_2",
          provision_attempts: 0,
          provision_started_at: null,
          next_provision_at: null,
          runtime_name: null,
          runtime_cleanup_state: "none",
          cleanup_attempts: 0,
          next_cleanup_at: null,
          status: "queued",
          progress_pct: null,
          progress_msg: "Menunggu job parent",
          params_json: "{}",
          needs_hf_token: 0,
          needs_shamela_creds: 0,
          resume_from_checkpoint: 0,
          drive_input: null,
          drive_output_folder: "Colab-Hub/outputs/y",
          drive_output_folder_id: null,
          drive_output_url: null,
          summary_file_id: null,
          preview_chart_file_id: null,
          result_files_json: null,
          error_msg: null,
          job_secret_hash: null,
          max_runtime_sec: 5400,
          telegram_message_id: null,
          last_tg_edit_at: null,
          tg_notify_pending: 0,
          tg_notify_attempts: 0,
          next_tg_notify_at: null,
          tg_photo_pending: 0,
          tg_photo_attempts: 0,
          next_tg_photo_at: null,
          created_at: now,
          started_at: null,
          last_heartbeat_at: null,
          finished_at: null,
        },
        now
      );
      expect(queuedCard.text).toContain("Menunggu: <code>job_parent_abc</code>");
    });
  });
});
