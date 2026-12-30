import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema, appendJobLog, pruneStorage } from "../src/do/schema";
import {
  computeNextAlarmAt,
  getPoolOccupancy,
  pickNextEligibleJob,
} from "../src/do/scheduler";
import {
  enqueueSubmission,
  cancelJobState,
  stopAllJobsState,
  resumeJobState,
  applyColabWebhook,
  createTgAction,
  consumeOneTimeAction,
} from "../src/do/state";
import type { JobRow } from "../src/types";

const CAPS = { gpu: 1, cpu: 2 };
const BASE_NOW = 1_700_000_000_000;

function seedValidOAuth(s: MockDoSqlite, issuedAt = BASE_NOW, warnedAt: number | null = null) {
  s.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_1', 'rt_1', ?, ?, 'valid', ?, NULL, 'colaboratory drive', ?)`,
    BASE_NOW + 3_600_000,
    issuedAt,
    warnedAt,
    BASE_NOW
  );
}

describe("DO SQLite schema, state machine, and deterministic scheduler", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("creates all 10 tables and prunes job_logs to 100 latest entries", () => {
    const tables = store.sql
      .exec<{ name: string }>(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
      )
      .toArray()
      .map((r) => r.name);
    expect(tables).toEqual([
      "active_runtimes",
      "drive_folders",
      "job_logs",
      "jobs",
      "oauth_tokens",
      "pipelines",
      "runtime_sessions",
      "runtime_specs_cache",
      "tg_actions",
      "tg_state",
    ]);

    for (let i = 0; i < 120; i++) {
      appendJobLog(store.sql, "job_x", "info", `line ${i}`, BASE_NOW + i);
    }
    const count = store.sql
      .exec<{ c: number }>("SELECT COUNT(*) as c FROM job_logs WHERE job_id = ?", "job_x")
      .one().c;
    expect(count).toBe(100);
  });

  it("cold-start Day-0 empty oauth_tokens submits as awaiting_auth without crashing", () => {
    const res = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "OCR Book",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
        params: { engine: "surya" },
      },
      BASE_NOW
    );
    expect(res.jobs[0]!.status).toBe("awaiting_auth");
    expect(res.jobs[0]!.job_secret_hash).toBeNull();
    expect(res.jobs[0]!.tg_notify_pending).toBe(1);
    expect(res.auth_warning).toBe(true);

    // Alarm schedules TG notification (+250ms), NOT a provision wake
    expect(pickNextEligibleJob(store.sql, BASE_NOW + 500, CAPS)).toBeNull();
    expect(computeNextAlarmAt(store.sql, BASE_NOW, CAPS)).toBe(BASE_NOW + 250);
  });

  it("counts pending_delete in pool occupancy to prevent double-GPU provisioning", () => {
    seedValidOAuth(store);
    const j1 = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Job 1", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    const j2 = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Job 2", recipe: "ocr_pdf_to_drive", gpu_profile: "l4", params: {} },
      BASE_NOW + 10
    ).jobs[0]!;

    // Job 1 was running, now cancelled with pending_delete
    store.sql.exec(
      `UPDATE jobs SET status = 'cancelled', runtime_name = 'runtimes/r1', runtime_cleanup_state = 'pending_delete', next_cleanup_at = ? WHERE id = ?`,
      BASE_NOW + 30_000,
      j1.id
    );

    expect(getPoolOccupancy(store.sql).gpu).toBe(1);
    expect(pickNextEligibleJob(store.sql, BASE_NOW + 500, CAPS)).toBeNull();

    // Once runtime is deleted, Job 2 becomes eligible
    store.sql.exec(
      `UPDATE jobs SET runtime_cleanup_state = 'deleted' WHERE id = ?`,
      j1.id
    );
    expect(getPoolOccupancy(store.sql).gpu).toBe(0);
    expect(pickNextEligibleJob(store.sql, BASE_NOW + 500, CAPS)?.id).toBe(j2.id);
  });

  it("enforces pipeline failure cascade and partial resume guards", () => {
    seedValidOAuth(store);
    const res = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Download then OCR",
        stages: [
          { name: "Fetch", recipe: "download_to_drive", gpu_profile: "cpu", params: { urls: ["https://x"] } },
          { name: "OCR", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
        ],
      },
      BASE_NOW
    );
    expect(res.pipeline_id).toBeTruthy();
    const [s0, s1] = res.jobs;
    expect(s1!.depends_on_job_id).toBe(s0!.id);
    expect(s1!.drive_input).toBe("$PREV_OUTPUT");

    // Stage 0 starts and fails -> Stage 1 becomes blocked_by_failure
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/c0', runtime_cleanup_state = 'active', drive_output_folder_id = 'fld_s0' WHERE id = ?`,
      s0!.id
    );
    applyColabWebhook(
      store.sql,
      store.tx,
      s0!.id,
      { event: "failed", error: "network fail" },
      BASE_NOW + 5000
    );

    const s1AfterFail = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1!.id).one();
    expect(s1AfterFail.status).toBe("blocked_by_failure");

    // Resume Stage 1 while Stage 0 failed -> rejected
    const badResume1 = resumeJobState(store.sql, store.tx, s1!.id, BASE_NOW + 6000);
    expect(badResume1.ok).toBe(false);
    expect(badResume1.code).toBe("parent_not_completed");

    // Resume Stage 0 while runtime still pending_delete -> rejected
    const badResume0 = resumeJobState(store.sql, store.tx, s0!.id, BASE_NOW + 6000);
    expect(badResume0.ok).toBe(false);
    expect(badResume0.code).toBe("cleanup_in_progress");

    // Mark Stage 0 runtime deleted -> resume succeeds, preserves drive_output_folder_id, unblocks Stage 1
    store.sql.exec(`UPDATE jobs SET runtime_cleanup_state = 'deleted' WHERE id = ?`, s0!.id);
    const oldReqId = s0!.request_id;
    const okResume0 = resumeJobState(store.sql, store.tx, s0!.id, BASE_NOW + 7000);
    expect(okResume0.ok).toBe(true);

    const s0Resumed = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s0!.id).one();
    const s1Unblocked = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1!.id).one();
    expect(s0Resumed.status).toBe("queued");
    expect(s0Resumed.resume_from_checkpoint).toBe(1);
    expect(s0Resumed.request_id).not.toBe(oldReqId);
    expect(s0Resumed.job_secret_hash).toBeNull();
    expect(s0Resumed.drive_output_folder_id).toBe("fld_s0");
    expect(s1Unblocked.status).toBe("queued");
  });

  it("handles running vs in-flight starting cancel rules and idempotent concurrent cancels", () => {
    seedValidOAuth(store);
    const runningJob = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Run", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/r2', runtime_cleanup_state = 'active', job_secret_hash = 'hash1' WHERE id = ?`,
      runningJob.id
    );

    const c1 = cancelJobState(store.sql, store.tx, runningJob.id, BASE_NOW + 1000);
    expect(c1.ok).toBe(true);
    const rAfter = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", runningJob.id).one();
    expect(rAfter.status).toBe("cancelled");
    expect(rAfter.job_secret_hash).toBeNull();
    expect(rAfter.runtime_cleanup_state).toBe("pending_delete");
    expect(rAfter.next_cleanup_at).toBe(BASE_NOW + 1000);

    // Second concurrent cancel is idempotent
    const c2 = cancelJobState(store.sql, store.tx, runningJob.id, BASE_NOW + 1005);
    expect(c2.ok).toBe(true);
    expect(c2.already_terminal).toBe(true);

    // In-flight starting with runtime_name = NULL -> transitions to cancelling (alarm at provision_started_at + 90s)
    const startingJob = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Start", recipe: "download_to_drive", gpu_profile: "cpu", params: { urls: ["https://x"] } },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'starting', provision_started_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      BASE_NOW + 2000,
      startingJob.id
    );
    cancelJobState(store.sql, store.tx, startingJob.id, BASE_NOW + 3000);
    const sAfter = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", startingJob.id).one();
    expect(sAfter.status).toBe("cancelling");
    expect(sAfter.job_secret_hash).toBeNull();
  });

  it("stopAllJobsState cancels awaiting_auth and blocks never-started downstream stages", () => {
    const p = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Pipe",
        stages: [
          { name: "S0", recipe: "download_to_drive", gpu_profile: "cpu", params: { urls: ["https://x"] } },
          { name: "S1", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
        ],
      },
      BASE_NOW
    );
    expect(p.jobs[0]!.status).toBe("awaiting_auth");
    expect(p.jobs[1]!.status).toBe("queued");

    const stopRes = stopAllJobsState(store.sql, store.tx, BASE_NOW + 500);
    expect(stopRes.cancelled_count).toBe(1);
    const s0 = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", p.jobs[0]!.id).one();
    const s1 = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", p.jobs[1]!.id).one();
    expect(s0.status).toBe("cancelled");
    expect(s1.status).toBe("blocked_by_failure");
  });

  it("pure-SQLite terminal webhook sets 2s cleanup grace, photo pending, and rejects late webhooks", () => {
    seedValidOAuth(store);
    const j = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "OCR", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/r9', runtime_cleanup_state = 'active', job_secret_hash = 'abc' WHERE id = ?`,
      j.id
    );

    const w = applyColabWebhook(
      store.sql,
      store.tx,
      j.id,
      {
        event: "completed",
        summary_file_id: "sum_1",
        preview_chart_file_id: "png_1",
        result_files: [{ name: "SUMMARY_FOR_GEMINI.md", size_bytes: 512, drive_id: "sum_1", url: "https://drive/sum_1" }],
      },
      BASE_NOW + 10_000
    );
    expect(w.accepted).toBe(true);
    const row = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", j.id).one();
    expect(row.status).toBe("completed");
    expect(row.job_secret_hash).toBeNull();
    expect(row.runtime_cleanup_state).toBe("pending_delete");
    expect(row.next_cleanup_at).toBe(BASE_NOW + 12_000);
    expect(row.tg_notify_pending).toBe(1);
    expect(row.tg_photo_pending).toBe(1);

    // Late webhook rejected
    const late = applyColabWebhook(
      store.sql,
      store.tx,
      j.id,
      { event: "progress", progress_pct: 99 },
      BASE_NOW + 11_000
    );
    expect(late.accepted).toBe(false);
  });

  it("recomputeNextAlarm covers all 7 obligations, pauses pending_delete on expired auth, and schedules idle Day-6 reminder", () => {
    seedValidOAuth(store, BASE_NOW, null);
    // Idle with valid OAuth -> schedules Day-6 reminder
    expect(computeNextAlarmAt(store.sql, BASE_NOW, CAPS)).toBe(BASE_NOW + 6 * 86_400_000);
    // Disabled via OAUTH_DAY6_REMINDER_ENABLED="false" (Production OAuth app) -> 0 idle alarms
    expect(
      computeNextAlarmAt(store.sql, BASE_NOW, CAPS, { OAUTH_DAY6_REMINDER_ENABLED: "false" })
    ).toBeNull();

    // Once warned and idle -> returns null (0 idle invocations)
    store.sql.exec(`UPDATE oauth_tokens SET reauth_warned_at = ?`, BASE_NOW + 6 * 86_400_000);
    expect(computeNextAlarmAt(store.sql, BASE_NOW + 6 * 86_400_000, CAPS)).toBeNull();

    // Job in starting with runtime_name NOT NULL is still monitored at provision_started_at + 90s
    const j = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "CrashMidBoot", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'starting', runtime_name = 'runtimes/r_boot', provision_started_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      BASE_NOW + 1000,
      j.id
    );
    expect(computeNextAlarmAt(store.sql, BASE_NOW + 2000, CAPS)).toBe(BASE_NOW + 91_000);

    // Expired OAuth pauses pending_delete so alarm does NOT spin
    store.sql.exec(
      `UPDATE jobs SET status = 'cancelled', runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?, tg_notify_pending = 0 WHERE id = ?`,
      BASE_NOW + 2000,
      j.id
    );
    store.sql.exec(`UPDATE oauth_tokens SET auth_state = 'expired'`);
    expect(computeNextAlarmAt(store.sql, BASE_NOW + 3000, CAPS)).toBeNull();
  });

  it("atomically consumes one_time tg_actions so double-tap fails on second attempt", () => {
    const tok = createTgAction(store.sql, {
      action_type: "quick_run_confirm",
      payload: { file_id: "f1", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" },
      one_time: true,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });

    const first = consumeOneTimeAction(store.sql, store.tx, tok, "quick_run_confirm", BASE_NOW + 1000);
    const second = consumeOneTimeAction(store.sql, store.tx, tok, "quick_run_confirm", BASE_NOW + 1001);
    expect(first).not.toBeNull();
    expect(second).toBeNull();

    // Opportunistic prune removes expired actions
    createTgAction(store.sql, {
      action_type: "menu_nav",
      payload: { view: "main" },
      one_time: false,
      ttl_ms: 100,
      nowMs: BASE_NOW,
    });
    pruneStorage(store.sql, BASE_NOW + 5000);
    const remaining = store.sql.exec<{ c: number }>("SELECT COUNT(*) as c FROM tg_actions").one().c;
    expect(remaining).toBe(0);
  });

  it("preserves Python traceback tails via head+tail truncation and uses full 8-char job_id in Drive folder names", () => {
    seedValidOAuth(store);
    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Tail Test", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    const shortId = sub.id.replace(/^job_/, "");
    expect(shortId).toHaveLength(8);
    expect(sub.drive_output_folder.endsWith(`_${shortId}`)).toBe(true);

    // Long CalledProcessError-style message (> 4500 chars) preserves tail in appendJobLog & applyColabWebhook
    const hugeCmd = "python -c '" + "A".repeat(5000) + "'";
    const tailNeedle = "AttributeError: 'SuryaDecoderConfig' object has no attribute 'pad_token_id'";
    const fullErr = `${hugeCmd}\nTraceback (most recent call last):\n${tailNeedle}`;

    appendJobLog(store.sql, sub.id, "error", fullErr, BASE_NOW + 100);
    const logged = store.sql
      .exec<{ message: string }>(`SELECT message FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 1`, sub.id)
      .one().message;
    expect(logged.length).toBeLessThanOrEqual(4000);
    expect(logged).toContain(tailNeedle);

    store.sql.exec(
      `UPDATE jobs SET status = 'running', runtime_name = 'runtimes/r_tail', runtime_cleanup_state = 'active' WHERE id = ?`,
      sub.id
    );
    applyColabWebhook(store.sql, store.tx, sub.id, { event: "failed", error: fullErr }, BASE_NOW + 200);
    const failedRow = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, sub.id).one();
    expect(failedRow.error_msg).toContain(tailNeedle);
    expect(failedRow.progress_msg).toContain("pad_token_id");
  });
});
