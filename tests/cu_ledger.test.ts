import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { enqueueSubmission } from "../src/do/state";
import {
  CU_RATE_PER_HOUR,
  estimateJobCu,
  getCuBaseline,
  getCuUsageSummary,
  setCuBaseline,
} from "../src/do/cu_ledger";

const BASE_NOW = 1_700_000_000_000;

describe("CU Ledger & Calibration", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("estimates CU per GPU profile for completed, running, and never-started jobs", () => {
    expect(CU_RATE_PER_HOUR.cpu).toBe(0.08);
    expect(CU_RATE_PER_HOUR.t4).toBe(1.96);
    expect(CU_RATE_PER_HOUR.a100).toBe(13.08);

    expect(
      estimateJobCu({ gpu_profile: "t4", started_at: null, finished_at: null, status: "queued" }, BASE_NOW)
    ).toBe(0);

    // 30 minutes on T4 = 0.5 * 1.96 = 0.98 CU
    expect(
      estimateJobCu(
        {
          gpu_profile: "t4",
          started_at: BASE_NOW,
          finished_at: BASE_NOW + 1_800_000,
          status: "completed",
        },
        BASE_NOW + 3_600_000
      )
    ).toBe(0.98);

    // Running 1 hour on A100 = 13.08 CU
    expect(
      estimateJobCu(
        { gpu_profile: "a100", started_at: BASE_NOW, finished_at: null, status: "running" },
        BASE_NOW + 3_600_000
      )
    ).toBe(13.08);
  });

  it("calibrates baseline CU, tracks overlap windows, 7d/30d rollups, and caps recent ledger to 10", () => {
    expect(getCuBaseline(store.sql)).toBeNull();
    const saved = setCuBaseline(store.sql, 100.256, BASE_NOW + 10_000_000);
    expect(saved.balance_cu).toBe(100.26);
    expect(getCuBaseline(store.sql)).toEqual(saved);

    const calibrationMs = BASE_NOW + 10_000_000;

    // Job before 30d window (35 days ago -> included in all-time, excluded from 7d/30d and baseline)
    const jOld = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Old Job", recipe: "data_crunch", gpu_profile: "cpu", params: {} },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'completed', started_at = ?, finished_at = ? WHERE id = ?`,
      calibrationMs - 40 * 86_400_000,
      calibrationMs - 40 * 86_400_000 + 3_600_000,
      jOld.id
    );

    // Job spanning calibration boundary on L4 (30m before calibration + 30m after calibration -> ~2.41 CU after)
    const jSpan = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Spanning L4", recipe: "media_restore_upscale", gpu_profile: "l4", params: {} },
      BASE_NOW + 10
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'completed', started_at = ?, finished_at = ? WHERE id = ?`,
      calibrationMs - 1_800_000,
      calibrationMs + 1_800_000,
      jSpan.id
    );

    // Job fully after calibration on T4 (1 hour = 1.96 CU)
    const jAfter = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "After T4", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW + 20
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'completed', started_at = ?, finished_at = ? WHERE id = ?`,
      calibrationMs + 3_600_000,
      calibrationMs + 7_200_000,
      jAfter.id
    );

    const summary = getCuUsageSummary(store.sql, calibrationMs + 10_000_000);
    // Spanning (0.5h * 4.82 = 2.41) + After (1h * 1.96 = 1.96) = 4.37 CU since baseline
    expect(summary.used_since_baseline_cu).toBe(4.37);
    expect(summary.estimated_remaining_cu).toBe(95.89);
    expect(summary.used_7d_cu).toBe(6.78); // 4.82 (1h L4) + 1.96 (1h T4)
    expect(summary.used_30d_cu).toBe(6.78);
    expect(summary.total_all_time_cu).toBe(6.86); // + 0.08 (1h CPU)
    expect(summary.recent_entries[0]!.id).toBe(jAfter.id);

    // Add 10 more jobs -> recent_entries still capped at 10
    for (let i = 0; i < 10; i++) {
      const extra = enqueueSubmission(
        store.sql,
        store.tx,
        { name: `Extra ${i}`, recipe: "data_crunch", gpu_profile: "cpu", params: {} },
        BASE_NOW + 100 + i
      ).jobs[0]!;
      store.sql.exec(
        `UPDATE jobs SET status = 'completed', started_at = ?, finished_at = ? WHERE id = ?`,
        calibrationMs + 8_000_000 + i * 1000,
        calibrationMs + 8_060_000 + i * 1000,
        extra.id
      );
    }
    const capped = getCuUsageSummary(store.sql, calibrationMs + 10_000_000);
    expect(capped.recent_entries).toHaveLength(10);

    // Floor remaining at 0 even if usage exceeds calibrated balance
    setCuBaseline(store.sql, 1.0, calibrationMs);
    const overdrawn = getCuUsageSummary(store.sql, calibrationMs + 10_000_000);
    expect(overdrawn.estimated_remaining_cu).toBe(0);
  });
});
