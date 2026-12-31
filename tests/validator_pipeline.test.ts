import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { computeNextAlarmAt, pickNextEligibleJob } from "../src/do/scheduler";
import { applyColabWebhook, enqueueSubmission, resumeJobState } from "../src/do/state";
import {
  cascadeBlockedByFailure,
  getPipelineStages,
  resolveStageDriveInput,
  unblockDownstreamStages,
} from "../src/do/pipeline";
import {
  computeStageNeedsHfToken,
  MAX_CUSTOM_CODE_BYTES,
  MAX_PARAMS_JSON_BYTES,
  validateAndNormalizeSubmission,
} from "../src/recipes/validator";
import { OrchestratorCore } from "../src/do/orchestrator";
import type { Env, JobLogRow, JobRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;
const CAPS = { gpu: 1, cpu: 2 };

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

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "admin_sec",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_tok",
    TELEGRAM_CHAT_ID: "12345",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh",
    HF_TOKEN: "hf_tok",
    SHAMELA_MCP_URL: "https://mcp.shamela.ws/mcp",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

describe("Recipe Validator & Pipeline Module", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("validates recipes, sizes, HF_TOKEN, GPU profiles, and high-cost confirmation", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    const unknown = validateAndNormalizeSubmission({ recipe: "does_not_exist" }, opts);
    expect(unknown.ok).toBe(false);
    expect(unknown.ok === false && unknown.isError).toBe(true);

    const tooMany = validateAndNormalizeSubmission(
      { stages: Array.from({ length: 6 }, () => ({ recipe: "data_crunch" })) },
      opts
    );
    expect(tooMany.ok).toBe(false);
    expect(tooMany.ok === false && tooMany.isError).toBe(true);

    const badGpu = validateAndNormalizeSubmission(
      { recipe: "data_crunch", gpu_profile: "h100" },
      opts
    );
    expect(badGpu.ok).toBe(false);

    const emptyCustom = validateAndNormalizeSubmission(
      { recipe: "custom_script", custom_code: "   " },
      opts
    );
    expect(emptyCustom.ok).toBe(false);

    const bigCustom = validateAndNormalizeSubmission(
      { recipe: "custom_script", custom_code: "x".repeat(MAX_CUSTOM_CODE_BYTES + 1) },
      opts
    );
    expect(bigCustom.ok).toBe(false);

    const bigParams = validateAndNormalizeSubmission(
      { recipe: "data_crunch", params: { blob: "a".repeat(MAX_PARAMS_JSON_BYTES + 10) } },
      opts
    );
    expect(bigParams.ok).toBe(false);

    const missingHf = validateAndNormalizeSubmission(
      { recipe: "audio_lecture_pipeline", params: { enable_diarization: true } },
      opts
    );
    expect(missingHf.ok).toBe(false);
    expect(computeStageNeedsHfToken({ recipe: "audio_lecture_pipeline", params: {} })).toBe(true);
    expect(computeStageNeedsHfToken({ recipe: "audio_lecture_pipeline", params: { enable_diarization: true } })).toBe(true);
    expect(computeStageNeedsHfToken({ recipe: "audio_lecture_pipeline", params: { enable_diarization: false } })).toBe(false);

    const highCostPrompt = validateAndNormalizeSubmission(
      { recipe: "finetune_model", gpu_profile: "a100", max_runtime_minutes: 180 },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
    );
    expect(highCostPrompt.ok).toBe(false);
    expect(highCostPrompt.ok === false && highCostPrompt.isError).toBe(false);

    const confirmed = validateAndNormalizeSubmission(
      {
        name: "Fine Tune",
        recipe: "finetune_model",
        gpu_profile: "a100",
        max_runtime_minutes: 180,
        confirm_high_cost: true,
      },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
    );
    expect(confirmed.ok).toBe(true);
    if (confirmed.ok) {
      expect(confirmed.stages[0]!.gpu_profile).toBe("a100");
      expect(confirmed.stages[0]!.max_runtime_minutes).toBe(180);
    }
  });

  it("blocks cross-pool Stage 1 until Stage 0 completes AND finishes runtime teardown (regression for job_vsCv5RN8 -> job_uxIqFd5p)", () => {
    seedValidOAuth(store);
    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Shamela then Morphology",
        stages: [
          {
            name: "Extract Shamela",
            recipe: "shamela_bulk_export",
            gpu_profile: "cpu",
            params: { source: "shamela_mcp", book_ids: ["23018"] },
          },
          {
            name: "Morphology T4",
            recipe: "lab_morphology_semantics",
            gpu_profile: "t4",
            params: {},
          },
        ],
      },
      BASE_NOW
    );

    const [stage0, stage1] = sub.jobs;
    expect(stage0!.pool).toBe("cpu");
    expect(stage1!.pool).toBe("gpu");

    // Stage 0 completes on Colab -> runtime enters 2s pending_delete grace
    store.sql.exec(
      `UPDATE jobs
       SET status = 'running', runtime_name = 'runtimes/r-cpu-0', runtime_cleanup_state = 'active',
           drive_output_folder_id = 'fld_out_0'
       WHERE id = ?`,
      stage0!.id
    );
    applyColabWebhook(
      store.sql,
      store.tx,
      stage0!.id,
      { event: "completed", summary_file_id: "sum_0" },
      BASE_NOW + 10_000
    );

    // Isolate teardown scheduling check (TG card delivery already triggered)
    store.sql.exec(`UPDATE jobs SET tg_notify_pending = 0`);

    // During teardown window, even though GPU pool occupancy is 0, Stage 1 MUST WAIT!
    expect(pickNextEligibleJob(store.sql, BASE_NOW + 11_000, CAPS)).toBeNull();
    // Alarm is scheduled for Stage 0's pending_delete cleanup at +12_000, not immediate GPU provision
    expect(computeNextAlarmAt(store.sql, BASE_NOW + 10_500, CAPS)).toBe(BASE_NOW + 12_000);

    // Once delete_runtime marks Stage 0 'deleted', Stage 1 immediately becomes eligible
    store.sql.exec(
      `UPDATE jobs SET runtime_cleanup_state = 'deleted' WHERE id = ?`,
      stage0!.id
    );
    const eligible = pickNextEligibleJob(store.sql, BASE_NOW + 13_000, CAPS);
    expect(eligible?.id).toBe(stage1!.id);

    // resolveStageDriveInput expands $PREV_OUTPUT to parent's Drive output folder ID
    const resolved = resolveStageDriveInput(store.sql, eligible!);
    expect(resolved).toBe("fld_out_0");
    expect(getPipelineStages(store.sql, sub.pipeline_id!).map((r) => r.id)).toEqual([
      stage0!.id,
      stage1!.id,
    ]);
  });

  it("supports cascadeBlockedByFailure and unblockDownstreamStages helpers", () => {
    seedValidOAuth(store);
    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      {
        name: "Relay",
        stages: [
          { name: "S0", recipe: "data_crunch", gpu_profile: "cpu", params: {} },
          { name: "S1", recipe: "publish_document", gpu_profile: "cpu", params: {} },
        ],
      },
      BASE_NOW
    );
    const [s0, s1] = sub.jobs;
    expect(cascadeBlockedByFailure(store.sql, sub.pipeline_id, 0)).toBe(1);
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1!.id).one().status).toBe(
      "blocked_by_failure"
    );
    expect(unblockDownstreamStages(store.sql, sub.pipeline_id, 0)).toBe(1);
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", s1!.id).one().status).toBe("queued");
    expect(s0!.stage_index).toBe(0);
  });

  it("persists createRuntime retry & failure reasons into job_logs across resume", async () => {
    seedValidOAuth(store);
    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "LogTest", recipe: "lab_morphology_semantics", gpu_profile: "t4", params: {} },
      BASE_NOW
    );
    const job = sub.jobs[0]!;

    let currentNow = BASE_NOW + 1000;
    const core = new OrchestratorCore(
      makeEnv(),
      store.sql,
      store.tx,
      { setAlarm: () => {}, deleteAlarm: () => {} },
      "https://hub.example.workers.dev",
      async (input) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        if (url.includes("googleapis.com/drive/v3/files")) {
          // ensureDriveFolders or create folder
          if (url.includes("q=")) {
            return Response.json({ files: [{ id: "fld_any", webViewLink: "https://drive/fld_any" }] });
          }
          return Response.json({ id: "fld_out", webViewLink: "https://drive/fld_out" });
        }
        if (url.includes("colaboratory.googleapis.com/mcp")) {
          return new Response(
            JSON.stringify({
              jsonrpc: "2.0",
              id: "1",
              error: { code: -32000, message: "RESOURCE_EXHAUSTED: T4 quota temporarily busy" },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return Response.json({ ok: true });
      },
      () => currentNow
    );

    await core.runAlarmTick();
    const afterAttempt1 = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", job.id).one();
    expect(afterAttempt1.status).toBe("queued");

    const logs = store.sql
      .exec<JobLogRow>("SELECT * FROM job_logs WHERE job_id = ? ORDER BY ts ASC", job.id)
      .toArray();
    expect(logs.some((l) => l.level === "warn" && l.message.includes("RESOURCE_EXHAUSTED"))).toBe(true);

    // Exhaust retries (provision_attempts=2 -> attempt 3 fails permanently) and then resume
    store.sql.exec(
      `UPDATE jobs SET provision_attempts = 2, next_provision_at = ? WHERE id = ?`,
      BASE_NOW + 20_000,
      job.id
    );
    currentNow = BASE_NOW + 25_000;
    await core.runAlarmTick();
    const failedJob = store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", job.id).one();
    expect(failedJob.status).toBe("failed");

    const res = resumeJobState(store.sql, store.tx, job.id, BASE_NOW + 30_000);
    expect(res.ok).toBe(true);
    const allLogs = store.sql
      .exec<JobLogRow>("SELECT * FROM job_logs WHERE job_id = ? ORDER BY ts ASC", job.id)
      .toArray();
    expect(allLogs.some((l) => l.level === "error" && l.message.includes("Provision gagal permanen"))).toBe(true);
  });

  it("validates video_multimodal_intel schema, HF_TOKEN diarize rule, CPU guard, and download_to_drive enhancements", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    // Rejects invalid visual_mode
    const badMode = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", params: { visual_mode: "invalid_mode" } },
      opts
    );
    expect(badMode.ok).toBe(false);

    // Sprint 2 'omni' requires L4/A100 (rejects T4, T4-HM, and CPU profiles; allows L4-HM & A100-HM)
    const t4Omni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "t4", params: { visual_mode: "omni" } },
      opts
    );
    expect(t4Omni.ok).toBe(false);
    if (!t4Omni.ok && t4Omni.isError) {
      expect(t4Omni.error).toContain("hybrid");
      expect(t4Omni.error).toContain("L4");
    }
    const t4HmOmni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "t4_highmem", params: { visual_mode: "omni" } },
      opts
    );
    expect(t4HmOmni.ok).toBe(false);
    const cpuOmni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "cpu", params: { visual_mode: "omni" } },
      opts
    );
    expect(cpuOmni.ok).toBe(false);
    const l4Omni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "l4", params: { visual_mode: "omni" } },
      opts
    );
    expect(l4Omni.ok).toBe(true);
    const l4HmOmni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "l4_highmem", params: { visual_mode: "omni" } },
      opts
    );
    expect(l4HmOmni.ok).toBe(true);
    const g4Omni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "g4", params: { visual_mode: "omni" } },
      opts
    );
    expect(g4Omni.ok).toBe(false);
    if (!g4Omni.ok && !g4Omni.isError) {
      expect(g4Omni.requiresConfirmation).toBe(true);
    }
    const a100HmOmni = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "a100_highmem", params: { visual_mode: "omni" } },
      opts
    );
    expect(a100HmOmni.ok).toBe(false);
    if (!a100HmOmni.ok && !a100HmOmni.isError) {
      expect(a100HmOmni.requiresConfirmation).toBe(true);
    }

    // Rejects invalid sampling_strategy
    const badSamp = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", params: { sampling_strategy: "random_walk" } },
      opts
    );
    expect(badSamp.ok).toBe(false);

    // Rejects out-of-range or non-integer max_keyframes
    expect(
      validateAndNormalizeSubmission(
        { recipe: "video_multimodal_intel", params: { max_keyframes: 0 } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "video_multimodal_intel", params: { max_keyframes: 301 } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "video_multimodal_intel", params: { max_keyframes: 12.5 } },
        opts
      ).ok
    ).toBe(false);

    // Rejects diarize=true when HF_TOKEN missing
    expect(
      computeStageNeedsHfToken({ recipe: "video_multimodal_intel", params: { diarize: true } })
    ).toBe(true);
    const missingHf = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", params: { diarize: true } },
      opts
    );
    expect(missingHf.ok).toBe(false);

    // Rejects explicit CPU profile for scene_vlm / hybrid (default) with actionable suggestion
    const cpuHybrid = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "cpu", params: { visual_mode: "hybrid" } },
      opts
    );
    expect(cpuHybrid.ok).toBe(false);
    if (!cpuHybrid.ok && cpuHybrid.isError) {
      expect(cpuHybrid.error).toContain("audio_lecture_pipeline");
      expect(cpuHybrid.error).toContain("slides_ocr");
    }

    const cpuVlm = validateAndNormalizeSubmission(
      { recipe: "video_multimodal_intel", gpu_profile: "cpu_highram", params: { visual_mode: "scene_vlm" } },
      opts
    );
    expect(cpuVlm.ok).toBe(false);

    // Accepts valid video_multimodal_intel submission (defaults to l4)
    const validVideo = validateAndNormalizeSubmission(
      {
        name: "Kajian Nahwu Visual",
        recipe: "video_multimodal_intel",
        params: {
          language: "ar",
          visual_mode: "hybrid",
          sampling_strategy: "smart_hybrid",
          max_keyframes: 90,
          tashkeel: true,
          analysis_focus: "tabel nahwu dan sharf",
        },
      },
      opts
    );
    expect(validVideo.ok).toBe(true);
    if (validVideo.ok) {
      expect(validVideo.stages[0]!.gpu_profile).toBe("l4");
    }

    // Validates download_to_drive optional params while keeping backward compatibility
    const validDl = validateAndNormalizeSubmission(
      {
        recipe: "download_to_drive",
        params: {
          urls: ["https://youtu.be/abc"],
          mode: "video",
          max_height: 720,
          prefer_h264: true,
          extract_metadata: true,
        },
      },
      opts
    );
    expect(validDl.ok).toBe(true);

    const badDlHeight = validateAndNormalizeSubmission(
      { recipe: "download_to_drive", params: { urls: ["https://youtu.be/abc"], max_height: 50 } },
      opts
    );
    expect(badDlHeight.ok).toBe(false);
  });

  it("supports 2-stage pipeline relay download_to_drive (CPU) -> video_multimodal_intel (L4) via $PREV_OUTPUT", () => {
    seedValidOAuth(store);
    const validated = validateAndNormalizeSubmission(
      {
        name: "YouTube Multimodal Pipeline",
        stages: [
          {
            name: "Download 720p H264",
            recipe: "download_to_drive",
            gpu_profile: "cpu",
            params: {
              urls: ["https://youtu.be/example"],
              mode: "video",
              max_height: 720,
              prefer_h264: true,
              extract_metadata: true,
            },
          },
          {
            name: "Multimodal Intel",
            recipe: "video_multimodal_intel",
            gpu_profile: "l4",
            params: {
              language: "ar",
              visual_mode: "hybrid",
              sampling_strategy: "smart_hybrid",
              max_keyframes: 60,
            },
          },
        ],
      },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: true }
    );
    expect(validated.ok).toBe(true);
    if (!validated.ok) return;

    const sub = enqueueSubmission(
      store.sql,
      store.tx,
      { name: validated.jobName, stages: validated.stages },
      BASE_NOW
    );
    const [stage0, stage1] = sub.jobs;
    expect(stage0!.recipe).toBe("download_to_drive");
    expect(stage0!.pool).toBe("cpu");
    expect(stage1!.recipe).toBe("video_multimodal_intel");
    expect(stage1!.pool).toBe("gpu");
    expect(stage1!.drive_input).toBe("$PREV_OUTPUT");

    store.sql.exec(
      `UPDATE jobs SET status = 'completed', runtime_cleanup_state = 'deleted', drive_output_folder_id = 'fld_dl_out' WHERE id = ?`,
      stage0!.id
    );
    const eligible = pickNextEligibleJob(store.sql, BASE_NOW + 5000, CAPS);
    expect(eligible?.id).toBe(stage1!.id);
    expect(resolveStageDriveInput(store.sql, eligible!)).toBe("fld_dl_out");
  });

  it("validates obsidian_vault_builder new and update modes and parameter bounds", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    const missingName = validateAndNormalizeSubmission(
      { name: "Build Vault", recipe: "obsidian_vault_builder", recipe_params: { mode: "new" } },
      opts
    );
    expect(missingName.ok).toBe(false);

    const missingExisting = validateAndNormalizeSubmission(
      { name: "Update Vault", recipe: "obsidian_vault_builder", recipe_params: { mode: "update" } },
      opts
    );
    expect(missingExisting.ok).toBe(false);

    const badTopK = validateAndNormalizeSubmission(
      {
        name: "Bad TopK",
        recipe: "obsidian_vault_builder",
        recipe_params: { vault_name: "Kitab", mode: "new", top_k_links: 99 },
      },
      opts
    );
    expect(badTopK.ok).toBe(false);

    const badSim = validateAndNormalizeSubmission(
      {
        name: "Bad Sim",
        recipe: "obsidian_vault_builder",
        recipe_params: { vault_name: "Kitab", mode: "new", min_similarity: 1.5 },
      },
      opts
    );
    expect(badSim.ok).toBe(false);

    const validNew = validateAndNormalizeSubmission(
      {
        name: "Build Vault",
        recipe: "obsidian_vault_builder",
        drive_input: "outputs/ocr_run",
        recipe_params: {
          vault_name: "Kitab_Fiqh",
          mode: "new",
          additional_drive_inputs: ["outputs/shamela_run"],
          top_k_links: 5,
          min_similarity: 0.55,
          export_zip: true,
          rtl: true,
        },
      },
      opts
    );
    expect(validNew.ok).toBe(true);

    const validUpdate = validateAndNormalizeSubmission(
      {
        name: "Update Vault",
        recipe: "obsidian_vault_builder",
        drive_input: "outputs/new_book",
        recipe_params: {
          mode: "update",
          existing_vault_drive_id: "fld_existing_vault_123",
        },
      },
      opts
    );
    expect(validUpdate.ok).toBe(true);
  });

  it("validates hyperframes_render slug, enums, path-traversal, and 2-stage GPU guards", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    // Missing or traversal project_id rejected
    expect(
      validateAndNormalizeSubmission(
        { name: "HF Bad", recipe: "hyperframes_render", recipe_params: { project_id: "../etc" } },
        opts
      ).ok
    ).toBe(false);

    // Unsafe scene_overrides rejected
    expect(
      validateAndNormalizeSubmission(
        {
          name: "HF Bad Override",
          recipe: "hyperframes_render",
          recipe_params: {
            project_id: "vid_01",
            scene_overrides: { "../evil.js": "alert(1)" },
          },
        },
        opts
      ).ok
    ).toBe(false);

    // audio_only + FireRedTTS3 rejects CPU profile
    const cpuAudio = validateAndNormalizeSubmission(
      {
        name: "HF Audio CPU",
        recipe: "hyperframes_render",
        gpu_profile: "cpu_highram",
        recipe_params: {
          project_id: "vid_01",
          mode: "audio_only",
          tts: { engine: "fireredtts3", variant: "base", language: "id" },
        },
      },
      opts
    );
    expect(cpuAudio.ok).toBe(false);

    // Valid 2-stage locked t4_highmem pipeline (Stage 0 audio_only -> Stage 1 snapshot_qa)
    const twoStage = validateAndNormalizeSubmission(
      {
        name: "HF 2-Stage",
        stages: [
          {
            name: "Stage 0 Audio",
            recipe: "hyperframes_render",
            gpu_profile: "t4_highmem",
            fallback_policy: "strict",
            retention_mode: "persistent",
            params: {
              project_id: "sejarah_nusantara_01",
              mode: "audio_only",
              tts: {
                engine: "fireredtts3",
                variant: "base",
                attention: "sdpa",
                dtype: "auto",
                language: "id",
                reference_audio_drive_id: "drv_ref_voice_01",
              },
              bgm: { source: "prebuilt_assets", duck_db: -14 },
            },
          },
          {
            name: "Stage 1a QA",
            recipe: "hyperframes_render",
            gpu_profile: "t4_highmem",
            fallback_policy: "strict",
            retention_mode: "persistent",
            drive_inputs: ["fld_bundle_123", "$STAGE_0"],
            params: {
              project_id: "sejarah_nusantara_01",
              mode: "snapshot_qa",
              project_source: "drive_bundle",
              snapshot_times: [1.5, 10.0, 25.0],
              workers: 4,
            },
          },
        ],
      },
      opts
    );
    expect(twoStage.ok).toBe(true);

    // P1 fail-fast: FireRedTTS3 base (explicit or auto for id/ar) requires reference_audio_drive_id
    const missingRefExplicitBase = validateAndNormalizeSubmission(
      {
        recipe: "hyperframes_render",
        params: {
          project_id: "hf_ref_check_01",
          mode: "audio_only",
          tts: { engine: "fireredtts3", variant: "base", language: "id" },
        },
      },
      opts
    );
    expect(missingRefExplicitBase.ok).toBe(false);
    if (!missingRefExplicitBase.ok && missingRefExplicitBase.isError) {
      expect(missingRefExplicitBase.error).toContain("reference_audio_drive_id");
    }

    const missingRefAutoBase = validateAndNormalizeSubmission(
      {
        recipe: "hyperframes_render",
        params: {
          project_id: "hf_ref_check_02",
          mode: "audio_only",
          tts: { engine: "fireredtts3", language: "id" },
        },
      },
      opts
    );
    expect(missingRefAutoBase.ok).toBe(false);

    // Explicit variant='instruct' without reference audio is respected (not forced to base)
    const explicitInstructId = validateAndNormalizeSubmission(
      {
        recipe: "hyperframes_render",
        params: {
          project_id: "hf_instruct_id_01",
          mode: "audio_only",
          tts: {
            engine: "fireredtts3",
            variant: "instruct",
            language: "id",
            voice_instruction: "Warm documentary narrator",
          },
        },
      },
      opts
    );
    expect(explicitInstructId.ok).toBe(true);
  });

  it("validates Meja H (lab_comparative_semitic) modes, target_roots/drive_input rules, languages, and bounds", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    // Missing both target_roots and drive_input rejected
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", params: { mode: "both" } },
        opts
      ).ok
    ).toBe(false);

    // ishtiqaaq_akbar requires target_roots even when drive_input is provided
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", drive_input: "corpora/lisan.jsonl", params: { mode: "ishtiqaaq_akbar" } },
        opts
      ).ok
    ).toBe(false);

    // cognate_alignment with drive_input and no target_roots is allowed
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", drive_input: "inbox/cognates.tsv", params: { mode: "cognate_alignment" } },
        opts
      ).ok
    ).toBe(true);

    // Invalid mode, language, n_permutations, and max_corpus_entries rejected
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", params: { mode: "invalid", target_roots: ["قول"] } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", params: { target_roots: ["قول"], languages: ["ar", "lat"] } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", params: { target_roots: ["قول"], n_permutations: 50 } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_comparative_semitic", params: { target_roots: ["قول"], max_corpus_entries: 99 } },
        opts
      ).ok
    ).toBe(false);

    // Valid full submission with CPU or T4 profile
    const validSemitic = validateAndNormalizeSubmission(
      {
        recipe: "lab_comparative_semitic",
        gpu_profile: "cpu",
        drive_input: "corpora/lisan.jsonl",
        params: {
          mode: "both",
          target_roots: ["قول", "قلب", "رئة", "ودد"],
          languages: ["ar", "he", "syc", "gez", "akk", "uga"],
          embedding_model: "BAAI/bge-m3",
          n_permutations: 1000,
          max_corpus_entries: 5000,
        },
      },
      opts
    );
    expect(validSemitic.ok).toBe(true);
  });

  it("validates Meja I (lab_tahqiq_stemma) witness inputs, params, and conditional L4/A100 GPU upgrade", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    // Missing drive_input / drive_inputs rejected
    expect(
      validateAndNormalizeSubmission({ recipe: "lab_tahqiq_stemma", params: {} }, opts).ok
    ).toBe(false);

    // Default CPU submission with drive_inputs succeeds
    const validCpu = validateAndNormalizeSubmission(
      {
        recipe: "lab_tahqiq_stemma",
        drive_inputs: ["inbox/ms_top.md", "inbox/ms_cairo.md", "inbox/ms_esc.md"],
        params: {
          base_witness: "ms_top.md",
          witness_labels: { "ms_top.md": "أ", "ms_cairo.md": "ب", "ms_esc.md": "ج" },
          normalize_orthography: true,
          enable_llm_ocr_cleanup: false,
          export_apparatus_format: ["typst", "markdown"],
          max_sections: 500,
        },
      },
      opts
    );
    expect(validCpu.ok).toBe(true);
    if (validCpu.ok) {
      expect(validCpu.stages?.[0]?.gpu_profile).toBe("cpu");
    }

    // enable_llm_ocr_cleanup: true without explicit gpu_profile auto-selects l4
    const autoL4 = validateAndNormalizeSubmission(
      {
        recipe: "lab_tahqiq_stemma",
        drive_input: "inbox/manuscripts/",
        params: { enable_llm_ocr_cleanup: true },
      },
      opts
    );
    expect(autoL4.ok).toBe(true);
    if (autoL4.ok) {
      expect(autoL4.stages?.[0]?.gpu_profile).toBe("l4");
    }

    // enable_llm_ocr_cleanup: true with explicit cpu or t4 is rejected
    expect(
      validateAndNormalizeSubmission(
        {
          recipe: "lab_tahqiq_stemma",
          gpu_profile: "cpu",
          drive_input: "inbox/manuscripts/",
          params: { enable_llm_ocr_cleanup: true },
        },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        {
          recipe: "lab_tahqiq_stemma",
          gpu_profile: "t4",
          drive_input: "inbox/manuscripts/",
          params: { enable_llm_ocr_cleanup: true },
        },
        opts
      ).ok
    ).toBe(false);

    // Invalid export_apparatus_format, max_sections, or witness_labels rejected
    expect(
      validateAndNormalizeSubmission(
        {
          recipe: "lab_tahqiq_stemma",
          drive_input: "inbox/manuscripts/",
          params: { export_apparatus_format: ["docx"] },
        },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        {
          recipe: "lab_tahqiq_stemma",
          drive_input: "inbox/manuscripts/",
          params: { max_sections: 5001 },
        },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        {
          recipe: "lab_tahqiq_stemma",
          drive_input: "inbox/manuscripts/",
          params: { witness_labels: { "a.md": "" } },
        },
        opts
      ).ok
    ).toBe(false);
  });

  it("validates Meja J (lab_qiraat_phonology) audio_qiraat, text_lahajat, and both parameters", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, defaultGpuPref: "auto" as const, hasHfToken: false };

    // Missing drive_input/drive_inputs rejected
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", params: { mode: "audio_qiraat" } },
        opts
      ).ok
    ).toBe(false);

    // Valid audio_qiraat with riwayah_labels & target_phenomena
    const okAudio = validateAndNormalizeSubmission(
      {
        recipe: "lab_qiraat_phonology",
        drive_input: "inbox/qiraat_audio/",
        params: {
          mode: "audio_qiraat",
          riwayah_labels: { "hafs.wav": "حفص", "warsh.wav": "ورش", "kisai.wav": "الكسائي" },
          target_phenomena: ["imalah", "madd", "idgham", "tashil"],
          f0_min: 75,
          f0_max: 500,
          max_formant_hz: 5500,
          reference_harakah_ms: 110,
        },
      },
      opts
    );
    expect(okAudio.ok).toBe(true);
    if (okAudio.ok) {
      expect(okAudio.stages?.[0]?.gpu_profile).toBe("t4");
    }

    // Valid text_lahajat on CPU
    const okText = validateAndNormalizeSubmission(
      {
        recipe: "lab_qiraat_phonology",
        gpu_profile: "cpu",
        drive_input: "inbox/sibawayh/",
        params: {
          mode: "text_lahajat",
          tribes_filter: ["حجاز", "تميم", "هذيل"],
          max_passages: 2000,
        },
      },
      opts
    );
    expect(okText.ok).toBe(true);

    // Invalid mode, target_phenomena, f0 range, max_passages, or riwayah_labels rejected
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", drive_input: "inbox/q/", params: { mode: "unknown" } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", drive_input: "inbox/q/", params: { target_phenomena: ["qalqalah"] } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", drive_input: "inbox/q/", params: { f0_min: 300, f0_max: 250 } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", drive_input: "inbox/q/", params: { max_passages: 50 } },
        opts
      ).ok
    ).toBe(false);
    expect(
      validateAndNormalizeSubmission(
        { recipe: "lab_qiraat_phonology", drive_input: "inbox/q/", params: { riwayah_labels: { "a.wav": "" } } },
        opts
      ).ok
    ).toBe(false);
  });

  it("validates audio_lecture_pipeline Cohere Transcribe 2.0 schema and rejects removed Whisper parameters", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: true };

    const valid = validateAndNormalizeSubmission(
      {
        name: "Dalalah Lecture",
        recipe: "audio_lecture_pipeline",
        drive_input: "inbox/dalalah.mp3",
        recipe_params: {
          language: "ar",
          transcript_mode: "clean",
          enable_diarization: true,
        },
      },
      opts
    );
    expect(valid.ok).toBe(true);

    // Auto-detect language (null or "auto") normalized to null, works without HF_TOKEN when enable_diarization=false
    const autoNoDiarize = validateAndNormalizeSubmission(
      {
        name: "Auto Lecture",
        recipe: "audio_lecture_pipeline",
        drive_input: "inbox/dalalah.mp3",
        recipe_params: { language: "auto", transcript_mode: "verbatim", enable_diarization: false },
      },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(autoNoDiarize.ok).toBe(true);
    if (autoNoDiarize.ok) {
      expect(autoNoDiarize.stages?.[0]?.params?.language).toBeNull();
      expect(autoNoDiarize.stages?.[0]?.params?.transcript_mode).toBe("verbatim");
    }

    // Legacy Whisper & old diarize params explicitly rejected
    for (const legacyParams of [
      { model_size: "large-v3" },
      { initial_prompt: "prompt" },
      { beam_size: 5 },
      { condition_on_previous_text: false },
      { diarize: true },
    ]) {
      const res = validateAndNormalizeSubmission(
        {
          name: "Legacy Caller",
          recipe: "audio_lecture_pipeline",
          recipe_params: legacyParams,
        },
        opts
      );
      expect(res.ok).toBe(false);
    }

    // Unsupported language rejected
    expect(
      validateAndNormalizeSubmission(
        {
          name: "Bad Lang",
          recipe: "audio_lecture_pipeline",
          recipe_params: { language: "id" },
        },
        opts
      ).ok
    ).toBe(false);

    // Invalid transcript_mode rejected
    expect(
      validateAndNormalizeSubmission(
        {
          name: "Bad Mode",
          recipe: "audio_lecture_pipeline",
          recipe_params: { transcript_mode: "raw" },
        },
        opts
      ).ok
    ).toBe(false);

    // Non-boolean enable_diarization rejected
    expect(
      validateAndNormalizeSubmission(
        {
          name: "Bad Diarize",
          recipe: "audio_lecture_pipeline",
          recipe_params: { enable_diarization: "true" },
        },
        opts
      ).ok
    ).toBe(false);
  });
});
