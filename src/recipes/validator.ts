import {
  formatGpuProfileLabel,
  GPU_PROFILES,
  isHighCostGpuProfile,
  isHighVramProfile,
  isValidGpuProfile,
  type GpuProfile,
} from "../types";
import type { DefaultGpuPref } from "../do/compute_prefs";
import {
  getFallbackExhaustedHint,
  HYPERFRAMES_BGM_SOURCES,
  HYPERFRAMES_CHUNK_STRATEGIES,
  HYPERFRAMES_MODES,
  HYPERFRAMES_QUALITIES,
  HYPERFRAMES_RESOLUTIONS,
  HYPERFRAMES_SOURCES,
  HYPERFRAMES_TTS_ENGINES,
  isCpuOnlyJob,
  isCpuProfile,
  isCudaOnlyJob,
  isHighVramOnlyJob,
  isValidFallbackPolicy,
  isValidRetentionMode,
  VIDEO_SAMPLING_STRATEGIES,
  VIDEO_VISUAL_MODES,
} from "../do/compute_prefs";
import { getRecipe } from "./registry";

export const MAX_CUSTOM_CODE_BYTES = 65_536;
export const MAX_PARAMS_JSON_BYTES = 81_920;
export const MAX_PIPELINE_STAGES = 5;
export const MAX_DRIVE_INPUTS = 20;
export const HIGH_COST_RUNTIME_MINUTES = 120;

export interface StageSubmitInput {
  name: string;
  recipe: string;
  gpu_profile: GpuProfile;
  params?: Record<string, unknown>;
  custom_code?: string;
  needs_hf_token?: boolean;
  needs_shamela_creds?: boolean;
  drive_input?: string | null;
  drive_inputs?: string[];
  output_subpath?: string;
  max_runtime_minutes?: number;
}

export function byteLen(s: string): number {
  return new TextEncoder().encode(s).byteLength;
}

/**
 * Evaluates whether a stage requires HuggingFace token injection.
 * Shared across MCP submission validation and DO queue persistence so the rule
 * stays consistent whether submitted via MCP or internal callers.
 */
export function computeStageNeedsHfToken(input: {
  recipe: string;
  needs_hf_token?: boolean;
  params?: Record<string, unknown>;
}): boolean {
  const audioNeedsDiarize =
    input.recipe === "audio_lecture_pipeline" &&
    input.params?.enable_diarization !== false;
  const videoNeedsDiarize =
    input.recipe === "video_multimodal_intel" &&
    input.params?.diarize === true;
  return (
    input.needs_hf_token === true ||
    input.params?.needs_hf_token === true ||
    audioNeedsDiarize ||
    videoNeedsDiarize
  );
}

export type SubmissionValidationResult =
  | {
      ok: true;
      jobName: string;
      defaultMaxRuntimeMinutes: number;
      dependsOnJobId: string | null;
      onlyExistingLocked: boolean;
      stages: StageSubmitInput[];
    }
  | { ok: false; isError: false; requiresConfirmation: true; message: string }
  | { ok: false; isError: true; error: string };

/**
 * Validates and normalizes `submit_colab_job` arguments against recipe registry,
 * GPU profiles, payload byte limits, HF_TOKEN presence, and high-cost CU guard.
 */
export function validateAndNormalizeSubmission(
  args: Record<string, unknown>,
  opts: {
    defaultMaxRuntimeMinutes: number;
    hasHfToken: boolean;
    defaultGpuPref?: DefaultGpuPref;
  }
): SubmissionValidationResult {
  const confirmHighCost = args.confirm_high_cost === true;
  const onlyExistingLocked = args.only_existing_locked === true;
  const defaultMin = opts.defaultMaxRuntimeMinutes;
  const rawStages = Array.isArray(args.stages) ? (args.stages as Array<Record<string, unknown>>) : null;

  const normalizedStages: StageSubmitInput[] = [];
  const jobName = typeof args.name === "string" && args.name.trim() ? args.name.trim() : "Colab Job";

  const rawDependsOn =
    args.depends_on_job_id !== undefined
      ? args.depends_on_job_id
      : rawStages?.[0]?.depends_on_job_id;
  let dependsOnJobId: string | null = null;
  if (rawDependsOn !== undefined && rawDependsOn !== null) {
    if (typeof rawDependsOn !== "string" || !rawDependsOn.trim()) {
      return {
        ok: false,
        isError: true,
        error: "depends_on_job_id harus berupa string job_id yang valid.",
      };
    }
    dependsOnJobId = rawDependsOn.trim();
  }

  const inputsToValidate: Array<Record<string, unknown>> = rawStages
    ? rawStages
    : [
        {
          name: jobName,
          recipe: args.recipe,
          gpu_profile: args.gpu_profile,
          fallback_policy: args.fallback_policy,
          retention_mode: args.retention_mode,
          preempt_recovery: args.preempt_recovery,
          params: args.recipe_params ?? args.params,
          custom_code: args.custom_code,
          needs_hf_token: args.needs_hf_token,
          drive_input: args.drive_input,
          drive_inputs: args.drive_inputs,
          output_subpath: args.output_subpath,
          max_runtime_minutes: args.max_runtime_minutes,
        },
      ];

  if (inputsToValidate.length === 0 || inputsToValidate.length > MAX_PIPELINE_STAGES) {
    return {
      ok: false,
      isError: true,
      error: `Jumlah stage harus antara 1 sampai ${MAX_PIPELINE_STAGES}.`,
    };
  }

  const highCostReasons: string[] = [];

  for (let i = 0; i < inputsToValidate.length; i++) {
    const s = inputsToValidate[i]!;
    const recipeName = typeof s.recipe === "string" ? s.recipe : "";
    const def = getRecipe(recipeName);
    if (!def) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: recipe '${recipeName}' tidak dikenal. Panggil list_capabilities untuk daftar recipe.`,
      };
    }
    if (!def.runnable) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: recipe '${recipeName}' dijadwalkan di Wave 2 (belum aktif di Wave 1). Gunakan 'custom_script' jika perlu menjalankannya sekarang.`,
      };
    }

    const explicitGpu =
      typeof s.gpu_profile === "string" && s.gpu_profile.trim()
        ? s.gpu_profile.trim().toLowerCase()
        : null;
    const rawStageParams =
      s.params && typeof s.params === "object" && !Array.isArray(s.params)
        ? (s.params as Record<string, unknown>)
        : undefined;
    const isWaraqaOcr =
      recipeName === "ocr_pdf_to_drive" &&
      String(rawStageParams?.engine ?? "").trim().toLowerCase() === "waraqa";
    const isCpuOnly = isCpuOnlyJob(recipeName, rawStageParams);
    const autoDefaultGpu: GpuProfile = isWaraqaOcr ? "cpu" : def.default_gpu_profile;
    const rawGpu =
      explicitGpu ??
      (!isCpuOnly && opts.defaultGpuPref && opts.defaultGpuPref !== "auto"
        ? opts.defaultGpuPref
        : autoDefaultGpu);
    if (!isValidGpuProfile(rawGpu)) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: gpu_profile '${rawGpu}' tidak valid. Pilihan: ${GPU_PROFILES.join(", ")}.`,
      };
    }
    if (isCpuOnly && !isCpuProfile(rawGpu)) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: recipe '${recipeName}' hanya mendukung pool CPU ('cpu_highram' atau 'cpu') dan tidak boleh lintas pool ke GPU '${rawGpu}'.`,
      };
    }
    let effectiveGpu: GpuProfile = rawGpu;

    const rawFallback = s.fallback_policy ?? args.fallback_policy;
    if (rawFallback !== undefined && rawFallback !== null && !isValidFallbackPolicy(rawFallback)) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: fallback_policy '${String(rawFallback)}' tidak valid. Pilihan: smart_gpu, step_down_cpu, strict.`,
      };
    }

    const rawRetention = s.retention_mode ?? args.retention_mode;
    if (rawRetention !== undefined && rawRetention !== null && !isValidRetentionMode(rawRetention)) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: retention_mode '${String(rawRetention)}' tidak valid. Pilihan: persistent, ephemeral.`,
      };
    }

    const rawPreemptRecovery = s.preempt_recovery ?? args.preempt_recovery;
    if (
      rawPreemptRecovery !== undefined &&
      rawPreemptRecovery !== null &&
      rawPreemptRecovery !== "none" &&
      rawPreemptRecovery !== "rehunt_strict"
    ) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: preempt_recovery '${String(rawPreemptRecovery)}' tidak valid. Pilihan: none, rehunt_strict.`,
      };
    }

    let normalizedDriveInputs: string[] | undefined;
    if (s.drive_inputs !== undefined && s.drive_inputs !== null) {
      if (
        !Array.isArray(s.drive_inputs) ||
        s.drive_inputs.length === 0 ||
        s.drive_inputs.length > MAX_DRIVE_INPUTS ||
        s.drive_inputs.some((x) => typeof x !== "string" || !x.trim())
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: drive_inputs harus berupa array berisi 1-${MAX_DRIVE_INPUTS} string non-kosong.`,
        };
      }
      normalizedDriveInputs = s.drive_inputs.map((x) => (x as string).trim());
      for (const ref of normalizedDriveInputs) {
        const stageTok = ref.match(/^\$STAGE_(\d+)$/);
        if (stageTok) {
          const idx = Number(stageTok[1]);
          if (!rawStages || idx >= i || idx >= MAX_PIPELINE_STAGES) {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: token '${ref}' hanya boleh merujuk ke stage sebelumnya dalam pipeline yang sama.`,
            };
          }
        } else if (ref.startsWith("$JOB:") && !ref.slice("$JOB:".length).trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: token '$JOB:' memerlukan job_id setelah titik dua.`,
          };
        }
      }
    }

    if (typeof s.drive_input === "string") {
      const trimmedIn = s.drive_input.trim();
      const stageTok = trimmedIn.match(/^\$STAGE_(\d+)$/);
      if (stageTok) {
        const idx = Number(stageTok[1]);
        if (!rawStages || idx >= i || idx >= MAX_PIPELINE_STAGES) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: drive_input token '${trimmedIn}' hanya boleh merujuk ke stage sebelumnya dalam pipeline yang sama.`,
          };
        }
      } else if (trimmedIn.startsWith("$JOB:") && !trimmedIn.slice("$JOB:".length).trim()) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: drive_input token '$JOB:' memerlukan job_id setelah titik dua.`,
        };
      }
    }

    const baseParams =
      s.params && typeof s.params === "object" && !Array.isArray(s.params)
        ? (s.params as Record<string, unknown>)
        : {};
    const params: Record<string, unknown> = { ...baseParams };
    if (explicitGpu !== null) {
      params._explicit_gpu_profile = true;
    }
    if (rawFallback !== undefined && rawFallback !== null) {
      params._fallback_policy = rawFallback;
    }
    if (rawRetention !== undefined && rawRetention !== null) {
      params._retention_mode = rawRetention;
    }
    if (rawPreemptRecovery !== undefined && rawPreemptRecovery !== null) {
      params._preempt_recovery = rawPreemptRecovery;
    }
    if (onlyExistingLocked || s.only_existing_locked === true) {
      params._only_existing_locked = true;
    }
    const customCode =
      typeof s.custom_code === "string"
        ? s.custom_code
        : typeof params.custom_code === "string"
          ? params.custom_code
          : undefined;

    if (recipeName === "custom_script") {
      if (!customCode || !customCode.trim()) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: custom_script memerlukan parameter custom_code.`,
        };
      }
      if (byteLen(customCode) > MAX_CUSTOM_CODE_BYTES) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: ukuran custom_code melebihi batas 64 KB (${byteLen(customCode)} B).`,
        };
      }
    }

    if (recipeName === "audio_lecture_pipeline") {
      const removedLegacyKeys = [
        "model_size",
        "initial_prompt",
        "beam_size",
        "condition_on_previous_text",
        "diarize",
      ];
      for (const legacyKey of removedLegacyKeys) {
        if (params[legacyKey] !== undefined) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: parameter '${legacyKey}' sudah dihapus dari audio_lecture_pipeline (kini menggunakan CohereLabs/cohere-transcribe-2.0). Gunakan language, transcript_mode ('clean' | 'verbatim'), dan enable_diarization (boolean).`,
          };
        }
      }

      const cohereLanguages = new Set([
        "ar",
        "de",
        "el",
        "en",
        "es",
        "fr",
        "it",
        "ja",
        "ko",
        "nl",
        "pl",
        "pt",
        "vi",
        "zh",
      ]);
      if (params.language !== undefined) {
        if (params.language === null) {
          params.language = null;
        } else if (typeof params.language === "string") {
          const langNorm = params.language.trim().toLowerCase();
          if (!langNorm || langNorm === "auto" || langNorm === "none") {
            params.language = null;
          } else if (cohereLanguages.has(langNorm)) {
            params.language = langNorm;
          } else {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: language audio_lecture_pipeline tidak valid ('${String(params.language)}'). Didukung 14 bahasa Cohere Transcribe 2 (${Array.from(cohereLanguages).join(", ")}) atau null/'auto'.`,
            };
          }
        } else {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: language audio_lecture_pipeline harus berupa string kode bahasa atau null.`,
          };
        }
      }

      if (params.transcript_mode !== undefined && params.transcript_mode !== null) {
        if (typeof params.transcript_mode !== "string") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: transcript_mode harus berupa string ('clean' atau 'verbatim').`,
          };
        }
        const modeNorm = params.transcript_mode.trim().toLowerCase();
        if (modeNorm !== "clean" && modeNorm !== "verbatim") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: transcript_mode tidak valid ('${String(params.transcript_mode)}'). Pilihan: clean, verbatim.`,
          };
        }
        params.transcript_mode = modeNorm;
      }

      for (const boolKey of ["enable_diarization", "denoise", "export_srt", "export_anki"] as const) {
        if (
          params[boolKey] !== undefined &&
          params[boolKey] !== null &&
          typeof params[boolKey] !== "boolean"
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: ${boolKey} harus berupa boolean.`,
          };
        }
      }
    }

    if (recipeName === "ocr_pdf_to_drive") {
      if (params.engine !== undefined && params.engine !== null) {
        const validEngines = ["nuqta", "waraqa", "kraken"];
        if (
          typeof params.engine !== "string" ||
          !validEngines.includes(params.engine.trim().toLowerCase())
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: engine ocr_pdf_to_drive tidak valid ('${String(params.engine)}'). Pilihan: ${validEngines.join(", ")}.`,
          };
        }
        params.engine = params.engine.trim().toLowerCase();
      }
      if (params.workers !== undefined && params.workers !== null) {
        if (
          typeof params.workers !== "number" ||
          !Number.isInteger(params.workers) ||
          params.workers < 1 ||
          params.workers > 8
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: workers harus berupa bilangan bulat antara 1 dan 8.`,
          };
        }
      }
      if (
        params.page_breaks !== undefined &&
        params.page_breaks !== null &&
        typeof params.page_breaks !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: page_breaks harus berupa boolean.`,
        };
      }
      if (params.outputs !== undefined && params.outputs !== null) {
        const validOutputs = ["markdown", "searchable_pdf", "epub", "docx", "jsonl", "html"];
        if (
          !Array.isArray(params.outputs) ||
          params.outputs.length === 0 ||
          params.outputs.some(
            (o) => typeof o !== "string" || !validOutputs.includes(o.trim().toLowerCase())
          )
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: outputs harus berupa array non-kosong dari: ${validOutputs.join(", ")}.`,
          };
        }
        params.outputs = params.outputs.map((o) => String(o).trim().toLowerCase());
      }
      if (params.kraken_model !== undefined && params.kraken_model !== null) {
        if (typeof params.kraken_model !== "string" || !params.kraken_model.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: kraken_model harus berupa string non-kosong (DOI Zenodo atau path file model).`,
          };
        }
        params.kraken_model = params.kraken_model.trim();
      }
    }

    if (recipeName === "download_to_drive") {
      if (params.max_height !== undefined && params.max_height !== null) {
        if (
          typeof params.max_height !== "number" ||
          !Number.isFinite(params.max_height) ||
          params.max_height < 144 ||
          params.max_height > 4320
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_height harus berupa angka antara 144 dan 4320.`,
          };
        }
      }
      if (
        params.prefer_h264 !== undefined &&
        params.prefer_h264 !== null &&
        typeof params.prefer_h264 !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: prefer_h264 harus berupa boolean.`,
        };
      }
      if (
        params.extract_metadata !== undefined &&
        params.extract_metadata !== null &&
        typeof params.extract_metadata !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: extract_metadata harus berupa boolean.`,
        };
      }
    }

    if (recipeName === "obsidian_vault_builder") {
      const mode = params.mode === undefined || params.mode === null ? "new" : params.mode;
      if (mode !== "new" && mode !== "update") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: mode obsidian_vault_builder tidak valid ('${String(mode)}'). Pilihan: new, update.`,
        };
      }
      if (mode === "new") {
        if (typeof params.vault_name !== "string" || !params.vault_name.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: obsidian_vault_builder mode 'new' memerlukan parameter vault_name.`,
          };
        }
      } else {
        if (typeof params.existing_vault_drive_id !== "string" || !params.existing_vault_drive_id.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: obsidian_vault_builder mode 'update' memerlukan parameter existing_vault_drive_id.`,
          };
        }
      }
      if (params.additional_drive_inputs !== undefined && params.additional_drive_inputs !== null) {
        if (
          !Array.isArray(params.additional_drive_inputs) ||
          params.additional_drive_inputs.length > 20 ||
          params.additional_drive_inputs.some((x) => typeof x !== "string" || !x.trim())
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: additional_drive_inputs harus berupa array berisi 1-20 string non-kosong.`,
          };
        }
      }
      if (params.split_strategy !== undefined && params.split_strategy !== null) {
        if (!["headings", "pages", "auto"].includes(String(params.split_strategy))) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: split_strategy tidak valid. Pilihan: headings, pages, auto.`,
          };
        }
      }
      if (params.max_section_chars !== undefined && params.max_section_chars !== null) {
        if (
          typeof params.max_section_chars !== "number" ||
          !Number.isFinite(params.max_section_chars) ||
          params.max_section_chars < 500 ||
          params.max_section_chars > 50_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_section_chars harus berupa angka antara 500 dan 50000.`,
          };
        }
      }
      if (params.top_k_links !== undefined && params.top_k_links !== null) {
        if (
          typeof params.top_k_links !== "number" ||
          !Number.isInteger(params.top_k_links) ||
          params.top_k_links < 1 ||
          params.top_k_links > 15
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: top_k_links harus berupa bilangan bulat antara 1 dan 15.`,
          };
        }
      }
      if (params.min_similarity !== undefined && params.min_similarity !== null) {
        if (
          typeof params.min_similarity !== "number" ||
          !Number.isFinite(params.min_similarity) ||
          params.min_similarity < 0 ||
          params.min_similarity > 1
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_similarity harus berupa angka antara 0.0 dan 1.0.`,
          };
        }
      }
      if (params.export_zip !== undefined && params.export_zip !== null && typeof params.export_zip !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: export_zip harus berupa boolean.`,
        };
      }
      if (params.rtl !== undefined && params.rtl !== null && typeof params.rtl !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: rtl harus berupa boolean.`,
        };
      }
    }

    if (recipeName === "video_multimodal_intel") {
      if (params.visual_mode !== undefined && params.visual_mode !== null) {
        if (
          typeof params.visual_mode !== "string" ||
          !(VIDEO_VISUAL_MODES as readonly string[]).includes(params.visual_mode)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: visual_mode '${String(params.visual_mode)}' tidak valid. Pilihan: ${VIDEO_VISUAL_MODES.join(", ")}.`,
          };
        }
      }
      if (params.sampling_strategy !== undefined && params.sampling_strategy !== null) {
        if (
          typeof params.sampling_strategy !== "string" ||
          !(VIDEO_SAMPLING_STRATEGIES as readonly string[]).includes(params.sampling_strategy)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: sampling_strategy '${String(params.sampling_strategy)}' tidak valid. Pilihan: ${VIDEO_SAMPLING_STRATEGIES.join(", ")}.`,
          };
        }
      }
      if (params.max_keyframes !== undefined && params.max_keyframes !== null) {
        if (
          typeof params.max_keyframes !== "number" ||
          !Number.isFinite(params.max_keyframes) ||
          !Number.isInteger(params.max_keyframes) ||
          params.max_keyframes < 1 ||
          params.max_keyframes > 300
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_keyframes harus bilangan bulat antara 1 dan 300.`,
          };
        }
      }
      if (
        params.cache_upload_large !== undefined &&
        params.cache_upload_large !== null &&
        typeof params.cache_upload_large !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: cache_upload_large harus berupa boolean.`,
        };
      }
      if (isHighVramOnlyJob(recipeName, params) && !isHighVramProfile(rawGpu)) {
        const hint = getFallbackExhaustedHint(recipeName, params);
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: gpu_profile '${rawGpu}' ditolak untuk mode 'omni'. ${hint ?? "Gunakan profil L4 atau A100."}`,
        };
      }
      if (isCudaOnlyJob(recipeName, params) && isCpuProfile(rawGpu)) {
        const hint = getFallbackExhaustedHint(recipeName, params);
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: gpu_profile '${rawGpu}' ditolak. ${hint ?? "Gunakan profil GPU (t4/l4/a100)."}`,
        };
      }
    }

    if (recipeName === "hyperframes_render") {
      if (
        typeof params.project_id !== "string" ||
        !/^[a-z0-9][a-z0-9_-]{0,79}$/.test(params.project_id.trim())
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: hyperframes_render memerlukan project_id berupa slug [a-z0-9_-] (1-80 karakter, anti-path-traversal).`,
        };
      }
      if (params.project_source !== undefined && params.project_source !== null) {
        if (
          typeof params.project_source !== "string" ||
          !(HYPERFRAMES_SOURCES as readonly string[]).includes(params.project_source)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: project_source '${String(params.project_source)}' tidak valid. Pilihan: ${HYPERFRAMES_SOURCES.join(", ")}.`,
          };
        }
      }
      if (params.mode !== undefined && params.mode !== null) {
        if (
          typeof params.mode !== "string" ||
          !(HYPERFRAMES_MODES as readonly string[]).includes(params.mode)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: mode '${String(params.mode)}' tidak valid. Pilihan: ${HYPERFRAMES_MODES.join(", ")}.`,
          };
        }
      }
      if (params.template_id !== undefined && params.template_id !== null) {
        if (
          typeof params.template_id !== "string" ||
          !/^[a-z0-9][a-z0-9_-]{0,63}$/i.test(params.template_id.trim())
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: template_id harus berupa slug alfanumerik aman (1-64 karakter).`,
          };
        }
      }
      if (params.resolution !== undefined && params.resolution !== null) {
        if (
          typeof params.resolution !== "string" ||
          !(HYPERFRAMES_RESOLUTIONS as readonly string[]).includes(params.resolution)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: resolution '${String(params.resolution)}' tidak valid. Pilihan: ${HYPERFRAMES_RESOLUTIONS.join(", ")}.`,
          };
        }
      }
      if (params.fps !== undefined && params.fps !== null) {
        if (typeof params.fps !== "number" || ![24, 30, 60].includes(params.fps)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: fps harus salah satu dari 24, 30, atau 60.`,
          };
        }
      }
      if (params.quality !== undefined && params.quality !== null) {
        if (
          typeof params.quality !== "string" ||
          !(HYPERFRAMES_QUALITIES as readonly string[]).includes(params.quality)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: quality '${String(params.quality)}' tidak valid. Pilihan: ${HYPERFRAMES_QUALITIES.join(", ")}.`,
          };
        }
      }
      if (params.chunk_strategy !== undefined && params.chunk_strategy !== null) {
        if (
          typeof params.chunk_strategy !== "string" ||
          !(HYPERFRAMES_CHUNK_STRATEGIES as readonly string[]).includes(params.chunk_strategy)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: chunk_strategy '${String(params.chunk_strategy)}' tidak valid. Pilihan: ${HYPERFRAMES_CHUNK_STRATEGIES.join(", ")}.`,
          };
        }
      }
      if (params.segment_seconds !== undefined && params.segment_seconds !== null) {
        if (
          typeof params.segment_seconds !== "number" ||
          !Number.isInteger(params.segment_seconds) ||
          params.segment_seconds < 10 ||
          params.segment_seconds > 1800
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: segment_seconds harus bilangan bulat antara 10 dan 1800.`,
          };
        }
      }
      if (params.soft_slice_minutes !== undefined && params.soft_slice_minutes !== null) {
        if (
          typeof params.soft_slice_minutes !== "number" ||
          !Number.isInteger(params.soft_slice_minutes) ||
          params.soft_slice_minutes < 0 ||
          params.soft_slice_minutes > 180
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: soft_slice_minutes harus bilangan bulat antara 0 dan 180.`,
          };
        }
      }
      if (params.workers !== undefined && params.workers !== null) {
        if (
          typeof params.workers !== "number" ||
          !Number.isInteger(params.workers) ||
          params.workers < 1 ||
          params.workers > 24
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: workers harus bilangan bulat antara 1 dan 24.`,
          };
        }
      }
      if (
        params.run_check_gate !== undefined &&
        params.run_check_gate !== null &&
        typeof params.run_check_gate !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: run_check_gate harus berupa boolean.`,
        };
      }
      if (
        params.transcribe_vo !== undefined &&
        params.transcribe_vo !== null &&
        typeof params.transcribe_vo !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: transcribe_vo harus berupa boolean.`,
        };
      }
      if (params.scenario_manifest !== undefined && params.scenario_manifest !== null) {
        if (typeof params.scenario_manifest !== "object" || Array.isArray(params.scenario_manifest)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: scenario_manifest harus berupa object JSON.`,
          };
        }
      }
      if (params.scene_overrides !== undefined && params.scene_overrides !== null) {
        if (typeof params.scene_overrides !== "object" || Array.isArray(params.scene_overrides)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: scene_overrides harus berupa Record<string, string>.`,
          };
        }
        for (const [k, v] of Object.entries(params.scene_overrides as Record<string, unknown>)) {
          if (
            typeof v !== "string" ||
            !k.trim() ||
            k.startsWith("/") ||
            k.startsWith("\\") ||
            k.includes("..")
          ) {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: scene_overrides key '${k}' tidak aman atau nilainya bukan string.`,
            };
          }
        }
      }
      if (params.tts !== undefined && params.tts !== null) {
        if (typeof params.tts !== "object" || Array.isArray(params.tts)) {
          return { ok: false, isError: true, error: `Stage ${i}: tts harus berupa object.` };
        }
        const ttsObj = params.tts as Record<string, unknown>;
        if (
          ttsObj.engine !== undefined &&
          (typeof ttsObj.engine !== "string" ||
            !(HYPERFRAMES_TTS_ENGINES as readonly string[]).includes(ttsObj.engine))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.engine '${String(ttsObj.engine)}' tidak valid. Pilihan: ${HYPERFRAMES_TTS_ENGINES.join(", ")}.`,
          };
        }
        if (
          ttsObj.variant !== undefined &&
          (typeof ttsObj.variant !== "string" || !["base", "instruct"].includes(ttsObj.variant))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.variant tidak valid. Pilihan: base, instruct.`,
          };
        }
        if (
          ttsObj.dtype !== undefined &&
          (typeof ttsObj.dtype !== "string" ||
            !["auto", "bf16", "fp32", "int8"].includes(ttsObj.dtype))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.dtype tidak valid. Pilihan: auto, bf16, fp32, int8.`,
          };
        }
        if (
          ttsObj.attention !== undefined &&
          (typeof ttsObj.attention !== "string" ||
            !["auto", "sdpa", "flash_attention"].includes(ttsObj.attention))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.attention tidak valid. Pilihan: auto, sdpa, flash_attention.`,
          };
        }
        if (
          ttsObj.language !== undefined &&
          (typeof ttsObj.language !== "string" ||
            !["id", "en", "ar", "auto"].includes(ttsObj.language))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.language tidak valid. Pilihan: id, en, ar, auto.`,
          };
        }
        const ttsEngine = typeof ttsObj.engine === "string" ? ttsObj.engine : "fireredtts3";
        const ttsVariant =
          typeof ttsObj.variant === "string" ? ttsObj.variant.trim().toLowerCase() : "";
        const ttsLang =
          typeof ttsObj.language === "string" ? ttsObj.language.trim().toLowerCase() : "auto";
        const hasRefAudio =
          typeof ttsObj.reference_audio_drive_id === "string" &&
          ttsObj.reference_audio_drive_id.trim().length > 0;
        const effectiveVariant =
          ttsVariant === "base" || ttsVariant === "instruct"
            ? ttsVariant
            : ["id", "ar"].includes(ttsLang) || hasRefAudio
              ? "base"
              : "instruct";
        if (ttsEngine === "fireredtts3" && effectiveVariant === "base" && !hasRefAudio) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tts.engine 'fireredtts3' dengan varian 'base' memerlukan tts.reference_audio_drive_id (.wav). Untuk Voice Design tanpa audio referensi, setel tts.variant='instruct'.`,
          };
        }
      }
      if (params.bgm !== undefined && params.bgm !== null) {
        if (typeof params.bgm !== "object" || Array.isArray(params.bgm)) {
          return { ok: false, isError: true, error: `Stage ${i}: bgm harus berupa object.` };
        }
        const bgmObj = params.bgm as Record<string, unknown>;
        if (
          bgmObj.source !== undefined &&
          (typeof bgmObj.source !== "string" ||
            !(HYPERFRAMES_BGM_SOURCES as readonly string[]).includes(bgmObj.source))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: bgm.source '${String(bgmObj.source)}' tidak valid. Pilihan: ${HYPERFRAMES_BGM_SOURCES.join(", ")}.`,
          };
        }
      }
      if (params.snapshot_times !== undefined && params.snapshot_times !== null) {
        if (
          !Array.isArray(params.snapshot_times) ||
          params.snapshot_times.length > 50 ||
          params.snapshot_times.some((t) => typeof t !== "number" || !Number.isFinite(t) || t < 0)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: snapshot_times harus array maksimal 50 angka non-negatif.`,
          };
        }
      }
      if (isCudaOnlyJob(recipeName, params) && isCpuProfile(rawGpu)) {
        const hint = getFallbackExhaustedHint(recipeName, params);
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: gpu_profile '${rawGpu}' ditolak. ${hint ?? "Gunakan profil GPU (l4/t4_highmem)."}`,
        };
      }
    }

    if (recipeName === "query_semantic_index") {
      if (
        !Array.isArray(params.queries) ||
        params.queries.length < 1 ||
        params.queries.length > 30 ||
        params.queries.some((q) => typeof q !== "string" || !q.trim())
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: query_semantic_index memerlukan parameter queries berupa array 1-30 string non-kosong.`,
        };
      }
      if (params.top_k !== undefined && params.top_k !== null) {
        if (
          typeof params.top_k !== "number" ||
          !Number.isInteger(params.top_k) ||
          params.top_k < 1 ||
          params.top_k > 100
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: top_k harus bilangan bulat antara 1 dan 100.`,
          };
        }
      }
      if (params.use_reranker !== undefined && params.use_reranker !== null && typeof params.use_reranker !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: use_reranker harus berupa boolean.`,
        };
      }
      if (params.group_by_book !== undefined && params.group_by_book !== null && typeof params.group_by_book !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: group_by_book harus berupa boolean.`,
        };
      }
    }

    if (recipeName === "lab_tashkil_pipeline") {
      if (params.engine !== undefined && params.engine !== null) {
        if (!["catt", "camel_tashkeel", "auto"].includes(String(params.engine))) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: engine lab_tashkil_pipeline tidak valid ('${String(params.engine)}'). Pilihan: catt, camel_tashkeel, auto.`,
          };
        }
      }
      if (params.batch_size !== undefined && params.batch_size !== null) {
        if (
          typeof params.batch_size !== "number" ||
          !Number.isInteger(params.batch_size) ||
          params.batch_size < 0 ||
          params.batch_size > 256
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: batch_size harus bilangan bulat antara 0 (auto) dan 256.`,
          };
        }
      }
      if (
        params.preserve_existing_harakat !== undefined &&
        params.preserve_existing_harakat !== null &&
        typeof params.preserve_existing_harakat !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: preserve_existing_harakat harus berupa boolean.`,
        };
      }
      if (params.max_pages !== undefined && params.max_pages !== null) {
        if (typeof params.max_pages !== "number" || !Number.isInteger(params.max_pages) || params.max_pages < 1) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_pages harus bilangan bulat >= 1.`,
          };
        }
      }
      if (params.checkpoint_interval_pages !== undefined && params.checkpoint_interval_pages !== null) {
        if (
          typeof params.checkpoint_interval_pages !== "number" ||
          !Number.isInteger(params.checkpoint_interval_pages) ||
          params.checkpoint_interval_pages < 1
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: checkpoint_interval_pages harus bilangan bulat >= 1.`,
          };
        }
      }
      if (params.soft_slice_minutes !== undefined && params.soft_slice_minutes !== null && params.soft_slice_minutes !== false) {
        if (typeof params.soft_slice_minutes !== "number" || !Number.isFinite(params.soft_slice_minutes) || params.soft_slice_minutes < 0) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: soft_slice_minutes harus berupa angka >= 0 atau false.`,
          };
        }
      }
    }

    if (recipeName === "lab_text_alignment") {
      if (params.min_ngram_jaccard !== undefined && params.min_ngram_jaccard !== null) {
        if (
          typeof params.min_ngram_jaccard !== "number" ||
          !Number.isFinite(params.min_ngram_jaccard) ||
          params.min_ngram_jaccard < 0 ||
          params.min_ngram_jaccard > 1
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_ngram_jaccard harus berupa angka antara 0.0 dan 1.0.`,
          };
        }
      }
      if (params.min_semantic_sim !== undefined && params.min_semantic_sim !== null) {
        if (
          typeof params.min_semantic_sim !== "number" ||
          !Number.isFinite(params.min_semantic_sim) ||
          params.min_semantic_sim < 0 ||
          params.min_semantic_sim > 1
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_semantic_sim harus berupa angka antara 0.0 dan 1.0.`,
          };
        }
      }
      if (params.cross_book_only !== undefined && params.cross_book_only !== null && typeof params.cross_book_only !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: cross_book_only harus berupa boolean.`,
        };
      }
      if (params.skip_toc !== undefined && params.skip_toc !== null && typeof params.skip_toc !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: skip_toc harus berupa boolean.`,
        };
      }
      if (params.max_pairs !== undefined && params.max_pairs !== null) {
        if (
          typeof params.max_pairs !== "number" ||
          !Number.isInteger(params.max_pairs) ||
          params.max_pairs < 1 ||
          params.max_pairs > 10_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_pairs harus bilangan bulat antara 1 dan 10000.`,
          };
        }
      }
    }

    if (recipeName === "lab_turats_network") {
      if (params.min_edge_weight !== undefined && params.min_edge_weight !== null) {
        if (
          typeof params.min_edge_weight !== "number" ||
          !Number.isInteger(params.min_edge_weight) ||
          params.min_edge_weight < 1
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_edge_weight harus bilangan bulat >= 1.`,
          };
        }
      }
      if (params.max_passages !== undefined && params.max_passages !== null) {
        if (
          typeof params.max_passages !== "number" ||
          !Number.isInteger(params.max_passages) ||
          params.max_passages < 1 ||
          params.max_passages > 15_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_passages harus bilangan bulat antara 1 dan 15000.`,
          };
        }
      }
      if (params.include_locations !== undefined && params.include_locations !== null && typeof params.include_locations !== "boolean") {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: include_locations harus berupa boolean.`,
        };
      }
      if (
        params.export_obsidian_notes !== undefined &&
        params.export_obsidian_notes !== null &&
        typeof params.export_obsidian_notes !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: export_obsidian_notes harus berupa boolean.`,
        };
      }
    }

    if (recipeName === "lab_diachronic_lexicon") {
      if (
        !Array.isArray(params.target_terms) ||
        params.target_terms.length === 0 ||
        params.target_terms.length > 30 ||
        params.target_terms.some((t) => typeof t !== "string" || !t.trim())
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: lab_diachronic_lexicon memerlukan target_terms berupa array 1-30 akar/lema non-kosong.`,
        };
      }
      if (params.group_by !== undefined && params.group_by !== null) {
        if (!["century", "book", "region"].includes(String(params.group_by))) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: group_by lab_diachronic_lexicon tidak valid ('${String(params.group_by)}'). Pilihan: century, book, region.`,
          };
        }
      }
      if (params.model_name !== undefined && params.model_name !== null) {
        if (typeof params.model_name !== "string" || !params.model_name.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: model_name harus berupa string non-kosong.`,
          };
        }
      }
      if (params.min_cluster_size !== undefined && params.min_cluster_size !== null) {
        if (
          typeof params.min_cluster_size !== "number" ||
          !Number.isInteger(params.min_cluster_size) ||
          params.min_cluster_size < 2 ||
          params.min_cluster_size > 200
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_cluster_size harus bilangan bulat antara 2 dan 200.`,
          };
        }
      }
      if (params.max_occurrences_per_term !== undefined && params.max_occurrences_per_term !== null) {
        if (
          typeof params.max_occurrences_per_term !== "number" ||
          !Number.isInteger(params.max_occurrences_per_term) ||
          params.max_occurrences_per_term < 1 ||
          params.max_occurrences_per_term > 10_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_occurrences_per_term harus bilangan bulat antara 1 dan 10000.`,
          };
        }
      }
      if (params.normalize_target_surface !== undefined && params.normalize_target_surface !== null) {
        if (typeof params.normalize_target_surface !== "boolean") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: normalize_target_surface harus berupa boolean.`,
          };
        }
      }
      for (const metaKey of ["book_metadata", "shamela_metadata"] as const) {
        if (params[metaKey] !== undefined && params[metaKey] !== null) {
          if (typeof params[metaKey] !== "object" || Array.isArray(params[metaKey])) {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: ${metaKey} harus berupa objek JSON {book_id: {death_ah, century_h}}.`,
            };
          }
        }
      }
    }

    if (recipeName === "lab_nahwu_syntax_profiler") {
      if (params.max_sentences_per_book !== undefined && params.max_sentences_per_book !== null) {
        if (
          typeof params.max_sentences_per_book !== "number" ||
          !Number.isInteger(params.max_sentences_per_book) ||
          params.max_sentences_per_book < 1 ||
          params.max_sentences_per_book > 50_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_sentences_per_book harus bilangan bulat antara 1 dan 50000.`,
          };
        }
      }
      if (params.group_by !== undefined && params.group_by !== null) {
        if (!["book", "author", "century"].includes(String(params.group_by))) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: group_by lab_nahwu_syntax_profiler tidak valid ('${String(params.group_by)}'). Pilihan: book, author, century.`,
          };
        }
      }
      if (params.extract_constructions !== undefined && params.extract_constructions !== null) {
        const validConstructions = ["syart", "hal", "istithna", "taqdim"];
        if (
          !Array.isArray(params.extract_constructions) ||
          params.extract_constructions.length === 0 ||
          params.extract_constructions.some((c) => typeof c !== "string" || !validConstructions.includes(c))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: extract_constructions harus array non-kosong dari: syart, hal, istithna, taqdim.`,
          };
        }
      }
      if (params.batch_size !== undefined && params.batch_size !== null) {
        if (
          typeof params.batch_size !== "number" ||
          !Number.isInteger(params.batch_size) ||
          params.batch_size < 0 ||
          params.batch_size > 512
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: batch_size harus bilangan bulat antara 0 (auto) dan 512.`,
          };
        }
      }
      if (params.skip_frontmatter !== undefined && params.skip_frontmatter !== null) {
        if (typeof params.skip_frontmatter !== "boolean") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: skip_frontmatter harus berupa boolean.`,
          };
        }
      }
    }

    if (recipeName === "lab_vllm_linguistic_miner") {
      const validPresets = ["ilal_nahwiyyah", "syawahid_syiriyyah", "speech_acts", "custom_schema"];
      const preset = params.task_preset === undefined || params.task_preset === null
        ? "ilal_nahwiyyah"
        : String(params.task_preset).trim().toLowerCase();
      if (!validPresets.includes(preset)) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: task_preset lab_vllm_linguistic_miner tidak valid ('${String(params.task_preset)}'). Pilihan: ${validPresets.join(", ")}.`,
        };
      }
      if (preset === "custom_schema") {
        const schema = params.custom_json_schema as Record<string, unknown> | undefined;
        if (
          !schema ||
          typeof schema !== "object" ||
          Array.isArray(schema) ||
          schema.type !== "object" ||
          !schema.properties ||
          typeof schema.properties !== "object" ||
          Array.isArray(schema.properties) ||
          Object.keys(schema.properties as Record<string, unknown>).length === 0
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: task_preset 'custom_schema' memerlukan custom_json_schema berupa JSON Schema object dengan type='object' dan properties non-kosong.`,
          };
        }
      } else if (params.custom_json_schema !== undefined && params.custom_json_schema !== null) {
        if (typeof params.custom_json_schema !== "object" || Array.isArray(params.custom_json_schema)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: custom_json_schema harus berupa JSON object.`,
          };
        }
      }
      if (params.model_id !== undefined && params.model_id !== null) {
        if (typeof params.model_id !== "string" || !params.model_id.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: model_id harus berupa string non-kosong.`,
          };
        }
      }
      if (params.custom_instruction !== undefined && params.custom_instruction !== null) {
        if (typeof params.custom_instruction !== "string") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: custom_instruction harus berupa string.`,
          };
        }
      }
      if (params.max_pages !== undefined && params.max_pages !== null) {
        if (
          typeof params.max_pages !== "number" ||
          !Number.isInteger(params.max_pages) ||
          params.max_pages < 1 ||
          params.max_pages > 50_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_pages harus bilangan bulat antara 1 dan 50000.`,
          };
        }
      }
    }

    if (recipeName === "lab_balaghah_rhetoric") {
      if (
        params.enable_majaz_llm !== undefined &&
        params.enable_majaz_llm !== null &&
        typeof params.enable_majaz_llm !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: enable_majaz_llm harus berupa boolean.`,
        };
      }
      if (params.model_id !== undefined && params.model_id !== null) {
        if (typeof params.model_id !== "string" || !params.model_id.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: model_id harus berupa string non-kosong.`,
          };
        }
      }
      if (params.group_by !== undefined && params.group_by !== null) {
        if (!["chapter", "book", "author", "century"].includes(String(params.group_by))) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: group_by lab_balaghah_rhetoric tidak valid ('${String(params.group_by)}'). Pilihan: chapter, book, author, century.`,
          };
        }
      }
      if (params.max_pages !== undefined && params.max_pages !== null) {
        if (
          typeof params.max_pages !== "number" ||
          !Number.isInteger(params.max_pages) ||
          params.max_pages < 1 ||
          params.max_pages > 50_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_pages harus bilangan bulat antara 1 dan 50000.`,
          };
        }
      }
      if (params.min_saj_run !== undefined && params.min_saj_run !== null) {
        if (
          typeof params.min_saj_run !== "number" ||
          !Number.isInteger(params.min_saj_run) ||
          params.min_saj_run < 2 ||
          params.min_saj_run > 20
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: min_saj_run harus bilangan bulat antara 2 dan 20.`,
          };
        }
      }
    }

    if (recipeName === "lab_comparative_semitic") {
      const validModes = ["cognate_alignment", "ishtiqaaq_akbar", "both"];
      const mode =
        params.mode === undefined || params.mode === null
          ? "both"
          : String(params.mode).trim().toLowerCase();
      if (!validModes.includes(mode)) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: mode lab_comparative_semitic tidak valid ('${String(params.mode)}'). Pilihan: ${validModes.join(", ")}.`,
        };
      }

      const hasDriveInput =
        (typeof s.drive_input === "string" && s.drive_input.trim().length > 0) ||
        (normalizedDriveInputs !== undefined && normalizedDriveInputs.length > 0);
      const hasTargetRoots = params.target_roots !== undefined && params.target_roots !== null;
      if (hasTargetRoots) {
        if (
          !Array.isArray(params.target_roots) ||
          params.target_roots.length < 1 ||
          params.target_roots.length > 50 ||
          params.target_roots.some((r) => typeof r !== "string" || !r.trim())
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: target_roots lab_comparative_semitic harus berupa array 1-50 akar Arab non-kosong.`,
          };
        }
      } else if (mode === "ishtiqaaq_akbar" || !hasDriveInput) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: lab_comparative_semitic memerlukan target_roots (1-50 akar Arab) ketika mode '${mode}' atau tidak ada drive_input kognat.`,
        };
      }

      if (params.languages !== undefined && params.languages !== null) {
        const validLangs = ["ar", "he", "syc", "gez", "akk", "uga"];
        if (
          !Array.isArray(params.languages) ||
          params.languages.length === 0 ||
          params.languages.some((l) => typeof l !== "string" || !validLangs.includes(l.trim().toLowerCase()))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: languages harus array non-kosong dari: ${validLangs.join(", ")}.`,
          };
        }
      }

      if (params.embedding_model !== undefined && params.embedding_model !== null) {
        if (typeof params.embedding_model !== "string" || !params.embedding_model.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: embedding_model harus berupa string non-kosong.`,
          };
        }
      }

      if (params.n_permutations !== undefined && params.n_permutations !== null) {
        if (
          typeof params.n_permutations !== "number" ||
          !Number.isInteger(params.n_permutations) ||
          params.n_permutations < 100 ||
          params.n_permutations > 5000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: n_permutations harus bilangan bulat antara 100 dan 5000.`,
          };
        }
      }

      if (params.max_corpus_entries !== undefined && params.max_corpus_entries !== null) {
        if (
          typeof params.max_corpus_entries !== "number" ||
          !Number.isInteger(params.max_corpus_entries) ||
          params.max_corpus_entries < 100 ||
          params.max_corpus_entries > 50_000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_corpus_entries harus bilangan bulat antara 100 dan 50000.`,
          };
        }
      }
    }

    if (recipeName === "lab_tahqiq_stemma") {
      const hasDriveInput =
        (typeof s.drive_input === "string" && s.drive_input.trim().length > 0) ||
        (normalizedDriveInputs !== undefined && normalizedDriveInputs.length > 0) ||
        i > 0;
      if (!hasDriveInput) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: lab_tahqiq_stemma memerlukan drive_input atau drive_inputs (2-15 saksi naskah .md/.txt/.jsonl).`,
        };
      }

      if (params.base_witness !== undefined && params.base_witness !== null) {
        if (typeof params.base_witness !== "string" || !params.base_witness.trim()) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: base_witness harus berupa string non-kosong (nama file atau siglum).`,
          };
        }
      }

      if (params.witness_labels !== undefined && params.witness_labels !== null) {
        if (
          typeof params.witness_labels !== "object" ||
          Array.isArray(params.witness_labels)
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: witness_labels harus berupa objek pemetaan filename -> siglum.`,
          };
        }
        const entries = Object.entries(params.witness_labels as Record<string, unknown>);
        if (entries.length > 15) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: witness_labels maksimal 15 saksi naskah.`,
          };
        }
        for (const [k, v] of entries) {
          if (!k.trim() || typeof v !== "string" || !v.trim()) {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: setiap entri witness_labels harus memiliki key dan nilai siglum string non-kosong.`,
            };
          }
        }
      }

      if (
        params.normalize_orthography !== undefined &&
        params.normalize_orthography !== null &&
        typeof params.normalize_orthography !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: normalize_orthography harus berupa boolean.`,
        };
      }

      if (
        params.enable_llm_ocr_cleanup !== undefined &&
        params.enable_llm_ocr_cleanup !== null &&
        typeof params.enable_llm_ocr_cleanup !== "boolean"
      ) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: enable_llm_ocr_cleanup harus berupa boolean.`,
        };
      }

      if (params.enable_llm_ocr_cleanup === true) {
        const llmCapableGpus: readonly GpuProfile[] = ["l4", "l4_highmem", "g4", "a100", "a100_highmem"];
        if (!explicitGpu && !llmCapableGpus.includes(effectiveGpu)) {
          effectiveGpu = "l4";
        } else if (!llmCapableGpus.includes(effectiveGpu)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: enable_llm_ocr_cleanup pada lab_tahqiq_stemma memerlukan GPU 'l4' atau 'a100' (bukan '${effectiveGpu}').`,
          };
        }
      }

      if (params.export_apparatus_format !== undefined && params.export_apparatus_format !== null) {
        const validFormats = ["typst", "xelatex", "markdown"];
        if (
          !Array.isArray(params.export_apparatus_format) ||
          params.export_apparatus_format.length === 0 ||
          params.export_apparatus_format.some(
            (fmt) => typeof fmt !== "string" || !validFormats.includes(fmt.trim().toLowerCase())
          )
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: export_apparatus_format harus array non-kosong dari: ${validFormats.join(", ")}.`,
          };
        }
      }

      if (params.max_sections !== undefined && params.max_sections !== null) {
        if (
          typeof params.max_sections !== "number" ||
          !Number.isInteger(params.max_sections) ||
          params.max_sections < 1 ||
          params.max_sections > 5000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_sections harus bilangan bulat antara 1 dan 5000.`,
          };
        }
      }
    }

    if (recipeName === "lab_qiraat_phonology") {
      const hasInput =
        (typeof s.drive_input === "string" && s.drive_input.trim().length > 0) ||
        (normalizedDriveInputs !== undefined && normalizedDriveInputs.length > 0);
      if (!hasInput) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: lab_qiraat_phonology memerlukan drive_input atau drive_inputs berisi file audio qirāʾāt dan/atau korpus teks lahajāt.`,
        };
      }

      if (params.mode !== undefined && params.mode !== null) {
        const validModes = ["audio_qiraat", "text_lahajat", "both"];
        if (typeof params.mode !== "string" || !validModes.includes(params.mode.trim().toLowerCase())) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: mode harus salah satu dari: ${validModes.join(", ")}.`,
          };
        }
      }

      if (params.riwayah_labels !== undefined && params.riwayah_labels !== null) {
        if (typeof params.riwayah_labels !== "object" || Array.isArray(params.riwayah_labels)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: riwayah_labels harus berupa objek key-value {filename: label_riwayah}.`,
          };
        }
        const entries = Object.entries(params.riwayah_labels as Record<string, unknown>);
        if (entries.length > 50) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: riwayah_labels maksimal 50 entri.`,
          };
        }
        for (const [k, v] of entries) {
          if (!k.trim() || typeof v !== "string" || !v.trim()) {
            return {
              ok: false,
              isError: true,
              error: `Stage ${i}: setiap entri riwayah_labels harus memiliki key dan nilai label string non-kosong.`,
            };
          }
        }
      }

      if (params.target_phenomena !== undefined && params.target_phenomena !== null) {
        const validPhenomena = ["imalah", "madd", "idgham", "tashil"];
        if (
          !Array.isArray(params.target_phenomena) ||
          params.target_phenomena.length === 0 ||
          params.target_phenomena.some(
            (p) => typeof p !== "string" || !validPhenomena.includes(p.trim().toLowerCase())
          )
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: target_phenomena harus array non-kosong dari: ${validPhenomena.join(", ")}.`,
          };
        }
      }

      const f0MinVal = params.f0_min !== undefined && params.f0_min !== null ? params.f0_min : 75;
      const f0MaxVal = params.f0_max !== undefined && params.f0_max !== null ? params.f0_max : 500;
      if (typeof f0MinVal !== "number" || !Number.isFinite(f0MinVal) || f0MinVal < 30 || f0MinVal > 400) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: f0_min harus angka antara 30 dan 400 Hz.`,
        };
      }
      if (typeof f0MaxVal !== "number" || !Number.isFinite(f0MaxVal) || f0MaxVal < 100 || f0MaxVal > 1200) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: f0_max harus angka antara 100 dan 1200 Hz.`,
        };
      }
      if (f0MinVal >= f0MaxVal) {
        return {
          ok: false,
          isError: true,
          error: `Stage ${i}: f0_min (${f0MinVal}) harus lebih kecil dari f0_max (${f0MaxVal}).`,
        };
      }

      if (params.max_formant_hz !== undefined && params.max_formant_hz !== null) {
        if (
          typeof params.max_formant_hz !== "number" ||
          !Number.isFinite(params.max_formant_hz) ||
          params.max_formant_hz < 3000 ||
          params.max_formant_hz > 8000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_formant_hz harus angka antara 3000 dan 8000 Hz.`,
          };
        }
      }

      if (params.reference_harakah_ms !== undefined && params.reference_harakah_ms !== null) {
        if (
          typeof params.reference_harakah_ms !== "number" ||
          !Number.isFinite(params.reference_harakah_ms) ||
          params.reference_harakah_ms < 20 ||
          params.reference_harakah_ms > 500
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: reference_harakah_ms harus angka antara 20 dan 500 ms.`,
          };
        }
      }

      if (params.tribes_filter !== undefined && params.tribes_filter !== null) {
        if (
          !Array.isArray(params.tribes_filter) ||
          params.tribes_filter.length === 0 ||
          params.tribes_filter.length > 50 ||
          params.tribes_filter.some((t) => typeof t !== "string" || !t.trim())
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: tribes_filter harus berupa array berisi 1-50 nama kabilah non-kosong.`,
          };
        }
      }

      if (params.max_passages !== undefined && params.max_passages !== null) {
        if (
          typeof params.max_passages !== "number" ||
          !Number.isInteger(params.max_passages) ||
          params.max_passages < 100 ||
          params.max_passages > 50000
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: max_passages harus bilangan bulat antara 100 dan 50000.`,
          };
        }
      }
    }

    if (recipeName === "rust_build") {
      const isSafeRelativePath = (p: string): boolean => {
        const trimmed = p.trim();
        if (!trimmed || trimmed.includes("\0")) return false;
        if (trimmed.startsWith("/") || trimmed.startsWith("\\")) return false;
        if (/^[a-zA-Z]:/.test(trimmed)) return false;
        const segments = trimmed.split(/[\\/]+/);
        if (segments.some((seg) => seg === "..")) return false;
        return true;
      };

      if (params.build_cmd !== undefined && params.build_cmd !== null) {
        if (
          typeof params.build_cmd !== "string" ||
          !params.build_cmd.trim() ||
          params.build_cmd.includes("\0")
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: build_cmd harus berupa string non-kosong yang valid.`,
          };
        }
        if (byteLen(params.build_cmd) > 16_384) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: ukuran build_cmd melebihi batas 16 KB.`,
          };
        }
      }

      if (params.binary_paths !== undefined && params.binary_paths !== null) {
        if (
          !Array.isArray(params.binary_paths) ||
          params.binary_paths.length > 50 ||
          params.binary_paths.some((p) => typeof p !== "string" || !isSafeRelativePath(p))
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: binary_paths harus berupa array berisi 0-50 path relatif aman (tanpa '/' awal atau '..').`,
          };
        }
      }

      if (params.source_subdir !== undefined && params.source_subdir !== null) {
        if (typeof params.source_subdir !== "string" || !isSafeRelativePath(params.source_subdir)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: source_subdir harus berupa path relatif aman (tanpa '/' awal atau '..').`,
          };
        }
      }

      if (params.auto_update !== undefined && params.auto_update !== null) {
        if (typeof params.auto_update !== "string") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: auto_update harus berupa string ('smart', 'force', atau 'off').`,
          };
        }
        const normUpdate = params.auto_update.trim().toLowerCase();
        if (!["smart", "force", "off"].includes(normUpdate)) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: auto_update '${String(params.auto_update)}' tidak valid. Pilihan: smart, force, off.`,
          };
        }
        params.auto_update = normUpdate;
      }

      if (params.update_cooldown_hours !== undefined && params.update_cooldown_hours !== null) {
        if (
          typeof params.update_cooldown_hours !== "number" ||
          !Number.isFinite(params.update_cooldown_hours) ||
          params.update_cooldown_hours < 0 ||
          params.update_cooldown_hours > 8760
        ) {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: update_cooldown_hours harus angka antara 0 dan 8760 jam.`,
          };
        }
      }

      if (params.save_warm_cache !== undefined && params.save_warm_cache !== null) {
        if (typeof params.save_warm_cache !== "boolean") {
          return {
            ok: false,
            isError: true,
            error: `Stage ${i}: save_warm_cache harus berupa boolean.`,
          };
        }
      }
    }

    const serializedParams = JSON.stringify(
      customCode !== undefined ? { ...params, custom_code: customCode } : params
    );
    if (byteLen(serializedParams) > MAX_PARAMS_JSON_BYTES) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: ukuran params_json melebihi batas 80 KB.`,
      };
    }

    const needsHf = computeStageNeedsHfToken({
      recipe: recipeName,
      needs_hf_token: s.needs_hf_token === true,
      params,
    });
    if (needsHf && !opts.hasHfToken) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: memerlukan HF_TOKEN (mis. pyannote diarization), namun secret HF_TOKEN belum disetel di Cloudflare Worker.`,
      };
    }

    const maxMin =
      typeof s.max_runtime_minutes === "number" ? s.max_runtime_minutes : defaultMin;
    if (isHighCostGpuProfile(effectiveGpu)) {
      highCostReasons.push(`Stage ${i} menggunakan GPU ${formatGpuProfileLabel(effectiveGpu)}`);
    }
    if (maxMin > HIGH_COST_RUNTIME_MINUTES) {
      highCostReasons.push(`Stage ${i} berdurasi maks ${maxMin} menit (> ${HIGH_COST_RUNTIME_MINUTES}m)`);
    }

    normalizedStages.push({
      name: typeof s.name === "string" && s.name.trim() ? s.name.trim() : `${jobName} #${i + 1}`,
      recipe: recipeName,
      gpu_profile: effectiveGpu,
      params,
      custom_code: customCode,
      needs_hf_token: needsHf,
      drive_input:
        typeof s.drive_input === "string"
          ? s.drive_input
          : s.drive_input === null
            ? null
            : undefined,
      drive_inputs: normalizedDriveInputs,
      output_subpath: typeof s.output_subpath === "string" ? s.output_subpath : undefined,
      max_runtime_minutes: maxMin,
    });
  }

  if (highCostReasons.length > 0 && !confirmHighCost) {
    return {
      ok: false,
      isError: false,
      requiresConfirmation: true,
      message:
        `Job ini berbiaya Compute Units tinggi (${highCostReasons.join("; ")}). ` +
        `Konfirmasikan terlebih dahulu dengan pengguna, lalu panggil ulang submit_colab_job dengan confirm_high_cost: true.`,
    };
  }

  return {
    ok: true,
    jobName,
    defaultMaxRuntimeMinutes: defaultMin,
    dependsOnJobId,
    onlyExistingLocked:
      onlyExistingLocked || normalizedStages.some((st) => st.params?._only_existing_locked === true),
    stages: normalizedStages,
  };
}
