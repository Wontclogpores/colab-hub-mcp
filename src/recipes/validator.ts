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
  return (
    input.needs_hf_token === true ||
    input.params?.needs_hf_token === true ||
    ((input.recipe === "audio_lecture_pipeline" || input.recipe === "video_multimodal_intel") &&
      input.params?.diarize === true)
  );
}

export type SubmissionValidationResult =
  | {
      ok: true;
      jobName: string;
      defaultMaxRuntimeMinutes: number;
      dependsOnJobId: string | null;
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
    const rawGpu =
      explicitGpu ??
      (opts.defaultGpuPref && opts.defaultGpuPref !== "auto"
        ? opts.defaultGpuPref
        : def.default_gpu_profile);
    if (!isValidGpuProfile(rawGpu)) {
      return {
        ok: false,
        isError: true,
        error: `Stage ${i}: gpu_profile '${rawGpu}' tidak valid. Pilihan: ${GPU_PROFILES.join(", ")}.`,
      };
    }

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
    if (isHighCostGpuProfile(rawGpu)) {
      highCostReasons.push(`Stage ${i} menggunakan GPU ${formatGpuProfileLabel(rawGpu)}`);
    }
    if (maxMin > HIGH_COST_RUNTIME_MINUTES) {
      highCostReasons.push(`Stage ${i} berdurasi maks ${maxMin} menit (> ${HIGH_COST_RUNTIME_MINUTES}m)`);
    }

    normalizedStages.push({
      name: typeof s.name === "string" && s.name.trim() ? s.name.trim() : `${jobName} #${i + 1}`,
      recipe: recipeName,
      gpu_profile: rawGpu,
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
    stages: normalizedStages,
  };
}
