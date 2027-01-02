import { describe, it, expect } from "vitest";
import { getRecipe } from "../src/recipes/registry";
import { validateAndNormalizeSubmission } from "../src/recipes/validator";
import { getNextFallbackProfile, isCpuFriendlyRecipe } from "../src/do/compute_prefs";
import { buildBootstrapPython, type BootstrapConfig } from "../src/colab/bootstrap";
import { MCP_TOOLS } from "../src/mcp/handler";

describe("Waraqa Arabic OCR Integration (Zero-Reconnect)", () => {
  it("exposes waraqa and nuqta in registry with default_gpu_profile 'l4' and cpu recommendations", () => {
    const ocr = getRecipe("ocr_pdf_to_drive");
    expect(ocr).toBeDefined();
    expect(ocr!.default_gpu_profile).toBe("l4");
    expect(ocr!.recommended_profiles).toEqual([
      "l4",
      "l4_highmem",
      "t4",
      "t4_highmem",
      "cpu",
      "cpu_highram",
      "g4",
    ]);
    expect(ocr!.params_schema.engine).toContain("nuqta");
    expect(ocr!.params_schema.engine).toContain("waraqa");
    expect(ocr!.params_schema.workers).toBeDefined();
    expect(ocr!.params_schema.page_breaks).toBeDefined();
    expect(ocr!.params_schema.outputs).toContain("docx");
    expect(ocr!.params_schema.outputs).toContain("jsonl");
    expect(ocr!.params_schema.outputs).toContain("html");

    const boot = getRecipe("bootstrap_hub");
    expect(boot?.params_schema.warm_caches).toContain("waraqa");
  });

  it("applies Smart Auto-CPU routing for waraqa while preserving explicit gpu_profile, defaultGpuPref, and surya default", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    // Top-level recipe_params with engine='waraqa' -> auto routes to 'cpu'
    const autoCpu = validateAndNormalizeSubmission(
      {
        name: "OCR Kitab Waraqa",
        recipe: "ocr_pdf_to_drive",
        recipe_params: {
          engine: "WARAQA",
          workers: 6,
          page_breaks: true,
          outputs: ["markdown", "searchable_pdf", "docx", "epub", "jsonl", "html"],
        },
      },
      opts
    );
    expect(autoCpu.ok).toBe(true);
    if (autoCpu.ok) {
      expect(autoCpu.stages[0]!.gpu_profile).toBe("cpu");
      expect(autoCpu.stages[0]!.params?.engine).toBe("waraqa");
      expect(autoCpu.stages[0]!.params?.workers).toBe(6);
    }

    // Multi-stage pipeline with engine='waraqa' -> auto routes stage 0 to 'cpu'
    const multiStage = validateAndNormalizeSubmission(
      {
        name: "Waraqa -> Obsidian",
        stages: [
          { name: "OCR", recipe: "ocr_pdf_to_drive", params: { engine: "waraqa" } },
          {
            name: "Vault",
            recipe: "obsidian_vault_builder",
            drive_input: "$STAGE_0",
            params: { mode: "new", vault_name: "Kitab" },
          },
        ],
      },
      { ...opts, defaultGpuPref: "auto" }
    );
    expect(multiStage.ok).toBe(true);
    if (multiStage.ok) {
      expect(multiStage.stages[0]!.gpu_profile).toBe("cpu");
    }

    // Explicit gpu_profile='l4' is respected even when engine='waraqa'
    const explicitL4 = validateAndNormalizeSubmission(
      {
        name: "Waraqa on Locked L4",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "l4",
        recipe_params: { engine: "waraqa" },
      },
      opts
    );
    expect(explicitL4.ok).toBe(true);
    if (explicitL4.ok) {
      expect(explicitL4.stages[0]!.gpu_profile).toBe("l4");
    }

    // Explicit non-auto Telegram defaultGpuPref is respected
    const prefT4 = validateAndNormalizeSubmission(
      {
        name: "Waraqa with global pref",
        recipe: "ocr_pdf_to_drive",
        recipe_params: { engine: "waraqa" },
      },
      { ...opts, defaultGpuPref: "t4" }
    );
    expect(prefT4.ok).toBe(true);
    if (prefT4.ok) {
      expect(prefT4.stages[0]!.gpu_profile).toBe("t4");
    }

    // Default engine / nuqta routes to 'l4' GPU
    const nuqtaDefault = validateAndNormalizeSubmission(
      {
        name: "Nuqta OCR",
        recipe: "ocr_pdf_to_drive",
        recipe_params: { engine: "nuqta" },
      },
      opts
    );
    expect(nuqtaDefault.ok).toBe(true);
    if (nuqtaDefault.ok) {
      expect(nuqtaDefault.stages[0]!.gpu_profile).toBe("l4");
    }
  });

  it("rejects invalid ocr_pdf_to_drive engine, workers, page_breaks, and outputs params", () => {
    const opts = { defaultMaxRuntimeMinutes: 90, hasHfToken: false };

    const badEngine = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "invalid_engine" } },
      opts
    );
    expect(badEngine.ok).toBe(false);
    expect(badEngine.ok === false && badEngine.isError && badEngine.error).toContain("engine");

    const badWorkersHigh = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "waraqa", workers: 99 } },
      opts
    );
    expect(badWorkersHigh.ok).toBe(false);

    const badWorkersFloat = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "waraqa", workers: 2.5 } },
      opts
    );
    expect(badWorkersFloat.ok).toBe(false);

    const badPageBreaks = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "waraqa", page_breaks: "yes" } },
      opts
    );
    expect(badPageBreaks.ok).toBe(false);

    const badOutputs = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "waraqa", outputs: ["rtf"] } },
      opts
    );
    expect(badOutputs.ok).toBe(false);

    const badKrakenModel = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "kraken", kraken_model: "   " } },
      opts
    );
    expect(badKrakenModel.ok).toBe(false);

    const okKrakenModel = validateAndNormalizeSubmission(
      { recipe: "ocr_pdf_to_drive", recipe_params: { engine: "kraken", kraken_model: "10.5281/zenodo.10592716" } },
      opts
    );
    expect(okKrakenModel.ok).toBe(true);
  });

  it("keeps smart_gpu fallback engine-aware for ocr_pdf_to_drive", () => {
    expect(isCpuFriendlyRecipe("ocr_pdf_to_drive")).toBe(false);
    expect(isCpuFriendlyRecipe("ocr_pdf_to_drive", { engine: "surya" })).toBe(false);
    expect(isCpuFriendlyRecipe("ocr_pdf_to_drive", { engine: "waraqa" })).toBe(true);

    expect(getNextFallbackProfile("t4", "ocr_pdf_to_drive", "smart_gpu")).toBeNull();
    expect(
      getNextFallbackProfile("t4", "ocr_pdf_to_drive", "smart_gpu", undefined, { engine: "waraqa" })
    ).toBe("cpu_highram");
  });

  it("downloads optional ocr_waraqa.txt constraints in bootstrap for ocr_pdf_to_drive and bootstrap_hub only", () => {
    const baseCfg: BootstrapConfig = {
      job_id: "job_waraqa",
      job_secret: "sec",
      worker_base_url: "https://hub.example.workers.dev",
      recipe: "ocr_pdf_to_drive",
      params: { engine: "waraqa" },
      drive_input: "inbox/kitab.pdf",
      drive_folder_ids: {
        root: "f_root",
        inbox: "f_inbox",
        outputs: "f_out",
        cache: "f_cache",
        corpora: "f_corp",
        models: "f_mod",
        custom_modules: "f_cmod",
        job_output: "f_job",
      },
      resume_from_checkpoint: false,
      max_runtime_sec: 5400,
      cache_hf_to_drive: true,
      recipe_repo_raw_url: "https://raw.githubusercontent.com/o/r/main",
    };

    const pyOcr = buildBootstrapPython(baseCfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
    });
    expect(pyOcr).toContain(
      "_dl('recipes/constraints/ocr_waraqa.txt', '/tmp/colab_hub/recipes/constraints/ocr_waraqa.txt', optional=True)"
    );

    const pyBoot = buildBootstrapPython(
      { ...baseCfg, recipe: "bootstrap_hub", params: { warm_caches: ["waraqa"] } },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyBoot).toContain(
      "_dl('recipes/constraints/ocr_waraqa.txt', '/tmp/colab_hub/recipes/constraints/ocr_waraqa.txt', optional=True)"
    );

    const pyOther = buildBootstrapPython(
      { ...baseCfg, recipe: "data_crunch", params: {} },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyOther).not.toContain("recipes/constraints/ocr_waraqa.txt");
  });

  it("enforces Zero-Reconnect Hard Gate: MCP_TOOLS has no hardcoded OCR engine enums", () => {
    expect(MCP_TOOLS).toHaveLength(14);
    const submitTool = MCP_TOOLS.find((t) => t.name === "submit_colab_job")!;
    const submitProps = submitTool.inputSchema.properties as Record<string, unknown>;
    expect(submitProps.recipe).toEqual({ type: "string" });
    expect(submitProps.recipe_params).toEqual({ type: "object" });
    expect(JSON.stringify(MCP_TOOLS)).not.toContain("waraqa");
  });
});
