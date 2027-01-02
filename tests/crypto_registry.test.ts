import { describe, it, expect } from "vitest";
import {
  timingSafeEqualStr,
  sha256Hex,
  randomBase62,
  signReauthUrl,
  verifyReauthSignature,
} from "../src/utils/crypto";
import {
  listCapabilities,
  getRecipe,
  inferRecipeFromFilename,
} from "../src/recipes/registry";
import { validateAndNormalizeSubmission } from "../src/recipes/validator";
import { OPPORTUNISTIC_HF_TOKEN_RECIPES, shouldInjectHfTokenForJob } from "../src/do/orchestrator";

describe("crypto utilities", () => {
  it("compares equal and different-length strings in constant time without throwing", async () => {
    expect(await timingSafeEqualStr("secret-123", "secret-123")).toBe(true);
    expect(await timingSafeEqualStr("secret-123", "short")).toBe(false);
    expect(await timingSafeEqualStr("", "non-empty")).toBe(false);
  });

  it("signs and verifies 1-click HMAC re-auth URLs and rejects expired/tampered links", async () => {
    const now = 1_700_000_000_000;
    const url = new URL(await signReauthUrl("https://hub.example.workers.dev", "adm-sec", 3600, now));
    const exp = url.searchParams.get("exp")!;
    const sig = url.searchParams.get("sig")!;
    expect(url.pathname).toBe("/auth/google");
    expect(await verifyReauthSignature(exp, sig, "adm-sec", now + 1000)).toBe(true);
    expect(await verifyReauthSignature(exp, sig, "adm-sec", now + 3_601_000)).toBe(false);
    expect(await verifyReauthSignature(exp, sig + "x", "adm-sec", now + 1000)).toBe(false);
  });

  it("generates 10-char base62 tokens and SHA-256 hex digests", async () => {
    const tok = randomBase62(10);
    expect(tok).toMatch(/^[0-9A-Za-z]{10}$/);
    expect(await sha256Hex("abc")).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
  });
});

describe("4-Zone recipe registry", () => {
  it("lists all 29 recipes across 4 zones with all 29/29 recipes runnable", () => {
    const all = listCapabilities();
    expect(all.recipes).toHaveLength(29);
    expect(all.recipes.filter((r) => r.runnable)).toHaveLength(29);
    expect(getRecipe("query_semantic_index")?.runnable).toBe(true);
    expect(getRecipe("query_semantic_index")?.quick_runnable).toBe(false);
    expect(getRecipe("lab_tashkil_pipeline")?.runnable).toBe(true);
    expect(getRecipe("lab_text_alignment")?.runnable).toBe(true);
    expect(getRecipe("lab_turats_network")?.runnable).toBe(true);
    expect(getRecipe("lab_diachronic_lexicon")?.runnable).toBe(true);
    expect(getRecipe("lab_diachronic_lexicon")?.quick_runnable).toBe(false);
    expect(getRecipe("lab_nahwu_syntax_profiler")?.runnable).toBe(true);
    expect(getRecipe("lab_vllm_linguistic_miner")?.runnable).toBe(true);
    expect(getRecipe("lab_vllm_linguistic_miner")?.quick_runnable).toBe(false);
    expect(getRecipe("lab_balaghah_rhetoric")?.runnable).toBe(true);
    expect(getRecipe("lab_comparative_semitic")?.runnable).toBe(true);
    expect(getRecipe("lab_comparative_semitic")?.quick_runnable).toBe(false);
    expect(getRecipe("lab_comparative_semitic")?.recommended_profiles).toEqual([
      "l4",
      "l4_highmem",
      "t4",
      "t4_highmem",
      "g4",
      "cpu",
    ]);
    expect(getRecipe("lab_tahqiq_stemma")?.runnable).toBe(true);
    expect(getRecipe("lab_tahqiq_stemma")?.quick_runnable).toBe(false);
    expect(getRecipe("lab_tahqiq_stemma")?.default_gpu_profile).toBe("cpu");
    expect(getRecipe("lab_tahqiq_stemma")?.recommended_profiles).toEqual([
      "cpu",
      "cpu_highram",
      "t4",
      "l4",
      "a100",
    ]);
    expect(getRecipe("lab_qiraat_phonology")?.runnable).toBe(true);
    expect(getRecipe("lab_qiraat_phonology")?.default_gpu_profile).toBe("t4");
    expect(getRecipe("lab_qiraat_phonology")?.recommended_profiles).toEqual([
      "t4",
      "t4_highmem",
      "l4",
      "l4_highmem",
      "cpu",
    ]);
    expect(getRecipe("merge_corpora")?.runnable).toBe(true);
    expect(getRecipe("merge_corpora")?.default_gpu_profile).toBe("cpu");
    const bulk = getRecipe("shamela_bulk_export");
    expect(bulk?.params_schema.source).toContain("turath_mcp");
    expect(bulk?.params_schema.source).toContain("shamela_mcp");
    expect(bulk?.params_schema.source).not.toContain("openiti");
    const boot = getRecipe("bootstrap_hub");
    expect(boot?.params_schema.fetch_openiti_meta).toBeUndefined();
    expect(getRecipe("merge_corpora")?.recommended_profiles).toContain("l4");
    expect(getRecipe("obsidian_vault_builder")?.runnable).toBe(true);
    expect(getRecipe("data_crunch")?.runnable).toBe(true);
    expect(getRecipe("publish_document")?.runnable).toBe(true);
    expect(getRecipe("lab_morphology_semantics")?.runnable).toBe(true);
    expect(getRecipe("lab_acoustic_phonetics")?.runnable).toBe(true);
    expect(getRecipe("lab_arudh_stylometry")?.runnable).toBe(true);
    expect(getRecipe("media_restore_upscale")?.runnable).toBe(true);
    expect(getRecipe("hyperframes_render")?.runnable).toBe(true);
    expect(getRecipe("hyperframes_render")?.zone).toBe("media");
    expect(getRecipe("hyperframes_render")?.default_gpu_profile).toBe("l4");
    expect(getRecipe("hyperframes_render")?.recommended_profiles).toEqual([
      "l4",
      "l4_highmem",
      "t4_highmem",
      "g4",
      "a100",
      "cpu_highram",
    ]);
    expect(OPPORTUNISTIC_HF_TOKEN_RECIPES.has("hyperframes_render")).toBe(true);
    expect(OPPORTUNISTIC_HF_TOKEN_RECIPES.has("rust_build")).toBe(false);
    expect(getRecipe("rust_build")?.runnable).toBe(true);
    expect(getRecipe("rust_build")?.zone).toBe("ai");
    expect(getRecipe("rust_build")?.wave).toBe(2);
    expect(getRecipe("rust_build")?.quick_runnable).toBe(false);
    expect(getRecipe("rust_build")?.default_gpu_profile).toBe("cpu_highram");
    expect(getRecipe("rust_build")?.recommended_profiles).toEqual(["cpu_highram", "cpu"]);
    expect(getRecipe("finetune_model")?.runnable).toBe(true);
    expect(getRecipe("video_multimodal_intel")?.runnable).toBe(true);
    expect(getRecipe("video_multimodal_intel")?.default_gpu_profile).toBe("l4");
    expect(getRecipe("video_multimodal_intel")?.recommended_profiles).toEqual([
      "t4",
      "t4_highmem",
      "l4",
      "l4_highmem",
      "g4",
      "a100",
      "a100_highmem",
    ]);
    expect(all.recipes.filter((r) => r.wave === 1).map((r) => r.name).sort()).toEqual([
      "audio_lecture_pipeline",
      "bootstrap_hub",
      "custom_script",
      "download_to_drive",
      "ocr_pdf_to_drive",
      "shamela_bulk_export",
    ]);
    expect(listCapabilities("turats").recipes.length).toBe(16);
    expect(getRecipe("ocr_pdf_to_drive")?.default_gpu_profile).toBe("l4");
  });

  it("infers recipe and GPU profile from Inbox filenames and folder mimeTypes", () => {
    expect(inferRecipeFromFilename("kitab.pdf", "application/pdf")).toEqual({
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    expect(inferRecipeFromFilename("kajian.mp3", "audio/mpeg")).toEqual({
      recipe: "audio_lecture_pipeline",
      gpu_profile: "t4",
    });
    expect(inferRecipeFromFilename("dataset.parquet", "application/octet-stream")).toEqual({
      recipe: "data_crunch",
      gpu_profile: "cpu_highram",
    });
    expect(inferRecipeFromFilename("shamela.bok", "application/octet-stream")).toEqual({
      recipe: "shamela_bulk_export",
      gpu_profile: "cpu",
    });
    expect(inferRecipeFromFilename("scans_dir", "application/vnd.google-apps.folder")).toEqual({
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    expect(inferRecipeFromFilename("paper.md", "text/markdown")).toEqual({
      recipe: "publish_document",
      gpu_profile: "cpu",
    });
    expect(inferRecipeFromFilename("thesis.tex", "application/x-tex")).toEqual({
      recipe: "publish_document",
      gpu_profile: "cpu",
    });
    expect(inferRecipeFromFilename("manuscript.typ", "text/plain")).toEqual({
      recipe: "publish_document",
      gpu_profile: "cpu",
    });
    expect(inferRecipeFromFilename("chapter.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")).toEqual({
      recipe: "publish_document",
      gpu_profile: "cpu",
    });
  });

  it("marks param-required recipes as quick_runnable: false", () => {
    for (const name of [
      "custom_script",
      "download_to_drive",
      "finetune_model",
      "bootstrap_hub",
      "video_multimodal_intel",
      "query_semantic_index",
      "lab_diachronic_lexicon",
      "lab_comparative_semitic",
      "lab_tahqiq_stemma",
      "rust_build",
    ]) {
      expect(getRecipe(name)?.quick_runnable).toBe(false);
    }
    expect(getRecipe("ocr_pdf_to_drive")?.quick_runnable).not.toBe(false);
    expect(getRecipe("data_crunch")?.quick_runnable).not.toBe(false);
  });

  it("validates Turats Batch A params and keeps HF allowlist isolated from custom_script", () => {
    const badQuery = validateAndNormalizeSubmission(
      { recipe: "query_semantic_index", params: { queries: [] } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badQuery.ok).toBe(false);

    const okQuery = validateAndNormalizeSubmission(
      { recipe: "query_semantic_index", params: { queries: ["البلاغة"], top_k: 10, use_reranker: true } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(okQuery.ok).toBe(true);

    const badTashkil = validateAndNormalizeSubmission(
      { recipe: "lab_tashkil_pipeline", params: { engine: "invalid_engine" } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badTashkil.ok).toBe(false);

    const badAlign = validateAndNormalizeSubmission(
      { recipe: "lab_text_alignment", params: { min_ngram_jaccard: 1.5 } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badAlign.ok).toBe(false);

    const badNet = validateAndNormalizeSubmission(
      { recipe: "lab_turats_network", params: { min_edge_weight: 0 } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badNet.ok).toBe(false);

    const badMejaE = validateAndNormalizeSubmission(
      { recipe: "lab_diachronic_lexicon", params: { target_terms: [] } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badMejaE.ok).toBe(false);

    const badMejaEGroup = validateAndNormalizeSubmission(
      { recipe: "lab_diachronic_lexicon", params: { target_terms: ["عشق"], group_by: "author" } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badMejaEGroup.ok).toBe(false);

    const okMejaE = validateAndNormalizeSubmission(
      {
        recipe: "lab_diachronic_lexicon",
        params: { target_terms: ["عشق", "حبب", "هوى"], group_by: "century", min_cluster_size: 5 },
      },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(okMejaE.ok).toBe(true);

    const badMejaG = validateAndNormalizeSubmission(
      { recipe: "lab_nahwu_syntax_profiler", params: { extract_constructions: ["invalid_rule"] } },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(badMejaG.ok).toBe(false);

    const okMejaG = validateAndNormalizeSubmission(
      {
        recipe: "lab_nahwu_syntax_profiler",
        params: { max_sentences_per_book: 2000, group_by: "author", extract_constructions: ["syart", "taqdim"] },
      },
      { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
    );
    expect(okMejaG.ok).toBe(true);

    for (const name of [
      "query_semantic_index",
      "lab_tashkil_pipeline",
      "lab_text_alignment",
      "lab_turats_network",
      "lab_diachronic_lexicon",
      "lab_nahwu_syntax_profiler",
      "lab_comparative_semitic",
      "lab_tahqiq_stemma",
      "lab_qiraat_phonology",
    ]) {
      expect(OPPORTUNISTIC_HF_TOKEN_RECIPES.has(name)).toBe(true);
      expect(shouldInjectHfTokenForJob({ recipe: name, needs_hf_token: 0 })).toBe(true);
    }
    expect(OPPORTUNISTIC_HF_TOKEN_RECIPES.has("custom_script")).toBe(false);
    expect(shouldInjectHfTokenForJob({ recipe: "custom_script", needs_hf_token: 0 })).toBe(false);
  });
});
