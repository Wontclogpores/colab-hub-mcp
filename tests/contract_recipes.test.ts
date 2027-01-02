import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { RECIPES } from "../src/recipes/registry";
import { MCP_TOOLS } from "../src/mcp/handler";
import { GPU_PROFILES } from "../src/types";

const REPO_ROOT = path.resolve(__dirname, "..");
const RECIPES_DIR = path.join(REPO_ROOT, "recipes");
// Keys consumed by Orchestrator/Validator (src/recipes/validator.ts & src/do/state.ts)
// before the Python recipe runs:
const ORCHESTRATOR_HANDLED_PARAMS = new Set(["needs_hf_token"]);

function parsePythonRecipeMeta(source: string): Record<string, unknown> {
  const match = source.match(/RECIPE_META\s*=\s*\{([\s\S]*?)\n\}/);
  if (!match) {
    throw new Error("RECIPE_META dict not found");
  }
  const block = match[1]!;
  const meta: Record<string, unknown> = {};
  for (const line of block.split(/\r?\n/)) {
    const kv = line.match(/^\s*"([a-zA-Z0-9_]+)"\s*:\s*(.+?)\s*,?\s*$/);
    if (!kv) continue;
    const key = kv[1]!;
    const rawVal = kv[2]!.trim();
    if (rawVal.startsWith('"') && rawVal.endsWith('"')) {
      meta[key] = rawVal.slice(1, -1);
    } else if (rawVal.startsWith("'") && rawVal.endsWith("'")) {
      meta[key] = rawVal.slice(1, -1);
    } else if (/^\d+$/.test(rawVal)) {
      meta[key] = Number(rawVal);
    } else if (rawVal === "True" || rawVal === "False") {
      meta[key] = rawVal === "True";
    }
  }
  return meta;
}

function extractPythonParamsKeys(source: string): string[] {
  const keys = new Set<string>();
  // Match ctx.params.get("key"), params.get("key"), ctx.params["key"], params["key"]
  const getRe = /\b(?:ctx\.)?params\.get\(\s*["']([a-zA-Z0-9_]+)["']/g;
  const idxRe = /\b(?:ctx\.)?params\[\s*["']([a-zA-Z0-9_]+)["']\s*\]/g;
  for (const m of source.matchAll(getRe)) {
    keys.add(m[1]!);
  }
  for (const m of source.matchAll(idxRe)) {
    keys.add(m[1]!);
  }
  return Array.from(keys).sort();
}

describe("Cross-Layer Recipe & MCP Schema Contract Tests", () => {
  it("keeps 1:1 parity between RECIPES registry and recipes/*.py files", () => {
    const pyFiles = fs
      .readdirSync(RECIPES_DIR, { withFileTypes: true })
      .filter((d) => d.isFile() && d.name.endsWith(".py") && d.name !== "__init__.py")
      .map((d) => d.name.replace(/\.py$/, ""))
      .sort();

    const tsNames = RECIPES.map((r) => r.name).sort();
    expect(pyFiles).toEqual(tsNames);
  });

  it("matches RECIPE_META (name, zone, wave, default_gpu_profile) and params_schema 100% between TS and Python", () => {
    for (const recipe of RECIPES) {
      const pyPath = path.join(RECIPES_DIR, `${recipe.name}.py`);
      const source = fs.readFileSync(pyPath, "utf8");
      const pyMeta = parsePythonRecipeMeta(source);

      expect(pyMeta.name, `${recipe.name}.py RECIPE_META.name`).toBe(recipe.name);
      expect(pyMeta.zone, `${recipe.name}.py RECIPE_META.zone`).toBe(recipe.zone);
      expect(pyMeta.wave, `${recipe.name}.py RECIPE_META.wave`).toBe(recipe.wave);
      expect(pyMeta.default_gpu_profile, `${recipe.name}.py RECIPE_META.default_gpu_profile`).toBe(
        recipe.default_gpu_profile
      );

      const pyKeys = extractPythonParamsKeys(source);
      const tsKeys = Object.keys(recipe.params_schema)
        .filter((k) => !ORCHESTRATOR_HANDLED_PARAMS.has(k))
        .sort();
      expect(pyKeys, `${recipe.name} TS params_schema <-> Python params keys mismatch`).toEqual(tsKeys);
    }
  });

  it("enforces Meja H (lab_comparative_semitic) contract, constraints file, and recommended profiles", () => {
    const mejaH = RECIPES.find((r) => r.name === "lab_comparative_semitic");
    expect(mejaH).toBeDefined();
    expect(mejaH!.zone).toBe("turats");
    expect(mejaH!.wave).toBe(2);
    expect(mejaH!.runnable).toBe(true);
    expect(mejaH!.default_gpu_profile).toBe("l4");
    expect(mejaH!.recommended_profiles).toEqual(["l4", "l4_highmem", "t4", "t4_highmem", "g4", "cpu"]);
    expect(Object.keys(mejaH!.params_schema).sort()).toEqual([
      "embedding_model",
      "languages",
      "max_corpus_entries",
      "mode",
      "n_permutations",
      "needs_hf_token",
      "target_roots",
    ]);
    const constraintPath = path.join(RECIPES_DIR, "constraints", "lab_comparative_semitic.txt");
    expect(fs.existsSync(constraintPath)).toBe(true);
    expect(fs.readFileSync(constraintPath, "utf8")).toContain("panphon");
  });

  it("enforces Meja I (lab_tahqiq_stemma) contract, constraints file, and recommended profiles", () => {
    const mejaI = RECIPES.find((r) => r.name === "lab_tahqiq_stemma");
    expect(mejaI).toBeDefined();
    expect(mejaI!.zone).toBe("turats");
    expect(mejaI!.wave).toBe(2);
    expect(mejaI!.runnable).toBe(true);
    expect(mejaI!.default_gpu_profile).toBe("cpu");
    expect(mejaI!.recommended_profiles).toEqual(["cpu", "cpu_highram", "t4", "l4", "a100"]);
    expect(Object.keys(mejaI!.params_schema).sort()).toEqual([
      "base_witness",
      "enable_llm_ocr_cleanup",
      "export_apparatus_format",
      "max_sections",
      "needs_hf_token",
      "normalize_orthography",
      "preprocess_markup",
      "witness_labels",
    ]);
    const constraintPath = path.join(RECIPES_DIR, "constraints", "lab_tahqiq_stemma.txt");
    expect(fs.existsSync(constraintPath)).toBe(true);
    const constraintTxt = fs.readFileSync(constraintPath, "utf8");
    expect(constraintTxt).toContain("scipy");
    expect(constraintTxt).toContain("networkx");
    expect(constraintTxt).toContain("rapidfuzz");
  });

  it("enforces Meja J (lab_qiraat_phonology) contract, constraints file, and recommended profiles", () => {
    const mejaJ = RECIPES.find((r) => r.name === "lab_qiraat_phonology");
    expect(mejaJ).toBeDefined();
    expect(mejaJ!.zone).toBe("turats");
    expect(mejaJ!.wave).toBe(2);
    expect(mejaJ!.runnable).toBe(true);
    expect(mejaJ!.default_gpu_profile).toBe("t4");
    expect(mejaJ!.recommended_profiles).toEqual(["t4", "t4_highmem", "l4", "l4_highmem", "cpu"]);
    expect(Object.keys(mejaJ!.params_schema).sort()).toEqual([
      "asr_model",
      "f0_max",
      "f0_min",
      "max_formant_hz",
      "max_passages",
      "mode",
      "needs_hf_token",
      "reference_harakah_ms",
      "riwayah_labels",
      "target_phenomena",
      "tribes_filter",
    ]);
    const constraintPath = path.join(RECIPES_DIR, "constraints", "lab_qiraat_phonology.txt");
    expect(fs.existsSync(constraintPath)).toBe(true);
    const constraintTxt = fs.readFileSync(constraintPath, "utf8");
    expect(constraintTxt).toContain("praat-parselmouth");
    expect(constraintTxt).toContain("librosa");
    expect(constraintTxt).toContain("soundfile");
    expect(constraintTxt).toContain("transformers");
  });

  it("enforces rust_build contract (strict CPU-only profiles & 6-param schema)", () => {
    const rustBuild = RECIPES.find((r) => r.name === "rust_build");
    expect(rustBuild).toBeDefined();
    expect(rustBuild!.zone).toBe("ai");
    expect(rustBuild!.wave).toBe(2);
    expect(rustBuild!.runnable).toBe(true);
    expect(rustBuild!.quick_runnable).toBe(false);
    expect(rustBuild!.default_gpu_profile).toBe("cpu_highram");
    expect(rustBuild!.recommended_profiles).toEqual(["cpu_highram", "cpu"]);
    expect(Object.keys(rustBuild!.params_schema).sort()).toEqual([
      "auto_update",
      "binary_paths",
      "build_cmd",
      "save_warm_cache",
      "source_subdir",
      "update_cooldown_hours",
    ]);
  });

  it("keeps MCP_TOOLS submit_colab_job schema aligned with GPU_PROFILES and OrchestratorCore tools", () => {
    const toolNames = MCP_TOOLS.map((t) => t.name).sort();
    expect(toolNames).toEqual([
      "control_job",
      "get_job_logs",
      "get_job_status",
      "list_caches",
      "list_capabilities",
      "list_drive_files",
      "list_gpu_profiles",
      "lock_runtime",
      "prune_caches",
      "read_drive_artifact",
      "read_job_summary",
      "release_runtime",
      "run_quick_cell",
      "submit_colab_job",
    ]);

    const submitTool = MCP_TOOLS.find((t) => t.name === "submit_colab_job")!;
    const props = submitTool.inputSchema.properties as {
      gpu_profile: { enum: string[] };
      stages: {
        maxItems: number;
        items: { properties: { gpu_profile: { enum: string[] } } };
      };
    };

    expect(props.gpu_profile.enum).toEqual([...GPU_PROFILES]);
    expect(props.stages.items.properties.gpu_profile.enum).toEqual([...GPU_PROFILES]);
    expect(props.stages.maxItems).toBe(5);
  });
});
