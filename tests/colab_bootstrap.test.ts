import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { ColabClient } from "../src/colab/client";
import { buildBootstrapPython, type BootstrapConfig } from "../src/colab/bootstrap";

const BASE_NOW = 1_700_000_000_000;

describe("Official Colab MCP JSON-RPC client", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("caches list_runtime_specs for 1 hour, maps aliases, and falls back to static profiles on error", async () => {
    let calls = 0;
    const mockFetch: typeof fetch = async () => {
      calls++;
      return new Response(
        JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          result: {
            content: [
              {
                type: "text",
                text: JSON.stringify({
                  specs: [
                    { variant: "DEFAULT", accelerator: "NONE", shape: "STANDARD" },
                    { variant: "DEFAULT", accelerator: "NONE", shape: "HIGHMEM" },
                    { variant: "GPU", accelerator: "NVIDIA_TESLA_T4", shape: "STANDARD" },
                    { variant: "GPU", accelerator: "NVIDIA_L4", shape: "HIGHMEM" },
                    { variant: "GPU", accelerator: "NVIDIA_A100_80GB", shape: "HIGHMEM" },
                  ],
                }),
              },
            ],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const client = new ColabClient(mockFetch);
    const first = await client.listRuntimeSpecs("at_1", store.sql, { nowMs: BASE_NOW });
    const second = await client.listRuntimeSpecs("at_1", store.sql, { nowMs: BASE_NOW + 60_000 });
    expect(calls).toBe(1);
    expect(first.stale).toBe(false);
    expect(second.specs.length).toBe(5);

    const t4Spec = await client.resolveRuntimeSpec("t4", "at_1", store.sql, BASE_NOW + 60_000);
    expect(t4Spec.ok).toBe(true);
    if (t4Spec.ok) expect(JSON.stringify(t4Spec.spec)).toContain("T4");

    // Fallback when cold and Colab returns HTML 502
    const freshStore = createMockSqlStorage();
    initSchema(freshStore.sql);
    const failClient = new ColabClient(async () => new Response("<html>502</html>", { status: 502 }));
    const fallback = await failClient.listRuntimeSpecs("at_1", freshStore.sql, { nowMs: BASE_NOW });
    expect(fallback.stale).toBe(true);
    expect(fallback.available_profiles).toEqual([
      "cpu",
      "cpu_highram",
      "t4",
      "t4_highmem",
      "l4",
      "l4_highmem",
      "g4",
      "a100",
      "a100_highmem",
    ]);
  });

  it("treats delete_runtime 404/NOT_FOUND as deleted, 401 as auth_expired, and 502/503 as retryable_error", async () => {
    const c404 = new ColabClient(async () => new Response("Not Found", { status: 404 }));
    expect(await c404.deleteRuntime("at_1", "runtimes/r1")).toBe("deleted");

    const cRpcNotFound = new ColabClient(async () =>
      new Response(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: { code: -32000, message: "NOT_FOUND: runtime gone" } }),
        { status: 200 }
      )
    );
    expect(await cRpcNotFound.deleteRuntime("at_1", "runtimes/r1")).toBe("deleted");

    const c401 = new ColabClient(async () => new Response("Unauthorized", { status: 401 }));
    expect(await c401.deleteRuntime("at_1", "runtimes/r1")).toBe("auth_expired");

    const c502 = new ColabClient(async () => new Response("<html>502 Bad Gateway</html>", { status: 502 }));
    expect(await c502.deleteRuntime("at_1", "runtimes/r1")).toBe("retryable_error");
  });

  it("aborts execute_code cleanly when timeoutMs expires", async () => {
    const slowClient = new ColabClient(async (_input, init) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
      });
    });

    const res = await slowClient.executeCode("at_1", "runtimes/r1", "print(1)", 40);
    expect(res.ok).toBe(false);
    expect(res.timedOut).toBe(true);
  });

  it("matches live Google Colab MCP nested runtimeSpecs, create_runtime, execute_code, and delete_runtime wire payloads", async () => {
    const calls: Array<{ name: string; arguments: Record<string, unknown> }> = [];
    const liveMockFetch: typeof fetch = async (_input, init) => {
      const rpc = JSON.parse(String(init?.body)) as {
        id: number;
        params: { name: string; arguments: Record<string, unknown> };
      };
      calls.push({ name: rpc.params.name, arguments: rpc.params.arguments });

      if (rpc.params.name === "list_runtime_specs") {
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: rpc.id,
            result: {
              content: [
                {
                  type: "text",
                  text: JSON.stringify({
                    runtimeSpecs: [
                      { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
                      { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_HIGHMEM" } },
                      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
                      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_HIGHMEM" } },
                      { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" } },
                    ],
                  }),
                },
              ],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (rpc.params.name === "create_runtime") {
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: rpc.id,
            result: {
              content: [{ type: "text", text: JSON.stringify({ runtime: { name: "runtimes/r-live-1" } }) }],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      return new Response(
        JSON.stringify({
          jsonrpc: "2.0",
          id: rpc.id,
          result: { content: [{ type: "text", text: "BOOTSTRAP_OK" }] },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const client = new ColabClient(liveMockFetch);
    const resolved = await client.resolveRuntimeSpec("t4", "at_live", store.sql, BASE_NOW);
    expect(resolved.ok).toBe(true);
    if (!resolved.ok) return;
    expect(resolved.spec).toEqual({
      variant: "VARIANT_GPU",
      accelerator: "T4",
      shape: "SHAPE_STANDARD",
    });

    const created = await client.createRuntime("at_live", resolved.spec, "req-uuid-1");
    expect(created).toEqual({ ok: true, runtimeName: "runtimes/r-live-1" });

    const exec = await client.executeCode("at_live", "runtimes/r-live-1", "print('BOOTSTRAP_OK')");
    expect(exec.ok).toBe(true);

    const del = await client.deleteRuntime("at_live", "runtimes/r-live-1");
    expect(del).toBe("deleted");

    const createCall = calls.find((c) => c.name === "create_runtime");
    expect(createCall?.arguments).toEqual({
      runtime: {
        runtimeSpec: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" },
      },
      requestId: "req-uuid-1",
    });

    const execCall = calls.find((c) => c.name === "execute_code");
    expect(execCall?.arguments).toEqual({
      runtime: "runtimes/r-live-1",
      code: "print('BOOTSTRAP_OK')",
    });
    expect(execCall?.arguments).not.toHaveProperty("name");

    const delCall = calls.find((c) => c.name === "delete_runtime");
    expect(delCall?.arguments).toEqual({
      name: "runtimes/r-live-1",
      allowMissing: true,
    });
  });

  it("prefers SHAPE_STANDARD for t4 when Google Colab lists T4 SHAPE_HIGHMEM first, and skips ineligible specs", async () => {
    const liveOrderFetch: typeof fetch = async (_input, init) => {
      const rpc = JSON.parse(String(init?.body)) as { id: number };
      return new Response(
        JSON.stringify({
          jsonrpc: "2.0",
          id: rpc.id,
          result: {
            content: [
              {
                type: "text",
                text: JSON.stringify({
                  runtimeSpecs: [
                    { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_HIGHMEM" } },
                    { eligible: true, key: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" } },
                    { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_HIGHMEM" } },
                    { key: { variant: "VARIANT_GPU", accelerator: "H100", shape: "SHAPE_STANDARD" } },
                    { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" } },
                    { eligible: true, key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" } },
                  ],
                }),
              },
            ],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const client = new ColabClient(liveOrderFetch);
    const resolved = await client.resolveRuntimeSpec("t4", "at_live", store.sql, BASE_NOW);
    expect(resolved.ok).toBe(true);
    if (!resolved.ok) return;
    expect(resolved.spec).toEqual({
      variant: "VARIANT_GPU",
      accelerator: "T4",
      shape: "SHAPE_STANDARD",
    });

    const resolvedT4Hm = await client.resolveRuntimeSpec("t4_highmem", "at_live", store.sql, BASE_NOW);
    expect(resolvedT4Hm.ok).toBe(true);
    if (resolvedT4Hm.ok) {
      expect(resolvedT4Hm.spec).toEqual({
        variant: "VARIANT_GPU",
        accelerator: "T4",
        shape: "SHAPE_HIGHMEM",
      });
    }

    // l4_highmem is unavailable when Colab only offers L4 SHAPE_STANDARD
    const resolvedL4Hm = await client.resolveRuntimeSpec("l4_highmem", "at_live", store.sql, BASE_NOW);
    expect(resolvedL4Hm.ok).toBe(false);
  });
});

describe("Base64 detached bootstrap generator", () => {
  it("base64-encodes Arabic/LaTeX/triple-quote custom_code safely and scrubs GITHUB_TOKEN before spawn", () => {
    const cfg: BootstrapConfig = {
      job_id: "job_test1",
      job_secret: "raw_secret_xyz",
      worker_base_url: "https://hub.example.workers.dev",
      recipe: "custom_script",
      params: {
        title: 'كتاب "الخصائص" \\textbf{عربي}',
        custom_code: 'x = """triple quotes \\n عربي"""\nprint(x)',
      },
      drive_input: "inbox/test.pdf",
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

    const py = buildBootstrapPython(cfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
      githubToken: "ghp_super_secret_token",
    });

    // Extract base64 string from bootstrap and verify UTF-8 round-trip
    const m = py.match(/_CFG_B64\s*=\s*"([A-Za-z0-9+/=]+)"/);
    expect(m?.[1]).toBeTruthy();
    const decodedJson = Buffer.from(m![1]!, "base64").toString("utf-8");
    const parsed = JSON.parse(decodedJson) as BootstrapConfig;
    expect(parsed.params.custom_code).toBe(cfg.params.custom_code);
    expect(parsed.params.title).toBe(cfg.params.title);
    expect(decodedJson).not.toContain("ghp_super_secret_token");

    // GITHUB_TOKEN used in memory with GitHub REST API fallback and deleted BEFORE subprocess.Popen
    const delIdx = py.indexOf("del _gh_tok");
    const popenIdx = py.indexOf("subprocess.Popen");
    expect(delIdx).toBeGreaterThan(-1);
    expect(popenIdx).toBeGreaterThan(delIdx);
    expect(py).toContain("https://api.github.com/repos/");
    expect(py).toContain("application/vnd.github.raw+json");
    expect(py).toContain("recipes/custom_script.py");
    expect(py).toContain("start_new_session=True");
  });

  it("downloads runner/reporting.py and dynamic per-recipe constraints file", () => {
    const cfg: BootstrapConfig = {
      job_id: "job_w2",
      job_secret: "sec",
      worker_base_url: "https://hub.example.workers.dev",
      recipe: "data_crunch",
      params: {},
      drive_input: "inbox/data.csv",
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

    const py = buildBootstrapPython(cfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
    });

    expect(py).toContain("_dl('runner/reporting.py', '/tmp/colab_hub/runner/reporting.py')");
    expect(py).toContain("_dl('runner/corpus_loader.py', '/tmp/colab_hub/runner/corpus_loader.py')");
    expect(py).toContain("_dl('runner/arabic_text.py', '/tmp/colab_hub/runner/arabic_text.py')");
    expect(py).toContain("_dl('runner/corpus_utils.py', '/tmp/colab_hub/runner/corpus_utils.py')");
    expect(py).toContain("_dl('runner/plot_utils.py', '/tmp/colab_hub/runner/plot_utils.py')");
    expect(py).toContain(
      "_dl('recipes/constraints/data_crunch.txt', '/tmp/colab_hub/recipes/constraints/data_crunch.txt', optional=True)"
    );
    expect(py).toContain("recipes/constraints/common.txt");
    expect(py).toContain("recipes/constraints/ocr.txt");
    expect(py).toContain("recipes/constraints/audio.txt");
  });

  it("downloads separate video_multimodal_omni.txt constraints only when visual_mode is 'omni'", () => {
    const baseCfg: BootstrapConfig = {
      job_id: "job_omni",
      job_secret: "sec",
      worker_base_url: "https://hub.example.workers.dev",
      recipe: "video_multimodal_intel",
      params: { visual_mode: "omni" },
      drive_input: "inbox/video.mp4",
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

    const pyOmni = buildBootstrapPython(baseCfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
    });
    expect(pyOmni).toContain(
      "_dl('recipes/constraints/video_multimodal_omni.txt', '/tmp/colab_hub/recipes/constraints/video_multimodal_omni.txt', optional=True)"
    );

    const pyHybrid = buildBootstrapPython(
      { ...baseCfg, params: { visual_mode: "hybrid" } },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyHybrid).not.toContain("video_multimodal_omni.txt");
    expect(pyHybrid).toContain("_dl('runner/workers/video_audio_worker.py', '/tmp/colab_hub/runner/workers/video_audio_worker.py')");
    expect(pyHybrid).toContain("_dl('runner/workers/video_vision_worker.py', '/tmp/colab_hub/runner/workers/video_vision_worker.py')");
    expect(pyHybrid).toContain("_dl('runner/workers/video_omni_worker.py', '/tmp/colab_hub/runner/workers/video_omni_worker.py')");

    // Non-video recipes must NOT download video workers
    const pyOther = buildBootstrapPython(
      { ...baseCfg, recipe: "ocr_pdf_to_drive", params: {} },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyOther).not.toContain("runner/workers/video_");

    // obsidian_vault_builder must download its runner helper modules
    const pyObs = buildBootstrapPython(
      { ...baseCfg, recipe: "obsidian_vault_builder", params: { vault_name: "V" } },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyObs).toContain("_dl('runner/obsidian_ingest.py', '/tmp/colab_hub/runner/obsidian_ingest.py')");
    expect(pyObs).toContain("_dl('runner/obsidian_semantics.py', '/tmp/colab_hub/runner/obsidian_semantics.py')");
    expect(pyObs).toContain("_dl('runner/obsidian_render.py', '/tmp/colab_hub/runner/obsidian_render.py')");
    expect(pyOther).not.toContain("runner/obsidian_");

    // hyperframes_render must download runner/node_env.py and runner/workers/fireredtts3_worker.py
    const pyHf = buildBootstrapPython(
      { ...baseCfg, recipe: "hyperframes_render", params: { project_id: "demo_video", mode: "snapshot_qa" } },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyHf).toContain("_dl('runner/node_env.py', '/tmp/colab_hub/runner/node_env.py')");
    expect(pyHf).toContain("_dl('runner/workers/fireredtts3_worker.py', '/tmp/colab_hub/runner/workers/fireredtts3_worker.py')");
    expect(pyOther).not.toContain("runner/node_env.py");
    expect(pyOther).not.toContain("fireredtts3_worker.py");

    // bootstrap_hub must also download runner/node_env.py for hyperframes_env warming
    const pyBoot = buildBootstrapPython(
      { ...baseCfg, recipe: "bootstrap_hub", params: { warm_caches: ["hyperframes_env"] } },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyBoot).toContain("_dl('runner/node_env.py', '/tmp/colab_hub/runner/node_env.py')");

    // t4 profile sets OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2
    const pyT4 = buildBootstrapPython(
      { ...baseCfg, recipe: "lab_comparative_semitic", params: {}, gpu_profile: "t4" },
      { recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main" }
    );
    expect(pyT4).toContain("os.environ['OMP_NUM_THREADS'] = '2'");
    expect(pyT4).toContain("os.environ['MKL_NUM_THREADS'] = '2'");

    // Patch V3.1B: bootstrap includes fcntl.flock and /tmp/colab_runner.job_id idempotency guard
    expect(pyT4).toContain("/tmp/colab_bootstrap.lock");
    expect(pyT4).toContain("fcntl.flock");
    expect(pyT4).toContain("/tmp/colab_runner.job_id");
    expect(pyT4).toContain("_same_job_alive");
  });

  it("resolves latest commit SHA and adds cache-busting query/headers for raw.githubusercontent.com fetches", () => {
    const cfg: BootstrapConfig = {
      job_id: "job_fresh_sha_1",
      job_secret: "sec",
      worker_base_url: "https://hub.example.workers.dev",
      recipe: "download_to_drive",
      params: {},
      drive_input: null,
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
      max_runtime_sec: 1800,
      cache_hf_to_drive: true,
      recipe_repo_raw_url: "https://raw.githubusercontent.com/o/r/main",
    };

    const pyNoGh = buildBootstrapPython(cfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
    });
    expect(pyNoGh).toContain("_CB = \"job_fresh_sha_1\"");
    expect(pyNoGh).toContain("application/vnd.github.sha");
    expect(pyNoGh).toContain("/commits/{_bref}");
    expect(pyNoGh).toContain("?cb={_CB}");
    expect(pyNoGh).toContain("'Cache-Control': 'no-cache'");

    const pyWithGh = buildBootstrapPython(cfg, {
      recipeRepoRawUrl: "https://raw.githubusercontent.com/o/r/main",
      githubToken: "ghp_test_token_123",
    });
    expect(pyWithGh).toContain("application/vnd.github.sha");
    expect(pyWithGh).toContain("?cb={_CB}");
    expect(pyWithGh).toContain("del _gh_tok");
    // Per-job config isolation, stale config sweep, per-job cwd, and log pruning for reused CPU/GPU VMs
    expect(pyNoGh).toContain("_cfg_path = '/tmp/job_config_job_fresh_sha_1.json'");
    expect(pyNoGh).toContain("COLAB_HUB_JOB_CONFIG");
    expect(pyNoGh).toContain("_job_cwd = '/tmp/colab_hub_jobs/job_fresh_sha_1'");
    expect(pyNoGh).toContain("cwd=_job_cwd");
    expect(pyNoGh).toContain("_old_logs[:-20]");
  });
});
