import { describe, it, expect } from "vitest";
import {
  buildCloudflareSentryOptions,
  extractEventHeadline,
  normalizeSentryFingerprint,
  scrubSentryUrl,
} from "../src/utils/sentry";
import { buildBootstrapPython } from "../src/colab/bootstrap";
import type { Env } from "../src/types";

function makeMinEnv(overrides: Partial<Env> = {}): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "adm_sec",
    GOOGLE_CLIENT_ID: "cid",
    GOOGLE_CLIENT_SECRET: "csec",
    TELEGRAM_BOT_TOKEN: "tbt",
    TELEGRAM_CHAT_ID: "tcid",
    TELEGRAM_WEBHOOK_SECRET: "tws",
    RECIPE_REPO_RAW_URL: "https://example.com/repo",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
    ...overrides,
  };
}

describe("Sentry configuration", () => {
  it("scrubs /mcp/<secret> from URLs", () => {
    expect(scrubSentryUrl("https://worker.example.com/mcp/super-secret-123?foo=1")).toBe(
      "https://worker.example.com/mcp/[REDACTED]?foo=1"
    );
    expect(scrubSentryUrl("https://worker.example.com/health")).toBe(
      "https://worker.example.com/health"
    );
  });

  it("disables Cloudflare Sentry cleanly when SENTRY_DSN is not set and sets attachStacktrace=false", () => {
    const opts = buildCloudflareSentryOptions(makeMinEnv());
    expect(opts.dsn).toBeUndefined();
    expect(opts.attachStacktrace).toBe(false);
  });

  it("extracts concise error headlines and normalizes transient IDs for Sentry grouping", () => {
    const tb = [
      "Traceback (most recent call last):",
      '  File "/tmp/colab_hub/runner/colab_runner.py", line 499, in run_job',
      "    mod.run(ctx)",
      '  File "/tmp/tmp_ocfdeup/custom_job.py", line 98, in <module>',
      '    raise RuntimeError("Gagal mengunduh")',
      "RuntimeError: Gagal mengunduh file utama hulwani_md (1SxqpmgsROG14hCgAwISunSt0XpWUox2t)",
    ].join("\n");
    const headline = extractEventHeadline(tb);
    expect(headline).toBe(
      "RuntimeError: Gagal mengunduh file utama hulwani_md (1SxqpmgsROG14hCgAwISunSt0XpWUox2t)"
    );
    expect(normalizeSentryFingerprint(headline)).toBe(
      "RuntimeError: Gagal mengunduh file utama hulwani_md (<drive_id>)"
    );
    expect(extractEventHeadline("Bootstrap execute_code gagal: Colab MCP request timed out")).toBe(
      "Bootstrap execute_code gagal: Colab MCP request timed out"
    );
  });

  it("redacts sensitive headers and MCP URLs in beforeSend", async () => {
    const opts = buildCloudflareSentryOptions(
      makeMinEnv({ SENTRY_DSN: "https://abc@o1.ingest.sentry.io/1" })
    );
    expect(opts.dsn).toBe("https://abc@o1.ingest.sentry.io/1");
    const scrubbed = await opts.beforeSend?.(
      {
        type: undefined,
        request: {
          url: "https://worker.example.com/mcp/my_secret_path",
          headers: {
            authorization: "Bearer secret_tok",
            "x-job-secret": "job_sec_123",
            "content-type": "application/json",
          },
        },
        breadcrumbs: [
          { data: { url: "https://worker.example.com/mcp/another_secret" } },
        ],
      },
      {}
    );
    expect(scrubbed?.request?.url).toBe("https://worker.example.com/mcp/[REDACTED]");
    expect(scrubbed?.request?.headers?.authorization).toBe("[REDACTED]");
    expect(scrubbed?.request?.headers?.["x-job-secret"]).toBe("[REDACTED]");
    expect(scrubbed?.request?.headers?.["content-type"]).toBe("application/json");
    expect(scrubbed?.breadcrumbs?.[0]?.data?.url).toBe(
      "https://worker.example.com/mcp/[REDACTED]"
    );
  });

  it("emits sentry-sdk install in bootstrap only when sentry_dsn is provided", () => {
    const baseCfg = {
      job_id: "job_1",
      job_secret: "sec_1",
      worker_base_url: "https://worker.example.com",
      recipe: "ocr_pdf",
      params: {},
      drive_input: null,
      drive_folder_ids: {
        root: "r",
        inbox: "i",
        outputs: "o",
        cache: "c",
        corpora: "co",
        models: "m",
        custom_modules: "cm",
        job_output: "jo",
      },
      resume_from_checkpoint: false,
      max_runtime_sec: 3600,
      cache_hf_to_drive: true,
      recipe_repo_raw_url: "https://example.com/repo",
    };

    const withoutSentry = buildBootstrapPython(baseCfg, {
      recipeRepoRawUrl: "https://example.com/repo",
    });
    expect(withoutSentry).not.toContain("sentry-sdk");

    const withSentry = buildBootstrapPython(
      { ...baseCfg, sentry_dsn: "https://py@o1.ingest.sentry.io/2" },
      { recipeRepoRawUrl: "https://example.com/repo" }
    );
    expect(withSentry).toContain("import sentry_sdk");
    expect(withSentry).toContain("'sentry-sdk'");
  });
});
