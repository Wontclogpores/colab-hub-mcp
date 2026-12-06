import { describe, it, expect, afterEach } from "vitest";
import {
  captureExceptionViaEnvelope,
  captureMessageViaEnvelope,
  extractEventHeadline,
  normalizeSentryFingerprint,
  parseSentryDsn,
  reportWorkerError,
  reportWorkerEvent,
  scrubHeaders,
  scrubSentryUrl,
  setDefaultSentryDispatcher,
} from "../src/utils/sentry";
import { buildBootstrapPython } from "../src/colab/bootstrap";
import { OrchestratorCore, PRUNE_INTERVAL_MS } from "../src/do/orchestrator";
import { initSchema } from "../src/do/schema";
import { createMockSqlStorage } from "./helpers/sqlite_do";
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

describe("Lightweight Sentry Envelope Reporter", () => {
  afterEach(() => {
    setDefaultSentryDispatcher(null);
  });

  it("parses valid Sentry DSNs and rejects empty or malformed values", () => {
    expect(parseSentryDsn(undefined)).toBeNull();
    expect(parseSentryDsn("   ")).toBeNull();
    expect(parseSentryDsn("not-a-url")).toBeNull();
    expect(parseSentryDsn("https://o1.ingest.sentry.io/123")).toBeNull();

    expect(parseSentryDsn("https://abc123@o4512.ingest.de.sentry.io/451255")).toEqual({
      dsn: "https://abc123@o4512.ingest.de.sentry.io/451255",
      envelopeUrl: "https://o4512.ingest.de.sentry.io/api/451255/envelope/",
      publicKey: "abc123",
      projectId: "451255",
    });
  });

  it("scrubs /mcp/<secret> from URLs and redacts sensitive headers", () => {
    expect(scrubSentryUrl("https://worker.example.com/mcp/super-secret-123?foo=1")).toBe(
      "https://worker.example.com/mcp/[REDACTED]?foo=1"
    );
    expect(scrubSentryUrl("https://worker.example.com/health")).toBe(
      "https://worker.example.com/health"
    );

    const headers = scrubHeaders({
      Authorization: "Bearer secret_tok",
      "X-Job-Secret": "job_sec_123",
      "X-Telegram-Bot-Api-Secret-Token": "tg_sec",
      "Content-Type": "application/json",
    });
    expect(headers).toEqual({
      Authorization: "[REDACTED]",
      "X-Job-Secret": "[REDACTED]",
      "X-Telegram-Bot-Api-Secret-Token": "[REDACTED]",
      "Content-Type": "application/json",
    });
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

  it("does zero outbound fetches when SENTRY_DSN is not configured", async () => {
    const calls: string[] = [];
    const mockFetch: typeof fetch = async (input) => {
      calls.push(String(input));
      return new Response("ok", { status: 200 });
    };

    await captureExceptionViaEnvelope(makeMinEnv(), new Error("boom"), { fetchImpl: mockFetch });
    await captureMessageViaEnvelope(makeMinEnv(), "msg", "error", { fetchImpl: mockFetch });
    expect(calls).toHaveLength(0);
  });

  it("sends scrubbed Sentry Envelope for exceptions with release, tags, and redacted request", async () => {
    const sent: Array<{ url: string; init?: RequestInit }> = [];
    const mockFetch: typeof fetch = async (input, init) => {
      sent.push({ url: String(input), init });
      return new Response("{}", { status: 200 });
    };

    const env = makeMinEnv({
      SENTRY_DSN: "https://pub123@o1.ingest.de.sentry.io/999",
      CF_VERSION_METADATA: { id: "ver-62" },
    });
    const req = new Request("https://worker.example.com/mcp/my_secret_path", {
      method: "POST",
      headers: {
        authorization: "Bearer topsecret",
        "x-job-secret": "job_sec_123",
        "content-type": "application/json",
      },
    });

    await captureExceptionViaEnvelope(env, new TypeError("bad input"), {
      request: req,
      tags: { entrypoint: "stateless" },
      extra: { job_id: "job_42" },
      fetchImpl: mockFetch,
    });

    expect(sent).toHaveLength(1);
    expect(sent[0]!.url).toBe("https://o1.ingest.de.sentry.io/api/999/envelope/");
    const headers = sent[0]!.init?.headers as Record<string, string>;
    expect(headers["Content-Type"]).toBe("application/x-sentry-envelope");
    expect(headers["X-Sentry-Auth"]).toContain("sentry_key=pub123");

    const lines = String(sent[0]!.init?.body).split("\n");
    expect(lines).toHaveLength(3);
    const envHeader = JSON.parse(lines[0]!);
    const itemHeader = JSON.parse(lines[1]!);
    const payload = JSON.parse(lines[2]!);

    expect(envHeader.dsn).toBe("https://pub123@o1.ingest.de.sentry.io/999");
    expect(itemHeader).toEqual({ type: "event", content_type: "application/json" });
    expect(payload.release).toBe("ver-62");
    expect(payload.tags).toEqual({ component: "cloudflare-worker", entrypoint: "stateless" });
    expect(payload.exception.values[0]).toEqual({ type: "TypeError", value: "bad input" });
    expect(payload.request.url).toBe("https://worker.example.com/mcp/[REDACTED]");
    expect(payload.request.headers.authorization).toBe("[REDACTED]");
    expect(payload.request.headers["x-job-secret"]).toBe("[REDACTED]");
    expect(payload.request.headers["content-type"]).toBe("application/json");
  });

  it("dispatches reportWorkerError and reportWorkerEvent via waitUntil with clean fingerprint", async () => {
    const sentBodies: string[] = [];
    const pending: Promise<unknown>[] = [];
    const mockFetch: typeof fetch = async (_input, init) => {
      sentBodies.push(String(init?.body ?? ""));
      return new Response("{}", { status: 200 });
    };

    const env = makeMinEnv({ SENTRY_DSN: "https://pub123@o1.ingest.sentry.io/77" });
    setDefaultSentryDispatcher({
      env,
      waitUntil: (p) => pending.push(p),
      fetchImpl: mockFetch,
    });

    reportWorkerError(new Error("drive failed"), { stage: "ensure_drive_folders" });
    reportWorkerEvent(
      "Traceback (most recent call last):\nRuntimeError: Gagal job_abc123",
      "error",
      { source: "colab-webhook", recipe: "ocr_pdf_to_drive" }
    );

    await Promise.all(pending);
    expect(sentBodies).toHaveLength(2);

    const msgPayload = JSON.parse(sentBodies[1]!.split("\n")[2]!);
    expect(msgPayload.message).toBe("RuntimeError: Gagal job_abc123");
    expect(msgPayload.extra.full_message).toContain("Traceback (most recent call last):");
    expect(msgPayload.fingerprint).toEqual([
      "colab-webhook",
      "ocr_pdf_to_drive",
      "RuntimeError: Gagal <job_id>",
    ]);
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

describe("OrchestratorCore pruneStorage throttling", () => {
  it("runs pruneStorage at most once per 6 hours across warm ticks and cold wakes", async () => {
    const store = createMockSqlStorage();
    initSchema(store.sql);

    let now = 1_700_000_000_000;
    const makeCore = () =>
      new OrchestratorCore(
        makeMinEnv(),
        store.sql,
        store.tx,
        { setAlarm: () => {}, deleteAlarm: () => {} },
        "https://worker.example.com",
        async () => new Response("{}", { status: 200 }),
        () => now
      );

    // Seed expired tg_action before first alarm tick
    store.sql.exec(
      `INSERT INTO tg_actions (token, action_type, payload_json, one_time, expires_at, created_at)
       VALUES ('a1', 'test', '{}', 0, ?, ?)`,
      now - 1_000,
      now - 2_000
    );

    const core1 = makeCore();
    await core1.runAlarmTick();

    // First tick pruned a1 and persisted last_prune_at
    expect(store.sql.exec(`SELECT token FROM tg_actions`).toArray()).toHaveLength(0);
    const saved1 = store.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'last_prune_at'`)
      .toArray()[0];
    expect(Number(saved1?.value)).toBe(now);

    // Insert another expired tg_action 2 minutes later; warm tick should skip pruneStorage
    now += 120_000;
    store.sql.exec(
      `INSERT INTO tg_actions (token, action_type, payload_json, one_time, expires_at, created_at)
       VALUES ('a2', 'test', '{}', 0, ?, ?)`,
      now - 1_000,
      now - 2_000
    );
    await core1.runAlarmTick();
    expect(store.sql.exec(`SELECT token FROM tg_actions`).toArray()).toHaveLength(1);

    // Cold-woken OrchestratorCore within 6h should also skip pruneStorage via tg_state
    now += 120_000;
    const core2 = makeCore();
    await core2.runAlarmTick();
    expect(store.sql.exec(`SELECT token FROM tg_actions`).toArray()).toHaveLength(1);

    // After 6 hours, pruneStorage runs again and cleans a2
    now += PRUNE_INTERVAL_MS;
    await core2.runAlarmTick();
    expect(store.sql.exec(`SELECT token FROM tg_actions`).toArray()).toHaveLength(0);
  });
});
