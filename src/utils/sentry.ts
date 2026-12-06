import type { Env } from "../types";

export type SeverityLevel = "fatal" | "error" | "warning" | "log" | "info" | "debug";

export interface ParsedSentryDsn {
  dsn: string;
  envelopeUrl: string;
  publicKey: string;
  projectId: string;
}

export interface SentryCaptureOptions {
  tags?: Record<string, string>;
  extra?: Record<string, unknown>;
  request?: Request;
  fingerprint?: string[];
  fetchImpl?: typeof fetch;
}

export interface SentryDispatcher {
  env: Env;
  waitUntil: (promise: Promise<unknown>) => void;
  fetchImpl?: typeof fetch;
}

const SENSITIVE_HEADER_KEYS = new Set([
  "authorization",
  "cookie",
  "set-cookie",
  "x-job-secret",
  "x-telegram-bot-api-secret-token",
]);

const EXCEPTION_LINE_RE = /^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s*.+/;

let cachedDsnRaw: string | null = null;
let cachedDsnParsed: ParsedSentryDsn | null = null;
let defaultDispatcher: SentryDispatcher | null = null;

/** Redact path-based MCP secret (`/mcp/<secret>`) from URLs before sending to Sentry. */
export function scrubSentryUrl(url: string): string {
  return url.replace(/(\/mcp\/)([^/?#]+)/gi, "$1[REDACTED]");
}

/** Redact sensitive HTTP headers before sending request metadata to Sentry. */
export function scrubHeaders(
  headers: Record<string, string> | undefined
): Record<string, string> | undefined {
  if (!headers) return headers;
  const out: Record<string, string> = {};
  for (const [key, value] of Object.entries(headers)) {
    out[key] = SENSITIVE_HEADER_KEYS.has(key.toLowerCase()) ? "[REDACTED]" : value;
  }
  return out;
}

/** Parse a standard Sentry DSN (`https://<key>@<host>/<project_id>`) into an Envelope ingest URL. */
export function parseSentryDsn(rawDsn: string | undefined): ParsedSentryDsn | null {
  const dsn = rawDsn?.trim();
  if (!dsn) return null;
  if (dsn === cachedDsnRaw) return cachedDsnParsed;

  try {
    const parsed = new URL(dsn);
    const publicKey = parsed.username;
    const segments = parsed.pathname.split("/").filter(Boolean);
    const projectId = segments.pop();
    if (!publicKey || !projectId || !parsed.host) {
      cachedDsnRaw = dsn;
      cachedDsnParsed = null;
      return null;
    }
    const prefix = segments.length > 0 ? `/${segments.join("/")}` : "";
    const envelopeUrl = `${parsed.protocol}//${parsed.host}${prefix}/api/${projectId}/envelope/`;
    const result: ParsedSentryDsn = { dsn, envelopeUrl, publicKey, projectId };
    cachedDsnRaw = dsn;
    cachedDsnParsed = result;
    return result;
  } catch {
    cachedDsnRaw = dsn;
    cachedDsnParsed = null;
    return null;
  }
}

/** Extract a concise 1-line Sentry issue headline from multi-line logs or Python tracebacks. */
export function extractEventHeadline(message: string): string {
  const lines = message
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !/^\^+$/.test(l));
  if (lines.length === 0) return "Worker error";

  if (message.includes("Traceback (most recent call last):")) {
    for (let i = lines.length - 1; i >= 0; i--) {
      if (EXCEPTION_LINE_RE.test(lines[i]!)) {
        return lines[i]!.slice(0, 160);
      }
    }
    return lines[lines.length - 1]!.slice(0, 160);
  }

  return lines[0]!.slice(0, 160);
}

/** Normalize dynamic job/temp IDs from a headline so related errors group cleanly. */
export function normalizeSentryFingerprint(headline: string): string {
  return headline
    .replace(/\/tmp\/tmp_[A-Za-z0-9_]+/g, "/tmp/<tmp>")
    .replace(/\bjob_[A-Za-z0-9]+\b/g, "<job_id>")
    .replace(/\([A-Za-z0-9_-]{20,}\)/g, "(<drive_id>)")
    .slice(0, 160);
}

function generateEventId(): string {
  return crypto.randomUUID().replace(/-/g, "");
}

function extractRequestInfo(request: Request | undefined): Record<string, unknown> | undefined {
  if (!request) return undefined;
  const headers: Record<string, string> = {};
  request.headers.forEach((value, key) => {
    headers[key] = value;
  });
  return {
    method: request.method,
    url: scrubSentryUrl(request.url),
    headers: scrubHeaders(headers),
  };
}

/** Build a newline-delimited Sentry Envelope payload for an event. */
export function buildSentryEnvelope(
  dsnInfo: ParsedSentryDsn,
  event: Record<string, unknown>,
  nowMs = Date.now()
): string {
  const eventId = typeof event.event_id === "string" ? event.event_id : generateEventId();
  const envelopeHeader = JSON.stringify({
    event_id: eventId,
    sent_at: new Date(nowMs).toISOString(),
    dsn: dsnInfo.dsn,
  });
  const itemHeader = JSON.stringify({
    type: "event",
    content_type: "application/json",
  });
  return `${envelopeHeader}\n${itemHeader}\n${JSON.stringify({ event_id: eventId, ...event })}`;
}

async function sendSentryEvent(
  env: Env,
  event: Record<string, unknown>,
  fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
): Promise<void> {
  const dsnInfo = parseSentryDsn(env.SENTRY_DSN);
  if (!dsnInfo) return;

  const body = buildSentryEnvelope(dsnInfo, event);
  try {
    await fetchImpl(dsnInfo.envelopeUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-sentry-envelope",
        "X-Sentry-Auth": `Sentry sentry_version=7, sentry_key=${dsnInfo.publicKey}, sentry_client=colab-hub-light/1.0`,
      },
      body,
    });
  } catch {
    // Never let Sentry network failures interfere with Worker execution
  }
}

/** Send an exception event directly to Sentry via Envelope HTTP API (zero overhead when unused). */
export function captureExceptionViaEnvelope(
  env: Env,
  err: unknown,
  opts: SentryCaptureOptions = {}
): Promise<void> {
  if (!env.SENTRY_DSN?.trim()) return Promise.resolve();

  const error = err instanceof Error ? err : new Error(String(err));
  const event: Record<string, unknown> = {
    event_id: generateEventId(),
    timestamp: Date.now() / 1000,
    platform: "javascript",
    level: "error",
    release: env.CF_VERSION_METADATA?.id || undefined,
    tags: {
      component: "cloudflare-worker",
      ...(opts.tags ?? {}),
    },
    extra: {
      ...(opts.extra ?? {}),
      ...(error.stack ? { stack: error.stack } : {}),
    },
    exception: {
      values: [
        {
          type: error.name || "Error",
          value: error.message || String(err),
        },
      ],
    },
    ...(opts.fingerprint ? { fingerprint: opts.fingerprint } : {}),
    ...(opts.request ? { request: extractRequestInfo(opts.request) } : {}),
  };

  return sendSentryEvent(env, event, opts.fetchImpl);
}

/** Send an operational message/log event directly to Sentry via Envelope HTTP API. */
export function captureMessageViaEnvelope(
  env: Env,
  message: string,
  level: SeverityLevel = "error",
  opts: SentryCaptureOptions = {}
): Promise<void> {
  if (!env.SENTRY_DSN?.trim()) return Promise.resolve();

  const headline = extractEventHeadline(message);
  const tags = opts.tags ?? {};
  const extra: Record<string, unknown> = { ...(opts.extra ?? {}) };
  if (headline !== message) {
    extra.full_message = message;
  }

  const event: Record<string, unknown> = {
    event_id: generateEventId(),
    timestamp: Date.now() / 1000,
    platform: "javascript",
    level,
    release: env.CF_VERSION_METADATA?.id || undefined,
    message: headline,
    tags: {
      component: "cloudflare-worker",
      ...tags,
    },
    ...(Object.keys(extra).length > 0 ? { extra } : {}),
    fingerprint: opts.fingerprint ?? [
      tags.source ?? "worker",
      tags.recipe ?? "none",
      normalizeSentryFingerprint(headline),
    ],
    ...(opts.request ? { request: extractRequestInfo(opts.request) } : {}),
  };

  return sendSentryEvent(env, event, opts.fetchImpl);
}

/**
 * Configure the Durable Object's default Sentry dispatcher so internal helpers
 * (`OrchestratorCore`, `appendJobLog`) can report errors via `ctx.waitUntil`
 * without `AsyncLocalStorage`. Pass `null` to reset (e.g. in tests).
 */
export function setDefaultSentryDispatcher(dispatcher: SentryDispatcher | null): void {
  defaultDispatcher = dispatcher;
}

/** Capture an exception to Sentry when a dispatcher is active (safe no-op in unit tests). */
export function reportWorkerError(
  err: unknown,
  tags: Record<string, string> = {},
  extra: Record<string, unknown> = {}
): void {
  if (!defaultDispatcher) return;
  const { env, waitUntil, fetchImpl } = defaultDispatcher;
  if (!env.SENTRY_DSN?.trim()) return;
  waitUntil(captureExceptionViaEnvelope(env, err, { tags, extra, fetchImpl }));
}

/** Capture an operational message/log event to Sentry when a dispatcher is active. */
export function reportWorkerEvent(
  message: string,
  level: SeverityLevel = "error",
  tags: Record<string, string> = {},
  extra: Record<string, unknown> = {}
): void {
  if (!defaultDispatcher) return;
  const { env, waitUntil, fetchImpl } = defaultDispatcher;
  if (!env.SENTRY_DSN?.trim()) return;
  waitUntil(captureMessageViaEnvelope(env, message, level, { tags, extra, fetchImpl }));
}
