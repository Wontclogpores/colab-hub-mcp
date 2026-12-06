import {
  captureException,
  captureMessage,
  consoleLoggingIntegration,
  isEnabled,
  withScope,
  type CloudflareOptions,
  type SeverityLevel,
} from "@sentry/cloudflare";
import type { Env } from "../types";

const SENSITIVE_HEADER_KEYS = new Set([
  "authorization",
  "cookie",
  "set-cookie",
  "x-job-secret",
  "x-telegram-bot-api-secret-token",
]);

/** Redact path-based MCP secret (`/mcp/<secret>`) from URLs before sending to Sentry. */
export function scrubSentryUrl(url: string): string {
  return url.replace(/(\/mcp\/)([^/?#]+)/gi, "$1[REDACTED]");
}

function scrubHeaders(headers: Record<string, string> | undefined): Record<string, string> | undefined {
  if (!headers) return headers;
  const out: Record<string, string> = {};
  for (const [key, value] of Object.entries(headers)) {
    out[key] = SENSITIVE_HEADER_KEYS.has(key.toLowerCase()) ? "[REDACTED]" : value;
  }
  return out;
}

/** Build shared Sentry options for both the Cloudflare Worker entrypoint and Durable Objects. */
export function buildCloudflareSentryOptions(env: Env): CloudflareOptions {
  const dsn = env.SENTRY_DSN?.trim() || undefined;
  return {
    dsn,
    release: env.CF_VERSION_METADATA?.id || undefined,
    tracesSampleRate: 0.2,
    attachStacktrace: false,
    integrations: [consoleLoggingIntegration({ levels: ["warn", "error"] })],
    initialScope: {
      tags: {
        component: "cloudflare-worker",
      },
    },
    beforeSend(event) {
      if (event.request?.url) {
        event.request.url = scrubSentryUrl(event.request.url);
      }
      if (event.request?.headers) {
        event.request.headers = scrubHeaders(event.request.headers);
      }
      if (event.breadcrumbs) {
        for (const bc of event.breadcrumbs) {
          if (typeof bc.data?.url === "string") {
            bc.data.url = scrubSentryUrl(bc.data.url);
          }
        }
      }
      return event;
    },
  };
}

const EXCEPTION_LINE_RE = /^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s*.+/;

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

/** Capture an exception to Sentry when initialized (safe no-op in unit tests). */
export function reportWorkerError(
  err: unknown,
  tags: Record<string, string> = {},
  extra: Record<string, unknown> = {}
): void {
  if (!isEnabled()) return;
  withScope((scope) => {
    for (const [k, v] of Object.entries(tags)) scope.setTag(k, v);
    for (const [k, v] of Object.entries(extra)) scope.setExtra(k, v);
    captureException(err instanceof Error ? err : new Error(String(err)));
  });
}

/** Capture an operational message/log event to Sentry when initialized. */
export function reportWorkerEvent(
  message: string,
  level: SeverityLevel = "error",
  tags: Record<string, string> = {},
  extra: Record<string, unknown> = {}
): void {
  if (!isEnabled()) return;
  const headline = extractEventHeadline(message);
  withScope((scope) => {
    for (const [k, v] of Object.entries(tags)) scope.setTag(k, v);
    for (const [k, v] of Object.entries(extra)) scope.setExtra(k, v);
    if (headline !== message) {
      scope.setExtra("full_message", message);
    }
    scope.setFingerprint([
      tags.source ?? "worker",
      tags.recipe ?? "none",
      normalizeSentryFingerprint(headline),
    ]);
    captureMessage(headline, level);
  });
}
