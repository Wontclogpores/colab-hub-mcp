import { DurableObject } from "cloudflare:workers";
import { instrumentDurableObjectWithSentry } from "@sentry/cloudflare";
import type { Env, SqlStorageLike } from "../types";
import { buildCloudflareSentryOptions } from "../utils/sentry";
import { initSchema } from "./schema";
import { OrchestratorCore } from "./orchestrator";
import type { ColabWebhookPayload } from "./state";

class JobOrchestratorDOBase extends DurableObject<Env> {
  private readonly core: OrchestratorCore;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    const sql = ctx.storage.sql as unknown as SqlStorageLike;
    initSchema(sql);
    this.core = new OrchestratorCore(
      env,
      sql,
      (fn) => ctx.storage.transactionSync(fn),
      {
        setAlarm: (t) => ctx.storage.setAlarm(t),
        deleteAlarm: () => ctx.storage.deleteAlarm(),
      },
      ""
    );
  }

  override async alarm(): Promise<void> {
    await this.core.runAlarmTick();
  }

  override async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    this.core.setBaseUrl(url.origin);

    if (url.pathname === "/internal/mcp-tool" && request.method === "POST") {
      const body = (await request.json()) as { name: string; arguments: Record<string, unknown> };
      const res = await this.core.callMcpTool(body.name, body.arguments ?? {});
      return new Response(JSON.stringify(res), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.pathname === "/api/telegram/webhook" && request.method === "POST") {
      return this.core.handleTelegram(request);
    }

    if (url.pathname === "/auth/google" && request.method === "GET") {
      return this.core.handleOAuthStart(request);
    }

    if (url.pathname === "/auth/google/callback" && request.method === "GET") {
      return this.core.handleOAuthCallback(request);
    }

    if (url.pathname === "/admin/telegram/setup" && request.method === "POST") {
      return this.core.handleAdminSetup(request);
    }

    if (url.pathname === "/admin/auth-link" && request.method === "POST") {
      return this.core.handleAdminAuthLink(request);
    }

    const jobWhMatch = url.pathname.match(/^\/api\/jobs\/([^/]+)\/webhook$/);
    if (jobWhMatch?.[1] && request.method === "POST") {
      let payload: ColabWebhookPayload;
      try {
        payload = (await request.json()) as ColabWebhookPayload;
      } catch {
        return new Response(JSON.stringify({ error: "invalid_json" }), { status: 400 });
      }
      return this.core.handleColabWebhook(
        jobWhMatch[1],
        request.headers.get("X-Job-Secret"),
        payload
      );
    }

    const jobTokMatch = url.pathname.match(/^\/api\/jobs\/([^/]+)\/tokens$/);
    if (jobTokMatch?.[1] && request.method === "POST") {
      return this.core.handleTokenBroker(
        jobTokMatch[1],
        request.headers.get("X-Job-Secret")
      );
    }

    return new Response("Not Found", { status: 404 });
  }
}

export const JobOrchestratorDO = instrumentDurableObjectWithSentry(
  buildCloudflareSentryOptions,
  JobOrchestratorDOBase
);
