import type { Env } from "./types";
import { timingSafeEqualStr } from "./utils/crypto";
import { handleMcpRequest, type McpToolExecutor } from "./mcp/handler";
import { listCapabilities } from "./recipes/registry";
import type { McpToolResult } from "./do/orchestrator";

interface OrchestratorRpcStub extends DurableObjectStub {
  callMcpTool?: (
    name: string,
    args: Record<string, unknown>,
    origin?: string
  ) => Promise<McpToolResult>;
}

function getOwnerStub(env: Env): OrchestratorRpcStub {
  const id = env.ORCHESTRATOR.idFromName("owner");
  return env.ORCHESTRATOR.get(id) as OrchestratorRpcStub;
}

async function verifyAdminBearer(req: Request, env: Env): Promise<boolean> {
  const auth = req.headers.get("Authorization") ?? "";
  if (!auth.startsWith("Bearer ")) return false;
  const tok = auth.slice(7).trim();
  if (!tok) return false;
  return timingSafeEqualStr(tok, env.ADMIN_SECRET);
}

export async function handleWorkerFetch(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);

  if (url.pathname === "/health" && request.method === "GET") {
    return new Response(
      JSON.stringify({ ok: true, service: "colab-hub-mcp", version: "1.0.0" }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  }

  // Streamable HTTP MCP routes: /mcp/<secret> OR /mcp (Bearer)
  if (url.pathname === "/mcp" || url.pathname.startsWith("/mcp/")) {
    let pathSecret: string | undefined;
    if (url.pathname.startsWith("/mcp/")) {
      try {
        pathSecret = decodeURIComponent(url.pathname.slice(5));
      } catch {
        return new Response(JSON.stringify({ error: "Unauthorized" }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        });
      }
    }
    const executor: McpToolExecutor = {
      async callMcpTool(name, args): Promise<McpToolResult> {
        // Pure static metadata — serve directly from stateless Worker without waking DO
        if (name === "list_capabilities") {
          const zone = typeof args.zone === "string" ? args.zone : undefined;
          const recipe = typeof args.recipe === "string" ? args.recipe : undefined;
          return { isError: false, data: listCapabilities(zone, recipe) };
        }
        const stub = getOwnerStub(env);
        if (typeof stub.callMcpTool === "function") {
          return stub.callMcpTool(name, args, url.origin);
        }
        const res = await stub.fetch(`${url.origin}/internal/mcp-tool`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, arguments: args }),
        });
        if (!res.ok) {
          return {
            isError: true,
            data: { error: `Internal orchestrator error (HTTP ${res.status})` },
          };
        }
        try {
          return (await res.json()) as McpToolResult;
        } catch {
          return { isError: true, data: { error: "Invalid JSON from orchestrator" } };
        }
      },
    };
    return handleMcpRequest(request, env, executor, pathSecret);
  }

  // Admin endpoints (strictly Authorization: Bearer <ADMIN_SECRET>, never in URL query strings)
  if (
    url.pathname === "/admin/telegram/setup" ||
    url.pathname === "/admin/auth-link"
  ) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }
    if (!(await verifyAdminBearer(request, env))) {
      return new Response(JSON.stringify({ error: "Unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }
    return getOwnerStub(env).fetch(request);
  }

  // Verify Telegram webhook secret at the edge before waking the DO
  if (url.pathname === "/api/telegram/webhook") {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }
    const secretHdr = request.headers.get("X-Telegram-Bot-Api-Secret-Token") ?? "";
    if (!secretHdr || !(await timingSafeEqualStr(secretHdr, env.TELEGRAM_WEBHOOK_SECRET))) {
      return new Response("Unauthorized", { status: 401 });
    }
    return getOwnerStub(env).fetch(request);
  }

  // Reject missing X-Job-Secret or non-POST Colab hooks at the edge before waking the DO
  if (/^\/api\/jobs\/[^/]+\/(?:webhook|tokens)$/.test(url.pathname)) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }
    if (!request.headers.get("X-Job-Secret")) {
      return new Response(JSON.stringify({ error: "unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }
    return getOwnerStub(env).fetch(request);
  }

  // Forward OAuth start/callback to the owner DO
  if (
    url.pathname === "/auth/google" ||
    url.pathname === "/auth/google/callback"
  ) {
    return getOwnerStub(env).fetch(request);
  }

  return new Response("Not Found", { status: 404 });
}
