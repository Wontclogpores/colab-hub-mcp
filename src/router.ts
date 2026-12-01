import type { Env } from "./types";
import { timingSafeEqualStr } from "./utils/crypto";
import { handleMcpRequest, type McpToolExecutor } from "./mcp/handler";
import type { McpToolResult } from "./do/orchestrator";

function getOwnerStub(env: Env): DurableObjectStub {
  const id = env.ORCHESTRATOR.idFromName("owner");
  return env.ORCHESTRATOR.get(id);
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
    const stub = getOwnerStub(env);
    const executor: McpToolExecutor = {
      async callMcpTool(name, args): Promise<McpToolResult> {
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
    url.pathname === "/admin/auth-link" ||
    url.pathname === "/admin/colab-probe"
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

  // Forward Telegram webhook, OAuth start/callback, and Colab job hooks directly to the owner DO
  if (
    url.pathname === "/api/telegram/webhook" ||
    url.pathname === "/auth/google" ||
    url.pathname === "/auth/google/callback" ||
    /^\/api\/jobs\/[^/]+\/(?:webhook|tokens)$/.test(url.pathname)
  ) {
    return getOwnerStub(env).fetch(request);
  }

  return new Response("Not Found", { status: 404 });
}
