import { describe, it, expect, beforeEach } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { ColabClient } from "../src/colab/client";
import { initSchema } from "../src/do/schema";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";

interface ColabFixture {
  initialize_response: Record<string, unknown>;
  tools: {
    list_runtime_specs: { expected_request: { method: string; params: { name: string; arguments: Record<string, unknown> } }; response: Record<string, unknown> };
    create_runtime: { expected_request_keys: string[]; expected_runtime_spec_keys: string[]; response: Record<string, unknown> };
    execute_code: { expected_request_keys: string[]; response: Record<string, unknown> };
    list_runtimes: { expected_request: { method: string; params: { name: string; arguments: Record<string, unknown> } }; response: Record<string, unknown> };
    delete_runtime: { expected_request: { method: string; params: { name: string; arguments: Record<string, unknown> } }; response: Record<string, unknown> };
    get_subscription: { expected_request: { method: string; params: { name: string; arguments: Record<string, unknown> } }; response: Record<string, unknown>; free_response: Record<string, unknown> };
  };
}

const FIXTURE_PATH = path.resolve(__dirname, "fixtures/mcp_contracts/colab_mcp.json");
const FIXTURE = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf8")) as ColabFixture;

describe("External Colab MCP Golden JSON-RPC Contract Tests", () => {
  let store: MockDoSqlite;
  let capturedCalls: Array<{ method: string; params?: { name?: string; arguments?: Record<string, unknown> }; headers: Headers }>;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    capturedCalls = [];
  });

  function makeContractClient(overrideSubscriptionFree = false): ColabClient {
    let sessionNegotiated = false;
    return new ColabClient(async (_input, init) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        method: string;
        params?: { name?: string; arguments?: Record<string, unknown> };
      };
      const headers = new Headers(init?.headers);
      capturedCalls.push({ method: body.method, params: body.params, headers });

      if (body.method === "initialize") {
        sessionNegotiated = true;
        return Response.json(FIXTURE.initialize_response, {
          headers: { "Mcp-Session-Id": "sess-contract-1" },
        });
      }
      if (body.method === "notifications/initialized") {
        return new Response("", { status: 202 });
      }
      // Exercise Streamable HTTP MCP 400 -> initialize -> retry handshake on first tools/call
      if (body.method === "tools/call" && !sessionNegotiated) {
        return new Response("Missing Mcp-Session-Id", { status: 400 });
      }

      const toolName = body.params?.name;
      if (toolName === "list_runtime_specs") {
        expect(body.params?.arguments).toEqual(FIXTURE.tools.list_runtime_specs.expected_request.params.arguments);
        return Response.json(FIXTURE.tools.list_runtime_specs.response);
      }
      if (toolName === "create_runtime") {
        const args = body.params?.arguments ?? {};
        expect(Object.keys(args).sort()).toEqual([...FIXTURE.tools.create_runtime.expected_request_keys].sort());
        const spec = (args.runtime as { runtimeSpec: Record<string, unknown> }).runtimeSpec;
        expect(Object.keys(spec).sort()).toEqual([...FIXTURE.tools.create_runtime.expected_runtime_spec_keys].sort());
        return Response.json(FIXTURE.tools.create_runtime.response);
      }
      if (toolName === "execute_code") {
        const args = body.params?.arguments ?? {};
        expect(Object.keys(args).sort()).toEqual([...FIXTURE.tools.execute_code.expected_request_keys].sort());
        return Response.json(FIXTURE.tools.execute_code.response);
      }
      if (toolName === "list_runtimes") {
        expect(body.params?.arguments).toEqual(FIXTURE.tools.list_runtimes.expected_request.params.arguments);
        return Response.json(FIXTURE.tools.list_runtimes.response);
      }
      if (toolName === "delete_runtime") {
        expect(body.params?.arguments).toEqual(FIXTURE.tools.delete_runtime.expected_request.params.arguments);
        return Response.json(FIXTURE.tools.delete_runtime.response);
      }
      if (toolName === "get_subscription") {
        expect(body.params?.arguments).toEqual(FIXTURE.tools.get_subscription.expected_request.params.arguments);
        return Response.json(
          overrideSubscriptionFree
            ? FIXTURE.tools.get_subscription.free_response
            : FIXTURE.tools.get_subscription.response
        );
      }
      throw new Error(`Unexpected tool call: ${toolName}`);
    });
  }

  it("validates golden JSON-RPC wire payloads for all 6 Colab MCP tools", async () => {
    const client = makeContractClient(false);

    const specs = await client.listRuntimeSpecs("tok_google", store.sql, { refresh: true, nowMs: 1_700_000_000_000 });
    expect(specs.stale).toBe(false);
    expect(specs.available_profiles).toEqual(["cpu", "cpu_highram", "t4", "l4", "a100", "a100_highmem"]);

    const created = await client.createRuntime(
      "tok_google",
      { acceleratorType: "NVIDIA_TESLA_T4", variant: "STANDARD" },
      "req-contract-1"
    );
    expect(created).toEqual({ ok: true, runtimeName: "runtimes/r-contract-t4-01" });

    const execRes = await client.executeCode("tok_google", "runtimes/r-contract-t4-01", "print('hi')");
    expect(execRes.ok).toBe(true);
    expect(execRes.output).toContain("1234");

    const listed = await client.listRuntimes("tok_google");
    expect(listed).toEqual({ ok: true, runtimes: ["runtimes/r-contract-t4-01"] });

    const subPro = await client.getSubscription("tok_google");
    expect(subPro).toMatchObject({ ok: true, tier: "Colab Pro" });

    const deleted = await client.deleteRuntime("tok_google", "runtimes/r-contract-t4-01");
    expect(deleted).toBe("deleted");

    // Session header and Bearer auth propagated to tools/call requests (1 initial 400 + 6 authenticated session calls)
    const sessionCalls = capturedCalls.filter(
      (c) => c.method === "tools/call" && c.headers.get("Mcp-Session-Id") === "sess-contract-1"
    );
    expect(sessionCalls).toHaveLength(6);
    for (const c of sessionCalls) {
      expect(c.headers.get("Authorization")).toBe("Bearer tok_google");
      expect(c.headers.get("Mcp-Session-Id")).toBe("sess-contract-1");
    }
  });

  it("maps SUBSCRIPTION_TIER_FREE accurately from golden get_subscription payload", async () => {
    const client = makeContractClient(true);
    const subFree = await client.getSubscription("tok_google");
    expect(subFree).toMatchObject({ ok: true, tier: "Colab Free" });
  });
});
