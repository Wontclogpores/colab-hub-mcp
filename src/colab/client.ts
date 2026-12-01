import type { GpuProfile, RuntimeSpecsCacheRow, SqlStorageLike } from "../types";

export const COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp";
const SPECS_TTL_MS = 3_600_000; // 1 hour

export const STATIC_FALLBACK_PROFILES: GpuProfile[] = [
  "cpu",
  "cpu_highram",
  "t4",
  "l4",
  "a100",
];

export const STATIC_FALLBACK_SPECS: Record<GpuProfile, Record<string, unknown>> = {
  cpu: { variant: "DEFAULT", accelerator: "NONE", shape: "STANDARD" },
  cpu_highram: { variant: "DEFAULT", accelerator: "NONE", shape: "HIGHMEM" },
  t4: { variant: "GPU", accelerator: "NVIDIA_TESLA_T4", shape: "STANDARD" },
  l4: { variant: "GPU", accelerator: "NVIDIA_L4", shape: "HIGHMEM" },
  a100: { variant: "GPU", accelerator: "NVIDIA_A100_80GB", shape: "HIGHMEM" },
};

interface JsonRpcResponse {
  jsonrpc?: string;
  id?: number | string;
  result?: {
    content?: Array<{ type?: string; text?: string }>;
    structuredContent?: unknown;
    isError?: boolean;
  };
  error?: { code?: number; message?: string; data?: unknown };
}

function parseJsonSafe<T>(text: string): T | null {
  try {
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

function extractMcpPayload(rpc: JsonRpcResponse): unknown {
  if (rpc.result?.structuredContent !== undefined) {
    return rpc.result.structuredContent;
  }
  const texts = (rpc.result?.content ?? [])
    .filter((c) => c.type === "text" && typeof c.text === "string")
    .map((c) => c.text!);
  const joined = texts.join("\n").trim();
  if (!joined) return {};
  return parseJsonSafe<unknown>(joined) ?? { text: joined };
}

function matchProfileSpec(
  specs: Array<Record<string, unknown>>,
  profile: GpuProfile
): Record<string, unknown> | null {
  const norm = (s: Record<string, unknown>) => JSON.stringify(s).toUpperCase();
  for (const s of specs) {
    const str = norm(s);
    const hasGpu =
      str.includes("T4") ||
      str.includes("L4") ||
      str.includes("A100") ||
      str.includes("V100") ||
      str.includes("TPU") ||
      str.includes('"GPU"');
    const isHighMem = str.includes("HIGHMEM") || str.includes("HIGH_RAM") || str.includes("HIGHRAM");

    if (profile === "t4" && str.includes("T4")) return s;
    if (profile === "l4" && str.includes("L4")) return s;
    if (profile === "a100" && str.includes("A100")) return s;
    if (profile === "cpu_highram" && !hasGpu && isHighMem) return s;
    if (profile === "cpu" && !hasGpu && !isHighMem) return s;
  }
  return null;
}

export class ColabClient {
  private rpcId = 1;

  constructor(
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
  ) {}

  private async callTool(
    accessToken: string,
    toolName: string,
    args: Record<string, unknown>,
    timeoutMs?: number
  ): Promise<
    | { ok: true; data: unknown }
    | { ok: false; status: number; code: "auth_expired" | "not_found" | "deadline" | "retryable" | "fatal"; message: string; timedOut?: boolean }
  > {
    const controller = timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
    try {
      const res = await this.fetchImpl(COLAB_MCP_URL, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: this.rpcId++,
          method: "tools/call",
          params: { name: toolName, arguments: args },
        }),
        signal: controller?.signal,
      });

      const bodyText = await res.text();
      if (res.status === 401) {
        return { ok: false, status: 401, code: "auth_expired", message: "Colab MCP HTTP 401" };
      }
      if (res.status === 404) {
        return { ok: false, status: 404, code: "not_found", message: "Colab MCP HTTP 404" };
      }
      if (res.status === 504 || res.status === 408) {
        return { ok: false, status: res.status, code: "deadline", message: `Colab MCP HTTP ${res.status}` };
      }
      if (res.status === 429 || res.status >= 500) {
        return { ok: false, status: res.status, code: "retryable", message: `Colab MCP HTTP ${res.status}` };
      }

      // Handle either direct JSON or SSE "data: {...}" line
      let jsonStr = bodyText.trim();
      if (jsonStr.startsWith("data:") || jsonStr.includes("\ndata:")) {
        const dataLines = jsonStr
          .split(/\r?\n/)
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim())
          .filter(Boolean);
        jsonStr = dataLines[dataLines.length - 1] ?? "";
      }

      const parsed = parseJsonSafe<JsonRpcResponse>(jsonStr);
      if (!parsed) {
        return {
          ok: false,
          status: res.status,
          code: "retryable",
          message: `Colab MCP non-JSON response (HTTP ${res.status})`,
        };
      }

      if (parsed.error) {
        const msg = parsed.error.message ?? "Colab MCP RPC error";
        const upper = msg.toUpperCase();
        if (upper.includes("NOT_FOUND")) {
          return { ok: false, status: res.status, code: "not_found", message: msg };
        }
        if (upper.includes("DEADLINE_EXCEEDED")) {
          return { ok: false, status: res.status, code: "deadline", message: msg };
        }
        if (upper.includes("UNAUTHENTICATED") || upper.includes("INVALID_GRANT")) {
          return { ok: false, status: res.status, code: "auth_expired", message: msg };
        }
        if (upper.includes("UNAVAILABLE") || upper.includes("RESOURCE_EXHAUSTED")) {
          return { ok: false, status: res.status, code: "retryable", message: msg };
        }
        return { ok: false, status: res.status, code: "fatal", message: msg };
      }

      if (parsed.result?.isError) {
        const payload = extractMcpPayload(parsed);
        const msg = typeof payload === "string" ? payload : JSON.stringify(payload);
        const upper = msg.toUpperCase();
        if (upper.includes("NOT_FOUND")) {
          return { ok: false, status: res.status, code: "not_found", message: msg };
        }
        if (upper.includes("DEADLINE_EXCEEDED")) {
          return { ok: false, status: res.status, code: "deadline", message: msg };
        }
        return { ok: false, status: res.status, code: "retryable", message: msg };
      }

      return { ok: true, data: extractMcpPayload(parsed) };
    } catch (err) {
      const isAbort = err instanceof Error && err.name === "AbortError";
      return {
        ok: false,
        status: 0,
        code: isAbort ? "deadline" : "retryable",
        message: isAbort ? "Colab MCP request timed out" : String(err),
        timedOut: isAbort,
      };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async listRuntimeSpecs(
    accessToken: string | null,
    sql: SqlStorageLike,
    opts: { refresh?: boolean; nowMs?: number } = {}
  ): Promise<{
    specs: Array<Record<string, unknown>>;
    available_profiles: GpuProfile[];
    stale: boolean;
    fetched_at: number;
  }> {
    const now = opts.nowMs ?? Date.now();
    const cached = sql
      .exec<RuntimeSpecsCacheRow>(`SELECT * FROM runtime_specs_cache WHERE id = 'default' LIMIT 1`)
      .toArray()[0];

    if (cached && !opts.refresh && now - cached.fetched_at < SPECS_TTL_MS) {
      const specs = parseJsonSafe<Array<Record<string, unknown>>>(cached.specs_json) ?? [];
      const profiles = STATIC_FALLBACK_PROFILES.filter((p) => matchProfileSpec(specs, p) !== null);
      return {
        specs,
        available_profiles: profiles.length > 0 ? profiles : [...STATIC_FALLBACK_PROFILES],
        stale: false,
        fetched_at: cached.fetched_at,
      };
    }

    if (accessToken) {
      const res = await this.callTool(accessToken, "list_runtime_specs", {}, 8000);
      if (res.ok) {
        const raw = res.data as { specs?: unknown[]; runtimeSpecs?: unknown[] } | unknown[];
        const list = Array.isArray(raw)
          ? raw
          : Array.isArray(raw?.specs)
            ? raw.specs
            : Array.isArray(raw?.runtimeSpecs)
              ? raw.runtimeSpecs
              : [];
        const specs = list.filter((x): x is Record<string, unknown> => Boolean(x && typeof x === "object"));
        if (specs.length > 0) {
          sql.exec(
            `INSERT OR REPLACE INTO runtime_specs_cache (id, specs_json, fetched_at) VALUES ('default', ?, ?)`,
            JSON.stringify(specs),
            now
          );
          const profiles = STATIC_FALLBACK_PROFILES.filter((p) => matchProfileSpec(specs, p) !== null);
          return {
            specs,
            available_profiles: profiles.length > 0 ? profiles : [...STATIC_FALLBACK_PROFILES],
            stale: false,
            fetched_at: now,
          };
        }
      }
    }

    // Fallback to cached (even if stale) or static profiles
    if (cached) {
      const specs = parseJsonSafe<Array<Record<string, unknown>>>(cached.specs_json) ?? [];
      const profiles = STATIC_FALLBACK_PROFILES.filter((p) => matchProfileSpec(specs, p) !== null);
      return {
        specs,
        available_profiles: profiles.length > 0 ? profiles : [...STATIC_FALLBACK_PROFILES],
        stale: true,
        fetched_at: cached.fetched_at,
      };
    }

    return {
      specs: Object.values(STATIC_FALLBACK_SPECS),
      available_profiles: [...STATIC_FALLBACK_PROFILES],
      stale: true,
      fetched_at: 0,
    };
  }

  async resolveRuntimeSpec(
    profile: GpuProfile,
    accessToken: string | null,
    sql: SqlStorageLike,
    nowMs = Date.now()
  ): Promise<
    | { ok: true; spec: Record<string, unknown> }
    | { ok: false; available_profiles: GpuProfile[]; message: string }
  > {
    const info = await this.listRuntimeSpecs(accessToken, sql, { nowMs });
    const matched = matchProfileSpec(info.specs, profile);
    if (matched) {
      return { ok: true, spec: matched };
    }
    if (info.stale) {
      return { ok: true, spec: STATIC_FALLBACK_SPECS[profile] };
    }
    return {
      ok: false,
      available_profiles: info.available_profiles,
      message: `GPU profile '${profile}' tidak tersedia di akun Colab Anda saat ini. Profil tersedia: ${info.available_profiles.join(", ")}.`,
    };
  }

  async createRuntime(
    accessToken: string,
    spec: Record<string, unknown>,
    requestId: string
  ): Promise<
    | { ok: true; runtimeName: string }
    | { ok: false; retryable: boolean; authExpired?: boolean; message: string }
  > {
    const res = await this.callTool(
      accessToken,
      "create_runtime",
      { runtimeSpec: spec, requestId },
      45_000
    );
    if (!res.ok) {
      return {
        ok: false,
        retryable: res.code === "deadline" || res.code === "retryable",
        authExpired: res.code === "auth_expired",
        message: res.message,
      };
    }
    const obj = res.data as { name?: string; runtimeName?: string; runtime?: { name?: string } };
    const runtimeName = obj?.name ?? obj?.runtimeName ?? obj?.runtime?.name ?? "";
    if (!runtimeName) {
      return {
        ok: false,
        retryable: true,
        message: `create_runtime tidak mengembalikan runtime name: ${JSON.stringify(res.data).slice(0, 200)}`,
      };
    }
    return { ok: true, runtimeName };
  }

  async executeCode(
    accessToken: string,
    runtimeName: string,
    code: string,
    timeoutMs = 15_000
  ): Promise<{ ok: boolean; output: string; timedOut?: boolean; authExpired?: boolean; error?: string }> {
    const res = await this.callTool(
      accessToken,
      "execute_code",
      { name: runtimeName, code },
      timeoutMs
    );
    if (!res.ok) {
      return {
        ok: false,
        output: "",
        timedOut: res.timedOut,
        authExpired: res.code === "auth_expired",
        error: res.message,
      };
    }
    const out = typeof res.data === "string" ? res.data : JSON.stringify(res.data);
    return { ok: true, output: out };
  }

  async deleteRuntime(
    accessToken: string,
    runtimeName: string
  ): Promise<"deleted" | "auth_expired" | "retryable_error"> {
    const res = await this.callTool(accessToken, "delete_runtime", { name: runtimeName }, 15_000);
    if (res.ok || res.code === "not_found") return "deleted";
    if (res.code === "auth_expired") return "auth_expired";
    return "retryable_error";
  }

  async listRuntimes(
    accessToken: string
  ): Promise<{ ok: true; runtimes: string[] } | { ok: false; authExpired?: boolean; message: string }> {
    const res = await this.callTool(accessToken, "list_runtimes", {}, 10_000);
    if (!res.ok) {
      return { ok: false, authExpired: res.code === "auth_expired", message: res.message };
    }
    const raw = res.data as { runtimes?: Array<{ name?: string } | string> } | Array<{ name?: string } | string>;
    const list = Array.isArray(raw) ? raw : Array.isArray(raw?.runtimes) ? raw.runtimes : [];
    const names = list
      .map((item) => (typeof item === "string" ? item : item?.name ?? ""))
      .filter(Boolean);
    return { ok: true, runtimes: names };
  }
}
