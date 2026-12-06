import {
  GPU_PROFILES,
  type ColabRuntimeInfo,
  type GpuProfile,
  type LockableGpuProfile,
  type RuntimeSpecsCacheRow,
  type SqlStorageLike,
} from "../types";

export const COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp";
const SPECS_TTL_MS = 3_600_000; // 1 hour

export const STATIC_FALLBACK_PROFILES: GpuProfile[] = [...GPU_PROFILES];

export const STATIC_FALLBACK_SPECS: Record<GpuProfile, Record<string, unknown>> = {
  cpu: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_STANDARD" },
  cpu_highram: { variant: "VARIANT_CPU", accelerator: "NONE", shape: "SHAPE_HIGHMEM" },
  t4: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" },
  t4_highmem: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_HIGHMEM" },
  l4: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
  l4_highmem: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_HIGHMEM" },
  g4: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
  a100: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
  a100_highmem: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
};

const GPU_SPEC_MATCHERS: Record<
  LockableGpuProfile,
  { tokens: readonly string[]; highMemOnly: boolean }
> = {
  t4: { tokens: ['"T4"', "TESLA_T4"], highMemOnly: false },
  t4_highmem: { tokens: ['"T4"', "TESLA_T4"], highMemOnly: true },
  l4: { tokens: ['"L4"', "NVIDIA_L4"], highMemOnly: false },
  l4_highmem: { tokens: ['"L4"', "NVIDIA_L4"], highMemOnly: true },
  g4: { tokens: ['"G4"', "NVIDIA_G4"], highMemOnly: false },
  a100: { tokens: ["A100"], highMemOnly: false },
  a100_highmem: { tokens: ["A100"], highMemOnly: true },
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

function unwrapSpecKey(s: Record<string, unknown>): Record<string, unknown> {
  if (s.key && typeof s.key === "object" && !Array.isArray(s.key)) {
    return s.key as Record<string, unknown>;
  }
  return s;
}

function matchProfileSpec(
  specs: Array<Record<string, unknown>>,
  profile: GpuProfile
): Record<string, unknown> | null {
  const hasEligibilityFlags = specs.some((raw) => typeof raw.eligible === "boolean");
  const eligibleSpecs = hasEligibilityFlags
    ? specs.filter((raw) => raw.eligible === true)
    : specs;

  let fallbackMatch: Record<string, unknown> | null = null;

  for (const rawSpec of eligibleSpecs) {
    const s = unwrapSpecKey(rawSpec);
    const str = JSON.stringify(s).toUpperCase();
    const hasGpu =
      str.includes('"T4"') ||
      str.includes("TESLA_T4") ||
      str.includes('"L4"') ||
      str.includes("NVIDIA_L4") ||
      str.includes('"G4"') ||
      str.includes("NVIDIA_G4") ||
      str.includes("A100") ||
      str.includes("V100") ||
      str.includes("H100") ||
      str.includes("VARIANT_GPU") ||
      str.includes("VARIANT_TPU") ||
      str.includes('"GPU"');
    const isHighMem = str.includes("HIGHMEM") || str.includes("HIGH_RAM") || str.includes("HIGHRAM");

    if (profile === "cpu_highram") {
      if (!hasGpu && isHighMem) return s;
      continue;
    }
    if (profile === "cpu") {
      if (!hasGpu && !isHighMem) return s;
      continue;
    }

    const matcher = GPU_SPEC_MATCHERS[profile];
    if (matcher.tokens.some((t) => str.includes(t))) {
      if (matcher.highMemOnly) {
        if (isHighMem) return s;
      } else if (!isHighMem) {
        return s;
      } else if (!fallbackMatch) {
        fallbackMatch = s;
      }
    }
  }
  return fallbackMatch;
}

export function inferProfileFromSpec(spec: Record<string, unknown>): GpuProfile | undefined {
  const s = unwrapSpecKey(spec);
  const str = JSON.stringify(s).toUpperCase();
  const isHighMem =
    str.includes("HIGHMEM") || str.includes("HIGH_RAM") || str.includes("HIGHRAM");
  if (str.includes("A100")) return isHighMem ? "a100_highmem" : "a100";
  if (str.includes('"G4"') || str.includes("NVIDIA_G4")) return "g4";
  if (str.includes('"L4"') || str.includes("NVIDIA_L4")) return isHighMem ? "l4_highmem" : "l4";
  if (str.includes('"T4"') || str.includes("TESLA_T4")) return isHighMem ? "t4_highmem" : "t4";
  if (str.includes("VARIANT_CPU") || str.includes('"NONE"')) {
    return isHighMem ? "cpu_highram" : "cpu";
  }
  return undefined;
}

export class ColabClient {
  private rpcId = 1;
  private sessionId: string | null = null;

  constructor(
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
  ) {}

  private async ensureSession(accessToken: string, signal?: AbortSignal): Promise<void> {
    if (this.sessionId) return;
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
          method: "initialize",
          params: {
            protocolVersion: "2025-03-26",
            capabilities: {},
            clientInfo: { name: "colab-hub-mcp", version: "1.0.0" },
          },
        }),
        signal,
      });
      const sid = res.headers.get("mcp-session-id") ?? res.headers.get("Mcp-Session-Id");
      if (sid) {
        this.sessionId = sid;
        await this.fetchImpl(COLAB_MCP_URL, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${accessToken}`,
            "Content-Type": "application/json",
            Accept: "application/json, text/event-stream",
            "Mcp-Session-Id": sid,
          },
          body: JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }),
          signal,
        }).catch(() => undefined);
      }
      await res.text().catch(() => undefined);
    } catch {
      // Best-effort; fall through
    }
  }

  private async callTool(
    accessToken: string,
    toolName: string,
    args: Record<string, unknown>,
    timeoutMs?: number
  ): Promise<
    | { ok: true; data: unknown }
    | {
        ok: false;
        status: number;
        code:
          | "auth_expired"
          | "not_found"
          | "deadline"
          | "precondition"
          | "rate_limited"
          | "retryable"
          | "fatal";
        message: string;
        timedOut?: boolean;
      }
  > {
    const controller = timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
    try {
      const sendRpc = () => {
        const headers: Record<string, string> = {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        };
        if (this.sessionId) {
          headers["Mcp-Session-Id"] = this.sessionId;
        }
        return this.fetchImpl(COLAB_MCP_URL, {
          method: "POST",
          headers,
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: this.rpcId++,
            method: "tools/call",
            params: { name: toolName, arguments: args },
          }),
          signal: controller?.signal,
        });
      };

      let res = await sendRpc();
      // If server requires Streamable HTTP MCP session initialization, initialize once and retry
      if (res.status === 400 && !this.sessionId) {
        await res.text().catch(() => undefined);
        await this.ensureSession(accessToken, controller?.signal);
        if (this.sessionId) {
          res = await sendRpc();
        }
      }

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
      if (res.status === 412) {
        return {
          ok: false,
          status: 412,
          code: "precondition",
          message: `Colab MCP HTTP 412: ${bodyText.slice(0, 200)}`,
        };
      }
      if (res.status === 429) {
        return { ok: false, status: 429, code: "rate_limited", message: "Colab MCP HTTP 429" };
      }
      if (res.status >= 500) {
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
        if (upper.includes("PRECONDITION")) {
          return { ok: false, status: res.status, code: "precondition", message: msg };
        }
        if (
          upper.includes("RATE_LIMIT") ||
          upper.includes("TOO_MANY_REQUESTS") ||
          upper.includes("HTTP 429")
        ) {
          return { ok: false, status: res.status, code: "rate_limited", message: msg };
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
        if (upper.includes("PRECONDITION")) {
          return { ok: false, status: res.status, code: "precondition", message: msg };
        }
        if (
          upper.includes("RATE_LIMIT") ||
          upper.includes("TOO_MANY_REQUESTS") ||
          upper.includes("HTTP 429")
        ) {
          return { ok: false, status: res.status, code: "rate_limited", message: msg };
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

  invalidateRuntimeSpecsCache(sql: SqlStorageLike): void {
    sql.exec(`UPDATE runtime_specs_cache SET fetched_at = 0 WHERE id = 'default'`);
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
    | {
        ok: false;
        retryable: boolean;
        authExpired?: boolean;
        errorKind?: "precondition" | "rate_limited" | "capacity" | "deadline" | "other";
        message: string;
      }
  > {
    const res = await this.callTool(
      accessToken,
      "create_runtime",
      { runtime: { runtimeSpec: unwrapSpecKey(spec) }, requestId },
      45_000
    );
    if (!res.ok) {
      const errorKind =
        res.code === "precondition"
          ? "precondition"
          : res.code === "rate_limited"
            ? "rate_limited"
            : res.code === "deadline"
              ? "deadline"
              : res.code === "retryable"
                ? "capacity"
                : "other";
      return {
        ok: false,
        retryable:
          res.code === "deadline" ||
          res.code === "retryable" ||
          res.code === "precondition" ||
          res.code === "rate_limited",
        authExpired: res.code === "auth_expired",
        errorKind,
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
  ): Promise<{
    ok: boolean;
    output: string;
    timedOut?: boolean;
    authExpired?: boolean;
    notFound?: boolean;
    error?: string;
  }> {
    const res = await this.callTool(
      accessToken,
      "execute_code",
      { runtime: runtimeName, code },
      timeoutMs
    );
    if (!res.ok) {
      return {
        ok: false,
        output: "",
        timedOut: res.timedOut,
        authExpired: res.code === "auth_expired",
        notFound: res.code === "not_found",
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
    const res = await this.callTool(
      accessToken,
      "delete_runtime",
      { name: runtimeName, allowMissing: true },
      15_000
    );
    if (res.ok || res.code === "not_found") return "deleted";
    if (res.code === "auth_expired") return "auth_expired";
    return "retryable_error";
  }

  async listRuntimes(
    accessToken: string
  ): Promise<{ ok: true; runtimes: string[] } | { ok: false; authExpired?: boolean; message: string }> {
    const res = await this.listRuntimesDetailed(accessToken);
    if (!res.ok) return res;
    return { ok: true, runtimes: res.runtimes };
  }

  async listRuntimesDetailed(
    accessToken: string
  ): Promise<
    | { ok: true; runtimes: string[]; details: ColabRuntimeInfo[] }
    | { ok: false; authExpired?: boolean; message: string }
  > {
    const res = await this.callTool(accessToken, "list_runtimes", {}, 10_000);
    if (!res.ok) {
      return { ok: false, authExpired: res.code === "auth_expired", message: res.message };
    }
    type RawRuntimeItem =
      | string
      | {
          name?: string;
          runtimeSpec?: Record<string, unknown>;
          runtime_spec?: Record<string, unknown>;
          spec?: Record<string, unknown>;
        };
    const raw = res.data as { runtimes?: RawRuntimeItem[] } | RawRuntimeItem[];
    const list = Array.isArray(raw) ? raw : Array.isArray(raw?.runtimes) ? raw.runtimes : [];
    const details: ColabRuntimeInfo[] = [];
    for (const item of list) {
      if (typeof item === "string") {
        if (item) details.push({ name: item });
        continue;
      }
      const name = item?.name ?? "";
      if (!name) continue;
      const specObj = item.runtimeSpec ?? item.runtime_spec ?? item.spec;
      const gpu_profile =
        specObj && typeof specObj === "object" ? inferProfileFromSpec(specObj) : undefined;
      details.push({ name, gpu_profile, raw: item });
    }
    return { ok: true, runtimes: details.map((d) => d.name), details };
  }

  async getSubscription(
    accessToken: string
  ): Promise<{ ok: true; tier: string; raw: unknown } | { ok: false; authExpired?: boolean; message: string }> {
    const res = await this.callTool(accessToken, "get_subscription", {}, 5_000);
    if (!res.ok) {
      return { ok: false, authExpired: res.code === "auth_expired", message: res.message };
    }
    const obj = (res.data && typeof res.data === "object" ? res.data : {}) as Record<string, unknown>;
    const rawTier = String(
      obj.subscriptionTier ??
        obj.subscription_tier ??
        obj.tier ??
        (typeof res.data === "string" ? res.data : "")
    ).toUpperCase();
    let tier = "Unknown";
    if (rawTier.includes("PRO_PLUS")) tier = "Colab Pro+";
    else if (rawTier.includes("PRO")) tier = "Colab Pro";
    else if (rawTier.includes("FREE")) tier = "Colab Free";
    else if (rawTier) tier = rawTier;
    return { ok: true, tier, raw: res.data };
  }
}
