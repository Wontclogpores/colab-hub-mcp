import { GPU_PROFILES, type Env } from "../types";
import { timingSafeEqualStr } from "../utils/crypto";
import type { McpToolResult } from "../do/orchestrator";

export interface McpToolExecutor {
  callMcpTool(name: string, args: Record<string, unknown>): Promise<McpToolResult>;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "POST, GET, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Mcp-Session-Id",
};

export const MCP_TOOLS = [
  {
    name: "list_capabilities",
    description:
      "Lists Colab-Hub 4-Zone recipes, schemas, Wave 1/2 status, and recommended GPU profiles.",
    inputSchema: {
      type: "object",
      properties: {
        zone: { type: "string", enum: ["media", "docs", "turats", "ai"] },
        recipe: { type: "string" },
      },
    },
  },
  {
    name: "list_gpu_profiles",
    description:
      "Returns currently eligible Google Colab Pro hardware profiles from list_runtime_specs (cached 1h).",
    inputSchema: {
      type: "object",
      properties: {
        refresh: { type: "boolean" },
      },
    },
  },
  {
    name: "list_drive_files",
    description:
      "Lists files and folders inside Drive:/Colab-Hub/ areas (inbox, outputs, corpora, models, custom_modules, or Drive folder ID).",
    inputSchema: {
      type: "object",
      properties: {
        area: { type: "string", default: "inbox" },
        subpath: { type: "string" },
        query: { type: "string" },
        limit: { type: "number", default: 20 },
      },
    },
  },
  {
    name: "submit_colab_job",
    description:
      "Submits an async Colab job OR multi-stage CPU->GPU pipeline (stages: [...]). Returns <150ms with job_id; never waits for GPU boot. If the user explicitly names a GPU/CPU (cpu, cpu_highram, t4, t4_highmem, l4, l4_highmem, g4, a100, a100_highmem), pass gpu_profile; otherwise omit gpu_profile so their Telegram /gpu default or recipe default applies. Optional fallback_policy controls automatic step-down (smart_gpu, step_down_cpu, strict). Requires confirm_high_cost: true for g4/a100/a100_highmem or >120 min.",
    inputSchema: {
      type: "object",
      required: ["name"],
      properties: {
        name: { type: "string" },
        recipe: { type: "string" },
        gpu_profile: { type: "string", enum: [...GPU_PROFILES] },
        fallback_policy: { type: "string", enum: ["smart_gpu", "step_down_cpu", "strict"] },
        retention_mode: { type: "string", enum: ["persistent", "ephemeral"] },
        preempt_recovery: {
          type: "string",
          enum: ["none", "rehunt_strict"],
          description:
            "Preemption auto-recovery mode. 'rehunt_strict' re-queues with resume_from_checkpoint=1 and activates 60m strict Auto-Hunter for the exact same GPU profile (max 3 recoveries). Defaults to 'rehunt_strict' automatically when runtime is locked and fallback_policy is 'strict'.",
        },
        depends_on_job_id: {
          type: "string",
          description:
            "Optional parent job_id from another pipeline or standalone job to wait on before starting (cross-pipeline chaining).",
        },
        recipe_params: { type: "object" },
        custom_code: { type: "string" },
        needs_hf_token: { type: "boolean" },
        drive_input: { type: "string" },
        drive_inputs: {
          type: "array",
          maxItems: 20,
          items: { type: "string" },
          description:
            "Optional list of up to 20 Drive folder/file IDs, Drive URLs, $STAGE_0..$STAGE_4 tokens (same pipeline), or $JOB:<job_id> tokens (cross-pipeline) for fan-in merging.",
        },
        output_subpath: { type: "string" },
        max_runtime_minutes: { type: "number" },
        confirm_high_cost: { type: "boolean" },
        only_existing_locked: {
          type: "boolean",
          description:
            "When true, rejects submission unless a locked idle runtime in the matching pool (GPU for GPU jobs, CPU for CPU jobs) is available and compatible; never crosses CPU/GPU pools and never provisions a new Colab runtime.",
        },
        stages: {
          type: "array",
          maxItems: 5,
          items: {
            type: "object",
            required: ["name", "recipe"],
            properties: {
              name: { type: "string" },
              recipe: { type: "string" },
              gpu_profile: { type: "string", enum: [...GPU_PROFILES] },
              fallback_policy: { type: "string", enum: ["smart_gpu", "step_down_cpu", "strict"] },
              retention_mode: { type: "string", enum: ["persistent", "ephemeral"] },
              preempt_recovery: { type: "string", enum: ["none", "rehunt_strict"] },
              params: { type: "object" },
              custom_code: { type: "string" },
              needs_hf_token: { type: "boolean" },
              drive_input: { type: "string" },
              drive_inputs: {
                type: "array",
                maxItems: 20,
                items: { type: "string" },
              },
              output_subpath: { type: "string" },
              max_runtime_minutes: { type: "number" },
            },
          },
        },
      },
    },
  },
  {
    name: "get_job_status",
    description:
      "Returns status, queue state, progress, Drive folder link, and output files from local DO SQLite (<10ms). Lists recent jobs with optional limit, offset, and status filter if job_id omitted.",
    inputSchema: {
      type: "object",
      properties: {
        job_id: { type: "string" },
        pipeline_id: { type: "string" },
        limit: { type: "number", minimum: 1, maximum: 100, default: 10 },
        offset: { type: "number", minimum: 0, default: 0 },
        status: {
          type: "string",
          enum: [
            "queued",
            "awaiting_auth",
            "blocked_by_failure",
            "starting",
            "running",
            "cancelling",
            "completed",
            "failed",
            "timed_out",
            "cancelled",
          ],
        },
      },
    },
  },
  {
    name: "get_job_logs",
    description:
      "Returns recorded logs for a job; optional live_tail: true probes /tmp/job.log on Colab with a 5-second hard timeout.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string" },
        limit: { type: "number", default: 30 },
        live_tail: { type: "boolean", default: false },
      },
    },
  },
  {
    name: "read_job_summary",
    description:
      "Reads SUMMARY_FOR_GEMINI.md (<=64 KB via Drive Range header) for a completed job, or returns structured error + recent logs if failed.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string" },
      },
    },
  },
  {
    name: "read_drive_artifact",
    description:
      "Reads a text/JSON/JSONL/CSV/Markdown artifact (e.g. analysis.json, index_manifest.json, profile.json) from a job's Drive output folder using HTTP Range slicing. Set as_image: true to return a compressed PNG/JPEG/WebP image (<= 256 KB, e.g. preview_chart.png) as an MCP image content block.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string" },
        filename: {
          type: "string",
          description: "Filename inside the job's Drive output folder (required if file_id is omitted).",
        },
        file_id: {
          type: "string",
          description: "Optional direct Google Drive file ID (overrides filename lookup).",
        },
        offset_bytes: {
          type: "number",
          minimum: 0,
          default: 0,
        },
        max_bytes: {
          type: "number",
          minimum: 1,
          maximum: 65536,
          default: 32768,
        },
        as_image: {
          type: "boolean",
          default: false,
          description: "When true, returns a compressed PNG/JPEG/WebP image (<= 256 KB) as an MCP image content block.",
        },
      },
    },
  },
  {
    name: "run_quick_cell",
    description:
      "Executes a short Python snippet (<=16 KB) directly on an idle active Colab runtime with a clean environment (no Worker/HF secrets leaked), scrubs token patterns from stdout/stderr, and resets idle_sec. Rejects busy runtimes.",
    inputSchema: {
      type: "object",
      required: ["code"],
      properties: {
        code: {
          type: "string",
          description: "Python code to execute (max 16 KB).",
        },
        runtime_name: {
          type: "string",
          description: "Optional specific idle runtime name. Omit to use an available idle runtime.",
        },
        timeout_sec: {
          type: "number",
          minimum: 1,
          maximum: 45,
          default: 20,
        },
      },
    },
  },
  {
    name: "control_job",
    description:
      "Controls a job: action 'cancel' (async teardown via alarm) or 'resume' (resumes failed/timed_out/cancelled job from Drive _checkpoint.json).",
    inputSchema: {
      type: "object",
      required: ["job_id", "action"],
      properties: {
        job_id: { type: "string" },
        action: { type: "string", enum: ["cancel", "resume"] },
      },
    },
  },
  {
    name: "release_runtime",
    description:
      "Manually unlocks and shuts down active/idle Colab runtimes in the persistent pool (pool: 'gpu' default, 'cpu', or 'all', or specific runtime_name) and immediately invokes delete_runtime. Pass force: true to unlock & shut down a locked runtime or cancel a busy job.",
    inputSchema: {
      type: "object",
      properties: {
        runtime_name: {
          type: "string",
          description:
            "Optional specific runtime ID (e.g. runtimes/r-...). Omit to release all matching runtimes in pool.",
        },
        pool: { type: "string", enum: ["gpu", "cpu", "all"], default: "gpu" },
        force: {
          type: "boolean",
          default: false,
          description:
            "Required (true) to unlock and delete a locked GPU/CPU runtime or to cancel any busy job on the runtime before deleting it.",
        },
      },
    },
  },
  {
    name: "lock_runtime",
    description:
      "Acquires and locks a Colab GPU or CPU runtime (any [GPU only], cpu, cpu_highram, t4, t4_highmem, l4, l4_highmem, g4, a100, or a100_highmem) for persistent reuse across jobs without auto-teardown on job completion. CPU locks ('cpu' / 'cpu_highram') stay locked indefinitely until manually released and run independently alongside GPU locks. Supports Auto-Hunter polling (hunt_minutes, default 60m) and 'any' mode to grab the first available GPU (l4 -> l4_highmem -> t4_highmem -> t4). Single-profile requests never silently downgrade.",
    inputSchema: {
      type: "object",
      required: ["gpu_profile"],
      properties: {
        gpu_profile: { type: "string", enum: ["any", ...GPU_PROFILES] },
        hunt_minutes: {
          type: "number",
          minimum: 0,
          maximum: 180,
          default: 60,
          description:
            "How many minutes to keep polling in background Auto-Hunter mode if Colab slots are full (0 = quick try without long hunting).",
        },
      },
    },
  },
  {
    name: "list_caches",
    description:
      "Lists cached model archives (.tar.zst), fine-tune adapters, and index caches inside Drive:/Colab-Hub/models/ (and optionally corpora/) with drive_id, size_mb, modified_time, and total GB used.",
    inputSchema: {
      type: "object",
      properties: {
        area: {
          type: "string",
          enum: ["models", "corpora", "all"],
          default: "models",
          description: "Cache area to inspect: 'models' (default), 'corpora', or 'all'.",
        },
        pattern: {
          type: "string",
          description: "Optional case-insensitive substring filter on file/folder names.",
        },
      },
    },
  },
  {
    name: "prune_caches",
    description:
      "Safely moves targeted cache files/folders inside Drive:/Colab-Hub/models/ or Drive:/Colab-Hub/cache/ to Google Drive Trash (never permanent delete). Defaults to dry_run: true; requires confirm_delete: true when dry_run: false. Enforces strict parent folder ID verification so nothing outside Colab-Hub/models/ or Colab-Hub/cache/ can ever be trashed.",
    inputSchema: {
      type: "object",
      required: ["targets"],
      properties: {
        targets: {
          type: "array",
          minItems: 1,
          maxItems: 100,
          items: { type: "string" },
          description: "List of Drive file/folder IDs or exact names directly inside Colab-Hub/models/ or Colab-Hub/cache/.",
        },
        dry_run: {
          type: "boolean",
          default: true,
          description: "When true (default), previews items and space to be freed without trashing anything.",
        },
        confirm_delete: {
          type: "boolean",
          default: false,
          description: "Must be explicitly set to true when dry_run is false.",
        },
      },
    },
  },
];

const MCP_TOOLS_RESULT_JSON = JSON.stringify({ tools: MCP_TOOLS });

function jsonRpcOk(id: unknown, result: unknown): Response {
  return new Response(JSON.stringify({ jsonrpc: "2.0", id, result }), {
    status: 200,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

function jsonRpcErr(id: unknown, code: number, message: string, status = 200): Response {
  return new Response(JSON.stringify({ jsonrpc: "2.0", id, error: { code, message } }), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

export async function handleMcpRequest(
  req: Request,
  env: Env,
  executor: McpToolExecutor,
  pathSecret?: string
): Promise<Response> {
  if (req.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  // Constant-time auth: either path secret (/mcp/:secret) or Authorization: Bearer
  const bearer = req.headers.get("Authorization")?.replace(/^Bearer\s+/i, "") ?? "";
  const candidate = pathSecret !== undefined ? pathSecret : bearer;
  if (!candidate || !(await timingSafeEqualStr(candidate, env.MCP_PATH_SECRET))) {
    return new Response(JSON.stringify({ error: "Unauthorized" }), {
      status: 401,
      headers: { "Content-Type": "application/json", ...CORS_HEADERS },
    });
  }

  if (req.method === "GET") {
    return new Response("Method Not Allowed (use POST for Streamable HTTP JSON-RPC)", {
      status: 405,
      headers: { Allow: "POST, DELETE, OPTIONS", ...CORS_HEADERS },
    });
  }
  if (req.method === "DELETE") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }
  if (req.method !== "POST") {
    return new Response("Method Not Allowed", { status: 405, headers: CORS_HEADERS });
  }

  let rawBody: unknown;
  try {
    rawBody = await req.json();
  } catch {
    return jsonRpcErr(null, -32700, "Parse error", 400);
  }
  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return jsonRpcErr(null, -32600, "Invalid Request", 400);
  }
  const body = rawBody as {
    jsonrpc?: string;
    id?: unknown;
    method?: string;
    params?: Record<string, unknown>;
  };

  // JSON-RPC notifications (no id) -> 202 Accepted empty body per Streamable HTTP spec
  if (body.id === undefined || body.method?.startsWith("notifications/")) {
    return new Response(null, { status: 202, headers: CORS_HEADERS });
  }

  const { id, method } = body;

  if (method === "initialize") {
    return jsonRpcOk(id, {
      protocolVersion: "2025-03-26",
      capabilities: { tools: { listChanged: false } },
      serverInfo: { name: "colab-hub-mcp", version: "1.0.0" },
    });
  }

  if (method === "ping") {
    return jsonRpcOk(id, {});
  }

  if (method === "tools/list") {
    return new Response(
      `{"jsonrpc":"2.0","id":${JSON.stringify(id)},"result":${MCP_TOOLS_RESULT_JSON}}`,
      {
        status: 200,
        headers: { "Content-Type": "application/json", ...CORS_HEADERS },
      }
    );
  }

  if (method === "tools/call") {
    const params = body.params ?? {};
    const toolName = typeof params.name === "string" ? params.name : "";
    const toolArgs =
      params.arguments && typeof params.arguments === "object"
        ? (params.arguments as Record<string, unknown>)
        : {};
    const result = await executor.callMcpTool(toolName, toolArgs);
    const content: Array<Record<string, unknown>> = [
      { type: "text", text: JSON.stringify(result.data, null, 2) },
    ];
    if (result.imageBlock) {
      content.push({
        type: "image",
        data: result.imageBlock.data,
        mimeType: result.imageBlock.mimeType,
      });
    }
    return jsonRpcOk(id, {
      isError: result.isError,
      content,
      structuredContent: result.data,
    });
  }

  return jsonRpcErr(id, -32601, `Method not found: ${String(method)}`);
}
