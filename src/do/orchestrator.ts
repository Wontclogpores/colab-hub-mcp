import type {
  Env,
  GpuProfile,
  JobLogRow,
  JobRow,
  SqlStorageLike,
  TxRunner,
} from "../types";
import { isValidGpuProfile } from "../types";
import { randomHex, sha256Hex, signReauthUrl, timingSafeEqualStr } from "../utils/crypto";
import { getRecipe, listCapabilities } from "../recipes/registry";
import { appendJobLog, pruneStorage } from "./schema";
import {
  cleanupBackoffMs,
  computeNextAlarmAt,
  DAY_6_MS,
  getAuthRow,
  getPoolOccupancy,
  getTgRateLimitedUntil,
  HEARTBEAT_WATCHDOG_MS,
  pickNextEligibleJob,
  provisionBackoffMs,
  START_WATCHDOG_MS,
  STARTUP_GRACE_MS,
  tgBackoffMs,
} from "./scheduler";
import {
  applyColabWebhook,
  cancelJobState,
  cascadeBlockedByFailure,
  enqueueSubmission,
  resumeJobState,
  type ColabWebhookPayload,
  type StageSubmitInput,
} from "./state";
import {
  getValidGoogleAccessToken,
  handleGoogleOAuthCallback,
  startGoogleOAuth,
} from "../auth/google";
import { DriveClient, extractDriveIdFromUrl } from "../drive/client";
import { ColabClient } from "../colab/client";
import { buildBootstrapPython } from "../colab/bootstrap";
import { escapeHtml, TelegramClient } from "../telegram/client";
import { handleTelegramWebhook } from "../telegram/webhook";

export interface AlarmAdapter {
  setAlarm(timeMs: number): void | Promise<void>;
  deleteAlarm(): void | Promise<void>;
}

export interface McpToolResult {
  isError: boolean;
  data: unknown;
}

const MAX_CUSTOM_CODE_BYTES = 65_536;
const MAX_PARAMS_JSON_BYTES = 81_920;
const MAX_PIPELINE_STAGES = 5;
const REAUTH_ALERT_DEBOUNCE_MS = 3_600_000;

function byteLen(s: string): number {
  return new TextEncoder().encode(s).byteLength;
}

export class OrchestratorCore {
  private readonly drive: DriveClient;
  private readonly colab: ColabClient;
  private readonly tg: TelegramClient;
  private baseUrl: string;

  constructor(
    private readonly env: Env,
    private readonly sql: SqlStorageLike,
    private readonly tx: TxRunner,
    private readonly alarm: AlarmAdapter,
    initialBaseUrl: string,
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init),
    private readonly nowFn: () => number = () => Date.now()
  ) {
    this.drive = new DriveClient(sql, fetchImpl);
    this.colab = new ColabClient(fetchImpl);
    this.tg = new TelegramClient(env, sql, fetchImpl);
    this.baseUrl = initialBaseUrl;
  }

  setBaseUrl(origin: string): void {
    if (origin && origin.startsWith("http")) {
      this.baseUrl = origin;
      this.sql.exec(
        `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('worker_base_url', ?, ?)`,
        origin,
        this.nowFn()
      );
    }
  }

  private getBaseUrl(): string {
    if (this.baseUrl) return this.baseUrl;
    const row = this.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'worker_base_url' LIMIT 1`)
      .toArray()[0];
    return row?.value ?? "https://colab-hub.workers.dev";
  }

  private getCaps(): { gpu: number; cpu: number } {
    return {
      gpu: Math.max(1, Number(this.env.MAX_CONCURRENT_GPU) || 1),
      cpu: Math.max(1, Number(this.env.MAX_CONCURRENT_CPU) || 2),
    };
  }

  async recomputeNextAlarm(): Promise<number | null> {
    const nextAt = computeNextAlarmAt(this.sql, this.nowFn(), this.getCaps());
    if (nextAt === null) {
      await this.alarm.deleteAlarm();
    } else {
      await this.alarm.setAlarm(nextAt);
    }
    return nextAt;
  }

  private async maybeSendReauthAlert(reason: string, urgentRuntime?: string): Promise<void> {
    const now = this.nowFn();
    const auth = getAuthRow(this.sql);
    if (
      auth?.reauth_alerted_at &&
      now - auth.reauth_alerted_at < REAUTH_ALERT_DEBOUNCE_MS &&
      !urgentRuntime
    ) {
      return;
    }
    const link = await signReauthUrl(this.getBaseUrl(), this.env.ADMIN_SECRET, 3600, now);
    const runtimeNote = urgentRuntime
      ? `\n🚨 <b>Runtime masih aktif:</b> <code>${escapeHtml(urgentRuntime)}</code> (menunggu OAuth untuk dimatikan).`
      : "";
    await this.tg.sendReply(
      `🔑 <b>Perlu Re-Auth Google OAuth</b>\n• Alasan: ${escapeHtml(reason)}${runtimeNote}\n\nKlik tombol di bawah untuk menyambungkan ulang (job tertunda akan lanjut otomatis):`,
      [[{ text: "🔗 Re-Auth Google 1-Klik", url: link }]],
      { nowMs: now }
    );
    if (auth) {
      this.sql.exec(
        `UPDATE oauth_tokens SET reauth_alerted_at = ? WHERE provider = 'google'`,
        now
      );
    }
  }

  // =========================================================================
  // 8 ANTI-TIMEOUT MCP TOOLS
  // =========================================================================

  async callMcpTool(name: string, args: Record<string, unknown>): Promise<McpToolResult> {
    const now = this.nowFn();

    if (name === "list_capabilities") {
      const zone = typeof args.zone === "string" ? args.zone : undefined;
      const recipe = typeof args.recipe === "string" ? args.recipe : undefined;
      return { isError: false, data: listCapabilities(zone, recipe) };
    }

    if (name === "list_gpu_profiles") {
      const refresh = args.refresh === true;
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      const specs = await this.colab.listRuntimeSpecs(
        tok.ok ? tok.accessToken : null,
        this.sql,
        { refresh, nowMs: now }
      );
      return {
        isError: false,
        data: {
          available_profiles: specs.available_profiles,
          stale: specs.stale,
          oauth_connected: tok.ok,
          oauth_note: tok.ok ? undefined : tok.message,
          specs: specs.specs,
        },
      };
    }

    if (name === "list_drive_files") {
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) {
        return { isError: true, data: { error: tok.message } };
      }
      try {
        const area = typeof args.area === "string" ? args.area : "inbox";
        const subpath = typeof args.subpath === "string" ? args.subpath : undefined;
        const query = typeof args.query === "string" ? args.query : undefined;
        const limit =
          typeof args.limit === "number" && Number.isFinite(args.limit) ? args.limit : 20;
        const res = await this.drive.listDriveFiles(tok.accessToken, {
          area,
          subpath,
          query,
          limit,
          nowMs: now,
        });
        return { isError: false, data: res };
      } catch (err) {
        return { isError: true, data: { error: String(err) } };
      }
    }

    if (name === "submit_colab_job") {
      return this.handleSubmitColabJob(args, now);
    }

    if (name === "get_job_status") {
      const jobId = typeof args.job_id === "string" ? args.job_id : undefined;
      const pipelineId = typeof args.pipeline_id === "string" ? args.pipeline_id : undefined;
      if (jobId) {
        const job = this.sql
          .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
          .toArray()[0];
        if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };
        return { isError: false, data: this.sanitizeJobForMcp(job) };
      }
      if (pipelineId) {
        const stages = this.sql
          .exec<JobRow>(`SELECT * FROM jobs WHERE pipeline_id = ? ORDER BY stage_index ASC`, pipelineId)
          .toArray();
        if (stages.length === 0) {
          return { isError: true, data: { error: `Pipeline ${pipelineId} tidak ditemukan.` } };
        }
        return {
          isError: false,
          data: {
            pipeline_id: pipelineId,
            stages: stages.map((j) => this.sanitizeJobForMcp(j)),
          },
        };
      }
      const recent = this.sql
        .exec<JobRow>(`SELECT * FROM jobs ORDER BY created_at DESC LIMIT 10`)
        .toArray();
      return {
        isError: false,
        data: {
          pool_occupancy: getPoolOccupancy(this.sql),
          pool_caps: this.getCaps(),
          recent_jobs: recent.map((j) => this.sanitizeJobForMcp(j)),
        },
      };
    }

    if (name === "get_job_logs") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const rawLimit =
        typeof args.limit === "number" && Number.isFinite(args.limit) ? args.limit : 30;
      const limit = Math.max(1, Math.min(100, Math.floor(rawLimit)));
      const liveTail = args.live_tail === true;
      const job = this.sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
        .toArray()[0];
      if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };

      let liveOutput: string | null = null;
      if (liveTail && job.status === "running" && job.runtime_name) {
        liveOutput = await this.fetchLiveLogTail(job);
      }
      const rows = this.sql
        .exec<JobLogRow>(
          `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT ?`,
          jobId,
          limit
        )
        .toArray()
        .reverse();
      return {
        isError: false,
        data: {
          job_id: jobId,
          status: job.status,
          live_tail: liveOutput,
          logs: rows,
        },
      };
    }

    if (name === "read_job_summary") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const job = this.sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
        .toArray()[0];
      if (!job) return { isError: true, data: { error: `Job ${jobId} tidak ditemukan.` } };

      if (!job.summary_file_id) {
        const logs = this.sql
          .exec<JobLogRow>(
            `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 20`,
            jobId
          )
          .toArray()
          .reverse();
        return {
          isError: false,
          data: {
            job_id: jobId,
            status: job.status,
            summary_available: false,
            error_msg: job.error_msg,
            drive_output_url: job.drive_output_url,
            recent_logs: logs,
          },
        };
      }

      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) {
        return { isError: true, data: { error: tok.message } };
      }
      try {
        const summary = await this.drive.readDriveFileRange(tok.accessToken, job.summary_file_id, 65_536, 8000);
        return {
          isError: false,
          data: {
            job_id: jobId,
            status: job.status,
            summary_available: true,
            drive_output_url: job.drive_output_url,
            summary_markdown: summary,
          },
        };
      } catch (err) {
        return { isError: true, data: { error: `Gagal membaca summary dari Drive: ${String(err)}` } };
      }
    }

    if (name === "control_job") {
      const jobId = typeof args.job_id === "string" ? args.job_id : "";
      const action = typeof args.action === "string" ? args.action : "";
      if (action === "cancel") {
        const res = cancelJobState(this.sql, this.tx, jobId, now);
        if (!res.ok) return { isError: true, data: { error: res.error } };
        await this.recomputeNextAlarm();
        return {
          isError: false,
          data: {
            job_id: jobId,
            action: "cancel",
            already_terminal: Boolean(res.already_terminal),
            status: res.job?.status,
          },
        };
      }
      if (action === "resume") {
        const res = resumeJobState(this.sql, this.tx, jobId, now);
        if (!res.ok) return { isError: true, data: { error: res.error, code: res.code } };
        await this.recomputeNextAlarm();
        return {
          isError: false,
          data: {
            job_id: jobId,
            action: "resume",
            status: res.job?.status,
            unblocked_stages: res.unblocked_stages ?? 0,
          },
        };
      }
      return {
        isError: true,
        data: { error: `Action '${action}' tidak valid. Gunakan 'cancel' atau 'resume'.` },
      };
    }

    return { isError: true, data: { error: `Unknown MCP tool: ${name}` } };
  }

  private sanitizeJobForMcp(job: JobRow): Record<string, unknown> {
    let safeParams: Record<string, unknown> = {};
    try {
      const parsed = JSON.parse(job.params_json) as Record<string, unknown>;
      const { custom_code: _omitted, ...rest } = parsed;
      safeParams = rest;
      if (typeof _omitted === "string") {
        safeParams.custom_code_bytes = byteLen(_omitted);
      }
    } catch {
      safeParams = {};
    }
    return {
      job_id: job.id,
      pipeline_id: job.pipeline_id,
      stage_index: job.stage_index,
      depends_on_job_id: job.depends_on_job_id,
      name: job.name,
      recipe: job.recipe,
      gpu_profile: job.gpu_profile,
      pool: job.pool,
      status: job.status,
      runtime_cleanup_state: job.runtime_cleanup_state,
      progress_pct: job.progress_pct,
      progress_msg: job.progress_msg,
      params: safeParams,
      drive_input: job.drive_input,
      drive_output_folder: job.drive_output_folder,
      drive_output_url: job.drive_output_url,
      result_files: job.result_files_json ? JSON.parse(job.result_files_json) : [],
      error_msg: job.error_msg,
      created_at: job.created_at,
      started_at: job.started_at,
      finished_at: job.finished_at,
    };
  }

  private async handleSubmitColabJob(
    args: Record<string, unknown>,
    now: number
  ): Promise<McpToolResult> {
    const confirmHighCost = args.confirm_high_cost === true;
    const defaultMin = Number(this.env.DEFAULT_MAX_RUNTIME_MINUTES) || 90;
    const rawStages = Array.isArray(args.stages) ? (args.stages as Array<Record<string, unknown>>) : null;

    const normalizedStages: StageSubmitInput[] = [];
    const jobName = typeof args.name === "string" && args.name.trim() ? args.name.trim() : "Colab Job";

    const inputsToValidate: Array<Record<string, unknown>> = rawStages
      ? rawStages
      : [
          {
            name: jobName,
            recipe: args.recipe,
            gpu_profile: args.gpu_profile,
            params: args.recipe_params ?? args.params,
            custom_code: args.custom_code,
            needs_hf_token: args.needs_hf_token,
            drive_input: args.drive_input,
            output_subpath: args.output_subpath,
            max_runtime_minutes: args.max_runtime_minutes,
          },
        ];

    if (inputsToValidate.length === 0 || inputsToValidate.length > MAX_PIPELINE_STAGES) {
      return {
        isError: true,
        data: { error: `Jumlah stage harus antara 1 sampai ${MAX_PIPELINE_STAGES}.` },
      };
    }

    const highCostReasons: string[] = [];

    for (let i = 0; i < inputsToValidate.length; i++) {
      const s = inputsToValidate[i]!;
      const recipeName = typeof s.recipe === "string" ? s.recipe : "";
      const def = getRecipe(recipeName);
      if (!def) {
        return {
          isError: true,
          data: { error: `Stage ${i}: recipe '${recipeName}' tidak dikenal. Panggil list_capabilities untuk daftar recipe.` },
        };
      }
      if (!def.runnable) {
        return {
          isError: true,
          data: {
            error: `Stage ${i}: recipe '${recipeName}' dijadwalkan di Wave 2 (belum aktif di Wave 1). Gunakan 'custom_script' jika perlu menjalankannya sekarang.`,
          },
        };
      }

      const rawGpu = typeof s.gpu_profile === "string" ? s.gpu_profile : def.default_gpu_profile;
      if (!isValidGpuProfile(rawGpu)) {
        return {
          isError: true,
          data: { error: `Stage ${i}: gpu_profile '${rawGpu}' tidak valid. Pilihan: cpu, cpu_highram, t4, l4, a100.` },
        };
      }

      const params =
        s.params && typeof s.params === "object" && !Array.isArray(s.params)
          ? (s.params as Record<string, unknown>)
          : {};
      const customCode =
        typeof s.custom_code === "string"
          ? s.custom_code
          : typeof params.custom_code === "string"
            ? params.custom_code
            : undefined;

      if (recipeName === "custom_script") {
        if (!customCode || !customCode.trim()) {
          return { isError: true, data: { error: `Stage ${i}: custom_script memerlukan parameter custom_code.` } };
        }
        if (byteLen(customCode) > MAX_CUSTOM_CODE_BYTES) {
          return {
            isError: true,
            data: { error: `Stage ${i}: ukuran custom_code melebihi batas 64 KB (${byteLen(customCode)} B).` },
          };
        }
      }

      const serializedParams = JSON.stringify(
        customCode !== undefined ? { ...params, custom_code: customCode } : params
      );
      if (byteLen(serializedParams) > MAX_PARAMS_JSON_BYTES) {
        return {
          isError: true,
          data: { error: `Stage ${i}: ukuran params_json melebihi batas 80 KB.` },
        };
      }

      const needsHf =
        s.needs_hf_token === true ||
        (recipeName === "audio_lecture_pipeline" && params.diarize === true);
      if (needsHf && !this.env.HF_TOKEN) {
        return {
          isError: true,
          data: {
            error: `Stage ${i}: memerlukan HF_TOKEN (mis. pyannote diarization), namun secret HF_TOKEN belum disetel di Cloudflare Worker.`,
          },
        };
      }

      const maxMin =
        typeof s.max_runtime_minutes === "number" ? s.max_runtime_minutes : defaultMin;
      if (rawGpu === "a100") {
        highCostReasons.push(`Stage ${i} menggunakan GPU A100`);
      }
      if (maxMin > 120) {
        highCostReasons.push(`Stage ${i} berdurasi maks ${maxMin} menit (> 120m)`);
      }

      normalizedStages.push({
        name: typeof s.name === "string" && s.name.trim() ? s.name.trim() : `${jobName} #${i + 1}`,
        recipe: recipeName,
        gpu_profile: rawGpu,
        params,
        custom_code: customCode,
        needs_hf_token: needsHf,
        drive_input:
          typeof s.drive_input === "string"
            ? s.drive_input
            : s.drive_input === null
              ? null
              : undefined,
        output_subpath: typeof s.output_subpath === "string" ? s.output_subpath : undefined,
        max_runtime_minutes: maxMin,
      });
    }

    if (highCostReasons.length > 0 && !confirmHighCost) {
      return {
        isError: false,
        data: {
          requires_confirmation: true,
          message:
            `Job ini berbiaya Compute Units tinggi (${highCostReasons.join("; ")}). ` +
            `Konfirmasikan terlebih dahulu dengan pengguna, lalu panggil ulang submit_colab_job dengan confirm_high_cost: true.`,
        },
      };
    }

    const res = enqueueSubmission(
      this.sql,
      this.tx,
      {
        name: jobName,
        stages: normalizedStages,
        default_max_runtime_minutes: defaultMin,
      },
      now
    );

    await this.recomputeNextAlarm();

    const first = res.jobs[0]!;
    return {
      isError: false,
      data: {
        job_id: first.id,
        pipeline_id: res.pipeline_id,
        status: first.status,
        drive_output_folder: first.drive_output_folder,
        auth_warning: res.auth_warning
          ? "Google OAuth belum aktif/kedaluwarsa — job ditahan di awaiting_auth. Klik link Re-Auth di Telegram (/auth)."
          : undefined,
        jobs: res.jobs.map((j) => ({
          job_id: j.id,
          stage_index: j.stage_index,
          name: j.name,
          recipe: j.recipe,
          gpu_profile: j.gpu_profile,
          status: j.status,
          drive_output_folder: j.drive_output_folder,
        })),
      },
    };
  }

  // =========================================================================
  // COLAB WEBHOOK (PURE SQLITE, 0 SUBREQUESTS!) & TOKEN BROKER
  // =========================================================================

  private async verifyJobSecret(jobId: string, rawSecret: string | null): Promise<JobRow | null> {
    if (!rawSecret) return null;
    const job = this.sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
      .toArray()[0];
    if (!job || !job.job_secret_hash) return null;
    const hash = await sha256Hex(rawSecret);
    if (!(await timingSafeEqualStr(hash, job.job_secret_hash))) return null;
    return job;
  }

  async handleColabWebhook(
    jobId: string,
    rawSecret: string | null,
    payload: ColabWebhookPayload
  ): Promise<Response> {
    const job = await this.verifyJobSecret(jobId, rawSecret);
    if (!job) {
      return new Response(JSON.stringify({ error: "unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }

    const applied = applyColabWebhook(this.sql, this.tx, jobId, payload, this.nowFn());
    await this.recomputeNextAlarm();
    return new Response(JSON.stringify(applied), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleTokenBroker(jobId: string, rawSecret: string | null): Promise<Response> {
    const now = this.nowFn();
    const job = await this.verifyJobSecret(jobId, rawSecret);
    if (!job || (job.status !== "running" && job.status !== "starting")) {
      return new Response(JSON.stringify({ error: "unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      });
    }

    // Refresh heartbeat on EVERY authenticated token broker call (prevents 10m watchdog killing 15m re-auth rescue!)
    this.sql.exec(`UPDATE jobs SET last_heartbeat_at = ? WHERE id = ?`, now, jobId);

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        this.sql.exec(
          `UPDATE jobs SET progress_msg = '⏸️ Menunggu Re-Auth Google (klik link di Telegram)', tg_notify_pending = 1 WHERE id = ?`,
          jobId
        );
        await this.maybeSendReauthAlert("Token Google kedaluwarsa di tengah job aktif — job menunggu hingga 15 menit");
        await this.recomputeNextAlarm();
        return new Response(
          JSON.stringify({ error: "google_reauth_required", retry_after_sec: 30 }),
          { status: 503, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({ error: "transient_oauth_error", retry_after_sec: 15 }),
        { status: 503, headers: { "Content-Type": "application/json" } }
      );
    }

    const body: Record<string, string> = {
      drive_access_token: tok.accessToken,
    };
    if (job.needs_hf_token === 1 && this.env.HF_TOKEN) {
      body.hf_token = this.env.HF_TOKEN;
    }
    if (job.needs_shamela_creds === 1 && this.env.SHAMELA_MCP_URL) {
      body.shamela_mcp_url = this.env.SHAMELA_MCP_URL;
      if (this.env.SHAMELA_MCP_TOKEN) {
        body.shamela_mcp_token = this.env.SHAMELA_MCP_TOKEN;
      }
    }

    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
    });
  }

  // =========================================================================
  // OAUTH, ADMIN & TELEGRAM WEBHOOK BRIDGES
  // =========================================================================

  async handleOAuthStart(req: Request): Promise<Response> {
    this.setBaseUrl(new URL(req.url).origin);
    return startGoogleOAuth(req, this.env, this.sql, this.nowFn());
  }

  async handleOAuthCallback(req: Request): Promise<Response> {
    const now = this.nowFn();
    this.setBaseUrl(new URL(req.url).origin);
    const { response, resumedJobs } = await handleGoogleOAuthCallback(
      req,
      this.env,
      this.sql,
      this.tx,
      now,
      this.fetchImpl
    );
    if (response.status === 200) {
      await this.recomputeNextAlarm();
      await this.tg.sendReply(
        `✅ <b>Re-Auth Google Berhasil!</b>\n${resumedJobs > 0 ? `Melanjutkan <b>${resumedJobs}</b> job tertunda secara otomatis.` : "Colab-Hub siap digunakan."}`,
        undefined,
        { nowMs: now }
      );
    }
    return response;
  }

  async handleAdminSetup(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const setup = await this.tg.setupBotWebhookAndCommands(origin);
    if (!setup.ok) {
      return new Response(JSON.stringify(setup), {
        status: 502,
        headers: { "Content-Type": "application/json" },
      });
    }
    const authLink = await signReauthUrl(origin, this.env.ADMIN_SECRET, 3600, this.nowFn());
    await this.tg.sendReply(
      `🚀 <b>Colab-Hub Telegram Control Center Aktif!</b>\nGunakan <code>/menu</code> kapan saja.\n\nJika belum menghubungkan Google OAuth, klik tombol di bawah:`,
      [[{ text: "🔗 Hubungkan Google OAuth (1-Klik)", url: authLink }]],
      { nowMs: this.nowFn() }
    );
    return new Response(JSON.stringify({ ok: true, webhook_registered: true, auth_link: authLink }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleAdminAuthLink(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const authLink = await signReauthUrl(origin, this.env.ADMIN_SECRET, 3600, this.nowFn());
    await this.tg.sendReply(
      `🔑 <b>Link Re-Auth Google (Berlaku 60 Menit)</b>`,
      [[{ text: "🔗 Login / Re-Auth Google (1-Klik)", url: authLink }]],
      { nowMs: this.nowFn() }
    );
    return new Response(JSON.stringify({ ok: true, auth_link: authLink }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleAdminColabProbe(): Promise<Response> {
    const tok = await getValidGoogleAccessToken(this.env, this.sql, this.nowFn(), this.fetchImpl);
    if (!tok.ok) {
      return new Response(JSON.stringify({ ok: false, error: tok.message }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    const probe = await this.colab.probeRaw(tok.accessToken);
    return new Response(JSON.stringify({ ok: true, probe }, null, 2), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async handleTelegram(req: Request): Promise<Response> {
    const origin = new URL(req.url).origin;
    this.setBaseUrl(origin);
    const now = this.nowFn();
    return handleTelegramWebhook(req, this.env, {
      sql: this.sql,
      tx: this.tx,
      tg: this.tg,
      baseUrl: origin,
      scheduleAlarm: async () => {
        await this.recomputeNextAlarm();
      },
      listInboxFiles: async () => {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) throw new Error(tok.message);
        const res = await this.drive.listDriveFiles(tok.accessToken, {
          area: "inbox",
          limit: 10,
          timeoutMs: 4000,
          nowMs: now,
        });
        return res.files;
      },
      readSummaryText: async (summaryFileId: string) => {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (!tok.ok) throw new Error(tok.message);
        return this.drive.readDriveFileRange(tok.accessToken, summaryFileId, 8192, 4000);
      },
      fetchLiveLogTail: async (job: JobRow) => this.fetchLiveLogTail(job, 4000),
      nowMs: now,
    });
  }

  private async fetchLiveLogTail(job: JobRow, timeoutMs = 5000): Promise<string | null> {
    if (!job.runtime_name) return null;
    const tok = await getValidGoogleAccessToken(this.env, this.sql, this.nowFn(), this.fetchImpl);
    if (!tok.ok) return null;
    const code =
      "import os\np='/tmp/job.log'\nprint(''.join(open(p,errors='ignore').readlines()[-40:]) if os.path.exists(p) else '(no log yet)')";
    const res = await this.colab.executeCode(tok.accessToken, job.runtime_name, code, timeoutMs);
    return res.ok ? res.output : null;
  }

  // =========================================================================
  // DETERMINISTIC 5-STEP ALARM ENGINE
  // =========================================================================

  async runAlarmTick(): Promise<void> {
    const now = this.nowFn();
    try {
      // STEP 1: Teardown First (max 2 due pending_delete jobs when auth_state = 'valid')
      await this.alarmStepTeardown(now);

      // STEP 2: Watchdogs (max 2 probes: stuck starting/cancelling, hard deadline, 3m grace, 10m HB)
      await this.alarmStepWatchdogs(now);

      // STEP 3: Provision AT MOST 1 eligible queued job
      await this.alarmStepProvisionOne(now);

      // STEP 4: Pending Telegram Cards (max 2), Pending Photo (max 1), Day-6 Reminder
      await this.alarmStepTelegramAndReminders(now);
    } finally {
      // STEP 5: Guaranteed opportunistic prune + deterministic reschedule even on error
      try {
        pruneStorage(this.sql, this.nowFn());
      } catch {
        // ignore prune failure
      }
      await this.recomputeNextAlarm();
    }
  }

  private async alarmStepTeardown(now: number): Promise<void> {
    const auth = getAuthRow(this.sql);
    if (!auth || auth.auth_state !== "valid") return;

    const due = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE runtime_cleanup_state = 'pending_delete'
           AND (next_cleanup_at IS NULL OR next_cleanup_at <= ?)
         ORDER BY next_cleanup_at ASC LIMIT 2`,
        now
      )
      .toArray();
    if (due.length === 0) return;

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant") {
        // Do NOT increment cleanup_attempts! Pause until re-auth.
        await this.maybeSendReauthAlert(
          "OAuth kedaluwarsa saat mematikan runtime Colab",
          due[0]!.runtime_name ?? undefined
        );
      } else {
        // Transient OAuth error: back off 30s to prevent 250ms alarm spin loop
        for (const job of due) {
          this.sql.exec(`UPDATE jobs SET next_cleanup_at = ? WHERE id = ?`, now + 30_000, job.id);
        }
      }
      return;
    }

    for (const job of due) {
      if (!job.runtime_name) {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
        continue;
      }

      const res = await this.colab.deleteRuntime(tok.accessToken, job.runtime_name);
      if (res === "deleted") {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
        appendJobLog(this.sql, job.id, "info", `Runtime ${job.runtime_name} berhasil dimatikan`, now);
      } else if (res === "auth_expired") {
        this.sql.exec(
          `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
          now
        );
        await this.maybeSendReauthAlert(
          "OAuth kedaluwarsa saat delete_runtime",
          job.runtime_name
        );
        return;
      } else {
        // Verify via list_runtimes before retrying
        const listed = await this.colab.listRuntimes(tok.accessToken);
        if (listed.ok && !listed.runtimes.includes(job.runtime_name)) {
          this.sql.exec(
            `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
            job.id
          );
          continue;
        }
        const nextAttempts = job.cleanup_attempts + 1;
        if (nextAttempts >= 5) {
          this.sql.exec(
            `UPDATE jobs SET runtime_cleanup_state = 'leaked_alerted', cleanup_attempts = ?, next_cleanup_at = NULL WHERE id = ?`,
            nextAttempts,
            job.id
          );
          await this.tg.sendReply(
            `🚨 <b>PERINGATAN GPU LEAK!</b>\nGagal mematikan runtime Colab 5x berturut-turut:\n• Job: <code>${job.id}</code>\n• Runtime: <code>${escapeHtml(job.runtime_name)}</code>\nHarap matikan manual dari halaman Google Colab untuk menghemat Compute Units!`,
            undefined,
            { nowMs: now }
          );
        } else {
          const delay = cleanupBackoffMs(nextAttempts);
          this.sql.exec(
            `UPDATE jobs SET cleanup_attempts = ?, next_cleanup_at = ? WHERE id = ?`,
            nextAttempts,
            now + delay,
            job.id
          );
        }
      }
    }
  }

  private async alertUnownedRuntimes(accessToken: string, now: number, context: string): Promise<void> {
    const listed = await this.colab.listRuntimes(accessToken);
    if (!listed.ok || listed.runtimes.length === 0) return;
    const tracked = new Set(
      this.sql
        .exec<{ runtime_name: string }>(
          `SELECT runtime_name FROM jobs
           WHERE runtime_name IS NOT NULL
             AND (status IN ('starting','running','cancelling') OR runtime_cleanup_state IN ('active','pending_delete'))`
        )
        .toArray()
        .map((r) => r.runtime_name)
    );
    const unowned = listed.runtimes.filter((r) => !tracked.has(r));
    if (unowned.length > 0) {
      await this.tg.sendReply(
        `⚠️ <b>Info Runtime Colab (${escapeHtml(context)})</b>\nTerdeteksi runtime aktif yang tidak tercatat di Colab-Hub (bisa jadi notebook browser manual Anda atau sisa crash):\n${unowned.map((r) => `• <code>${escapeHtml(r)}</code>`).join("\n")}`,
        undefined,
        { nowMs: now }
      );
    }
  }

  private async alarmStepWatchdogs(now: number): Promise<void> {
    let probes = 0;

    // 1. Overdue starting (> 90s, BOTH runtime_name IS NULL and NOT NULL)
    const stuckStarting = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE status = 'starting'
           AND COALESCE(provision_started_at, created_at) + ? <= ?
         LIMIT 2`,
        START_WATCHDOG_MS,
        now
      )
      .toArray();

    for (const j of stuckStarting) {
      if (j.runtime_name !== null) {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Bootstrap Colab gagal / DO restart setelah create_runtime',
               runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          now,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index);
      } else if (j.provision_attempts < 3) {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'queued', next_provision_at = ?, progress_msg = 'Mencoba ulang provision (idempotent)...'
           WHERE id = ?`,
          now + provisionBackoffMs(j.provision_attempts),
          j.id
        );
      } else {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Provision Colab gagal 3x (timeout/DO restart)',
               tg_notify_pending = 1
           WHERE id = ?`,
          now,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index);
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (tok.ok && probes < 2) {
          probes++;
          await this.alertUnownedRuntimes(tok.accessToken, now, `Provision 3x gagal ${j.id}`);
        }
      }
    }

    // 2. Overdue cancelling (> 90s with runtime_name IS NULL)
    const stuckCancelling = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE status = 'cancelling'
           AND COALESCE(provision_started_at, created_at) + ? <= ?
         LIMIT 2`,
        START_WATCHDOG_MS,
        now
      )
      .toArray();

    for (const j of stuckCancelling) {
      if (j.runtime_name !== null) {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = ?, job_secret_hash = NULL,
               runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          now,
          j.id
        );
      } else {
        const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
        if (tok.ok && probes < 2) {
          probes++;
          await this.alertUnownedRuntimes(tok.accessToken, now, `Cancel mid-provision ${j.id}`);
        }
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = ?, job_secret_hash = NULL, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          j.id
        );
      }
    }

    // 3. Running jobs: hard max_runtime_sec, 3m startup grace, 10m heartbeat silence
    const running = this.sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE status = 'running'`)
      .toArray();

    for (const j of running) {
      const started = j.started_at ?? j.created_at;
      if (now >= started + j.max_runtime_sec * 1000) {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Melewati batas durasi maksimum (max_runtime_sec)',
               runtime_cleanup_state = CASE WHEN runtime_name IS NOT NULL THEN 'pending_delete' ELSE runtime_cleanup_state END,
               next_cleanup_at = CASE WHEN runtime_name IS NOT NULL THEN ? ELSE next_cleanup_at END,
               tg_notify_pending = 1
           WHERE id = ?`,
          now,
          now,
          j.id
        );
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index);
        appendJobLog(this.sql, j.id, "error", "Job dihentikan oleh hard timeout watchdog", now);
        continue;
      }

      const startupSilent = j.last_heartbeat_at === null && now >= started + STARTUP_GRACE_MS;
      const hbSilent = j.last_heartbeat_at !== null && now >= j.last_heartbeat_at + HEARTBEAT_WATCHDOG_MS;
      if ((!startupSilent && !hbSilent) || probes >= 2) continue;

      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) continue;
      probes++;

      const listed = await this.colab.listRuntimes(tok.accessToken);
      if (listed.ok && j.runtime_name && !listed.runtimes.includes(j.runtime_name)) {
        const upd = this.sql.exec(
          `UPDATE jobs
           SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
               error_msg = 'Colab runtime preempted / terputus',
               runtime_cleanup_state = 'deleted', next_cleanup_at = NULL, tg_notify_pending = 1
           WHERE id = ? AND status = 'running'`,
          now,
          j.id
        );
        if (upd.rowsWritten > 0) {
          cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index);
        }
        continue;
      }

      // Runtime still exists: grab 5s tail then terminate hung job (guarded by AND status = 'running')
      const tail = await this.fetchLiveLogTail(j, 5000);
      if (tail) {
        appendJobLog(this.sql, j.id, "warn", `Watchdog tail: ${tail.slice(-600)}`, now);
      }
      const upd = this.sql.exec(
        `UPDATE jobs
         SET status = 'timed_out', finished_at = ?, job_secret_hash = NULL,
             error_msg = ?,
             runtime_cleanup_state = CASE WHEN runtime_name IS NOT NULL THEN 'pending_delete' ELSE runtime_cleanup_state END,
             next_cleanup_at = CASE WHEN runtime_name IS NOT NULL THEN ? ELSE next_cleanup_at END,
             tg_notify_pending = 1
         WHERE id = ? AND status = 'running'`,
        now,
        startupSilent
          ? "Runner tidak mengirim heartbeat awal dalam 3 menit (crash/bootstrap gagal)"
          : "Runner tidak mengirim heartbeat selama >10 menit (hung/OOM)",
        now,
        j.id
      );
      if (upd.rowsWritten > 0) {
        cascadeBlockedByFailure(this.sql, j.pipeline_id, j.stage_index);
      }
    }
  }

  private async alarmStepProvisionOne(now: number): Promise<void> {
    const job = pickNextEligibleJob(this.sql, now, this.getCaps());
    if (!job) return;

    const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "invalid_grant" || tok.reason === "not_connected") {
        this.sql.exec(
          `UPDATE jobs SET status = 'awaiting_auth', progress_msg = 'Menunggu re-auth Google OAuth', tg_notify_pending = 1 WHERE id = ?`,
          job.id
        );
        await this.maybeSendReauthAlert(tok.message);
      } else {
        this.sql.exec(`UPDATE jobs SET next_provision_at = ? WHERE id = ?`, now + 30_000, job.id);
      }
      return;
    }

    // Resolve $PREV_OUTPUT or drive.google.com URL before provisioning
    let resolvedInput = job.drive_input;
    if (resolvedInput === "$PREV_OUTPUT" && job.depends_on_job_id) {
      const parent = this.sql
        .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, job.depends_on_job_id)
        .toArray()[0];
      resolvedInput = parent?.drive_output_folder_id ?? null;
      this.sql.exec(`UPDATE jobs SET drive_input = ? WHERE id = ?`, resolvedInput, job.id);
    } else if (resolvedInput) {
      const extracted = extractDriveIdFromUrl(resolvedInput);
      if (extracted) {
        resolvedInput = extracted;
        this.sql.exec(`UPDATE jobs SET drive_input = ? WHERE id = ?`, resolvedInput, job.id);
      }
    }

    // Ensure Drive folders + create job output folder if NULL (reused on checkpoint resume!)
    let folders;
    let outFolderId = job.drive_output_folder_id;
    let outFolderUrl = job.drive_output_url;
    try {
      folders = await this.drive.ensureDriveFolders(tok.accessToken, now);
      if (!outFolderId) {
        const created = await this.drive.createJobOutputFolder(
          tok.accessToken,
          job.drive_output_folder,
          now
        );
        outFolderId = created.id;
        outFolderUrl = created.url;
        this.sql.exec(
          `UPDATE jobs SET drive_output_folder_id = ?, drive_output_url = ? WHERE id = ?`,
          outFolderId,
          outFolderUrl,
          job.id
        );
      }
    } catch (err) {
      this.sql.exec(
        `UPDATE jobs SET next_provision_at = ?, progress_msg = ? WHERE id = ?`,
        now + 30_000,
        `Menunggu Google Drive siap: ${String(err).slice(0, 120)}`,
        job.id
      );
      return;
    }

    // Resolve Colab runtime spec
    const specRes = await this.colab.resolveRuntimeSpec(job.gpu_profile, tok.accessToken, this.sql, now);
    if (!specRes.ok) {
      this.sql.exec(
        `UPDATE jobs SET status = 'failed', finished_at = ?, error_msg = ?, tg_notify_pending = 1 WHERE id = ?`,
        now,
        specRes.message,
        job.id
      );
      cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index);
      return;
    }

    // Mark starting BEFORE create_runtime, guarded by AND status = 'queued' (prevents resurrecting a job cancelled during Drive/spec await!)
    const nextAttempt = job.provision_attempts + 1;
    const claimed = this.sql.exec(
      `UPDATE jobs
       SET status = 'starting', provision_started_at = ?, provision_attempts = ?, next_provision_at = NULL,
           progress_msg = 'Menyalakan runtime Colab...'
       WHERE id = ? AND status = 'queued'`,
      now,
      nextAttempt,
      job.id
    );
    if (claimed.rowsWritten === 0) {
      return;
    }

    const created = await this.colab.createRuntime(tok.accessToken, specRes.spec, job.request_id);
    if (!created.ok) {
      // CRITICAL RACE CHECK: re-read status before writing retry/failed state so a concurrent cancel is NEVER resurrected!
      const cur = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
      if (cur.status === "cancelling" || cur.status === "cancelled") {
        this.sql.exec(
          `UPDATE jobs
           SET status = 'cancelled', finished_at = COALESCE(finished_at, ?), job_secret_hash = NULL, tg_notify_pending = 1
           WHERE id = ?`,
          now,
          job.id
        );
        return;
      }
      if (created.authExpired) {
        this.sql.exec(`UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`, now);
        this.sql.exec(`UPDATE jobs SET status = 'awaiting_auth', tg_notify_pending = 1 WHERE id = ? AND status = 'starting'`, job.id);
        await this.maybeSendReauthAlert("OAuth kedaluwarsa saat create_runtime");
      } else if (created.retryable && nextAttempt < 3) {
        this.sql.exec(
          `UPDATE jobs SET status = 'queued', next_provision_at = ?, progress_msg = ? WHERE id = ? AND status = 'starting'`,
          now + provisionBackoffMs(nextAttempt),
          `Colab sibuk (${created.message.slice(0, 100)}), mencoba ulang...`,
          job.id
        );
      } else {
        const failedUpd = this.sql.exec(
          `UPDATE jobs SET status = 'failed', finished_at = ?, error_msg = ?, tg_notify_pending = 1 WHERE id = ? AND status = 'starting'`,
          now,
          created.message.slice(0, 500),
          job.id
        );
        if (failedUpd.rowsWritten > 0) {
          cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index);
        }
      }
      return;
    }

    const runtimeName = created.runtimeName;

    // CRITICAL RACE CHECK: synchronously re-read status right after createRuntime resolves!
    const afterCreate = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
    if (afterCreate.status === "cancelling" || afterCreate.status === "cancelled") {
      this.sql.exec(
        `UPDATE jobs
         SET status = 'cancelled', finished_at = COALESCE(finished_at, ?),
             runtime_name = ?, runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?,
             job_secret_hash = NULL, tg_notify_pending = 1
         WHERE id = ?`,
        now,
        runtimeName,
        now,
        job.id
      );
      // Immediately attempt delete_runtime right here
      const delRes = await this.colab.deleteRuntime(tok.accessToken, runtimeName);
      if (delRes === "deleted") {
        this.sql.exec(
          `UPDATE jobs SET runtime_cleanup_state = 'deleted', next_cleanup_at = NULL WHERE id = ?`,
          job.id
        );
      }
      return;
    }

    // Generate raw 32-byte job_secret ONLY here in memory; commit SHA-256 hash before execute_code
    const rawJobSecret = randomHex(32);
    const jobSecretHash = await sha256Hex(rawJobSecret);
    this.sql.exec(
      `UPDATE jobs
       SET runtime_name = ?, runtime_cleanup_state = 'active', job_secret_hash = ?
       WHERE id = ?`,
      runtimeName,
      jobSecretHash,
      job.id
    );

    let parsedParams: Record<string, unknown> = {};
    try {
      parsedParams = JSON.parse(job.params_json) as Record<string, unknown>;
    } catch {
      parsedParams = {};
    }

    const bootstrapCode = buildBootstrapPython(
      {
        job_id: job.id,
        job_secret: rawJobSecret,
        worker_base_url: this.getBaseUrl(),
        recipe: job.recipe,
        params: parsedParams,
        drive_input: resolvedInput,
        drive_folder_ids: {
          ...folders,
          job_output: outFolderId,
        },
        resume_from_checkpoint: job.resume_from_checkpoint === 1,
        max_runtime_sec: job.max_runtime_sec,
        cache_hf_to_drive: this.env.CACHE_HF_TO_DRIVE !== "false",
        recipe_repo_raw_url: this.env.RECIPE_REPO_RAW_URL,
      },
      {
        recipeRepoRawUrl: this.env.RECIPE_REPO_RAW_URL,
        githubToken: this.env.GITHUB_TOKEN,
      }
    );

    const execRes = await this.colab.executeCode(tok.accessToken, runtimeName, bootstrapCode, 20_000);
    const bootstrapSucceeded = execRes.ok && execRes.output.includes("BOOTSTRAP_OK");
    if (!bootstrapSucceeded) {
      const detail = execRes.ok
        ? `Bootstrap Python error: ${execRes.output.slice(0, 450)}`
        : `Bootstrap execute_code gagal: ${execRes.error ?? "unknown"}`;
      const failExec = this.sql.exec(
        `UPDATE jobs
         SET status = 'failed', finished_at = ?, job_secret_hash = NULL,
             error_msg = ?, runtime_cleanup_state = 'pending_delete', next_cleanup_at = ?,
             tg_notify_pending = 1
         WHERE id = ? AND status = 'starting'`,
        now,
        detail.slice(0, 500),
        now,
        job.id
      );
      if (failExec.rowsWritten > 0) {
        cascadeBlockedByFailure(this.sql, job.pipeline_id, job.stage_index);
        appendJobLog(this.sql, job.id, "error", detail.slice(0, 1000), now);
      }
      return;
    }

    // Guard against concurrent cancel during 20s execute_code await!
    const startedUpd = this.sql.exec(
      `UPDATE jobs
       SET status = 'running', started_at = ?, progress_msg = 'Menjalankan Colab runner...', tg_notify_pending = 0
       WHERE id = ? AND status = 'starting'`,
      now,
      job.id
    );
    if (startedUpd.rowsWritten === 0) {
      return;
    }
    appendJobLog(this.sql, job.id, "info", `Runtime ${runtimeName} aktif, bootstrap terkirim`, now);

    // Upsert live Telegram card directly (avoids queued->starting flicker)
    const freshRow = this.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
    const tgRes = await this.tg.upsertJobCard(freshRow, now);
    if (!tgRes.ok) {
      this.sql.exec(
        `UPDATE jobs SET tg_notify_pending = 1, tg_notify_attempts = 1, next_tg_notify_at = ? WHERE id = ?`,
        now + tgBackoffMs(1),
        job.id
      );
    }
  }

  private async alarmStepTelegramAndReminders(now: number): Promise<void> {
    const rateUntil = getTgRateLimitedUntil(this.sql);
    if (now < rateUntil) return;

    // 1. Up to 2 pending Telegram job card notifications
    const pendingCards = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE tg_notify_pending = 1
           AND (next_tg_notify_at IS NULL OR next_tg_notify_at <= ?)
         ORDER BY created_at ASC LIMIT 2`,
        now
      )
      .toArray();

    for (const job of pendingCards) {
      const res = await this.tg.upsertJobCard(job, now);
      if (!res.ok) {
        const nextAtt = job.tg_notify_attempts + 1;
        if (nextAtt >= 5 || res.permanentBadRequest) {
          this.sql.exec(
            `UPDATE jobs SET tg_notify_pending = 0, tg_notify_attempts = ?, next_tg_notify_at = NULL WHERE id = ?`,
            nextAtt,
            job.id
          );
        } else {
          const delay = res.retryAfterSec ? res.retryAfterSec * 1000 : tgBackoffMs(nextAtt);
          this.sql.exec(
            `UPDATE jobs SET tg_notify_attempts = ?, next_tg_notify_at = ? WHERE id = ?`,
            nextAtt,
            now + delay,
            job.id
          );
        }
      }
    }

    // 2. Up to 1 pending preview_chart.png sendPhoto (<= 1.5 MB)
    const pendingPhoto = this.sql
      .exec<JobRow>(
        `SELECT * FROM jobs
         WHERE tg_photo_pending = 1
           AND preview_chart_file_id IS NOT NULL
           AND (next_tg_photo_at IS NULL OR next_tg_photo_at <= ?)
         ORDER BY finished_at ASC LIMIT 1`,
        now
      )
      .toArray()[0];

    if (pendingPhoto && pendingPhoto.preview_chart_file_id) {
      const tok = await getValidGoogleAccessToken(this.env, this.sql, now, this.fetchImpl);
      if (!tok.ok) {
        if (tok.reason === "transient") {
          this.sql.exec(
            `UPDATE jobs SET next_tg_photo_at = ? WHERE id = ?`,
            now + 30_000,
            pendingPhoto.id
          );
        }
      } else {
        const img = await this.drive.fetchDriveFileBytes(
          tok.accessToken,
          pendingPhoto.preview_chart_file_id,
          1_500_000
        );
        if (!img.ok) {
          if (img.reason === "too_large" || img.reason === "not_found") {
            this.sql.exec(
              `UPDATE jobs SET tg_photo_pending = 0, next_tg_photo_at = NULL WHERE id = ?`,
              pendingPhoto.id
            );
          } else {
            const nextAtt = pendingPhoto.tg_photo_attempts + 1;
            this.sql.exec(
              `UPDATE jobs SET tg_photo_pending = ?, tg_photo_attempts = ?, next_tg_photo_at = ? WHERE id = ?`,
              nextAtt >= 3 ? 0 : 1,
              nextAtt,
              nextAtt >= 3 ? null : now + tgBackoffMs(nextAtt),
              pendingPhoto.id
            );
          }
        } else {
          const caption = `📊 <b>Preview Grafik — ${escapeHtml(pendingPhoto.name.slice(0, 200))}</b>\n<code>${pendingPhoto.id}</code>`;
          const sent = await this.tg.sendPhotoFromBytes(img.bytes, img.name, caption, now);
          if (sent.ok || pendingPhoto.tg_photo_attempts + 1 >= 3 || sent.permanentBadRequest) {
            this.sql.exec(
              `UPDATE jobs SET tg_photo_pending = 0, next_tg_photo_at = NULL WHERE id = ?`,
              pendingPhoto.id
            );
          } else {
            const nextAtt = pendingPhoto.tg_photo_attempts + 1;
            this.sql.exec(
              `UPDATE jobs SET tg_photo_attempts = ?, next_tg_photo_at = ? WHERE id = ?`,
              nextAtt,
              now + tgBackoffMs(nextAtt),
              pendingPhoto.id
            );
          }
        }
      }
    }

    // 3. Proactive Day-6 OAuth reminder (idle-safe, with 60s failure backoff to prevent 250ms spin)
    const auth = getAuthRow(this.sql);
    const day6RetryRow = this.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'day6_retry_after' LIMIT 1`)
      .toArray()[0];
    const day6RetryAfter = day6RetryRow ? Number(day6RetryRow.value) : 0;
    if (
      auth &&
      auth.auth_state === "valid" &&
      auth.reauth_warned_at === null &&
      now - auth.refresh_token_issued_at >= DAY_6_MS &&
      now >= (Number.isFinite(day6RetryAfter) ? day6RetryAfter : 0)
    ) {
      const link = await signReauthUrl(this.getBaseUrl(), this.env.ADMIN_SECRET, 3600, now);
      const sent = await this.tg.sendReply(
        `⏰ <b>Pengingat Re-Auth Google (Hari ke-6/7)</b>\nToken Google OAuth personal Anda akan kedaluwarsa dalam ~24 jam. Klik tombol di bawah untuk perpanjang 1-klik agar job berikutnya berjalan mulus:`,
        [[{ text: "🔗 Perpanjang OAuth Google (1-Klik)", url: link }]],
        { nowMs: now }
      );
      if (sent.ok) {
        this.sql.exec(
          `UPDATE oauth_tokens SET reauth_warned_at = ? WHERE provider = 'google'`,
          now
        );
        this.sql.exec(`DELETE FROM tg_state WHERE key = 'day6_retry_after'`);
      } else {
        const delayMs = sent.retryAfterSec ? sent.retryAfterSec * 1000 : 60_000;
        this.sql.exec(
          `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('day6_retry_after', ?, ?)`,
          String(now + Math.max(60_000, delayMs)),
          now
        );
      }
    }
  }
}
