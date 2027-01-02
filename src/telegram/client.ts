import {
  formatGpuProfileLabel,
  type Env,
  type JobRow,
  type ResultFileMeta,
  type SqlStorageLike,
} from "../types";
import { estimateJobCu } from "../do/cu_ledger";
import { getActiveRuntimeByName } from "../do/runtime_pool";
import { createTgAction } from "../do/state";

export interface InlineButton {
  text: string;
  callback_data?: string;
  url?: string;
}

export interface TgCallResult {
  ok: boolean;
  messageId?: number;
  retryAfterSec?: number;
  permanentBadRequest?: boolean;
  error?: string;
}

export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function truncateLabel(input: string, maxLen = 48): string {
  const chars = Array.from(input);
  if (chars.length <= maxLen) return input;
  return chars.slice(0, Math.max(1, maxLen - 1)).join("") + "…";
}

function capText(input: string, maxLen = 4000): string {
  const chars = Array.from(input);
  if (chars.length <= maxLen) return input;
  return chars.slice(0, Math.max(1, maxLen - 20)).join("") + "\n… (terpotong)";
}

export function formatDuration(startedAt: number | null, endMs: number): string {
  if (!startedAt) return "-";
  const sec = Math.max(0, Math.floor((endMs - startedAt) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  if (m >= 60) {
    const h = Math.floor(m / 60);
    return `${h}j ${m % 60}m`;
  }
  return `${m}m ${s}s`;
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

export class TelegramClient {
  private readonly apiBase: string;
  private readonly chatId: string;

  constructor(
    private readonly env: Env,
    private readonly sql: SqlStorageLike,
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
  ) {
    this.apiBase = `https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}`;
    this.chatId = env.TELEGRAM_CHAT_ID;
  }

  private setRateLimit(retryAfterSec: number, nowMs: number): void {
    const until = nowMs + Math.max(1, retryAfterSec) * 1000;
    this.sql.exec(
      `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('tg_rate_limited_until', ?, ?)`,
      String(until),
      nowMs
    );
  }

  private async postJson(
    method: string,
    body: Record<string, unknown>,
    nowMs = Date.now()
  ): Promise<{
    ok: boolean;
    status: number;
    result?: Record<string, unknown>;
    description?: string;
    retryAfterSec?: number;
  }> {
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.apiBase}/${method}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (err) {
      return { ok: false, status: 0, description: String(err) };
    }

    const txt = await res.text();
    type TgApiPayload = {
      ok?: boolean;
      result?: Record<string, unknown>;
      description?: string;
      parameters?: { retry_after?: number };
    };
    let parsed: TgApiPayload | null = null;
    try {
      parsed = txt ? (JSON.parse(txt) as TgApiPayload) : null;
    } catch {
      parsed = null;
    }

    if (res.status === 429) {
      const ra = parsed?.parameters?.retry_after ?? 30;
      this.setRateLimit(ra, nowMs);
      return {
        ok: false,
        status: 429,
        description: parsed?.description ?? "Too Many Requests",
        retryAfterSec: ra,
      };
    }

    if (!res.ok || parsed?.ok === false) {
      return {
        ok: false,
        status: res.status,
        description: parsed?.description ?? `Telegram HTTP ${res.status}`,
      };
    }

    return { ok: true, status: res.status, result: parsed?.result };
  }

  async answerCallbackQuery(
    callbackQueryId: string,
    text?: string,
    showAlert = false
  ): Promise<void> {
    const capped = text ? text.slice(0, 180) : undefined;
    await this.postJson("answerCallbackQuery", {
      callback_query_id: callbackQueryId,
      ...(capped ? { text: capped } : {}),
      show_alert: showAlert,
    });
  }

  async sendReply(
    htmlText: string,
    keyboard?: InlineButton[][],
    opts: { plainTextFallback?: boolean; nowMs?: number } = {}
  ): Promise<TgCallResult> {
    const now = opts.nowMs ?? Date.now();
    const text = capText(htmlText, 4000);
    const body: Record<string, unknown> = {
      chat_id: this.chatId,
      text,
      parse_mode: "HTML",
      disable_web_page_preview: true,
    };
    if (keyboard && keyboard.length > 0) {
      body.reply_markup = { inline_keyboard: keyboard };
    }
    const r = await this.postJson("sendMessage", body, now);
    if (!r.ok && r.status === 400 && opts.plainTextFallback) {
      const plain = await this.postJson(
        "sendMessage",
        {
          chat_id: this.chatId,
          text: text.replace(/<[^>]+>/g, ""),
          disable_web_page_preview: true,
        },
        now
      );
      if (plain.ok) {
        return { ok: true, messageId: Number(plain.result?.message_id) };
      }
    }
    if (!r.ok) {
      return {
        ok: false,
        retryAfterSec: r.retryAfterSec,
        permanentBadRequest: r.status === 400,
        error: r.description,
      };
    }
    return { ok: true, messageId: Number(r.result?.message_id) };
  }

  private async editOrSendMessage(
    existingMessageId: number | null,
    htmlText: string,
    keyboard: InlineButton[][],
    nowMs: number
  ): Promise<TgCallResult> {
    const text = capText(htmlText, 4000);
    const markup = keyboard.length > 0 ? { inline_keyboard: keyboard } : undefined;

    if (existingMessageId !== null) {
      const edit = await this.postJson(
        "editMessageText",
        {
          chat_id: this.chatId,
          message_id: existingMessageId,
          text,
          parse_mode: "HTML",
          disable_web_page_preview: true,
          ...(markup ? { reply_markup: markup } : {}),
        },
        nowMs
      );
      if (edit.ok) {
        return { ok: true, messageId: existingMessageId };
      }
      const desc = (edit.description ?? "").toLowerCase();
      if (edit.status === 400 && desc.includes("message is not modified")) {
        return { ok: true, messageId: existingMessageId };
      }
      if (
        edit.status === 400 &&
        (desc.includes("message to edit not found") || desc.includes("message_id_invalid"))
      ) {
        // Fallback to fresh sendMessage
        return this.sendReply(text, keyboard, { plainTextFallback: true, nowMs });
      }
      if (edit.status === 400 && desc.includes("can't parse entities")) {
        const plainEdit = await this.postJson(
          "editMessageText",
          {
            chat_id: this.chatId,
            message_id: existingMessageId,
            text: text.replace(/<[^>]+>/g, ""),
            disable_web_page_preview: true,
            ...(markup ? { reply_markup: markup } : {}),
          },
          nowMs
        );
        if (plainEdit.ok) {
          return { ok: true, messageId: existingMessageId };
        }
      }
      return {
        ok: false,
        retryAfterSec: edit.retryAfterSec,
        permanentBadRequest: edit.status === 400,
        error: edit.description,
      };
    }

    return this.sendReply(text, keyboard, { plainTextFallback: true, nowMs });
  }

  renderJobCard(job: JobRow, nowMs: number): { text: string; keyboard: InlineButton[][] } {
    const safeName = escapeHtml(job.name);
    const safeRecipe = escapeHtml(job.recipe);
    const safeProgress = escapeHtml(job.progress_msg ?? "-");
    const dur = formatDuration(job.started_at, job.finished_at ?? nowMs);
    const gpuUpper = formatGpuProfileLabel(job.gpu_profile);

    const makeJobBtn = (label: string, op: string): InlineButton => {
      const tok = createTgAction(this.sql, {
        action_type: "job_action",
        payload: { job_id: job.id, op },
        one_time: false,
        ttl_ms: 86_400_000,
        nowMs,
      });
      return { text: truncateLabel(label, 48), callback_data: `a:${tok}` };
    };

    if (job.status === "completed") {
      let files: ResultFileMeta[] = [];
      if (job.result_files_json) {
        try {
          files = JSON.parse(job.result_files_json) as ResultFileMeta[];
        } catch {
          files = [];
        }
      }
      const fileLines = files
        .slice(0, 8)
        .map((f) => `  • ${escapeHtml(f.name)} (${formatBytes(f.size_bytes)})`)
        .join("\n");

      const cuBadge =
        job.started_at !== null && job.finished_at !== null
          ? ` | 💳 <code>~${estimateJobCu(job, nowMs).toFixed(2)} CU</code>`
          : "";

      const retainedRt =
        job.runtime_cleanup_state === "released_to_pool" && job.runtime_name
          ? getActiveRuntimeByName(this.sql, job.runtime_name)
          : null;
      const keepAlive =
        retainedRt &&
        (retainedRt.state === "idle" ||
          retainedRt.state === "draining" ||
          retainedRt.state === "busy_probe")
          ? retainedRt
          : null;
      const keepNote = keepAlive
        ? keepAlive.pool === "cpu"
          ? keepAlive.locked === 1
            ? `\n• 🖥️🔒 Runtime <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap terkunci untuk pekerjaan CPU berikutnya`
            : `\n• 💤 Runtime <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap menyala (siap pakai)`
          : keepAlive.locked === 1
            ? `\n• 🔒 GPU <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap terkunci untuk pekerjaan berikutnya`
            : `\n• 💤 GPU <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap menyala (siap pakai) untuk pekerjaan berikutnya`
        : "";

      const text =
        `✅ <b>Selesai — ${safeName}</b>\n` +
        `• ID: <code>${job.id}</code> | Recipe: <code>${safeRecipe}</code>\n` +
        `• GPU: <b>${gpuUpper}</b> | Durasi: ${dur}${cuBadge}\n` +
        (files.length > 0 ? `• Output (${files.length} file):\n${fileLines}` : `• Status: ${safeProgress}`) +
        keepNote;

      const row1: InlineButton[] = [];
      if (job.drive_output_url) {
        row1.push({ text: "📂 Buka Drive", url: job.drive_output_url });
      }
      if (job.summary_file_id) {
        row1.push(makeJobBtn("📄 Lihat Ringkasan", "summary"));
      }
      const keyboard: InlineButton[][] = [];
      if (row1.length > 0) keyboard.push(row1);
      if (keepAlive) {
        const relTok = createTgAction(this.sql, {
          action_type: "release_runtime_confirm",
          payload: { runtime_name: keepAlive.runtime_name, pool: keepAlive.pool },
          one_time: true,
          ttl_ms: 86_400_000,
          nowMs,
        });
        keyboard.push([
          {
            text: keepAlive.pool === "cpu" ? "🔌 Matikan CPU Sekarang" : "🔌 Matikan GPU Sekarang",
            callback_data: `a:${relTok}`,
          },
        ]);
      }
      return { text, keyboard };
    }

    if (job.status === "failed" || job.status === "timed_out" || job.status === "cancelled") {
      const icon = job.status === "cancelled" ? "🛑" : job.status === "timed_out" ? "⏱️" : "❌";
      const label =
        job.status === "cancelled"
          ? "Dibatalkan"
          : job.status === "timed_out"
            ? "Timeout"
            : "Gagal";
      const err = escapeHtml((job.error_msg ?? job.progress_msg ?? "-").slice(0, 400));
      const cuBadge =
        job.started_at !== null && job.finished_at !== null
          ? ` | 💳 <code>~${estimateJobCu(job, nowMs).toFixed(2)} CU</code>`
          : "";

      const retainedRt =
        job.runtime_cleanup_state === "released_to_pool" && job.runtime_name
          ? getActiveRuntimeByName(this.sql, job.runtime_name)
          : null;
      const keepAlive =
        retainedRt &&
        (retainedRt.state === "idle" ||
          retainedRt.state === "draining" ||
          retainedRt.state === "busy_probe")
          ? retainedRt
          : null;
      const keepNote = keepAlive
        ? keepAlive.pool === "cpu"
          ? keepAlive.locked === 1
            ? `\n• 🖥️🔒 Runtime <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap terkunci untuk pekerjaan CPU berikutnya`
            : `\n• 💤 Runtime <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap menyala (siap pakai)`
          : keepAlive.locked === 1
            ? `\n• 🔒 GPU <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap terkunci untuk pekerjaan berikutnya`
            : `\n• 💤 GPU <b>${formatGpuProfileLabel(keepAlive.gpu_profile)}</b> tetap menyala (siap pakai)`
        : "";

      const text =
        `${icon} <b>${label} — ${safeName}</b>\n` +
        `• ID: <code>${job.id}</code> | Recipe: <code>${safeRecipe}</code> | GPU: <b>${gpuUpper}</b>\n` +
        `• Durasi: ${dur}${cuBadge}\n` +
        `• Keterangan: ${err}${keepNote}`;

      const row1: InlineButton[] = [
        makeJobBtn("🔁 Resume Checkpoint", "resume"),
        makeJobBtn("📜 Lihat Log Error", "logs"),
      ];
      const keyboard: InlineButton[][] = [row1];
      if (job.drive_output_url) {
        keyboard.push([{ text: "📂 Buka Drive", url: job.drive_output_url }]);
      }
      if (keepAlive) {
        const relTok = createTgAction(this.sql, {
          action_type: "release_runtime_confirm",
          payload: { runtime_name: keepAlive.runtime_name, pool: keepAlive.pool },
          one_time: true,
          ttl_ms: 86_400_000,
          nowMs,
        });
        keyboard.push([
          {
            text: keepAlive.pool === "cpu" ? "🔌 Matikan CPU Sekarang" : "🔌 Matikan GPU Sekarang",
            callback_data: `a:${relTok}`,
          },
        ]);
      }
      return { text, keyboard };
    }

    // Active / queued / awaiting_auth / blocked_by_failure / starting / running / cancelling
    const iconMap: Record<string, string> = {
      queued: "🕒",
      awaiting_auth: "🔑",
      blocked_by_failure: "⛔",
      starting: "🚀",
      running: "⚙️",
      cancelling: "🛑",
    };
    const icon = iconMap[job.status] ?? "⚙️";
    const pctStr = typeof job.progress_pct === "number" ? ` [${job.progress_pct}%]` : "";
    let extraNote = "";
    if (job.status === "queued" && job.depends_on_job_id) {
      extraNote += `\n• Menunggu: <code>${escapeHtml(job.depends_on_job_id)}</code>`;
    }
    if (job.status === "running" && job.runtime_name) {
      const activeRt = getActiveRuntimeByName(this.sql, job.runtime_name);
      if (activeRt) {
        const telParts: string[] = [];
        if (
          typeof activeRt.vram_used_mb === "number" &&
          typeof activeRt.vram_total_mb === "number" &&
          activeRt.vram_total_mb > 0
        ) {
          telParts.push(
            `VRAM ${(activeRt.vram_used_mb / 1024).toFixed(1)}/${(activeRt.vram_total_mb / 1024).toFixed(1)} GB`
          );
        }
        if (
          typeof activeRt.ram_used_gb === "number" &&
          typeof activeRt.ram_total_gb === "number" &&
          activeRt.ram_total_gb > 0
        ) {
          telParts.push(
            `RAM ${activeRt.ram_used_gb.toFixed(1)}/${activeRt.ram_total_gb.toFixed(1)} GB`
          );
        }
        if (typeof activeRt.tmp_free_gb === "number") {
          telParts.push(`/tmp ${activeRt.tmp_free_gb.toFixed(1)} GB`);
        }
        if (telParts.length > 0) {
          extraNote += `\n• Kesehatan: ${telParts.join(" · ")}`;
        }
      }
    }
    const text =
      `${icon}${pctStr} <b>${safeName}</b>\n` +
      `• ID: <code>${job.id}</code> | Recipe: <code>${safeRecipe}</code> | GPU: <b>${gpuUpper}</b>\n` +
      `• Status: ${safeProgress} | Durasi: ${dur}${extraNote}`;

    const row1: InlineButton[] = [
      makeJobBtn("🔄 Refresh", "refresh"),
      makeJobBtn("📜 Live Log", "logs"),
      makeJobBtn("🛑 Stop Job", "cancel"),
    ];
    return { text, keyboard: [row1] };
  }

  async upsertJobCard(job: JobRow, nowMs = Date.now()): Promise<TgCallResult> {
    const { text, keyboard } = this.renderJobCard(job, nowMs);
    const res = await this.editOrSendMessage(job.telegram_message_id, text, keyboard, nowMs);
    if (res.ok && res.messageId) {
      // Always record telegram_message_id, but only clear tg_notify_pending if job state hasn't moved during await
      this.sql.exec(
        `UPDATE jobs
         SET telegram_message_id = ?,
             last_tg_edit_at = ?,
             tg_notify_pending = CASE
               WHEN status = ? AND COALESCE(progress_msg, '') = COALESCE(?, '') THEN 0
               ELSE tg_notify_pending
             END,
             tg_notify_attempts = CASE
               WHEN status = ? AND COALESCE(progress_msg, '') = COALESCE(?, '') THEN 0
               ELSE tg_notify_attempts
             END,
             next_tg_notify_at = CASE
               WHEN status = ? AND COALESCE(progress_msg, '') = COALESCE(?, '') THEN NULL
               ELSE next_tg_notify_at
             END
         WHERE id = ?`,
        res.messageId,
        nowMs,
        job.status,
        job.progress_msg,
        job.status,
        job.progress_msg,
        job.status,
        job.progress_msg,
        job.id
      );
    }
    return res;
  }

  async upsertMenuMessage(
    htmlText: string,
    keyboard: InlineButton[][],
    opts: { forceNew?: boolean; nowMs?: number } = {}
  ): Promise<TgCallResult> {
    const now = opts.nowMs ?? Date.now();
    const existingRow = this.sql
      .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'menu_message_id' LIMIT 1`)
      .toArray()[0];
    const existingId = !opts.forceNew && existingRow ? Number(existingRow.value) : null;
    const res = await this.editOrSendMessage(existingId, htmlText, keyboard, now);
    if (res.ok && res.messageId) {
      this.sql.exec(
        `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('menu_message_id', ?, ?)`,
        String(res.messageId),
        now
      );
    }
    return res;
  }

  async editMessage(
    messageId: number,
    htmlText: string,
    keyboard: InlineButton[][],
    nowMs = Date.now()
  ): Promise<TgCallResult> {
    const text = capText(htmlText, 4000);
    const res = await this.postJson(
      "editMessageText",
      {
        chat_id: this.chatId,
        message_id: messageId,
        text,
        parse_mode: "HTML",
        disable_web_page_preview: true,
        reply_markup: { inline_keyboard: keyboard },
      },
      nowMs
    );
    if (res.ok) {
      return { ok: true, messageId };
    }
    const desc = (res.description ?? "").toLowerCase();
    if (res.status === 400 && desc.includes("message is not modified")) {
      return { ok: true, messageId };
    }
    return {
      ok: false,
      retryAfterSec: res.retryAfterSec,
      permanentBadRequest: res.status === 400,
      error: res.description,
    };
  }

  async clearMessageKeyboard(messageId: number, nowMs = Date.now()): Promise<TgCallResult> {
    const res = await this.postJson(
      "editMessageReplyMarkup",
      {
        chat_id: this.chatId,
        message_id: messageId,
        reply_markup: { inline_keyboard: [] },
      },
      nowMs
    );
    if (res.ok) {
      return { ok: true, messageId };
    }
    const desc = (res.description ?? "").toLowerCase();
    if (
      res.status === 400 &&
      (desc.includes("message is not modified") ||
        desc.includes("message to edit not found") ||
        desc.includes("message_id_invalid"))
    ) {
      return { ok: true, messageId };
    }
    return {
      ok: false,
      retryAfterSec: res.retryAfterSec,
      permanentBadRequest: res.status === 400,
      error: res.description,
    };
  }

  async sendPhotoFromBytes(
    bytes: Uint8Array,
    filename: string,
    captionHtml: string,
    nowMs = Date.now()
  ): Promise<TgCallResult> {
    const sendAttempt = async (caption: string, useHtml: boolean): Promise<Response> => {
      const form = new FormData();
      form.append("chat_id", this.chatId);
      form.append("caption", caption);
      if (useHtml) form.append("parse_mode", "HTML");
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      form.append("photo", new Blob([copy.buffer], { type: "image/png" }), filename);
      return this.fetchImpl(`${this.apiBase}/sendPhoto`, {
        method: "POST",
        body: form,
      });
    };

    const caption = capText(captionHtml, 900);
    let res: Response;
    try {
      res = await sendAttempt(caption, true);
    } catch (err) {
      return { ok: false, error: String(err) };
    }
    if (res.status === 400) {
      // Retry plain text without HTML parse_mode in case caption had entity edge cases
      try {
        const plainCap = capText(caption.replace(/<[^>]+>/g, ""), 900);
        res = await sendAttempt(plainCap, false);
      } catch (err) {
        return { ok: false, error: String(err) };
      }
    }
    if (res.status === 429) {
      this.setRateLimit(30, nowMs);
      return { ok: false, retryAfterSec: 30, error: "Telegram sendPhoto 429" };
    }
    if (!res.ok) {
      return {
        ok: false,
        permanentBadRequest: res.status === 400,
        error: `Telegram sendPhoto HTTP ${res.status}`,
      };
    }
    return { ok: true };
  }

  async setupBotWebhookAndCommands(baseUrl: string): Promise<{ ok: boolean; error?: string }> {
    const webhookUrl = `${baseUrl.replace(/\/+$/, "")}/api/telegram/webhook`;
    const wh = await this.postJson("setWebhook", {
      url: webhookUrl,
      secret_token: this.env.TELEGRAM_WEBHOOK_SECRET,
      allowed_updates: ["message", "callback_query"],
    });
    if (!wh.ok) {
      return { ok: false, error: `setWebhook failed: ${wh.description}` };
    }

    const cmds = await this.postJson("setMyCommands", {
      commands: [
        { command: "menu", description: "Buka Colab-Hub Control Center" },
        { command: "kunci_gpu", description: "Carikan & kunci GPU khusus untuk Anda" },
        { command: "lepas_gpu", description: "Lepas kunci & matikan GPU yang menyala" },
        { command: "kunci_cpu", description: "Kunci runtime CPU permanen lintas job CPU" },
        { command: "lepas_cpu", description: "Lepas kunci & matikan runtime CPU yang menyala" },
        { command: "gpu_off", description: "Matikan GPU/CPU yang sedang menganggur" },
        { command: "status", description: "Status pekerjaan aktif & antrian" },
        { command: "gpu", description: "Pilih GPU bawaan, fallback & mode tahan GPU" },
        { command: "cu", description: "Cek estimasi saldo & riwayat kuota Colab" },
        { command: "setcu", description: "Catat saldo kuota Colab awal (mis. /setcu 95.5)" },
        { command: "inbox", description: "Jalankan cepat file dari Drive:/Colab-Hub/inbox" },
        { command: "turats", description: "Buka katalog & panduan cepat Lab Turats (Zone 3)" },
        { command: "stopall", description: "Darurat: matikan semua GPU & antrian" },
        { command: "auth", description: "Cek koneksi Google & tautan login ulang" },
      ],
    });
    if (!cmds.ok) {
      return { ok: false, error: `setMyCommands failed: ${cmds.description}` };
    }
    return { ok: true };
  }
}
