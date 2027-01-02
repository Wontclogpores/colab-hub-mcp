import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { enqueueSubmission, createTgAction } from "../src/do/state";
import {
  escapeHtml,
  truncateLabel,
  TelegramClient,
  type InlineButton,
} from "../src/telegram/client";
import { handleTelegramWebhook, quickRunTaskLabel } from "../src/telegram/webhook";
import { RECIPES } from "../src/recipes/registry";
import {
  getActiveRuntimeByName,
  getCpuLockRequest,
  getGpuLockRequest,
  registerActiveRuntime,
  setGpuLockRequest,
} from "../src/do/runtime_pool";
import { DriveClient, type DriveFileItem } from "../src/drive/client";
import type { Env, JobRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "adm_sec",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_bot_tok",
    TELEGRAM_CHAT_ID: "998877",
    TELEGRAM_WEBHOOK_SECRET: "wh_secret_123",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

interface TgCall {
  method: string;
  body: Record<string, unknown>;
}

function makeMockTgFetch(
  handler?: (method: string, body: Record<string, unknown>) => Response | undefined
) {
  const calls: TgCall[] = [];
  let nextMsgId = 100;
  const fetchImpl: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const method = url.slice(url.lastIndexOf("/") + 1);
    const body =
      typeof init?.body === "string"
        ? (JSON.parse(init.body) as Record<string, unknown>)
        : {};
    calls.push({ method, body });
    const custom = handler?.(method, body);
    if (custom) return custom;
    if (method === "sendMessage") {
      return new Response(JSON.stringify({ ok: true, result: { message_id: nextMsgId++ } }), {
        status: 200,
      });
    }
    return new Response(JSON.stringify({ ok: true, result: true }), { status: 200 });
  };
  return { calls, fetchImpl };
}

describe("Interactive Telegram Control Center", () => {
  let store: MockDoSqlite;
  let env: Env;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
  });

  it("rejects bad secret header with 401 and silently ignores foreign chat_id", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const badReq = new Request("https://hub.workers.dev/api/telegram/webhook", {
      method: "POST",
      headers: { "X-Telegram-Bot-Api-Secret-Token": "wrong" },
      body: JSON.stringify({ message: { chat: { id: 998877 }, text: "/menu" } }),
    });
    const badRes = await handleTelegramWebhook(badReq, env, {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      nowMs: BASE_NOW,
    });
    expect(badRes.status).toBe(401);

    const foreignReq = new Request("https://hub.workers.dev/api/telegram/webhook", {
      method: "POST",
      headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
      body: JSON.stringify({ message: { chat: { id: 111111 }, text: "/menu" } }),
    });
    const foreignRes = await handleTelegramWebhook(foreignReq, env, {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      nowMs: BASE_NOW,
    });
    expect(foreignRes.status).toBe(200);
    expect(calls).toHaveLength(0);
  });

  it("escapes Arabic/RTL & HTML-special filenames and enforces 48-char button label & 12-byte callback_data", () => {
    const raw = 'كتاب <الشرح> & "الحاشية" طويل جداً جداً جداً جداً جداً.pdf';
    const escaped = escapeHtml(raw);
    expect(escaped).toContain("&lt;الشرح&gt;");
    expect(escaped).toContain("&amp;");
    expect(escaped).not.toContain("<الشرح>");

    const label = truncateLabel(raw, 48);
    expect(label.length).toBeLessThanOrEqual(48);

    const tok = createTgAction(store.sql, {
      action_type: "quick_run_preview",
      payload: { file_id: "f1", name: raw, mime_type: "application/pdf" },
      one_time: false,
      ttl_ms: 86_400_000,
      nowMs: BASE_NOW,
    });
    const cbData = `a:${tok}`;
    expect(cbData.length).toBe(12);
  });

  it("separates job telegram_message_id from menu_message_id and falls back on 400 message not found", async () => {
    let failEditOnce = true;
    const { calls, fetchImpl } = makeMockTgFetch((method) => {
      if (method === "editMessageText" && failEditOnce) {
        failEditOnce = false;
        return new Response(
          JSON.stringify({ ok: false, error_code: 400, description: "Bad Request: message to edit not found" }),
          { status: 400 }
        );
      }
      return undefined;
    });

    const tg = new TelegramClient(env, store.sql, fetchImpl);
    // Set existing menu_message_id = 500
    store.sql.exec(
      `INSERT INTO tg_state (key, value, updated_at) VALUES ('menu_message_id', '500', ?)`,
      BASE_NOW
    );

    const job = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Job Card", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(`UPDATE jobs SET telegram_message_id = 777 WHERE id = ?`, job.id);

    const updatedJob = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one();
    const res = await tg.upsertJobCard(updatedJob, BASE_NOW);
    expect(res.ok).toBe(true);
    // Fell back from deleted msg 777 to new sendMessage id 100
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, job.id).one().telegram_message_id).toBe(100);
    // menu_message_id untouched!
    expect(
      store.sql.exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'menu_message_id'`).one().value
    ).toBe("500");
    expect(calls.some((c) => c.method === "editMessageText")).toBe(true);
    expect(calls.some((c) => c.method === "sendMessage")).toBe(true);
  });

  it("supports quick_run_config A100 warning and atomic double-tap quick_run_confirm spawning only 1 job", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    let alarmScheduled = 0;

    // Step A: Open config screen to switch GPU to a100
    const cfgTok = createTgAction(store.sql, {
      action_type: "quick_run_config",
      payload: {
        file_id: "drv_pdf_1",
        name: "al-khashaish.pdf",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
        set_gpu: "a100",
      },
      one_time: false,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_cfg",
            data: `a:${cfgTok}`,
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => { alarmScheduled++; },
        nowMs: BASE_NOW + 100,
      }
    );

    const editCall = calls.find((c) => c.method === "editMessageText" || c.method === "sendMessage");
    expect(String(editCall?.body.text)).toContain("HIGH COST (A100)");

    // Extract confirm token from rendered keyboard
    const kb = (editCall?.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    const confirmBtn = kb.flat().find((b) => b.text.includes("Konfirmasi Jalankan"));
    expect(confirmBtn?.callback_data).toBeTruthy();

    const makeConfirmReq = (cqId: string) =>
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: cqId,
            data: confirmBtn!.callback_data,
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      });

    // Double-tap confirm!
    await handleTelegramWebhook(makeConfirmReq("cq_1"), env, {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => { alarmScheduled++; },
      nowMs: BASE_NOW + 200,
    });
    await handleTelegramWebhook(makeConfirmReq("cq_2"), env, {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => { alarmScheduled++; },
      nowMs: BASE_NOW + 205,
    });

    const jobs = store.sql.exec<JobRow>(`SELECT * FROM jobs`).toArray();
    expect(jobs).toHaveLength(1);
    expect(jobs[0]!.gpu_profile).toBe("a100");
    expect(alarmScheduled).toBe(1);
    const secondAnswer = calls.filter((c) => c.method === "answerCallbackQuery").pop();
    expect(String(secondAnswer?.body.text)).toContain("Sudah diproses");
  });

  it("sends [Lihat Ringkasan] as a new reply truncated to <= 3500 chars without editing the job card", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const j = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "OCR Done", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'completed', summary_file_id = 'sum_1', drive_output_url = 'https://drive/fld', telegram_message_id = 888 WHERE id = ?`,
      j.id
    );

    const tok = createTgAction(store.sql, {
      action_type: "job_action",
      payload: { job_id: j.id, op: "summary" },
      one_time: false,
      ttl_ms: 86_400_000,
      nowMs: BASE_NOW,
    });

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_sum",
            data: `a:${tok}`,
            message: { message_id: 888, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        readSummaryText: async () => "A".repeat(6000),
        nowMs: BASE_NOW + 100,
      }
    );

    const sendCall = calls.find((c) => c.method === "sendMessage");
    const editCall = calls.find((c) => c.method === "editMessageText");
    expect(editCall).toBeUndefined();
    expect(sendCall).toBeTruthy();
    expect(String(sendCall!.body.text).length).toBeLessThanOrEqual(4000);
    expect(String(sendCall!.body.text)).toContain("dipotong");
  });

  it("stops spinner on expired callback token and always returns 200 even on internal Drive errors", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);

    const expRes = await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_exp",
            data: "a:expired123",
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW,
      }
    );
    expect(expRes.status).toBe(200);
    expect(String(calls[0]?.body.text)).toContain("Tombol kedaluwarsa");

    // /inbox when Drive throws -> still 200 OK
    const errRes = await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        listInboxFiles: async () => {
          throw new Error("Drive 503");
        },
        nowMs: BASE_NOW,
      }
    );
    expect(errRes.status).toBe(200);
  });

  it("requires 1-tap confirm for STOP ALL GPUs and cancels active, queued, and awaiting_auth jobs", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    enqueueSubmission(store.sql, store.tx, { name: "PendingAuth", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" }, BASE_NOW);

    // /stopall opens confirmation card (does NOT cancel yet!)
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { chat: { id: 998877 }, text: "/stopall" } }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW + 10,
      }
    );
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs`).one().status).toBe("awaiting_auth");

    const promptCall = calls.find((c) => c.method === "sendMessage");
    const kb = (promptCall?.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    const yesBtn = kb.flat().find((b) => b.text.includes("YA, MATIKAN SEMUA"));
    expect(yesBtn?.callback_data).toBeTruthy();

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_stop",
            data: yesBtn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW + 20,
      }
    );
    expect(store.sql.exec<JobRow>(`SELECT * FROM jobs`).one().status).toBe("cancelled");
  });

  it("renders GPU picker in quick_run_config when no GPU is live, shows short task buttons on preview, and auto-updates GPU on task switch", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);

    // Every quick_runnable recipe must have a short non-technical label <= 22 chars (<= 24 with "✓ ")
    for (const r of RECIPES.filter((rec) => rec.runnable && rec.quick_runnable !== false)) {
      const lbl = quickRunTaskLabel(r.name);
      expect(lbl).not.toBe(r.name);
      expect(Array.from(`✓ ${lbl}`).length).toBeLessThanOrEqual(24);
    }

    // 1. Preview without live GPU shows short non-technical task buttons in 2-col layout + Pilih GPU
    const prevTok = createTgAction(store.sql, {
      action_type: "quick_run_preview",
      payload: {
        file_id: "f_pdf",
        name: "book.pdf",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
      },
      one_time: false,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_open_prev",
            data: `a:${prevTok}`,
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW + 5,
      }
    );

    const prevCall = calls.find((c) => c.method === "editMessageText" || c.method === "sendMessage");
    const prevKb = (prevCall?.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    const prevTexts = prevKb.flat().map((b) => b.text);
    expect(prevTexts.some((t) => t.includes("Salin Teks PDF"))).toBe(true);
    expect(prevTexts.some((t) => t.includes("Ambil Kitab"))).toBe(true);
    expect(prevTexts.some((t) => t.includes("Pilih GPU"))).toBe(true);
    expect(prevTexts.some((t) => t.includes("download_to_drive"))).toBe(false);
    expect(prevTexts.some((t) => t.includes("bootstrap_hub"))).toBe(false);
    expect(prevTexts.some((t) => t.includes("custom_script"))).toBe(false);
    // Task rows use max 2 columns (before Confirm and Pilih GPU/Batal rows)
    const taskRows = prevKb.slice(0, -2);
    expect(taskRows.length).toBeGreaterThan(0);
    expect(taskRows.every((row) => row.length <= 2)).toBe(true);

    // 2. Opening quick_run_config when no GPU is live shows CPU-HR, T4-HM, L4-HM, A100-HM
    const openCfgTok = createTgAction(store.sql, {
      action_type: "quick_run_config",
      payload: {
        file_id: "f_pdf",
        name: "book.pdf",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
      },
      one_time: false,
      ttl_ms: 900_000,
      nowMs: BASE_NOW,
    });

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_open_cfg",
            data: `a:${openCfgTok}`,
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW + 10,
      }
    );

    const cfgCall = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop();
    const kb = (cfgCall?.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    const allTexts = kb.flat().map((b) => b.text);

    expect(allTexts.some((t) => t.includes("CPU-HR"))).toBe(true);
    expect(allTexts.some((t) => t.includes("T4-HM"))).toBe(true);
    expect(allTexts.some((t) => t.includes("L4-HM"))).toBe(true);
    expect(allTexts.some((t) => t.includes("A100-HM"))).toBe(true);

    // Switching recipe from ocr_pdf_to_drive (t4) to shamela_bulk_export auto-switches GPU to cpu when no GPU is live
    const switchTok = createTgAction(store.sql, {
      action_type: "quick_run_config",
      payload: {
        file_id: "f_pdf",
        name: "book.pdf",
        recipe: "ocr_pdf_to_drive",
        gpu_profile: "t4",
        set_recipe: "shamela_bulk_export",
      },
      one_time: false,
      ttl_ms: 900_000,
      nowMs: BASE_NOW + 20,
    });

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_switch",
            data: `a:${switchTok}`,
            message: { message_id: 500, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      {
        sql: store.sql,
        tx: store.tx,
        tg,
        baseUrl: "https://hub.workers.dev",
        scheduleAlarm: () => {},
        nowMs: BASE_NOW + 30,
      }
    );

    const previewCall = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop();
    expect(String(previewCall?.body.text)).toContain("📚 Ambil Kitab");
    expect(String(previewCall?.body.text)).toContain("GPU: <b>CPU</b>");
  });

  it("renders CU estimates on terminal job cards, registers /cu + /setcu, and serves CU dashboard + calibration", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);

    // 1. Setup commands registers /cu and /setcu
    const setupRes = await tg.setupBotWebhookAndCommands("https://hub.workers.dev");
    expect(setupRes.ok).toBe(true);
    const setCmdCall = calls.find((c) => c.method === "setMyCommands");
    const cmdNames = ((setCmdCall?.body.commands as Array<{ command: string }>) ?? []).map(
      (c) => c.command
    );
    expect(cmdNames).toContain("cu");
    expect(cmdNames).toContain("setcu");

    // 2. Terminal job cards show ~X.XX CU estimate when started & finished exist
    const completedJob = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "OCR Kitab", recipe: "ocr_pdf_to_drive", gpu_profile: "t4", params: {} },
      BASE_NOW
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'completed', started_at = ?, finished_at = ? WHERE id = ?`,
      BASE_NOW + 1000,
      BASE_NOW + 1_801_000,
      completedJob.id
    );
    const doneRow = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, completedJob.id).one();
    await tg.upsertJobCard(doneRow, BASE_NOW + 2_000_000);
    expect(String(calls.at(-1)?.body.text)).toContain("~0.98 CU");

    const failedJob = enqueueSubmission(
      store.sql,
      store.tx,
      { name: "Fail L4", recipe: "media_restore_upscale", gpu_profile: "l4", params: {} },
      BASE_NOW + 10
    ).jobs[0]!;
    store.sql.exec(
      `UPDATE jobs SET status = 'failed', error_msg = 'OOM', started_at = ?, finished_at = ? WHERE id = ?`,
      BASE_NOW + 1000,
      BASE_NOW + 901_000,
      failedJob.id
    );
    const failRow = store.sql.exec<JobRow>(`SELECT * FROM jobs WHERE id = ?`, failedJob.id).one();
    await tg.upsertJobCard(failRow, BASE_NOW + 2_000_000);
    expect(String(calls.at(-1)?.body.text)).toContain("~1.21 CU");

    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      getColabSubscription: async () => ({ ok: true, tier: "Colab Pro" }),
      nowMs: BASE_NOW + 2_000_000,
    };

    // 3. Main menu shows Saldo & Riwayat CU button and callback navigates to CU dashboard
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/menu" } }),
      }),
      env,
      deps
    );
    const menuMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const cuBtn = (menuMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Saldo & Riwayat CU"));
    expect(cuBtn?.callback_data).toBeDefined();

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_cu",
            data: cuBtn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      deps
    );
    const cuNavMsg = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    expect(String(cuNavMsg.body.text)).toContain("Colab Pro");
    expect(String(cuNavMsg.body.text)).toContain("Belum dikalibrasi");
    expect(String(cuNavMsg.body.text)).toContain("OCR Kitab");

    // 4. /setcu abc returns validation hint
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 2, chat: { id: 998877 }, text: "/setcu abc" } }),
      }),
      env,
      deps
    );
    const errMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    expect(String(errMsg.body.text)).toContain("Format kalibrasi tidak valid");

    // 5. /setcu 95,5 calibrates baseline and shows remaining CU on /cu
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 3, chat: { id: 998877 }, text: "/setcu 95,5" } }),
      }),
      env,
      { ...deps, nowMs: BASE_NOW + 100_000 }
    );
    const setOkMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    expect(String(setOkMsg.body.text)).toContain("95.50 CU");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 4, chat: { id: 998877 }, text: "/cu" } }),
      }),
      env,
      deps
    );
    const cuCmdMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    expect(String(cuCmdMsg.body.text)).toContain("Estimasi Sisa Saldo");
    // Clipped from calibration timestamp (BASE_NOW+100_000): ~0.93 CU (T4) + ~1.07 CU (L4) = -2.00 CU => ~93.50 CU
    expect(String(cuCmdMsg.body.text)).toContain("93.50 CU");
  });

  it("registers /gpu, handles /gpu panel & inline buttons, and updates default GPU & fallback policy", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);

    await tg.setupBotWebhookAndCommands("https://hub.workers.dev");
    const setCmdCall = calls.find((c) => c.method === "setMyCommands");
    const cmdNames = ((setCmdCall?.body.commands as Array<{ command: string }>) ?? []).map(
      (c) => c.command
    );
    expect(cmdNames).toContain("gpu");

    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      nowMs: BASE_NOW + 50,
    };

    // Open /menu -> tap GPU & Fallback button
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/menu" } }),
      }),
      env,
      deps
    );
    const menuMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const gpuMenuBtn = (menuMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("GPU & Fallback"));
    expect(gpuMenuBtn?.callback_data).toBeDefined();

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_gpu_open",
            data: gpuMenuBtn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      deps
    );
    const gpuPanel = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    const panelBtns = (gpuPanel.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    const l4Btn = panelBtns.find((b) => b.text === "L4");
    const t4HmBtn = panelBtns.find((b) => b.text === "T4-HM");
    const l4HmBtn = panelBtns.find((b) => b.text === "L4-HM");
    const a100HmBtn = panelBtns.find((b) => b.text === "A100-HM");
    const strictBtn = panelBtns.find((b) => b.text.includes("Strict"));
    expect(l4Btn?.callback_data).toBeDefined();
    expect(t4HmBtn?.callback_data).toBeDefined();
    expect(l4HmBtn?.callback_data).toBeDefined();
    expect(a100HmBtn?.callback_data).toBeDefined();
    expect(strictBtn?.callback_data).toBeDefined();

    // Tap L4 and Strict
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_set_l4",
            data: l4Btn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      deps
    );
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_set_strict",
            data: strictBtn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      deps
    );
    const updatedPanel = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    expect(String(updatedPanel.body.text)).toContain("Default Hardware: <b>L4</b>");
    expect(String(updatedPanel.body.text)).toContain("Strict (Tanpa Fallback)");

    // Quick text command: /gpu cpu-hr and /gpu step_down_cpu
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 2, chat: { id: 998877 }, text: "/gpu cpu-hr" } }),
      }),
      env,
      deps
    );
    expect(String(calls.filter((c) => c.method === "sendMessage").pop()!.body.text)).toContain("CPU-HR");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 3, chat: { id: 998877 }, text: "/gpu t4-hm" } }),
      }),
      env,
      deps
    );
    expect(String(calls.filter((c) => c.method === "sendMessage").pop()!.body.text)).toContain("T4-HM");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 4, chat: { id: 998877 }, text: "/gpu l4_highmem" } }),
      }),
      env,
      deps
    );
    expect(String(calls.filter((c) => c.method === "sendMessage").pop()!.body.text)).toContain("L4-HM");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 5, chat: { id: 998877 }, text: "/kunci_gpu" } }),
      }),
      env,
      deps
    );
    const lockPanel = calls.filter((c) => c.method === "sendMessage").pop()!;
    const lockTexts = (lockPanel.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .map((b) => b.text);
    expect(lockTexts).toContain("🔒 Kunci T4-HM");
    expect(lockTexts).toContain("🔒 Kunci L4-HM");
    expect(lockTexts).toContain("🔒 Kunci A100-HM");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 6, chat: { id: 998877 }, text: "/gpu invalid_xyz" } }),
      }),
      env,
      deps
    );
    expect(String(calls.filter((c) => c.method === "sendMessage").pop()!.body.text)).toContain(
      "Argumen /gpu tidak dikenal"
    );
  });

  it("opens nested folders in /inbox, preserves folder/page context on cancel, supports running a folder, and paginates >10 items", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);

    const FOLDER = "application/vnd.google-apps.folder";
    const driveTree: Record<string, DriveFileItem[]> = {
      root: [
        { id: "file_root_1", name: "catatan.pdf", mimeType: "application/pdf" },
        { id: "fld_kitab", name: "Kitab", mimeType: FOLDER },
      ],
      fld_kitab: [
        { id: "fld_fiqh", name: "Fiqh", mimeType: FOLDER },
        ...Array.from({ length: 11 }, (_, idx) => ({
          id: `kitab_file_${idx + 1}`,
          name: `kitab_${String(idx + 1).padStart(2, "0")}.pdf`,
          mimeType: "application/pdf",
        })),
      ],
      fld_fiqh: [
        { id: "fiqh_pdf_1", name: "al-umm.pdf", mimeType: "application/pdf" },
      ],
    };
    const seenFolderArgs: Array<string | undefined> = [];

    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      listInboxFiles: async (folderId?: string) => {
        seenFolderArgs.push(folderId);
        return driveTree[folderId ?? "root"] ?? [];
      },
      nowMs: BASE_NOW + 100,
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    };

    // 1. Open /inbox -> folders sorted before files
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const rootMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const rootKb = (rootMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    expect(rootKb[0]![0]!.text).toBe("📁 Kitab");
    expect(rootKb[1]![0]!.text).toBe("📄 catatan.pdf");

    // 2. Tap 📁 Kitab -> opens Kitab folder (12 items -> page 1 of 2, sorted with 📁 Fiqh first)
    const kitabMsg = await sendCb(rootKb[0]![0]!.callback_data!, "cq_open_kitab");
    expect(seenFolderArgs).toEqual([undefined, "fld_kitab"]);
    expect(String(kitabMsg.body.text)).toContain("Drive:/Colab-Hub/inbox/Kitab/");
    expect(String(kitabMsg.body.text)).toContain("Halaman 1/2");
    const kitabKb = (kitabMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    expect(kitabKb[0]![0]!.text).toBe("📁 Fiqh");
    const nextBtn = kitabKb.flat().find((b) => b.text.includes("Berikutnya"));
    expect(nextBtn?.callback_data).toBeTruthy();

    // 3. Paginate to page 2 -> see remaining 2 items and tap kitab_11.pdf -> tap ❌ Batal -> stays on page 2 of Kitab!
    const page2Msg = await sendCb(nextBtn!.callback_data!, "cq_page2");
    expect(String(page2Msg.body.text)).toContain("Halaman 2/2");
    const page2Kb = (page2Msg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    const file11Btn = page2Kb.flat().find((b) => b.text.includes("kitab_11.pdf"));
    expect(file11Btn?.callback_data).toBeTruthy();

    const preview11 = await sendCb(file11Btn!.callback_data!, "cq_prev_11");
    expect(String(preview11.body.text)).toContain("kitab_11.pdf");
    const cancelBtn = (preview11.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Batal"));
    expect(cancelBtn?.callback_data).toBeTruthy();

    const backToPage2 = await sendCb(cancelBtn!.callback_data!, "cq_cancel_11");
    expect(String(backToPage2.body.text)).toContain("Drive:/Colab-Hub/inbox/Kitab/");
    expect(String(backToPage2.body.text)).toContain("Halaman 2/2");

    // 4. Go back to page 1, open nested 📁 Fiqh -> check breadcrumb & parent back button
    const prevBtn = (backToPage2.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Sebelumnya"));
    const backToPage1 = await sendCb(prevBtn!.callback_data!, "cq_page1");
    const fiqhBtn = (backToPage1.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text === "📁 Fiqh");
    const fiqhMsg = await sendCb(fiqhBtn!.callback_data!, "cq_open_fiqh");
    expect(String(fiqhMsg.body.text)).toContain("Drive:/Colab-Hub/inbox/Kitab/Fiqh/");
    const fiqhKb = (fiqhMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard;
    expect(fiqhKb.flat().some((b) => b.text === "⬅️ Kembali ke Kitab")).toBe(true);
    expect(fiqhKb.flat().some((b) => b.text === "🏠 Menu Utama")).toBe(true);

    // 5. Tap ⚡ Jalankan Folder Ini inside Fiqh -> preview shows Folder & confirming enqueues fld_fiqh
    const runFolderBtn = fiqhKb.flat().find((b) => b.text.includes("Jalankan Folder Ini"));
    expect(runFolderBtn?.callback_data).toBeTruthy();
    const folderPreview = await sendCb(runFolderBtn!.callback_data!, "cq_run_folder");
    expect(String(folderPreview.body.text)).toContain("• Folder: <code>Fiqh</code>");
    const confirmFolderBtn = (folderPreview.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Konfirmasi Jalankan"));
    await sendCb(confirmFolderBtn!.callback_data!, "cq_confirm_folder");
    const jobs = store.sql.exec<JobRow>(`SELECT * FROM jobs`).toArray();
    expect(jobs).toHaveLength(1);
    expect(jobs[0]!.drive_input).toBe("fld_fiqh");
    expect(jobs[0]!.name).toBe("Fiqh");
  });

  it("DriveClient.listDriveFiles lists directly by folderId without resolving hub folders", async () => {
    const requestedUrls: string[] = [];
    const drive = new DriveClient(store.sql, async (input) => {
      const url = decodeURIComponent(String(input));
      requestedUrls.push(url);
      return new Response(
        JSON.stringify({
          files: [{ id: "child_1", name: "subfile.pdf", mimeType: "application/pdf" }],
        }),
        { status: 200 }
      );
    });
    const res = await drive.listDriveFiles("at_1", { folderId: "fld_direct_123", limit: 30 });
    expect(res.folder_id).toBe("fld_direct_123");
    expect(res.files).toHaveLength(1);
    expect(requestedUrls).toHaveLength(1);
    expect(requestedUrls[0]).toContain("'fld_direct_123' in parents");
  });

  it("dynamically filters Telegram GPU buttons to eligible Colab account profiles (shows G4, hides L4-HM)", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const syncedDeps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      getAvailableProfiles: async () => [
        "cpu" as const,
        "cpu_highram" as const,
        "t4" as const,
        "t4_highmem" as const,
        "l4" as const,
        "g4" as const,
        "a100" as const,
        "a100_highmem" as const,
      ],
      nowMs: BASE_NOW + 50,
    };

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 10, chat: { id: 998877 }, text: "/gpu" } }),
      }),
      env,
      syncedDeps
    );
    const gpuPanel = calls.filter((c) => c.method === "sendMessage").pop()!;
    const gpuTexts = (gpuPanel.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .map((b) => b.text);
    expect(gpuTexts).toContain("G4");
    expect(gpuTexts).toContain("T4-HM");
    expect(gpuTexts).toContain("A100-HM");
    expect(gpuTexts).not.toContain("L4-HM");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 11, chat: { id: 998877 }, text: "/kunci_gpu" } }),
      }),
      env,
      syncedDeps
    );
    const lockPanel = calls.filter((c) => c.method === "sendMessage").pop()!;
    const lockTexts = (lockPanel.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .map((b) => b.text);
    expect(lockTexts).toContain("🔒 Kunci G4");
    expect(lockTexts).toContain("🔒 Kunci T4-HM");
    expect(lockTexts).toContain("🔒 Kunci A100-HM");
    expect(lockTexts).not.toContain("🔒 Kunci L4-HM");

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 12, chat: { id: 998877 }, text: "/kunci_gpu l4-hm" } }),
      }),
      env,
      syncedDeps
    );
    expect(String(calls.filter((c) => c.method === "sendMessage").pop()!.body.text)).toContain(
      "tidak tersedia di akun Colab Anda"
    );
  });

  it("hides GPU selection in /inbox and reuses live GPU when choosing a file or folder and switching short tasks", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const FOLDER = "application/vnd.google-apps.folder";

    // Register an active T4 runtime (already running!)
    registerActiveRuntime(store.sql, {
      runtime_name: "rt_live_t4",
      gpu_profile: "t4",
      pool: "gpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 1,
      nowMs: BASE_NOW,
    });

    const driveTree: Record<string, DriveFileItem[]> = {
      root: [
        { id: "fld_kitab", name: "Kitab", mimeType: FOLDER },
      ],
      fld_kitab: [
        { id: "file_kitab_md", name: "catatan.md", mimeType: "text/markdown" },
      ],
    };
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      listInboxFiles: async (folderId?: string) => driveTree[folderId ?? "root"] ?? [],
      nowMs: BASE_NOW + 100,
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    };

    // Open /inbox -> open Kitab folder -> select catatan.md (default inferred recipe is publish_document -> cpu!)
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const rootMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const kitabBtn = (rootMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text === "📁 Kitab");
    const kitabMsg = await sendCb(kitabBtn!.callback_data!, "cq_open_kitab_live");
    const fileBtn = (kitabMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("catatan.md"));

    // Preview must already pin T4 (running) and hide Pilih GPU!
    const previewMsg = await sendCb(fileBtn!.callback_data!, "cq_prev_md_live");
    expect(String(previewMsg.body.text)).toContain("GPU: <b>T4</b>");
    expect(String(previewMsg.body.text)).toContain("pakai yang sudah menyala");
    expect(String(previewMsg.body.text)).toContain("📖 Cetak PDF Rapi");
    const prevBtns = (previewMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    expect(prevBtns.some((b) => b.text.includes("Pilih GPU"))).toBe(false);
    expect(prevBtns.some((b) => b.text === "L4" || b.text === "A100")).toBe(false);

    // Switch task to Ambil Kitab (normally CPU) -> must STILL keep live T4 GPU!
    const ambilKitabBtn = prevBtns.find((b) => b.text.includes("Ambil Kitab"));
    expect(ambilKitabBtn?.callback_data).toBeTruthy();
    const switchedMsg = await sendCb(ambilKitabBtn!.callback_data!, "cq_switch_kitab_live");
    expect(String(switchedMsg.body.text)).toContain("📚 Ambil Kitab");
    expect(String(switchedMsg.body.text)).toContain("GPU: <b>T4</b>");
    const switchedBtns = (switchedMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    expect(switchedBtns.some((b) => b.text.includes("Pilih GPU"))).toBe(false);

    // Confirm -> job is enqueued on live T4 GPU!
    const confirmBtn = switchedBtns.find((b) => b.text.includes("Konfirmasi Jalankan"));
    await sendCb(confirmBtn!.callback_data!, "cq_confirm_live");
    const jobs = store.sql.exec<JobRow>(`SELECT * FROM jobs`).toArray();
    expect(jobs).toHaveLength(1);
    expect(jobs[0]!.recipe).toBe("shamela_bulk_export");
    expect(jobs[0]!.gpu_profile).toBe("t4");
  });

  it("pins pending gpu_lock_request GPU in /inbox quick run when GPU is starting", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    setGpuLockRequest(
      store.sql,
      {
        request_id: "req_l4_1",
        profile: "l4",
        requested_at: BASE_NOW,
        attempts: 0,
        next_try_at: BASE_NOW,
      },
      BASE_NOW
    );

    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      listInboxFiles: async () => [{ id: "f1", name: "kitab.pdf", mimeType: "application/pdf" }],
      nowMs: BASE_NOW + 50,
    };

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const inboxMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const fileBtn = (inboxMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("kitab.pdf"));

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({
          callback_query: {
            id: "cq_prev_lock_req",
            data: fileBtn!.callback_data,
            message: { message_id: 100, chat: { id: 998877 } },
          },
        }),
      }),
      env,
      deps
    );
    const prevMsg = calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    expect(String(prevMsg.body.text)).toContain("GPU: <b>L4</b>");
    expect(String(prevMsg.body.text)).toContain("pakai yang sedang dinyalakan");
    const prevBtns = (prevMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    expect(prevBtns.some((b) => b.text.includes("Pilih GPU"))).toBe(false);
  });

  it("exposes Buat Vault Obsidian in /inbox Quick Run and auto-chains OCR -> Vault for PDFs", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      listInboxFiles: async () => [
        { id: "pdf_kitab_1", name: "Al_Risalah.pdf", mimeType: "application/pdf" },
        { id: "md_kitab_2", name: "Ushul.md", mimeType: "text/markdown" },
      ],
      nowMs: BASE_NOW + 500,
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    };

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const inboxMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const pdfBtn = (inboxMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Al_Risalah.pdf"));

    const preview = await sendCb(pdfBtn!.callback_data!, "cq_prev_pdf");
    const obsBtn = (preview.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Buat Vault Obsidian"));
    expect(obsBtn?.callback_data).toBeTruthy();

    const obsPreview = await sendCb(obsBtn!.callback_data!, "cq_pick_obs");
    const confirmBtn = (obsPreview.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Konfirmasi Jalankan"));
    await sendCb(confirmBtn!.callback_data!, "cq_confirm_obs_pdf");

    const jobs = store.sql.exec<JobRow>(`SELECT * FROM jobs ORDER BY stage_index ASC`).toArray();
    expect(jobs).toHaveLength(2);
    expect(jobs[0]!.recipe).toBe("ocr_pdf_to_drive");
    expect(jobs[0]!.drive_input).toBe("pdf_kitab_1");
    expect(jobs[1]!.recipe).toBe("obsidian_vault_builder");
    expect(jobs[1]!.drive_input).toBe("$PREV_OUTPUT");
    expect(JSON.parse(jobs[1]!.params_json)).toMatchObject({
      vault_name: "Al_Risalah",
      mode: "new",
      export_zip: true,
      rtl: true,
    });
  });

  it("renders Zone 3 Turats Lab panel via /turats and exposes it from main menu", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      nowMs: BASE_NOW,
    };

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 2, chat: { id: 998877 }, text: "/menu" } }),
      }),
      env,
      deps
    );
    const menuMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const menuButtons = (menuMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    expect(menuButtons.some((b) => b.text.includes("Lab Turats"))).toBe(true);

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 3, chat: { id: 998877 }, text: "/turats" } }),
      }),
      env,
      deps
    );
    const turatsMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const txt = String(turatsMsg.body.text ?? "");
    expect(txt).toContain("Lab Turats");
    expect(txt).toContain("16 Recipe");
    expect(txt).toContain("query_semantic_index");
    expect(txt).toContain("lab_tashkil_pipeline");
    expect(txt).toContain("lab_text_alignment");
    expect(txt).toContain("lab_turats_network");
    expect(txt).toContain("lab_diachronic_lexicon");
    expect(txt).toContain("Meja E");
    expect(txt).toContain("lab_balaghah_rhetoric");
    expect(txt).toContain("Meja F");
    expect(txt).toContain("lab_nahwu_syntax_profiler");
    expect(txt).toContain("Meja G");
    expect(txt).toContain("lab_comparative_semitic");
    expect(txt).toContain("Meja H");
    expect(txt).toContain("lab_tahqiq_stemma");
    expect(txt).toContain("Meja I");
    expect(txt).toContain("lab_qiraat_phonology");
    expect(txt).toContain("Meja J");
    expect(txt).toContain("lab_vllm_linguistic_miner");
    expect(txt).toContain("Meja K");
  });

  it("supports multi-selection of files in /inbox and sequential multi-action pipelines", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const allFiles: DriveFileItem[] = Array.from({ length: 12 }, (_, idx) => ({
      id: `pdf_${idx + 1}`,
      name: `Kitab_${String(idx + 1).padStart(2, "0")}.pdf`,
      mimeType: "application/pdf",
    }));
    let alarmCount = 0;
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {
        alarmCount++;
      },
      listInboxFiles: async () => allFiles,
      nowMs: BASE_NOW + 1000,
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    };

    // 1. Open /inbox -> click Pilih Banyak
    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const inboxMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const enterMultiBtn = (inboxMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Pilih Banyak"));
    expect(enterMultiBtn?.callback_data).toBeTruthy();

    // 2. Select Kitab_01.pdf on page 1, navigate to page 2, select Kitab_11.pdf -> selection persists across pages
    const multiPage1 = await sendCb(enterMultiBtn!.callback_data!, "cq_enter_multi");
    expect(String(multiPage1.body.text)).toContain("Mode Pilih Banyak");
    const k1Btn = (multiPage1.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Kitab_01.pdf"));
    const afterPick1 = await sendCb(k1Btn!.callback_data!, "cq_pick_k1");
    const nextBtn = (afterPick1.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Berikutnya"));
    expect(nextBtn?.callback_data).toBeTruthy();

    const multiPage2 = await sendCb(nextBtn!.callback_data!, "cq_multi_p2");
    expect(String(multiPage2.body.text)).toContain("1/20");
    const k11Btn = (multiPage2.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Kitab_11.pdf"));
    const afterPick2 = await sendCb(k11Btn!.callback_data!, "cq_pick_k11");
    expect(String(afterPick2.body.text)).toContain("2/20");

    // 3. Proceed to Quick Run preview with 2 selected files
    const proceedBtn = (afterPick2.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Lanjut Pilih Aksi (2 item)"));
    expect(proceedBtn?.callback_data).toBeTruthy();
    const previewMsg = await sendCb(proceedBtn!.callback_data!, "cq_proceed_multi");
    expect(String(previewMsg.body.text)).toContain("Target: <b>2 item</b>");
    expect(String(previewMsg.body.text)).toContain("Kitab_01.pdf");
    expect(String(previewMsg.body.text)).toContain("Kitab_11.pdf");

    // 4. Enable Multi-Aksi Berurutan -> add Harakati Kitab -> add Buat Vault Obsidian
    const toggleMultiActionBtn = (previewMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Multi-Aksi Berurutan: OFF"));
    expect(toggleMultiActionBtn?.callback_data).toBeTruthy();
    const multiActionOn = await sendCb(toggleMultiActionBtn!.callback_data!, "cq_multi_action_on");
    expect(String(multiActionOn.body.text)).toContain("Urutan Aksi (1)");

    const tashkilBtn = (multiActionOn.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Harakati Kitab"));
    const afterAdd2 = await sendCb(tashkilBtn!.callback_data!, "cq_add_tashkil");

    const vaultBtn = (afterAdd2.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Buat Vault Obsidian"));
    const afterAdd3 = await sendCb(vaultBtn!.callback_data!, "cq_add_vault");
    expect(String(afterAdd3.body.text)).toContain("Urutan Aksi (3)");
    expect(String(afterAdd3.body.text)).toContain("1. 📄 Salin Teks PDF");
    expect(String(afterAdd3.body.text)).toContain("2. ✨ Harakati Kitab");
    expect(String(afterAdd3.body.text)).toContain("3. 🗺️ Buat Vault Obsidian");

    // 5. Confirm -> enqueues 3-stage sequential pipeline with drive_inputs on stage 0 and $PREV_OUTPUT on stages 1..2
    const confirmBtn = (afterAdd3.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Konfirmasi Jalankan (3 Aksi Berurutan)"));
    expect(confirmBtn?.callback_data).toBeTruthy();
    const confirmMsg = await sendCb(confirmBtn!.callback_data!, "cq_confirm_multi_seq");
    expect(String(confirmMsg.body.text)).toContain("Pipeline 3 tahap berurutan");
    expect(alarmCount).toBe(1);

    const jobs = store.sql.exec<JobRow>(`SELECT * FROM jobs ORDER BY stage_index ASC`).toArray();
    expect(jobs).toHaveLength(3);
    expect(jobs[0]!.pipeline_id).toBeTruthy();
    expect(jobs[1]!.pipeline_id).toBe(jobs[0]!.pipeline_id);
    expect(jobs[2]!.pipeline_id).toBe(jobs[0]!.pipeline_id);

    expect(jobs[0]!.recipe).toBe("ocr_pdf_to_drive");
    expect(jobs[0]!.drive_input).toBeNull();
    expect(JSON.parse(jobs[0]!.drive_inputs_json!)).toEqual(["pdf_1", "pdf_11"]);
    expect(jobs[0]!.depends_on_job_id).toBeNull();

    expect(jobs[1]!.recipe).toBe("lab_tashkil_pipeline");
    expect(jobs[1]!.drive_input).toBe("$PREV_OUTPUT");
    expect(jobs[1]!.depends_on_job_id).toBe(jobs[0]!.id);

    expect(jobs[2]!.recipe).toBe("obsidian_vault_builder");
    expect(jobs[2]!.drive_input).toBe("$PREV_OUTPUT");
    expect(jobs[2]!.depends_on_job_id).toBe(jobs[1]!.id);
  });

  it("supports Reset Aksi in multi-action mode and Batal Pilih in inbox multi-select", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {},
      listInboxFiles: async () => [
        { id: "f_a", name: "a.md", mimeType: "text/markdown" },
        { id: "f_b", name: "b.md", mimeType: "text/markdown" },
      ],
      nowMs: BASE_NOW + 2000,
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "editMessageText" || c.method === "sendMessage").pop()!;
    };

    await handleTelegramWebhook(
      new Request("https://hub.workers.dev/api/telegram/webhook", {
        method: "POST",
        headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
        body: JSON.stringify({ message: { message_id: 1, chat: { id: 998877 }, text: "/inbox" } }),
      }),
      env,
      deps
    );
    const inboxMsg = calls.filter((c) => c.method === "sendMessage").pop()!;
    const enterBtn = (inboxMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Pilih Banyak"));
    const multiMsg = await sendCb(enterBtn!.callback_data!, "cq_enter");

    // Select entire page
    const selectPageBtn = (multiMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Pilih Halaman"));
    const pageSelected = await sendCb(selectPageBtn!.callback_data!, "cq_sel_page");
    expect(String(pageSelected.body.text)).toContain("2/20");

    // Cancel multi-select -> returns to normal browse mode
    const cancelBtn = (pageSelected.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Batal Pilih"));
    const normalMsg = await sendCb(cancelBtn!.callback_data!, "cq_exit_multi");
    expect(String(normalMsg.body.text)).not.toContain("Mode Pilih Banyak");

    // Open single file -> enable multi-action -> Reset Aksi hides confirm button
    const fileBtn = (normalMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("a.md"));
    const prevMsg = await sendCb(fileBtn!.callback_data!, "cq_open_a");
    const toggleBtn = (prevMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Multi-Aksi Berurutan: OFF"));
    const onMsg = await sendCb(toggleBtn!.callback_data!, "cq_on_a");
    const resetBtn = (onMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard
      .flat()
      .find((b) => b.text.includes("Reset Aksi"));
    const emptyMsg = await sendCb(resetBtn!.callback_data!, "cq_reset_a");
    expect(String(emptyMsg.body.text)).toContain("Belum ada aksi dipilih");
    const emptyBtns = (emptyMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    expect(emptyBtns.some((b) => b.text.includes("Konfirmasi Jalankan"))).toBe(false);
  });

  it("supports Telegram Lock CPU menu, separated GPU/CPU lock status, idempotent double-tap callbacks (<64 bytes), and isolated CPU release", async () => {
    const { calls, fetchImpl } = makeMockTgFetch();
    const tg = new TelegramClient(env, store.sql, fetchImpl);
    // Seed valid Google OAuth
    store.sql.exec(
      `INSERT OR REPLACE INTO oauth_tokens
       (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
       VALUES ('google', 'at_valid', 'rt_valid', ?, ?, 'valid', NULL, NULL, 'colaboratory drive', ?)`,
      BASE_NOW + 3_600_000,
      BASE_NOW,
      BASE_NOW
    );

    // Pre-seed a locked GPU L4 to verify full GPU/CPU independence in menu & release
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_l4",
      gpu_profile: "l4",
      pool: "gpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 1,
      nowMs: BASE_NOW,
    });

    let alarmCount = 0;
    let teardownCount = 0;
    const deps = {
      sql: store.sql,
      tx: store.tx,
      tg,
      baseUrl: "https://hub.workers.dev",
      scheduleAlarm: () => {
        alarmCount++;
      },
      teardownPendingRuntimes: async () => {
        teardownCount++;
      },
      nowMs: BASE_NOW + 500,
    };

    const sendText = async (text: string, msgId: number) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({ message: { message_id: msgId, chat: { id: 998877 }, text } }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "sendMessage" || c.method === "editMessageText").pop()!;
    };

    const sendCb = async (cbData: string, cqId: string) => {
      await handleTelegramWebhook(
        new Request("https://hub.workers.dev/api/telegram/webhook", {
          method: "POST",
          headers: { "X-Telegram-Bot-Api-Secret-Token": env.TELEGRAM_WEBHOOK_SECRET },
          body: JSON.stringify({
            callback_query: {
              id: cqId,
              data: cbData,
              message: { message_id: 100, chat: { id: 998877 } },
            },
          }),
        }),
        env,
        deps
      );
      return calls.filter((c) => c.method === "sendMessage" || c.method === "editMessageText").pop()!;
    };

    // 1. /menu shows separated GPU Lock (locked L4) and CPU Lock (off) + Lock CPU button
    const menuMsg = await sendText("/menu", 1);
    const menuText = String(menuMsg.body.text);
    expect(menuText).toContain("Status GPU Lock:");
    expect(menuText).toContain("Status CPU Lock:");
    expect(menuText).toContain("L4");
    expect(menuText).toContain("Mati / Tidak terkunci");
    const menuBtns = (menuMsg.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    for (const b of menuBtns) {
      if (b.callback_data) expect(Buffer.byteLength(b.callback_data, "utf8")).toBeLessThan(64);
    }
    const openCpuLockBtn = menuBtns.find((b) => b.text.includes("Lock CPU"))!;
    expect(openCpuLockBtn?.callback_data).toBeTruthy();

    // 2. Open Lock CPU panel -> offers both Lock CPU and Lock CPU High-RAM (<64 bytes callback_data)
    const cpuPanel = await sendCb(openCpuLockBtn.callback_data!, "cq_open_cpu_panel");
    const cpuPanelBtns = (cpuPanel.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    const lockCpuBtn = cpuPanelBtns.find((b) => b.text === "🖥️ Lock CPU")!;
    const lockCpuHrBtn = cpuPanelBtns.find((b) => b.text === "🖥️ Lock CPU High-RAM")!;
    expect(lockCpuBtn?.callback_data).toBeTruthy();
    expect(lockCpuHrBtn?.callback_data).toBeTruthy();
    expect(Buffer.byteLength(lockCpuBtn.callback_data!, "utf8")).toBeLessThan(64);
    expect(Buffer.byteLength(lockCpuHrBtn.callback_data!, "utf8")).toBeLessThan(64);

    // 3. Tap Lock CPU + simulate double-tap idempotency
    await sendCb(lockCpuBtn.callback_data!, "cq_lock_cpu_1");
    expect(getCpuLockRequest(store.sql)?.profile).toBe("cpu");
    expect(getGpuLockRequest(store.sql)).toBeNull();
    expect(alarmCount).toBe(1);

    await sendCb(lockCpuBtn.callback_data!, "cq_lock_cpu_dup");
    const dupAnswer = calls.filter((c) => c.method === "answerCallbackQuery").pop();
    expect(String(dupAnswer?.body.text)).toContain("Sudah diproses");
    expect(alarmCount).toBe(1);

    // 4. Simulate CPU runtime acquired & locked alongside L4 -> /menu shows BOTH locked + separate Release CPU button
    store.sql.exec(`DELETE FROM tg_state WHERE key = 'cpu_lock_request'`);
    registerActiveRuntime(store.sql, {
      runtime_name: "runtimes/locked_cpu",
      gpu_profile: "cpu",
      pool: "cpu",
      state: "idle",
      current_job_id: null,
      retention_mode: "persistent",
      locked: 1,
      nowMs: BASE_NOW + 600,
    });

    const menuBoth = await sendText("/menu", 2);
    const bothText = String(menuBoth.body.text);
    expect(bothText).toContain("GPU L4 Terkunci");
    expect(bothText).toContain("CPU CPU Terkunci");
    const bothBtns = (menuBoth.body.reply_markup as { inline_keyboard: InlineButton[][] }).inline_keyboard.flat();
    const releaseGpuBtn = bothBtns.find((b) => b.text === "🔓 Lepas & Matikan GPU");
    const releaseCpuBtn = bothBtns.find((b) => b.text === "🔓 Lepas & Matikan CPU");
    expect(releaseGpuBtn).toBeDefined();
    expect(releaseCpuBtn).toBeDefined();

    // 5. Tap Release CPU -> marks ONLY CPU for teardown, triggers eager teardown callback, leaves GPU L4 locked!
    const afterRelCpu = await sendCb(releaseCpuBtn!.callback_data!, "cq_rel_cpu");
    expect(String(afterRelCpu.body.text)).toContain("CPU Dimatikan");
    expect(teardownCount).toBe(1);
    expect(getActiveRuntimeByName(store.sql, "runtimes/locked_cpu")?.state).toBe("pending_delete");
    expect(getActiveRuntimeByName(store.sql, "runtimes/locked_cpu")?.locked).toBe(0);
    // Locked GPU L4 MUST remain completely untouched!
    expect(getActiveRuntimeByName(store.sql, "runtimes/locked_l4")?.state).toBe("idle");
    expect(getActiveRuntimeByName(store.sql, "runtimes/locked_l4")?.locked).toBe(1);
  });
});
