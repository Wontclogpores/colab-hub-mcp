import type {
  Env,
  GpuProfile,
  JobLogRow,
  JobRow,
  SqlStorageLike,
  TxRunner,
} from "../types";
import { isValidGpuProfile } from "../types";
import { signReauthUrl, timingSafeEqualStr } from "../utils/crypto";
import { getAuthRow, getPoolOccupancy } from "../do/scheduler";
import {
  formatDefaultGpuLabel,
  formatFallbackPolicyLabel,
  getComputePrefs,
  isValidDefaultGpuPref,
  isValidFallbackPolicy,
  setComputePrefs,
  type DefaultGpuPref,
  type FallbackPolicy,
} from "../do/compute_prefs";
import { getCuUsageSummary, setCuBaseline } from "../do/cu_ledger";
import {
  cancelJobState,
  consumeOneTimeAction,
  createTgAction,
  enqueueSubmission,
  readTgAction,
  resumeJobState,
  stopAllJobsState,
} from "../do/state";
import { getRecipe, inferRecipeFromFilename, RECIPES } from "../recipes/registry";
import type { DriveFileItem } from "../drive/client";
import {
  escapeHtml,
  formatDuration,
  truncateLabel,
  type InlineButton,
  type TelegramClient,
} from "./client";

export interface TelegramWebhookDeps {
  sql: SqlStorageLike;
  tx: TxRunner;
  tg: TelegramClient;
  baseUrl: string;
  scheduleAlarm: () => void | Promise<void>;
  listInboxFiles?: () => Promise<DriveFileItem[]>;
  readSummaryText?: (summaryFileId: string) => Promise<string>;
  fetchLiveLogTail?: (job: JobRow) => Promise<string | null>;
  getColabSubscription?: () => Promise<{ ok: boolean; tier?: string }>;
  nowMs?: number;
}

interface TgUpdate {
  message?: {
    message_id?: number;
    chat?: { id?: number | string };
    text?: string;
  };
  callback_query?: {
    id: string;
    data?: string;
    message?: {
      message_id?: number;
      chat?: { id?: number | string };
    };
  };
}

function getQuickRunRecipes(): string[] {
  return RECIPES.filter((r) => r.runnable && r.quick_runnable !== false).map((r) => r.name);
}

function gpuButtonLabel(g: GpuProfile): string {
  return g === "cpu_highram" ? "CPU-HR" : g.toUpperCase();
}

function formatOAuthStatus(sql: SqlStorageLike, nowMs: number): string {
  const auth = getAuthRow(sql);
  if (!auth) return "Belum terhubung ❌";
  if (auth.auth_state === "expired") return "Kedaluwarsa (Perlu Re-Auth) ⚠️";
  const days = Math.max(1, Math.min(7, Math.floor((nowMs - auth.refresh_token_issued_at) / 86_400_000) + 1));
  return `Hari ke-${days}/7 ✅`;
}

function makeNavBtn(
  sql: SqlStorageLike,
  label: string,
  view: string,
  nowMs: number
): InlineButton {
  const tok = createTgAction(sql, {
    action_type: "menu_nav",
    payload: { view },
    one_time: false,
    ttl_ms: 86_400_000,
    nowMs,
  });
  return { text: truncateLabel(label, 48), callback_data: `a:${tok}` };
}

async function renderMainMenu(
  env: Env,
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const occ = getPoolOccupancy(deps.sql);
  const queued = deps.sql
    .exec<{ c: number }>(`SELECT COUNT(*) as c FROM jobs WHERE status IN ('queued', 'awaiting_auth')`)
    .one().c;
  const authTxt = formatOAuthStatus(deps.sql, nowMs);
  const prefs = getComputePrefs(deps.sql);

  const text =
    `🎛️ <b>Colab-Hub Control Center</b>\n` +
    `• Pool: <b>GPU ${occ.gpu}/${env.MAX_CONCURRENT_GPU}</b> | <b>CPU ${occ.cpu}/${env.MAX_CONCURRENT_CPU}</b>\n` +
    `• Antrian/Tertunda: <b>${queued}</b>\n` +
    `• Hardware: <b>${escapeHtml(formatDefaultGpuLabel(prefs.default_gpu))}</b> | Fallback: <b>${escapeHtml(formatFallbackPolicyLabel(prefs.fallback_policy))}</b>\n` +
    `• Google OAuth: ${authTxt}`;

  const keyboard: InlineButton[][] = [
    [
      makeNavBtn(deps.sql, "📊 Job Aktif & Antrian", "active", nowMs),
      makeNavBtn(deps.sql, "📥 Inbox Quick Run", "inbox", nowMs),
    ],
    [
      makeNavBtn(deps.sql, "🕒 Riwayat Terakhir", "history", nowMs),
      makeNavBtn(deps.sql, "🔑 Status OAuth", "auth", nowMs),
    ],
    [
      makeNavBtn(deps.sql, "💳 Saldo & Riwayat CU", "cu", nowMs),
      makeNavBtn(deps.sql, "🎛️ GPU & Fallback", "gpu", nowMs),
    ],
    [makeNavBtn(deps.sql, "🚨 STOP ALL GPUs", "stopall", nowMs)],
  ];

  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderActiveJobs(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const rows = deps.sql
    .exec<JobRow>(
      `SELECT * FROM jobs
       WHERE status IN ('running', 'starting', 'cancelling', 'queued', 'awaiting_auth')
       ORDER BY created_at ASC LIMIT 8`
    )
    .toArray();

  const keyboard: InlineButton[][] = [];
  let text = `📊 <b>Job Aktif & Antrian (${rows.length})</b>\n`;
  if (rows.length === 0) {
    text += `\n<i>Tidak ada job yang sedang berjalan atau antri.</i>`;
  } else {
    for (const j of rows) {
      const pct = typeof j.progress_pct === "number" ? ` [${j.progress_pct}%]` : "";
      text += `\n• <b>${escapeHtml(j.name)}</b> (<code>${j.id}</code>)\n  ${j.status}${pct} · ${escapeHtml(j.recipe)} @ ${j.gpu_profile.toUpperCase()}`;
      const logTok = createTgAction(deps.sql, {
        action_type: "job_action",
        payload: { job_id: j.id, op: "logs" },
        one_time: false,
        ttl_ms: 86_400_000,
        nowMs,
      });
      const stopTok = createTgAction(deps.sql, {
        action_type: "job_action",
        payload: { job_id: j.id, op: "cancel" },
        one_time: false,
        ttl_ms: 86_400_000,
        nowMs,
      });
      keyboard.push([
        { text: truncateLabel(`📜 Log ${j.name}`, 24), callback_data: `a:${logTok}` },
        { text: truncateLabel(`🛑 Stop ${j.name}`, 24), callback_data: `a:${stopTok}` },
      ]);
    }
  }
  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderHistory(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const rows = deps.sql
    .exec<JobRow>(
      `SELECT * FROM jobs
       WHERE status IN ('completed', 'failed', 'timed_out', 'cancelled')
       ORDER BY COALESCE(finished_at, created_at) DESC LIMIT 5`
    )
    .toArray();

  const keyboard: InlineButton[][] = [];
  let text = `🕒 <b>Riwayat Terakhir (${rows.length})</b>\n`;
  if (rows.length === 0) {
    text += `\n<i>Belum ada riwayat job selesai.</i>`;
  } else {
    for (const j of rows) {
      const icon = j.status === "completed" ? "✅" : j.status === "cancelled" ? "🛑" : "❌";
      text += `\n${icon} <b>${escapeHtml(j.name)}</b> (<code>${j.id}</code>) · ${j.status}`;
      const rowBtns: InlineButton[] = [];
      if (j.drive_output_url) {
        rowBtns.push({ text: truncateLabel(`📂 ${j.name}`, 24), url: j.drive_output_url });
      }
      if (j.status !== "completed") {
        const resTok = createTgAction(deps.sql, {
          action_type: "job_action",
          payload: { job_id: j.id, op: "resume" },
          one_time: false,
          ttl_ms: 86_400_000,
          nowMs,
        });
        rowBtns.push({ text: "🔁 Resume", callback_data: `a:${resTok}` });
      }
      if (rowBtns.length > 0) keyboard.push(rowBtns);
    }
  }
  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderInboxList(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  if (!deps.listInboxFiles) {
    await deps.tg.upsertMenuMessage(
      `📥 <b>Inbox Quick Run</b>\n\n⚠️ Google Drive belum terhubung. Gunakan /auth terlebih dahulu.`,
      [[makeNavBtn(deps.sql, "🔑 Hubungkan Google OAuth", "auth", nowMs)]],
      { forceNew, nowMs }
    );
    return;
  }

  let files: DriveFileItem[];
  try {
    files = await deps.listInboxFiles();
  } catch (err) {
    await deps.tg.upsertMenuMessage(
      `📥 <b>Inbox Quick Run</b>\n\n❌ Gagal membaca <code>Drive:/Colab-Hub/inbox/</code>: ${escapeHtml(String(err).slice(0, 200))}`,
      [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]],
      { forceNew, nowMs }
    );
    return;
  }

  const keyboard: InlineButton[][] = [];
  let text = `📥 <b>Inbox Quick Run (Drive:/Colab-Hub/inbox/)</b>\n`;
  if (files.length === 0) {
    text += `\n<i>Inbox kosong. Upload PDF/audio/dataset ke folder Colab-Hub/inbox di Google Drive.</i>`;
  } else {
    text += `\nPilih file untuk dijalankan cepat:`;
    const prefs = getComputePrefs(deps.sql);
    for (const f of files.slice(0, 10)) {
      const isFolder = f.mimeType === "application/vnd.google-apps.folder";
      const prefix = isFolder ? "📁 " : "📄 ";
      const inferred = inferRecipeFromFilename(f.name, f.mimeType);
      const initialGpu = prefs.default_gpu !== "auto" ? prefs.default_gpu : inferred.gpu_profile;
      const tok = createTgAction(deps.sql, {
        action_type: "quick_run_preview",
        payload: {
          file_id: f.id,
          name: f.name,
          mime_type: f.mimeType,
          recipe: inferred.recipe,
          gpu_profile: initialGpu,
        },
        one_time: false,
        ttl_ms: 900_000,
        nowMs,
      });
      keyboard.push([{ text: truncateLabel(`${prefix}${f.name}`, 48), callback_data: `a:${tok}` }]);
    }
  }
  keyboard.push([makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew, nowMs });
}

async function renderQuickRunPreview(
  deps: TelegramWebhookDeps,
  payload: { file_id: string; name: string; recipe: string; gpu_profile: GpuProfile },
  nowMs: number
): Promise<void> {
  const def = getRecipe(payload.recipe);
  const runnable = Boolean(def?.runnable);
  const wave2Notice = !runnable
    ? `\n⚠️ <b>Recipe belum aktif:</b> <code>${escapeHtml(payload.recipe)}</code> belum aktif. Tap <b>⚙️ Ganti GPU/Recipe</b> untuk memilih recipe aktif.\n`
    : "";
  const highCostBanner =
    payload.gpu_profile === "a100"
      ? `\n⚠️ <b>HIGH COST (A100):</b> Memakai Compute Units tinggi — pastikan benar-benar diperlukan!\n`
      : "";

  const text =
    `⚡ <b>Konfirmasi Quick Run</b>\n` +
    `• File: <code>${escapeHtml(truncateLabel(payload.name, 120))}</code>\n` +
    `• Recipe: <code>${escapeHtml(payload.recipe)}</code>\n` +
    `• GPU: <b>${payload.gpu_profile.toUpperCase()}</b>` +
    wave2Notice +
    highCostBanner;

  const cfgTok = createTgAction(deps.sql, {
    action_type: "quick_run_config",
    payload,
    one_time: false,
    ttl_ms: 900_000,
    nowMs,
  });

  const keyboard: InlineButton[][] = [];
  if (runnable) {
    const confirmTok = createTgAction(deps.sql, {
      action_type: "quick_run_confirm",
      payload,
      one_time: true,
      ttl_ms: 900_000,
      nowMs,
    });
    keyboard.push([{ text: "✅ Konfirmasi Jalankan", callback_data: `a:${confirmTok}` }]);
  }
  keyboard.push([
    { text: "⚙️ Ganti GPU/Recipe", callback_data: `a:${cfgTok}` },
    makeNavBtn(deps.sql, "❌ Batal", "inbox", nowMs),
  ]);
  await deps.tg.upsertMenuMessage(text, keyboard, { forceNew: false, nowMs });
}

async function renderQuickRunConfig(
  deps: TelegramWebhookDeps,
  payload: { file_id: string; name: string; recipe: string; gpu_profile: GpuProfile },
  nowMs: number
): Promise<void> {
  const text =
    `⚙️ <b>Pilih GPU / Recipe untuk Quick Run</b>\n` +
    `• File: <code>${escapeHtml(payload.name)}</code>\n` +
    `• Saat ini: <code>${escapeHtml(payload.recipe)}</code> @ <b>${payload.gpu_profile.toUpperCase()}</b>`;

  const gpuGroups: GpuProfile[][] = [
    ["cpu", "cpu_highram"],
    ["t4", "l4", "a100"],
  ];
  const gpuRows: InlineButton[][] = gpuGroups.map((group) =>
    group.map((g) => {
      const tok = createTgAction(deps.sql, {
        action_type: "quick_run_config",
        payload: { ...payload, set_gpu: g },
        one_time: false,
        ttl_ms: 900_000,
        nowMs,
      });
      const lbl = gpuButtonLabel(g);
      return { text: g === payload.gpu_profile ? `✓ ${lbl}` : lbl, callback_data: `a:${tok}` };
    })
  );

  const quickRecipes = getQuickRunRecipes();
  const recipeRows: InlineButton[][] = [];
  for (let i = 0; i < quickRecipes.length; i += 2) {
    const pair = quickRecipes.slice(i, i + 2);
    recipeRows.push(
      pair.map((r) => {
        const tok = createTgAction(deps.sql, {
          action_type: "quick_run_config",
          payload: { ...payload, set_recipe: r },
          one_time: false,
          ttl_ms: 900_000,
          nowMs,
        });
        return {
          text: truncateLabel(r === payload.recipe ? `✓ ${r}` : r, 24),
          callback_data: `a:${tok}`,
        };
      })
    );
  }

  const backTok = createTgAction(deps.sql, {
    action_type: "quick_run_preview",
    payload,
    one_time: false,
    ttl_ms: 900_000,
    nowMs,
  });

  await deps.tg.upsertMenuMessage(
    text,
    [...gpuRows, ...recipeRows, [{ text: "⬅️ Kembali ke Konfirmasi", callback_data: `a:${backTok}` }]],
    { forceNew: false, nowMs }
  );
}

async function renderAuthStatus(
  env: Env,
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const link = await signReauthUrl(deps.baseUrl, env.ADMIN_SECRET, 3600, nowMs);
  const status = formatOAuthStatus(deps.sql, nowMs);
  const text =
    `🔑 <b>Status Google OAuth</b>\n` +
    `• Status: ${status}\n` +
    `• Link re-auth 1-klik berlaku 60 menit (menggunakan proteksi CSRF state).`;

  await deps.tg.upsertMenuMessage(
    text,
    [
      [{ text: "🔗 Login / Re-Auth Google (1-Klik)", url: link }],
      [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
    ],
    { forceNew, nowMs }
  );
}

async function renderCuDashboard(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  let tierText = "Belum terbaca (OAuth belum aktif / MCP offline)";
  if (deps.getColabSubscription) {
    try {
      const sub = await deps.getColabSubscription();
      if (sub.ok && sub.tier) {
        tierText = sub.tier;
      }
    } catch {
      // keep fallback text cleanly
    }
  }

  const summary = getCuUsageSummary(deps.sql, nowMs);
  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }
  lines.push(`💳 <b>Saldo &amp; Riwayat Compute Units (CU)</b>`);
  lines.push(`• Paket Colab: <b>${escapeHtml(tierText)}</b>`);

  if (summary.baseline) {
    const calDate = new Date(summary.baseline.updated_at).toISOString().slice(0, 16).replace("T", " ") + " UTC";
    lines.push(
      `• Kalibrasi Awal: <b>${summary.baseline.balance_cu.toFixed(2)} CU</b> <i>(${calDate})</i>`
    );
    lines.push(`• Pemakaian Pasca-Kalibrasi: <code>-${summary.used_since_baseline_cu.toFixed(2)} CU</code>`);
    lines.push(
      `• Estimasi Sisa Saldo: <b>~${(summary.estimated_remaining_cu ?? 0).toFixed(2)} CU</b>`
    );
  } else {
    lines.push(
      `• Estimasi Sisa Saldo: <i>Belum dikalibrasi.</i> Kirim <code>/setcu &lt;angka&gt;</code> (mis. <code>/setcu 95.5</code> sesuai Colab → Resources).`
    );
  }

  lines.push(
    `• Pemakaian 7 Hari: <code>~${summary.used_7d_cu.toFixed(2)} CU</code> | 30 Hari: <code>~${summary.used_30d_cu.toFixed(2)} CU</code>`
  );

  const recent = summary.recent_entries.slice(0, 8);
  if (recent.length === 0) {
    lines.push("", `<i>Belum ada riwayat eksekusi job tercatat.</i>`);
  } else {
    lines.push("", `<b>Riwayat Pemakaian Terakhir (${recent.length}):</b>`);
    const iconMap: Record<string, string> = {
      completed: "✅",
      running: "⚙️",
      starting: "🚀",
      failed: "❌",
      timed_out: "⏱️",
      cancelled: "🛑",
    };
    for (const e of recent) {
      const icon = iconMap[e.status] ?? "•";
      const dur = formatDuration(e.started_at, e.finished_at ?? nowMs);
      lines.push(
        `• ${icon} <b>${escapeHtml(truncateLabel(e.name, 34))}</b> [${gpuButtonLabel(e.gpu_profile)} • ${dur}] → <code>~${e.estimated_cu.toFixed(2)} CU</code>`
      );
    }
  }

  lines.push(
    "",
    `<i>ℹ️ Colab MCP tidak menyediakan API angka saldo CU exact; estimasi dihitung dari durasi eksekusi × tarif profil GPU.</i>`
  );

  await deps.tg.upsertMenuMessage(
    lines.join("\n"),
    [
      [
        makeNavBtn(deps.sql, "🔄 Refresh", "cu", nowMs),
        makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs),
      ],
    ],
    { forceNew, nowMs }
  );
}

async function renderComputePrefs(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number,
  banner?: string
): Promise<void> {
  const prefs = getComputePrefs(deps.sql);
  const makePrefBtn = (
    label: string,
    active: boolean,
    patch: { default_gpu?: DefaultGpuPref; fallback_policy?: FallbackPolicy }
  ): InlineButton => {
    const tok = createTgAction(deps.sql, {
      action_type: "compute_pref_set",
      payload: patch,
      one_time: false,
      ttl_ms: 86_400_000,
      nowMs,
    });
    return { text: truncateLabel(active ? `✓ ${label}` : label, 30), callback_data: `a:${tok}` };
  };

  const lines: string[] = [];
  if (banner) {
    lines.push(banner, "");
  }
  lines.push(`🎛️ <b>Pengaturan GPU/CPU &amp; Fallback Otomatis</b>`);
  lines.push(`• Default Hardware: <b>${escapeHtml(formatDefaultGpuLabel(prefs.default_gpu))}</b>`);
  lines.push(`• Mode Fallback: <b>${escapeHtml(formatFallbackPolicyLabel(prefs.fallback_policy))}</b>`);
  lines.push(
    "",
    `<b>Prioritas:</b> Prompt eksplisit di Gemini <b>&gt;</b> Setting Telegram ini <b>&gt;</b> Default Recipe.`,
    `<b>Keamanan CU:</b> Fallback <b>hanya turun tingkat</b> (A100 → L4 → T4), tidak pernah auto-upgrade ke GPU lebih mahal.`,
    "",
    `<i>Tip cepat: bisa juga ketik <code>/gpu t4</code>, <code>/gpu l4</code>, <code>/gpu auto</code>, atau <code>/gpu strict</code>.</i>`
  );

  const keyboard: InlineButton[][] = [
    [
      makePrefBtn("🤖 Auto", prefs.default_gpu === "auto", { default_gpu: "auto" }),
      makePrefBtn("CPU", prefs.default_gpu === "cpu", { default_gpu: "cpu" }),
      makePrefBtn("CPU-HR", prefs.default_gpu === "cpu_highram", { default_gpu: "cpu_highram" }),
    ],
    [
      makePrefBtn("T4", prefs.default_gpu === "t4", { default_gpu: "t4" }),
      makePrefBtn("L4", prefs.default_gpu === "l4", { default_gpu: "l4" }),
      makePrefBtn("A100", prefs.default_gpu === "a100", { default_gpu: "a100" }),
    ],
    [
      makePrefBtn("⬇️ Smart GPU", prefs.fallback_policy === "smart_gpu", {
        fallback_policy: "smart_gpu",
      }),
      makePrefBtn("🔄 + CPU", prefs.fallback_policy === "step_down_cpu", {
        fallback_policy: "step_down_cpu",
      }),
      makePrefBtn("🔒 Strict", prefs.fallback_policy === "strict", {
        fallback_policy: "strict",
      }),
    ],
    [makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)],
  ];

  await deps.tg.upsertMenuMessage(lines.join("\n"), keyboard, { forceNew, nowMs });
}

async function renderStopAllConfirm(
  deps: TelegramWebhookDeps,
  forceNew: boolean,
  nowMs: number
): Promise<void> {
  const count = deps.sql
    .exec<{ c: number }>(
      `SELECT COUNT(*) as c FROM jobs WHERE status IN ('starting', 'running', 'queued', 'awaiting_auth')`
    )
    .one().c;

  const confirmTok = createTgAction(deps.sql, {
    action_type: "stop_all_confirm",
    payload: { count },
    one_time: true,
    ttl_ms: 900_000,
    nowMs,
  });

  const text =
    `🚨 <b>Konfirmasi STOP ALL GPUs</b>\n` +
    `Yakin matikan semua <b>${count}</b> job aktif/antrian/tertunda dan hentikan runtime Colab?`;

  await deps.tg.upsertMenuMessage(
    text,
    [
      [{ text: "🚨 YA, MATIKAN SEMUA", callback_data: `a:${confirmTok}` }],
      [makeNavBtn(deps.sql, "❌ Batal", "main", nowMs)],
    ],
    { forceNew, nowMs }
  );
}

export async function handleTelegramWebhook(
  req: Request,
  env: Env,
  deps: TelegramWebhookDeps
): Promise<Response> {
  const nowMs = deps.nowMs ?? Date.now();
  const secretHdr = req.headers.get("X-Telegram-Bot-Api-Secret-Token") ?? "";
  if (!(await timingSafeEqualStr(secretHdr, env.TELEGRAM_WEBHOOK_SECRET))) {
    return new Response("Unauthorized", { status: 401 });
  }

  let update: TgUpdate;
  try {
    update = (await req.json()) as TgUpdate;
  } catch {
    return new Response("OK", { status: 200 });
  }

  const chatId =
    update.message?.chat?.id ?? update.callback_query?.message?.chat?.id ?? null;
  if (chatId === null || String(chatId) !== String(env.TELEGRAM_CHAT_ID)) {
    // Silently ignore foreign chats
    return new Response("OK", { status: 200 });
  }

  try {
    if (update.message?.text) {
      const parts = update.message.text.trim().split(/\s+/);
      const cmd = (parts[0] ?? "").toLowerCase().split("@")[0] ?? "";
      if (cmd === "/menu" || cmd === "/start") {
        await renderMainMenu(env, deps, true, nowMs);
      } else if (cmd === "/status") {
        await renderActiveJobs(deps, true, nowMs);
      } else if (cmd === "/gpu") {
        const arg1 = (parts[1] ?? "").toLowerCase();
        const arg2 = (parts[2] ?? "").toLowerCase();
        if (!arg1) {
          await renderComputePrefs(deps, true, nowMs);
        } else if (arg1 === "fallback" && isValidFallbackPolicy(arg2)) {
          const saved = setComputePrefs(deps.sql, { fallback_policy: arg2 }, nowMs);
          await renderComputePrefs(
            deps,
            true,
            nowMs,
            `✅ <b>Mode fallback diubah ke:</b> ${escapeHtml(formatFallbackPolicyLabel(saved.fallback_policy))}`
          );
        } else if (isValidFallbackPolicy(arg1)) {
          const saved = setComputePrefs(deps.sql, { fallback_policy: arg1 }, nowMs);
          await renderComputePrefs(
            deps,
            true,
            nowMs,
            `✅ <b>Mode fallback diubah ke:</b> ${escapeHtml(formatFallbackPolicyLabel(saved.fallback_policy))}`
          );
        } else {
          const normGpu = arg1 === "cpu-hr" || arg1 === "cpuhr" ? "cpu_highram" : arg1;
          if (isValidDefaultGpuPref(normGpu)) {
            const saved = setComputePrefs(deps.sql, { default_gpu: normGpu }, nowMs);
            await renderComputePrefs(
              deps,
              true,
              nowMs,
              `✅ <b>Default hardware diubah ke:</b> ${escapeHtml(formatDefaultGpuLabel(saved.default_gpu))}`
            );
          } else {
            await deps.tg.sendReply(
              `⚠️ <b>Argumen /gpu tidak dikenal.</b>\nPilihan hardware: <code>auto</code>, <code>cpu</code>, <code>cpu_highram</code>, <code>t4</code>, <code>l4</code>, <code>a100</code>\nPilihan fallback: <code>smart_gpu</code>, <code>step_down_cpu</code>, <code>strict</code>\nContoh: <code>/gpu t4</code> atau <code>/gpu strict</code>`,
              undefined,
              { nowMs }
            );
          }
        }
      } else if (cmd === "/cu") {
        await renderCuDashboard(deps, true, nowMs);
      } else if (cmd === "/setcu") {
        const rawArg = (parts[1] ?? "").replace(",", ".");
        const parsed = rawArg ? Number(rawArg) : Number.NaN;
        if (!rawArg || !Number.isFinite(parsed) || parsed < 0 || parsed > 10_000) {
          await deps.tg.sendReply(
            `⚠️ <b>Format kalibrasi tidak valid.</b>\nGunakan <code>/setcu &lt;angka&gt;</code> (0–10000).\nContoh: <code>/setcu 95.5</code>`,
            undefined,
            { nowMs }
          );
        } else {
          const saved = setCuBaseline(deps.sql, parsed, nowMs);
          await renderCuDashboard(
            deps,
            true,
            nowMs,
            `✅ <b>Kalibrasi saldo disimpan:</b> <code>${saved.balance_cu.toFixed(2)} CU</code>`
          );
        }
      } else if (cmd === "/inbox") {
        await renderInboxList(deps, true, nowMs);
      } else if (cmd === "/stopall") {
        await renderStopAllConfirm(deps, true, nowMs);
      } else if (cmd === "/auth") {
        await renderAuthStatus(env, deps, true, nowMs);
      }
      return new Response("OK", { status: 200 });
    }

    if (update.callback_query) {
      const cq = update.callback_query;
      const rawData = cq.data ?? "";
      if (!rawData.startsWith("a:")) {
        await deps.tg.answerCallbackQuery(cq.id, "Tombol tidak dikenal.");
        return new Response("OK", { status: 200 });
      }
      const token = rawData.slice(2);

      // Peek first to handle one_time atomically for confirm tokens
      const peek = readTgAction(deps.sql, token, nowMs);
      if (!peek) {
        // Distinguish already-consumed one-time vs expired cleanly
        await deps.tg.answerCallbackQuery(
          cq.id,
          "Tombol kedaluwarsa / Sudah diproses. Ketik /menu untuk refresh."
        );
        return new Response("OK", { status: 200 });
      }

      const payload = JSON.parse(peek.payload_json) as Record<string, unknown>;

      if (peek.action_type === "quick_run_confirm") {
        // Atomic double-tap defense + runnable Wave 1 guard inside ONE transactionSync
        const outcome = deps.tx(() => {
          const consumed = consumeOneTimeAction(
            deps.sql,
            deps.tx,
            token,
            "quick_run_confirm",
            nowMs
          );
          if (!consumed) return { kind: "duplicate" as const };
          const p = JSON.parse(consumed.payload_json) as {
            file_id: string;
            name: string;
            recipe: string;
            gpu_profile: GpuProfile;
          };
          const def = getRecipe(p.recipe);
          if (!def || !def.runnable) {
            return { kind: "not_runnable" as const, recipe: p.recipe };
          }
          const sub = enqueueSubmission(
            deps.sql,
            deps.tx,
            {
              name: p.name,
              recipe: p.recipe,
              gpu_profile: p.gpu_profile,
              drive_input: p.file_id,
              params: p.recipe === "shamela_bulk_export" ? { source: "drive_dump" } : {},
              default_max_runtime_minutes: Number(env.DEFAULT_MAX_RUNTIME_MINUTES) || 90,
            },
            nowMs
          );
          return { kind: "ok" as const, result: sub };
        });

        if (outcome.kind === "duplicate") {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }
        if (outcome.kind === "not_runnable") {
          await deps.tg.answerCallbackQuery(
            cq.id,
            `Recipe ${outcome.recipe} belum aktif di Wave 1. Pilih recipe Wave 1.`,
            true
          );
          return new Response("OK", { status: 200 });
        }

        await deps.scheduleAlarm();
        await deps.tg.answerCallbackQuery(cq.id, "Job masuk antrian!");
        const j = outcome.result.jobs[0]!;
        await deps.tg.upsertMenuMessage(
          `✅ <b>Quick Run Dimulai!</b>\n• Job: <b>${escapeHtml(truncateLabel(j.name, 120))}</b> (<code>${j.id}</code>)\n• Status: <code>${j.status}</code>`,
          [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]],
          { forceNew: false, nowMs }
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "stop_all_confirm") {
        const stopRes = deps.tx(() => {
          const consumed = consumeOneTimeAction(
            deps.sql,
            deps.tx,
            token,
            "stop_all_confirm",
            nowMs
          );
          if (!consumed) return null;
          return stopAllJobsState(deps.sql, deps.tx, nowMs);
        });

        if (!stopRes) {
          await deps.tg.answerCallbackQuery(cq.id, "Sudah diproses.");
          return new Response("OK", { status: 200 });
        }

        await deps.scheduleAlarm();
        await deps.tg.answerCallbackQuery(cq.id, `Menghentikan ${stopRes.cancelled_count} job.`);
        await deps.tg.upsertMenuMessage(
          `🛑 <b>STOP ALL GPUs Dieksekusi</b>\n• Dibatalkan: <b>${stopRes.cancelled_count}</b> job\n• Tahap lanjutan ditahan: <b>${stopRes.blocked_downstream_count}</b>\n• Runtime aktif sedang dimatikan otomatis.`,
          [[makeNavBtn(deps.sql, "⬅️ Kembali ke Menu", "main", nowMs)]],
          { forceNew: false, nowMs }
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "menu_nav") {
        const view = String(payload.view ?? "main");
        await deps.tg.answerCallbackQuery(
          cq.id,
          view === "inbox" ? "⏳ Memuat Inbox..." : view === "cu" ? "⏳ Memuat Saldo CU..." : undefined
        );
        if (view === "active") await renderActiveJobs(deps, false, nowMs);
        else if (view === "inbox") await renderInboxList(deps, false, nowMs);
        else if (view === "history") await renderHistory(deps, false, nowMs);
        else if (view === "cu") await renderCuDashboard(deps, false, nowMs);
        else if (view === "gpu") await renderComputePrefs(deps, false, nowMs);
        else if (view === "auth") await renderAuthStatus(env, deps, false, nowMs);
        else if (view === "stopall") await renderStopAllConfirm(deps, false, nowMs);
        else await renderMainMenu(env, deps, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "compute_pref_set") {
        const patch: Partial<{ default_gpu: DefaultGpuPref; fallback_policy: FallbackPolicy }> = {};
        if (isValidDefaultGpuPref(payload.default_gpu)) {
          patch.default_gpu = payload.default_gpu;
        }
        if (isValidFallbackPolicy(payload.fallback_policy)) {
          patch.fallback_policy = payload.fallback_policy;
        }
        setComputePrefs(deps.sql, patch, nowMs);
        await deps.tg.answerCallbackQuery(cq.id, "Pengaturan GPU/Fallback disimpan.");
        await renderComputePrefs(deps, false, nowMs);
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "quick_run_preview") {
        await deps.tg.answerCallbackQuery(cq.id);
        await renderQuickRunPreview(
          deps,
          {
            file_id: String(payload.file_id),
            name: String(payload.name),
            recipe: String(payload.recipe),
            gpu_profile: isValidGpuProfile(String(payload.gpu_profile))
              ? (String(payload.gpu_profile) as GpuProfile)
              : "t4",
          },
          nowMs
        );
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "quick_run_config") {
        await deps.tg.answerCallbackQuery(cq.id);
        const updatedRecipe =
          typeof payload.set_recipe === "string" ? payload.set_recipe : String(payload.recipe);
        const updatedGpu: GpuProfile =
          typeof payload.set_gpu === "string" && isValidGpuProfile(payload.set_gpu)
            ? payload.set_gpu
            : typeof payload.set_recipe === "string"
              ? (getRecipe(updatedRecipe)?.default_gpu_profile ??
                (isValidGpuProfile(String(payload.gpu_profile))
                  ? (String(payload.gpu_profile) as GpuProfile)
                  : "t4"))
              : isValidGpuProfile(String(payload.gpu_profile))
                ? (String(payload.gpu_profile) as GpuProfile)
                : "t4";

        const nextPayload = {
          file_id: String(payload.file_id),
          name: String(payload.name),
          recipe: updatedRecipe,
          gpu_profile: updatedGpu,
        };

        if (payload.set_gpu || payload.set_recipe) {
          await renderQuickRunPreview(deps, nextPayload, nowMs);
        } else {
          await renderQuickRunConfig(deps, nextPayload, nowMs);
        }
        return new Response("OK", { status: 200 });
      }

      if (peek.action_type === "job_action") {
        const jobId = String(payload.job_id ?? "");
        const op = String(payload.op ?? "");
        const job = deps.sql
          .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, jobId)
          .toArray()[0];
        if (!job) {
          await deps.tg.answerCallbackQuery(cq.id, "Job tidak ditemukan.");
          return new Response("OK", { status: 200 });
        }

        if (op === "refresh") {
          await deps.tg.answerCallbackQuery(cq.id, "Diperbarui.");
          await deps.tg.upsertJobCard(job, nowMs);
        } else if (op === "cancel") {
          const c = cancelJobState(deps.sql, deps.tx, jobId, nowMs);
          await deps.scheduleAlarm();
          await deps.tg.answerCallbackQuery(
            cq.id,
            c.already_terminal ? "Job sudah selesai/dibatalkan." : "Pembatalan dikirim."
          );
          if (c.job) await deps.tg.upsertJobCard(c.job, nowMs);
        } else if (op === "resume") {
          const r = resumeJobState(deps.sql, deps.tx, jobId, nowMs);
          if (r.ok) {
            await deps.scheduleAlarm();
            await deps.tg.answerCallbackQuery(cq.id, "Melanjutkan dari checkpoint!");
            if (r.job) await deps.tg.upsertJobCard(r.job, nowMs);
          } else {
            await deps.tg.answerCallbackQuery(cq.id, r.error ?? "Gagal resume.", true);
          }
        } else if (op === "summary") {
          await deps.tg.answerCallbackQuery(cq.id, "⏳ Memuat ringkasan...");
          if (!job.summary_file_id || !deps.readSummaryText) {
            await deps.tg.sendReply(
              `📄 <b>Ringkasan (${escapeHtml(truncateLabel(job.name, 100))})</b>\n<i>File SUMMARY_FOR_GEMINI.md tidak tersedia.</i>`,
              undefined,
              { nowMs }
            );
          } else {
            try {
              const raw = await deps.readSummaryText(job.summary_file_id);
              // Budget escaped length <= 3500 chars cleanly without splitting HTML entities/tags
              const rawChars = Array.from(raw);
              let sliceLen = Math.min(rawChars.length, 3200);
              let escapedBody = escapeHtml(rawChars.slice(0, sliceLen).join(""));
              while (escapedBody.length > 3400 && sliceLen > 200) {
                sliceLen = Math.floor(sliceLen * 0.75);
                escapedBody = escapeHtml(rawChars.slice(0, sliceLen).join(""));
              }
              const truncated = sliceLen < rawChars.length;
              const footer = truncated
                ? `\n\n<i>… (dipotong — baca penuh di Drive${job.drive_output_url ? `: ${escapeHtml(job.drive_output_url)}` : ""})</i>`
                : "";
              await deps.tg.sendReply(
                `📄 <b>Ringkasan: ${escapeHtml(truncateLabel(job.name, 100))}</b>\n\n${escapedBody}${footer}`,
                undefined,
                { plainTextFallback: true, nowMs }
              );
            } catch (err) {
              await deps.tg.sendReply(
                `❌ <b>Gagal memuat ringkasan</b> (${escapeHtml(truncateLabel(job.name, 100))}): ${escapeHtml(String(err).slice(0, 200))}`,
                undefined,
                { nowMs }
              );
            }
          }
        } else if (op === "logs") {
          await deps.tg.answerCallbackQuery(cq.id, "⏳ Mengambil log...");
          let logText = "";
          if (job.status === "running" && deps.fetchLiveLogTail) {
            const tail = await deps.fetchLiveLogTail(job).catch(() => null);
            if (tail) logText = tail;
          }
          if (!logText) {
            const rows = deps.sql
              .exec<JobLogRow>(
                `SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT 20`,
                jobId
              )
              .toArray()
              .reverse();
            logText =
              rows.length > 0
                ? rows.map((l) => `[${l.level}] ${l.message}`).join("\n")
                : "(Belum ada log tercatat)";
          }
          const rawChars = Array.from(logText);
          let take = Math.min(rawChars.length, 3200);
          let escapedLog = escapeHtml(rawChars.slice(-take).join(""));
          while (escapedLog.length > 3400 && take > 200) {
            take = Math.floor(take * 0.75);
            escapedLog = escapeHtml(rawChars.slice(-take).join(""));
          }
          await deps.tg.sendReply(
            `📜 <b>Log: ${escapeHtml(truncateLabel(job.name, 100))}</b> (<code>${job.id}</code>)\n<pre>${escapedLog}</pre>`,
            undefined,
            { plainTextFallback: true, nowMs }
          );
        }
        return new Response("OK", { status: 200 });
      }
    }
  } catch {
    // Always return 200 OK post-auth so Telegram never enters retry storms
    return new Response("OK", { status: 200 });
  }

  return new Response("OK", { status: 200 });
}
