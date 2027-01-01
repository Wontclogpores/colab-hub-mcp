import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { OrchestratorCore } from "../src/do/orchestrator";
import { getComputePrefs, setComputePrefs } from "../src/do/compute_prefs";
import {
  getCuUsageSummary,
  getDailyCuAlertThreshold,
  getDailyCuUsage,
  maybeSendDailyCuAlert,
  setDailyCuAlertThreshold,
} from "../src/do/cu_ledger";
import type { Env, RuntimeSessionRow } from "../src/types";

const BASE_NOW = Date.UTC(2026, 11, 13, 12, 0, 0); // 2026-12-13T12:00:00Z

const FOLDER_IDS = {
  root: "fld_root",
  inbox: "fld_inbox",
  outputs: "fld_outputs",
  cache: "fld_cache",
  corpora: "fld_corpora",
  models: "fld_models",
  custom_modules: "fld_custom",
} as const;

interface MockDriveEntry {
  id: string;
  name: string;
  mimeType: string;
  size?: string;
  modifiedTime: string;
  webViewLink?: string;
  parents: string[];
  trashed: boolean;
}

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_secret_xyz",
    ADMIN_SECRET: "admin_secret_abc",
    GOOGLE_CLIENT_ID: "gid",
    GOOGLE_CLIENT_SECRET: "gsec",
    TELEGRAM_BOT_TOKEN: "tg_bot_tok",
    TELEGRAM_CHAT_ID: "998877",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh_sec",
    HF_TOKEN: "hf_tok",
    SHAMELA_MCP_URL: "https://mcp.shamela.ws/mcp",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

function seedValidOAuth(store: MockDoSqlite, nowMs = BASE_NOW) {
  store.sql.exec(
    `INSERT OR REPLACE INTO oauth_tokens
     (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at)
     VALUES ('google', 'at_valid', 'rt_valid', ?, ?, 'valid', NULL, NULL, 'colaboratory drive', ?)`,
    nowMs + 3_600_000,
    nowMs,
    nowMs
  );
}

function seedDriveFolders(store: MockDoSqlite, nowMs = BASE_NOW) {
  for (const [key, id] of Object.entries(FOLDER_IDS)) {
    store.sql.exec(
      `INSERT OR REPLACE INTO drive_folders (key, folder_id, updated_at) VALUES (?, ?, ?)`,
      key,
      id,
      nowMs
    );
  }
}

describe("Drive Cache Manager (list_caches / prune_caches) & Optional CU Daily Alert", () => {
  let store: MockDoSqlite;
  let env: Env;
  let now: number;
  let driveEntries: Map<string, MockDriveEntry>;
  let fetchCalls: Array<{ url: string; method: string; body?: string }>;
  let tgMessages: string[];

  function makeCore(): OrchestratorCore {
    return new OrchestratorCore(
      env,
      store.sql,
      store.tx,
      {
        setAlarm: () => {},
        deleteAlarm: () => {},
      },
      "https://hub.example.workers.dev",
      async (input, init) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        const method = init?.method ?? "GET";
        const body = typeof init?.body === "string" ? init.body : undefined;
        fetchCalls.push({ url, method, body });

        // Telegram sendMessage mock
        if (url.includes("api.telegram.org/bot")) {
          if (body) {
            const parsed = JSON.parse(body) as { text?: string };
            if (parsed.text) tgMessages.push(parsed.text);
          }
          return new Response(JSON.stringify({ ok: true, result: { message_id: 501 } }), {
            status: 200,
          });
        }

        // Google Drive API v3 mock
        if (url.startsWith("https://www.googleapis.com/drive/v3/files")) {
          const u = new URL(url);
          const idMatch = u.pathname.match(/\/drive\/v3\/files\/([^/]+)$/);

          // PATCH /files/:id (trash)
          if (method === "PATCH" && idMatch?.[1]) {
            const fileId = decodeURIComponent(idMatch[1]);
            const entry = driveEntries.get(fileId);
            if (!entry) return new Response("Not Found", { status: 404 });
            const patch = body ? (JSON.parse(body) as { trashed?: boolean }) : {};
            if (patch.trashed === true) entry.trashed = true;
            return new Response(JSON.stringify({ id: entry.id, trashed: entry.trashed }), {
              status: 200,
            });
          }

          // GET /files/:id (metadata / folder alive check)
          if (method === "GET" && idMatch?.[1]) {
            const fileId = decodeURIComponent(idMatch[1]);
            if (Object.values(FOLDER_IDS).includes(fileId as (typeof FOLDER_IDS)[keyof typeof FOLDER_IDS])) {
              return new Response(
                JSON.stringify({
                  id: fileId,
                  name: fileId,
                  mimeType: "application/vnd.google-apps.folder",
                  parents: [FOLDER_IDS.root],
                  trashed: false,
                }),
                { status: 200 }
              );
            }
            const entry = driveEntries.get(fileId);
            if (!entry) return new Response("Not Found", { status: 404 });
            return new Response(JSON.stringify(entry), { status: 200 });
          }

          // GET /files?q=... (list children)
          if (method === "GET") {
            const q = u.searchParams.get("q") ?? "";
            const parentMatch = q.match(/'([^']+)' in parents/);
            const parentId = parentMatch?.[1] ?? "";
            const files = Array.from(driveEntries.values()).filter(
              (e) => !e.trashed && e.parents.includes(parentId)
            );
            return new Response(JSON.stringify({ files }), { status: 200 });
          }
        }

        return new Response("Unhandled mock URL: " + url, { status: 500 });
      },
      () => now
    );
  }

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
    now = BASE_NOW;
    fetchCalls = [];
    tgMessages = [];
    seedValidOAuth(store, now);
    seedDriveFolders(store, now);

    driveEntries = new Map<string, MockDriveEntry>([
      [
        "mod_whisper",
        {
          id: "mod_whisper",
          name: "faster-whisper-large-v3.tar.zst",
          mimeType: "application/zstd",
          size: String(1_572_864_000), // 1500 MB
          modifiedTime: "2026-12-10T08:00:00Z",
          webViewLink: "https://drive.google.com/file/d/mod_whisper/view",
          parents: [FOLDER_IDS.models],
          trashed: false,
        },
      ],
      [
        "mod_lora_adapter",
        {
          id: "mod_lora_adapter",
          name: "turats-qwen-lora-adapter",
          mimeType: "application/vnd.google-apps.folder",
          size: String(262_144_000), // 250 MB
          modifiedTime: "2026-12-11T10:30:00Z",
          webViewLink: "https://drive.google.com/drive/folders/mod_lora_adapter",
          parents: [FOLDER_IDS.models],
          trashed: false,
        },
      ],
      [
        "mod_qwen_index",
        {
          id: "mod_qwen_index",
          name: "bge-m3-index-cache.tar.zst",
          mimeType: "application/zstd",
          size: String(524_288_000), // 500 MB
          modifiedTime: "2026-12-12T15:00:00Z",
          webViewLink: "https://drive.google.com/file/d/mod_qwen_index/view",
          parents: [FOLDER_IDS.models],
          trashed: false,
        },
      ],
      [
        "corp_shamela",
        {
          id: "corp_shamela",
          name: "shamela_fiqh_index.tar.zst",
          mimeType: "application/zstd",
          size: String(1_073_741_824), // 1024 MB (1.0 GB)
          modifiedTime: "2026-12-09T09:00:00Z",
          webViewLink: "https://drive.google.com/file/d/corp_shamela/view",
          parents: [FOLDER_IDS.corpora],
          trashed: false,
        },
      ],
      [
        "inbox_secret",
        {
          id: "inbox_secret",
          name: "important_manuscript.pdf",
          mimeType: "application/pdf",
          size: String(50_000_000),
          modifiedTime: "2026-12-12T00:00:00Z",
          parents: [FOLDER_IDS.inbox],
          trashed: false,
        },
      ],
    ]);
  });

  it("list_caches lists models by default, supports corpora/all areas and substring pattern filter", async () => {
    const core = makeCore();

    // Default area = 'models'
    const resModels = await core.callMcpTool("list_caches", {});
    expect(resModels.isError).toBe(false);
    const dataModels = resModels.data as {
      area: string;
      count: number;
      total_mb: number;
      total_gb: number;
      items: Array<{ name: string; drive_id: string; size_mb: number; modified_time: string; kind: string }>;
    };
    expect(dataModels.area).toBe("models");
    expect(dataModels.count).toBe(3);
    expect(dataModels.total_mb).toBe(2250);
    expect(dataModels.total_gb).toBe(2.197);
    expect(dataModels.items.map((i) => i.drive_id)).toEqual([
      "mod_whisper",
      "mod_lora_adapter",
      "mod_qwen_index",
    ]);
    expect(dataModels.items[0]).toMatchObject({
      name: "faster-whisper-large-v3.tar.zst",
      drive_id: "mod_whisper",
      size_mb: 1500,
      modified_time: "2026-12-10T08:00:00Z",
      kind: "file",
    });
    expect(dataModels.items[1]?.kind).toBe("folder");

    // Area = 'all' with pattern = '.tar.zst'
    const resFiltered = await core.callMcpTool("list_caches", {
      area: "all",
      pattern: ".TAR.ZST",
    });
    expect(resFiltered.isError).toBe(false);
    const dataFiltered = resFiltered.data as {
      area: string;
      count: number;
      total_mb: number;
      items: Array<{ drive_id: string; area: string }>;
    };
    expect(dataFiltered.area).toBe("all");
    expect(dataFiltered.count).toBe(3);
    expect(dataFiltered.total_mb).toBe(3024);
    expect(dataFiltered.items.map((i) => i.drive_id)).toEqual([
      "mod_whisper",
      "mod_qwen_index",
      "corp_shamela",
    ]);

    // Area = 'corpora'
    const resCorpora = await core.callMcpTool("list_caches", { area: "corpora" });
    expect(resCorpora.isError).toBe(false);
    expect((resCorpora.data as { count: number; total_gb: number }).count).toBe(1);
    expect((resCorpora.data as { count: number; total_gb: number }).total_gb).toBe(1);

    // Invalid area
    const resBad = await core.callMcpTool("list_caches", { area: "inbox" });
    expect(resBad.isError).toBe(true);
  });

  it("list_caches(area='models') recursively indexes .tar.zst archives stored in Drive:/Colab-Hub/cache/ and subdirectories", async () => {
    const core = makeCore();
    // Clear models/ so only cache/ (and nested subdir) holds .tar.zst archives
    for (const [k, v] of driveEntries.entries()) {
      if (v.parents.includes(FOLDER_IDS.models)) {
        driveEntries.delete(k);
      }
    }
    driveEntries.set("cache_bge", {
      id: "cache_bge",
      name: "bge-m3.tar.zst",
      mimeType: "application/zstd",
      size: String(2_097_152_000), // 2000 MB
      modifiedTime: "2026-12-13T01:00:00Z",
      webViewLink: "https://drive.google.com/file/d/cache_bge/view",
      parents: [FOLDER_IDS.cache],
      trashed: false,
    });
    driveEntries.set("cache_hf_sub", {
      id: "cache_hf_sub",
      name: "hf",
      mimeType: "application/vnd.google-apps.folder",
      modifiedTime: "2026-12-13T01:00:00Z",
      parents: [FOLDER_IDS.cache],
      trashed: false,
    });
    driveEntries.set("cache_camel", {
      id: "cache_camel",
      name: "camelbert-ca.tar.zst",
      mimeType: "application/zstd",
      size: String(524_288_000), // 500 MB
      modifiedTime: "2026-12-13T02:00:00Z",
      webViewLink: "https://drive.google.com/file/d/cache_camel/view",
      parents: ["cache_hf_sub"],
      trashed: false,
    });

    const res = await core.callMcpTool("list_caches", { area: "models" });
    expect(res.isError).toBe(false);
    const data = res.data as {
      count: number;
      total_mb: number;
      items: Array<{ drive_id: string; name: string; source_folder: string; path: string }>;
    };
    expect(data.count).toBe(2);
    expect(data.total_mb).toBe(2500);
    expect(data.items.map((i) => i.drive_id)).toEqual(["cache_bge", "cache_camel"]);
    expect(data.items[1]).toMatchObject({
      name: "camelbert-ca.tar.zst",
      source_folder: "cache",
      path: "hf/camelbert-ca.tar.zst",
    });

    const filtered = await core.callMcpTool("list_caches", { area: "models", pattern: "camelbert" });
    expect(filtered.isError).toBe(false);
    expect((filtered.data as { count: number }).count).toBe(1);
  });

  it("prune_caches defaults to dry_run: true without trashing any file", async () => {
    const core = makeCore();

    const res = await core.callMcpTool("prune_caches", {
      targets: ["mod_whisper", "bge-m3-index-cache.tar.zst"],
    });
    expect(res.isError).toBe(false);
    const data = res.data as {
      dry_run: boolean;
      freed_mb: number;
      items: Array<{ drive_id: string; action: string; size_mb: number }>;
    };
    expect(data.dry_run).toBe(true);
    expect(data.freed_mb).toBe(2000);
    expect(data.items).toHaveLength(2);
    expect(data.items.every((i) => i.action === "would_trash")).toBe(true);

    // Zero PATCH or DELETE calls sent to Drive
    const mutations = fetchCalls.filter((c) => c.method === "PATCH" || c.method === "DELETE");
    expect(mutations).toHaveLength(0);
    expect(driveEntries.get("mod_whisper")?.trashed).toBe(false);
    expect(driveEntries.get("mod_qwen_index")?.trashed).toBe(false);
  });

  it("prune_caches rejects execution when dry_run: false and confirm_delete is false or omitted", async () => {
    const core = makeCore();

    const resOmitted = await core.callMcpTool("prune_caches", {
      targets: ["mod_whisper"],
      dry_run: false,
    });
    expect(resOmitted.isError).toBe(true);
    expect(String((resOmitted.data as { error: string }).error)).toContain("confirm_delete: true");

    const resFalse = await core.callMcpTool("prune_caches", {
      targets: ["mod_whisper"],
      dry_run: false,
      confirm_delete: false,
    });
    expect(resFalse.isError).toBe(true);
    expect(fetchCalls.filter((c) => c.method === "PATCH" || c.method === "DELETE")).toHaveLength(0);
    expect(driveEntries.get("mod_whisper")?.trashed).toBe(false);
  });

  it("prune_caches moves targets (by drive_id and exact filename) to Drive Trash when dry_run: false and confirm_delete: true", async () => {
    const core = makeCore();

    const res = await core.callMcpTool("prune_caches", {
      targets: ["mod_whisper", "turats-qwen-lora-adapter", "nonexistent_item"],
      dry_run: false,
      confirm_delete: true,
    });
    expect(res.isError).toBe(false);
    const data = res.data as {
      dry_run: boolean;
      freed_mb: number;
      items: Array<{ drive_id: string; action: string }>;
      not_found: string[];
    };
    expect(data.dry_run).toBe(false);
    expect(data.freed_mb).toBe(1750);
    expect(data.items.map((i) => i.drive_id)).toEqual(["mod_whisper", "mod_lora_adapter"]);
    expect(data.items.every((i) => i.action === "trashed")).toBe(true);
    expect(data.not_found).toEqual(["nonexistent_item"]);

    // Verified PATCH { trashed: true } only (never permanent DELETE)
    const patchCalls = fetchCalls.filter((c) => c.method === "PATCH");
    const deleteCalls = fetchCalls.filter((c) => c.method === "DELETE");
    expect(patchCalls).toHaveLength(2);
    expect(deleteCalls).toHaveLength(0);
    expect(patchCalls.every((c) => c.body === JSON.stringify({ trashed: true }))).toBe(true);
    expect(driveEntries.get("mod_whisper")?.trashed).toBe(true);
    expect(driveEntries.get("mod_lora_adapter")?.trashed).toBe(true);
    expect(driveEntries.get("mod_qwen_index")?.trashed).toBe(false);
  });

  it("prune_caches blocks path traversal and any target outside Colab-Hub/models/ (fail-closed)", async () => {
    const core = makeCore();

    // 1. Path traversal attempts
    for (const badTarget of ["../corpora/shamela_fiqh_index.tar.zst", "corpora/foo", "..\\inbox\\x", ".."]) {
      const res = await core.callMcpTool("prune_caches", {
        targets: [badTarget],
        dry_run: false,
        confirm_delete: true,
      });
      expect(res.isError).toBe(true);
      expect((res.data as { blocked: unknown[] }).blocked.length).toBe(1);
    }

    // 2. Attempting to trash the models or cache root folder itself
    const resSelf = await core.callMcpTool("prune_caches", {
      targets: [FOLDER_IDS.models],
      dry_run: false,
      confirm_delete: true,
    });
    expect(resSelf.isError).toBe(true);

    const resSelfCache = await core.callMcpTool("prune_caches", {
      targets: [FOLDER_IDS.cache],
      dry_run: false,
      confirm_delete: true,
    });
    expect(resSelfCache.isError).toBe(true);

    // 3. Attempting to trash a drive_id from corpora/ or inbox/ (even mixed with a valid models/ target)
    const resOutside = await core.callMcpTool("prune_caches", {
      targets: ["mod_whisper", "corp_shamela", "inbox_secret"],
      dry_run: false,
      confirm_delete: true,
    });
    expect(resOutside.isError).toBe(true);
    const outData = resOutside.data as {
      blocked: Array<{ target: string }>;
      freed_mb: number;
    };
    expect(outData.blocked.map((b) => b.target)).toEqual(["corp_shamela", "inbox_secret"]);
    expect(outData.freed_mb).toBe(0);

    // Fail-closed: not even the valid target was trashed when batch contains an unauthorized target
    expect(fetchCalls.filter((c) => c.method === "PATCH" || c.method === "DELETE")).toHaveLength(0);
    expect(driveEntries.get("mod_whisper")?.trashed).toBe(false);
    expect(driveEntries.get("corp_shamela")?.trashed).toBe(false);
    expect(driveEntries.get("inbox_secret")?.trashed).toBe(false);
  });

  it("prune_caches allows trashing cache archives directly inside Colab-Hub/cache/ by drive_id and filename", async () => {
    driveEntries.set("cache_qwen_emb", {
      id: "cache_qwen_emb",
      name: "qwen3-embedding-4b.tar.gz",
      mimeType: "application/gzip",
      size: String(524_288_000), // 500 MB
      modifiedTime: "2026-12-12T16:00:00Z",
      webViewLink: "https://drive.google.com/file/d/cache_qwen_emb/view",
      parents: [FOLDER_IDS.cache],
      trashed: false,
    });
    driveEntries.set("cache_camel", {
      id: "cache_camel",
      name: "camelbert-ca.tar.zst",
      mimeType: "application/zstd",
      size: String(262_144_000), // 250 MB
      modifiedTime: "2026-12-12T17:00:00Z",
      webViewLink: "https://drive.google.com/file/d/cache_camel/view",
      parents: [FOLDER_IDS.cache],
      trashed: false,
    });

    const core = makeCore();
    const res = await core.callMcpTool("prune_caches", {
      targets: ["cache_qwen_emb", "camelbert-ca.tar.zst", "mod_whisper"],
      dry_run: false,
      confirm_delete: true,
    });
    expect(res.isError).toBe(false);
    const data = res.data as {
      dry_run: boolean;
      models_folder_id: string;
      cache_folder_id: string;
      freed_mb: number;
      items: Array<{ drive_id: string; action: string }>;
    };
    expect(data.dry_run).toBe(false);
    expect(data.models_folder_id).toBe(FOLDER_IDS.models);
    expect(data.cache_folder_id).toBe(FOLDER_IDS.cache);
    expect(data.freed_mb).toBe(2250);
    expect(data.items.map((i) => i.drive_id)).toEqual(["cache_qwen_emb", "cache_camel", "mod_whisper"]);
    expect(driveEntries.get("cache_qwen_emb")?.trashed).toBe(true);
    expect(driveEntries.get("cache_camel")?.trashed).toBe(true);
    expect(driveEntries.get("mod_whisper")?.trashed).toBe(true);
  });

  it("cu_ledger daily_cu_alert_threshold is null (disabled) by default and sends 1 non-blocking Telegram info alert when enabled", async () => {
    // 1. Disabled by default
    expect(getComputePrefs(store.sql).daily_cu_alert_threshold).toBeNull();
    expect(getDailyCuAlertThreshold(store.sql)).toBeNull();

    // Seed an active locked L4 runtime session running for 2 hours today (~9.64 CU)
    const twoHoursAgo = now - 2 * 3_600_000;
    store.sql.exec(
      `INSERT INTO runtime_sessions
       (runtime_name, gpu_profile, retention_mode, locked, acquired_at, released_at, release_reason)
       VALUES ('runtimes/r-l4-active', 'l4', 'persistent', 1, ?, NULL, NULL)`,
      twoHoursAgo
    );

    expect(getDailyCuUsage(store.sql, now)).toBe(9.64);
    const summaryDefault = getCuUsageSummary(store.sql, now);
    expect(summaryDefault.used_today_cu).toBe(9.64);
    expect(summaryDefault.daily_cu_alert_threshold).toBeNull();

    const sentTexts: string[] = [];
    const mockTg = {
      sendReply: async (text: string) => {
        sentTexts.push(text);
        return { ok: true, messageId: 101 };
      },
    };

    // With threshold null -> disabled, 0 messages sent
    const rDisabled = await maybeSendDailyCuAlert(store.sql, mockTg, now);
    expect(rDisabled.sent).toBe(false);
    expect(rDisabled.reason).toBe("disabled");
    expect(sentTexts).toHaveLength(0);

    // 2. Enable threshold above current usage (15 CU) -> below_threshold
    setComputePrefs(store.sql, { daily_cu_alert_threshold: 15 }, now);
    expect(getDailyCuAlertThreshold(store.sql)).toBe(15);
    const rBelow = await maybeSendDailyCuAlert(store.sql, mockTg, now);
    expect(rBelow.sent).toBe(false);
    expect(rBelow.reason).toBe("below_threshold");
    expect(sentTexts).toHaveLength(0);

    // 3. Lower threshold to 5 CU -> sends exactly 1 informational Telegram alert
    setDailyCuAlertThreshold(store.sql, 5, now);
    const rSent = await maybeSendDailyCuAlert(store.sql, mockTg, now);
    expect(rSent.sent).toBe(true);
    expect(rSent.reason).toBe("sent");
    expect(rSent.used_today_cu).toBe(9.64);
    expect(rSent.threshold_cu).toBe(5);
    expect(sentTexts).toHaveLength(1);
    expect(sentTexts[0]).toContain("Info Pemakaian CU Harian");
    expect(sentTexts[0]).toContain("9.64 CU");
    expect(sentTexts[0]).toContain("5.00 CU");

    // 4. Non-blocking: active GPU runtime session is completely untouched!
    const rtRow = store.sql
      .exec<RuntimeSessionRow>(
        `SELECT * FROM runtime_sessions WHERE runtime_name = 'runtimes/r-l4-active'`
      )
      .one();
    expect(rtRow.locked).toBe(1);
    expect(rtRow.released_at).toBeNull();
    expect(rtRow.release_reason).toBeNull();

    // 5. Same UTC day -> deduped, no second alert
    const rDup = await maybeSendDailyCuAlert(store.sql, mockTg, now + 60_000);
    expect(rDup.sent).toBe(false);
    expect(rDup.reason).toBe("already_sent_today");
    expect(sentTexts).toHaveLength(1);

    // 6. Next UTC day (running runtime accumulates >= 5 CU on the new day) -> sends 1 alert for the new day
    const nextDay = BASE_NOW + 24 * 3_600_000; // 2026-12-14T12:00:00Z (12h on L4 = 57.84 CU)
    const rNextDay = await maybeSendDailyCuAlert(store.sql, mockTg, nextDay);
    expect(rNextDay.sent).toBe(true);
    expect(rNextDay.reason).toBe("sent");
    expect(rNextDay.utc_date).toBe("2026-12-14");
    expect(sentTexts).toHaveLength(2);

    // 7. Alarm tick integration: triggers alert via OrchestratorCore without touching runtime
    setDailyCuAlertThreshold(store.sql, 5, nextDay + 24 * 3_600_000);
    now = nextDay + 24 * 3_600_000; // 2026-12-15T12:00:00Z
    const core = makeCore();
    await core.runAlarmTick();
    expect(tgMessages.some((m) => m.includes("Info Pemakaian CU Harian"))).toBe(true);
    const rtAfterAlarm = store.sql
      .exec<RuntimeSessionRow>(
        `SELECT * FROM runtime_sessions WHERE runtime_name = 'runtimes/r-l4-active'`
      )
      .one();
    expect(rtAfterAlarm.locked).toBe(1);
    expect(rtAfterAlarm.released_at).toBeNull();
    expect(rtAfterAlarm.release_reason).toBeNull();
  });
});
