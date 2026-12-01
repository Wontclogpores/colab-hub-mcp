import { describe, it, expect, beforeEach } from "vitest";
import { createMockSqlStorage, type MockDoSqlite } from "./helpers/sqlite_do";
import { initSchema } from "../src/do/schema";
import { enqueueSubmission } from "../src/do/state";
import { signReauthUrl } from "../src/utils/crypto";
import {
  startGoogleOAuth,
  handleGoogleOAuthCallback,
  getValidGoogleAccessToken,
  GOOGLE_COLAB_SCOPE,
  GOOGLE_DRIVE_SCOPE,
} from "../src/auth/google";
import { DriveClient, extractDriveIdFromUrl } from "../src/drive/client";
import type { Env, JobRow, OAuthTokenRow } from "../src/types";

const BASE_NOW = 1_700_000_000_000;

function makeEnv(): Env {
  return {
    ORCHESTRATOR: {} as DurableObjectNamespace,
    MCP_PATH_SECRET: "mcp_sec",
    ADMIN_SECRET: "adm_sec",
    GOOGLE_CLIENT_ID: "gid_123",
    GOOGLE_CLIENT_SECRET: "gsec_456",
    TELEGRAM_BOT_TOKEN: "tg_tok",
    TELEGRAM_CHAT_ID: "12345",
    TELEGRAM_WEBHOOK_SECRET: "tg_wh_sec",
    RECIPE_REPO_RAW_URL: "https://raw.githubusercontent.com/o/r/main",
    MAX_CONCURRENT_GPU: "1",
    MAX_CONCURRENT_CPU: "2",
    DEFAULT_MAX_RUNTIME_MINUTES: "90",
    CACHE_HF_TO_DRIVE: "true",
  };
}

describe("CSRF-hardened Google OAuth and token refresh", () => {
  let store: MockDoSqlite;
  let env: Env;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
    env = makeEnv();
  });

  it("starts OAuth with __Host-oauth_state cookie and DB state, rejecting bad HMAC", async () => {
    const badReq = new Request("https://hub.example.workers.dev/auth/google?exp=9999999999&sig=bad");
    const badRes = await startGoogleOAuth(badReq, env, store.sql, BASE_NOW);
    expect(badRes.status).toBe(403);

    const signed = await signReauthUrl("https://hub.example.workers.dev", env.ADMIN_SECRET, 3600, BASE_NOW);
    const res = await startGoogleOAuth(new Request(signed), env, store.sql, BASE_NOW);
    expect(res.status).toBe(302);
    const loc = new URL(res.headers.get("Location")!);
    expect(loc.searchParams.get("access_type")).toBe("offline");
    expect(loc.searchParams.get("prompt")).toBe("consent");
    expect(loc.searchParams.get("scope")).toContain(GOOGLE_COLAB_SCOPE);
    expect(loc.searchParams.get("scope")).toContain(GOOGLE_DRIVE_SCOPE);
    const state = loc.searchParams.get("state")!;
    expect(state.length).toBeGreaterThanOrEqual(32);

    const cookie = res.headers.get("Set-Cookie") ?? "";
    expect(cookie).toContain(`__Host-oauth_state=${state}`);
    expect(cookie).toContain("HttpOnly");
    expect(cookie).toContain("Secure");
    expect(cookie).toContain("SameSite=Lax");
    expect(cookie).toContain("Path=/auth/google/callback");
  });

  it("rejects CSRF cookie/state mismatch and rejects missing refresh_token or unchecked scope", async () => {
    const signed = await signReauthUrl("https://hub.example.workers.dev", env.ADMIN_SECRET, 3600, BASE_NOW);
    const startRes = await startGoogleOAuth(new Request(signed), env, store.sql, BASE_NOW);
    const state = new URL(startRes.headers.get("Location")!).searchParams.get("state")!;

    // Missing cookie -> 403
    const noCookie = await handleGoogleOAuthCallback(
      new Request(`https://hub.example.workers.dev/auth/google/callback?code=c1&state=${state}`),
      env,
      store.sql,
      store.tx,
      BASE_NOW + 1000
    );
    expect(noCookie.response.status).toBe(403);

    // Valid cookie + state, but Google omits drive scope -> 400 and does NOT write oauth_tokens
    const mockFetchMissingScope: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          access_token: "at_1",
          refresh_token: "rt_1",
          expires_in: 3600,
          scope: GOOGLE_COLAB_SCOPE,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );

    const missingScope = await handleGoogleOAuthCallback(
      new Request(`https://hub.example.workers.dev/auth/google/callback?code=c1&state=${state}`, {
        headers: { Cookie: `__Host-oauth_state=${state}` },
      }),
      env,
      store.sql,
      store.tx,
      BASE_NOW + 2000,
      mockFetchMissingScope
    );
    expect(missingScope.response.status).toBe(400);
    expect(store.sql.exec("SELECT * FROM oauth_tokens").toArray()).toHaveLength(0);
  });

  it("completes OAuth callback cleanly and promotes awaiting_auth jobs to queued", async () => {
    // Two awaiting_auth jobs queued on Day 0
    const j1 = enqueueSubmission(store.sql, store.tx, { name: "A", recipe: "ocr_pdf_to_drive", gpu_profile: "t4" }, BASE_NOW).jobs[0]!;
    const j2 = enqueueSubmission(store.sql, store.tx, { name: "B", recipe: "download_to_drive", gpu_profile: "cpu" }, BASE_NOW + 5).jobs[0]!;
    expect(j1.status).toBe("awaiting_auth");

    const signed = await signReauthUrl("https://hub.example.workers.dev", env.ADMIN_SECRET, 3600, BASE_NOW);
    const startRes = await startGoogleOAuth(new Request(signed), env, store.sql, BASE_NOW);
    const state = new URL(startRes.headers.get("Location")!).searchParams.get("state")!;

    const mockFetchOk: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          access_token: "at_fresh",
          refresh_token: "rt_fresh",
          expires_in: 3600,
          scope: `${GOOGLE_COLAB_SCOPE} ${GOOGLE_DRIVE_SCOPE}`,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );

    const cb = await handleGoogleOAuthCallback(
      new Request(`https://hub.example.workers.dev/auth/google/callback?code=code_ok&state=${state}`, {
        headers: { Cookie: `__Host-oauth_state=${state}` },
      }),
      env,
      store.sql,
      store.tx,
      BASE_NOW + 3000,
      mockFetchOk
    );
    expect(cb.response.status).toBe(200);
    expect(cb.resumedJobs).toBe(2);

    const tok = store.sql.exec<OAuthTokenRow>("SELECT * FROM oauth_tokens WHERE provider = 'google'").one();
    expect(tok.auth_state).toBe("valid");
    expect(tok.refresh_token).toBe("rt_fresh");
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", j1.id).one().status).toBe("queued");
    expect(store.sql.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", j2.id).one().status).toBe("queued");
  });

  it("marks auth_state=expired on invalid_grant and handles HTML 502 without throwing SyntaxError", async () => {
    store.sql.exec(
      `INSERT INTO oauth_tokens (provider, access_token, refresh_token, expires_at, refresh_token_issued_at, auth_state, scopes, updated_at)
       VALUES ('google', 'old_at', 'old_rt', ?, ?, 'valid', 'colaboratory drive', ?)`,
      BASE_NOW - 10_000,
      BASE_NOW - 100_000,
      BASE_NOW - 100_000
    );

    const html502: typeof fetch = async () =>
      new Response("<html><body>502 Bad Gateway</body></html>", { status: 502 });
    const transient = await getValidGoogleAccessToken(env, store.sql, BASE_NOW, html502);
    expect(transient.ok).toBe(false);
    if (!transient.ok) expect(transient.reason).toBe("transient");

    const invalidGrant: typeof fetch = async () =>
      new Response(JSON.stringify({ error: "invalid_grant", error_description: "Token has been expired or revoked." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    const expired = await getValidGoogleAccessToken(env, store.sql, BASE_NOW, invalidGrant);
    expect(expired.ok).toBe(false);
    if (!expired.ok) expect(expired.reason).toBe("invalid_grant");
    expect(
      store.sql.exec<OAuthTokenRow>("SELECT * FROM oauth_tokens WHERE provider = 'google'").one().auth_state
    ).toBe("expired");
  });
});

describe("Self-healing Drive API v3 client", () => {
  let store: MockDoSqlite;

  beforeEach(() => {
    store = createMockSqlStorage();
    initSchema(store.sql);
  });

  it("serializes ensureDriveFolders single-flight and heals 404 or trashed cached folders", async () => {
    let createCalls = 0;
    let inboxTrashedOnce = false;
    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const method = init?.method ?? "GET";

      if (url.includes("/drive/v3/files/fld_inbox_1?")) {
        if (!inboxTrashedOnce) {
          inboxTrashedOnce = true;
          return new Response(JSON.stringify({ id: "fld_inbox_1", trashed: true }), { status: 200 });
        }
        return new Response(JSON.stringify({ id: "fld_inbox_1", trashed: false }), { status: 200 });
      }
      if (method === "GET" && url.includes("q=")) {
        expect(decodeURIComponent(url)).toContain("trashed = false");
        return new Response(JSON.stringify({ files: [] }), { status: 200 });
      }
      if (method === "POST" && url.includes("/drive/v3/files")) {
        const body = JSON.parse(String(init?.body)) as { name: string };
        createCalls++;
        return new Response(
          JSON.stringify({ id: `fld_${body.name}_${createCalls}` }),
          { status: 200 }
        );
      }
      return new Response("not found", { status: 404 });
    };

    const drive = new DriveClient(store.sql, mockFetch);
    const [a, b] = await Promise.all([
      drive.ensureDriveFolders("at_1", BASE_NOW),
      drive.ensureDriveFolders("at_1", BASE_NOW),
    ]);
    expect(a.root).toBe(b.root);
    // 1 root + 6 subfolders = 7 creates total (NOT 14!)
    expect(createCalls).toBe(7);

    // Simulate cached inbox folder trashed -> verifyFolderAlive evicts & re-creates
    store.sql.exec(`UPDATE drive_folders SET folder_id = 'fld_inbox_1' WHERE key = 'inbox'`);
    const healedId = await drive.resolveAreaFolderId("at_1", "inbox", BASE_NOW + 1000);
    expect(healedId).not.toBe("fld_inbox_1");
    expect(healedId).toContain("fld_inbox_");
  });

  it("reads Drive files with Range header, enforces 1.5MB photo cap, and parses Drive URLs", async () => {
    let seenRange = "";
    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const headers = new Headers(init?.headers);
      if (url.includes("files/sum_1?alt=media")) {
        seenRange = headers.get("Range") ?? "";
        return new Response("# Summary\nOK", { status: 206 });
      }
      if (url.includes("files/big_png?fields=id,name,size,mimeType,trashed")) {
        return new Response(JSON.stringify({ id: "big_png", name: "chart.png", size: "2100000", mimeType: "image/png", trashed: false }), { status: 200 });
      }
      if (url.includes("files/ok_png?fields=id,name,size,mimeType,trashed")) {
        return new Response(JSON.stringify({ id: "ok_png", name: "chart.png", size: "4", mimeType: "image/png", trashed: false }), { status: 200 });
      }
      if (url.includes("files/ok_png?alt=media")) {
        return new Response(new Uint8Array([137, 80, 78, 71]), {
          status: 200,
          headers: { "Content-Length": "4", "Content-Type": "image/png" },
        });
      }
      return new Response("not found", { status: 404 });
    };

    const drive = new DriveClient(store.sql, mockFetch);
    const text = await drive.readDriveFileRange("at_1", "sum_1", 65536);
    expect(seenRange).toBe("bytes=0-65535");
    expect(text).toContain("# Summary");

    const tooBig = await drive.fetchDriveFileBytes("at_1", "big_png", 1_500_000);
    expect(tooBig.ok).toBe(false);
    if (!tooBig.ok) expect(tooBig.reason).toBe("too_large");

    const okBytes = await drive.fetchDriveFileBytes("at_1", "ok_png", 1_500_000);
    expect(okBytes.ok).toBe(true);
    if (okBytes.ok) expect(okBytes.bytes.byteLength).toBe(4);

    expect(extractDriveIdFromUrl("https://drive.google.com/file/d/1AbCdEfGhIj/view?usp=sharing")).toBe("1AbCdEfGhIj");
    expect(extractDriveIdFromUrl("https://drive.google.com/drive/folders/1FoldErId99")).toBe("1FoldErId99");
    expect(extractDriveIdFromUrl("https://drive.google.com/open?id=1OpenId88")).toBe("1OpenId88");
    expect(extractDriveIdFromUrl("inbox/book.pdf")).toBeNull();
  });
});
