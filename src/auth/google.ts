import type { Env, OAuthTokenRow, SqlStorageLike, TxRunner } from "../types";
import {
  randomHex,
  timingSafeEqualStr,
  verifyReauthSignature,
} from "../utils/crypto";
import { DAY_6_MS, getAuthRow, isDay6ReminderEnabled } from "../do/scheduler";
import { consumeOneTimeAction, createTgAction } from "../do/state";

export const GOOGLE_COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory";
export const GOOGLE_DRIVE_SCOPE = "https://www.googleapis.com/auth/drive";

const GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth";
const GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token";
const OAUTH_STATE_COOKIE = "__Host-oauth_state";
const OAUTH_STATE_TTL_MS = 10 * 60_000;

function parseCookies(cookieHeader: string | null): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const idx = part.indexOf("=");
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (key) out[key] = val;
  }
  return out;
}

function escapeHtmlBasic(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function htmlPage(title: string, body: string, status = 200): Response {
  const safeTitle = escapeHtmlBasic(title);
  const html = `<!doctype html>
<html lang="id">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${safeTitle}</title></head>
<body style="font-family:system-ui,sans-serif;max-width:560px;margin:48px auto;padding:0 16px;line-height:1.5">
<h2>${safeTitle}</h2>
<p>${body}</p>
</body>
</html>`;
  return new Response(html, {
    status,
    headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" },
  });
}

async function safeParseJson(res: Response): Promise<Record<string, unknown> | null> {
  const text = await res.text();
  if (!text) return null;
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

export async function startGoogleOAuth(
  req: Request,
  env: Env,
  sql: SqlStorageLike,
  nowMs = Date.now()
): Promise<Response> {
  const url = new URL(req.url);
  const exp = url.searchParams.get("exp");
  const sig = url.searchParams.get("sig");
  const valid = await verifyReauthSignature(exp, sig, env.ADMIN_SECRET, nowMs);
  if (!valid) {
    return htmlPage(
      "Link OAuth Tidak Valid / Kedaluwarsa",
      "Link re-auth ini sudah kedaluwarsa atau tidak valid. Minta link baru dari Telegram (/auth) atau endpoint admin.",
      403
    );
  }

  const state = randomHex(32);
  createTgAction(sql, {
    token: state,
    action_type: "oauth_state",
    payload: { created_at: nowMs },
    one_time: true,
    ttl_ms: OAUTH_STATE_TTL_MS,
    nowMs,
  });

  const redirectUri = `${url.origin}/auth/google/callback`;
  const authUrl = new URL(GOOGLE_AUTH_URL);
  authUrl.searchParams.set("client_id", env.GOOGLE_CLIENT_ID);
  authUrl.searchParams.set("redirect_uri", redirectUri);
  authUrl.searchParams.set("response_type", "code");
  authUrl.searchParams.set("scope", `${GOOGLE_COLAB_SCOPE} ${GOOGLE_DRIVE_SCOPE}`);
  authUrl.searchParams.set("access_type", "offline");
  authUrl.searchParams.set("prompt", "consent");
  authUrl.searchParams.set("include_granted_scopes", "true");
  authUrl.searchParams.set("state", state);

  // RFC 6265bis: __Host- cookies MUST use Path=/ or browsers silently drop them
  const cookie = `${OAUTH_STATE_COOKIE}=${state}; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=600`;
  return new Response(null, {
    status: 302,
    headers: {
      Location: authUrl.toString(),
      "Set-Cookie": cookie,
      "Cache-Control": "no-store",
    },
  });
}

export async function handleGoogleOAuthCallback(
  req: Request,
  env: Env,
  sql: SqlStorageLike,
  tx: TxRunner,
  nowMs = Date.now(),
  fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
): Promise<{ response: Response; resumedJobs: number }> {
  const url = new URL(req.url);
  const clearCookie = `${OAUTH_STATE_COOKIE}=; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=0`;

  const oauthError = url.searchParams.get("error");
  if (oauthError) {
    const resp = htmlPage(
      "Otorisasi Google Dibatalkan",
      `Google mengembalikan error: <code>${escapeHtmlBasic(oauthError)}</code>. Silakan coba lagi dari Telegram (/auth).`,
      400
    );
    resp.headers.set("Set-Cookie", clearCookie);
    return { response: resp, resumedJobs: 0 };
  }

  const code = url.searchParams.get("code");
  const state = url.searchParams.get("state");
  const cookies = parseCookies(req.headers.get("Cookie"));
  const cookieState = cookies[OAUTH_STATE_COOKIE] ?? "";

  if (!code || !state || !cookieState) {
    return {
      response: htmlPage("CSRF Check Gagal", "Parameter state atau cookie OAuth tidak ditemukan.", 403),
      resumedJobs: 0,
    };
  }

  const stateMatches = await timingSafeEqualStr(state, cookieState);
  if (!stateMatches) {
    return {
      response: htmlPage("CSRF Check Gagal", "State OAuth tidak cocok dengan cookie sesi.", 403),
      resumedJobs: 0,
    };
  }

  const consumed = consumeOneTimeAction(sql, tx, state, "oauth_state", nowMs);
  if (!consumed) {
    return {
      response: htmlPage("Sesi OAuth Kedaluwarsa", "State OAuth sudah digunakan atau melewati batas 10 menit. Ulangi dari Telegram (/auth).", 403),
      resumedJobs: 0,
    };
  }

  const redirectUri = `${url.origin}/auth/google/callback`;
  const form = new URLSearchParams({
    code,
    client_id: env.GOOGLE_CLIENT_ID,
    client_secret: env.GOOGLE_CLIENT_SECRET,
    redirect_uri: redirectUri,
    grant_type: "authorization_code",
  });

  let tokenRes: Response;
  try {
    tokenRes = await fetchImpl(GOOGLE_TOKEN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: form.toString(),
    });
  } catch (err) {
    const resp = htmlPage(
      "Gagal Menghubungi Google OAuth",
      `Terjadi kesalahan jaringan sementara: <code>${escapeHtmlBasic(String(err).slice(0, 200))}</code>. Silakan ulangi dari Telegram (/auth).`,
      502
    );
    resp.headers.set("Set-Cookie", clearCookie);
    return { response: resp, resumedJobs: 0 };
  }
  const tokenJson = await safeParseJson(tokenRes);
  if (!tokenRes.ok || !tokenJson) {
    const resp = htmlPage(
      "Gagal Menukar Token Google",
      `Status HTTP ${tokenRes.status}. Silakan ulangi proses OAuth dari Telegram (/auth).`,
      502
    );
    resp.headers.set("Set-Cookie", clearCookie);
    return { response: resp, resumedJobs: 0 };
  }

  const accessToken = typeof tokenJson.access_token === "string" ? tokenJson.access_token : "";
  const refreshToken = typeof tokenJson.refresh_token === "string" ? tokenJson.refresh_token : "";
  const expiresIn = typeof tokenJson.expires_in === "number" ? tokenJson.expires_in : 3600;
  const grantedScope = typeof tokenJson.scope === "string" ? tokenJson.scope : "";
  const scopeSet = new Set(grantedScope.split(/\s+/).filter(Boolean));

  if (!accessToken || !refreshToken) {
    const resp = htmlPage(
      "Refresh Token Tidak Diterima",
      "Google tidak mengembalikan refresh_token. Cabut akses lama di Google Account Security lalu ulangi OAuth dari Telegram (/auth).",
      400
    );
    resp.headers.set("Set-Cookie", clearCookie);
    return { response: resp, resumedJobs: 0 };
  }

  if (!scopeSet.has(GOOGLE_COLAB_SCOPE) || !scopeSet.has(GOOGLE_DRIVE_SCOPE)) {
    const resp = htmlPage(
      "Izin Google Belum Lengkap",
      "Pastikan Anda mencentang KEDUA izin (Google Colab DAN Google Drive) pada layar persetujuan Google, lalu ulangi dari Telegram (/auth).",
      400
    );
    resp.headers.set("Set-Cookie", clearCookie);
    return { response: resp, resumedJobs: 0 };
  }

  const resumedJobs = tx(() => {
    sql.exec(
      `INSERT OR REPLACE INTO oauth_tokens (
        provider, access_token, refresh_token, expires_at, refresh_token_issued_at,
        auth_state, reauth_warned_at, reauth_alerted_at, scopes, updated_at
      ) VALUES ('google', ?, ?, ?, ?, 'valid', NULL, NULL, ?, ?)`,
      accessToken,
      refreshToken,
      nowMs + Math.max(60, expiresIn - 120) * 1000,
      nowMs,
      grantedScope,
      nowMs
    );

    const promoted = sql.exec(
      `UPDATE jobs
       SET status = 'queued',
           progress_msg = 'OAuth diperbarui — melanjutkan antrian',
           tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE tg_notify_pending END
       WHERE status = 'awaiting_auth'`
    );
    return promoted.rowsWritten;
  });

  const resp = htmlPage(
    "Google OAuth Berhasil Terhubung!",
    `Colab-Hub siap digunakan. ${resumedJobs > 0 ? `${resumedJobs} job tertunda otomatis dilanjutkan.` : "Anda bisa menutup halaman ini dan kembali ke Telegram/Gemini."}`,
    200
  );
  resp.headers.set("Set-Cookie", clearCookie);
  return { response: resp, resumedJobs };
}

export type TokenResult =
  | { ok: true; accessToken: string; day6WarningDue: boolean }
  | { ok: false; reason: "not_connected" | "invalid_grant" | "transient"; message: string };

export async function getValidGoogleAccessToken(
  env: Env,
  sql: SqlStorageLike,
  nowMs = Date.now(),
  fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
): Promise<TokenResult> {
  const row: OAuthTokenRow | null = getAuthRow(sql);
  if (!row) {
    return {
      ok: false,
      reason: "not_connected",
      message: "Google OAuth belum terhubung. Gunakan /auth di Telegram untuk menghubungkan akun.",
    };
  }
  if (row.auth_state === "expired") {
    return {
      ok: false,
      reason: "invalid_grant",
      message: "Refresh token Google sudah kedaluwarsa (siklus 7 hari). Klik link re-auth di Telegram.",
    };
  }

  const day6WarningDue =
    isDay6ReminderEnabled(env) &&
    row.reauth_warned_at === null &&
    nowMs - row.refresh_token_issued_at >= DAY_6_MS;

  // Return cached access_token if still valid for at least 2 minutes
  if (row.expires_at > nowMs + 120_000 && row.access_token) {
    return { ok: true, accessToken: row.access_token, day6WarningDue };
  }

  const form = new URLSearchParams({
    client_id: env.GOOGLE_CLIENT_ID,
    client_secret: env.GOOGLE_CLIENT_SECRET,
    refresh_token: row.refresh_token,
    grant_type: "refresh_token",
  });

  let res: Response;
  try {
    res = await fetchImpl(GOOGLE_TOKEN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: form.toString(),
    });
  } catch (err) {
    return {
      ok: false,
      reason: "transient",
      message: `Gagal menghubungi Google OAuth: ${String(err)}`,
    };
  }

  const json = await safeParseJson(res);
  if (!res.ok) {
    const errCode = typeof json?.error === "string" ? json.error : "";
    if (errCode === "invalid_grant" || res.status === 401) {
      sql.exec(
        `UPDATE oauth_tokens SET auth_state = 'expired', updated_at = ? WHERE provider = 'google'`,
        nowMs
      );
      return {
        ok: false,
        reason: "invalid_grant",
        message: "Google refresh_token ditolak (invalid_grant). Perlu re-auth 1-klik di Telegram.",
      };
    }
    return {
      ok: false,
      reason: "transient",
      message: `Google token refresh HTTP ${res.status}`,
    };
  }

  const newAccess = typeof json?.access_token === "string" ? json.access_token : "";
  const expiresIn = typeof json?.expires_in === "number" ? json.expires_in : 3600;
  if (!newAccess) {
    return {
      ok: false,
      reason: "transient",
      message: "Google token refresh tidak mengembalikan access_token",
    };
  }

  sql.exec(
    `UPDATE oauth_tokens SET access_token = ?, expires_at = ?, updated_at = ? WHERE provider = 'google'`,
    newAccess,
    nowMs + Math.max(60, expiresIn - 120) * 1000,
    nowMs
  );

  return { ok: true, accessToken: newAccess, day6WarningDue };
}
