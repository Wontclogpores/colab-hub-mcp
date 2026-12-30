import type { Env, JobRow, SqlStorageLike } from "../types";
import { signReauthUrl } from "../utils/crypto";
import { getValidGoogleAccessToken } from "../auth/google";
import type { DriveClient } from "../drive/client";
import { escapeHtml, type TelegramClient } from "../telegram/client";
import { maybeSendDailyCuAlert } from "./cu_ledger";
import {
  DAY_6_MS,
  getAuthRow,
  getTgRateLimitedUntil,
  isDay6ReminderEnabled,
  tgBackoffMs,
} from "./scheduler";

export interface TelegramNotificationStepDeps {
  env: Env;
  sql: SqlStorageLike;
  drive: DriveClient;
  tg: TelegramClient;
  fetchImpl: typeof fetch;
  baseUrl: string;
}

/**
 * Executes periodic Telegram notification deliveries during an orchestrator alarm:
 * up to 2 job cards, 1 `preview_chart.png` photo, and the Day-6 OAuth proactive reminder.
 */
export async function runTelegramAndRemindersStep(
  deps: TelegramNotificationStepDeps,
  now: number
): Promise<void> {
  const { env, sql, drive, tg, fetchImpl, baseUrl } = deps;
  const rateUntil = getTgRateLimitedUntil(sql);
  if (now < rateUntil) return;

  // 1. Up to 2 pending Telegram job card notifications
  const pendingCards = sql
    .exec<JobRow>(
      `SELECT * FROM jobs
       WHERE tg_notify_pending = 1
         AND (next_tg_notify_at IS NULL OR next_tg_notify_at <= ?)
       ORDER BY created_at ASC LIMIT 2`,
      now
    )
    .toArray();

  for (const job of pendingCards) {
    const res = await tg.upsertJobCard(job, now);
    if (!res.ok) {
      const nextAtt = job.tg_notify_attempts + 1;
      if (nextAtt >= 5 || res.permanentBadRequest) {
        sql.exec(
          `UPDATE jobs SET tg_notify_pending = 0, tg_notify_attempts = ?, next_tg_notify_at = NULL WHERE id = ?`,
          nextAtt,
          job.id
        );
      } else {
        const delay = res.retryAfterSec ? res.retryAfterSec * 1000 : tgBackoffMs(nextAtt);
        sql.exec(
          `UPDATE jobs SET tg_notify_attempts = ?, next_tg_notify_at = ? WHERE id = ?`,
          nextAtt,
          now + delay,
          job.id
        );
      }
    }
  }

  // 2. Up to 1 pending preview_chart.png sendPhoto (<= 1.5 MB)
  const pendingPhoto = sql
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
    const tok = await getValidGoogleAccessToken(env, sql, now, fetchImpl);
    if (!tok.ok) {
      if (tok.reason === "transient") {
        sql.exec(
          `UPDATE jobs SET next_tg_photo_at = ? WHERE id = ?`,
          now + 30_000,
          pendingPhoto.id
        );
      }
    } else {
      const img = await drive.fetchDriveFileBytes(
        tok.accessToken,
        pendingPhoto.preview_chart_file_id,
        1_500_000
      );
      if (!img.ok) {
        if (img.reason === "too_large" || img.reason === "not_found") {
          sql.exec(
            `UPDATE jobs SET tg_photo_pending = 0, next_tg_photo_at = NULL WHERE id = ?`,
            pendingPhoto.id
          );
        } else {
          const nextAtt = pendingPhoto.tg_photo_attempts + 1;
          sql.exec(
            `UPDATE jobs SET tg_photo_pending = ?, tg_photo_attempts = ?, next_tg_photo_at = ? WHERE id = ?`,
            nextAtt >= 3 ? 0 : 1,
            nextAtt,
            nextAtt >= 3 ? null : now + tgBackoffMs(nextAtt),
            pendingPhoto.id
          );
        }
      } else {
        const caption = `📊 <b>Preview Grafik — ${escapeHtml(pendingPhoto.name.slice(0, 200))}</b>\n<code>${pendingPhoto.id}</code>`;
        const sent = await tg.sendPhotoFromBytes(img.bytes, img.name, caption, now);
        if (sent.ok || pendingPhoto.tg_photo_attempts + 1 >= 3 || sent.permanentBadRequest) {
          sql.exec(
            `UPDATE jobs SET tg_photo_pending = 0, next_tg_photo_at = NULL WHERE id = ?`,
            pendingPhoto.id
          );
        } else {
          const nextAtt = pendingPhoto.tg_photo_attempts + 1;
          sql.exec(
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
  const auth = getAuthRow(sql);
  const day6RetryRow = sql
    .exec<{ value: string }>(`SELECT value FROM tg_state WHERE key = 'day6_retry_after' LIMIT 1`)
    .toArray()[0];
  const day6RetryAfter = day6RetryRow ? Number(day6RetryRow.value) : 0;
  if (
    isDay6ReminderEnabled(env) &&
    auth &&
    auth.auth_state === "valid" &&
    auth.reauth_warned_at === null &&
    now - auth.refresh_token_issued_at >= DAY_6_MS &&
    now >= (Number.isFinite(day6RetryAfter) ? day6RetryAfter : 0)
  ) {
    const link = await signReauthUrl(baseUrl, env.ADMIN_SECRET, 3600, now);
    const sent = await tg.sendReply(
      `⏰ <b>Pengingat Re-Auth Google (Hari ke-6/7)</b>\nToken Google OAuth personal Anda akan kedaluwarsa dalam ~24 jam. Klik tombol di bawah untuk perpanjang 1-klik agar job berikutnya berjalan mulus:`,
      [[{ text: "🔗 Perpanjang OAuth Google (1-Klik)", url: link }]],
      { nowMs: now }
    );
    if (sent.ok) {
      sql.exec(`UPDATE oauth_tokens SET reauth_warned_at = ? WHERE provider = 'google'`, now);
      sql.exec(`DELETE FROM tg_state WHERE key = 'day6_retry_after'`);
    } else {
      const delayMs = sent.retryAfterSec ? sent.retryAfterSec * 1000 : 60_000;
      sql.exec(
        `INSERT OR REPLACE INTO tg_state (key, value, updated_at) VALUES ('day6_retry_after', ?, ?)`,
        String(now + Math.max(60_000, delayMs)),
        now
      );
    }
  }

  // 4. Optional informational daily CU alert (disabled by default when daily_cu_alert_threshold is null)
  try {
    await maybeSendDailyCuAlert(sql, tg, now);
  } catch {
    // non-blocking informational alert must never disrupt alarm ticks
  }
}
