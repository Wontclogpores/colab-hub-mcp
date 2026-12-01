# Colab-Hub Wave 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify Wave 1 of **Colab-Hub** — a \$0/month Cloudflare Workers + SQLite Durable Object async MCP orchestrator connecting Gemini Chat, Google Colab Pro, Google Drive 5 TB (`Drive:/Colab-Hub/`), and an Interactive Telegram Control Center, paired with a detached Python Colab runner and 6 foundational recipes.

**Architecture:** A lightweight TypeScript Cloudflare Worker (<1 MB, <10 ms active CPU/invocation) routes Streamable HTTP MCP (8 tools), Telegram webhooks, CSRF-hardened Google OAuth, and Colab callbacks into a single SQLite Durable Object (`JobOrchestratorDO`, named `"owner"`). All long-running operations (Colab provisioning, `delete_runtime`, Telegram card/photo delivery, watchdogs, Day-6 OAuth reminders) run asynchronously via a deterministic `recomputeNextAlarm()` scheduler capped at 1 provision per tick, while Colab executes detached `runner/colab_runner.py` + `recipes/*.py` directly against Google Drive API v3.

**Tech Stack:** TypeScript, Cloudflare Workers (Free Plan, `wrangler.jsonc`, `new_sqlite_classes`), SQLite Durable Objects, Web Crypto API, Vitest + Node 26 `node:sqlite` (SQLite DO test harness), Python 3.11+ (`runner/colab_runner.py`, `recipes/*.py`, `uv`, `unittest`).

**Spec:** [2026-12-01-cloudflare-colab-mcp-design.md](file:///c:/AI%20Projects/6/docs/superpowers/specs/2026-12-01-cloudflare-colab-mcp-design.md)

## Global Constraints
- Cloudflare Workers Free Plan ceilings: **10 ms active CPU/invocation**, **50 subrequests/invocation**, **128 MB RAM**, **1 GB DO SQLite**, **\$0/month** (no D1).
- Single DO instance `env.ORCHESTRATOR.getByName("owner")` with `new_sqlite_classes: ["JobOrchestratorDO"]` and `observability: { enabled: true, traces: { enabled: true } }`.
- Zero plaintext secret leaks: `refresh_token`, `HF_TOKEN`, `SHAMELA_MCP_TOKEN`, `TELEGRAM_BOT_TOKEN`, `GITHUB_TOKEN`, `ADMIN_SECRET`, `TELEGRAM_WEBHOOK_SECRET`, and plaintext `job_secret` must never appear in SQLite `params_json`, Gemini Chat responses, browser URLs, or `custom_script` env.
- All secret comparisons use constant-time Web Crypto (`timingSafeEqual` over equal-length SHA-256/HMAC digests); all tokens use `crypto.getRandomValues()` or `crypto.randomUUID()` (never `Math.random()`).
- Hard caps: `custom_code <= 64 KB`, `params_json <= 80 KB`, `stages.length <= 5`, `max_runtime_minutes` clamped `5..360` (default `90`), `SUMMARY_FOR_GEMINI.md <= 64 KB`, `preview_chart.png <= 1.5 MB` (1,500,000 bytes), Telegram text `<= 4000` chars, reply `<= 3500` chars, `sendPhoto` caption `<= 900` chars, `answerCallbackQuery <= 180` chars, inline button label `<= 48` chars, `callback_data = "a:<10-char>"` (12 bytes).
- Official Shamela MCP polite mode: `concurrency = 1`, `delay = 1.0–1.5s`, default `max_pages = 300`, 3-second fail-fast probe on `401`/`403`/Cloudflare block (never bypass CAPTCHAs or anti-bot walls).

## Review Focus
1. **Arabic/RTL & HTML-special filenames** (`<`, `>`, `&`, quotes, long Arabic titles) in Telegram job cards and Inbox Quick Run buttons → HTML-escaped cleanly and truncated to ≤ 48-char button labels without triggering Telegram `400 can't parse entities` (pinned in Task 5).
2. **Non-JSON / HTML 502 error bodies from Colab, Drive, or Telegram** → parsed defensively without unhandled `SyntaxError`, returning structured retryable errors (pinned in Task 3 & Task 4).
3. **Cold-start Day-0 before Google OAuth is linked** (empty `oauth_tokens` table) → `/menu`, `list_gpu_profiles`, `submit_colab_job`, and `alarm()` degrade gracefully to `awaiting_auth` / static profile fallback / clear Indonesian re-auth prompt without crashing (pinned in Task 2 & Task 6).
4. **Concurrent duplicate cancels & double-taps** (e.g., Gemini `control_job("cancel")` racing Telegram `[🛑 Stop Job]`, or double-tapping `[✅ Konfirmasi Jalankan]`) → idempotent state transitions and single-job atomic enqueue inside `transactionSync()` (pinned in Task 2 & Task 5).
5. **Oversized or missing output artifacts** (`preview_chart.png > 1.5 MB`, missing `SUMMARY_FOR_GEMINI.md` on failed job, `custom_code > 64 KB`) → cleanly rejected/capped/fallback without OOMing Worker or crashing Telegram `sendPhoto` (pinned in Task 6 & Task 7).

---

## File Structure

```text
c:\AI Projects\6\
├── package.json                  # Worker deps, Vitest, typecheck & dry-run scripts
├── tsconfig.json                 # Strict TS config for Cloudflare Workers
├── wrangler.jsonc                # Worker config, DO binding, new_sqlite_classes, observability, vars
├── .gitignore                    # node_modules, .wrangler, __pycache__, .dev.vars
├── README.md                     # Step-by-step setup, OAuth, Telegram webhook, Gemini Chat guide
├── src/
│   ├── index.ts                  # Worker fetch entrypoint (routes MCP, TG, OAuth, Admin, Colab hooks)
│   ├── types.ts                  # Env bindings, SqlStorageLike interface, domain types
│   ├── utils/
│   │   └── crypto.ts             # Constant-time compare, SHA-256, random base62/hex, HMAC URL sign/verify
│   ├── recipes/
│   │   └── registry.ts           # 4-Zone 13-recipe metadata (W1/W2), schemas, Inbox extension inference
│   ├── do/
│   │   ├── schema.ts             # 8 SQLite tables, 7 indexes, initSchema(), opportunistic pruning
│   │   ├── scheduler.ts          # recomputeNextAlarm(), pool occupancy, eligible query, backoff math
│   │   ├── state.ts              # Pure atomic SQLite mutations (enqueue, cancel, cascade, resume, webhook, tg_actions)
│   │   └── orchestrator.ts       # JobOrchestratorDO (DurableObject subclass, Steps 1-5 alarm engine, RPC)
│   ├── auth/
│   │   └── google.ts             # CSRF-hardened /auth/google + /callback, token refresh, /admin/auth-link
│   ├── drive/
│   │   └── client.ts             # Single-flight ensureDriveFolders (404/trashed heal), list, Range read, PNG fetch
│   ├── colab/
│   │   ├── client.ts             # Official Colab MCP JSON-RPC client, 1h specs cache + alias map, 404 delete
│   │   └── bootstrap.ts          # Base64 job_config bootstrap, in-memory _gh_tok download + del
│   ├── telegram/
│   │   ├── client.ts             # HTML escape, length caps, upsertJobCard, upsertMenuMessage, sendPhoto, setup
│   │   └── webhook.ts            # Interactive /menu, Inbox Quick Run, Ganti GPU/Recipe, Stop All, Live Log, Summary
│   └── mcp/
│       └── handler.ts            # Streamable HTTP JSON-RPC 2.0 router for all 8 anti-timeout tools
├── runner/
│   ├── colab_runner.py           # Detached runner: unlink config, 2s+180s daemon HB, 401 vs 503 rescue, checkpoints
│   ├── drive_io.py               # Drive API v3 resumable I/O, input resolution, atomic .tar.zst (appProperties.sha256)
│   └── uv_env.py                 # Isolated uv venv builder (--system-site-packages vs strict pinned constraints)
├── recipes/
│   ├── bootstrap_hub.py          # W1: Day-0 Colab-Hub directory + core cache + optional OpenITI initializer
│   ├── shamela_bulk_export.py    # W1: Polite official Shamela MCP (3s probe, c=1, 1.2s, 300p) + openiti/drive_dump
│   ├── download_to_drive.py      # W1: yt-dlp + aria2c + manifest.json
│   ├── ocr_pdf_to_drive.py       # W1: Surya/Marker + Kraken manuscripts + optional Tashkeel + report.pdf
│   ├── audio_lecture_pipeline.py # W1: Faster-Whisper + optional Demucs/Pyannote(HF_TOKEN) + SRT/Anki
│   ├── custom_script.py          # W1: Escape hatch (no job_secret in env) + auto /tmp/job_output upload
│   └── constraints/
│       ├── common.txt            # Pinned base runner deps
│       ├── ocr.txt               # Pinned Surya/Marker/Kraken constraints
│       └── audio.txt             # Pinned Faster-Whisper/Demucs/Pyannote constraints
└── tests/
    ├── helpers/
    │   └── sqlite_do.ts          # Node 26 node:sqlite adapter implementing Cloudflare SqlStorage + Storage mock
    ├── crypto_registry.test.ts   # Task 1 tests
    ├── do_state_scheduler.test.ts# Task 2 tests
    ├── auth_drive.test.ts        # Task 3 tests
    ├── colab_bootstrap.test.ts   # Task 4 tests
    ├── telegram.test.ts          # Task 5 tests
    ├── orchestrator_mcp.test.ts  # Task 6 end-to-end Worker + DO + MCP tests
    └── python/
        ├── test_colab_runner.py  # Task 7 tests
        └── test_recipes.py       # Task 8 tests
```

---

### Task 1: Project Scaffold, Wrangler Config, Crypto Utilities & 4-Zone Recipe Registry

**Files:**
- Create: `package.json`, `tsconfig.json`, `wrangler.jsonc`, `.gitignore`
- Create: `src/types.ts`, `src/utils/crypto.ts`, `src/recipes/registry.ts`
- Test: `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: None (foundation task).
- Produces:
  - `Env`, `SqlStorageLike`, `JobRow`, `JobStatus`, `CleanupState`, `GpuProfile`, `PoolType`, `OAuthTokenRow` in `src/types.ts`
  - `timingSafeEqualStr(a: string, b: string): Promise<boolean>`, `sha256Hex(input: string): Promise<string>`, `randomHex(bytes: number): string`, `randomBase62(length: number): string`, `signReauthUrl(baseUrl: string, adminSecret: string, ttlSec?: number, nowMs?: number): Promise<string>`, `verifyReauthSignature(exp: string, sig: string, adminSecret: string, nowMs?: number): Promise<boolean>` in `src/utils/crypto.ts`
  - `RECIPES`, `getRecipe(name: string)`, `listCapabilities(zone?: string, recipe?: string)`, `inferRecipeFromFilename(name: string, mimeType: string)` in `src/recipes/registry.ts`

- [ ] **Step 1: Initialize git repo & scaffold `package.json`, `tsconfig.json`, `wrangler.jsonc`, `.gitignore`**

Run `git init` and create:
- `package.json`: `"type": "module"`, scripts `"test": "vitest run"`, `"typecheck": "tsc --noEmit"`, `"dry-run": "wrangler deploy --dry-run"`, devDependencies `wrangler`, `typescript`, `vitest`, `@cloudflare/workers-types`.
- `wrangler.jsonc`: `name: "colab-hub-mcp"`, `main: "src/index.ts"`, `compatibility_date: "2025-11-01"`, `observability: { enabled: true, traces: { enabled: true } }`, `durable_objects.bindings: [{ name: "ORCHESTRATOR", class_name: "JobOrchestratorDO" }]`, `migrations: [{ tag: "v1", new_sqlite_classes: ["JobOrchestratorDO"] }]`, `vars`: `RECIPE_REPO_RAW_URL`, `MAX_CONCURRENT_GPU: "1"`, `MAX_CONCURRENT_CPU: "2"`, `DEFAULT_MAX_RUNTIME_MINUTES: "90"`, `CACHE_HF_TO_DRIVE: "true"`.
- Install deps: `npm install`.

- [ ] **Step 2: Write the failing test in `tests/crypto_registry.test.ts`**

```ts
import { describe, it, expect } from "vitest";
import {
  timingSafeEqualStr,
  sha256Hex,
  randomBase62,
  signReauthUrl,
  verifyReauthSignature,
} from "../src/utils/crypto";
import {
  listCapabilities,
  getRecipe,
  inferRecipeFromFilename,
} from "../src/recipes/registry";

describe("crypto utilities", () => {
  it("compares equal and different-length strings in constant time without throwing", async () => {
    expect(await timingSafeEqualStr("secret-123", "secret-123")).toBe(true);
    expect(await timingSafeEqualStr("secret-123", "short")).toBe(false);
    expect(await timingSafeEqualStr("", "non-empty")).toBe(false);
  });

  it("signs and verifies 1-click HMAC re-auth URLs and rejects expired/tampered links", async () => {
    const now = 1_700_000_000_000;
    const url = new URL(await signReauthUrl("https://hub.example.workers.dev", "adm-sec", 3600, now));
    const exp = url.searchParams.get("exp")!;
    const sig = url.searchParams.get("sig")!;
    expect(url.pathname).toBe("/auth/google");
    expect(await verifyReauthSignature(exp, sig, "adm-sec", now + 1000)).toBe(true);
    expect(await verifyReauthSignature(exp, sig, "adm-sec", now + 3_601_000)).toBe(false);
    expect(await verifyReauthSignature(exp, sig + "x", "adm-sec", now + 1000)).toBe(false);
  });

  it("generates 10-char base62 tokens and SHA-256 hex digests", async () => {
    const tok = randomBase62(10);
    expect(tok).toMatch(/^[0-9A-Za-z]{10}$/);
    expect(await sha256Hex("abc")).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
  });
});

describe("4-Zone recipe registry", () => {
  it("lists all 13 recipes across 4 zones with 6 Wave 1 recipes runnable", () => {
    const all = listCapabilities();
    expect(all.recipes).toHaveLength(13);
    expect(all.recipes.filter((r) => r.wave === 1).map((r) => r.name).sort()).toEqual([
      "audio_lecture_pipeline",
      "bootstrap_hub",
      "custom_script",
      "download_to_drive",
      "ocr_pdf_to_drive",
      "shamela_bulk_export",
    ]);
    expect(listCapabilities("turats").recipes.length).toBe(4);
    expect(getRecipe("ocr_pdf_to_drive")?.default_gpu_profile).toBe("t4");
  });

  it("infers recipe and GPU profile from Inbox filenames and folder mimeTypes", () => {
    expect(inferRecipeFromFilename("kitab.pdf", "application/pdf")).toEqual({
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
    expect(inferRecipeFromFilename("kajian.mp3", "audio/mpeg")).toEqual({
      recipe: "audio_lecture_pipeline",
      gpu_profile: "t4",
    });
    expect(inferRecipeFromFilename("dataset.parquet", "application/octet-stream")).toEqual({
      recipe: "data_crunch",
      gpu_profile: "cpu_highram",
    });
    expect(inferRecipeFromFilename("shamela.bok", "application/octet-stream")).toEqual({
      recipe: "shamela_bulk_export",
      gpu_profile: "cpu",
    });
    expect(inferRecipeFromFilename("scans_dir", "application/vnd.google-apps.folder")).toEqual({
      recipe: "ocr_pdf_to_drive",
      gpu_profile: "t4",
    });
  });
});
```

- [ ] **Step 3: Run test to verify it fails**

Run: `npx vitest run tests/crypto_registry.test.ts`
Expected: FAIL with module not found (`../src/utils/crypto`, `../src/recipes/registry`).

- [ ] **Step 4: Implement `src/types.ts`, `src/utils/crypto.ts`, and `src/recipes/registry.ts`**

- `src/types.ts`: Define `Env` (all 11 secrets + 5 vars + `ORCHESTRATOR: DurableObjectNamespace`), `SqlStorageLike` (subset of Cloudflare `SqlStorage` with `exec<T>(query, ...bindings)` returning `{ toArray(): T[]; one(): T; rowsWritten: number }`), `JobStatus`, `CleanupState`, `GpuProfile` (`'cpu' | 'cpu_highram' | 't4' | 'l4' | 'a100'`), `PoolType` (`'cpu' | 'gpu'`), `profileToPool(p: GpuProfile): PoolType`, and row interfaces matching Spec Section 5 verbatim.
- `src/utils/crypto.ts`: Implement `timingSafeEqualStr` by hashing both strings with SHA-256 and comparing 32-byte `Uint8Array`s via `crypto.subtle.timingSafeEqual` (safe for any string length), HMAC-SHA256 signing over `"reauth:" + exp` for `signReauthUrl` / `verifyReauthSignature`, and `crypto.getRandomValues` for `randomBase62` / `randomHex`.
- `src/recipes/registry.ts`: Define all 13 recipes across `"media" | "docs" | "turats" | "ai"` matching Spec Section 4.3 (Wave 1 = 6 recipes, Wave 2 = 7 recipes with `runnable: false` notice until Wave 2 drop-in) and `inferRecipeFromFilename`.

- [ ] **Step 5: Run tests and typecheck**

Run: `npx vitest run tests/crypto_registry.test.ts && npm run typecheck`
Expected: PASS (5 tests), 0 TypeScript errors.

- [ ] **Step 6: Commit**

```bash
git add package.json package-lock.json tsconfig.json wrangler.jsonc .gitignore src/types.ts src/utils/crypto.ts src/recipes/registry.ts tests/crypto_registry.test.ts
git commit -m "feat: scaffold Worker config, crypto utils, and 4-Zone recipe registry"
```

---

### Task 2: SQLite DO Schema, Atomic State Machine & Deterministic `recomputeNextAlarm()`

**Files:**
- Create: `tests/helpers/sqlite_do.ts`
- Create: `src/do/schema.ts`, `src/do/scheduler.ts`, `src/do/state.ts`
- Test: `tests/do_state_scheduler.test.ts`

**Interfaces:**
- Consumes: `SqlStorageLike`, `JobRow`, `JobStatus`, `CleanupState`, `GpuProfile`, `PoolType`, `profileToPool` from `src/types.ts`; `randomBase62`, `sha256Hex` from `src/utils/crypto.ts`.
- Produces:
  - `initSchema(sql: SqlStorageLike): void`, `pruneStorage(sql: SqlStorageLike, nowMs: number): void`, `appendJobLog(sql: SqlStorageLike, jobId: string, level: "info"|"warn"|"error", message: string, nowMs: number): void` in `src/do/schema.ts`
  - `computeNextAlarmAt(sql: SqlStorageLike, nowMs: number, caps: { gpu: number; cpu: number }): number | null`, `getPoolOccupancy(sql: SqlStorageLike): { gpu: number; cpu: number }`, `pickNextEligibleJob(sql: SqlStorageLike, nowMs: number, caps: { gpu: number; cpu: number }): JobRow | null`, `cleanupBackoffMs(attempts: number): number`, `tgBackoffMs(attempts: number): number` in `src/do/scheduler.ts`
  - `enqueueSubmission(sql, tx, input, nowMs)`, `cancelJobState(sql, tx, jobId, nowMs)`, `stopAllJobsState(sql, tx, nowMs)`, `resumeJobState(sql, tx, jobId, nowMs)`, `applyColabWebhook(sql, tx, jobId, payload, nowMs)`, `createTgAction(sql, action)`, `consumeOneTimeAction(sql, tx, token, expectedType, nowMs)` in `src/do/state.ts`

- [ ] **Step 1: Create `tests/helpers/sqlite_do.ts` using Node 26 built-in `node:sqlite`**

Implement `createMockSqlStorage()` wrapping `new DatabaseSync(":memory:")` to expose Cloudflare's `exec(query, ...bindings)` (`toArray()`, `one()`, `rowsWritten`) and a `transactionSync(fn)` helper using `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`.

- [ ] **Step 2: Write the failing tests in `tests/do_state_scheduler.test.ts`**

Pin every critical state-machine & Review Focus invariant:
- `test_schema_creates_all_8_tables_and_prunes_logs_to_100`: verifies all 8 tables (`oauth_tokens`, `drive_folders`, `runtime_specs_cache`, `pipelines`, `jobs`, `job_logs`, `tg_state`, `tg_actions`), inserts 120 logs, asserts 100 kept.
- `test_cold_start_day0_empty_oauth_submits_as_awaiting_auth_without_crash` *(Review Focus #3)*: with empty `oauth_tokens`, `enqueueSubmission` sets Stage 0 `status = 'awaiting_auth'`, `job_secret_hash = NULL`, `tg_notify_pending = 1`; `computeNextAlarmAt` returns `now + 250` for TG card and never returns a provision wake.
- `test_pool_occupancy_counts_pending_delete_preventing_double_gpu` *(C5)*: job A in `status = 'cancelled', runtime_cleanup_state = 'pending_delete'` still occupies 1 GPU slot so `pickNextEligibleJob` returns `null` for queued GPU job B until job A becomes `'deleted'`.
- `test_pipeline_failure_cascade_and_partial_resume_guards` *(C8)*:
  - 2-stage pipeline (`cpu` → `t4`, Stage 1 defaults `drive_input = '$PREV_OUTPUT'`).
  - Stage 0 fails → Stage 1 atomically becomes `blocked_by_failure`.
  - Calling `resumeJobState` on Stage 1 while Stage 0 is `failed` throws/returns error (`parent_not_completed`).
  - Calling `resumeJobState` on Stage 0 succeeds (new `request_id`, `job_secret_hash = NULL`, `resume_from_checkpoint = 1`, `drive_output_folder_id` preserved) and unblocks Stage 1 back to `queued`.
  - Calling `resumeJobState` while `runtime_cleanup_state = 'pending_delete'` rejects (`cleanup_in_progress`).
- `test_cancel_rules_and_idempotent_concurrent_cancel` *(C5, C6, Review Focus #4)*:
  - Cancelling `running` job sets `status = 'cancelled'`, `job_secret_hash = NULL`, `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now` (NO `cancelling` spin!).
  - Cancelling `starting` job with `runtime_name = NULL` sets `status = 'cancelling'`, `job_secret_hash = NULL`; alarm schedules `provision_started_at + 90_000`.
  - Cancelling an already-`cancelled` job returns `{ already_terminal: true }` cleanly without error.
- `test_stop_all_cancels_awaiting_auth_and_blocks_never_started_downstream_stages` *(C8)*: `stopAllJobsState` cancels `running`, `queued`, `awaiting_auth` root jobs and transitions never-started downstream stages to `blocked_by_failure`.
- `test_pure_sqlite_terminal_webhook_sets_2s_cleanup_grace_and_photo_pending` *(C7)*: `applyColabWebhook` on `completed` with `preview_chart_file_id` sets `status = 'completed'`, `job_secret_hash = NULL`, `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now + 2000`, `tg_notify_pending = 1`, `tg_photo_pending = 1`. Rejects late webhook when `status = 'cancelled'`.
- `test_recompute_next_alarm_covers_all_7_obligations_and_zero_spin_when_auth_expired` *(C4, C5, C8, M1)*:
  - Monitors ALL `starting` rows (both `runtime_name IS NULL` and `NOT NULL`) at `provision_started_at + 90_000`.
  - Respects `next_provision_at`, `next_cleanup_at`, `next_tg_notify_at`, `next_tg_photo_at`, `tg_rate_limited_until`.
  - Pauses `pending_delete` and `queued` wakes when `auth_state = 'expired'`.
  - Schedules Day-6 reminder (`refresh_token_issued_at + 6 * 86_400_000`) when idle and `reauth_warned_at IS NULL`; returns `null` once `reauth_warned_at` is set and 0 jobs are active.
- `test_atomic_one_time_tg_action_blocks_double_tap` *(H2, Review Focus #4)*: Two sequential calls to `consumeOneTimeAction` on the same `one_time = 1` token succeed on the 1st call and return `null` on the 2nd.

- [ ] **Step 3: Run test to verify it fails**

Run: `npx vitest run tests/do_state_scheduler.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 4: Implement `src/do/schema.ts`, `src/do/scheduler.ts`, and `src/do/state.ts`**

Implement the exact SQLite DDL from Spec Section 5, the 7-obligation `computeNextAlarmAt` from Spec Section 6.6 (backoff: cleanup `30s/60s/120s/300s/600s`, TG `15s * 2^attempts`, provision `15s * attempts`), and atomic `transactionSync` mutations in `src/do/state.ts`.

- [ ] **Step 5: Run tests and typecheck**

Run: `npx vitest run tests/do_state_scheduler.test.ts && npm run typecheck`
Expected: PASS (all 9 test cases), 0 TypeScript errors.

- [ ] **Step 6: Commit**

```bash
git add tests/helpers/sqlite_do.ts src/do/schema.ts src/do/scheduler.ts src/do/state.ts tests/do_state_scheduler.test.ts
git commit -m "feat: add DO SQLite schema, atomic state machine, and deterministic alarm scheduler"
```

---

### Task 3: CSRF-Hardened Google OAuth 2.0 & Self-Healing Google Drive API v3 Client

**Files:**
- Create: `src/auth/google.ts`, `src/drive/client.ts`
- Test: `tests/auth_drive.test.ts`

**Interfaces:**
- Consumes: `Env`, `SqlStorageLike`, `OAuthTokenRow` (`src/types.ts`); `signReauthUrl`, `verifyReauthSignature`, `randomHex`, `timingSafeEqualStr` (`src/utils/crypto.ts`); `createTgAction`, `consumeOneTimeAction` (`src/do/state.ts`).
- Produces:
  - `startGoogleOAuth(req: Request, env: Env, sql: SqlStorageLike, nowMs?: number): Promise<Response>`
  - `handleGoogleOAuthCallback(req: Request, env: Env, sql: SqlStorageLike, tx: <T>(fn: () => T) => T, nowMs?: number): Promise<{ response: Response; resumedJobs: number }>`
  - `getValidGoogleAccessToken(env: Env, sql: SqlStorageLike, nowMs?: number, fetchImpl?: typeof fetch): Promise<{ ok: true; accessToken: string; day6WarningDue: boolean } | { ok: false; reason: "not_connected" | "invalid_grant" | "transient"; message: string }>`
  - `DriveClient` class in `src/drive/client.ts` with single-flight `ensureDriveFolders(accessToken)`, `createJobOutputFolder(accessToken, folderName)`, `listDriveFiles(accessToken, opts)`, `readDriveFileRange(accessToken, fileId, maxBytes)`, `getDriveFileMeta(accessToken, fileId)`, `fetchDriveFileBytes(accessToken, fileId, maxBytes)`, `extractDriveIdFromUrl(input: string)`.

- [ ] **Step 1: Write the failing tests in `tests/auth_drive.test.ts`**

Tests to include:
- `test_oauth_start_sets_host_cookie_and_state_and_rejects_bad_hmac` *(C2)*: verifies `302` redirect includes `access_type=offline`, `prompt=consent`, both scopes (`colaboratory`, `drive`), `state`, and `Set-Cookie: __Host-oauth_state=...; HttpOnly; Secure; SameSite=Lax; Path=/auth/google/callback; Max-Age=600`. Invalid/expired HMAC returns `403`.
- `test_oauth_callback_rejects_csrf_mismatch_and_missing_scope_or_refresh_token` *(C2)*: missing cookie or mismatched `state` returns `403`; token response missing `drive` scope or missing `refresh_token` returns `400` HTML error without modifying `oauth_tokens`.
- `test_oauth_callback_success_stores_tokens_and_promotes_awaiting_auth_jobs` *(C2, C8)*: valid exchange updates `oauth_tokens` (`auth_state = 'valid'`, clears warnings), promotes `awaiting_auth` → `queued`, returns `resumedJobs: 2`.
- `test_token_refresh_handles_invalid_grant_and_non_json_502` *(C3, Review Focus #2)*: `invalid_grant` sets `auth_state = 'expired'` and returns `{ ok: false, reason: "invalid_grant" }`; HTML `502 Bad Gateway` returns `{ ok: false, reason: "transient" }` without throwing `SyntaxError`.
- `test_drive_ensure_folders_single_flight_and_heals_404_or_trashed` *(H4)*: two concurrent `ensureDriveFolders()` calls only invoke Drive API once; if cached `inbox` folder later returns `404` or `trashed: true`, evicts key from `drive_folders`, re-resolves/re-creates with `trashed = false`, and succeeds.
- `test_drive_range_read_and_1_5mb_photo_cap` *(C7, H3)*: `readDriveFileRange` sends `Range: bytes=0-65535`; `fetchDriveFileBytes` rejects `Content-Length > 1_500_000` before buffering body; `extractDriveIdFromUrl` extracts ID from `/file/d/<id>/view`, `/folders/<id>`, and `?id=<id>`.

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run tests/auth_drive.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 3: Implement `src/auth/google.ts` and `src/drive/client.ts`**

Follow Spec Section 9.1 (CSRF `state` + `__Host-oauth_state` cookie + atomic `consumeOneTimeAction` + scope/refresh validation) and Section 10 #2 (single-flight promise map on `DriveClient`, `trashed = false` queries, `404`/trashed auto-eviction, defensive JSON parsing).

- [ ] **Step 4: Run tests and typecheck**

Run: `npx vitest run tests/auth_drive.test.ts && npm run typecheck`
Expected: PASS (all 6 tests), 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/auth/google.ts src/drive/client.ts tests/auth_drive.test.ts
git commit -m "feat: implement CSRF-hardened Google OAuth and self-healing Drive API client"
```

---

### Task 4: Official Colab MCP JSON-RPC Client & Base64 Detached Bootstrap Generator

**Files:**
- Create: `src/colab/client.ts`, `src/colab/bootstrap.ts`
- Test: `tests/colab_bootstrap.test.ts`

**Interfaces:**
- Consumes: `SqlStorageLike`, `GpuProfile` (`src/types.ts`).
- Produces:
  - `ColabClient` in `src/colab/client.ts`: `listRuntimeSpecs(accessToken, sql, opts?)`, `resolveRuntimeSpec(profile, accessToken, sql)`, `createRuntime(accessToken, spec, requestId)`, `executeCode(accessToken, runtimeName, code, timeoutMs?)`, `deleteRuntime(accessToken, runtimeName)` (returns `'deleted' | 'auth_expired' | 'retryable_error'`), `listRuntimes(accessToken)`.
  - `buildBootstrapPython(config: BootstrapConfig, opts: { recipeRepoRawUrl: string; githubToken?: string }): string` in `src/colab/bootstrap.ts`.

- [ ] **Step 1: Write the failing tests in `tests/colab_bootstrap.test.ts`**

Tests to include:
- `test_list_runtime_specs_caches_1h_maps_aliases_and_falls_back_on_error` *(M2)*: maps `"t4"`, `"l4"`, `"a100"`, `"cpu"`, `"cpu_highram"` against mock Colab MCP JSON-RPC `tools/call` (`list_runtime_specs`), caches 1 hour in `runtime_specs_cache`, and falls back to static profiles with `stale: true` on error.
- `test_delete_runtime_treats_404_not_found_as_deleted_and_401_as_auth_expired` *(H7, C8)*: `404` or JSON-RPC `NOT_FOUND` returns `'deleted'`; `401` returns `'auth_expired'`; `503` or HTML `502` *(Review Focus #2)* returns `'retryable_error'`.
- `test_execute_code_honors_5s_abort_timeout` *(Section 7 #6)*: slow mock fetch aborts cleanly after `timeoutMs` returning `{ ok: false, timedOut: true }`.
- `test_bootstrap_base64_encodes_arabic_latex_custom_code_and_scrubs_github_token` *(H6)*:
  - Input with Arabic text, triple quotes `"""`, backslashes `\n`, and `custom_code` round-trips cleanly from base64 inside generated Python.
  - When `githubToken` is passed, generated Python downloads both `colab_runner.py` and `recipes/<recipe>.py` (+ constraints) using `_gh_tok`, calls `del _gh_tok` BEFORE `subprocess.Popen`, and NEVER embeds `githubToken` inside the base64 `job_config` JSON!

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run tests/colab_bootstrap.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 3: Implement `src/colab/client.ts` and `src/colab/bootstrap.ts`**

- `src/colab/client.ts`: Sends JSON-RPC 2.0 `tools/call` to `https://colaboratory.googleapis.com/mcp` with `Authorization: Bearer <accessToken>`, handles both JSON and SSE/text error responses defensively, passes `requestId` to `create_runtime`, and maps `list_runtime_specs` entries flexibly (matching accelerator/RAM/variant fields).
- `src/colab/bootstrap.ts`: Base64-encodes UTF-8 `JSON.stringify(config)` (using `TextEncoder` + `btoa` chunked for Unicode safety), writes `/tmp/job_config.json`, downloads `colab_runner.py` (and `recipes/<recipe>.py` when `githubToken` is set), deletes `_gh_tok`, and spawns `subprocess.Popen(["python3", "/tmp/colab_runner.py"], start_new_session=True, stdout=open("/tmp/job.log", "w"), stderr=subprocess.STDOUT)`.

- [ ] **Step 4: Run tests and typecheck**

Run: `npx vitest run tests/colab_bootstrap.test.ts && npm run typecheck`
Expected: PASS (all 4 tests), 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/colab/client.ts src/colab/bootstrap.ts tests/colab_bootstrap.test.ts
git commit -m "feat: add Colab MCP JSON-RPC client and base64 detached bootstrap generator"
```

---

### Task 5: Telegram Bot API Client & Interactive Control Center (`/api/telegram/webhook`)

**Files:**
- Create: `src/telegram/client.ts`, `src/telegram/webhook.ts`
- Test: `tests/telegram.test.ts`

**Interfaces:**
- Consumes: `Env`, `SqlStorageLike`, `JobRow` (`src/types.ts`); `timingSafeEqualStr`, `signReauthUrl` (`src/utils/crypto.ts`); `inferRecipeFromFilename`, `RECIPES` (`src/recipes/registry.ts`); `enqueueSubmission`, `cancelJobState`, `stopAllJobsState`, `resumeJobState`, `createTgAction`, `consumeOneTimeAction` (`src/do/state.ts`); `DriveClient` (`src/drive/client.ts`).
- Produces:
  - `escapeHtml(s: string)`, `truncateLabel(s: string, max?: number)`, `TelegramClient` (`upsertJobCard`, `upsertMenuMessage`, `sendReply`, `sendPhotoFromBytes`, `answerCallbackQuery`, `setupBotWebhookAndCommands`) in `src/telegram/client.ts`
  - `handleTelegramWebhook(req, env, deps): Promise<Response>` in `src/telegram/webhook.ts`

- [ ] **Step 1: Write the failing tests in `tests/telegram.test.ts`**

Tests to include:
- `test_webhook_rejects_bad_secret_and_silently_ignores_other_chat_id` *(Section 8.1 #1)*: wrong `X-Telegram-Bot-Api-Secret-Token` → `401`; valid secret + foreign `chat.id` → `200 OK` with 0 Telegram API calls and 0 DB mutations.
- `test_arabic_rtl_and_html_special_filenames_are_escaped_and_label_capped` *(Review Focus #1, H3)*: filename `كتاب <الشرح> & "الحاشية" طويل جداً جداً جداً جداً جداً.pdf` renders safely with `&lt;`, `&gt;`, `&amp;` and inline button label `<= 48` chars; `callback_data` is strictly `"a:<10-char>"` (12 bytes).
- `test_message_id_separation_and_400_not_found_fallback` *(H3, Section 8.1 #5)*: `upsertJobCard` updates ONLY `jobs.telegram_message_id`, never `tg_state['menu_message_id']`; `400 message is not modified` returns ok; `400 message to edit not found` falls back to `sendMessage` and saves the new message ID (for both job cards and `/menu`).
- `test_inbox_quick_run_config_a100_warning_and_double_tap_confirm_spawns_once` *(H2, H3, Review Focus #4)*:
  - Clicking Inbox file opens `quick_run_preview`.
  - Clicking `[⚙️ Ganti GPU/Recipe]` (`quick_run_config`) switches GPU to `a100`, displaying `⚠️ HIGH COST (A100)` banner on updated preview card.
  - Firing `[✅ Konfirmasi Jalankan]` (`quick_run_confirm`, `one_time = 1`) TWICE creates **only 1** row in `jobs` and answers the 2nd click `"Sudah diproses."`.
- `test_view_summary_sends_new_reply_truncated_to_3500_chars_without_editing_card` *(H3)*: clicking `[📄 Lihat Ringkasan]` fetches `Range: bytes=0-8191`, truncates to ≤ 3,500 chars with Drive link, and calls `sendMessage` (NOT `editMessageText`).
- `test_expired_callback_token_stops_spinner_and_internal_errors_still_return_200` *(H2, H3)*: expired token calls `answerCallbackQuery("Tombol kedaluwarsa. Ketik /menu untuk refresh.")`; simulated Drive failure still returns HTTP `200 OK` to Telegram.
- `test_stop_all_confirm_flow_requires_one_tap_confirm_and_cancels_all` *(C8, Section 8.3)*: clicking `[🚨 STOP ALL GPUs]` opens confirmation card (`stop_all_confirm`); confirming cancels active, queued, and `awaiting_auth` jobs.

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run tests/telegram.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 3: Implement `src/telegram/client.ts` and `src/telegram/webhook.ts`**

Implement all Telegram UI flows from Spec Section 8: HTML escaping, hard length caps (`4000`/`3500`/`900`/`180`/`48`), `tg_rate_limited_until` tracking on `429`, immediate `<500 ms` `answerCallbackQuery("⏳ Memuat...")` + 4s `AbortController` on slow Drive/Colab callbacks, `/menu`, `/status`, `/inbox`, `/stopall`, `/auth`, `quick_run_preview`, `quick_run_config`, atomic `quick_run_confirm`, atomic `stop_all_confirm`, `[📄 Lihat Ringkasan]`, `[📜 Live Log]`, `[🛑 Stop Job]`, `[🔁 Resume]`, and `setupBotWebhookAndCommands`.

- [ ] **Step 4: Run tests and typecheck**

Run: `npx vitest run tests/telegram.test.ts && npm run typecheck`
Expected: PASS (all 7 tests), 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/telegram/client.ts src/telegram/webhook.ts tests/telegram.test.ts
git commit -m "feat: implement Interactive Telegram Control Center and resilient Bot client"
```

---

### Task 6: `JobOrchestratorDO` Alarm Engine, 8-Tool Streamable HTTP MCP & Worker Router

**Files:**
- Create: `src/do/orchestrator.ts`, `src/mcp/handler.ts`, `src/index.ts`
- Test: `tests/orchestrator_mcp.test.ts`

**Interfaces:**
- Consumes: All modules from Tasks 1–5.
- Produces:
  - `JobOrchestratorDO` (`DurableObject` export in `src/do/orchestrator.ts`, re-exported from `src/index.ts`) with `runAlarmTick()`, `handleMcpTool()`, `handleColabWebhook()`, `handleTokenBroker()`, `handleTelegramWebhook()`, `handleOAuthStart()`, `handleOAuthCallback()`, `handleAdminSetup()`, `handleAdminAuthLink()`.
  - `handleMcpRequest(req, env, doBridge)` in `src/mcp/handler.ts` (all 8 tools + Streamable HTTP `202`/`405`/`204`/`OPTIONS`).
  - Default Worker `fetch` export in `src/index.ts`.

- [ ] **Step 1: Write the failing end-to-end tests in `tests/orchestrator_mcp.test.ts`**

Tests to include:
- `test_mcp_auth_and_streamable_http_protocol_codes` *(M2)*: `POST /mcp/<MCP_PATH_SECRET>` and `POST /mcp` + Bearer succeed; invalid secret → `401`; `notifications/initialized` (no `id`) → `202` empty body; `GET` → `405`; `DELETE` → `204`; `OPTIONS` → `204` CORS.
- `test_submit_confirm_high_cost_guardrail_and_payload_caps` *(M4, Review Focus #5)*:
  - `a100` or `max_runtime_minutes > 120` without `confirm_high_cost: true` returns `isError: false` structured confirmation prompt (0 DB rows inserted).
  - `custom_code > 64 KB` or `stages.length > 5` or `diarize: true` without `HF_TOKEN` fails fast with clear error.
  - `get_job_status` omits `custom_code`.
- `test_full_async_provision_job_secret_lifecycle_and_pure_sqlite_completion` *(C1, C7)*:
  - `submit_colab_job` inserts `queued` with `job_secret_hash = NULL` and schedules alarm (+250ms) with 0 Colab/Telegram calls.
  - `alarm()` Step 3 provisions max 1 job, generates `job_secret` in memory, stores `job_secret_hash`, embeds raw secret in base64 bootstrap, upserts `⚙️ Starting` card.
  - `POST /api/jobs/:id/webhook` (`completed` + `preview_chart_file_id`) performs **0 subrequests**, returns `200 OK`, revokes `job_secret_hash = NULL`, sets `next_cleanup_at = now + 2000`, `tg_notify_pending = 1`, `tg_photo_pending = 1`.
  - Next `alarm()` runs `delete_runtime`, edits final TG card, and calls `sendPhoto` (skipping photo cleanly if `Content-Length > 1_500_000` *(Review Focus #5)*).
  - Late webhook after completion returns `401 Unauthorized`.
- `test_mid_provision_cancel_race_never_calls_execute_code` *(C4, C6)*: user cancels while `create_runtime` is in flight; immediately after `create_runtime` resolves, `alarm()` re-reads SQLite, skips `execute_code`, sets `status = 'cancelled'` + `pending_delete`, and deletes runtime.
- `test_mid_job_oauth_503_rescue_refreshes_heartbeat_and_isolates_secrets` *(C3, Section 9.2)*:
  - `POST /api/jobs/:id/tokens` with valid `X-Job-Secret` updates `last_heartbeat_at`; returns `hf_token` ONLY when `needs_hf_token = 1`; never includes `refresh_token`/`TELEGRAM_BOT_TOKEN`/`GITHUB_TOKEN`.
  - When Google refresh returns `invalid_grant`, `/api/jobs/:id/tokens` returns **HTTP `503`** `{ error: "google_reauth_required", retry_after_sec: 30 }` (NOT `401`!), still updates `last_heartbeat_at`, and sends debounced TG alert.
- `test_pipeline_cpu_to_gpu_chaining_resolves_prev_output` *(Section 6.5)*: 2-stage pipeline runs Stage 0 (`cpu`), completes with `drive_output_folder_id = 'fld_s0'`, next `alarm()` provisions Stage 1 (`t4`) resolving `drive_input = '$PREV_OUTPUT'` → `'fld_s0'`.
- `test_read_job_summary_fallback_when_failed_without_summary_file` *(Review Focus #5)*: returns structured error + last 20 lines of `job_logs` from SQLite without hitting Drive API.
- `test_day6_idle_reminder_and_invalid_grant_pauses_pending_delete` *(C8, M1)*: Day-6 alarm sends 1-click re-auth card and sets `reauth_warned_at`; `invalid_grant` during `pending_delete` does NOT increment `cleanup_attempts` and resumes immediately after OAuth callback.

- [ ] **Step 2: Run test to verify it fails**

Run: `npx vitest run tests/orchestrator_mcp.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 3: Implement `src/do/orchestrator.ts`, `src/mcp/handler.ts`, and `src/index.ts`**

Follow Spec Section 6.6 strict `alarm()` order (Step 1 Teardown max 2 → Step 2 Watchdogs max 2 probes → Step 3 Provision max 1 → Step 4 Pending TG cards max 2 + photo max 1 + Day-6 reminder → Step 5 `recomputeNextAlarm()` + opportunistic pruning), Spec Section 7 (all 8 tools), and Spec Section 9.1 (`POST /admin/telegram/setup` and `POST /admin/auth-link` via `Authorization: Bearer <ADMIN_SECRET>`). Extract core DO logic into a testable controller class (`OrchestratorCore`) instantiated inside `JobOrchestratorDO` so Vitest can test the exact alarm/RPC logic directly with `node:sqlite`.

- [ ] **Step 4: Run full TS test suite and typecheck**

Run: `npm test && npm run typecheck`
Expected: PASS (all TS tests green), 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/do/orchestrator.ts src/mcp/handler.ts src/index.ts tests/orchestrator_mcp.test.ts
git commit -m "feat: implement JobOrchestratorDO alarm engine, 8-tool MCP handler, and Worker router"
```

---

### Task 7: Detached Colab Runner (`runner/colab_runner.py`), Drive Cache/I/O & `uv` Env Builder

**Files:**
- Create: `runner/drive_io.py`, `runner/uv_env.py`, `runner/colab_runner.py`
- Test: `tests/python/test_colab_runner.py`

**Interfaces:**
- Consumes: `/tmp/job_config.json` produced by `src/colab/bootstrap.ts`; Worker endpoints `POST /api/jobs/:id/webhook` and `POST /api/jobs/:id/tokens`.
- Produces:
  - `DriveIO` (`ensure_token`, `resolve_and_download_input`, `sync_cache_bundle`, `upload_cache_bundle_atomic`, `download_custom_modules`, `load_checkpoint`, `save_checkpoint`, `upload_output_dir`) in `runner/drive_io.py`
  - `ensure_recipe_venv(recipe: str, constraints_path: str | None, system_site_packages: bool) -> str` in `runner/uv_env.py`
  - Main entrypoint `run_job(config_path="/tmp/job_config.json")` in `runner/colab_runner.py` invoking recipe `run(ctx)` with standardized output verification (`SUMMARY_FOR_GEMINI.md <= 64 KB`, `preview_chart.png <= 1.5 MB`).

- [ ] **Step 1: Write the failing tests in `tests/python/test_colab_runner.py`**

Using Python `unittest` + local `http.server.ThreadingHTTPServer` mock for Worker & Drive API:
- `test_runner_unlinks_job_config_and_sends_immediate_started_heartbeat` *(H6, H7)*: asserts `/tmp/job_config.json` is deleted immediately after load and a `started` webhook arrives before recipe execution.
- `test_token_broker_503_retries_until_reauth_while_401_aborts_immediately` *(C3)*: mock returns `503 { error: "google_reauth_required", retry_after_sec: 0.05 }` twice then `200 { drive_access_token }` → runner succeeds; mock returning `401` aborts immediately without retrying.
- `test_atomic_cache_sync_uses_app_properties_sha256_deletes_duplicates_and_heals_corrupt` *(H1)*:
  - Upload creates `<bundle>.<job_id>.tar.zst.tmp` with `appProperties.sha256`, renames to `<bundle>.tar.zst`, deletes older duplicates (`id != new_id`).
  - Download picks latest (`orderBy=modifiedTime desc&pageSize=1`); mismatched SHA-256 deletes corrupt archive and returns `cache_hit = False`.
- `test_drive_input_resolution_and_missing_checkpoint_starts_from_zero` *(H5)*: resolves `inbox/book.pdf`, rejects native `application/vnd.google-apps.document` cleanly, and returns `{}` when `_checkpoint.json` is absent on resume.
- `test_summary_capped_at_64kb_and_oversized_preview_chart_excluded` *(Review Focus #5)*: `SUMMARY_FOR_GEMINI.md` > 64 KB is truncated safely with notice; `preview_chart.png` > 1.5 MB is uploaded to Drive but omitted from `preview_chart_file_id` in the completion webhook.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests/python -p "test_colab_runner.py" -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `runner/drive_io.py`, `runner/uv_env.py`, and `runner/colab_runner.py`**

Implement Spec Section 10 completely: `os.unlink("/tmp/job_config.json")`, immediate `started` heartbeat, 180s daemon heartbeat thread monitoring child PID, `401` immediate stop vs `503` polite retry loop up to `min(15 min, remaining_runtime)`, Drive API v3 resumable uploads with 45-min token refresh, atomic `.tar.zst` cache sync with `appProperties.sha256` & duplicate cleanup, `custom_modules/` → `PYTHONPATH`, and `_checkpoint.json` helpers.

- [ ] **Step 4: Run Python runner tests**

Run: `python -m unittest discover -s tests/python -p "test_colab_runner.py" -v`
Expected: PASS (all 5 tests).

- [ ] **Step 5: Commit**

```bash
git add runner/drive_io.py runner/uv_env.py runner/colab_runner.py tests/python/test_colab_runner.py
git commit -m "feat: implement detached Colab runner with daemon heartbeats and atomic Drive cache"
```

---

### Task 8: Wave 1 Foundational Recipes (6 Recipes + Pinned Constraints)

**Files:**
- Create: `recipes/bootstrap_hub.py`, `recipes/shamela_bulk_export.py`, `recipes/download_to_drive.py`, `recipes/ocr_pdf_to_drive.py`, `recipes/audio_lecture_pipeline.py`, `recipes/custom_script.py`
- Create: `recipes/constraints/common.txt`, `recipes/constraints/ocr.txt`, `recipes/constraints/audio.txt`
- Test: `tests/python/test_recipes.py`

**Interfaces:**
- Consumes: Runner context `RecipeContext` (`params`, `input_dir`, `output_dir`, `cache_dir`, `drive_io`, `tokens`, `checkpoint`, `save_checkpoint`, `report_progress`) from `runner/colab_runner.py`.
- Produces: `run(ctx)` entrypoint in each of the 6 Wave 1 recipes, each writing `SUMMARY_FOR_GEMINI.md` and recipe-specific artifacts to `ctx.output_dir`.

- [ ] **Step 1: Write the failing tests in `tests/python/test_recipes.py`**

Tests to include:
- `test_shamela_mcp_3s_fail_fast_on_401_403_and_polite_rate_limit` *(Spec Section 10 #7)*:
  - Mock returning `403` aborts in <1s recommending `openiti` / `drive_dump`.
  - Default config enforces `concurrency == 1`, `1.0 <= delay_sec <= 1.5`, `max_pages == 300`, preserves `[ج X / ص Y]` citations in exported Markdown/JSONL, and skips already-completed book IDs from `_checkpoint.json`.
- `test_shamela_drive_dump_extracts_jsonl_and_obsidian_markdown`: parses a sample JSONL dump in `ctx.input_dir`, outputs `.jsonl` + Obsidian `.md` with YAML frontmatter and `SUMMARY_FOR_GEMINI.md`.
- `test_custom_script_executes_user_code_without_job_secret_in_env` *(H6)*: runs a `custom_script` that inspects `os.environ` and writes `/tmp/job_output/result.txt`; asserts `JOB_SECRET` / `TELEGRAM_BOT_TOKEN` are absent and `SUMMARY_FOR_GEMINI.md` is auto-generated.
- `test_all_6_wave1_recipes_expose_valid_run_callable_and_constraints`: imports all 6 recipes (`bootstrap_hub`, `shamela_bulk_export`, `download_to_drive`, `ocr_pdf_to_drive`, `audio_lecture_pipeline`, `custom_script`), verifies `callable(mod.run)`, `RECIPE_META`, and non-empty pinned constraint files.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests/python -p "test_recipes.py" -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 6 Wave 1 recipes and pinned constraint files**

- `bootstrap_hub.py`: verifies `Colab-Hub/` folders, optionally pre-warms core caches (`HF_HOME` / `CAMEL_TOOLS_DATA`) & OpenITI metadata catalog into `corpora/`, writes `SUMMARY_FOR_GEMINI.md`.
- `shamela_bulk_export.py`: supports `source: "shamela_mcp"` (3s fail-fast probe on `401`/`403`/Cloudflare HTML, `concurrency=1`, jittered `1.0–1.5s` delay, exponential backoff on `429`, default `max_pages=300`), `source: "drive_dump"` (JSONL/SQLite/OpenITI), and `source: "openiti"`; exports `jsonl`/`parquet`/`markdown`/`obsidian`/`epub` with `[ج X / ص Y]` citations + per-book `_checkpoint.json`.
- `download_to_drive.py`: runs `yt-dlp` / `aria2c` (`mode: "video" | "audio" | "direct"`, optional `cookies_drive_id`), outputs media + `manifest.json` + `SUMMARY_FOR_GEMINI.md`.
- `ocr_pdf_to_drive.py`: runs `surya-ocr` / `marker-pdf` (printed Arabic/RTL) or `kraken` (manuscripts — Lab Meja D) + optional `CATT`/`CAMeLBERT-Tashkeel`, outputs `.md`, searchable `.pdf`/`report.pdf`, optional `.epub`, per-file checkpointing.
- `audio_lecture_pipeline.py`: runs optional `demucs`, `faster-whisper` (`large-v3-turbo`), optional `pyannote` diarization (using `ctx.tokens.get("hf_token")`), exports `transcript.md`, `.srt`, `segments.json`, optional `.apkg` via `genanki`.
- `custom_script.py`: executes `params["custom_code"]` in a clean subprocess env (with `PYTHONPATH=/tmp/custom_modules`, `JOB_OUTPUT_DIR`, `JOB_INPUT_DIR`, ZERO Worker secrets), auto-generates `SUMMARY_FOR_GEMINI.md` if the user script did not create one.

- [ ] **Step 4: Run all Python tests**

Run: `python -m unittest discover -s tests/python -v`
Expected: PASS (all runner + recipe tests green).

- [ ] **Step 5: Commit**

```bash
git add recipes/ tests/python/test_recipes.py
git commit -m "feat: add 6 Wave 1 Colab-Hub recipes and pinned uv constraint files"
```

---

### Task 9: Final Verification, Wrangler Dry-Run Bundle Audit & Setup Guide (`README.md`)

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: Complete Worker (`src/`), Runner (`runner/`), Recipes (`recipes/`), `wrangler.jsonc`.
- Produces: End-to-end verified build + concise Indonesian/English deployment & Day-0 onboarding guide in `README.md`.

- [ ] **Step 1: Write `README.md`**

Cover verbatim from Spec Section 11 & 13:
1. Google Cloud Console OAuth 2.0 Web App setup (enabling Colab + Drive APIs, redirect URI `https://<worker>/auth/google/callback`, adding own `@gmail.com` as Test User).
2. Telegram BotFather token + getting numeric `TELEGRAM_CHAT_ID`.
3. `wrangler secret put` commands for all required + optional secrets.
4. `npx wrangler deploy` + one-shot `POST /admin/telegram/setup` (`Authorization: Bearer <ADMIN_SECRET>`) to register webhook, slash commands, and send the initial 1-click Google OAuth link to Telegram.
5. Connecting Gemini Chat to `https://<worker>/mcp/<MCP_PATH_SECRET>` and running Day-0 `bootstrap_hub`.
6. Daily UX cheat sheet (Gemini Chat prompts + Telegram `/menu` Control Center + 7-day 1-click re-auth).

- [ ] **Step 2: Run full verification suite (TS tests + typecheck + Python tests + Wrangler dry-run)**

Run:
```bash
npm test && npm run typecheck && python -m unittest discover -s tests/python -v && npm run dry-run
```
Expected:
- All Vitest tests PASS.
- `tsc --noEmit` exits 0 with 0 errors.
- All Python `unittest` tests PASS.
- `wrangler deploy --dry-run` succeeds cleanly with Worker bundle size well under 1 MB (Free Plan compatible) and lists `JobOrchestratorDO` SQLite migration `v1`.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add deployment and Day-0 onboarding guide for Colab-Hub"
```
