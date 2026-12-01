# Colab-Hub: Cloudflare–Colab Async MCP Orchestrator & Interactive Control Center

**Date:** 2026-12-01  
**Version:** v2.1 (Post-Comprehensive Adversarial Audit — All Critical/High/Medium Loopholes Patched)  
**Status:** Implemented — Wave 1 Live in Production *(archived design specification; see [README.md](../../../README.md) & [docs/](../../) for current runtime behavior)*  
**Target Stack:** Cloudflare Workers (Free Plan, \$0/month) + SQLite Durable Object (`JobOrchestratorDO`) + Google Colab Pro (`colaboratory.googleapis.com/mcp`) + Google Drive API v3 (5 TB Hub) + Telegram Bot API (Interactive Webhook) + GitHub Recipe Repo

---

## 1. Intent & Why

Gemini Chat excels at reasoning, analysis, synthesis, and writing, but hits hard physical walls on workloads that require:
1. **CUDA GPU compute for specialist non-LLM models:** Arabic/multi-column/manuscript OCR (`Surya`, `Marker`, `Kraken`), automatic tashkeel (`CATT`/`CAMeLBERT-Tashkeel`), long-form speech & diarization (`Demucs` + `Faster-Whisper` + `Pyannote`), experimental acoustic phonetics (`Parselmouth`/Praat, `Librosa`, `Wav2Vec2-XLSR-Arabic`), classical Arabic morphology & semantic shift (`CAMeL Tools`, `CAMeLBERT-CA`, `Stanza`, `bge-m3` + FAISS), byte-level Arabic prosody (`ByT5` `'Arudh`) & stylometry (`scikit-learn`), media restoration (`CodeFormer`, `Real-ESRGAN`, `RIFE`), and model fine-tuning (`Unsloth` QLoRA / `ByT5`).
2. **Datacenter bandwidth, system binaries & large-scale data pipelines:** `yt-dlp`, `aria2c`, Archive.org/Waqfeya mirrors, `XeLaTeX`/`Typst`/`Pandoc` Arabic typesetting, `.apkg` Anki packaging, `DuckDB`/`Polars` multi-GB crunching, and multi-book Turats/OpenITI/Shamela corpus processing.
3. **Long-running unattended jobs (minutes to hours):** Heavy pipelines that run while the user's phone or laptop is closed, delivering live status updates and finished artifacts without hitting MCP chat timeouts.

**Colab-Hub** is a personal **Remote Streamable HTTP MCP Server on Cloudflare Workers (Free Plan)** that connects:
- **Gemini Chat** (Natural-language cockpit via Custom Streamable HTTP MCP, `<500 ms` responses),
- **Google Colab Pro** (Ephemeral CPU/T4/L4/A100 compute engine via `colaboratory.googleapis.com/mcp`),
- **Google Drive 5 TB** (`Drive:/Colab-Hub/` persistent hub for dropzone inputs, outputs, `.tar.zst` model caches, Turats/OpenITI corpora, fine-tuned models, and reusable user modules), and
- **Telegram** (Live-updating **Interactive Control Center** with `/menu` dashboard, progress cards, chart previews via `sendPhoto`, Inbox Quick Run, Live Log Tail, Emergency Stop All GPUs, and 1-click 7-day OAuth re-auth).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Guaranteed anti-timeout MCP (`<150 ms` mutations, `<500 ms` reads):** Every write tool (`submit_colab_job`, `control_job`) and terminal Colab webhook only mutates DO SQLite and calls `recomputeNextAlarm()`—never blocking on Colab VM boot (15–60s), `execute_code`, `delete_runtime`, Drive PNG fetches, or Telegram network calls.
- **Unified 4-Home Architecture:** Clean separation between control plane (Cloudflare `<1 MB` TS), recipe blueprints (GitHub), ephemeral CUDA execution (Colab Pro), and persistent 5 TB storage (`Drive:/Colab-Hub/`).
- **4-Zone Super-Hub with staged delivery (Wave 1 → Wave 2):** Covers Media/Audio, Documents/OCR/Publishing/Data, Arabic & Turats Research (Shamela + OpenITI + 4 Linguistic Lab Benches), and AI Fine-Tuning/Open Experimentation.
- **Multi-stage CPU → GPU pipelines (`stages: [...]`):** Save Colab Pro Compute Units by running CPU scraping/downloading/prep on free CPU VMs and auto-chaining GPU stages only after upstream stages succeed.
- **Zero leaked Compute Units & zero spin loops:** FIFO concurrency caps (`1 GPU` + `2 CPU`, counting active & pending-delete runtimes), post-`create_runtime` cancel race guard, DO-crash recovery for both `starting` and `cancelling` states, exponential backoff on all retries (`next_provision_at`, `next_cleanup_at`, `next_tg_notify_at`, `next_tg_photo_at`), immediate startup heartbeat + background daemon heartbeat thread, 3-minute startup-crash watchdog, 10-minute heartbeat watchdog, and hard `max_runtime_sec` kill switch.
- **Zero-friction Telegram Interactive Control Center:** Live-updating per-job cards, separate persistent `/menu` dashboard, chart previews via `sendPhoto` (≤ 1.5 MB), atomic 1-tap Inbox Quick Run & Stop All GPUs confirmations (double-tap safe), Live Log Tail, summary viewer, and 1-click 7-day Gmail re-auth.
- **\$0/month Cloudflare hosting:** Strictly within Cloudflare Workers Free Plan limits (10 ms active CPU/invocation, 50 subrequests/invocation, 128 MB RAM, 100k req/day, SQLite DO up to 1 GB; no D1 needed in v1).

### Non-Goals (v1)
- **24/7 always-on serving inside Colab:** Colab is strictly for batch compute/indexing; 24/7 search serving belongs on dedicated hosting or local MCP.
- **Multi-user SaaS / multi-tenant auth:** Single-owner personal deployment (one logical DO instance `"owner"`).
- **Streaming large files through Cloudflare or Gemini Chat:** Neither the Worker nor Gemini Chat carries large binaries or full books; only metadata, Drive IDs, URLs, short logs, `<64 KB` summaries, and `≤ 1.5 MB` preview PNGs pass through the control plane.
- **Bypassing anti-bot/CAPTCHA walls:** Never attempts to solve or bypass Cloudflare Turnstile, CAPTCHAs, or IP blocks on third-party websites or the official Shamela MCP server.

### Anti-Goals (Failure Modes Explicitly Prevented)
1. **Gemini Chat MCP timeouts** during slow Colab GPU cold starts or `delete_runtime`.
2. **Zombie GPU runtimes** leaking Compute Units due to mid-provision cancel races, DO isolate restarts, `delete_runtime` 503s, or silent runner crashes.
3. **DO single-alarm overwrites & 250ms spin loops** burning Free Plan quotas or overflowing 50 subrequests/invocation.
4. **OAuth Login CSRF / account takeover** on `/auth/google/callback` or `ADMIN_SECRET` leakage in browser URLs.
5. **Telegram UI corruption** (live progress edits clobbering `/menu`, `callback_data > 64 bytes` crashes, double-tap duplicate GPU submissions, `MESSAGE_TOO_LONG` 400s).
6. **Broken Drive HTML previews** leaving the user unable to inspect charts/reports on mobile.
7. **Colab Python dependency conflicts & duplicate/corrupt Drive `.tar.zst` caches** breaking recipes across sessions.
8. **Token/secret leakage** (`refresh_token`, `HF_TOKEN`, `SHAMELA_MCP_TOKEN`, `TELEGRAM_BOT_TOKEN`, `GITHUB_TOKEN`, plaintext `job_secret`) into SQLite, Gemini Chat, or untrusted `custom_script` environments.

---

## 3. Verified Platform & User Constraints

- **MCP Client:** Gemini Chat Custom Streamable HTTP MCP supporting URL-only connection (`POST /mcp/<MCP_PATH_SECRET>`) plus Bearer auth on `POST /mcp` for CLI/other clients.
- **Google Account:** Personal `@gmail.com` with **Colab Pro**. Google Cloud Console `External` OAuth apps in `Testing` mode expire `refresh_token` every **7 days**; handled via proactive day-6 scheduled alarm reminder (even when idle), `awaiting_auth` pause/resume, mid-job HTTP `503` token-broker wait loop, and 1-click HMAC-signed Telegram re-auth URL with CSRF `state` protection.
- **Google Drive:** **5 TB storage** → supports full persistent caching (`CACHE_HF_TO_DRIVE = true`) of models/datasets, OpenITI corpus, fine-tuned models, and long-term outputs.
- **Official Shamela MCP:** Hosted by Shamela (third-party, NOT user-hosted). Requires polite rate limiting (`concurrency = 1`, `delay = 1.0–1.5s`, exponential backoff on `429`, default page cap `300` pages per targeted pull), a **3-second fail-fast probe** on first call (`401`/`403` fails immediately without wasting GPU/CPU), and fallback to **OpenITI** or local Drive dumps in `Colab-Hub/corpora/` for massive diachronic corpora.
- **Colab Backend:** Official hosted endpoint `https://colaboratory.googleapis.com/mcp` (JSON-RPC 2.0: `list_runtime_specs`, `create_runtime` with idempotent `requestId`, `execute_code`, `delete_runtime`, `list_runtimes`) using scope `https://www.googleapis.com/auth/colaboratory`.
- **Google Drive Backend:** Google Drive API v3 using scope `https://www.googleapis.com/auth/drive` (direct REST API transfers at ~150–300 MB/s from Colab VM—avoiding headless FUSE `drive.mount()` instability).
- **Cloudflare Workers Free Plan:**
  - Active CPU time: **10 ms max per invocation** (`await fetch(...)` network wait = 0 ms CPU).
  - Subrequests: **50 max per invocation**.
  - Memory: **128 MB** per isolate.
  - Durable Objects: **SQLite backend (`new_sqlite_classes`)** — 1 GB per DO, 5 GB total, 100k req/day, 13,000 GB-s/day, single `alarm()` timer per DO.

---

## 4. The "4 Homes" Architecture & 4-Zone `Colab-Hub`

### 4.1 System Topology ("4 Rumah")

```text
┌────────────────────────┐            ┌───────────────────────────────────────┐
│      Gemini Chat       │            │      Telegram Control Center          │
│ Streamable HTTP MCP    │            │  • Live Job Cards (editMessageText)   │
│ POST /mcp/:secret      │            │  • Separate /menu Dashboard           │
│ (<150ms write / <500ms)│            │  • Chart Previews (sendPhoto ≤1.5MB)  │
└───────────┬────────────┘            │  • Inbox Quick Run & Stop All (1-tap) │
            │                         └───────────────────┬───────────────────┘
            ▼                                             │ Webhook (Secret Header
┌─────────────────────────────────────────────────────────┴───────────────────┐
│  HOME 1: Cloudflare Worker (Free Plan, <1 MB TS, <3 ms active CPU/req)      │
│   • POST /mcp/:secret (or /mcp + Bearer)  → 8-Tool Streamable HTTP MCP      │
│   • POST /api/telegram/webhook            → Interactive Bot Controller      │
│   • GET  /auth/google (+ /callback)       → HMAC + CSRF-State OAuth Flow    │
│   • POST /admin/telegram/setup            → Register Webhook/Commands + Auth│
│   • POST /admin/auth-link                 → Push 1-Click Re-Auth Link to TG │
│   • POST /api/jobs/:id/webhook            → Pure-SQLite Progress/Completion │
│   • POST /api/jobs/:id/tokens             → Ephemeral Drive/HF/Shamela Broker│
│   • GET  /health                          → Liveness Check                  │
│                                                                             │
│   └─► JobOrchestratorDO (SQLite DO: "owner")                                │
│        • oauth_tokens, drive_folders, runtime_specs_cache                   │
│        • pipelines, jobs, job_logs, tg_state, tg_actions                    │
│        • Deterministic recomputeNextAlarm() + Max 1 Provision/Tick          │
└───────────────────┬───────────────────────────────────────┬─────────────────┘
                    │ JSON-RPC (0 ms CPU wait)              │ HTTPS REST
                    ▼                                       ▼
┌─────────────────────────────────────────┐   ┌───────────────────────────────┐
│  HOME 3: Google Colab Pro VM (Ephemeral)│   │ HOME 2: GitHub Recipe Repo    │
│   1. create_runtime (idempotent UUID)   │◄──┤  • runner/colab_runner.py     │
│   2. execute_code (base64 bootstrap)    │   │  • recipes/*.py (pinned deps) │
│   3. Detached runner.py + daemon HB +   │   │  (No Worker redeploy needed!) │
│      isolated `uv venv` per recipe      │   └───────────────────────────────┘
│   4. delete_runtime (async guaranteed)  │
└───────────────────┬─────────────────────┘
                    │ Direct Drive API v3 (~150–300 MB/s)
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  HOME 4: Google Drive 5 TB (`Drive:/Colab-Hub/`)                            │
│   ├── inbox/           ← Dropzone for ALL user files (PDF, audio, scans...) │
│   ├── outputs/         ← `<YYYY-MM-DD>_<slug>_<id>/` (Summary+PDF+PNG+HTML) │
│   ├── cache/           ← Atomic `.tar.zst` bundles w/ appProperties.sha256  │
│   ├── corpora/         ← OpenITI (2H–9H), Shamela dumps, Arudh-Syair, audio │
│   ├── models/          ← Fine-tuned ByT5 / Unsloth LoRA adapters            │
│   └── custom_modules/  ← User reusable Python modules (auto-PYTHONPATH)     │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Standardized Output Bundle (`Drive:/Colab-Hub/outputs/<YYYY-MM-DD>_<slug>_<id>/`)
Every recipe and `custom_script` produces a consistent output directory:
1. **`SUMMARY_FOR_GEMINI.md`** *(Always created, hard cap ≤ 64 KB)* — Concise Markdown summary of parameters, metrics, key findings, sample excerpts, and file manifest. Read directly by Gemini via `read_job_summary(job_id)` and previewed in Telegram via `[📄 Lihat Ringkasan]`.
2. **Core output artifacts** — e.g., `.md`, `.epub`, searchable `.pdf`, `.srt`, `.apkg`, `.parquet`, `.jsonl`, `.TextGrid`, `.wav`, Obsidian vault `.zip`, LoRA weights.
3. **`report.pdf`** *(Created for analytical/research/OCR jobs)* — Renders natively inside Google Drive mobile & web viewers.
4. **`preview_chart.png`** *(Created for visual/charting/phonetic/stylometry jobs, hard cap **≤ 1.5 MB**)* — Pushed asynchronously to Telegram via `sendPhoto` inside `alarm()` so the user sees charts/spectrograms/PCA plots immediately in chat without downloading anything.
5. **`interactive_report.html`** *(Optional, for Plotly/PyVis visual jobs)* — Interactive zoom/hover report intended for opening locally on a laptop (never relied upon as the sole viewer because Google Drive does not execute HTML JS inline).
6. **`_checkpoint.json`** — Periodic stage/item checkpoint written directly to the job's Drive output folder so `control_job(action: "resume")` continues from the last completed item after a timeout, OOM, or cancellation.

### 4.3 The 4-Zone Capability Taxonomy & Phased Delivery Roadmap

Recipes live in GitHub (`recipes/<name>.py`) and metadata in a lightweight registry inside the Worker.

| Zone | Recipe Name | Wave | Default Profile | Core Stack & Outputs |
| :--- | :--- | :---: | :--- | :--- |
| **Zone 1: Media, Audio & GPU Restoration** | `download_to_drive` | **W1** | `cpu` | `yt-dlp`, `aria2c`, Archive.org/Waqfeya/YouTube (`cookies_drive_id` optional) → media + `manifest.json`. |
| | `audio_lecture_pipeline` | **W1** | `t4` / `l4` | `faster-whisper` (`large-v3-turbo`), optional `demucs` denoise, optional `pyannote` diarization (`HF_TOKEN`), `ffmpeg`, `genanki` → `transcript.md`, `.srt`, `segments.json`, optional `.apkg`. |
| | `media_restore_upscale` | W2 | `l4` / `a100` | `CodeFormer`, `Real-ESRGAN`, `RIFE` → restored photos/videos + before/after `preview_chart.png`. |
| **Zone 2: Documents, OCR, Publishing & Big Data** | `ocr_pdf_to_drive` | **W1** | `t4` / `l4` | `surya-ocr` / `marker-pdf` (printed Arabic/RTL/multi-column) + `kraken` (manuscripts — Lab Meja D) + optional `CATT`/`CAMeLBERT-Tashkeel` auto-diacritization → `.md`, searchable `.pdf`, `.epub`, `report.pdf`. |
| | `publish_document` | W2 | `cpu` | `XeLaTeX` (Arabic RTL/Amiri/Scheherazade), `Typst`, `Pandoc` → publication-grade `.pdf` / `.epub`. |
| | `data_crunch` | W2 | `cpu_highram` | `DuckDB`, `Polars`, `matplotlib` → multi-GB CSV/Parquet analytics + `report.pdf` + `preview_chart.png`. |
| **Zone 3: Arabic & Turats Research (Shamela + OpenITI + Lab)** | `shamela_bulk_export` | **W1** | `cpu` (`t4` if `embed_bge_m3`) | Polite official Shamela MCP (`concurrency=1`, `delay=1.2s`, 3s fail-fast probe, default 300-page cap) + `openiti` / `drive_dump` for massive multi-book extraction → `.parquet`, `.jsonl`, Obsidian Vault, `.epub` preserving `[ج X / ص Y]`. |
| | `lab_morphology_semantics` | W2 | `t4` / `l4` | **Meja A (Sharf & Nahwu):** `CAMeL Tools`, `CAMeLBERT-CA`, `Stanza`, `bge-m3` + FAISS → diachronic semantic shift (2H–9H), mass morphological disambiguation, citation graphs, khilaf mining + `preview_chart.png` + `report.pdf`. |
| | `lab_acoustic_phonetics` | W2 | `t4` | **Meja B ('Ilm al-Ashwat):** `Parselmouth` (Praat), `Librosa`, `Wav2Vec2-Large-XLSR-Arabic` → automated $F_1/F_2/F_3$ formants, mad vs harakah duration (ms), VOT for ithbaq/qalqalah, `.TextGrid`, spectrogram `preview_chart.png` + `report.pdf`. |
| | `lab_arudh_stylometry` | W2 | `t4` / `l4` | **Meja C ('Arudh & Forensik):** byte-level `ByT5` taqti' `'arudhi` (bahr/zihafat/`'ilal`) + `scikit-learn` stylometry (`tahqiq al-nisbah`: PCA/Burrows' Delta/huruf ma'ani) + `preview_chart.png` + `report.pdf`. |
| **Zone 4: AI Training & Open Experimentation** | `bootstrap_hub` | **W1** | `cpu` (or `t4`) | One-time Day-0 initializer: creates `Drive:/Colab-Hub/` directory tree, pre-warms core `.tar.zst` caches (`CAMEL_TOOLS_DATA`, Whisper/Surya weights), and optionally downloads OpenITI metadata/subset into `corpora/`. |
| | `custom_script` | **W1** | Any | Full escape hatch (code ≤ 64 KB) with automatic `PYTHONPATH=/tmp/custom_modules` and automatic upload of `/tmp/job_output/` + `SUMMARY_FOR_GEMINI.md` to Drive. |
| | `finetune_model` | W2 | `l4` / `a100` | `Unsloth` QLoRA or `ByT5` fine-tuning reading from `corpora/` and saving checkpoints + final adapter to `Drive:/Colab-Hub/models/<model_name>/`. |

*Wave 1 vs Wave 2:* The entire Cloudflare Worker control plane, DO SQLite schema, 8-tool MCP API, Interactive Telegram Control Center, and `colab_runner.py` are built **complete in Wave 1** for all 4 zones. Wave 1 ships with the 6 foundational recipes (`bootstrap_hub`, `shamela_bulk_export`, `ocr_pdf_to_drive`, `audio_lecture_pipeline`, `download_to_drive`, `custom_script`). Wave 2 recipes drop into GitHub `recipes/` + Worker metadata registry with **zero architecture changes**.

---

## 5. Durable Object SQLite Schema (`JobOrchestratorDO`)

Single logical Durable Object instance: `env.ORCHESTRATOR.getByName("owner")`.

```sql
-- 1. Google OAuth lifecycle (Personal @gmail.com 7-day Testing-mode refresh token)
CREATE TABLE IF NOT EXISTS oauth_tokens (
  provider                TEXT PRIMARY KEY,  -- 'google'
  access_token            TEXT NOT NULL,
  refresh_token           TEXT NOT NULL,
  expires_at              INTEGER NOT NULL,  -- epoch ms
  refresh_token_issued_at INTEGER NOT NULL,  -- epoch ms
  auth_state              TEXT NOT NULL DEFAULT 'valid', -- 'valid' | 'expired'
  reauth_warned_at        INTEGER,           -- day-6 proactive reminder timestamp
  reauth_alerted_at       INTEGER,           -- reactive invalid_grant alert debounce
  scopes                  TEXT NOT NULL,
  updated_at              INTEGER NOT NULL
);

-- 2. Cached Drive:/Colab-Hub/ root & subfolder IDs (prevents concurrent folder-create races)
CREATE TABLE IF NOT EXISTS drive_folders (
  key        TEXT PRIMARY KEY, -- 'root' | 'inbox' | 'outputs' | 'cache' | 'corpora' | 'models' | 'custom_modules'
  folder_id  TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

-- 3. Cached Colab list_runtime_specs (1-hour TTL)
CREATE TABLE IF NOT EXISTS runtime_specs_cache (
  id         TEXT PRIMARY KEY, -- 'default'
  specs_json TEXT NOT NULL,
  fetched_at INTEGER NOT NULL
);

-- 4. Multi-stage pipelines (CPU -> GPU chaining)
CREATE TABLE IF NOT EXISTS pipelines (
  id           TEXT PRIMARY KEY, -- 'pipe_01J...'
  name         TEXT NOT NULL,
  total_stages INTEGER NOT NULL,
  created_at   INTEGER NOT NULL
);

-- 5. Jobs table (single jobs & pipeline stages)
CREATE TABLE IF NOT EXISTS jobs (
  id                     TEXT PRIMARY KEY,    -- 'job_01J...'
  pipeline_id            TEXT,                -- NULL for standalone jobs
  stage_index            INTEGER NOT NULL DEFAULT 0,
  depends_on_job_id      TEXT,                -- parent job_id; NULL if stage 0 / standalone
  name                   TEXT NOT NULL,
  recipe                 TEXT NOT NULL,       -- recipe name or 'custom_script'
  gpu_profile            TEXT NOT NULL,       -- 'cpu' | 'cpu_highram' | 't4' | 'l4' | 'a100'
  pool                   TEXT NOT NULL,       -- 'cpu' | 'gpu'
  request_id             TEXT NOT NULL,       -- UUID for idempotent create_runtime retries
  provision_attempts     INTEGER NOT NULL DEFAULT 0,
  provision_started_at   INTEGER,             -- detects DO crash mid-create_runtime / mid-bootstrap
  next_provision_at      INTEGER,             -- backoff epoch ms for retryable provision errors
  runtime_name           TEXT,                -- 'runtimes/{id}'
  runtime_cleanup_state  TEXT NOT NULL DEFAULT 'none', -- 'none' | 'active' | 'pending_delete' | 'deleted' | 'leaked_alerted'
  cleanup_attempts       INTEGER NOT NULL DEFAULT 0,
  next_cleanup_at        INTEGER,             -- backoff epoch ms for pending_delete retries
  status                 TEXT NOT NULL,       -- 'queued' | 'awaiting_auth' | 'blocked_by_failure' | 'starting' | 'running' | 'cancelling' | 'completed' | 'failed' | 'timed_out' | 'cancelled'
  progress_pct           INTEGER,             -- 0..100 optional
  progress_msg           TEXT,
  params_json            TEXT NOT NULL,       -- <= 80 KB; NEVER contains secrets
  needs_hf_token         INTEGER NOT NULL DEFAULT 0,
  needs_shamela_creds    INTEGER NOT NULL DEFAULT 0,
  resume_from_checkpoint INTEGER NOT NULL DEFAULT 0,
  drive_input            TEXT,                -- Drive file/folder ID, 'inbox/...', Drive URL, or '$PREV_OUTPUT'
  drive_output_folder    TEXT NOT NULL,       -- 'Colab-Hub/outputs/2026-12-01_slug_xxxx'
  drive_output_folder_id TEXT,                -- Drive folder ID (created at provision; reused on resume)
  drive_output_url       TEXT,                -- https://drive.google.com/drive/folders/...
  summary_file_id        TEXT,                -- Drive file ID of SUMMARY_FOR_GEMINI.md
  preview_chart_file_id  TEXT,                -- Drive file ID of preview_chart.png (<= 1.5 MB)
  result_files_json      TEXT,                -- JSON [{name, size_bytes, drive_id, url}]
  error_msg              TEXT,
  job_secret_hash        TEXT,                -- SHA-256 hex; generated ONLY at provision time; NULL once cancelling/terminal
  max_runtime_sec        INTEGER NOT NULL,    -- clamped 300..21600 (5m..6h), default 5400 (90m)
  telegram_message_id    INTEGER,             -- Dedicated live card per job (NEVER /menu!)
  last_tg_edit_at        INTEGER,             -- Debounce >= 5000 ms for non-terminal progress edits
  tg_notify_pending      INTEGER NOT NULL DEFAULT 0, -- 1 when card needs create/update via alarm()
  tg_notify_attempts     INTEGER NOT NULL DEFAULT 0, -- capped at 5 (prevents spin loops)
  next_tg_notify_at      INTEGER,             -- backoff epoch ms for failed TG card edits
  tg_photo_pending       INTEGER NOT NULL DEFAULT 0, -- 1 when preview_chart.png needs sendPhoto via alarm()
  tg_photo_attempts      INTEGER NOT NULL DEFAULT 0, -- capped at 3
  next_tg_photo_at       INTEGER,             -- backoff epoch ms for failed sendPhoto
  created_at             INTEGER NOT NULL,
  started_at             INTEGER,
  last_heartbeat_at      INTEGER,
  finished_at            INTEGER
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_cleanup ON jobs(runtime_cleanup_state, next_cleanup_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_pipeline ON jobs(pipeline_id, stage_index ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_depends ON jobs(depends_on_job_id);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);

-- 6. Bounded per-job logs (max 100 latest entries/job)
CREATE TABLE IF NOT EXISTS job_logs (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id  TEXT NOT NULL,
  ts      INTEGER NOT NULL,
  level   TEXT NOT NULL, -- 'info' | 'warn' | 'error'
  message TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_job_logs_job_id ON job_logs(job_id, id DESC);

-- 7. Telegram singleton UI state (strictly separated from per-job message IDs)
CREATE TABLE IF NOT EXISTS tg_state (
  key        TEXT PRIMARY KEY, -- 'menu_message_id' | 'tg_rate_limited_until'
  value      TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

-- 8. Short callback tokens (<16 bytes callback_data) & one-time OAuth CSRF states
CREATE TABLE IF NOT EXISTS tg_actions (
  token        TEXT PRIMARY KEY, -- 10-char base62 (Telegram) or 32-byte hex (oauth_state)
  action_type  TEXT NOT NULL,    -- 'menu_nav' | 'job_action' | 'quick_run_preview' | 'quick_run_config' | 'quick_run_confirm' | 'stop_all_confirm' | 'oauth_state'
  payload_json TEXT NOT NULL,    -- arbitrary JSON (Drive ID, recipe, gpu_profile, job_id, etc.)
  one_time     INTEGER NOT NULL DEFAULT 0,
  expires_at   INTEGER NOT NULL, -- +24h nav/job, +15m confirms, +10m oauth_state
  created_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tg_actions_expires ON tg_actions(expires_at ASC);
```

### Storage Hygiene (Opportunistic Pruning in `alarm()`)
- Prune `job_logs` to at most the latest 100 rows per job on insert/terminal transition.
- Prune expired `tg_actions` (`expires_at < now`) and terminal jobs older than 90 days opportunistically inside `alarm()` when active work is running (keeps DO SQLite `<5 MB`).

---

## 6. State Machines, Concurrency & Deterministic Scheduling

### 6.1 Job Lifecycle State Machine
- **Non-Terminal States:**
  - `queued` — Waiting for pool slot, `next_provision_at <= now`, and/or parent stage `completed`. Has `job_secret_hash = NULL`.
  - `awaiting_auth` — Paused because Google OAuth `auth_state = 'expired'` (auto-promoted back to `queued` on `/auth/google/callback`). Does **not** cascade `blocked_by_failure` to downstream stages.
  - `blocked_by_failure` — Downstream pipeline stage paused because its parent stage entered `failed`, `timed_out`, or `cancelled`.
  - `starting` — `alarm()` is currently provisioning the Colab runtime (`create_runtime` + bootstrap `execute_code`).
  - `running` — Detached `colab_runner.py` is executing inside Colab VM.
  - `cancelling` — ONLY used when the user cancels a job that is currently `starting` with `runtime_name IS NULL` (in-flight `create_runtime`). `job_secret_hash` is immediately set to `NULL`.
- **Terminal States:** `completed`, `failed`, `timed_out`, `cancelled`.
  - **Strict Webhook Guard:** Incoming Colab webhooks (`POST /api/jobs/:id/webhook`) and token requests (`POST /api/jobs/:id/tokens`) require a matching `X-Job-Secret` against `job_secret_hash` AND `status IN ('starting', 'running')`. Once a job enters `cancelling` or any terminal state, `job_secret_hash` is set to `NULL` immediately so stray runners receive `401 Unauthorized` and exit cleanly.

### 6.2 `job_secret` Provision-Time Lifecycle
- `submit_colab_job` and `control_job("resume")` leave `job_secret_hash = NULL`.
- Inside `alarm()` Step 3 (provision), **after** `create_runtime` succeeds and **right before** `execute_code`, the DO generates a fresh 32-byte random `job_secret` in memory, writes `job_secret_hash = sha256(job_secret)` to SQLite, embeds the in-memory `job_secret` inside the base64-encoded bootstrap payload, and discards it when `alarm()` returns. Plaintext `job_secret` is **never** stored in SQLite.

### 6.3 `runtime_cleanup_state` & Pool Occupancy
- **Pool Occupancy Query (Prevents Double-GPU Over-Provisioning):**
  A pool slot (`gpu` or `cpu`) is occupied by any job matching:
  `status IN ('starting', 'running', 'cancelling') OR runtime_cleanup_state IN ('active', 'pending_delete')`.
  Thus a 2nd GPU can NEVER be provisioned while a 1st GPU is still awaiting `delete_runtime`.
- **`runtime_cleanup_state` Transitions:**
  - `none`: No runtime created yet.
  - `active`: `create_runtime` returned `runtime_name`.
  - `pending_delete`: Job reached a terminal state while having `runtime_name`. Retried in `alarm()` Step 1 with exponential backoff (`30s → 60s → 120s → 300s → 600s` via `cleanup_attempts` & `next_cleanup_at`).
    - **`404` / `NOT_FOUND` from `delete_runtime`:** Treated immediately as `runtime_cleanup_state = 'deleted'` (Colab already reclaimed VM).
    - **`invalid_grant` (OAuth expired) during `delete_runtime`:** Do **not** increment `cleanup_attempts`! Mark `oauth_tokens.auth_state = 'expired'`, send urgent debounced Telegram re-auth alert noting the active runtime name, and pause `pending_delete` retries until `/auth/google/callback` flips `auth_state = 'valid'` and immediately triggers `recomputeNextAlarm()`.
    - **Ambiguous 5xx:** Verify against `list_runtimes()` before retrying; if absent, mark `deleted`.
  - `deleted`: Confirmed deleted.
  - `leaked_alerted`: After 5 consecutive non-auth failures where the runtime still appears in `list_runtimes()`, mark `leaked_alerted` and push a high-priority Telegram alert with exact `runtime_name` so the user can kill it manually in Colab UI.

### 6.4 Zombie GPU, Mid-Provision Cancel & Isolate Crash Defenses
1. **Cancellation Transition Rules (`control_job("cancel")` & `Stop All GPUs`):**
   - If `status IN ('queued', 'awaiting_auth', 'blocked_by_failure')`: immediately `status = 'cancelled'`, `finished_at = now`, `job_secret_hash = NULL`, `tg_notify_pending = (telegram_message_id IS NOT NULL ? 1 : 0)`.
   - If `status = 'running'` OR (`status = 'starting' AND runtime_name IS NOT NULL`): immediately `status = 'cancelled'`, `finished_at = now`, `job_secret_hash = NULL`, `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now`, `tg_notify_pending = 1`. (No `cancelling` spin!)
   - If `status = 'starting' AND runtime_name IS NULL`: set `status = 'cancelling'`, `job_secret_hash = NULL`, `tg_notify_pending = 1`.
2. **Mid-Provision Cancel Race:** Immediately after `await create_runtime(...)` returns `runtime_name`, `alarm()` synchronously re-reads `status` from SQLite *before* calling `execute_code`. If `status IN ('cancelling', 'cancelled')`, `alarm()` records `runtime_name`, sets `status = 'cancelled'`, `finished_at = now`, `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now`, skips `execute_code`, and triggers teardown.
3. **DO Crash Mid-`starting` (Both `runtime_name IS NULL` and `runtime_name IS NOT NULL`):**
   - Before calling `create_runtime`, `alarm()` commits `status = 'starting'`, `provision_started_at = now`, `provision_attempts += 1`.
   - `alarm()` Step 2 monitors **ALL** `status = 'starting'` jobs where `now - provision_started_at > 90_000`:
     - If `runtime_name IS NULL`:
       - If `provision_attempts < 3`: reset `status = 'queued'`, `next_provision_at = now + 15_000 * provision_attempts` (keeping the **exact same `request_id`** for idempotent Colab retry).
       - If `provision_attempts >= 3`: mark `status = 'failed'`, `finished_at = now`, `error_msg = "Provision gagal 3x (Colab timeout/DO restart)"`, cascade `blocked_by_failure`, set `tg_notify_pending = 1`, and check `list_runtimes()` to alert if any unowned runtime exists.
     - If `runtime_name IS NOT NULL` (DO crashed between `create_runtime` and `execute_code`, or `execute_code` threw): immediately mark `status = 'failed'`, `finished_at = now`, `job_secret_hash = NULL`, `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now`, cascade `blocked_by_failure`, set `tg_notify_pending = 1`.
   - Synchronous `execute_code` error during provision performs the exact same immediate `failed` + `pending_delete` transition.
4. **DO Crash Mid-`cancelling` (`status = 'cancelling' AND runtime_name IS NULL`):**
   - Monitored at `provision_started_at + 90_000` (giving any live in-flight `create_runtime` time to run its post-await check).
   - If still `cancelling` after 90s: call `list_runtimes()`. If any runtime exists that is not tracked by another active/pending job in DO SQLite, send a high-priority Telegram alert listing the unowned `runtime_name` (never blindly deleting a user's manual browser Colab notebook), then transition to `status = 'cancelled'`, `finished_at = now`, `tg_notify_pending = 1`.
5. **Retryable `create_runtime` Errors (`DEADLINE_EXCEEDED`, `429`, `5xx`, network timeout):**
   - If `provision_attempts < 3`: reset `status = 'queued'`, `next_provision_at = now + 15_000 * provision_attempts` (keeping same `request_id`).
   - If `provision_attempts >= 3`: mark `status = 'failed'`, cascade `blocked_by_failure`, set `tg_notify_pending = 1`.

### 6.5 Pipeline Dependency Cascade, `Stop All GPUs`, & Partial Resume
- **Submission (`stages: [...]`, max 5 stages):** All stages inserted in one `transactionSync`. Stage 0 gets `depends_on_job_id = NULL`; Stage `i` gets `depends_on_job_id = stage[i-1].id` and defaults `drive_input = "$PREV_OUTPUT"` if omitted. If `oauth_tokens.auth_state = 'expired'`, Stage 0 starts as `awaiting_auth` (downstream stages stay `queued` waiting on parent) and the response surfaces an immediate re-auth warning.
- **Eligible Query:** A `queued` job is eligible to provision ONLY IF:
  1. `oauth_tokens.auth_state = 'valid'`,
  2. `next_provision_at IS NULL OR next_provision_at <= now`,
  3. Pool occupancy (`status IN ('starting','running','cancelling') OR runtime_cleanup_state IN ('active','pending_delete')`) `< cap`, AND
  4. `depends_on_job_id IS NULL` OR parent job has `status = 'completed'`.
- **Stage Transition:** When Stage `i` completes, `recomputeNextAlarm()` schedules `+250 ms` to provision Stage `i+1` (resolving `$PREV_OUTPUT` to Stage `i`'s `drive_output_folder_id`).
- **Failure / Cancel Cascade:** Whenever Stage `i` transitions to `failed`, `timed_out`, or `cancelled`, ALL downstream stages (`pipeline_id = job.pipeline_id AND stage_index > job.stage_index AND status IN ('queued', 'awaiting_auth')`) atomically transition to `blocked_by_failure`.
- **`Stop All GPUs`:** Cancels all `starting`, `running`, `queued`, and `awaiting_auth` root/active jobs per Section 6.4 #1; for any pipeline whose active/root stage is cancelled, never-started downstream stages are marked `blocked_by_failure` (preserving clean partial resume later!).
- **Partial Resume (`control_job(job_id, action: "resume")`):**
  - Rejects if `status NOT IN ('failed', 'timed_out', 'cancelled')`.
  - Rejects if `runtime_cleanup_state NOT IN ('none', 'deleted')` (asks user to wait a few seconds for teardown).
  - Rejects if `depends_on_job_id IS NOT NULL` and parent job `status != 'completed'` (instructs user to resume the failed parent stage first!).
  - Generates a fresh `request_id` (UUID), sets `job_secret_hash = NULL`, `resume_from_checkpoint = 1`, `provision_attempts = 0`, `next_provision_at = NULL`, `status = (auth_state === 'valid' ? 'queued' : 'awaiting_auth')`, clears `error_msg`, sets `tg_notify_pending = 1`, **preserves `drive_output_folder_id`** (if `NULL` because prior attempt failed before folder creation, `alarm()` creates it fresh and runner starts cleanly from item 0), and unblocks downstream `blocked_by_failure` stages back to `queued`.

### 6.6 Deterministic `recomputeNextAlarm()` & Strict `alarm()` Execution Order
Every state change (enqueue, webhook, cancel, OAuth callback, and end of every `alarm()`) calls `recomputeNextAlarm()`, which computes `nextAt = min(...)` over all active obligations:
1. **Pending Teardown (when `auth_state = 'valid'`):** `min(next_cleanup_at)` over `runtime_cleanup_state = 'pending_delete'`. *(Paused when `auth_state = 'expired'` to prevent spin loops; resumed instantly by `/auth/google/callback`.)*
2. **Stuck `starting` / `cancelling` Watchdog:** `min(provision_started_at + 90_000)` over `status IN ('starting', 'cancelling')`.
3. **Running Watchdogs:** Over `status = 'running'`:
   - Hard deadline: `started_at + max_runtime_sec * 1000`.
   - Startup grace (when `last_heartbeat_at IS NULL`): `started_at + 180_000` (3 min).
   - Running heartbeat (when `last_heartbeat_at IS NOT NULL`): `last_heartbeat_at + 600_000` (10 min).
4. **Eligible Provisioning (when `auth_state = 'valid'` and pool has free slot):** `max(now + 250, min(coalesce(next_provision_at, now + 250)))` over eligible `queued` jobs.
5. **Pending Telegram Card / Photo Deliveries:**
   - `max(now + 250, tg_rate_limited_until, min(coalesce(next_tg_notify_at, now + 250)))` over `tg_notify_pending = 1`.
   - `max(now + 250, tg_rate_limited_until, min(coalesce(next_tg_photo_at, now + 250)))` over `tg_photo_pending = 1`.
6. **Proactive Day-6 OAuth Reminder (Idle-Safe):** If `oauth_tokens` exists with `auth_state = 'valid' AND reauth_warned_at IS NULL`, include `refresh_token_issued_at + 6 * 86_400_000` (1 wake per week even if 0 jobs ran).
7. If **no** obligation exists → call `deleteAlarm()` (**0 idle invocations**).

**Strict Priority Inside `alarm()` (Guarantees <10 ms CPU & <50 Subrequests):**
- **Step 1 (Teardown First):** If `auth_state = 'valid'`, process up to **2** due `pending_delete` jobs (frees GPU quota immediately).
- **Step 2 (Watchdogs):** Check overdue `starting` (>90s), overdue `cancelling` (>90s), overdue `max_runtime_sec`, startup-grace (>3m with no heartbeat), and silent `running` (>10m since last heartbeat) jobs (at most 2 Colab API probes per tick).
  - On silent 10m heartbeat: check `list_runtimes()` first — if absent, mark `failed` + `runtime_cleanup_state = 'deleted'` (`"Colab runtime preempted/terminated"`); if present, attempt a 5s `execute_code` tail of `/tmp/job.log`, mark `timed_out`, set `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now`.
- **Step 3 (Provision AT MOST 1 Job Per Tick):** If `auth_state = 'valid'`, select the single oldest eligible `queued` job fitting its pool cap, run single-flight `ensureDriveFolders()`, create `drive_output_folder_id` if `NULL`, generate in-memory `job_secret` + store `job_secret_hash`, call `create_runtime` (with post-await cancel check) + base64 `execute_code` bootstrap, and upsert its `⚙️ Starting` Telegram card (clearing `tg_notify_pending = 0` so there is no `Antri`→`Starting` flicker!).
- **Step 4 (Pending Telegram Deliveries & Day-6 Reminder):**
  - Process up to **2** due `tg_notify_pending = 1` jobs (e.g., terminal completions, failed jobs, or queued jobs waiting behind a busy GPU). On failure, increment `tg_notify_attempts` with backoff `15s * 2^attempts` (respecting `tg_rate_limited_until`), clearing `tg_notify_pending = 0` after 5 failures (or after 1 plain-text fallback on permanent `400`).
  - Process up to **1** due `tg_photo_pending = 1` job: check Drive file metadata/size (`<= 1_500_000` bytes; if larger or `404`, clear `tg_photo_pending = 0`), stream PNG to Telegram `sendPhoto` (caption ≤ 900 chars), cap at 3 retries (`15s * 2^attempts`).
  - If Day-6 reminder is due, push 1-click HMAC re-auth card to Telegram and set `reauth_warned_at = now`.
- **Step 5 (Reschedule):** Call `recomputeNextAlarm()`.

---

## 7. MCP Tool Surface (8 Anti-Timeout Tools)

Exposed via lightweight custom Streamable HTTP JSON-RPC 2.0 handler:
- **Gemini Chat Route:** `POST /mcp/<MCP_PATH_SECRET>`.
- **CLI / Custom Client Route:** `POST /mcp` with `Authorization: Bearer <MCP_PATH_SECRET>`.
- **Protocol Semantics:** Constant-time secret check (`401` on mismatch); `notifications/*` (no JSON-RPC `id`) → `202 Accepted` empty body; `GET` → `405 Method Not Allowed`; `DELETE` → `204 No Content`; `OPTIONS` → `204` with standard CORS headers.

| # | Tool Name | Latency Target | Purpose & Key Parameters |
| :-: | :--- | :---: | :--- |
| 1 | `list_capabilities` | `<5 ms` | Returns 4-Zone recipes, schemas, wave status, and recommended GPU profiles. Params: `zone?: "media" \| "docs" \| "turats" \| "ai"`, `recipe?: string`. |
| 2 | `list_gpu_profiles` | `<10 ms` (1h cache) | Returns eligible Colab Pro specs from `list_runtime_specs` (falls back to static profile list `cpu`, `cpu_highram`, `t4`, `l4`, `a100` with `stale: true` notice if cache cold & OAuth expired/unreachable). Params: `refresh?: boolean`. |
| 3 | `list_drive_files` | `~300 ms` | Lists files/folders (`trashed = false`) inside `Colab-Hub` areas (`inbox`, `outputs`, `corpora`, `models`, `custom_modules`, or raw Drive folder ID). Params: `area?: string`, `subpath?: string`, `query?: string`, `limit?: number` (default 20, max 50). |
| 4 | `submit_colab_job` | **`<150 ms`** | Unified single-job OR multi-stage `stages: [...]` (max 5 stages) submission. Validates recipe, input size caps (`custom_code <= 64 KB`, `params_json <= 80 KB`, `max_runtime_minutes` clamped `5..360`), `HF_TOKEN` (if `diarize: true` / `needs_hf_token: true`), GPU profile (against cached specs or static fallback), enforces `confirm_high_cost: true` if any stage uses `a100` or `max_runtime_minutes > 120` (returning `isError: false` structured confirmation prompt), inserts SQLite rows atomically (`tg_notify_pending = 1`), calls `recomputeNextAlarm()`, and returns immediately. |
| 5 | `get_job_status` | `<10 ms` | Reads DO SQLite: returns job/pipeline status, queue position, progress %, elapsed time, Drive folder URL, and output file list (**omits `custom_code`** to prevent response bloat). Lists recent 10 jobs + active pool summary if omitted. Params: `job_id?: string`, `pipeline_id?: string`. |
| 6 | `get_job_logs` | `<10 ms` (or ≤5s tail) | Reads last `limit` (default 30) entries from `job_logs`. Optional `live_tail: true` sends a single `execute_code` tail of `/tmp/job.log` wrapped in an `AbortController` **5-second hard timeout**, falling back cleanly to SQLite logs if Colab is busy. Params: `job_id`, `limit?: number`, `live_tail?: boolean`. |
| 7 | `read_job_summary` | `~400 ms` | Fetches `SUMMARY_FOR_GEMINI.md` via `jobs.summary_file_id` using Drive API `Range: bytes=0-65535` (hard cap 64 KB). If job failed without a summary file, returns structured error + last 20 log lines from SQLite. Params: `job_id`. |
| 8 | `control_job` | **`<100 ms`** | Unified job control: `action: "cancel"` (applies Section 6.4 #1, cascades `blocked_by_failure`, schedules async teardown) OR `action: "resume"` (validates parent `completed` & cleanup done, resets to `queued`/`awaiting_auth` with `resume_from_checkpoint = 1`, unblocks downstream `blocked_by_failure` stages). Params: `job_id`, `action: "cancel" \| "resume"`. |

---

## 8. Interactive Telegram Control Center

### 8.1 Webhook Security, Atomic Double-Tap Defense & Length Caps
1. **Strict Auth:** Verify `X-Telegram-Bot-Api-Secret-Token === env.TELEGRAM_WEBHOOK_SECRET` (constant time) AND `chat.id === Number(env.TELEGRAM_CHAT_ID)`. Ignore all other chats silently (`200 OK`).
2. **Never Return `5xx` to Telegram Post-Auth:** Wrap webhook handling in `try/catch` and always return `200 OK` so Telegram never enters retry storms.
3. **Fast Callback Ack & Timeouts:** Always call `answerCallbackQuery` immediately (`<500 ms`; e.g., `"⏳ Memuat..."` for slow Drive/Colab callbacks) and enforce a **4-second `AbortController`** timeout on Drive/Colab calls triggered from buttons.
4. **Atomic Double-Tap Protection:** Every `one_time = 1` token (`quick_run_confirm`, `stop_all_confirm`) MUST consume the row (`DELETE FROM tg_actions WHERE token = ? AND expires_at > ?`) AND execute the DO state mutation inside the **exact same `transactionSync()`** before any `await fetch(...)`. If 0 rows deleted, respond `"Sudah diproses."` and abort—making duplicate GPU submissions impossible.
5. **Strict Message-ID Separation:**
   - Per-job live cards edit ONLY `jobs.telegram_message_id`.
   - The `/menu` dashboard edits ONLY `tg_state['menu_message_id']` (or sends fresh on `/menu` command). Both paths handle `400 message is not modified` (no-op) and `400 message to edit not found` (fallback to `sendMessage` & update stored ID).
6. **64-Byte `callback_data` & Payload Caps:**
   - All inline buttons use `callback_data = "a:<10-char-token>"` (12 bytes).
   - Hard output caps (HTML parse mode, escaped): message text ≤ **4,000 chars**, `sendPhoto` caption ≤ **900 chars**, `answerCallbackQuery` text ≤ **180 chars**, inline button labels ≤ **48 chars**.
   - Expired/consumed tokens answer cleanly: `"Tombol kedaluwarsa. Ketik /menu untuk refresh."`

### 8.2 Live Job Card Lifecycle (1 Message Per Job)
- **While `queued` / `starting` / `running`:** (Debounced ≥ 5s on non-terminal edits)
  ```text
  ⚙️ [45%] OCR Al-Khashaish Jilid 1
  • ID: job_01JXYZ | Recipe: ocr_pdf_to_drive | GPU: L4
  • Status: Halaman 180/400 (Surya + Tashkeel) | Durasi: 4m 12s
  [🔄 Refresh] [📜 Live Log] [🛑 Stop Job]
  ```
- **On `completed`:**
  - `alarm()` edits the job card with final duration, output file list, and buttons `[📂 Buka Drive]` `[📄 Lihat Ringkasan]`.
  - If `preview_chart_file_id` is present (≤ **1.5 MB**), `alarm()` sends a companion `sendPhoto` (keeping `TELEGRAM_BOT_TOKEN` strictly inside Cloudflare).
- **On `failed` / `timed_out` / `cancelled`:**
  - `alarm()` edits card with error reason + `[🔁 Resume dari Checkpoint]` `[📜 Lihat Log Error]` `[📂 Buka Drive]`.
- **Button Reply Behavior (Never Clobbers Job Card):**
  - `[📄 Lihat Ringkasan]`: Fetches `SUMMARY_FOR_GEMINI.md` via `Range: bytes=0-8191`, HTML-escapes, truncates to **≤ 3,500 chars** (adding `"... (dipotong — baca penuh di Drive)"`), and sends a **new reply message**.
  - `[📜 Live Log]` / `[📜 Lihat Log Error]`: Fetches last logs (optional 4s `live_tail` if `running`) and sends a **new reply message** in `<pre>` (≤ 3,500 chars).

### 8.3 Persistent `/menu` Dashboard & Slash Commands
Registered via `POST /admin/telegram/setup` (`Authorization: Bearer <ADMIN_SECRET>`):
- `/menu` — Main Control Center card showing live pool status (`GPU: 1/1 | CPU: 0/2`), queued count, Google OAuth token age (`Hari ke-3/7 ✅`), and buttons:
  - `[📊 Job Aktif & Antrian]` — Lists active/queued jobs with per-job `[📜 Log]` / `[🛑 Stop]`.
  - `[📥 Inbox Quick Run]` — Lists latest 10 items (`trashed = false`) in `Drive:/Colab-Hub/inbox/` (tagging folders with `📁`). Tapping an item opens a **1-Tap Confirmation Card** (`quick_run_preview`) with auto-inferred recipe & GPU (`.pdf`/images → `ocr_pdf_to_drive (T4)`, `.mp3/.wav/.m4a/.mp4` → `audio_lecture_pipeline (T4)`, `.csv/.parquet` → `data_crunch (CPU High-RAM)`, `.zip/.bok` → `shamela_bulk_export (CPU)`), plus buttons:
    - `[✅ Konfirmasi Jalankan]` (`quick_run_confirm`, `one_time = 1`)
    - `[⚙️ Ganti GPU/Recipe]` (`quick_run_config` → edits confirmation card to pick Wave 1 recipe & GPU `CPU`/`T4`/`L4`/`A100`, displaying a `⚠️ HIGH COST (A100)` banner when `a100` is selected, then returns to updated `quick_run_preview`)
    - `[❌ Batal]`
  - `[🕒 Riwayat Terakhir]` — Latest 5 terminal jobs with `[📂 Drive]` and `[🔁 Resume]`.
  - `[🔑 Status OAuth & Re-Auth]` — Shows exact token age & 1-click HMAC-signed re-auth URL.
  - `[🚨 STOP ALL GPUs]` — Opens **1-Tap Confirmation Card** (`stop_all_confirm`, `one_time = 1`: `"Yakin matikan semua X job aktif/antrian/tertunda?"` → `[🚨 YA, MATIKAN SEMUA]` `[❌ Batal]`).
- Slash shortcuts: `/status`, `/inbox`, `/stopall`, `/auth`.

---

## 9. 7-Day Personal Gmail OAuth & Ephemeral Token Broker

### 9.1 Secure OAuth Flow (No `ADMIN_SECRET` in URLs + Full CSRF Protection)
1. **Triggering Re-Auth (`POST /admin/telegram/setup` or `POST /admin/auth-link`):**
   - Protected via `Authorization: Bearer <ADMIN_SECRET>` (never passed in browser URL query strings!).
   - Generates a 1-click HMAC-SHA256 signed URL `GET /auth/google?exp=<ts>&sig=<hmac>` (60-min TTL) and delivers it directly to the user's Telegram chat (or JSON response for initial CLI setup).
2. **`GET /auth/google` (Start OAuth):**
   - Verifies `exp` + `sig` in constant time.
   - Generates a 32-byte random `state`, stores it in `tg_actions` (`action_type = 'oauth_state'`, `one_time = 1`, 10-min TTL), sets `Set-Cookie: __Host-oauth_state=<state>; HttpOnly; Secure; SameSite=Lax; Path=/auth/google/callback; Max-Age=600`, and redirects to Google OAuth (`access_type=offline&prompt=consent`, scopes `colaboratory` + `drive`, `&state=<state>`).
3. **`GET /auth/google/callback` (CSRF-Hardened Exchange):**
   - Verifies `query.state` matches `__Host-oauth_state` cookie (constant time) AND atomically deletes the unexpired `oauth_state` row in `tg_actions`; rejects with `403 Forbidden` otherwise.
   - Exchanges `code` with Google, verifies **both** `refresh_token` is present AND granted scopes include both `colaboratory` and `drive` (returning an actionable HTML error page if user unchecked a scope on Google's granular consent screen).
   - Saves `oauth_tokens` with `auth_state = 'valid'`, `refresh_token_issued_at = now`, clears `reauth_warned_at` & `reauth_alerted_at`.
   - Promotes all `awaiting_auth` jobs back to `queued`, calls `recomputeNextAlarm()` (immediately resuming both paused `pending_delete` teardowns and queued jobs!), and sends a Telegram confirmation message.
4. **Proactive Day-6 Warning (Idle-Safe):**
   - Scheduled directly inside `recomputeNextAlarm()` at `refresh_token_issued_at + 6 days` so it fires even if 0 jobs ran all week.
5. **Reactive `invalid_grant` Pause & Mid-Job Rescue:**
   - **During Provisioning (`alarm()`):** Marks `auth_state = 'expired'`, moves job to `awaiting_auth`, sends ONE debounced Telegram re-auth alert (`reauth_alerted_at`, 1-hour debounce).
   - **During Active Long Job (`POST /api/jobs/:id/tokens`):** Returns **HTTP `503 Service Unavailable`** `{ error: "google_reauth_required", retry_after_sec: 30 }` (distinct from `401 Unauthorized`!), updates `jobs.last_heartbeat_at = now` and `progress_msg = "⏸️ Menunggu Re-Auth Google (klik link di Telegram)"`, and triggers the debounced Telegram alert. `colab_runner.py` retries every 30s (up to `min(15 min, remaining_runtime)`) while its heartbeat stays fresh—finishing the Drive upload automatically once the user taps the Telegram link!

### 9.2 Per-Job Ephemeral Token Broker (`POST /api/jobs/:id/tokens`)
- Authenticated with `X-Job-Secret` (SHA-256 compared against `jobs.job_secret_hash`; returns `401` if invalid/revoked).
- On every authenticated call, refreshes `jobs.last_heartbeat_at = now`.
- Returns `drive_access_token` (~55–60 min TTL), plus `hf_token` (ONLY if `needs_hf_token = 1`) and `shamela_mcp_url`/`shamela_mcp_token` (ONLY if `needs_shamela_creds = 1`).
- **Never returns:** `refresh_token`, `TELEGRAM_BOT_TOKEN`, `MCP_PATH_SECRET`, `ADMIN_SECRET`, `TELEGRAM_WEBHOOK_SECRET`, `GITHUB_TOKEN`.

---

## 10. Colab Runner & Drive Contracts (`runner/colab_runner.py`, `recipes/*.py`)

1. **Base64-Safe Detached Bootstrap (`execute_code`):**
   - Worker base64-encodes UTF-8 `job_config` JSON (zero escaping bugs for Arabic/LaTeX/`custom_code`) and sends a ~25-line bootstrap that decodes `/tmp/job_config.json`.
   - If `GITHUB_TOKEN` is configured (private repo), bootstrap downloads **both** `colab_runner.py` and `recipes/<recipe>.py` (+ constraints) using an in-memory variable `_gh_tok`, immediately executes `del _gh_tok` (never writing `GITHUB_TOKEN` to disk), and spawns `subprocess.Popen(["python3", "/tmp/colab_runner.py"], start_new_session=True, ...)` returning `<1s`.
   - `colab_runner.py` loads `/tmp/job_config.json` into memory and immediately `os.unlink("/tmp/job_config.json")` (keeping `job_secret` strictly inside the runner process, never exposed to `custom_script` env vars or `/tmp`).
2. **Drive Folders Single-Flight & Self-Healing Cache:**
   - Inside `JobOrchestratorDO`, `ensureDriveFolders()` uses an in-memory single-flight promise to prevent concurrent cold-start duplicate folder creation, queries with `and trashed = false`, and evicts/re-creates any cached `folder_id` that returns `404` or `trashed: true`.
   - **Input Resolution Contract:** Worker resolves ONLY `$PREV_OUTPUT` (to parent `drive_output_folder_id`) and extracts IDs from pasted `drive.google.com` URLs. `colab_runner.py` resolves relative paths (`inbox/...`, `corpora/...`) via `drive_folder_ids` (`trashed = false`), inspects `mimeType` via `files.get`, downloads single files or folder children into `/tmp/job_input/`, and fails fast cleanly if missing or an unsupported native Google Doc.
3. **Isolated Python Environments (`uv venv`):**
   - Installs `uv` (~2s) and creates a per-recipe isolated venv (`--system-site-packages` for PyTorch/CUDA recipes so pre-installed CUDA PyTorch is reused in 0s; fully isolated `uv venv` with pinned tested constraints for conflict-prone stacks like `camel-tools`/`kraken`).
4. **Duplicate-Safe Atomic 5 TB Drive Cache Sync (`.tar.zst` + `appProperties.sha256`):**
   - Syncs named cache bundles from `Drive:/Colab-Hub/cache/<bundle>.tar.zst` directly to local NVMe `/tmp/lab_cache/` via Drive API v3 (~150–300 MB/s), setting `HF_HOME=/tmp/lab_cache/hf` and `CAMEL_TOOLS_DATA=/tmp/lab_cache/camel`.
   - **No Duplicate / Desync Race:**
     - Uploads as unique `<bundle>.<job_id>.tar.zst.tmp` with Drive metadata `appProperties: { sha256: "<hex>" }` (single atomic object—no separate `.sha256` file to desync!).
     - Renames to `<bundle>.tar.zst`, then queries all files named `<bundle>.tar.zst` (`trashed = false`) in `cache_folder_id` and deletes all older duplicates (`id != new_file_id`).
     - On download, queries `orderBy=modifiedTime desc&pageSize=1` and verifies against `appProperties.sha256`; if verification or `zstd` extraction fails, deletes the corrupt archive and performs a clean re-download.
5. **Custom User Modules:** Downloads `Drive:/Colab-Hub/custom_modules/*.py` into `/tmp/custom_modules/` and prepends to `PYTHONPATH`.
6. **Daemon Heartbeat Thread, Pure-SQLite Webhooks & Checkpointing:**
   - Immediately upon launch (~2s, **before** `uv` install or cache download), `colab_runner.py` sends a `started` heartbeat webhook so cold starts never trip the 3-minute startup grace watchdog.
   - Spawns a dedicated background daemon thread sending lightweight heartbeats every **180 seconds** while monitoring the recipe subprocess PID (so heavy CUDA batches or multi-GB downloads never trigger a 10-minute false kill).
   - If any webhook or token call returns **`401 Unauthorized`** (revoked secret = cancelled/timed out), `colab_runner.py` terminates the child process and exits cleanly. If `/api/jobs/:id/tokens` returns **`503 { error: "google_reauth_required" }`**, it pauses in the 30s retry loop (up to `min(15 min, remaining_runtime)`).
   - Writes `_checkpoint.json` to the job's Drive output folder after each batch (missing `_checkpoint.json` on resume starts cleanly from item 0).
   - Uploads all `/tmp/job_output/` files via Drive API v3 resumable uploads (auto-refreshing Drive token every 45 min), writes `SUMMARY_FOR_GEMINI.md` (≤ 64 KB), optional `report.pdf`, optional `preview_chart.png` (≤ 1.5 MB), and posts the final `completed` webhook.
   - **Pure-SQLite Terminal Webhook (`POST /api/jobs/:id/webhook`):** Atomically records terminal status, revokes `job_secret_hash = NULL`, sets `runtime_cleanup_state = 'pending_delete'`, `next_cleanup_at = now + 2000` (2s grace for clean runner exit), `tg_notify_pending = 1`, `tg_photo_pending = (preview_chart_file_id ? 1 : 0)`, schedules `recomputeNextAlarm()`, and returns `200 OK` in `<50 ms` (0 subrequests!).
7. **Official Shamela MCP Polite Mode & Fail-Fast Probe (`shamela_bulk_export`):**
   - For `source: "shamela_mcp"`, executes a **3-second probe** on the first request; on `401`/`403`/Cloudflare block, aborts immediately recommending `source: "openiti"` or `source: "drive_dump"`.
   - Otherwise enforces `concurrency = 1`, jittered `1.0–1.5s` delay, exponential backoff on `429`/`5xx`, and safe default `max_pages = 300`.

---

## 11. Secrets & Configuration

### Cloudflare Worker Secrets (`wrangler secret put`)
| Secret | Required | Purpose |
| :--- | :---: | :--- |
| `MCP_PATH_SECRET` | Yes | 32-byte URL-safe secret protecting `/mcp/<secret>` and Bearer `/mcp`. |
| `ADMIN_SECRET` | Yes | Bearer secret for `/admin/telegram/setup`, `/admin/auth-link`, and signing 1-click HMAC Telegram re-auth URLs (never placed in browser URLs). |
| `GOOGLE_CLIENT_ID` | Yes | Google Cloud OAuth 2.0 Web Application client ID (Colab + Drive APIs enabled). |
| `GOOGLE_CLIENT_SECRET` | Yes | Google Cloud OAuth 2.0 client secret. |
| `TELEGRAM_BOT_TOKEN` | Yes | Telegram Bot API token (strictly stays inside Cloudflare). |
| `TELEGRAM_CHAT_ID` | Yes | Owner's numeric Telegram chat ID (hard-locked for webhook & notifications). |
| `TELEGRAM_WEBHOOK_SECRET` | Yes | Random secret verified via `X-Telegram-Bot-Api-Secret-Token` on `/api/telegram/webhook`. |
| `HF_TOKEN` | Optional | HuggingFace token for `pyannote` diarization and gated models (brokered only when `needs_hf_token = 1`). |
| `SHAMELA_MCP_URL` | Optional | Official Shamela MCP URL (brokered only to `shamela_bulk_export`). |
| `SHAMELA_MCP_TOKEN` | Optional | Optional Bearer token for Shamela MCP if required. |
| `GITHUB_TOKEN` | Optional | Required only if the GitHub recipes repo is private (used only in-memory inside bootstrap). |

### Environment Variables (`wrangler.jsonc`)
- `RECIPE_REPO_RAW_URL` — Pinned GitHub raw base URL for `runner/colab_runner.py` and `recipes/*.py`.
- `MAX_CONCURRENT_GPU` — Default `"1"`.
- `MAX_CONCURRENT_CPU` — Default `"2"`.
- `DEFAULT_MAX_RUNTIME_MINUTES` — Default `"90"` (hard cap `"360"`).
- `CACHE_HF_TO_DRIVE` — Default `"true"` (leverages user's 5 TB Drive).

---

## 12. Cloudflare Free Plan CPU & Subrequest Budget

| Operation | Active CPU (est.) | Subrequests | Ceiling Safety |
| :--- | :---: | :---: | :--- |
| `POST /mcp/:secret` (`submit_colab_job` — single or pipeline) | ~1.2 ms | 0–1 | <15% CPU, <2% subreq |
| `POST /mcp/:secret` (`get_job_status` / `control_job`) | ~0.8 ms | 0 | <10% CPU, 0 subreq |
| `POST /mcp/:secret` (`read_job_summary` via `Range` 64 KB) | ~1.0 ms | 1–2 | <15% CPU, <4% subreq |
| `POST /api/jobs/:id/webhook` (progress OR terminal — pure SQLite!) | ~0.8 ms | **0** | <10% CPU, **0% subreq** |
| `POST /api/jobs/:id/tokens` (cached Drive token + HB refresh) | ~0.8 ms | 0–1 | <10% CPU, <2% subreq |
| `POST /api/telegram/webhook` (`/menu`, confirm, cancel, summary) | ~1.2 ms | 1–3 | <15% CPU, <6% subreq |
| `DO alarm()` (provision max 1 job + Drive folder + TG card) | ~2.5 ms | 4–7 | <30% CPU, <14% subreq |
| `DO alarm()` (teardown + terminal TG card + `sendPhoto` ≤1.5 MB) | ~2.5 ms | 3–5 | <30% CPU, <10% subreq |
| `DO alarm()` (idle state: only 1 wake on Day-6 OAuth reminder) | ~0.5 ms | 1/week | ~0% daily quota |

All operations remain comfortably inside Cloudflare Workers Free Plan ceilings (**10 ms active CPU**, **50 subrequests**, **128 MB RAM**, **100k req/day**, **1 GB DO SQLite**).

---

## 13. Builder Boundaries & Decisions

### Locked Architectural Decisions
1. **4-Home separation + unified `Drive:/Colab-Hub/` (5 TB)** with duplicate-safe atomic `.tar.zst` (`appProperties.sha256`) Drive API v3 cache sync and single-flight `ensureDriveFolders()` with `404`/trashed auto-eviction.
2. **8-tool anti-timeout MCP surface** (`<150 ms` writes, `<500 ms` reads, Streamable HTTP `202`/`405`/`204` compliance) with `stages: [...]` multi-stage CPU→GPU pipelines and `confirm_high_cost` guardrail (`a100` or `>120m`).
3. **Provision-time `job_secret` generation** + base64 bootstrap + pure-SQLite terminal webhook (`0` subrequests, 2s exit grace) + deterministic `recomputeNextAlarm()` with bounded backoff on every retry (`next_provision_at`, `next_cleanup_at`, `next_tg_notify_at`, `next_tg_photo_at`).
4. **Full zombie-GPU & crash defenses:** Pool occupancy includes `pending_delete`; post-`create_runtime` cancel check; 90s watchdog covers ALL `starting` & `cancelling` rows; immediate `started` heartbeat + 180s daemon heartbeat thread; `delete_runtime` `404` → `deleted`; `invalid_grant` pauses teardown until re-auth.
5. **Interactive Telegram Control Center:** Secret header + owner `chat_id` lock, atomic `transactionSync()` double-tap prevention on `one_time` tokens, strict `telegram_message_id` vs `menu_message_id` separation, full `[⚙️ Ganti GPU/Recipe]` & `[📄 Lihat Ringkasan]` reply flows, and ≤ 1.5 MB `sendPhoto` previews.
6. **Hardened 7-day Gmail OAuth:** No `ADMIN_SECRET` in URLs; CSRF `state` + `__Host-oauth_state` cookie + scope/refresh-token check on `/auth/google/callback`; idle-safe Day-6 scheduled alarm; HTTP `503 google_reauth_required` mid-job rescue loop with live heartbeat refresh.
7. **Official Shamela MCP polite mode:** `concurrency=1`, `1.0–1.5s` delay, 300-page default cap, 3s fail-fast probe on `401`/`403` + OpenITI / Drive dump fallback.

### Left to the Builder (Implementation Phase)
- Exact TypeScript directory layout (`src/mcp/`, `src/do/`, `src/colab/`, `src/drive/`, `src/telegram/`, `src/auth/`, `src/recipes/`, `runner/`, `recipes/`).
- Exact `list_runtime_specs` alias-mapping heuristic (`cpu`, `cpu_highram`, `t4`, `l4`, `a100`) matching live Colab API responses.
- Exact HTML-escaping helper for Arabic/RTL/underscore filenames in Telegram messages.
- Exact pinned Python constraint files per Wave 1 recipe (`uv` venv specs) and comprehensive unit/integration test suite (Vitest + Cloudflare Workers pool / mocks for Colab MCP, Drive API v3, Telegram Bot API, CSRF OAuth, `job_secret` provision-time lifecycle, mid-job HTTP 503 OAuth rescue, pipeline cascades/resume, double-tap Telegram tokens, cancel races, and `recomputeNextAlarm()`).
- Step-by-step deployment & setup guide (`README.md`) covering Google Cloud OAuth, `wrangler secret put`, `POST /admin/telegram/setup`, Day-0 `bootstrap_hub`, and connecting Gemini Chat.
