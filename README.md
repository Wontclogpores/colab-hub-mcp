# Colab-Hub: Cloudflare–Colab Async MCP Orchestrator & Interactive Control Center

[![Cloudflare Workers Free Plan](https://img.shields.io/badge/Cloudflare%20Workers-Free%20Plan%20(%240%2Fmo)-F38020?logo=cloudflare&logoColor=white)](https://workers.cloudflare.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-44%20TS%20%2B%2011%20Py%20Passing-22C55E)](#verifikasi--pengujian-lokal)

**Colab-Hub** adalah server **Remote Streamable HTTP MCP** pribadi (**\$0/bulan di Cloudflare Workers Free Plan**) yang mengubah **Google Colab Pro** (CPU / T4 / L4 / A100) menjadi mesin komputasi asinkron jarak jauh yang dikendalikan langsung dari **Gemini Chat**, dengan **Google Drive 5 TB (`Drive:/Colab-Hub/`)** sebagai gudang input/output & cache persisten, serta **Telegram** sebagai **Interactive Control Center** secara *real-time*.

---

## Mengapa Colab-Hub?

Gemini Chat sangat kuat untuk penalaran dan sintesis, tetapi membentur batas fisik ketika harus:
- Menjalankan model spesialis CUDA GPU (OCR kitab Arab/manuskrip via `Surya`/`Marker`/`Kraken`, transkripsi kajian panjang via `Faster-Whisper` + `Demucs` + `Pyannote`, fonetik akustik `Parselmouth`/Praat, morfologi Arab klasik `CAMeL Tools`/`CAMeLBERT-CA`, prosodi `ByT5`, restorasi video `CodeFormer`/`Real-ESRGAN`, hingga fine-tuning `Unsloth` QLoRA).
- Menggunakan bandwidth datacenter & binary sistem (`yt-dlp`, `aria2c`, `XeLaTeX`/`Typst`, `DuckDB`/`Polars`, `.apkg` Anki).
- Menjalankan job berdurasi menit hingga berjam-jam tanpa menyebabkan timeout pada MCP Gemini Chat atau kebocoran Compute Units (CU) Colab Pro.

---

## Arsitektur "4 Rumah"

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
│  RUMAH 1: Cloudflare Worker (Free Plan, ~41 KiB gzip, <3 ms CPU/req)        │
│   • 8-Tool Streamable HTTP MCP Router   • CSRF-Hardened Google OAuth (7d)   │
│   • SQLite Durable Object ("owner")     • Ephemeral Token Broker (503/401)  │
│   • Deterministic recomputeNextAlarm()  • Pure-SQLite Colab Webhooks (0 sr) │
└───────────────────┬───────────────────────────────────────┬─────────────────┘
                    │ JSON-RPC (0 ms CPU wait)              │ HTTPS Raw Fetch
                    ▼                                       ▼
┌─────────────────────────────────────────┐   ┌───────────────────────────────┐
│  RUMAH 3: Google Colab Pro VM (Ephemeral)│  │ RUMAH 2: GitHub Recipe Repo   │
│   1. create_runtime (idempotent UUID)   │◄──┤  • runner/colab_runner.py     │
│   2. execute_code (base64 bootstrap)    │   │  • recipes/*.py (pinned deps) │
│   3. Detached runner + 180s daemon HB + │   │  (Tambah recipe = 0 redeploy!)│
│      isolated `uv venv` per recipe      │   └───────────────────────────────┘
│   4. delete_runtime (guaranteed cleanup)│
└───────────────────┬─────────────────────┘
                    │ Direct Drive API v3 (~150–300 MB/s)
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  RUMAH 4: Google Drive 5 TB (`Drive:/Colab-Hub/`)                           │
│   ├── inbox/           ← Dropzone tunggal (PDF, audio, scan, dataset, dump) │
│   ├── outputs/         ← `<YYYY-MM-DD>_<slug>_<id>/` (Summary+PDF+PNG+HTML) │
│   ├── cache/           ← Bundle `.tar.zst` atomik (`appProperties.sha256`)  │
│   ├── corpora/         ← OpenITI (2H–9H), dump Shamela, Arudh-Syair, audio  │
│   ├── models/          ← Model hasil fine-tuning (ByT5 / Unsloth LoRA)      │
│   └── custom_modules/  ← Skrip utilitas Python pribadi (otomatis PYTHONPATH)│
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Peta Kemampuan 4 Zona (`Colab-Hub`)

| Zona | Recipe | Wave | Default Profile | Ringkasan Kemampuan |
| :--- | :--- | :-: | :--- | :--- |
| **Zona 1: Media, Audio & Restorasi GPU** | `download_to_drive` | **W1** | `cpu` | Unduh cepat `yt-dlp` / `aria2c` (YouTube, Archive.org, Waqfeya) langsung ke Drive. |
| | `audio_lecture_pipeline` | **W1** | `t4` / `l4` | `Faster-Whisper large-v3-turbo` + opsional `Demucs`, `Pyannote` (`HF_TOKEN`), `.srt`, Anki `.apkg`. |
| | `media_restore_upscale` | W2 | `l4` / `a100` | `CodeFormer`, `Real-ESRGAN`, `RIFE` + pratinjau before/after `preview_chart.png`. |
| **Zona 2: Dokumen, OCR, Penerbitan & Data** | `ocr_pdf_to_drive` | **W1** | `t4` / `l4` | `Surya`/`Marker` (PDF Arab/RTL) + `Kraken` (manuskrip — Meja D) + checkpoint per file. |
| | `publish_document` | W2 | `cpu` | Typesetting Arab RTL kualitas cetak (`XeLaTeX`, `Typst`, `Pandoc`). |
| | `data_crunch` | W2 | `cpu_highram` | Analitik CSV/Parquet multi-GB (`DuckDB`, `Polars`, `matplotlib`). |
| **Zona 3: Riset Arab & Turats** | `shamela_bulk_export` | **W1** | `cpu` (`t4` embed) | Tarik sopan Shamela MCP (`c=1`, jeda 1,0–1,5s, probe 3s, cap 300 hal) + `openiti` / `drive_dump` menjaga `[ج X / ص Y]`. |
| | `lab_morphology_semantics` | W2 | `t4` / `l4` | **Meja A:** `CAMeL Tools`, `CAMeLBERT-CA`, `Stanza`, `bge-m3` + FAISS (evolusi semantik 2H–9H). |
| | `lab_acoustic_phonetics` | W2 | `t4` | **Meja B:** `Parselmouth` (Praat), `Librosa`, `Wav2Vec2-XLSR-Arabic` ($F_1$–$F_3$, mad/harakah, VOT, `.TextGrid`). |
| | `lab_arudh_stylometry` | W2 | `t4` / `l4` | **Meja C:** `ByT5` taqti' `'arudhi` + `scikit-learn` stilometri (`tahqiq al-nisbah`). |
| **Zona 4: Training AI & Eksperimen Terbuka** | `bootstrap_hub` | **W1** | `cpu` / `t4` | Setup Hari-0: verifikasi struktur `Drive:/Colab-Hub/`, cache inti, & metadata OpenITI. |
| | `custom_script` | **W1** | Semua | Escape hatch Python bebas (≤ 64 KB) dengan env bersih tanpa secret Worker. |
| | `finetune_model` | W2 | `l4` / `a100` | Fine-tuning `Unsloth` QLoRA / `ByT5` tersimpan langsung ke `Drive:/Colab-Hub/models/`. |

---

## Indeks Dokumentasi Lengkap

| Dokumen | Isi |
| :--- | :--- |
| **[docs/SETUP.md](docs/SETUP.md)** | Panduan setup & deploy lengkap dari nol (GitHub, Google Cloud OAuth, BotFather, `wrangler secret put`, `wrangler deploy`, setup Telegram 1-klik, koneksi Gemini Chat, dan troubleshooting). |
| **[docs/USAGE.md](docs/USAGE.md)** | Panduan pemakaian sehari-hari, contoh prompt Gemini Chat per Zona, alur pipeline CPU→GPU, panduan Telegram Control Center (`/menu`, Quick Run, Stop All GPUs), siklus OAuth 7 hari, & checkpoint resume. |
| **[docs/MCP_API.md](docs/MCP_API.md)** | Referensi teknis lengkap 8 MCP tool (parameter, SLA latensi, guardrail `confirm_high_cost`), protokol Streamable HTTP, dan seluruh endpoint HTTP/webhook Worker. |
| **[docs/RECIPES.md](docs/RECIPES.md)** | Referensi developer untuk 6 recipe Wave 1, kontrak `RecipeContext`, cache `.tar.zst` atomik, dan cara menambah recipe Wave 2 / pribadi tanpa redeploy Worker. |
| **[Design Spec v2.1](docs/superpowers/specs/2026-12-01-cloudflare-colab-mcp-design.md)** | Spesifikasi arsitektur lengkap pasca-audit adversarial (skema 8 tabel SQLite DO, state machine, pertahanan anti-zombie GPU, dan anggaran Free Plan). |
| **[Wave 1 Implementation Plan](docs/superpowers/plans/2026-12-01-colab-hub-wave1.md)** | Rencana implementasi TDD 9 task yang menjadi dasar kode Wave 1. |

---

## Quickstart Ringkas

```bash
# 1. Pasang dependensi & verifikasi lokal
npm install
npm test
npm run typecheck
python -m unittest discover -s tests/python -v
npm run dry-run

# 2. Login Cloudflare, pasang secrets, & deploy (lihat detail lengkap di docs/SETUP.md)
npx wrangler login
npx wrangler deploy

# 3. Aktifkan Telegram Interactive Control Center + kirim link OAuth 1-klik ke Telegram
curl -X POST "https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/admin/telegram/setup" \
  -H "Authorization: Bearer <ADMIN_SECRET>"
```

Setelah login Google 1-klik lewat Telegram, tempel URL berikut ke **Gemini Chat → Custom Streamable HTTP MCP**:
```text
https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/mcp/<MCP_PATH_SECRET>
```

---

## Verifikasi & Pengujian Lokal

```bash
npm test                                       # 44 test TypeScript (Vitest + node:sqlite)
npm run typecheck                              # Strict TypeScript check (0 error)
python -m unittest discover -s tests/python -v # 11 test Python (runner + 6 recipes + review fixes)
npm run dry-run                                # Audit bundle Cloudflare Worker (~41 KiB gzip)
```

## Jaminan Keamanan & Batas Free Plan
- **Anti-Timeout MCP:** `submit_colab_job` dan `control_job` hanya menulis SQLite DO + menjadwalkan `alarm()` (`<150 ms`). Webhook terminal dari Colab juga 100% pure SQLite (`0` subrequest).
- **Zero Plaintext Secret Leaks:** `job_secret` dibuat saat provision di memori (hash SHA-256 di SQLite, file `/tmp/job_config.json` langsung di-`unlink` oleh runner); `refresh_token`, `TELEGRAM_BOT_TOKEN`, `ADMIN_SECRET`, dan `GITHUB_TOKEN` tidak pernah terekspos ke `custom_script` atau chat Gemini.
- **Anti-CSRF OAuth & Anti-Double-Tap Telegram:** `/auth/google/callback` memverifikasi `__Host-oauth_state` HttpOnly cookie + token satu kali di SQLite; tombol konfirmasi Telegram dikonsumsi atomik di dalam satu `transactionSync()`.
- **\$0/bulan Cloudflare Free Plan:** Bundle ~41 KiB gzipped, ~1–3 ms active CPU per request (batas 10 ms), maksimal 1 provision per tick `alarm()`, dan 0 wake saat idle (kecuali 1×/minggu pengingat OAuth hari ke-6).
