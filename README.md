# Colab-Hub: Cloudflare–Colab Async MCP Orchestrator & Interactive Control Center

Remote Streamable HTTP MCP Server (**\$0/bulan di Cloudflare Workers Free Plan**) yang menghubungkan **Gemini Chat**, **Google Colab Pro** (CPU/T4/L4/A100), **Google Drive 5 TB (`Drive:/Colab-Hub/`)**, dan **Telegram Interactive Control Center**.

- **Desain Final (v2.1):** [2026-12-01-cloudflare-colab-mcp-design.md](docs/superpowers/specs/2026-12-01-cloudflare-colab-mcp-design.md)
- **Rencana Wave 1:** [2026-12-01-colab-hub-wave1.md](docs/superpowers/plans/2026-12-01-colab-hub-wave1.md)

---

## Arsitektur 4 Rumah
1. **Cloudflare Workers Free Plan (`src/`):** Router MCP 8-tool (`<150 ms`), SQLite Durable Object (`JobOrchestratorDO`), token broker, watchdog anti-zombie-GPU, dan Telegram webhook.
2. **GitHub Repo (`runner/` & `recipes/`):** Detached runner (`colab_runner.py`) + 6 recipe Wave 1 (`bootstrap_hub`, `shamela_bulk_export`, `ocr_pdf_to_drive`, `audio_lecture_pipeline`, `download_to_drive`, `custom_script`). Menambah recipe baru tidak perlu redeploy Worker.
3. **Google Colab Pro VM (Ephemeral):** Menjalankan workload berat GPU/CPU via `uv venv` terisolasi lalu otomatis dimatikan (`delete_runtime`).
4. **Google Drive 5 TB (`Drive:/Colab-Hub/`):** `inbox/`, `outputs/`, `cache/` (`.tar.zst` atomik), `corpora/`, `models/`, dan `custom_modules/`.

---

## Panduan Setup & Deploy (Langkah demi Langkah)

### 1. Push Repo ke GitHub & Set `RECIPE_REPO_RAW_URL`
1. Push repositori ini ke GitHub (publik atau privat).
2. Buka `wrangler.jsonc` dan ubah `RECIPE_REPO_RAW_URL` ke URL raw repositori Anda (mis. `https://raw.githubusercontent.com/<USERNAME>/<REPO>/main`).
3. Jika repo privat, tambahkan secret `GITHUB_TOKEN` (PAT read-only) pada langkah 4.

### 2. Google Cloud Console (OAuth 2.0 Web App)
1. Buat project baru di [Google Cloud Console](https://console.cloud.google.com/).
2. Aktifkan **Google Drive API** (dan pastikan akun `@gmail.com` Anda memiliki **Colab Pro**).
3. Di **APIs & Services → OAuth consent screen**:
   - Pilih **External** (Testing mode).
   - Tambahkan email `@gmail.com` Anda sendiri ke **Test users**.
4. Di **Credentials → Create Credentials → OAuth client ID (Web application)**:
   - Tambahkan **Authorized redirect URI**:
     `https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/auth/google/callback`
   - Simpan `Client ID` dan `Client Secret`.

### 3. Telegram BotFather
1. Chat `@BotFather` → `/newbot` → simpan `TELEGRAM_BOT_TOKEN`.
2. Chat `@userinfobot` (atau kirim pesan ke bot lalu cek `getUpdates`) untuk mendapatkan angka `TELEGRAM_CHAT_ID` milik Anda.

### 4. Pasang Secrets di Cloudflare Workers (`wrangler secret put`)
Jalankan perintah berikut dari root repo:

```bash
npm install
npx wrangler login

# Generate random secrets (32 byte hex) terlebih dahulu:
# node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"

npx wrangler secret put MCP_PATH_SECRET
npx wrangler secret put ADMIN_SECRET
npx wrangler secret put GOOGLE_CLIENT_ID
npx wrangler secret put GOOGLE_CLIENT_SECRET
npx wrangler secret put TELEGRAM_BOT_TOKEN
npx wrangler secret put TELEGRAM_CHAT_ID
npx wrangler secret put TELEGRAM_WEBHOOK_SECRET

# Opsional:
npx wrangler secret put HF_TOKEN           # Wajib hanya jika memakai pyannote diarization
npx wrangler secret put SHAMELA_MCP_URL    # URL resmi Shamela MCP
npx wrangler secret put SHAMELA_MCP_TOKEN  # Jika server Shamela memerlukan Bearer token
npx wrangler secret put GITHUB_TOKEN       # Hanya jika repo recipe privat
```

### 5. Deploy & Aktivasi 1-Klik Telegram + Google OAuth
```bash
npx wrangler deploy
```

Lalu aktifkan webhook Telegram, slash commands (`/menu`, `/status`, `/inbox`, `/stopall`, `/auth`), dan kirim link OAuth 1-klik ke Telegram Anda:

```bash
curl -X POST "https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/admin/telegram/setup" \
  -H "Authorization: Bearer <ADMIN_SECRET>"
```

Buka Telegram → klik tombol **🔗 Hubungkan Google OAuth (1-Klik)** → centang **KEDUA** izin (Colab & Drive).

### 6. Hubungkan ke Gemini Chat & Jalankan `bootstrap_hub` (Hari-0)
1. Di **Gemini Chat → Custom Streamable HTTP MCP**, tempel URL:
   `https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/mcp/<MCP_PATH_SECRET>`
2. Kirim prompt pertama:
   > "Jalankan `bootstrap_hub` untuk menyiapkan direktori `Drive:/Colab-Hub/` dan unduh katalog metadata OpenITI."

---

## Pemakaian Sehari-Hari
- **Dari Gemini Chat:** "Cek file di inbox Drive, lalu OCR `kitab.pdf` pakai T4" atau "Jalankan pipeline 2 tahap: download link YouTube di CPU lalu transkrip kajian di T4."
- **Dari Telegram:** Ketik `/menu` untuk melihat live GPU/CPU, menjalankan file di `inbox/` lewat **Inbox Quick Run**, membaca ringkasan (`📄 Lihat Ringkasan`), memantau log (`📜 Live Log`), atau menekan **🚨 STOP ALL GPUs**.
- **Re-Auth 7 Hari (Akun Gmail Personal):** Pada hari ke-6 bot otomatis mengirim pengingat 1-klik di Telegram. Jika token sempat kedaluwarsa di tengah job berjalan, job akan pause rapi hingga 15 menit dan otomatis lanjut setelah Anda mengetuk link re-auth.

---

## Menjalankan Test Lokal
```bash
npm test                                       # 37 test TypeScript (Vitest + node:sqlite)
npm run typecheck                              # Strict TypeScript check
python -m unittest discover -s tests/python -v # 8 test Python (runner + 6 recipes)
npm run dry-run                                # Audit bundle Cloudflare Worker (< 1 MB)
```
