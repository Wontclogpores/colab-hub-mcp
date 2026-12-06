# Panduan Setup & Deployment Colab-Hub (Dari Nol sampai Siap Pakai)

Panduan ini memandu Anda memasang **Colab-Hub** pada **Cloudflare Workers Free Plan (\$0/bulan)** dengan akun **@gmail.com + Google Colab Pro**, **Google Drive 5 TB**, **Telegram Bot**, dan **Gemini Chat**.

---

## Prasyarat

- Akun **Cloudflare** (Free Plan sudah mencakup SQLite Durable Objects).
- Akun **Google (`@gmail.com`)** dengan langganan **Colab Pro** dan ruang **Google Drive**.
- Akun **GitHub** untuk menyimpan `runner/` dan `recipes/`.
- Akun **Telegram** (untuk BotFather & menerima panel kontrol interaktif).
- Lokal: **Node.js 22+** (atau 26+) dan **Python 3.11+**.

---

## Langkah 1: Konfigurasi `RECIPE_REPO_RAW_URL` di `wrangler.jsonc`

Buka [wrangler.jsonc](../wrangler.jsonc) dan pastikan variabel `RECIPE_REPO_RAW_URL` mengarah ke branch `main` repositori GitHub Anda:

```jsonc
"vars": {
  "RECIPE_REPO_RAW_URL": "https://raw.githubusercontent.com/<USERNAME_GITHUB>/<NAMA_REPO>/main",
  "MAX_CONCURRENT_GPU": "1",
  "MAX_CONCURRENT_CPU": "2",
  "DEFAULT_MAX_RUNTIME_MINUTES": "90",
  "CACHE_HF_TO_DRIVE": "true"
}
```

> **Catatan Repo Privat:** Jika repositori GitHub Anda bersifat **Private**, itu sangat aman dan didukung penuh. Anda cukup menambahkan Personal Access Token (PAT) read-only (`Contents: Read-only`) ke secret `GITHUB_TOKEN` pada Langkah 4. Bootstrap akan memakai token tersebut hanya di memori Colab lalu menghapusnya (`del _gh_tok`) sebelum menjalankan recipe.

---

## Langkah 2: Setup Google Cloud Console (OAuth 2.0 Web Application)

1. Buka [Google Cloud Console](https://console.cloud.google.com/) dan buat project baru, misalnya `colab-hub-personal`.
2. Aktifkan **kedua API** berikut di **APIs & Services → Library**:
   - **Google Drive API** (`drive.googleapis.com`)
   - **Colab API** (`colaboratory.googleapis.com`) — wajib diaktifkan agar endpoint resmi `https://colaboratory.googleapis.com/mcp` bisa membuat runtime Colab Pro.
3. Konfigurasi **APIs & Services → OAuth consent screen**:
   - Pilih **User Type: External** (mode **Testing**).
   - Isi nama aplikasi (mis. `Colab-Hub Personal`) dan email Anda.
   - Di menu **Test users**, wajib tambahkan alamat `@gmail.com` Anda sendiri.
   - *(Info Siklus 7 Hari: Pada mode Testing, Google mencabut `refresh_token` setiap 7 hari. Colab-Hub otomatis mengirim tombol Re-Auth 1-klik di Telegram pada hari ke-6, dan menahan job dengan aman jika kedaluwarsa.)*
4. Buat kredensial di **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Web application**.
   - **Authorized redirect URIs**:
     ```text
     https://colab-hub-mcp.<SUBDOMAIN_WORKERS_ANDA>.workers.dev/auth/google/callback
     ```
     *(Jika belum tahu `<SUBDOMAIN_WORKERS_ANDA>`, Anda bisa menjalankan `npx wrangler deploy` dulu sekali untuk melihat URL final Worker Anda, lalu tambahkan Redirect URI ini.)*
   - Simpan **Client ID** (`GOOGLE_CLIENT_ID`) dan **Client Secret** (`GOOGLE_CLIENT_SECRET`).

---

## Langkah 3: Buat Bot Telegram & Ambil `TELEGRAM_CHAT_ID`

1. Buka Telegram, cari **@BotFather**, kirim `/newbot`, ikuti instruksi hingga mendapat token (`TELEGRAM_BOT_TOKEN`).
2. Kirim 1 pesan `/start` ke bot baru Anda (agar bot punya izin mengirim pesan ke Anda).
3. Ambil numeric Chat ID Anda:
   - Cara cepat: chat `@userinfobot` lalu salin angka **Id** (mis. `123456789`), **atau**
   - Buka di browser: `https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/getUpdates` dan salin nilai `message.chat.id`.
4. Simpan angka tersebut sebagai `TELEGRAM_CHAT_ID`. Webhook Worker dikunci keras hanya untuk Chat ID ini (pesan dari orang lain diabaikan diam-diam).

---

## Langkah 4: Generate Secret Acak & Pasang ke Cloudflare Workers

Generate 3 secret acak 32-byte (jalankan 3 kali untuk nilai yang berbeda):

```bash
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

Simpan ketiganya untuk:
- `MCP_PATH_SECRET` (melindungi URL `/mcp/<MCP_PATH_SECRET>` untuk Gemini Chat)
- `ADMIN_SECRET` (untuk header `Authorization: Bearer` pada `/admin/*` dan tanda tangan HMAC link re-auth)
- `TELEGRAM_WEBHOOK_SECRET` (diverifikasi lewat header `X-Telegram-Bot-Api-Secret-Token`)

Login ke Cloudflare dan masukkan semua secret:

```bash
npm install
npx wrangler login

# === WAJIB ===
npx wrangler secret put MCP_PATH_SECRET
npx wrangler secret put ADMIN_SECRET
npx wrangler secret put GOOGLE_CLIENT_ID
npx wrangler secret put GOOGLE_CLIENT_SECRET
npx wrangler secret put TELEGRAM_BOT_TOKEN
npx wrangler secret put TELEGRAM_CHAT_ID
npx wrangler secret put TELEGRAM_WEBHOOK_SECRET

# === OPSIONAL (sesuai kebutuhan) ===
npx wrangler secret put HF_TOKEN           # Wajib utk model gated (pyannote diarize / needs_hf_token: true); otomatis mempercepat unduhan HF Hub utk allowlist 8 resep first-party (tidak pernah disuntikkan ke custom_script tanpa opt-in)
npx wrangler secret put SHAMELA_MCP_URL    # URL endpoint resmi Shamela MCP
npx wrangler secret put SHAMELA_MCP_TOKEN  # Jika server Shamela membutuhkan Bearer token
npx wrangler secret put GITHUB_TOKEN       # Wajib HANYA jika repositori GitHub ini Private
```

---

## Langkah 5: Deploy Worker & Aktivasi 1-Klik Telegram + OAuth

1. Deploy ke Cloudflare Workers:
   ```bash
   npx wrangler deploy
   ```
   Catat URL Worker yang muncul, misalnya `https://colab-hub-mcp.namaanda.workers.dev`.
   Pastikan URL callback `https://colab-hub-mcp.namaanda.workers.dev/auth/google/callback` sudah terdaftar di Google Cloud Console (Langkah 2.4).

2. Verifikasi health endpoint:
   ```bash
   curl https://colab-hub-mcp.namaanda.workers.dev/health
   # Expected: {"ok":true,"service":"colab-hub-mcp","version":"1.0.0"}
   ```

3. Daftarkan webhook Telegram, slash commands (`/menu`, `/kunci_gpu`, `/lepas_gpu`, `/gpu_off`, `/status`, `/gpu`, `/cu`, `/setcu`, `/inbox`, `/stopall`, `/auth`), dan kirim link OAuth 1-klik ke Telegram Anda dalam satu perintah:
   ```bash
   curl -X POST "https://colab-hub-mcp.namaanda.workers.dev/admin/telegram/setup" \
     -H "Authorization: Bearer <ADMIN_SECRET>"
   ```

4. Buka **Telegram** → ketuk tombol **🔗 Hubungkan Google OAuth (1-Klik)** → login dengan akun `@gmail.com` Colab Pro Anda → **centang KEDUA izin** (Google Colab DAN Google Drive) → klik **Continue**.
5. Setelah sukses, bot Telegram akan mengirim konfirmasi `✅ Re-Auth Google Berhasil!`.

---

## Langkah 6: Hubungkan ke Gemini Chat & Inisialisasi Hari-0

1. Buka **Gemini Chat** → menu **MCP / Custom Streamable HTTP Server**.
2. Tempel URL berikut (tanpa perlu konfigurasi OAuth tambahan di sisi Gemini):
   ```text
   https://colab-hub-mcp.namaanda.workers.dev/mcp/<MCP_PATH_SECRET>
   ```
   *(Untuk klien CLI/kustom yang memakai header, gunakan endpoint `https://colab-hub-mcp.namaanda.workers.dev/mcp` dengan header `Authorization: Bearer <MCP_PATH_SECRET>`.)*
3. Jalankan inisialisasi satu kali di Gemini Chat:
   > "Panggil `list_capabilities` lalu jalankan `bootstrap_hub` untuk membuat struktur `Drive:/Colab-Hub/` dan mengunduh katalog metadata OpenITI."
4. Tunggu beberapa saat hingga Telegram mengirim kartu `✅ Selesai` — struktur 6 subfolder `Drive:/Colab-Hub/` (`inbox/`, `outputs/`, `cache/`, `corpora/`, `models/`, `custom_modules/`) kini siap dipakai setiap hari.

---

## Troubleshooting Umum

| Gejala | Penyebab | Solusi |
| :--- | :--- | :--- |
| **`Izin Google Belum Lengkap`** saat callback OAuth | Salah satu centang (Colab atau Drive) tidak dipilih pada layar persetujuan granular Google. | Ketik `/auth` di Telegram, buka link baru, dan pastikan **kedua** kotak izin dicentang. |
| **`Refresh Token Tidak Diterima`** saat callback OAuth | Google pernah menerbitkan izin sebelumnya tanpa mengirim ulang `refresh_token`. | Cabut akses aplikasi di [myaccount.google.com/permissions](https://myaccount.google.com/permissions), lalu ulangi `/auth` di Telegram. |
| **`CSRF Check Gagal`** (HTTP 403) pada callback | Link OAuth dibuka lewat in-app browser yang memblokir cookie, atau state >10 menit. | Buka link OAuth di browser utama (Chrome/Safari) atau minta link baru via `/auth`. |
| **Colab gagal mengunduh `colab_runner.py`** | Repo GitHub bersifat Private tetapi `GITHUB_TOKEN` belum dipasang, atau `RECIPE_REPO_RAW_URL` masih placeholder. | Perbarui `RECIPE_REPO_RAW_URL` di `wrangler.jsonc`, jalankan `wrangler secret put GITHUB_TOKEN` (jika private), lalu `npx wrangler deploy`. |
| **Shamela MCP langsung berhenti (<3 detik) dengan HTTP 401/403** | Server resmi Shamela menolak IP datacenter Google Colab atau butuh token. | Perilaku ini memang disengaja (*fail-fast* agar tidak buang CU). Gunakan `source: "openiti"` atau letakkan dump di `Drive:/Colab-Hub/corpora/` dengan `source: "drive_dump"`. |
| **Bot Telegram tidak membalas `/menu`** | `TELEGRAM_CHAT_ID` salah atau `/admin/telegram/setup` belum dijalankan. | Cek `TELEGRAM_CHAT_ID` (harus angka murni), pasang ulang secret, dan panggil `POST /admin/telegram/setup`. |
