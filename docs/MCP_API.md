# Referensi MCP Tools & HTTP API — Colab-Hub

## 1. Streamable HTTP MCP Endpoint

| Rute | Autentikasi | Klien |
| :--- | :--- | :--- |
| `POST /mcp/<MCP_PATH_SECRET>` | Path secret (constant-time SHA-256 compare) | Gemini Chat (URL-only Custom Streamable HTTP MCP) |
| `POST /mcp` | Header `Authorization: Bearer <MCP_PATH_SECRET>` | CLI / Klien MCP kustom |

### Kepatuhan Protokol Streamable HTTP (JSON-RPC 2.0)
- `POST` dengan `method: "initialize"` → mengembalikan `protocolVersion: "2025-03-26"`, `serverInfo: { name: "colab-hub-mcp", version: "1.0.0" }`.
- `POST` dengan `method: "notifications/*"` atau tanpa field `id` → **`202 Accepted`** (body kosong).
- `GET` → **`405 Method Not Allowed`** (`Allow: POST, DELETE, OPTIONS`).
- `DELETE` → **`204 No Content`**.
- `OPTIONS` → **`204 No Content`** dengan header CORS standar.
- Secret salah / malformed percent-encoding → **`401 Unauthorized`**.
- Body JSON `null` / array / primitif → JSON-RPC error **`-32600 Invalid Request`**.

---

## 2. Daftar Lengkap 14 Anti-Timeout MCP Tools

### 1. `list_capabilities` *(Latensi: `<5 ms`, Stateless Edge)*
Mengembalikan katalog **25/25 recipe aktif** (6 Wave 1 + 19 Wave 2) di 4 Zona beserta skema parameter dan profil GPU yang disarankan. Dilayani langsung dari stateless Worker tanpa membangunkan Durable Object (sedangkan `tools/list` mengembalikan JSON pre-serialized dan tool stateful dipanggil via native DO RPC).
- **Parameter:**
  - `zone?: "media" | "docs" | "turats" | "ai"`
  - `recipe?: string`

### 2. `list_gpu_profiles` *(Latensi: `<10 ms` cached 1 jam)*
Mengembalikan profil hardware Colab Pro dari `list_runtime_specs`. Jika cache dingin dan OAuth belum aktif/gagal, jatuh kembali (*fallback*) ke daftar profil statis (`cpu`, `cpu_highram`, `t4`, `t4_highmem`, `l4`, `l4_highmem`, `g4`, `a100`, `a100_highmem`) dengan flag `stale: true`.
- **Parameter:**
  - `refresh?: boolean` (default `false`)

### 3. `list_drive_files` *(Latensi: `~300 ms`)*
Menampilkan isi folder di `Drive:/Colab-Hub/` (hanya file dengan `trashed = false`).
- **Parameter:**
  - `area?: "inbox" | "outputs" | "corpora" | "models" | "custom_modules" | "root" | <DriveFolderID>` (default `"inbox"`)
  - `subpath?: string` — subfolder relatif di dalam `area` (mis. `"openiti"` di dalam `corpora`)
  - `query?: string` — filter substring nama file
  - `limit?: number` — default `20`, maksimal `50`

### 4. `submit_colab_job` *(Latensi: **`<150 ms`**)*
Mendaftarkan satu job tunggal **atau** pipeline multi-tahap (`stages: [...]`, maks 5 tahap) secara atomik ke SQLite DO dan menjadwalkan `alarm(+250ms)`. **Tidak pernah menunggu booting GPU Colab atau API Telegram.**
- **Parameter (Single Job):**
  - `name: string` *(wajib)*
  - `recipe: string` — salah satu dari 28 recipe aktif (panggil `list_capabilities` untuk daftar lengkap, termasuk `hyperframes_render`, `lab_vllm_linguistic_miner`, `lab_balaghah_rhetoric`, `lab_diachronic_lexicon`, `lab_nahwu_syntax_profiler`, `merge_corpora`, `obsidian_vault_builder`, `video_multimodal_intel`, dst.)
  - `gpu_profile?: "cpu" | "cpu_highram" | "t4" | "t4_highmem" | "l4" | "l4_highmem" | "g4" | "a100" | "a100_highmem"`
  - `fallback_policy?: "smart_gpu" | "step_down_cpu" | "strict"` — kebijakan fallback aman bila GPU target tidak tersedia (memblokir step-down tidak aman seperti `omni` ke T4/T4-HM/CPU atau `scene_vlm`/`hybrid` ke CPU)
  - `retention_mode?: "persistent" | "ephemeral"` — override mode tahan GPU per job (`persistent` membiarkan runtime idle di pool; `ephemeral` langsung mematikan runtime setelah job selesai)
  - `preempt_recovery?: "none" | "rehunt_strict"` — kebijakan auto-recovery saat runtime preempted; `"rehunt_strict"` membersihkan runtime mati, menjadwalkan ulang job dengan `resume_from_checkpoint = 1`, dan mengaktifkan Auto-Hunter 60 menit untuk profil GPU persis sama tanpa downgrade (maks 3 kali recovery). Otomatis default `"rehunt_strict"` bila runtime berstatus `locked: true` dan `fallback_policy: "strict"`.
  - `depends_on_job_id?: string` — *cross-pipeline chaining*: menunjuk ke `job_id` valid dari pipeline lain atau job tunggal (divalidasi ada dan bukan terminal `failed`/`cancelled`/`timed_out`). Berlaku pada single job maupun `stages[0]`.
  - `recipe_params?: object` (mis. `cache_upload_large: true` pada `video_multimodal_intel` untuk override batas auto-upload cache 2,5 GB di GPU)
  - `custom_code?: string` — wajib jika `recipe = "custom_script"` (maks **64 KB**)
  - `needs_hf_token?: boolean` — otomatis `true` untuk model gated (`diarize: true` di `audio_lecture_pipeline`/`video_multimodal_intel`, fail-fast bila `HF_TOKEN` kosong); untuk resep first-party HF non-gated, token broker menginjeksi `HF_TOKEN` secara oportunistik bila tersedia (**tidak pernah** untuk `custom_script` tanpa opt-in eksplisit)
  - `drive_input?: string` — Drive ID, URL `drive.google.com`, path relatif (`"inbox/file.pdf"`), atau token `$PREV_OUTPUT` / `$STAGE_N` / `$JOB:<job_id>`
  - `drive_inputs?: string[]` — *multi-stage fan-in* (maks **20** item): daftar Drive folder/file ID, URL Drive, token `$STAGE_0`..`$STAGE_4` (dalam pipeline sama), atau `$JOB:<job_id>` (lintas pipeline) yang otomatis di-resolve ke `drive_output_folder_id` sebelum provisioning dan diunduh ke subdirektori terpisah (`source_01/`, `source_02/`, ...)
  - `output_subpath?: string` — subfolder kustom di bawah `Colab-Hub/outputs/` (mendukung nested path seperti `"turats/run1"`)
  - `max_runtime_minutes?: number` — dibatasi `5..360`, default `90`
  - `confirm_high_cost?: boolean` — wajib `true` jika memakai `g4` / `a100` / `a100_highmem` atau `max_runtime_minutes > 120` (jika belum, mengembalikan `isError: false` dengan `requires_confirmation: true`)
  - `only_existing_locked?: boolean` — jika `true`, menolak pengiriman job kecuali ada runtime GPU terkunci (`locked`) yang sedang `idle`, dan **tidak pernah** membuat runtime Colab baru.
- **Parameter (Pipeline Multi-Tahap):**
  - `stages: Stage[]` (1–5 tahap; tahap `i > 0` otomatis mendapat `depends_on_job_id` ke tahap `i - 1` dan default `drive_input: "$PREV_OUTPUT"`).
- **Batas Payload:** `custom_code <= 64 KB`, `params_json <= 80 KB`, `stages.length <= 5`.

### 5. `get_job_status` *(Latensi: `<10 ms`)*
Membaca status job/pipeline dari SQLite lokal DO (selalu menyembunyikan isi `custom_code` agar respons tidak membengkak). Jika parameter kosong, mengembalikan 10 job terakhir beserta utilisasi pool (`gpu` & `cpu`) dan daftar `active_runtimes` lengkap dengan **telemetri kesehatan runtime** (`vram_used_mb`, `vram_total_mb`, `ram_used_gb`, `ram_total_gb`, `tmp_free_gb`, `last_telemetry_at`).
- **Parameter:**
  - `job_id?: string`
  - `pipeline_id?: string`

### 6. `get_job_logs` *(Latensi: `<10 ms`, atau ≤ 5 detik dengan `live_tail`)*
Mengambil log tersimpan di DO SQLite (maks 100 entri terakhir per job).
- **Parameter:**
  - `job_id: string` *(wajib)*
  - `limit?: number` (default `30`, maks `100`)
  - `live_tail?: boolean` — jika `true` dan job sedang `running`, mengambil 40 baris terakhir `/tmp/job.log` lewat `execute_code` dengan hard timeout `AbortController` 5 detik dan redaksi secret otomatis (`redactSensitiveTokens`), dengan fallback bersih ke log SQLite jika sibuk.

### 7. `read_job_summary` *(Latensi: `~400 ms`)*
Membaca `SUMMARY_FOR_GEMINI.md` langsung via `jobs.summary_file_id` menggunakan Drive API `Range: bytes=0-65535` (maks 64 KB). Jika job gagal tanpa file ringkasan, otomatis mengembalikan `error_msg` + 20 baris log terakhir dari SQLite.
- **Parameter:**
  - `job_id: string` *(wajib)*

### 8. `read_drive_artifact` *(Latensi: `~400 ms`)*
Membaca file artifak teks/JSON/JSONL/CSV/Markdown (seperti `analysis.json`, `index_manifest.json`, `profile.json`) dari folder output Drive milik suatu job menggunakan Drive API `Range` header, atau mengembalikan gambar pratinjau inline (`PNG`/`JPEG`/`WebP` ≤ **256 KiB**) bila `as_image: true`. Untuk mode teks, menolak file biner murni dan mengembalikan `truncated`, `total_bytes`, serta `next_offset` untuk paginasi.
- **Parameter:**
  - `job_id: string` *(wajib)*
  - `filename?: string` — nama file di folder output job (wajib bila `file_id` tidak diberikan)
  - `file_id?: string` — ID file Drive langsung (opsional, menimpa pencarian `filename`)
  - `as_image?: boolean` — jika `true`, membaca gambar `<= 256 KiB` sebagai MCP image content block tanpa duplikasi ke `structuredContent`
  - `offset_bytes?: number` — offset awal byte (default `0`)
  - `max_bytes?: number` — jumlah byte yang dibaca pada mode teks (default `32768`, maks `65536`)

### 9. `run_quick_cell` *(Latensi: `1–45 dtk`)*
Menjalankan cuplikan Python ringan (maks **16 KB**) secara langsung pada runtime aktif di `active_runtimes` yang berstatus `state === 'idle'` (otomatis menolak runtime `busy` agar tidak menabrak job berjalan). Dieksekusi melalui wrapper Python dengan environment bersih tanpa membocorkan secret Worker/HF, menyensor pola token (`hf_*`, `ya29.*`, `ghp_*`, `Bearer`, `X-Job-Secret`) dari `stdout`/`stderr`, dan memperbarui `active_runtimes.last_active_at` sehingga `idle_sec` ter-reset.
- **Parameter:**
  - `code: string` *(wajib, maks 16 KB)*
  - `runtime_name?: string` — nama runtime idle spesifik (kosongkan untuk memilih runtime idle yang tersedia)
  - `timeout_sec?: number` — batas waktu eksekusi dalam detik (default `20`, maks `45`)

### 10. `control_job` *(Latensi: **`<100 ms`**)*
Kontrol terpadu untuk pembatalan dan pelanjutan dari checkpoint:
- **Parameter:**
  - `job_id: string` *(wajib)*
  - `action: "cancel" | "resume"` *(wajib)*
- **Perilaku `cancel`:** Membatalkan job (`queued`/`awaiting_auth`/`blocked_by_failure` → langsung `cancelled`; `running` → `cancelled` + `pending_delete` + revokasi `job_secret_hash`; in-flight `starting` → `cancelling`), menandai tahap lanjutan menjadi `blocked_by_failure`, dan menjadwalkan teardown asinkron. Idempoten jika dipanggil lebih dari sekali.
- **Perilaku `resume`:** Menolak jika parent stage belum `completed` (`parent_not_completed`) atau teardown runtime lama masih berjalan (`cleanup_in_progress`). Mengatur `resume_from_checkpoint = 1`, mempertahankan `drive_output_folder_id` lama agar runner membaca `_checkpoint.json`, dan membuka kembali tahap `blocked_by_failure` ke `queued`.

### 11. `release_runtime` *(Latensi: `<50 ms`)*
Membuka kunci dan mematikan runtime Colab aktif/idle pada pool persisten untuk menghentikan pemakaian Compute Units (CU).
- **Parameter:**
  - `runtime_name?: string` — ID runtime spesifik (mis. `runtimes/r-...`). Kosongkan untuk mematikan semua runtime pada `pool` target.
  - `pool?: "gpu" | "cpu" | "all"` (default `"gpu"`)
  - `force?: boolean` (default `false`; jika `true`, membatalkan job yang sedang berjalan sebelum mematikan runtime)

### 12. `lock_runtime` *(Latensi: `<100 ms`)*
Menyalakan dan mengunci satu runtime GPU Colab (`any`, `t4`, `t4_highmem`, `l4`, `l4_highmem`, `g4`, `a100`, atau `a100_highmem`) untuk pemakaian ulang langsung tanpa auto-teardown setelah job selesai. Mendukung mode **Auto-Hunter** di background (polling berkala dengan backoff sopan 45d–3m, adopsi 0 detik untuk runtime GPU unowned yang cocok, dan active kernel keep-alive ping tiap 10 menit). Permintaan profil tunggal tetap bersifat ketat (*strict*): tidak pernah diam-diam menurunkan profil GPU.
- **Parameter:**
  - `gpu_profile: "any" | "t4" | "t4_highmem" | "l4" | "l4_highmem" | "g4" | "a100" | "a100_highmem"` *(wajib)* — pilih `"any"` untuk langsung memburu GPU pertama yang tersedia (`l4` → `l4_highmem` → `t4_highmem` → `t4`) dengan pengurutan kesehatan profil adaptif.
  - `hunt_minutes?: number` *(opsional, `0–180`, default `60`)* — batas waktu mode Auto-Hunter di background (isi `0` untuk percobaan cepat tanpa perburuan panjang).

### 13. `list_caches` *(Latensi: `<300 ms`)*
Membaca isi cache model, adapter fine-tune, dan index cache secara rekursif pada `Drive:/Colab-Hub/models/` dan subdirektori `Drive:/Colab-Hub/cache/` (serta `corpora/` bila diminta) via Drive API v3, mengembalikan daftar item (`name`, `drive_id`, `area`, `source_folder`, `path`, `kind`, `size_mb`, `modified_time`, `web_view_link`) beserta total penggunaan ruang dalam MB dan GB (`total_mb`, `total_gb`).
- **Parameter:**
  - `area?: "models" | "corpora" | "all"` *(opsional, default `"models"`)* — area Drive yang dipindai.
  - `pattern?: string` *(opsional)* — filter substring case-insensitive pada nama file/folder atau path relatif (mis. `".tar.zst"`, `"qwen3-embedding-4b"`, atau `"nuqta"`).

### 14. `prune_caches` *(Latensi: `<500 ms`)*
Memindahkan file/folder cache target di dalam `Drive:/Colab-Hub/models/` ke **Google Drive Trash** (bukan *permanent delete*) atau hanya melaporkan pratinjau saat `dry_run: true`, lalu mengembalikan total ruang yang dibebaskan (`freed_mb`, `freed_gb`). Dilengkapi verifikasi ketat *parent folder ID* dan *fail-closed path-traversal guard* sehingga tidak pernah bisa menghapus file/folder di luar `Colab-Hub/models/`.
- **Parameter:**
  - `targets: string[]` *(wajib, 1–100 item)* — daftar `drive_id` atau nama persis file/folder langsung di dalam `Drive:/Colab-Hub/models/`.
  - `dry_run?: boolean` *(opsional, default `true`)* — bila `true`, hanya melaporkan daftar item dan estimasi ruang MB yang akan dibebaskan tanpa memindahkan apa pun ke Trash.
  - `confirm_delete?: boolean` *(opsional, default `false`)* — **wajib `true`** saat `dry_run: false`; permintaan akan ditolak bila `confirm_delete` tidak `true`.

---

## 3. Endpoint HTTP Worker Lainnya

| Method & Path | Autentikasi | Fungsi |
| :--- | :--- | :--- |
| `GET /health` | Publik | Liveness check (`{"ok":true,"service":"colab-hub-mcp"}`). |
| `POST /admin/telegram/setup` | `Authorization: Bearer <ADMIN_SECRET>` | Mendaftarkan webhook Telegram, slash commands, & mengirim link OAuth 1-klik ke Telegram. |
| `POST /admin/auth-link` | `Authorization: Bearer <ADMIN_SECRET>` | Menghasilkan & mengirim link Re-Auth Google 1-klik baru ke Telegram. |
| `GET /auth/google?exp=...&sig=...` | HMAC-SHA256 (TTL 60m) | Memulai alur Google OAuth dengan cookie `__Host-oauth_state` & DB state 10 menit. |
| `GET /auth/google/callback` | Cookie + atomic DB CSRF `state` | Menukar `code`, memvalidasi `refresh_token` + kedua scope (`colaboratory`, `drive`), mempromosikan job `awaiting_auth` → `queued`. |
| `POST /api/telegram/webhook` | `X-Telegram-Bot-Api-Secret-Token` (diverifikasi di edge sebelum bangunkan DO) + `TELEGRAM_CHAT_ID` | Interactive Telegram Control Center (selalu membalas `200 OK` pasca-auth). |
| `POST /api/jobs/:id/webhook` | `X-Job-Secret` (cek header di edge + SHA-256 constant-time di DO) | Menerima event `started`, `progress`, `heartbeat` (termasuk `phase: "cache_sync"` dengan `bytes_downloaded`, `total_bytes`, `throughput_mbps` yang memisahkan stall watchdog 180s dari hard wall-clock), `completed`, `failed` secara **pure SQLite (`0` subrequest)**. |
| `POST /api/jobs/:id/tokens` | `X-Job-Secret` (cek header di edge + SHA-256 constant-time di DO) | Broker token ephemeral Drive (+ `hf_token` strict/oportunistik khusus allowlist 8 resep first-party HF, **bukan** `custom_script` kecuali opt-in, serta opsional `shamela_mcp_url`). Memperbarui `last_heartbeat_at`; mengembalikan **HTTP `503 google_reauth_required`** saat OAuth kedaluwarsa di tengah job (sedangkan `401` khusus secret dicabut). |
