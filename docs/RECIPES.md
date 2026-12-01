# Panduan Developer Recipe & Colab Runner (`runner/` & `recipes/`)

Semua logika komputasi berat Python tinggal di repositori GitHub ini (`runner/` dan `recipes/`), terpisah dari Cloudflare Worker. Artinya, Anda dapat memperbaiki bug recipe atau menambahkan recipe Wave 2 hanya dengan `git push` — **tanpa perlu redeploy Cloudflare Worker** (kecuali saat mendaftarkan metadata recipe baru di `src/recipes/registry.ts`).

---

## 1. Siklus Eksekusi di Google Colab Pro (`runner/colab_runner.py`)

1. **Bootstrap Base64 (`src/colab/bootstrap.ts`):**
   - Worker meng-encode `job_config.json` dalam UTF-8 Base64 (bebas bug escaping untuk teks Arab, LaTeX, maupun triple-quote Python).
   - Mengunduh `runner/colab_runner.py`, `runner/drive_io.py`, `runner/uv_env.py`, `recipes/<recipe>.py`, dan `recipes/constraints/*.txt` (memakai `_gh_tok` di memori jika repo privat lalu langsung `del _gh_tok`).
   - Meluncurkan `colab_runner.py` terpisah (`start_new_session=True`) dan mengembalikan `BOOTSTRAP_OK` dalam `<1 detik`.
2. **Keamanan & Heartbeat Daemon:**
   - `colab_runner.py` langsung membaca lalu **`unlink("/tmp/job_config.json")`** sehingga `job_secret` hanya hidup di memori proses runner.
   - Mengirim webhook `started` dalam ~2 detik (sebelum instalasi `uv` atau unduh cache) agar tidak terkena watchdog 3 menit.
   - Menjalankan thread daemon heartbeat setiap **180 detik**; jika Worker mengembalikan `401 Unauthorized` (job dibatalkan/timeout), thread langsung menghentikan process group dan keluar.
3. **Token Broker & Mid-Job OAuth Rescue (`runner/drive_io.py`):**
   - Mengambil `drive_access_token` segar setiap 45 menit dari `POST /api/jobs/:id/tokens`.
   - Jika Worker membalas **HTTP `503 google_reauth_required`**, runner menunggu sopan (retry tiap 30 detik, maks 15 menit) hingga Anda klik link re-auth di Telegram.
   - Upload file besar (> 8 MB) ke Drive memakai **resumable chunked streaming 8 MB** (`Content-Range`) agar RAM VM tidak penuh saat mengunggah cache multi-GB.
4. **Cache 5 TB Atomik (`Drive:/Colab-Hub/cache/`):**
   - Di Linux Colab, memakai `.tar.zst` (fallback `.tar.gz` jika `zstd` tidak ada).
   - Hash SHA-256 disimpan di metadata Drive `appProperties.sha256` (satu objek atomik, tidak pernah desync).
   - Diunggah dengan nama unik `<bundle>.<job_id>.tar.zst.tmp`, di-rename ke `<bundle>.tar.zst`, lalu duplikat lama (`id != new_id`) dihapus otomatis.
   - Jika saat unduh hash tidak cocok atau ekstraksi rusak, runner otomatis menghapus file korup di Drive (*self-healing*) dan mengunduh ulang bersih.
5. **Standar Output Bundle (`Drive:/Colab-Hub/outputs/<YYYY-MM-DD>_<slug>_<id>/`):**
   - `SUMMARY_FOR_GEMINI.md` otomatis dipastikan ada dan dipotong rapi di batas **64 KB**.
   - `preview_chart.png` (jika ada dan berukuran **≤ 1,5 MB**) otomatis dilaporkan sebagai `preview_chart_file_id` agar dikirim ke Telegram via `sendPhoto`.
   - Webhook terminal (`completed` / `failed`) melakukan retry backoff otomatis (4×) pada error `429`/`5xx`/jaringan.

---

## 2. Kontrak `RecipeContext`

Setiap file di `recipes/<nama_recipe>.py` wajib mengekspor:
- `RECIPE_META: dict`
- `def run(ctx) -> None`

Properti pada `ctx` (`RecipeContext`):
| Field | Tipe | Deskripsi |
| :--- | :--- | :--- |
| `ctx.job_id` | `str` | ID unik job (`job_...`). |
| `ctx.recipe` | `str` | Nama recipe yang sedang berjalan. |
| `ctx.params` | `dict` | Parameter job dari `submit_colab_job` (`recipe_params`). |
| `ctx.input_dir` | `Path` | Folder `/tmp/job_input` yang sudah terisi file unduhan dari `drive_input`. |
| `ctx.output_dir` | `Path` | Folder `/tmp/job_output` — **semua file di sini otomatis diunggah ke folder output Drive.** |
| `ctx.cache_dir` | `Path` | Folder NVMe `/tmp/lab_cache` (`HF_HOME` & `CAMEL_TOOLS_DATA` sudah diarahkan ke sini). |
| `ctx.drive_io` | `DriveIO` | Helper Drive (`sync_cache_bundle`, `upload_cache_bundle_atomic`, `download_file`, `upload_file_resumable`). |
| `ctx.tokens` | `dict` | Token ephemeral opsional (`hf_token`, `shamela_mcp_url`, `shamela_mcp_token`). |
| `ctx.checkpoint` | `dict` | Isi `_checkpoint.json` sebelumnya saat `resume_from_checkpoint=True` (atau `{}` jika baru). |
| `ctx.save_checkpoint(data)` | `Callable` | Menyimpan `_checkpoint.json` ke folder output Drive (menghapus versi lama). |
| `ctx.report_progress(pct, msg, level="info")` | `Callable` | Mengirim progres live ke SQLite DO dan kartu Telegram (debounced ≥ 5 detik). |

---

## 3. Referensi 6 Recipe Wave 1

1. **[recipes/bootstrap_hub.py](../recipes/bootstrap_hub.py)** — Verifikasi 6 subfolder `Colab-Hub/`, siapkan direktori cache lokal, dan opsional unduh katalog `OpenITI_metadata_light.csv` ke `Drive:/Colab-Hub/corpora/`.
2. **[recipes/shamela_bulk_export.py](../recipes/shamela_bulk_export.py)** — Mode `shamela_mcp` (probe fail-fast 3 detik untuk `401`/`403`/Cloudflare HTML, `concurrency=1`, jeda jitter `1.0–1.5s`, default `max_pages=300`), mode `openiti` (mendukung nama file OpenITI seperti `-ara1` / `.completed`), dan mode `drive_dump` (`.jsonl`/`.sqlite`/`.db`/`.txt`/`.md`), menghasilkan `corpus.jsonl`, Markdown/Obsidian ber-frontmatter dengan sitasi `[ج X / ص Y]`, dan `index_manifest.json`.
3. **[recipes/download_to_drive.py](../recipes/download_to_drive.py)** — `yt-dlp` (video/audio MP3) & `aria2c` (`mode: "direct"`), mendukung `cookies_drive_id` dari `inbox/`, checkpoint per URL, dan `manifest.json`.
4. **[recipes/ocr_pdf_to_drive.py](../recipes/ocr_pdf_to_drive.py)** — Mendukung `engine: "surya" | "marker" | "kraken"` dengan `uv venv` (constraints `-c recipes/constraints/ocr.txt`; Kraken dijalankan terisolasi lewat binary konsol `kraken`), sync cache OCR atomik ke Drive 5 TB, dan checkpoint per file.
5. **[recipes/audio_lecture_pipeline.py](../recipes/audio_lecture_pipeline.py)** — `Faster-Whisper large-v3-turbo` (otomatis `float16` di CUDA atau `int8` di CPU), opsional `demucs` (`denoise: true`), opsional `pyannote/speaker-diarization-3.1` (`diarize: true` + `HF_TOKEN`), ekspor `.transcript.md`, `.segments.json`, `.srt`, `.speakers.json`, dan `.apkg` Anki (`genanki`).
6. **[recipes/custom_script.py](../recipes/custom_script.py)** — Menjalankan `params["custom_code"]` dalam subprocess dengan environment ter-sanitasi (nol secret Worker; otomatis mewarisi `PYTHONPATH=/tmp/custom_modules` dan `JOB_INPUT_DIR`/`JOB_OUTPUT_DIR`/`LAB_CACHE_DIR`).

---

## 4. Cara Menambah Recipe Wave 2 (Contoh: `lab_acoustic_phonetics`)

1. Buat file `recipes/lab_acoustic_phonetics.py` berisi `RECIPE_META` dan `def run(ctx): ...`.
2. Jika butuh paket khusus, gunakan `ensure_recipe_venv("lab_acoustic_phonetics", packages=[...], constraints_path=..., system_site_packages=True)` dari `runner/uv_env.py`.
3. Tulis grafik analisis ke `ctx.output_dir / "preview_chart.png"` (usahakan **≤ 1,5 MB**) dan ringkasan ke `ctx.output_dir / "SUMMARY_FOR_GEMINI.md"` (**≤ 64 KB**).
4. Tambahkan unit test di `tests/python/test_recipes.py` dan jalankan `python -m unittest discover -s tests/python -v`.
5. Ubah `runnable: true` pada entri recipe tersebut di [src/recipes/registry.ts](../src/recipes/registry.ts), jalankan `npm run check`, lalu `git push` dan `npx wrangler deploy`.

---

## 5. Catatan Lisensi Paket Runtime Pihak Ketiga

Repositori `colab-hub-mcp` berlisensi **MIT** (lihat [LICENSE](../LICENSE)) dan **tidak** membundel maupun mendistribusikan ulang library AI/ML pihak ketiga. Paket yang diinstal secara dinamis di dalam VM Google Colab milik pengguna saat runtime melalui `uv pip install` atau `recipes/constraints/*.txt` (misalnya `surya-ocr` / `marker-pdf` yang berlisensi GPL-3.0, `aria2c` GPL-2.0, `faster-whisper` / `demucs` / `genanki` MIT, `kraken` Apache-2.0) tetap tunduk pada ketentuan lisensi upstream masing-masing.
