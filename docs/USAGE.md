# Panduan Pemakaian Sehari-Hari & Studi Kasus Colab-Hub

Setelah setup selesai ([SETUP.md](SETUP.md)), alur kerja harian Anda sangat sederhana dan bebas friksi:
1. **Taruh file** (PDF scan, rekaman kajian, dataset, dump kitab) ke satu folder saja: **`Drive:/Colab-Hub/inbox/`**.
2. **Perintahkan lewat Gemini Chat** (atau ketuk 1-klik di **Telegram `/inbox`**).
3. **Tutup HP/laptop.** Pantau progres *live* di Telegram, terima grafik `preview_chart.png` langsung di chat, lalu minta Gemini Chat membaca hasil lewat `read_job_summary`.

---

## 1. Studi Kasus & Contoh Prompt di Gemini Chat

### Zona 1 — Media, Audio & Video Multimodal
- **Unduh video/audio ke Drive (default 720p H.264/MP4 + `yt_metadata.json`):**
  > "Unduh video YouTube ini ke Google Drive pakai `download_to_drive` di CPU (`mode: 'video'`, `max_height: 720`, `prefer_h264: true`, `extract_metadata: true`)."
- **Transkripsi kajian Arab panjang + SRT + deck Anki:**
  > "Cek isi `inbox/` di Drive, lalu transkrip file `kajian_nahwu_01.mp3` pakai `audio_lecture_pipeline` di GPU T4 dengan `language: 'ar'`, `denoise: true`, `export_srt: true`, dan `export_anki: true`."
- **Analisis Video Multimodal (Audio + Slide OCR / VLM Scene `Qwen3-VL-8B-Instruct`):**
  > "Jalankan `video_multimodal_intel` di GPU `l4` pada `inbox/kuliah_sharf.mp4` dengan `language: 'ar'`, `visual_mode: 'hybrid'`, `sampling_strategy: 'smart_hybrid'`, `max_keyframes: 90`, `tashkeel: true`, dan `analysis_focus: 'tabel wazan sharf dan papan tulis'`."
- **Pipeline 2 Tahap Hemat Compute Units (CPU → GPU):**
  > "Jalankan pipeline 2 tahap: Tahap 1 pakai CPU untuk `download_to_drive` link YouTube kajian ini (`mode: 'video'`, `max_height: 720`, `extract_metadata: true`), lalu Tahap 2 otomatis pakai GPU `l4` untuk `video_multimodal_intel` (`visual_mode: 'hybrid'`) dari hasil Tahap 1 (`$PREV_OUTPUT`)."
- **Pre-warm Cache `.tar.zst` Model Visi/Embedding/OCR (Hemat CU di Profil CPU `0.08 CU/jam`):**
  > "Jalankan `bootstrap_hub` di CPU dengan `warm_caches: ['nuqta', 'qwen3_vl_8b', 'qwen3_embedding_4b', 'qwen3_reranker_4b', 'camelbert_ca']` agar bobot Nuqta OCR, Qwen3-VL-8B-Instruct, Qwen3-Embedding-4B, Qwen3-Reranker-4B, dan CAMeLBERT-CA tersimpan atomik & terverifikasi di `Drive:/Colab-Hub/cache/`."
  *(Catatan: Pada job GPU `video_multimodal_intel`, auto-upload cache >2,5 GB otomatis dilewati agar tidak membuang CU — kecuali Anda menyetel `cache_upload_large: true` — dan akan mencetak rekomendasi warmup `bootstrap_hub` di `SUMMARY_FOR_GEMINI.md`. Resume checkpoint lintas-VM juga langsung melompati Fase 1/2/3 yang sudah selesai tanpa membangun ulang venv atau mengunduh ulang cache.)*

### Zona 2 — OCR Kitab Arab & Manuskrip
- **OCR kitab cetak Arab/RTL (default GPU `Nuqta-Arabic-OCR-4B`, atau CPU hemat CU via `waraqa`):**
  > "Lihat daftar PDF di `inbox/`, lalu jalankan `ocr_pdf_to_drive` (engine `nuqta`, GPU `l4`) untuk `al-khashaish-j1.pdf`." *(Untuk kitab cetak tanpa GPU, pilih `engine: 'waraqa'` yang otomatis berjalan di `cpu`.)*
- **OCR manuskrip klasik (Kraken — Lab Meja D):**
  > "Jalankan `ocr_pdf_to_drive` dengan `engine: 'kraken'` di GPU `t4` pada folder gambar manuskrip `inbox/ms_nahwu_04`."
- **Membaca hasil tanpa mengunduh file besar:**
  > "Ambil ringkasan hasil job `job_xxxxxxxx` pakai `read_job_summary`, lalu buatkan daftar isi dan catatan tahqiq dari hasilnya."

### Zona 3 — Riset Arab & Turats (Shamela + OpenITI)
- **Tarik kitab terarah dari Shamela MCP (mode sopan, otomatis isi `author`/`death_ah`/`century_h` & lewati unduhan `drive_input`):**
  > "Jalankan `shamela_bulk_export` di CPU (`source: 'shamela_mcp'`, `book_ids: ['1234']`, `max_pages: 200`, format `jsonl` dan `obsidian`, `preserve_citations: true`, `min_arabic_words: 5`, `flag_frontmatter: true`)."
- **Ekstrak korpus raksasa OpenITI / Dump Drive tanpa membebani server Shamela:**
  > "Jalankan `shamela_bulk_export` dengan `source: 'openiti'` membaca folder `corpora/openiti_nahwu` dan ekspor ke `jsonl` + vault Obsidian."
- **Fan-In & Penggabungan Banyak Korpus (`merge_corpora` + `drive_inputs`):**
  > "Gabungkan hasil dari beberapa tahap (`drive_inputs: ['$STAGE_0', '$STAGE_1']`), lintas pipeline (`$JOB:<job_id>`), atau file `.md`/`.txt` terpisah memakai `merge_corpora` (otomatis menduplikasi-bersih Drive ID, menyeragamkan schema 15-field JSONL/Parquet, menamai `book_<slug_sha8>.md` unik NFC, melengkapi `author`/`death_ah`/`century_h`, menyaring halaman titik via `min_arabic_words=5`, menandai `is_frontmatter`, membersihkan HTML/MathML/Telegram pada `.md`, mencatat warning jika ada sumber 0-record atau repetition loop OCR, serta menghormati `gpu_profile: 'cpu'` eksplisit) untuk menghasilkan `corpus.jsonl`, `corpus.parquet`, `book_<slug_sha8>.md`, dan `index_manifest.json`."
- **Cross-Pipeline Chaining & Fast Inspection (`depends_on_job_id`, `read_drive_artifact`, `run_quick_cell`):**
  > "Submit pipeline lanjutan dengan `depends_on_job_id: 'job_parent_123'`, lalu baca artifak JSON secara bertahap lewat `read_drive_artifact` (Range header) atau jalankan inspeksi Python cepat pada GPU idle lewat `run_quick_cell`."

### Zona 4 — Eksperimen Bebas (`custom_script`) & Modul Pribadi
- **Menjalankan skrip Python/GPU ad-hoc:**
  > "Jalankan `custom_script` di GPU `t4` untuk memproses file `inbox/corpus.jsonl` menggunakan Python, buat grafik distribusi frekuensi ke `/tmp/job_output/preview_chart.png` (≤ 1,5 MB), dan tulis ringkasan ke `/tmp/job_output/SUMMARY_FOR_GEMINI.md`."
  - **Kontrak path & env `custom_script`:** `drive_input` (baik file tunggal maupun folder) selalu tersedia di `/tmp/job_input/` dan env `JOB_INPUT_DIR` (jika berupa file tunggal, path file tersebut juga diekspor di `JOB_INPUT_FILE`). Semua output yang ditulis ke `/tmp/job_output/` atau `$JOB_OUTPUT_DIR` (termasuk subdirektori) otomatis disinkronkan, dicatat di `SUMMARY_FOR_GEMINI.md`, dan diunggah ke Google Drive.
- **Memakai ulang fungsi Python pribadi (`custom_modules/`):**
  Simpan file utilitas Anda (mis. `arabic_clean.py`) ke `Drive:/Colab-Hub/custom_modules/`. Setiap job otomatis mengunduhnya ke `/tmp/custom_modules/` dan menambahkannya ke `PYTHONPATH`, sehingga `custom_script` tinggal menulis `import arabic_clean`.

---

## 2. Mengoperasikan Telegram Interactive Control Center

Ketik salah satu slash command berikut di chat bot Telegram Anda:

| Perintah | Fungsi |
| :--- | :--- |
| `/menu` | Membuka panel utama (status GPU/CPU live, jumlah antrian, preferensi hardware/fallback, umur OAuth Google hari ke-X/7, dan navigasi). |
| `/status` | Daftar semua job aktif & antrian dengan tombol cepat `[📜 Log]` dan `[🛑 Stop]`. |
| `/gpu` | Membuka panel **Pengaturan GPU/CPU & Fallback Otomatis** (disaring otomatis sesuai GPU yang tersedia di akun Colab Anda; atau ketik cepat mis. `/gpu t4`, `/gpu t4-hm`, `/gpu g4`, `/gpu a100-hm`, `/gpu auto`, `/gpu strict`). |
| `/kunci_gpu` | Membuka panel **Kunci GPU Khusus & Auto-Hunter** dengan tombol utama **🎯 Buru GPU Apa Saja (Cepat)** (`l4 → l4_highmem → t4_highmem → t4`) serta pilihan GPU *eligible* spesifik (`T4`, `T4-HM`, `L4`, `G4`, `A100`, `A100-HM`, dst.). Auto-Hunter berburu otomatis hingga 60 menit di background, mendukung adopsi 0 detik jika sudah ada runtime aktif, keep-alive ping kernel tiap 10 menit, dan tombol 1-klik hapus runtime nyasar jika kena `412`. |
| `/lepas_gpu` | Melepas kunci & mematikan GPU yang menyala (`/gpu_off` untuk mematikan GPU/CPU yang menganggur; tambahkan `force` bila ingin menghentikan job aktif). |
| `/cu` | Melihat tier langganan Colab (`get_subscription`), estimasi sisa saldo Compute Units (CU), rekap 7/30 hari, & riwayat pemakaian CU per job terakhir. |
| `/setcu <angka>` | Mengkalibrasi saldo CU awal sesuai halaman *Resources* Google Colab Anda (mis. `/setcu 95.5`) agar estimasi sisa saldo selalu sinkron. |
| `/inbox` | **Inbox Quick Run:** menampilkan isi `Drive:/Colab-Hub/inbox/` (folder diurutkan di atas, mendukung buka folder bersarang, paginasi 10 item/halaman dari hingga 50 item, dan opsi jalankan satu folder penuh). |
| `/stopall` | **Darurat:** membuka layar konfirmasi 1-tap untuk mematikan semua GPU aktif, antrian, dan job `awaiting_auth`. |
| `/auth` | Cek umur token Google (siklus 7 hari) dan dapatkan tombol **Re-Auth 1-Klik**. |

### Alur Kartu Job Live (*Live Job Cards*)
Setiap job memiliki **kartu pesan tersendiri** (terpisah dari pesan `/menu`, sehingga progres live tidak pernah menimpa menu Anda):
- **Saat Berjalan:**
  - `[🔄 Refresh]` — segarkan kartu dari SQLite DO.
  - `[📜 Live Log]` — kirim balasan baru berisi 40 baris terakhir `/tmp/job.log` dari Colab (batas 4 detik, fallback otomatis ke SQLite log).
  - `[🛑 Stop Job]` — batalkan job secara asinkron dan langsung jadwalkan `delete_runtime`.
- **Saat Selesai (`completed`):**
  - Kartu menampilkan durasi total, estimasi pemakaian (`~X.XX CU`), daftar file output + ukuran, tombol `[📂 Buka Drive]`, dan `[📄 Lihat Ringkasan]` (mengirim balasan baru ≤ 3.500 karakter tanpa menghapus kartu).
  - Jika job menghasilkan `preview_chart.png` (≤ 1,5 MB), bot otomatis mengirim gambar grafik lewat `sendPhoto` langsung ke chat Anda.
- **Saat Gagal / Timeout / Dibatalkan:**
  - Kartu menampilkan durasi + estimasi pemakaian (`~X.XX CU`), tombol `[🔁 Resume Checkpoint]` untuk melanjutkan dari item terakhir di `_checkpoint.json` pada folder Drive yang sama, plus `[📜 Lihat Log Error]`.

### Inbox Quick Run (Tanpa Membuka Gemini)
1. Upload PDF, audio, dataset, atau rapikan ke dalam subfolder di `Drive:/Colab-Hub/inbox/` dari HP/laptop.
2. Ketik `/inbox` di Telegram (atau buka lewat `/menu` → **📥 Inbox Quick Run**):
   - Folder (`📁`) tampil di bagian atas dan dapat diketuk untuk membuka isinya secara bertingkat (lengkap dengan path *breadcrumb* `Drive:/Colab-Hub/inbox/...`, tombol kembali ke folder induk `⬅️ Kembali ke ...`, dan `🏠 Menu Utama`).
   - Jika folder berisi lebih dari 10 item, gunakan tombol `⬅️ Sebelumnya` / `Berikutnya ➡️` untuk berpindah halaman (hingga 50 item per folder).
   - Di dalam subfolder, Anda dapat mengetuk satu file (`📄`) untuk memproses file tersebut saja, atau mengetuk `[⚡ Jalankan Folder Ini]` untuk memproses seluruh isi subfolder sekaligus sebagai `drive_input`.
3. Bot otomatis menebak tugas & mesin awal (mis. `.pdf` / folder → `📄 Salin Teks PDF`, `.mp3` → `🎙️ Transkrip Audio`).
   - **Jika sudah ada GPU yang sedang menyala (atau sedang dinyalakan via `/kunci_gpu`):** Bot otomatis memakai GPU yang sudah menyala tersebut, **menyembunyikan tombol pilih GPU**, dan tetap mempertahankan GPU tersebut meskipun Anda berganti tugas.
   - **Jika belum ada GPU yang menyala:** Tombol `[⚙️ Pilih GPU]` muncul di bagian bawah (pilihan disaring otomatis mengikuti `runtimeSpecs` akun Colab Anda; memilih `G4`, `A100`, atau `A100-HM` memunculkan peringatan `⚠️ HIGH COST`).
4. Langsung di layar konfirmasi yang sama, ketuk salah satu tombol tugas berlabel pendek non-teknis bila ingin mengganti tugas (`📄 Salin Teks PDF`, `🎙️ Transkrip Audio`, `✨ Jernihkan Media`, `📖 Cetak PDF Rapi`, `📊 Olah Data Tabel`, `📚 Ambil Kitab`, `🔍 Teliti Kata Arab`, `🔊 Ukur Suara Arab`, `✍️ Cek Syair Arab`), lalu ketuk `[✅ Konfirmasi Jalankan]` (aman terhadap klik dobel!). Jika menekan `[❌ Batal]`, bot mengembalikan Anda tepat ke folder & halaman Inbox terakhir.

---

## 3. Guardrail Biaya, Checkpoint Resume & Siklus OAuth 7 Hari

- **Guardrail Biaya Tinggi (`confirm_high_cost`):** Setiap job dari Gemini yang meminta `gpu_profile: "g4"` / `"a100"` / `"a100_highmem"` atau `max_runtime_minutes > 120` tidak langsung dieksekusi — MCP mengembalikan pesan konfirmasi agar Gemini meminta persetujuan Anda terlebih dahulu sebelum memanggil ulang dengan `confirm_high_cost: true`.
- **Partial Resume pada Pipeline Multi-Tahap:**
  - Jika Tahap 1 gagal, Tahap 2 otomatis ditahan dengan status `blocked_by_failure`.
  - Me-resume Tahap 1 otomatis membuka kembali Tahap 2 ke `queued`.
  - Jika Tahap 1 sudah `completed` dan Tahap 2 yang gagal, me-resume Tahap 2 hanya mengulang Tahap 2 dari checkpoint-nya tanpa mengulang Tahap 1.
- **Siklus OAuth 7 Hari (Gmail Personal):**
  - **Hari ke-6:** Bot otomatis mengirim tombol perpanjangan 1-klik (tetap bekerja walau 0 job berjalan sepanjang minggu).
  - **Kedaluwarsa sebelum job mulai:** Job masuk `awaiting_auth` (tidak hilang!) dan langsung jalan otomatis begitu Anda ketuk link re-auth.
  - **Kedaluwarsa di tengah job panjang (>60 menit):** Colab runner menerima HTTP `503 google_reauth_required`, pause sopan hingga 15 menit sambil menjaga heartbeat tetap aktif, lalu melanjutkan upload ke Drive begitu Anda ketuk link re-auth di Telegram.
