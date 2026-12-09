# Panduan Developer Recipe & Colab Runner (`runner/` & `recipes/`)

Semua logika komputasi berat Python tinggal di repositori GitHub ini (`runner/` dan `recipes/`), terpisah dari Cloudflare Worker. Artinya, Anda dapat memperbaiki bug recipe atau menambahkan recipe Wave 2 hanya dengan `git push` — **tanpa perlu redeploy Cloudflare Worker** (kecuali saat mendaftarkan metadata recipe baru di `src/recipes/registry.ts`).

---

## 1. Siklus Eksekusi di Google Colab Pro (`runner/colab_runner.py`)

1. **Bootstrap Base64 (`src/colab/bootstrap.ts`):**
   - Worker meng-encode `job_config.json` dalam UTF-8 Base64 (bebas bug escaping untuk teks Arab, LaTeX, maupun triple-quote Python).
   - Mengunduh `runner/colab_runner.py`, `runner/drive_io.py`, `runner/uv_env.py`, `runner/reporting.py`, `recipes/<recipe>.py`, dan `recipes/constraints/<recipe>.txt` (opsional, plus `common.txt`/`ocr.txt`/`audio.txt`, memakai `_gh_tok` di memori jika repo privat lalu langsung `del _gh_tok`). Khusus untuk `video_multimodal_intel`, bootstrap juga mengunduh modul worker `runner/workers/video_{audio,vision,omni}_worker.py` (dan `video_multimodal_omni.txt` saat `visual_mode === "omni"`).
   - Meluncurkan `colab_runner.py` terpisah (`start_new_session=True`) dan mengembalikan `BOOTSTRAP_OK` dalam `<1 detik`.
2. **Keamanan, Redaksi Log & Heartbeat Daemon:**
   - `colab_runner.py` langsung membaca lalu **`unlink("/tmp/job_config.json")`** sehingga `job_secret` hanya hidup di memori proses runner.
   - Seluruh pesan `progress`, `completed`, dan traceback `failed` disensor otomatis lewat `redact_secrets(...)` sebelum dikirim ke webhook agar `hf_token`, `job_secret`, token OAuth `ya29.*`, `ghp_*`, `Bearer`, dan `X-Job-Secret` tidak pernah bocor ke SQLite atau Telegram.
   - Mengirim webhook `started` dalam ~2 detik (sebelum instalasi `uv` atau unduh cache) agar tidak terkena watchdog 3 menit.
   - Menjalankan thread daemon heartbeat setiap **60 detik** disertai telemetri kesehatan runtime non-blocking (timeout ≤ 2d: VRAM `nvidia-smi`, RAM `/proc/meminfo`, dan sisa disk `/tmp` `shutil.disk_usage`) serta flush `stdout`/`stderr`; jika Worker mengembalikan `401 Unauthorized` (job dibatalkan/timeout), thread langsung menghentikan process group dan keluar.
3. **Token Broker & Mid-Job OAuth Rescue (`runner/drive_io.py`):**
   - Mengambil `drive_access_token` segar setiap 45 menit dari `POST /api/jobs/:id/tokens` (beserta `hf_token` oportunistik untuk allowlist 8 resep first-party HF — **tidak pernah** untuk `custom_script` tanpa `needs_hf_token: true`).
   - Jika Worker membalas **HTTP `503 google_reauth_required`**, runner menunggu sopan (retry tiap 30 detik, maks 15 menit) hingga Anda klik link re-auth di Telegram.
   - Upload file besar (> 8 MB) ke Drive memakai **resumable chunked streaming 8 MB** (`Content-Range`) dengan dukungan heartbeat `<= 45s` (`on_heartbeat`) dan pembatalan cepat `JobRevokedError`.
4. **Cache 5 TB Atomik (`Drive:/Colab-Hub/cache/`):**
   - Di Linux Colab, memakai `.tar.zst` (fallback `pigz -1` / `gzip -1` `.tar.gz` jika `zstd` tidak ada) + staging hardlink (`os.link`) untuk bobot multi-GB.
   - Hash SHA-256 disimpan di metadata Drive `appProperties.sha256` (satu objek atomik, tidak pernah desync).
   - Diunggah dengan nama unik `<bundle>.<job_id>.tar.zst.tmp`, di-rename ke `<bundle>.tar.zst`, lalu duplikat lama (`id != new_id`) dihapus otomatis.
   - Pada job GPU `video_multimodal_intel`, auto-upload cache > **2,5 GB** (dihitung dengan deduplikasi inode hardlink/symlink) dilewati (`miss_skipped_large_on_gpu`) agar tidak membuang CU, kecuali `cache_upload_large: true`, dengan rekomendasi warmup lewat `bootstrap_hub` di profil `cpu` (`0.08 CU/jam`).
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

1. **[recipes/bootstrap_hub.py](../recipes/bootstrap_hub.py)** — Verifikasi 6 subfolder `Colab-Hub/`, pre-warm cache `.tar.zst` atomik (`whisper`, `surya` via `MODEL_CACHE_DIR` Datalab S3 untuk `surya-ocr>=0.14,<0.18`, `qwen25_vl_4bit`, `qwen25_omni_7b`, `vllm_env` untuk `/tmp/venv_vllm`) dengan heartbeat, dan opsional unduh katalog `OpenITI_metadata_light.csv` ke `Drive:/Colab-Hub/corpora/`.
2. **[recipes/shamela_bulk_export.py](../recipes/shamela_bulk_export.py)** — Mode `shamela_mcp` (probe fail-fast 3 detik untuk `401`/`403`/Cloudflare HTML, `concurrency=1`, jeda jitter `1.0–1.5s`, default `max_pages=300`, checkpoint inkremental tiap `checkpoint_interval_pages` default `50` halaman & tiap selesai kitab dengan unggah langsung `partial_<book_id>.jsonl` + `_checkpoint.json` ke Drive, resume otomatis dari `last_page_id + 1`, serta batas `soft_slice_minutes` default `45` menit untuk `checkpoint_yield` auto-continuation tanpa melepas GPU terkunci), mode `openiti` (mendukung nama file OpenITI seperti `-ara1` / `.completed`), dan mode `drive_dump` (`.jsonl`/`.sqlite`/`.db`/`.txt`/`.md`), menghasilkan `corpus.jsonl`, `corpus.parquet` (bila `pyarrow`/`pandas` tersedia), `book_<id>.md` Markdown/Obsidian ber-frontmatter dengan sitasi `[ج X / ص Y]` tanpa duplikasi, dan `index_manifest.json`.
3. **[recipes/download_to_drive.py](../recipes/download_to_drive.py)** — `yt-dlp` (default 720p H.264/MP4 via `max_height`/`prefer_h264` + opsional `yt_metadata.json` chapters/heatmap/subtitles) & `aria2c` (`mode: "direct"`), mendukung `cookies_drive_id` dari `inbox/`, checkpoint per URL, dan `manifest.json`.
4. **[recipes/ocr_pdf_to_drive.py](../recipes/ocr_pdf_to_drive.py)** — Mendukung `engine: "surya" | "marker" | "kraken"` dengan `uv venv` (constraints `-c recipes/constraints/ocr.txt` yang mem-pin `surya-ocr>=0.14.0,<0.18.0`; cabang Surya memakai adaptor Python API `FoundationPredictor` + `inspect.signature`, rendering PDF `pypdfium2`, `MODEL_CACHE_DIR`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, batch VRAM-aware seperti `PDF_BATCH_SIZE=4` / `DETECTOR_BATCH_SIZE=2` di GPU `<= 16.5 GiB` T4, serta fallback adaptif per-halaman & skala `1.5`/`1.25` saat CUDA OOM; Kraken via binary konsol terisolasi), sync cache OCR atomik ber-heartbeat ke Drive 5 TB, dan checkpoint per file.
5. **[recipes/audio_lecture_pipeline.py](../recipes/audio_lecture_pipeline.py)** — `Faster-Whisper large-v3-turbo` (membundel `nvidia-cublas-cu12`/`nvidia-cudnn-cu12`, injeksi `LD_LIBRARY_PATH` lewat `runner/uv_env.py`, pra-konversi WAV 16kHz mono via `ffmpeg` + `wave`/`numpy` untuk bypass PyAV 16+, fallback CPU `int8` ketat khusus error shared-lib via `is_cuda_shared_lib_error`), opsional `demucs` (`denoise: true`), opsional `pyannote/speaker-diarization-3.1` (`diarize: true` + `HF_TOKEN`), ekspor `.transcript.md`, `.segments.json`, `.srt`, `.speakers.json`, dan `.apkg` Anki (`genanki`).
6. **[recipes/custom_script.py](../recipes/custom_script.py)** — Menjalankan `params["custom_code"]` dalam subprocess dengan environment ter-sanitasi (nol secret Worker, tidak menerima `HF_TOKEN` oportunistik tanpa `needs_hf_token: true`; otomatis mewarisi `PYTHONPATH=/tmp/custom_modules` dan `JOB_INPUT_DIR`/`JOB_OUTPUT_DIR`/`LAB_CACHE_DIR`).

---

## 4. Referensi 18 Recipe Wave 2 (Aktif)

7. **[recipes/video_multimodal_intel.py](../recipes/video_multimodal_intel.py)** *(+ `runner/workers/video_{audio,vision,omni}_worker.py`)* — Analisis video multimodal 4-fase dengan isolasi multi-venv (`/tmp/venv_audio`, `/tmp/venv_vision`, `/tmp/venv_omni`): ASR Faster-Whisper, sampler keyframe 3-lapis VFR-safe (scene + heartbeat + deictic trigger AR/ID/EN ber-cooldown 6s), backend pluggable (`slides_ocr`, `scene_vlm`, `hybrid`, `omni`), konsistensi bahasa output VLM/Omni (dengan `visible_text` selalu verbatim), resume checkpoint lintas-VM (melewati venv & cache bila keyframe sudah selesai), guard auto-upload cache GPU 2.5 GB (`cache_upload_large`), dan temporal alignment (`multimodal_full.md`, `multimodal_timeline.json`, `keyframes/`, `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md` ≤ 58 KB UTF-8).
8. **[recipes/data_crunch.py](../recipes/data_crunch.py)** — Analitik tabular multi-GB (`.csv`, `.tsv`, `.parquet`, `.jsonl`, `.json`, `.xlsx`) dengan `DuckDB`, `Polars`, dan `Matplotlib` RTL-safe (`runner/reporting.py`), menghasilkan `output.parquet`, `profile.json`, `report.pdf`, `preview_chart.png` (≤ 1,5 MB), dan `SUMMARY_FOR_GEMINI.md`.
9. **[recipes/publish_document.py](../recipes/publish_document.py)** — Typesetting Arabic RTL kualitas cetak via `Typst` (default, biner Linux statis ter-cache di Drive), `XeLaTeX` (2-pass + font `Amiri`/`Scheherazade New`), dan `Pandoc` (PDF & opsional `book.epub`).
10. **[recipes/lab_morphology_semantics.py](../recipes/lab_morphology_semantics.py)** *(Meja A)* — Morfologi & evolusi semantik diakronik (2H–9H): `CAMeL Tools` (`disambiguator: "bert"` CAMeLBERT-CA atau `"mle"`) + `BAAI/bge-m3` + `FAISS` (dijalankan dalam 2 subprocess terpisah agar 100% VRAM T4 bebas antar-tahap) + opsional `Stanza` UD.
11. **[recipes/lab_acoustic_phonetics.py](../recipes/lab_acoustic_phonetics.py)** *(Meja B)* — Fonetik akustik `'Ilm al-Ashwat`: `Parselmouth` (Praat), `Librosa`, dan opsional `Wav2Vec2-XLSR-Arabic` untuk $F_0$, formant $F_1$/$F_2$/$F_3$, durasi nukleus/mad (ms), VOT, Praat `.TextGrid`, dan spektrogram 3-panel.
12. **[recipes/lab_arudh_stylometry.py](../recipes/lab_arudh_stylometry.py)** *(Meja C)* — Mesin `'Arudh` 16 *bahr* deterministik (lengkap dengan *zihafat*/*ilal*, sanitasi Markdown/OCR, Poetry Gate `input_mode: "auto" | "poetry_only" | "mixed_prose"`, sampling merata `max_verses`, kalibrasi `confidence`, dan PDF Arab HarfBuzz via `fpdf2` + `uharfbuzz`) + opsional `ByT5` neural (`arudh_model: "drive:<nama>"` / `"models/<nama>"` untuk model hasil `finetune_model`, atau repo HF) + stilometri Burrows' Delta *huruf ma'ani* (beserta profil univariat & *intra-document rolling Delta* otomatis untuk dokumen tunggal).
13. **[recipes/media_restore_upscale.py](../recipes/media_restore_upscale.py)** — Restorasi foto/video GPU modern pada Python 3.11/3.12 via `spandrel` (`RealESRGAN_x2plus`/`x4plus` bertile), `spandrel-extra-arches` (`CodeFormer`), dan `Practical-RIFE` / fallback `ffmpeg minterpolate`, dengan pratinjau Before/After `preview_chart.png`.
14. **[recipes/finetune_model.py](../recipes/finetune_model.py)** — Fine-tuning `Unsloth` QLoRA, `PEFT` + `bitsandbytes`, atau `ByT5` Seq2Seq dengan streaming checkpoint per-epoch (`@@COLAB_HUB_EVENT` → `_ckpt_latest.tar.zst` di `job_output`), pelindung `overwrite: false`, dan penyimpanan adapter final ke `Drive:/Colab-Hub/models/<model_name>/` (langsung interoperabel dengan `lab_arudh_stylometry`).
15. **[recipes/obsidian_vault_builder.py](../recipes/obsidian_vault_builder.py)** *(+ `runner/obsidian_{ingest,semantics,render}.py`)* — Menggabungkan 1..N sumber heterogen (OCR PDF Markdown, Shamela `corpus.jsonl` tanpa duplikasi sibling `.md`, OpenITI `-ara1`/`mARkdown`, dan teks biasa) menjadi satu Vault Obsidian siap pakai menggunakan embedding GPU `BAAI/bge-m3` (`uv` venv terisolasi, FP16 + OOM backoff, cache inkremental SHA-256 terikat `model_name`). Menghasilkan `00_Peta_Utama.md`, `00_Peta_Visual.canvas` (JSON Canvas v1.0), `01_Buku/` (teks asli verbatim + sitasi `[ج/ص]` + tautan lintas-buku `[[wikilink]]`), `02_Peta_Tema/`, zona aman `03_Catatan_Saya/`, konfigurasi `.obsidian/` (Graph View warna + CSS Arab RTL), serta arsip `.zip` opsional. Mode `update` selalu menulis ke snapshot folder Drive baru tanpa memodifikasi folder asal dan menjaga catatan/canvas pribadi tetap utuh.
16. **[recipes/merge_corpora.py](../recipes/merge_corpora.py)** *(Zona `turats`, default `cpu`, mendukung semua profil GPU termasuk `l4`)* — Resep fan-in untuk menggabungkan banyak folder korpus dari `drive_input` dan `drive_inputs` (`$STAGE_0`..`$STAGE_4`, `$JOB:<job_id>`, Drive ID/URL). Membaca seluruh `corpus.jsonl` dan `partial_*.jsonl`, melakukan deduplikasi deterministik berdasarkan `(book_id, page_id)` dengan menjaga urutan buku & halaman, lalu menghasilkan `corpus.jsonl`, `corpus.parquet`, `book_<id>.md` (dengan sitasi `[ج X / ص Y]`), `index_manifest.json`, dan `SUMMARY_FOR_GEMINI.md`.
17. **[recipes/query_semantic_index.py](../recipes/query_semantic_index.py)** *(Zona `turats`, default `t4`)* — Pencarian semantik cepat + cross-encoder reranking (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`) atas `semantic.index` FAISS atau `.colab_hub/embeddings.npz` Obsidian dengan sitasi verbatim `[الكتاب، ج / ص]`.
18. **[recipes/lab_tashkil_pipeline.py](../recipes/lab_tashkil_pipeline.py)** *(Zona `turats`, default `t4`)* — Harakatisasi massal neural Arab (`camel_tashkeel` CAMeLBERT-MSA dengan auto-download `camel_data`, atau `catt` via `catt_model_id` opsional; `auto` default ke `camel_tashkeel` bila `catt_model_id` kosong) dengan preservasi harakat existing, checkpoint Drive inkremental per 50 halaman, dan `soft_slice_minutes` `checkpoint_yield`.
19. **[recipes/lab_text_alignment.py](../recipes/lab_text_alignment.py)** *(Zona `turats`, default `t4`)* — Deteksi intertekstualitas (*Tanaṣṣuṣ* & *Muqābalah*) 2 tahap: MinHash/LSH n-gram shingling + GPU `BAAI/bge-m3` cosine similarity lintas kitab (`alignments.parquet`, `alignments.json`, matriks RTL `preview_chart.png`, `report.pdf`).
20. **[recipes/lab_turats_network.py](../recipes/lab_turats_network.py)** *(Zona `turats`, default `t4`)* — Pembangun jejaring tokoh (`PERSON`), lokasi (`LOC`), dan sanad (`أنشدني`/`حدثني`/`أخبرني`/`قال`) berbasis CAMeLBERT NER + normalisasi kunyah/nasab + `networkx` (`network.graphml`, `entities.parquet`, `obsidian_entity_notes/`).
21. **[recipes/lab_diachronic_lexicon.py](../recipes/lab_diachronic_lexicon.py)** *(Meja E — Zona `turats`, default `t4`)* — Induksi cabang makna (*word sense induction*) & pelacakan pergeseran semantik diakronik menggunakan *token-level contextual hidden states* (rata-rata 4 layer terakhir `CAMeL-Lab/bert-base-arabic-camelbert-ca`, berbagi cache `lab_meja_a_hf` & `camel_data_bert`), reduksi dimensi `UMAP` (fallback PCA), klastering `HDBSCAN` (fallback aman sampel kecil), kalkulasi *Jensen-Shannon Divergence* (JSD) & *Cosine Drift* antar-kelompok (`century`/`book`/`region`), serta pencatatan *awwal isti'mal* ber-sitasi `[ج / ص]` (`sense_clusters.parquet`, `drift_metrics.json`, `preview_chart.png` UMAP + JSD RTL-safe, `report.pdf`, `SUMMARY_FOR_GEMINI.md`).
22. **[recipes/lab_nahwu_syntax_profiler.py](../recipes/lab_nahwu_syntax_profiler.py)** *(Meja G — Zona `turats`, default `t4`)* — Profil sintaksis & uji kaidah Nahwu berbasis batch `Stanza` Arabic UD (`padt`, cache `stanza_ar_padt`) VRAM-aware: rasio *jumlah fi'liyyah* vs *jumlah ismiyyah*, *Mean Dependency Distance* (MDD) & kedalaman pohon sintaksis, distribusi relasi UD (`nsubj`, `obj`, `obl`, `advcl`, `acl`), frekuensi *taqdim wa ta'khir*, serta ekstraksi contoh kalimat ber-sitasi untuk konstruksi *syart*, *hal*, *istithna*, dan *taqdim* (`syntax_profile.parquet`, `constructions.jsonl`, `syntax_summary.json`, `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`).
23. **[recipes/lab_vllm_linguistic_miner.py](../recipes/lab_vllm_linguistic_miner.py)** *(Meja K — Zona `turats`, default `l4`, `+ runner/workers/vllm_batch_worker.py` + `recipes/constraints/vllm.txt`)* — Ekstraktor *'Ilal Nahwiyyah*, *Syawahid Syi'riyyah*, tindak tutur (*Khabar/Insya'*), atau skema JSON kustom (`task_preset: "ilal_nahwiyyah" | "syawahid_syiriyyah" | "speech_acts" | "custom_schema"`) berjalan di `/tmp/venv_vllm` terisolasi (`system_site_packages=False`) dengan *guided JSON decoding*, deteksi VRAM otomatis (L4 24GB → `Qwen/Qwen2.5-14B-Instruct-AWQ`, A100 40/80GB → `Qwen/Qwen2.5-32B-Instruct-AWQ`), dan checkpoint inkremental Drive tiap 50 halaman (`extractions.jsonl`, `extractions.parquet`, `miner_stats.json`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`).
24. **[recipes/lab_balaghah_rhetoric.py](../recipes/lab_balaghah_rhetoric.py)** *(Meja F — Zona `turats`, default `l4`, kompatibel CPU/T4/L4/A100)* — Laboratorium *Balaghah*, *Badi'*, & deteksi *Majaz* hibrida 2 lapis: (a) deterministik-fonologis (*saj'* berima *fashilah*, *jinas tamm/naqis/qalb* via jarak edit konsonan, *tibaq ijab/salb* & *muqabalah* via kamus antonim Arab klasik 16 sumbu semantik, indeks gaya *matbu'* vs *masnu'*); (b) neural opsional (`enable_majaz_llm`, default `true` di L4/A100) memanggil `/tmp/venv_vllm` untuk *isti'arah*, *tasybih*, *kinayah*, dan *majaz mursal* (`rhetoric_profile.parquet`, `rhetoric_examples.jsonl`, heatmap `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`).

---

## 5. Catatan Lisensi Paket Runtime Pihak Ketiga

Repositori `colab-hub-mcp` berlisensi **MIT** (lihat [LICENSE](../LICENSE)) dan **tidak** membundel maupun mendistribusikan ulang library AI/ML atau bobot model pihak ketiga. Paket dan bobot yang diinstal secara dinamis di dalam VM Google Colab pribadi pengguna saat runtime melalui `uv pip install`, `apt-get`, atau `recipes/constraints/*.txt` tetap tunduk pada ketentuan lisensi upstream masing-masing, antara lain:
- **GPL-3.0 / GPL-2.0:** `surya-ocr`, `marker-pdf`, `praat-parselmouth` (Praat), `aria2c`.
- **Non-Commercial Research Runtime License (S-Lab 1.0):** bobot `CodeFormer` (`codeformer.pth`) & `spandrel-extra-arches` (hanya diunduh saat pengguna memilih `media_restore_upscale` dengan `mode: "face_restore"`).
- **Apache-2.0 / MIT / BSD:** `duckdb`, `polars`, `typst`, `camel-tools`, `faiss-cpu`, `spandrel`, `faster-whisper`, `demucs`, `kraken`, `peft`, `trl`, `transformers`, `unsloth`, `vllm`, `scikit-learn`.
