# Colab-Hub: Cloudflare–Colab Async MCP Orchestrator & Interactive Control Center

**[English](README.md)** | **Bahasa Indonesia**

[![CI](https://github.com/Wontclogpores/colab-hub-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Wontclogpores/colab-hub-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Cloudflare Workers Free Plan](https://img.shields.io/badge/Cloudflare%20Workers-Free%20Plan%20(%240%2Fmo)-F38020?logo=cloudflare&logoColor=white)](https://workers.cloudflare.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8%2B-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

**Colab-Hub** adalah server **Remote Streamable HTTP MCP** pribadi (**\$0/bulan di Cloudflare Workers Free Plan**) yang mengubah **Google Colab Pro** (`CPU` / `CPU-HR` / `T4` / `T4-HM` / `L4` / `L4-HM` / `G4` / `A100` / `A100-HM`) menjadi mesin komputasi asinkron jarak jauh yang dikendalikan langsung dari **Gemini Chat**, dengan **Google Drive 5 TB (`Drive:/Colab-Hub/`)** sebagai gudang input/output & cache persisten, serta **Telegram** sebagai **Interactive Control Center** secara *real-time*.

---

## Mengapa Colab-Hub?

Gemini Chat sangat kuat untuk penalaran dan sintesis, tetapi membentur batas fisik ketika harus:
- Menjalankan model spesialis CUDA GPU (OCR kitab Arab/manuskrip via `Nuqta-Arabic-OCR-4B`/`Waraqa`/`Kraken`, transkripsi kajian panjang via `Cohere Transcribe 2.0` + `Demucs` + `Pyannote`, fonetik akustik `Parselmouth`/Praat & `Wav2Vec2-XLSR-Arabic`, morfologi & semantik Arab klasik `CAMeL Tools`/`CAMeLBERT-CA`/`Qwen3-Embedding-4B`/`Qwen3-Reranker-4B`/`Qwen3-14B/32B-AWQ`, visi multimodal `Qwen3-VL-8B-Instruct`, prosodi `ByT5`, restorasi video `CodeFormer`/`Real-ESRGAN`, hingga fine-tuning `Unsloth` QLoRA).
- Menggunakan bandwidth datacenter & binary sistem (`yt-dlp`, `aria2c`, `XeLaTeX`/`Typst`, `DuckDB`/`Polars`, `.apkg` Anki).
- Menjalankan job berdurasi menit hingga berjam-jam tanpa menyebabkan timeout pada MCP Gemini Chat atau kebocoran Compute Units (CU) Colab Pro.

---

## Arsitektur "4 Rumah"

```mermaid
flowchart TB
    subgraph UX["Klien & Kontrol Interaktif"]
        Gemini["Gemini Chat\nStreamable HTTP MCP\nPOST /mcp/:secret (<150ms write)"]
        TG["Telegram Control Center\nKartu Job Live · /menu Terpisah\nInbox Quick Run · Stop All GPUs"]
    end

    subgraph CP["Rumah 1: Cloudflare Worker Free Plan ($0/bln, ~79 KiB gzip)"]
        Router["Edge Router (src/router.ts)\nEdge Auth · Stateless list_capabilities · DO RPC"]
        DO["JobOrchestratorDO (SQLite Singleton)\nPartial Index · Schema Guard · Batched recomputeNextAlarm()\nMaks 1 Provision/Tick · Token Broker (503/401)"]
        Router --> DO
    end

    subgraph REPO["Rumah 2: GitHub Recipe Repo"]
        GH["runner/colab_runner.py\nrecipes/*.py + constraints/*.txt\n(Tambah recipe = 0 redeploy Worker)"]
    end

    subgraph EXEC["Rumah 3: Google Colab Pro VM (Ephemeral)"]
        Colab["Colab MCP Resmi (colaboratory.googleapis.com/mcp)\n1. create_runtime (idempoten UUID)\n2. execute_code (UTF-8 Base64 bootstrap)\n3. Detached runner + 180s heartbeat + uv venv\n4. delete_runtime (teardown asinkron terjamin)"]
    end

    subgraph STORE["Rumah 4: Google Drive 5 TB (Drive:/Colab-Hub/)"]
        Drive["inbox/ · outputs/<tanggal>_<slug>_<id>/\ncache/ (.tar.zst atomik + appProperties.sha256)\ncorpora/ · models/ · custom_modules/"]
    end

    Gemini -->|JSON-RPC 2.0| Router
    TG <-->|Webhook + Bot API| Router
    DO <-->|JSON-RPC · 0ms CPU wait| Colab
    Colab -->|HTTPS Raw / API Fetch| GH
    Colab -->|Pure-SQLite Webhook + Token Broker| Router
    Colab <-->|Direct Drive API v3 ~150-300 MB/s| Drive
    DO -->|Range <=64KB Summary & <=1.5MB PNG| Drive
```

---

## Peta Kemampuan 4 Zona (`Colab-Hub` — 28/28 Recipe Aktif, 14 MCP Tools)

Seluruh **28 recipe** (6 Wave 1 + 22 Wave 2) di [src/recipes/registry.ts](src/recipes/registry.ts) telah diimplementasikan, teruji otomatis di CI (Vitest + Python `unittest`, termasuk audit hardening 10 recipe Turats & Obsidian v1.9, Zone 3 Turats Meja H Semitik Komparatif & *Ishtiqāq Akbar* v1.10, Meja I Kolasi Manuskrip & *Stemma Codicum* v1.11, Meja J Fonologi Akustik *Qirāʾāt* & Kartografi *Lahajāt* Klasik v1.12, manajemen cache Drive `list_caches`/`prune_caches` & peringatan CU harian opsional non-blocking `daily_cu_alert_threshold` v1.13, cache `.tar.zst` idempoten, guard `only_existing_locked`, Zone 1 `hyperframes_render` + `FireRedTTS3`, Zone 3 Turats Batch A + Meja E/F/G/K, worker terisolasi `/tmp/venv_vllm` *guided JSON*, cross-pipeline chaining `depends_on_job_id`, fan-in `drive_inputs`/`$STAGE_N` + `merge_corpora`, preemption auto-recovery `rehunt_strict`, telemetri heartbeat VRAM/RAM/disk, `read_drive_artifact` dengan `as_image <= 256 KB`, `run_quick_cell`, GPU Auto-Hunter & per-profile cooldown, long-running checkpoint/soft-slice yield, & matriks keamanan allowlist `HF_TOKEN`), dan berstatus `runnable: true`.

### Wave 1 — Infrastruktur Inti, Media, OCR & Ekstraksi Turats (6 Recipe)

| Zona | Recipe | Default Profile | Ringkasan Kemampuan |
| :--- | :--- | :--- | :--- |
| **Zona 1: Media & Audio** | `download_to_drive` | `cpu` | Unduh cepat `yt-dlp` (default cap 720p H.264/MP4 via `max_height`/`prefer_h264` + `yt_metadata.json` chapters/heatmap/subtitel) & `aria2c` langsung ke Drive. |
| | `audio_lecture_pipeline` | `t4` / `l4` | `CohereLabs/cohere-transcribe-2.0` (Apache 2.0, auto BF16/FP16, word timestamps 10ms, macro-windowing VAD 5–8 menit anti-OOM, `clean`/`verbatim`) + `Pyannote` terisolasi (`enable_diarization: true`, `HF_TOKEN`), opsional `Demucs`, `.srt`, `.transcript.md` (`[MM:SS]`), Anki `.apkg`. |
| **Zona 2: Dokumen & OCR** | `ocr_pdf_to_drive` | `l4` (`cpu`–`a100`) | `Nuqta-Arabic-OCR-4B` (`nuqta`, default GPU PDF kitab Arab/RTL) + `Waraqa` (auto-route CPU ONNX) + `Kraken` (manuskrip — Meja D) + checkpoint per file. |
| **Zona 3: Riset Arab & Turats** | `shamela_bulk_export` | `cpu` (`t4` embed) | Tarik sopan Shamela MCP (`c=1`, jeda 1,0–1,5s, probe 3s, cap 300 hal, lewati unduhan `drive_input` yang tak terpakai) dengan auto-isi `author`/`death_ah`/`century_h`, filter `min_arabic_words=5`, penanda `is_frontmatter`/`is_backmatter` (termasuk daftar isi antar-jilid `فهرست الجزء` / `فهرس الموضوعات`), schema 15-field seragam JSONL/Parquet, ekspor NFC `book_<slug_sha8>.md`, pembersihan checkpoint ke `.tmp/`, soft-slice `checkpoint_yield` (default 45m), plus `openiti` (`-ara1`) / `drive_dump` menjaga `[ج X / ص Y]`. |
| **Zona 4: Setup & Eksperimen** | `bootstrap_hub` | `cpu` / `t4` | Setup Hari-0: verifikasi struktur `Drive:/Colab-Hub/`, pre-warm cache `.tar.zst` atomik (`cohere_transcribe`, `surya`, `waraqa`, `nuqta`, `qwen3_vl_8b`, `vllm_env`, `hyperframes_env`, `tts_fireredtts3`, `ace_step`, `qwen3_embedding_4b`, `qwen3_reranker_4b`, `camelbert_ca`) ber-isolasi `HF_HUB_CACHE` & guard ukuran payload, & metadata OpenITI. |
| | `custom_script` | Semua | Escape hatch Python bebas (≤ 64 KB) dengan env bersih tanpa secret Worker, input otomatis di `/tmp/job_input/` (`JOB_INPUT_DIR`, plus `JOB_INPUT_FILE` untuk file tunggal), dan sinkronisasi/unggah otomatis `/tmp/job_output/` (`JOB_OUTPUT_DIR`). |

### Wave 2 — Video Multimodal, Produksi Video HyperFrames, Big Data, Typesetting Arab, Obsidian Vault, Suite Riset Turats, Restorasi & Fine-Tuning (22 Recipe)

| Zona | Recipe | Default Profile | Ringkasan Kemampuan |
| :--- | :--- | :--- | :--- |
| **Zona 1: Media & Video** | `video_multimodal_intel` | `l4` (`t4`–`a100`) | Analisis video multimodal terisolasi multi-venv (`/tmp/venv_audio`, `/tmp/venv_vision`, `/tmp/venv_omni`) dengan modul worker terekstrak (`runner/workers/video_{audio,vision,omni}_worker.py`): `Faster-Whisper large-v3` + sampler keyframe 3-lapis VFR-safe (scene + heartbeat + deictic trigger AR/ID/EN ber-cooldown 6s) + pluggable backend (`slides_ocr` Surya `>=0.14,<0.18` + opsional Tashkeel, `scene_vlm` `Qwen/Qwen3-VL-8B-Instruct` [`vision_qwen3_vl_8b`], `hybrid` router) dengan konsistensi bahasa output VLM, resume checkpoint lintas-VM, guard auto-upload cache GPU 2.5 GB (`cache_upload_large`), dan temporal alignment (`multimodal_full.md`, `multimodal_timeline.json`, `keyframes/`, `preview_chart.png`, `report.pdf`). |
| | `media_restore_upscale` | `l4` / `a100` | `spandrel` Real-ESRGAN (upscale GPU 2×/4× bertile), `spandrel-extra-arches` CodeFormer face restore, Practical-RIFE / `ffmpeg minterpolate`, + pratinjau Before/After `preview_chart.png`. |
| | `hyperframes_render` | `l4` / `t4_highmem` | Pipeline video panjang HyperFrames 2-stage (`audio_only` FireRedTTS3 Base/Instruct + `ACE-Music/Ace-Step1.5` BGM worker + word timings -> `snapshot_qa` pratinjau <=256 KB -> `render_mp4` segmen ber-`checkpoint_yield` + `ffprobe`). |
| **Zona 2: Penerbitan & Data** | `publish_document` | `cpu` | Typesetting Arab RTL PDF/EPUB via `Typst` (default cepat), `XeLaTeX` (Amiri/Scheherazade), & `Pandoc`. |
| | `data_crunch` | `cpu_highram` / `cpu` | Analitik multi-GB CSV/Parquet/JSONL/Excel via `DuckDB`, `Polars`, & `Matplotlib` RTL-safe (`output.parquet`, `report.pdf`, `preview_chart.png`). *(Terverifikasi live di Colab Pro)* |
| | `obsidian_vault_builder` | `l4` (`t4`–`g4`) | Gabung banyak sumber (OCR PDF, Shamela, OpenITI, Markdown) jadi 1 Vault Obsidian dengan filter heading struktural/bernomor, kata fungsi (`وقال`/`فلما`/`بأنها`/`وإما`/`إلا`/`أنا`, *jārr+dhamir* `لكم`/`لهم`/`عليهم`/`فيهم`/`منهم`/`بهم`/`إليهم`, + kupas prefiks konjungsi `و` pada `ومصطلح`/`والتمام`), & nama pengarang/judul pada tema c-TF-IDF (dedup `الـ`), sanitasi YAML `tags` (tanpa `—`), normalisasi 100% NFC pada slug/folder/`manifest.json`/`00_Peta_Visual.canvas` (bebas `«»` di nama file, `section_title` YAML, & `# Heading`), propagasi `source_type` & `author`, normalisasi harakat sebelum `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL `truncate_dim=1024`, metadata `embedding_model` auto-re-embed untuk cache lama, `min_link_sim >= 0.65` + fallback 20%), `cssclasses: ["colab-hub-rtl"]`, matrix $N \times N$ `preview_chart.png`, arsip `.zip` anti-nested, dan mode `update` auto-unwrap lintas-kitab. |
| **Zona 3: 3 Meja Lab Arab & Korpus** | `merge_corpora` | `cpu` (semua GPU incl. `l4`) | Penggabung fan-in banyak folder korpus & file `.md`/`.txt` tunggal (`drive_input` + `drive_inputs` ter-deduplikasi via `$STAGE_N` / `$JOB:<id>`): schema 15-field seragam JSONL/Parquet, filename unik NFC `book_<slug_sha8>.md`, fallback kamus klasik `author`/`death_ah`/`century_h`, `min_arabic_words=5` & `is_frontmatter`, pembersih HTML/MathML/Telegram + peringatan repetition loop OCR, guard `strict_sources`, deduplikasi `(book_id, page_id)`, `index_manifest.json`, dan `SUMMARY_FOR_GEMINI.md`. |
| | `lab_morphology_semantics` | `l4` (`t4`–`g4`) | **Meja A:** `CAMeL Tools` (`CAMeLBERT-CA` / `MLE`) + `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL 1024) + `FAISS` (evolusi semantik 2H–9H, isolasi subprocess VRAM) + opsional `Stanza`. |
| | `lab_acoustic_phonetics` | `t4` | **Meja B:** `Parselmouth` (Praat), `Librosa`, `Wav2Vec2-XLSR-Arabic` ($F_0$, $F_1$–$F_3$, mad/harakah ms, VOT, `.TextGrid`, spektrogram). |
| | `lab_arudh_stylometry` | `cpu` (`t4`–`l4`) | **Meja C:** Mesin `'Arudh` 16 *bahr* deterministik dengan sanitizer OCR/Markdown, Poetry Gate (`input_mode`), kalibrasi `confidence`, & PDF Arab HarfBuzz (`fpdf2`) + opsional `ByT5` (`drive:<model>` atau HF) + stilometri Burrows' Delta *huruf ma'ani* (termasuk profil univariat & *rolling Delta* otomatis untuk dokumen tunggal). |
| | `query_semantic_index` | `l4` (`cpu`–`g4`) | Pencarian makna cepat & CausalLM reranking (`Qwen/Qwen3-Embedding-4B` `bfloat16`/`padding_side="left"`/`prompt_name="query"`/MRL 1024 + unload VRAM sebelum `Qwen/Qwen3-Reranker-4B` yes/no log-softmax) atas `semantic.index` (FAISS) atau `embeddings.npz` Obsidian (auto-re-embed vault lama) dengan kutipan Arab verbatim `[الكتاب، ج / ص]` (`query_results.json`, `query_results.md`). |
| | `lab_tashkil_pipeline` | `t4` (`l4`–`a100`) | Pengharakatan neural massal (`catt` / `camel_tashkeel` / `auto`) dengan `batch_size` sadar VRAM, `preserve_existing_harakat`, checkpoint inkremental Drive tiap 50 halaman, & `soft_slice_minutes` auto-resume (`corpus_diacritized.jsonl`/`.parquet`, `tashkil_stats.json`). |
| | `lab_text_alignment` | `l4` (`t4`–`g4`) | Deteksi intertekstualitas (*Tanaṣṣuṣ* & *Muqābalah*) 2 tahap dengan `skip_toc: true` (filter *fihris*), `strip_editorial_notes: true` (filter catatan kaki `_____` & *ta'liq* muhaqqiq modern + log di `SUMMARY_FOR_GEMINI.md`), strip `<sup>`/`<br>`/HTML sebelum chunking, sliding window paragraf (120 kata, overlap 30 kata), normalisasi Arab + MinHash/LSH n-gram shingling & cosine similarity `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL 1024, `min_semantic_sim=0.75`) lintas kitab, serta `deduplicate_overlapping_pairs: true` (span merging + `merged_window_count`) (`alignments.parquet`/`.json`, heatmap `plot_utils.ar()` `arabic-reshaper` + `python-bidi` RTL, `report.pdf`). |
| | `lab_turats_network` | `t4` (`l4`–`g4`) | Jejaring tokoh (`PERSON`), geografi sastra (`LOC`), & sanad (`أنشدني`, `حدثني`, `أخبرني`, `قال`) via CAMeLBERT NER + normalisasi kunyah/nasab + `networkx` (PageRank, Betweenness, komunitas) dengan `network.graphml`, `entities.parquet`, & `obsidian_entity_notes/` (`[[wikilinks]]`). |
| | `lab_diachronic_lexicon` | `t4` (`l4`–`g4`) | **Meja E (Induksi Makna & Pergeseran Semantik):** Disambiguasi lemma+POS `CAMeL Tools` + filter nisbah (`البلاغي` vs `بلاغة`), fallback kronologis `book_id` Shamela/klasik (`unordered_comparison` + peringatan bila kosong), `skip_frontmatter=True`, default `normalize_target_surface=True` dengan masking `[MASK]` (`mask_target_surface`) & strip enklitik dhamir, *hidden states* `CAMeLBERT-CA` (cache Drive terisolasi & self-healing), `UMAP` + `HDBSCAN` (`cluster_selection_method="auto"|"eom"|"leaf"` dengan fallback otomatis `eom`→`leaf_fallback` + `fallback_reason="eom_single_cluster_collapse"` saat klaster valid `< 2` & `n >= 40`, hormati `min_cluster_size` user, merge `0.90`, `n >= 5` drift guard, `null` saat `valid_pairs == 0`), metrik ma'rifah/nakirah `cluster_morphology` aman radikal-`ه` (`تشبيه`/`تشبيهاً`), sitasi *awwal isti'mal* `[ج / ص]`, & `preview_chart.png` UMAP prioritas `num_senses >= 2` + sumbu-X adaptif paired bar JSD/Cosine Drift RTL. |
| | `lab_nahwu_syntax_profiler` | `t4` (`l4`–`g4`) | **Meja G (Profil Sintaksis & Uji Kaidah Nahwu):** `skip_frontmatter=True` default (filter sampul/hak cipta/editor), `clean_shamela_text()` + metadata Shamela `9986` (`ابن جني`, 4H)/`14246` (`السيوطي`, 10H) + batch `Stanza` Arabic UD (`padt`) untuk rasio *jumlah fi'liyyah* vs *ismiyyah*, MDD & kedalaman pohon, distribusi relasi UD, & detektor ketat *taqdim* (satu klausa utuh, anti-`obl` berawal `VERB`/didahului `من`/`إن`/`إذا`/`لو`/`متى` serta wajib jar atau tanwin-zharf, anti-nama/rubrik/jawab-syart/syart pra-verbal), *syart* (UD + fallback linear ≤12-token 2-fi'il `مَن` syarthiyyah tahan salah-tag Stanza pada `من`/`كفي`/`أنس` sambil blokir `ما` *maushulah* pasca-`:`/`إلا`/`أي`/`فيما`/`مما`/`فلما`/`ما لا`), *hal* (eksklusi 21 *af'al naqishah/muqarabah/syuru'* + mashdar + jendela khabar `كان`/`أصبح`/`صار` jarak jauh, filter ancestor 4-tingkat `إنّ`/`أنّ`/`لأنّ`, guard MWT nama diri `سيبويه`/`يبوي`, anti-`كيف`/jawab `أما`/tafsiriyyah `أي`/enumerator `أولا`–`ثالثا`, `حيث`/`إذ`, kutipan leksikal, wajib `و` awal klausa, anti-jar/*shilah*), & *istithna* (`وإلا فـ`/`غير مرة`/eksklusi negasi `بغير`), serta legenda chart di luar area batang (`syntax_profile.parquet`, `constructions.jsonl`, `preview_chart.png`, `report.pdf`). |
| | `lab_vllm_linguistic_miner` | `l4` (`l4`–`a100`) | **Meja K (Ekstraktor *'Ilal*, *Syawahid* & Anotator Massal):** Sampling berstrata `/tmp/venv_vllm` (`Qwen/Qwen3-14B-AWQ` L4 / `Qwen/Qwen3-32B-AWQ` A100 dengan `enable_thinking=False` + strip `<think>`, `repetition_penalty=1.1`, `presence_penalty=0.4`, `page_id` `v{vol}p{page}`, post-processor deduplikasi & filter *'ilal*) untuk *'ilal nahwiyyah*, *syawahid syi'riyyah*, tindak tutur, atau skema kustom (`extractions.jsonl`, `extractions.parquet`, `miner_stats.json`, `report.pdf`). |
| | `lab_balaghah_rhetoric` | `l4` (`cpu`–`a100`) | **Meja F (Laboratorium *Balaghah*, *Badi'* & Deteksi *Majaz*):** Sampling berstrata 2 lapis — deterministik (*saj'* tanpa `ة`↔`ه`, jaga `-ها`/`-نا`/`-ما`, blokir dhamir `-ه` satu akar/huruf lemah, strip `لـ`, anti-`:`/judul/daftar bernomor/isnad; *jinas* guard *tamm* anti-repetisi normalisasi penuh `لَقِيَ/لَقَي`/`إِلَهَ/إَلَهٍ` & pasif, filter *makhraj* & varian hamzah *naqis*, kupas afiks *qalb*, & anti-akar *isytiqaq* sadar `فاعل`/prefiks `مـ`; *tibaq/muqabalah* negasi proklitik, blokir `تأوّل`→`أوّل` & pisah `جمع`/`خروج`, *muqabalah* token *disjoint*, eksklusi nama tokoh, strip catatan kaki; `context` ±120 karakter; *matbu'* vs *masnu'*) + neural `vLLM` (`Qwen/Qwen3-14B-AWQ` / `Qwen/Qwen3-32B-AWQ`, `enable_thinking=False` + strip `<think>`) 3 kelas Al-Qazwini (`istiarah` [مكنية/تصريحية/تمثيلية], `tasybih`, `kinayah`, instruksi *abstain* eksplisit untuk `مجاز مرسل`/`مجاز عقلي`, `maxItems: 6`, heartbeat 45s, checkpoint JSONL, validator deterministik `tasybih` `بليغ`/`مرسل`↔adat↔`"حذفت أداة التشبيه"`, saringan meta-deskripsi `تشبيه ... بـ`/`جعل ما ليس بـ` & nahwu/bibliografi/metalanguage, filter Cyrillic/CJK/Persia `[پچژگ]` & penanda `آب`/`است`/`سرد`/`نبيذ`, & chart `sharey=True` berlegenda luar) (`rhetoric_profile.parquet`, `rhetoric_examples.jsonl`, `preview_chart.png`, `report.pdf`). |
| | `lab_comparative_semitic` | `l4` (`cpu`–`g4`) | **Meja H (Filologi Semitik Komparatif & *Ishtiqāq Akbar*):** Penyelarasan Needleman-Wunsch atas kerangka akar konsonantal murni lintas `ar`/`he`/`syc`/`gez`/`akk`/`uga` dengan disambiguasi anchor Arab (`ع`/`غ`) `*ʕ`/`*ɣ`, kamus `attested_lexicon` terkurasi (termasuk `كرم` `כרם` & `نطق`), isolasi ketat `ps_projection` dari `detected_sound_laws`/`language_distance_matrix`/`mean_similarity`, & matriks jarak bebas `loanword`; ekstraktor akar morfologis aman proklitika/mudha'af (`وقل`/`وقلّة`/`وألقى`/`لبقاء`/`لباقى`/`العم` → `قلل`/`لقي`/`بقي`/`عمم`) + deduplikasi `passage_id` per akar (`min_contexts_per_perm >= 5`), cache `qwen3-embedding-4b.tar.zst` (`Qwen/Qwen3-Embedding-4B`, `bfloat16`, MRL 1024) + metrik `t_model_load_s` + resume `_checkpoint.json`/`embeddings_cache.npz`, Monte Carlo `np.einsum` tervektorisasi (`status: "insufficient_data"` & metrik `null` saat `active_permutations < 2`), `cognate_matrix.parquet`, `ishtiqaaq_stats.parquet`, `semitic_analysis.json`, `preview_chart.png` via `plot_utils.ar()`, `report.pdf` aman glif IPA (`ˤ`/`↔`) bertabel per-sel RTL. |
| | `lab_tahqiq_stemma` | `cpu` (`cpu`–`a100`) | **Meja I (Kolasi Manuskrip, Klasifikasi Taḥqīq & *Stemma Codicum*):** Whitelist `witness_labels` & denylist log/sistem (2–15 saksi `.md`/`.txt`/`.jsonl`), kolasi 2 tahap (macro-alignment paragraf Needleman-Wunsch + micro-alignment kata), klasifikasi varian berbasis *rasm* (*taṣḥīf*, *taḥrīf*, *saqṭ* + *homoeoteleuton*, *ziyādah*, *ibdāl/taqdīm*, abaikan `Page N`), matriks jarak kesepakatan seluruh lokus (`diff/N_loci`) + `shared_innovations` + *Stemma Codicum* Neighbor-Joining/UPGMA ber-tie-breaker (`stemma.nwk`, `stemma.graphml`, `stemma_metrics.json`), koreksi OCR `/tmp/venv_vllm` (`Qwen/Qwen3-14B-AWQ` / `Qwen/Qwen3-32B-AWQ`) opsional (`l4`/`a100`), & draf *ḥāshiyat al-taḥqīq* berlema bersih dari tanda baca & angka catatan kaki menempel (`variants.jsonl`, `critical_edition.typ` dengan `#linebreak()`, `#super[...]`, `#text(dir: ltr)[...]`, `critical_edition.md`, `collation_table.parquet`, `preview_chart.png`, `report.pdf`). |
| | `lab_qiraat_phonology` | `t4` (`cpu`–`l4_highmem`) | **Meja J (Fonologi Akustik *Qirāʾāt* & Kartografi *Lahajāt* Klasik):** Berbagi pustaka audio Praat/Parselmouth + Librosa + Wav2Vec2-XLSR-Arabic dengan Meja B (ruang vokal F1/F2 *fatḥ*/*taqlīl*/*imālah kubrā* Hz & Bark, rasio *madd* 2/4/5/6, `.TextGrid`) + ekstraksi *lahajāt* 28 kabilah & entitas *qurra'* 7/10/14 ber-word-boundary Arab ketat (blokir `فيمن`/`يمانية`/`مررت ببكر`), negative lookbehind `(?<!ابن\s)مجاهد` & filter kalimat negasi (`لا نعلم...رويت عن`, `لم يرو عن`), jendela cue `<= 8` kata, 11 kategori fonologis (`hamz`, `idgham`, `itba_harakat`, `iskan_takhfif`, dst.), `unique_extractions` vs `total_tribe_mentions`, peta anti-tabrakan `adjustText` + halo putih & heatmap tersinkron dengan penyembunyian kolom nol + catatan kaki (`general_lughah` + legenda, `plot_utils.ar()` RTL/DPI-200), `qiraat_acoustics.parquet`, `lahajat_extractions.jsonl`, `lahajat_matrix.parquet`, `phonology_summary.json`, `preview_chart.png`, `report.pdf`. |
| **Zona 4: Training AI** | `finetune_model` | `l4` / `a100` | Fine-tuning `Unsloth` QLoRA / `PEFT` / `ByT5` dengan streaming checkpoint per-epoch, pelindung `overwrite`, kurva loss `preview_chart.png`, dan adapter tersimpan di `Drive:/Colab-Hub/models/<model_name>/`. |

---

## Indeks Dokumentasi Lengkap

| Dokumen | Isi |
| :--- | :--- |
| **[README.md](README.md)** | Ringkasan flagship berbahasa Inggris untuk audiens global. |
| **[CHANGELOG.md](CHANGELOG.md)** | Riwayat rilis, hardening Batch A & B, serta perbaikan Py3.13 / multimodal. |
| **[SECURITY.md](SECURITY.md)** | Model ancaman (*threat model*), isolasi secret, allowlist oportunistik `HF_TOKEN`, redaksi log, batas payload, dan pelaporan kerentanan. |
| **[docs/SETUP.md](docs/SETUP.md)** | Panduan setup & deploy lengkap dari nol hingga aktif di Gemini Chat & Telegram. |
| **[docs/USAGE.md](docs/USAGE.md)** | Panduan pemakaian sehari-hari, contoh prompt Gemini Chat per Zona, pipeline CPU→GPU, & kontrol Telegram. |
| **[docs/MCP_API.md](docs/MCP_API.md)** | Referensi teknis 14 MCP tool (termasuk `list_caches` & `prune_caches`), profil GPU Standard/HighMem, protokol Streamable HTTP, dan endpoint HTTP/webhook Worker. |
| **[docs/RECIPES.md](docs/RECIPES.md)** | Referensi developer untuk 28 recipe (Wave 1 + Wave 2), `runner/workers/`, `RecipeContext`, `reporting.py`, cache `.tar.zst`, dan catatan lisensi runtime pihak ketiga. |
| **[Design Spec v2.1](docs/superpowers/specs/2026-12-01-cloudflare-colab-mcp-design.md)** | Arsip spesifikasi arsitektur Wave 1 pasca-audit adversarial. |
| **[Wave 2 Design Spec](docs/superpowers/specs/2026-12-01-colab-hub-wave2-design.md)** | Spesifikasi arsitektur Wave 2 untuk 7 recipe lanjutan & keputusan Builder Check. |
| **[Wave 2 Implementation Plan](docs/superpowers/plans/2026-12-01-colab-hub-wave2.md)** | Rencana implementasi TDD bertahap Wave 2 (`2A → 2B → 2C`). |

---

## Quickstart & Verifikasi Lokal

```bash
# 1. Pasang dependensi & jalankan seluruh quality gate TypeScript (typecheck + 159 test Vitest + dry-run)
npm ci
npm run check

# 2. Jalankan pengujian Python (416 test: runner + corpus/plot utils + reporting + semua recipe Turats + migrasi Single-Choice + merge_corpora + checkpoint/yield + kontrak Shamela MCP + Obsidian + stress test)
python -m unittest discover -s tests/python -v

# 3. Deploy ke Cloudflare Workers (detail lengkap di docs/SETUP.md)
npx wrangler login
npx wrangler deploy

# 4. Aktifkan Telegram Interactive Control Center + kirim link OAuth 1-klik ke Telegram
curl -X POST "https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/admin/telegram/setup" \
  -H "Authorization: Bearer <ADMIN_SECRET>"
```

Tempel URL berikut ke **Gemini Chat → Custom Streamable HTTP MCP**:
```text
https://<NAMA-WORKER>.<SUBDOMAIN>.workers.dev/mcp/<MCP_PATH_SECRET>
```

---

## Lisensi

Dirilis di bawah [Lisensi MIT](LICENSE). Paket Python pihak ketiga yang diunduh secara dinamis di dalam VM Colab saat runtime tidak dibundel dalam repositori ini dan tetap mengikuti lisensi upstream masing-masing.
