# Colab-Hub: Cloudflare–Colab Async MCP Orchestrator & Interactive Control Center

**English** | **[Bahasa Indonesia](README.id.md)**

[![CI](https://github.com/Wontclogpores/colab-hub-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Wontclogpores/colab-hub-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Cloudflare Workers Free Plan](https://img.shields.io/badge/Cloudflare%20Workers-Free%20Plan%20(%240%2Fmo)-F38020?logo=cloudflare&logoColor=white)](https://workers.cloudflare.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8%2B-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

**Colab-Hub** is a **\$0/month Remote Streamable HTTP MCP Server** on **Cloudflare Workers + SQLite Durable Objects** that turns **Google Colab Pro** (`CPU` / `CPU-HR` / `T4` / `T4-HM` / `L4` / `L4-HM` / `G4` / `A100` / `A100-HM`) into an asynchronous, unattended GPU compute backend controlled directly from **Gemini Chat**, backed by **Google Drive (`Drive:/Colab-Hub/`)** for persistent storage/caching and **Telegram** as a real-time **Interactive Control Center**.

> **Live-Verified Architecture:** End-to-end verified on Cloudflare Workers Free Plan (~530 KiB raw / ~115 KiB gzip with zero-SDK Sentry envelope reporter, native DO RPC, edge webhook auth, partial SQLite indexes, and 10% trace sampling) driving live Google Colab Pro runtimes (`colaboratory.googleapis.com/mcp`), Google Drive API v3, and Telegram webhooks — with **all 28/28 recipes across 4 zones live & runnable** and **14 anti-timeout MCP tools** (**575 automated tests:** 159 Vitest + 416 Python `unittest` including the v1.14 Single-Choice Model Stack migration (`Qwen3-14B/32B-AWQ`, `Qwen3-Embedding-4B` + `Qwen3-Reranker-4B`, `Qwen3-VL-8B-Instruct`, `Nuqta-Arabic-OCR-4B`, `ACE-Step 1.5`), Zone 3 Turats Batch A + Meja E/F/G/H/I/J/K, V3.1–V3.3C & BAL-001..010 calibration guards, isolated `/tmp/venv_vllm` structured JSON worker, cross-pipeline chaining, `$STAGE_N`/`$JOB:<id>` fan-in, `rehunt_strict` preemption recovery, active heartbeat telemetry, `read_drive_artifact`, `run_quick_cell`, TS ↔ Python schema parity, golden external MCP contracts, GPU Auto-Hunter & per-profile cooldown suites, and Batch A/B logic stress tests).

---

## Why Colab-Hub?

Conversational LLMs excel at reasoning and synthesis, but hit hard physical ceilings when tasks require:
- **Specialist CUDA GPU models:** Arabic/RTL & manuscript OCR (`Nuqta-Arabic-OCR-4B`, `Waraqa` CPU ONNX, `Kraken`), long-form Arabic lecture transcription & diarization (`Cohere Transcribe 2.0` + `Demucs` + `Pyannote`), classical Arabic computational linguistics (`CAMeL Tools`, `CAMeLBERT-CA`, `Stanza PADT`, `Qwen3-14B/32B-AWQ`, `Qwen3-Embedding-4B` / `Qwen3-Reranker-4B`, `Parselmouth`/Praat, `Wav2Vec2-XLSR-Arabic`, `ByT5` `'Arudh`), multimodal vision (`Qwen3-VL-8B-Instruct`), media restoration, and model fine-tuning.
- **Datacenter bandwidth & system binaries:** `yt-dlp`, `aria2c`, `XeLaTeX`/`Typst`, `DuckDB`/`Polars`, and `.apkg` Anki generation.
- **Multi-minute to multi-hour unattended pipelines** without triggering MCP client timeouts or leaking Google Colab Pro Compute Units (CU).

---

## Dual-Plane Architecture ("4 Homes")

```mermaid
flowchart TB
    subgraph UX["Clients & Interactive UX"]
        Gemini["Gemini Chat\nStreamable HTTP MCP\nPOST /mcp/:secret (<150ms writes)"]
        TG["Telegram Control Center\nLive Job Cards · Separate /menu\nInbox Quick Run · Stop All GPUs"]
    end

    subgraph CP["Home 1: Control Plane — Cloudflare Workers Free Plan ($0/mo)"]
        Router["Edge Router (src/router.ts)\nEdge Auth · Stateless list_capabilities · DO RPC"]
        DO["JobOrchestratorDO (SQLite Singleton)\nIndexed SQLite · Schema Guard · Batched recomputeNextAlarm()\nMax 1 Provision/Tick · Token Broker (503/401)"]
        Router --> DO
    end

    subgraph REPO["Home 2: Recipe Repo (GitHub)"]
        GH["runner/colab_runner.py\nrecipes/*.py + constraints/*.txt\n(Add recipes with 0 Worker redeploy)"]
    end

    subgraph EXEC["Home 3: Compute Plane — Google Colab Pro VM (Ephemeral)"]
        Colab["Official Colab MCP (colaboratory.googleapis.com/mcp)\n1. create_runtime (idempotent UUID)\n2. execute_code (UTF-8 Base64 bootstrap)\n3. Detached runner + 180s daemon heartbeat + uv venv\n4. delete_runtime (guaranteed async teardown)"]
    end

    subgraph STORE["Home 4: Storage Plane — Google Drive 5 TB (Drive:/Colab-Hub/)"]
        Drive["inbox/ · outputs/<date>_<slug>_<id>/\ncache/ (atomic .tar.zst + appProperties.sha256)\ncorpora/ · models/ · custom_modules/"]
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

## Production Engineering Highlights

Every invariant below is implemented in code, covered by automated tests (Vitest + `node:sqlite` and Python `unittest`), and verified against live Cloudflare & Google Colab production edge behavior:

| Engineering Pillar | What Is Built & Verified | Code Reference |
| :--- | :--- | :--- |
| **Anti-Timeout MCP, Edge RPC & Pure-SQLite Hooks** | `list_capabilities` and `tools/list` (pre-serialized JSON) run directly at the stateless edge without waking the DO; stateful MCP calls use native Workers DO RPC (`callMcpTool`). `submit_colab_job` and `control_job` only mutate SQLite DO and schedule `alarm(+250ms)` (`<150 ms`). Terminal webhooks (`completed`/`failed`) from Colab perform **0 outbound subrequests**, backed by partial SQLite indexes, batched `tg_state` reads, alarm deduplication, and `schema_version` wake guards. | [src/router.ts](src/router.ts), [src/do/durable_object.ts](src/do/durable_object.ts), [src/do/schema.ts](src/do/schema.ts), [src/do/state.ts](src/do/state.ts), [src/do/orchestrator.ts](src/do/orchestrator.ts) |
| **Anti-Zombie GPU Teardown & Pool Caps** | Strict FIFO pool limits (`1 GPU` + `2 CPU`) count active + `pending_delete` runtimes and block downstream pipeline stages (`PARENT_STAGE_READY_SQL`) until parent `delete_runtime` finishes cleanly. Guards against post-`await` cancel races (`starting` vs `cancelling`), enforces 3m startup & race-safe `last_heartbeat_at` 10m heartbeat watchdogs + 60s runner daemon heartbeat/stdout flush + hard kill switch, supports `checkpoint_yield` soft-slice auto-continuation without unlocking/deleting locked GPUs, and logs provision retries into `job_logs`. | [src/do/scheduler.ts](src/do/scheduler.ts), [src/do/pipeline.ts](src/do/pipeline.ts), [src/do/orchestrator.ts](src/do/orchestrator.ts), [runner/colab_runner.py](runner/colab_runner.py) |
| **Cost, Calibration & GPU Priority Guards** | High-cost requests (`g4`, `a100`, `a100_highmem`, or `max_runtime_minutes > 120`) require `confirm_high_cost: true`, plus Telegram `/gpu` default hardware & safe step-down fallback (`smart_gpu` with `l4_highmem`/`t4_highmem` pools, `step_down_cpu`, `strict` — never auto-upgrades; explicit `gpu_profile` & locked profiles never silently downgrade unless `fallback_policy` explicitly permits it), **GPU Auto-Hunter (`/kunci_gpu` & `lock_runtime` `"any"` mode)** with per-profile cooldown + adaptive health ordering, **0s Smart Adoption** & 1-click unowned runtime rescue on `412`, **anti-evict GPU reuse**, **zero auto-delete on locked/persistent runtimes** (`busy_probe` recovery on `execute_code` timeout; locked deletion requires `release_runtime(force=true)`), **user-script `exit_code != 0` isolation** (no auto-resume loop), **10-min Active Kernel Keep-Alive Ping** for locked GPUs, `/cu` + `/setcu <balance>` CU ledger calibration with optional non-blocking `daily_cu_alert_threshold` (off by default), Drive cache manager MCP tools (`list_caches` & fail-closed trash-only `prune_caches`), and cross-layer/external MCP contract tests in CI. | [src/recipes/validator.ts](src/recipes/validator.ts), [src/do/compute_prefs.ts](src/do/compute_prefs.ts), [src/do/cu_ledger.ts](src/do/cu_ledger.ts), [src/do/scheduler.ts](src/do/scheduler.ts), [src/do/runtime_pool.ts](src/do/runtime_pool.ts), [tests/cache_manager.test.ts](tests/cache_manager.test.ts) |
| **Mid-Job OAuth Rescue (7-Day Gmail Cycle)** | Personal `@gmail.com` Testing-mode OAuth tokens expire every 7 days. Colab-Hub sends a proactive Day-6 Telegram reminder even when idle, pauses queued jobs in `awaiting_auth`, and returns HTTP `503 google_reauth_required` (vs `401` revocation) so long-running Colab VMs pause up to 15 min for 1-click re-auth instead of losing work. | [src/auth/google.ts](src/auth/google.ts), [runner/drive_io.py](runner/drive_io.py) |
| **Zero Secret Leaks & Opportunistic HF Allowlist** | Per-job `job_secret` is hashed (SHA-256) in SQLite; `colab_runner.py` immediately `unlink()`s `/tmp/job_config.json` and scrubs `hf_token`, `job_secret`, OAuth `ya29.*`, `Bearer`, and `X-Job-Secret` headers from every webhook & `live_tail`; token broker injects `HF_TOKEN` opportunistically only for an explicit 8-recipe first-party HF allowlist (**strictly excluding `custom_script`**); `custom_script.py` strips Worker/runner secrets; double-tap Telegram actions consume atomic one-time tokens inside `transactionSync()`. | [src/do/orchestrator.ts](src/do/orchestrator.ts), [runner/colab_runner.py](runner/colab_runner.py), [recipes/custom_script.py](recipes/custom_script.py), [SECURITY.md](SECURITY.md) |
| **Battle-Tested Production Edge Fixes** | Live deployment surfaced and permanently fixed: `workerd` `globalThis.fetch` binding (`Illegal invocation`), RFC 6265bis `Path=/` requirement on `__Host-oauth_state` cookies, live `colaboratory.googleapis.com/mcp` nested `runtime.runtimeSpec` & `execute_code.runtime` schemas, `BOOTSTRAP_OK` stdout verification, and custom `ColabHubRunner/1.0` `User-Agent` for Cloudflare `*.workers.dev` edge filtering. | [src/auth/google.ts](src/auth/google.ts), [src/colab/client.ts](src/colab/client.ts), [runner/colab_runner.py](runner/colab_runner.py) |

---

## Capabilities: All 28 Live Recipes Across 4 Zones

All **28 recipes** in [src/recipes/registry.ts](src/recipes/registry.ts) (6 Wave 1 + 22 Wave 2) are implemented, unit-tested in CI, and marked `runnable: true`.

### Wave 1 — Core Infrastructure, Media, OCR & Turats Extraction (6 Recipes)

| Zone | Recipe | Default Profile | Implemented Capabilities |
| :--- | :--- | :--- | :--- |
| **Zone 1: Media & Audio** | `download_to_drive` | `cpu` | `yt-dlp` (720p H.264/MP4 default cap via `max_height`/`prefer_h264`, optional `yt_metadata.json` chapters/heatmap/subtitles) & `aria2c` (`mode: "direct"`) directly to Drive with per-URL checkpointing and `manifest.json`. |
| | `audio_lecture_pipeline` | `t4` / `l4` | `CohereLabs/cohere-transcribe-2.0` (Apache 2.0, auto BF16/FP16, 10ms word timestamps, 5–8 min anti-OOM VAD macro-windowing, `clean`/`verbatim`), sequential isolated `Pyannote` diarization (`enable_diarization: true`, `HF_TOKEN`), optional `Demucs`, `.srt`, `.transcript.md` (`[MM:SS]`), and `.apkg` Anki decks. |
| **Zone 2: Documents & OCR** | `ocr_pdf_to_drive` | `l4` (`cpu`–`a100`) | `Nuqta-Arabic-OCR-4B` (`nuqta`, default GPU printed Arabic/RTL PDFs via isolated worker) + `Waraqa` (auto-routed CPU ONNX) + `Kraken` (manuscript OCR via isolated console binary) with atomic Drive cache & per-file checkpointing. |
| **Zone 3: Arabic & Turats** | `shamela_bulk_export` | `cpu` (`t4` embed) | Polite official Shamela MCP mode (`concurrency=1`, `1.0–1.5s` delay, 3s fail-fast probe on `401`/`403`, 300-page default cap, skips unused `drive_input` downloads) with auto-populated `author`/`death_ah`/`century_h`, `min_arabic_words=5` empty-page filter, `is_frontmatter`/`is_backmatter` tagging (including inter-volume `فهرست الجزء` / `فهرس الموضوعات` TOCs), unified 15-field JSONL/Parquet schema, NFC `book_<slug_sha8>.md` export, `.tmp/` checkpoint cleanup, optional `soft_slice_minutes` (default `45m`) `checkpoint_yield`, plus `openiti` (`-ara1`) and `drive_dump` extractors preserving `[ج X / ص Y]` citations. |
| **Zone 4: Setup & Escape Hatch** | `bootstrap_hub` | `cpu` | Day-0 initializer: verifies all 6 `Drive:/Colab-Hub/` folders, pre-warms atomic `.tar.zst` caches (`cohere_transcribe`, `surya`, `waraqa`, `nuqta`, `qwen3_vl_8b`, `vllm_env`, `hyperframes_env`, `tts_fireredtts3`, `ace_step`, `qwen3_embedding_4b`, `qwen3_reranker_4b`, `camelbert_ca`) with isolated `HF_HUB_CACHE` & payload-size integrity checks, and optionally fetches `OpenITI_metadata_light.csv`. |
| | `custom_script` | Any | Sandboxed Python escape hatch (`<= 64 KB`, stripped env, auto-mounts `Drive:/Colab-Hub/custom_modules/` onto `PYTHONPATH`, mounts `drive_input` at `/tmp/job_input/` / `JOB_INPUT_DIR` + `JOB_INPUT_FILE` for single files, and auto-syncs/uploads `/tmp/job_output/` / `JOB_OUTPUT_DIR`). |

### Wave 2 — Multimodal Video, HyperFrames Production, Big Data, Arabic Publishing, Obsidian Knowledge Vaults, Turats Research Suite, Restoration & Fine-Tuning (22 Recipes)

| Zone | Recipe | Default Profile | Implemented Capabilities |
| :--- | :--- | :--- | :--- |
| **Zone 1: Media & Video** | `video_multimodal_intel` | `l4` (`t4`–`a100`) | Isolated multi-venv (`/tmp/venv_audio`, `/tmp/venv_vision`, `/tmp/venv_omni`) with extracted `runner/workers/video_{audio,vision,omni}_worker.py`: `Faster-Whisper large-v3` ASR + 3-layer VFR-safe smart keyframe sampler (scene + heartbeat + 6s-cooldown AR/ID/EN deictic triggers) + pluggable backend (`slides_ocr` Surya `>=0.14,<0.18` + optional Tashkeel, `scene_vlm` `Qwen/Qwen3-VL-8B-Instruct` (`vision_qwen3_vl_8b`), `hybrid` router) with language-locked VLM prompts, true cross-VM checkpoint resume, 2.5 GB GPU auto-cache upload guard (`cache_upload_large` override), and temporal alignment (`multimodal_full.md`, `multimodal_timeline.json`, `keyframes/`, `preview_chart.png`, `report.pdf`). |
| | `media_restore_upscale` | `l4` / `a100` | Modern PyTorch/Python 3.12 `spandrel` Real-ESRGAN (2×/4× tiled GPU upscaling), `spandrel-extra-arches` CodeFormer face restore, Practical-RIFE / `ffmpeg minterpolate` video interpolation, and Before/After `preview_chart.png`. |
| | `hyperframes_render` | `l4` / `t4_highmem` | 2-stage HyperFrames long-form video pipeline (`audio_only` FireRedTTS3 Base/Instruct auto-bootstrapped venv + per-act `edge_tts` + `ACE-Music/Ace-Step1.5` BGM worker + `faster-whisper` word/act timings -> `snapshot_qa` <=256 KB preview -> `render_mp4` segmented GPU render + `checkpoint_yield` + `ffprobe` verify). |
| **Zone 2: Publishing & Data** | `publish_document` | `cpu` | Publication-grade Arabic RTL PDF/EPUB typesetting via `Typst` (default, fast HarfBuzz RTL), `XeLaTeX` (Amiri/Scheherazade New), and `Pandoc`. |
| | `data_crunch` | `cpu_highram` / `cpu` | Multi-GB CSV/TSV/Parquet/JSONL/Excel analytics via `DuckDB`, `Polars`, and RTL-safe `Matplotlib` (`output.parquet`, `profile.json`, `report.pdf`, `preview_chart.png`). *(Live-verified on Colab Pro)* |
| | `obsidian_vault_builder` | `l4` (`t4`–`g4`) | Multi-source Obsidian Vault builder with expanded Turats heading detection, structural-heading/ordinal/function-word (`إلا`/`أنا`, *jārr+dhamir* `لكم`/`لهم`/`عليهم`/`فيهم`/`منهم`/`بهم`/`إليهم`, + leading conjunction `و` stripping on `ومصطلح`/`والتمام`) & author/book-title-filtered c-TF-IDF theme naming (`الـ` dedup), sanitized YAML `tags` (no `—`), 100% NFC-normalized slugs/paths/`manifest.json`/`00_Peta_Visual.canvas` (`«»`-free in filenames, YAML `section_title`, and `# Heading`), manifest `source_type` (`markdown_ocr`/`shamela`) & `author` propagation, harakat-normalized GPU `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL `truncate_dim=1024`, `embedding_model` metadata auto-re-embed for legacy caches, `min_link_sim >= 0.65` + adaptive 20% fallback), medoid JSON Canvas, `cssclasses: ["colab-hub-rtl"]`, `constrained_layout` $N \times N$ Cross-Book Link Matrix `preview_chart.png`, optional `.zip` (anti-nesting guard), and auto-unwrapping cross-book `update` snapshots. |
| **Zone 3: Arabic Lab Benches** | `merge_corpora` | `cpu` (any GPU incl. `l4`) | Fan-in merger for multiple Shamela/OpenITI/corpus folders and standalone `.md`/`.txt` files (`drive_input` + deduplicated `drive_inputs` via `$STAGE_N` / `$JOB:<id>`): unified 15-field JSONL/Parquet schema, unique NFC `book_<slug_sha8>.md` filenames, `author`/`death_ah`/`century_h` classical fallback, `min_arabic_words=5` & `is_frontmatter`, HTML/MathML/Telegram stripping + OCR repetition loop warnings, `strict_sources` guard, deterministic `(book_id, page_id)` dedup, `index_manifest.json`, and `SUMMARY_FOR_GEMINI.md`. |
| | `lab_morphology_semantics` | `l4` (`t4`–`g4`) | **Bench A (Sharf & Nahwu):** Subprocess-isolated `CAMeL Tools` (`CAMeLBERT-CA` GPU-logged / `MLE`) with automatic root canonicalization (`بيان` → `بين`/`ب.ي.ن`), stopword/function-POS root filtering, book metadata propagation, + `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL 1024) + `FAISS` diachronic semantic shift (2H–9H) + optional `Stanza` UD parsing. |
| | `lab_acoustic_phonetics` | `t4` | **Bench B ('Ilm al-Ashwat):** `Parselmouth` (Praat), `Librosa`, and `Wav2Vec2-XLSR-Arabic` extracting $F_0$, $F_1$–$F_3$ formants, *mad/harakah* ms, VOT, `.TextGrid`, and 3-panel spectrograms. |
| | `lab_arudh_stylometry` | `cpu` (`t4`–`l4`) | **Bench C ('Arudh & Forensics):** Deterministic 16-*bahr* Khalil-bin-Ahmad scansion engine (*majzu'*/*masytur* templates, *qasidah* voting, proclitic+`ال`/alif-mahdzufah/anti-`000` *kitabah 'arudhiyyah*, vocalized *rawi*, `غير محدد` threshold, OCR sanitizer, Poetry Gate, & HarfBuzz PDF) + optional `ByT5` + *huruf ma'ani* Burrows' Delta (`N=2` scope & PCA skip notes, single-doc fallback). |
| | `query_semantic_index` | `l4` (`cpu`–`g4`) | Fast dense retrieval & CausalLM reranking (`Qwen/Qwen3-Embedding-4B` with `bfloat16`/`padding_side="left"`/`prompt_name="query"`/MRL 1024 + explicit VRAM unload before `Qwen/Qwen3-Reranker-4B` yes/no log-softmax scoring; consistent `strip_tashkil` scoring while preserving vocalized outputs) over FAISS `semantic.index` or Obsidian `embeddings.npz` (auto-re-embeds legacy vaults) with verbatim `[الكتاب، ج / ص]` citations, multi-line blockquotes, and compact `grouped_by_book` (`query_results.json`, `query_results.md`). |
| | `lab_tashkil_pipeline` | `t4` (`l4`–`a100`) | Mass neural Arabic diacritization (`camel_tashkeel` GPU line-by-line or custom `catt`) with harakat-only alignment onto original letters (0 base-letter mutations, preserved `\n`/spacing, word-level `preserve_existing_harakat`), incremental Drive checkpoints (auto-cleaned on completion), and `soft_slice_minutes` auto-continuation. |
| | `lab_text_alignment` | `l4` (`t4`–`g4`) | 2-stage intertextuality (*Tanaṣṣuṣ* & *Muqābalah*) detection with `skip_toc: true` (*fihris* filter), `strip_editorial_notes: true` (Shamela `_____` footnote & modern *ta'liq* filter with stripped stats in `SUMMARY_FOR_GEMINI.md`), pre-chunk `<sup>`/`<br>`/HTML stripping, sliding-window paragraph chunking (120 words, 30-word overlap), full Arabic lexical normalization + MinHash/LSH shingling and GPU `Qwen/Qwen3-Embedding-4B` (`bfloat16`, MRL 1024) cosine similarity (`min_semantic_sim=0.75`) with CSLS + `max_pairs_per_passage` hubness mitigation, `deduplicate_overlapping_pairs: true` (span merging with `merged_window_count`), `match_mode: "or" | "and"`, and RTL `plot_utils.ar()` (`arabic-reshaper` + `python-bidi`) chart. |
| | `lab_turats_network` | `t4` (`l4`–`g4`) | Classical Arabic `PERSON`/`LOC`/isnad (`أنشدني`, `حدثني`, `أخبرني`, `قال`) network builder via CAMeLBERT NER + kunyah/nasab normalization + `networkx` (PageRank, Betweenness, communities) with `network.graphml`, `entities.parquet`, and `obsidian_entity_notes/` (`[[wikilinks]]`). |
| | `lab_diachronic_lexicon` | `t4` (`l4`–`g4`) | **Meja E (Word Sense Induction & Semantic Drift):** `CAMeL Tools` `MLEDisambiguator` lemma+POS + nisbah exclusion (`البلاغي` vs `بلاغة`), Shamela `book_id`/classical `death_ah` chronological fallback (`unordered_comparison` warnings when undated), `skip_frontmatter=True`, default `normalize_target_surface=True` with `[MASK]` target masking (`mask_target_surface`) & enclitic stripping, token-level `CAMeLBERT-CA` hidden states (last-4-layer mean, isolated self-healing Drive cache), UMAP + HDBSCAN clustering (`cluster_selection_method="auto"|"eom"|"leaf"` with automatic `eom`→`leaf_fallback` + `fallback_reason="eom_single_cluster_collapse"` when `< 2` valid clusters and `n >= 40`, honors explicit `min_cluster_size`, `0.90` merge, `n >= 5` drift guard, `null` when `valid_pairs == 0`), radical-ha-safe ma'rifah/nakirah `cluster_morphology`, *awwal isti'mal* `[ج / ص]` citations, and multi-sense-prioritized UMAP (`num_senses >= 2`) + adaptive-xlim paired JSD/Cosine Drift RTL `preview_chart.png`. |
| | `lab_nahwu_syntax_profiler` | `t4` (`l4`–`g4`) | **Meja G (Nahwu Syntax Profiler):** `skip_frontmatter=True` default (cover/copyright/editor filter), `clean_shamela_text()` + Shamela `9986` (`ابن جني`, 4H)/`14246` (`السيوطي`, 10H) metadata + batched `Stanza` Arabic UD (`padt`) for *Jumlah Fi'liyyah* vs *Ismiyyah* ratio, MDD & tree depth, UD relation distribution, and hardened *Taqdim wa Ta'khir* (single-clause, anti-VERB-leading & anti-syart-preceded `obl` requiring explicit jar/tanwin-zharf, anti-name/rubric/jawab-syart/pre-verbal syart), *Syart* (UD + linear ≤12-token 2-verb `مَن` syarthiyyah resilient to Stanza `ADP`/`NOUN`/`PROPN` mistags on `من`/`كفي`/`أنس` while blocking `ما` *maushulah* after `:`/`إلا`/`أي`/`فيما`/`مما`/`فلما`/`ما لا`), *Hal* (21 *af'al naqishah/muqarabah/syuru'* + mashdar + distant *khabar* `كان`/`أصبح`/`صار` clause scan, 4-hop `إنّ`/`أنّ`/`لأنّ` ancestor filter, MWT proper-name split guard `سيبويه`/`يبوي`, anti-`كيف`/jawab `أما`/tafsiriyyah `أي`/enumerators `أولا`–`ثالثا`, `حيث`/`إذ`, quoted lexical exclusions, clause-initial `و`, anti-jar/*shilah*), & *Istithna* (`وإلا فـ`/`غير مرة`/`بغير` negation excluded) detectors, plus out-of-plot chart legends (`syntax_profile.parquet`, `constructions.jsonl`, `preview_chart.png`, `report.pdf`). |
| | `lab_vllm_linguistic_miner` | `l4` (`l4`–`a100`) | **Meja K (vLLM Linguistic Miner):** Stratified multi-book `/tmp/venv_vllm` structured-JSON extractor (`Qwen/Qwen3-14B-AWQ` L4 / `Qwen/Qwen3-32B-AWQ` A100 with `enable_thinking=False` + `<think>` stripping, `repetition_penalty=1.1`, `presence_penalty=0.4`, canonical `v{vol}p{page}` IDs, deterministic *'Ilal* dedup/filter) for *'Ilal Nahwiyyah*, *Syawahid Syi'riyyah*, *Speech Acts*, or custom JSON schemas (`extractions.jsonl`, `extractions.parquet`, `miner_stats.json`, `report.pdf`). |
| | `lab_balaghah_rhetoric` | `l4` (`cpu`–`a100`) | **Meja F (Balaghah, Badi' & Majaz Lab):** Stratified 2-layer engine — deterministic *Saj'* (no `ة`↔`ه`, `-ها`/`-نا`/`-ما` preserved, `-ه` same-root & weak-vowel dhamir blocked, `لـ` proclitic-stripped, no `:` intros/headings/numbered lists/quote-comma/isnād FPs), *Jinas* (strict *tamm* full-norm anti-repetition `لَقِيَ/لَقَي`/`إِلَهَ/إَلَهٍ` & passive guard, *makhraj* proximity & hamza-seat *naqis* filter, proclitic/suffix-stripped *qalb*, stopword & `فاعل`/`مـ`-prefix same-root *isytiqaq* filter, ≥3-consonant Levenshtein), *Tibaq/Muqabalah* (proclitic negation `ولم`/`فلم`/`ولا`, `تأوّل`≠`أوّل` & split `جمع`/`خروج` axes, pairwise-disjoint *muqabalah* token sets, scholar-name exclusion, inline footnote stripping), centered ±120-char `context`, and *Matbu'* vs *Masnu'* index + optional `/tmp/venv_vllm` (`Qwen/Qwen3-14B-AWQ` / `Qwen/Qwen3-32B-AWQ`, `enable_thinking=False` + `<think>` strip) 3-class Al-Qazwini *Majaz* annotator (`istiarah` [مكنية/تصريحية/تمثيلية], `tasybih`, `kinayah`, explicit *abstain* on `مجاز مرسل`/`مجاز عقلي`, `maxItems: 6`, 45s cold-start heartbeat, JSONL checkpoint, deterministic `tasybih` `بليغ`/`مرسل`↔adat↔`"حذفت أداة التشبيه"` validator, analytical meta-description `تشبيه ... بـ`/`جعل ما ليس بـ` & nahwu/biblio/metalanguage filter, all-field Cyrillic/CJK/Persian `[پچژگ]` & word-marker filter, out-of-plot legend `sharey=True` chart) (`rhetoric_profile.parquet`, `rhetoric_examples.jsonl`, `preview_chart.png`, `report.pdf`). |
| | `lab_comparative_semitic` | `l4` (`cpu`–`g4`) | **Meja H (Comparative Semitic & Ishtiqāq Akbar):** Needleman-Wunsch alignment over pure consonantal root skeletons across `ar`/`he`/`syc`/`gez`/`akk`/`uga` with Arabic-anchor (`ع`/`غ`) `*ʕ`/`*ɣ` disambiguation, curated `attested_lexicon` (incl. `كرم` `כרם` & `نطق`), strict `ps_projection` isolation from `detected_sound_laws`/`language_distance_matrix`/`mean_similarity`, & `loanword`-excluded genetic distance matrix; layered proclitic/geminate-safe *awzan* morphological root extractor (`وقل`/`وقلّة`/`وألقى`/`لبقاء`/`لباقى`/`العم` → `قلل`/`لقي`/`بقي`/`عمم`) + per-root `passage_id` dedup (`min_contexts_per_perm >= 5`), `qwen3-embedding-4b.tar.zst` (`Qwen/Qwen3-Embedding-4B`, `bfloat16`, MRL 1024) cache + `t_model_load_s` timing + `_checkpoint.json`/`embeddings_cache.npz` resume, `np.einsum` vectorized Monte Carlo (`insufficient_data` + `null` stats when `active_permutations < 2`), `cognate_matrix.parquet`, `ishtiqaaq_stats.parquet`, `semitic_analysis.json`, RTL `plot_utils.ar()` `preview_chart.png`, IPA-glyph-safe (`ˤ`/`↔`) per-cell RTL `report.pdf`. |
| | `lab_tahqiq_stemma` | `cpu` (`cpu`–`a100`) | **Meja I (Taḥqīq Collation & Stemma Codicum):** Strict `witness_labels` whitelist & log/system denylist (2–15 `.md`/`.txt`/`.jsonl` manuscripts), 2-stage macro-paragraph (`Needleman-Wunsch` *rasm* alignment) + micro-word collation, Arabic dotless-*rasm* variant classifier (*taṣḥīf*, *taḥrīf*, *saqṭ* + *homoeoteleuton*, *ziyādah*, *ibdāl/taqdīm*, ignoring `Page N` metadata), full-loci agreement distance matrix (`diff/N_loci`) + `shared_innovations` + tie-broken Neighbor-Joining/UPGMA stemma (`stemma.nwk`, `stemma.graphml`, `stemma_metrics.json`), optional `/tmp/venv_vllm` (`Qwen/Qwen3-14B-AWQ` / `Qwen/Qwen3-32B-AWQ`) OCR cleanup (auto-requires `l4`/`a100`), punctuation- & footnote-digit-stripped apparatus lemmas (`variants.jsonl`, `critical_edition.md`), ready-to-publish Typst apparatus (`#linebreak()`, `#super[...]`, `#text(dir: ltr)[...]`, lemma `بدل «...»`), RTL `preview_chart.png`, `report.pdf`, and 220-char-capped `SUMMARY_FOR_GEMINI.md` samples. |
| | `lab_qiraat_phonology` | `t4` (`cpu`–`l4_highmem`) | **Meja J (Qirāʾāt Acoustic Phonology & Classical Lahajāt Cartography):** Shared Praat/Parselmouth + Librosa + Wav2Vec2-XLSR-Arabic acoustic pipeline (F1/F2/F3 *fatḥ*/*taqlīl*/*imālah kubrā* in Hz & Bark, tempo-normalized *madd* 2/4/5/6, `.TextGrid`) + 28 classical tribes/regions *lahajāt* & Qurra' 7/10/14 extractor with strict Arabic word boundaries (`فيمن`/`يمانية`/`مررت ببكر` blocked), `(?<!ابن\s)مجاهد` lookbehind & negated attribution span filter (`لا نعلم...رويت عن`, `لم يرو عن`), `<= 8`-word cue proximity, 11 phonological categories (`hamz`, `idgham`, `itba_harakat`, `iskan_takhfif`, etc.), `unique_extractions` vs `total_tribe_mentions`, synchronized `adjustText` anti-overlap + white-halo map & zero-column-filtered heatmap (`general_lughah` + footnote + legends, `plot_utils.ar()` RTL/DPI-200), `qiraat_acoustics.parquet`, `lahajat_extractions.jsonl`, `lahajat_matrix.parquet`, `phonology_summary.json`, `preview_chart.png`, `report.pdf`. |
| **Zone 4: AI Training** | `finetune_model` | `l4` / `a100` | `Unsloth` QLoRA / `PEFT` / `ByT5` fine-tuning with streaming epoch checkpoint tarballs, `overwrite` collision guard, loss curve `preview_chart.png`, and final adapter saved to `Drive:/Colab-Hub/models/<model_name>/`. |

---

## Telegram Interactive Control Center Flow

Every job owns a dedicated live-updating card message (separate from the persistent `/menu` dashboard) so real-time progress edits never overwrite navigation menus:

```mermaid
sequenceDiagram
    actor User
    participant TG as Telegram Bot
    participant DO as JobOrchestratorDO (SQLite)
    participant Colab as Colab Pro VM

    User->>TG: /inbox → Browse Folder / Tap File → Pick Short Task → [Confirm Run]
    TG->>DO: POST /api/telegram/webhook (atomic one-time token)
    DO-->>TG: 200 OK + Enqueue job (<150ms) + alarm(+250ms)
    DO->>Colab: alarm() → create_runtime + Base64 bootstrap
    Colab->>DO: POST /webhook (started / progress / 180s heartbeat)
    DO->>TG: editMessageText (Live Job Card + [Live Log] / [Stop])
    Colab->>DO: POST /webhook (completed + summary_file_id) [0 subrequests]
    DO->>Colab: Next alarm() → delete_runtime (guaranteed teardown)
    DO->>TG: Final card ([Open Drive] / [View Summary]) + sendPhoto (<=1.5MB)
```

---

## Documentation Index

| Document | Contents |
| :--- | :--- |
| **[CHANGELOG.md](CHANGELOG.md)** | Release history, Batch A & B hardening changes, and Py3.13 / multimodal fixes. |
| **[SECURITY.md](SECURITY.md)** | Threat model, secret isolation controls, opportunistic `HF_TOKEN` allowlist, log redaction, CSRF/auth invariants, and vulnerability reporting. |
| **[docs/SETUP.md](docs/SETUP.md)** *(ID)* | End-to-end deployment guide (GitHub, Google Cloud OAuth + Colab/Drive APIs, BotFather, `wrangler secret put`, `wrangler deploy`, 1-click Telegram setup, Gemini Chat URL). |
| **[docs/USAGE.md](docs/USAGE.md)** *(ID)* | Daily workflows, Gemini Chat prompts by Zone, CPU→GPU multi-stage pipelines, Telegram `/menu` & `/inbox` Quick Run, checkpoint resume, and 7-day OAuth cycle. |
| **[docs/MCP_API.md](docs/MCP_API.md)** *(ID)* | Complete reference for all 14 anti-timeout MCP tools, Streamable HTTP JSON-RPC 2.0 compliance, HighMem GPU profiles, and Worker HTTP/webhook routes. |
| **[docs/RECIPES.md](docs/RECIPES.md)** *(ID)* | Developer guide for `RecipeContext`, detached runner lifecycle, atomic `.tar.zst` Drive caching, adding Wave 2 recipes, and third-party runtime license notes. |
| **[Design Spec v2.1](docs/superpowers/specs/2026-12-01-cloudflare-colab-mcp-design.md)** | Archived architectural specification post-adversarial audit (8-table DO SQLite schema, state machine, anti-zombie defenses, Free Plan budget). |
| **[Wave 2 Design Spec](docs/superpowers/specs/2026-12-01-colab-hub-wave2-design.md)** | Wave 2 architectural spec covering all 7 recipes, shared reporting/DriveIO enablers, and Builder Check engineering decisions. |
| **[Wave 1 & 2 TDD Plans](docs/superpowers/plans/2026-12-01-colab-hub-wave2.md)** | Phased TDD implementation plans for Wave 1 and Wave 2 (`2A → 2B → 2C`). |
| **[README.id.md](README.id.md)** | Full Indonesian overview. |

---

## Quickstart & Local Verification

**Prerequisites:** Node.js `>= 22.13.0` (built-in `node:sqlite`), Python `>= 3.11`, Cloudflare Free Plan account, Google account with Colab Pro + Drive, and a Telegram Bot.

```bash
# 1. Install dependencies & run the full TypeScript quality gate (typecheck + 159 Vitest tests + offline Wrangler bundle check)
npm ci
npm run check

# 2. Run the Python runner, shared corpus/plot utilities, all recipe tests, Turats labs, merge_corpora, Shamela MCP contracts, Single-Choice model migration, and stress suite (416 tests)
python -m unittest discover -s tests/python -v

# 3. Deploy to Cloudflare Workers (see docs/SETUP.md for OAuth & Wrangler secrets)
npx wrangler login
npx wrangler deploy

# 4. Register Telegram webhook/commands & send your 1-click Google OAuth link to Telegram
curl -X POST "https://<WORKER-NAME>.<SUBDOMAIN>.workers.dev/admin/telegram/setup" \
  -H "Authorization: Bearer <ADMIN_SECRET>"
```

Connect **Gemini Chat → Custom Streamable HTTP MCP** using:
```text
https://<WORKER-NAME>.<SUBDOMAIN>.workers.dev/mcp/<MCP_PATH_SECRET>
```
*(CLI / custom MCP clients can also use `POST /mcp` with `Authorization: Bearer <MCP_PATH_SECRET>`.)*

---

## License

Released under the [MIT License](LICENSE). Third-party Python packages dynamically installed inside the user's ephemeral Colab VM at runtime (such as `surya-ocr`/`marker-pdf`, `faster-whisper`, or `aria2c`) are not bundled in this repository and remain subject to their respective upstream licenses.
