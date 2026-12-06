# Design Spec: Obsidian Vault Builder (`obsidian_vault_builder`)

**Date:** 2026-12-06  
**Project:** Colab-Hub MCP Orchestrator  
**Status:** Approved

---

## 1. Intent & The Why

Colab-Hub already converts scanned PDFs to Markdown (`ocr_pdf_to_drive`) and extracts classical Arabic corpora from Shamela/OpenITI (`shamela_bulk_export`). However, the existing `"obsidian"` format in `shamela_bulk_export` only emits a single flat Markdown file per book (`book_<id>.md`) with minimal frontmatter, and `ocr_pdf_to_drive` has no vault assembly path at all.

The user wants to **combine 2, 3, or more books/corpus sources** (mixing OCR PDF outputs, Shamela exports, OpenITI texts, or plain Markdown folders) into **one unified, ready-to-use Obsidian Vault** where they can **explore and study all parts of the combined corpus directly from its map** — navigating by book, by cross-book semantic theme, by visual Canvas, and by Graph View.

Because the user prefers to use their own AI chatbot (e.g., Gemini Chat) when they want summaries, this workflow must stay **100% faithful to the original source text** (no LLM-generated summaries) and run **entirely on Google Colab GPU** using local semantic embeddings (`BAAI/bge-m3`), with zero paid external LLM APIs.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Multi-source, multi-book ingestion:** Accept 1 to many sources in a single job — combining outputs from `ocr_pdf_to_drive` (Markdown), `shamela_bulk_export` (`corpus.jsonl` / `book_*.md`), OpenITI `-ara1` files, or arbitrary Markdown/text folders in Google Drive.
2. **Seamless PDF-to-Vault chaining:** Work cleanly as Stage 2+ in Colab-Hub's existing multi-stage pipeline (`ocr_pdf_to_drive` / `shamela_bulk_export` → `obsidian_vault_builder` via `$PREV_OUTPUT`), while also allowing additional Drive inputs alongside `$PREV_OUTPUT`.
3. **Structured, study-ready splitting:** Split each book into clean, navigable chapter/section notes while preserving original text verbatim, Arabic RTL readability, and `[ج X / ص Y]` citations where present.
4. **GPU semantic map & cross-book linking (no LLM):** Use `BAAI/bge-m3` on Colab GPU to:
   - Group semantically related sections across books into **Topic Maps (`02_Peta_Tema/`)** (supporting cross-lingual Arabic/Indonesian/English similarity).
   - Inject a **"Bagian Terkait di Buku Lain"** (`[[wikilink]]`) section into each chapter note linking to top related sections in *other* books (and optionally within the same book).
   - Generate a **Home Map (`00_Peta_Utama.md`)**, **Per-Book Maps (`_Peta_<Book>.md`)**, and an **interactive Obsidian Canvas (`00_Peta_Visual.canvas`)** connecting Books ↔ Themes ↔ Key Sections.
   - Generate ready-to-open `.obsidian/` configuration (Graph View color groups by book/theme + RTL-friendly defaults).
5. **Dual lifecycle (`new` and `update`):**
   - `mode: "new"` creates a fresh Obsidian vault in Drive.
   - `mode: "update"` loads an existing vault from Drive, ingests newly added books/sources, recomputes cross-book links, topic maps, and Canvas, and writes back **without ever overwriting or deleting user-authored notes**.
6. **Ready-to-use delivery:** Save the assembled vault both as a **browsable folder** in Google Drive under the job's new output folder (`Drive:/Colab-Hub/outputs/<date>_<slug>_<id>/<vault_name>/`) and as an optional **`.zip` archive** (`<vault_name>.zip`, default enabled) for one-click download to desktop/mobile. On `mode: "update"`, output is **always written to a brand-new output folder snapshot** — the source vault folder in Drive is never mutated, providing automatic rollback safety.

### Non-Goals
- **No AI text summarization or paraphrasing** inside Colab (user explicitly delegates summarization to AI chat).
- **No OCR or Shamela scraping inside this recipe** (reuse existing `ocr_pdf_to_drive` and `shamela_bulk_export` recipes via pipelines).
- **No real-time bidirectional Obsidian sync daemon** (delivery is via Drive folder + `.zip`).
- **No external paid API calls** (must run 100% on Colab Pro GPU + Drive).

### Anti-Goals (Failure even if technically working)
- **Destroying user notes on `update`:** Overwriting, renaming, or deleting anything inside `03_Catatan_Saya/` or any Markdown note not owned by Colab-Hub (`generated_by: colab-hub`) is a critical failure.
- **Hallucinated or altered source text:** Modifying or truncating book passages inside chapter notes violates scholarly citation integrity.
- **Broken Obsidian links or invalid Canvas JSON:** Wikilinks that do not resolve to actual filenames, or `.canvas` JSON that fails to open in Obsidian.
- **Giant unreadable "hairball" Canvas/Graph:** Dumping thousands of nodes into a single unreadable Canvas or linking every note to every other note without similarity thresholding and top-K caps.

---

## 3. Constraints

- **Control Plane (Cloudflare Workers Free Plan):**
  - Recipe registration in `src/recipes/registry.ts`, validation in `src/recipes/validator.ts`, and opportunistic `HF_TOKEN` allowlist in `src/do/orchestrator.ts` (`OPPORTUNISTIC_HF_TOKEN_RECIPES`, for `BAAI/bge-m3` download rate-limit headroom).
  - Must maintain TS ↔ Python schema parity (`tests/python/` and Vitest suites).
  - `submit_colab_job` stays `<150 ms` (pure SQLite DO mutation + `alarm(+250ms)`).
- **Compute Plane (Colab Pro GPU):**
  - Default profile: `t4` (recommended: `t4`, `t4_highmem`, `l4`, `l4_highmem`, `g4`; optional CPU fallback allowed via `step_down_cpu` if user requests small corpus, though GPU is default).
  - Must reuse Colab-Hub's atomic Drive model cache (`sync_cache_bundle`) for `BAAI/bge-m3` and respect the 2.5 GB auto-cache upload guard.
  - Must support cross-VM checkpointing (`_checkpoint.json`) for large multi-book runs.
- **Storage Plane (Google Drive):**
  - Uses existing `DriveIO` (`resolve_and_download_input`, `upload_dir_to_folder`, `upload_output_dir`, `ensure_subfolder`).
  - Produces standard `SUMMARY_FOR_GEMINI.md` (`<= 64 KB`) and `preview_chart.png` (`<= 1.5 MB`, showing corpus/theme overview or similarity map for Telegram card preview).

---

## 4. Approaches Considered

### Approach 1: Dedicated `obsidian_vault_builder` Recipe + Pipeline Chaining *(Selected)*
- Add a new Zone 2 (`docs`) or Zone 3 (`turats`) recipe `obsidian_vault_builder` focused solely on multi-source ingestion, chapter splitting, GPU semantic mapping (`bge-m3`), Canvas/MOC generation, and `new`/`update` vault assembly.
- For raw PDFs or fresh Shamela pulls, users chain Stage 1 (`ocr_pdf_to_drive` or `shamela_bulk_export`) → Stage 2 (`obsidian_vault_builder`) using Colab-Hub's existing `stages: [...]` pipeline.
- **Tradeoffs:** Clean separation of concerns; zero duplication of OCR/Shamela logic; naturally combines 2–5+ heterogeneous sources in one job; saved embeddings/index metadata can later be reused directly by the planned Semantic Corpus Search feature (#3). Requires a 2-stage pipeline when starting from raw PDFs (handled automatically by the orchestrator).

### Approach 2: Monolithic All-in-One Recipe (OCR + Shamela + Vault Builder)
- Build one giant recipe that runs OCR, Shamela/OpenITI extraction, and vault building in a single job.
- **Tradeoffs:** Single-stage UX, but duplicates battle-tested OCR/Shamela code, increases mid-job failure blast radius on thick books, and wastes GPU CU during CPU-only Shamela/text prep phases. **Rejected.**

### Approach 3: Extend `ocr_pdf_to_drive` and `shamela_bulk_export` Individually
- Upgrade the existing `"obsidian"` output inside each recipe without creating a new recipe.
- **Tradeoffs:** No new recipe in registry, but fundamentally cannot combine 2–3+ books from mixed sources (e.g., 1 OCR PDF + 2 Shamela books) into a single unified cross-linked vault. **Rejected.**

---

## 5. Decided Design & Behavior

### 5.1 Vault Folder & File Structure
```text
<vault_name>/
├── 00_Peta_Utama.md              # Home MOC: book index, theme directory, corpus stats
├── 00_Peta_Visual.canvas         # Interactive Obsidian Canvas (Books ↔ Themes ↔ Key Sections)
├── 01_Buku/
│   ├── <Book_Slug_A>/
│   │   ├── _Peta_<Book_Slug_A>.md   # Per-book TOC, metadata, chapter sequence, top themes
│   │   ├── 01_<Section_Slug>.md     # Verbatim text + [ج/ص] citations + cross-book links
│   │   └── 02_<Section_Slug>.md
│   └── <Book_Slug_B>/ ...
├── 02_Peta_Tema/
│   └── Tema_01_<Label>.md        # Cross-book semantic theme hub linking member sections
├── 03_Catatan_Saya/              # User-owned safe zone (created once with README, never overwritten)
├── .colab_hub/                   # Internal machine state (manifest.json, embeddings cache for incremental update)
└── .obsidian/                    # Pre-configured Obsidian settings (graph.json colors, RTL/appearance defaults)
```

### 5.2 Recipe Registration & Parameters (`obsidian_vault_builder`)
- **Zone:** `docs` (Documents, OCR, Publishing & Big Data) — bridges OCR PDFs and Turats corpora.
- **Default GPU Profile:** `t4` (`recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4"]`).
- **Key Parameters (`recipe_params`):**
  - `vault_name`: `string` (required on `mode: "new"`, optional on `mode: "update"` if inferred from `existing_vault_drive_id`).
  - `mode`: `'new' | 'update'` (default `'new'`).
  - `existing_vault_drive_id`: `string` (required when `mode === 'update'`; Drive folder ID, URL, or relative Drive path to the existing vault folder).
  - `additional_drive_inputs`: `string[]` (optional list of extra Drive IDs/URLs/relative paths so a single job can merge `drive_input` / `$PREV_OUTPUT` plus 1..N additional books/folders).
  - `split_strategy`: `'headings' | 'pages' | 'auto'` (default `'auto'` — uses Markdown headings / OpenITI `### |` milestones when available, falling back to page-chunked sections).
  - `max_section_chars`: `number` (default `8000` — prevents giant single notes when a book lacks headings).
  - `num_themes`: `number | 'auto'` (default `'auto'` — scales sensibly with total section count).
  - `top_k_links`: `number` (default `5`, range `1..15` — max cross-book related links per section).
  - `min_similarity`: `number` (default `0.55`, range `0.0..1.0` — cosine similarity floor for cross-book links).
  - `embedding_model`: `string` (default `'BAAI/bge-m3'`).
  - `export_zip`: `boolean` (default `true` — outputs `<vault_name>.zip` alongside the Drive folder).
  - `rtl`: `boolean` (default `true` — enables Arabic RTL-friendly frontmatter/CSS snippet in `.obsidian/snippets/`).

### 5.3 Multi-Source Ingestion & Normalization
Each input source (primary `drive_input` plus every entry in `additional_drive_inputs`) is downloaded via `DriveIO.resolve_and_download_input()` into isolated subdirectories under `/tmp/inputs/src_<i>/` and normalized into a common internal representation (`BookDocument` → list of `SectionRecord` with `book_id`, `book_title`, `author`, `source_type`, `section_index`, `section_title`, `citations`, `text`):
- **`shamela_bulk_export` (`corpus.jsonl`):** Grouped by `book_id`; preserves `title`, `author`, and `[ج X / ص Y]` citations.
- **`ocr_pdf_to_drive` / Markdown (`*.md`):** Each `.md` file (excluding `SUMMARY_FOR_GEMINI.md`) is parsed as a book; split on `#` / `##` headings or page markers (`## [ج ...]` / `--- Page N ---`), falling back to `max_section_chars` paragraph-boundary splitting.
- **OpenITI (`*-ara1` / `.mARkdown` / `.completed`):** Parsed using OpenITI header metadata (`#META#`) and structural milestones (`### |`, `### ||`, `PageVxxPxxx`).
- **Plain `.txt`:** Treated as a book split by blank-line paragraphs up to `max_section_chars`.

### 5.4 GPU Semantic Mapping & Canvas Generation
1. Compute normalized dense embeddings for each `SectionRecord` using `BAAI/bge-m3` on CUDA (with CPU fallback if running on a CPU profile). On `mode: "update"`, reuse cached embeddings from `.colab_hub/embeddings.npz` for unchanged sections (keyed by content SHA-256) and embed only new/changed sections.
2. **Cross-book related links:** For each section, compute cosine similarity against sections from *other* books (falling back to non-adjacent sections in the same book if only 1 book is present). Attach up to `top_k_links` passing `min_similarity` under a `## Bagian Terkait di Buku Lain` block using exact Obsidian `[[wikilinks]]` and similarity percentage.
3. **Topic clustering (`02_Peta_Tema/`):** Cluster all sections into `num_themes` semantic themes. Derive human-readable theme labels directly from representative top section headings / high-TF-IDF keyphrases in the cluster (no LLM hallucination). Write one `Tema_XX_<Label>.md` hub per theme listing grouped links by book.
4. **Obsidian Canvas (`00_Peta_Visual.canvas`):** Generate valid JSON Canvas v1.0 layout showing Book cards connected to Theme cards, with top representative section links — capped so the canvas remains clean and readable even on large corpora.
5. **Obsidian Config (`.obsidian/`):**
   - `graph.json`: Color groups distinguishing `00_Peta_Utama`, `02_Peta_Tema`, `03_Catatan_Saya`, and each book under `01_Buku/`.
   - `snippets/colab-hub-rtl.css` + `appearance.json` (when `rtl: true`): Clean RTL typography & direction rules for Arabic notes without breaking mixed Indonesian/English UI.

### 5.5 Safe `update` Mode Ownership & Snapshot Contract
- Every Markdown file generated by Colab-Hub carries YAML frontmatter `generated_by: colab-hub` and `source_hash: <sha256>`.
- On `mode: "update"`:
  - The existing vault is downloaded read-only from `existing_vault_drive_id` into the VM working directory. The original Drive folder is **never modified or deleted**.
  - All updated output is written to a **new Drive output folder snapshot** (`Drive:/Colab-Hub/outputs/<date>_<slug>_<id>/<vault_name>/` + optional `<vault_name>.zip`) using `upload_output_dir()`.
  - **Pre-existing personal vaults (no `.colab_hub/manifest.json`) are supported safely:** because the output is always a fresh Drive folder snapshot, if `existing_vault_drive_id` contains an existing non-Colab-Hub Obsidian vault (`.obsidian/` or `.md` files), Colab-Hub adopts and augments it into the new output snapshot without mutating the source. If a top-level filename like `00_Peta_Utama.md` or `00_Peta_Visual.canvas` already exists without `generated_by: colab-hub`, Colab-Hub preserves the user's file untouched and writes `00_Peta_Utama_ColabHub.md` / `00_Peta_Visual_ColabHub.canvas` instead. If `existing_vault_drive_id` does not exist or is completely empty, fail fast with a clear error.
  - Files inside `03_Catatan_Saya/` and **any** file anywhere in the vault lacking `generated_by: colab-hub` are copied verbatim and never overwritten.
  - Existing Colab-Hub books in `01_Buku/` remain intact unless explicitly re-ingested with the same book slug; newly added books are added alongside them.
  - `00_Peta_Utama.md`, `00_Peta_Visual.canvas`, `02_Peta_Tema/`, and the `## Bagian Terkait di Buku Lain` block inside Colab-Hub-owned notes are regenerated across the full combined corpus.
  - Existing user customizations in `.obsidian/` are preserved unless the file is missing.

---

## 6. What's Left to the Builder

The builder has full autonomy over the following implementation details:
- Exact clustering algorithm choice (e.g., K-Means / Agglomerative / HDBSCAN via `scikit-learn` or lightweight `numpy`/`faiss`) and the heuristic for `num_themes: "auto"`.
- Exact keyphrase/heading extraction heuristic for naming `Tema_XX_<Label>.md` cleanly across Arabic, Indonesian, and English.
- Exact JSON Canvas coordinate layout geometry and node-count cap to keep `00_Peta_Visual.canvas` visually clean.
- Exact filename sanitization rules for Windows/macOS/Android/Obsidian-safe Arabic & Latin slugs (avoiding `/ \ : * ? " < > | ^ # [ ]`).
- Exact storage format inside `.colab_hub/` for incremental embedding reuse on `update`.
- Exact design of `preview_chart.png` (e.g., theme distribution bar chart + cross-book connection matrix).
- Exact unit test fixtures and mocks in Vitest (`tests/`) and Python `unittest` (`tests/python/`), including TS ↔ Python schema parity tests.
