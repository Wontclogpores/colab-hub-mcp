# Colab-Hub Wave 2 — Technical Design Specification

**Date:** 2026-12-01  
**Status:** Ready for User Approval (Builder Check Completed — 5 Findings Resolved)  
**Repository:** `Wontclogpores/colab-hub-mcp` (branch `main`, baseline commit `6c9e7a7`)  
**Selected Approach:** Approach A — Minimal Worker Enablers + 3 Phased Batches (`2A → 2B → 2C`)

---

## 1. Intent & Why

Wave 1 established a production-verified, \$0/month dual-plane orchestration system (Cloudflare Workers Free Plan + Durable Objects SQLite + Google Colab Pro + Google Drive 5 TB + Telegram Control Center) with **6 live runnable recipes** (`download_to_drive`, `audio_lecture_pipeline`, `ocr_pdf_to_drive`, `shamela_bulk_export`, `bootstrap_hub`, `custom_script`).

However, the original Colab-Hub architecture defined **13 recipes across 4 specialized zones**. Currently, the remaining **7 Wave 2 recipes** exist only as `runnable: false` blueprint schemas in `src/recipes/registry.ts` and are rejected by `submit_colab_job` and Telegram Quick Run.

Wave 2 completes the full vision of Colab-Hub by implementing, testing, and activating all **7 remaining recipes**:
- **Zone 2 (Documents, Publishing & Big Data):** `data_crunch`, `publish_document`
- **Zone 3 (Arabic & Turats Computational Linguistics Lab — 3 Benches):** `lab_morphology_semantics` (Meja A), `lab_acoustic_phonetics` (Meja B), `lab_arudh_stylometry` (Meja C)
- **Zone 1 (Media Restoration):** `media_restore_upscale`
- **Zone 4 (AI Training):** `finetune_model`

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. Implement all 7 Wave 2 Python recipes (`recipes/*.py`) with pinned constraint files (`recipes/constraints/*.txt`), Drive `.tar.zst` atomic cache reuse where models/weights are heavy, checkpointing where workloads iterate over multi-file/multi-epoch batches, and standardized outputs (`SUMMARY_FOR_GEMINI.md <= 64 KB`, `preview_chart.png <= 1.5 MB`, `report.pdf`).
2. Add the minimal Worker/runner enablers required for Wave 2 (`bootstrap.ts` dynamic constraints + `runner/reporting.py`, `drive_io.py` subfolder creation for `models/<model_name>/`, Telegram Quick Run dynamic runnable recipes + `cpu_highram` picker, `params.needs_hf_token` validation).
3. Flip all 7 recipes to `runnable: true` across **3 shippable, CI-green batches** (`2A → 2B → 2C`), updating docs (`README.md`, `README.id.md`, `docs/RECIPES.md`) cleanly at completion.
4. Maintain 100% offline-testable TDD coverage (Vitest + Python `unittest`) running on both Linux and Windows in GitHub Actions CI without requiring a live GPU.

### Non-Goals
- **No `OrchestratorCore` modularization (`src/do/orchestrator.ts` refactor):** Explicitly deferred to avoid regression risk to the production-verified 5-step alarm engine, concurrency scheduler, and anti-zombie teardown logic.
- **No new MCP tools or SQLite schema migrations:** Existing 8 anti-timeout MCP tools and existing `jobs` / `pipelines` / `tg_actions` tables already support all Wave 2 requirements (`gpu_profile`, `params_json`, `needs_hf_token`, `preview_chart_file_id`, `summary_file_id`).
- **No Wave 1 recipe rewrites:** Existing Wave 1 recipes (including `ocr_pdf_to_drive.py`'s Wave 1 `tashkeel` note) stay untouched to preserve Wave 1 stability.

### Anti-Goals
- **Never exceed Cloudflare Workers Free Plan limits:** Worker bundle must stay well below 1 MB compressed/uncompressed (currently `178.97 KiB / 41.80 KiB gzip`), active CPU `< 10 ms/req`, `< 50` subrequests/invocation.
- **Never bundle third-party GPL/proprietary Python packages in this MIT repository:** All ML/NLP/typesetting dependencies are dynamically installed inside the user's ephemeral Google Colab VM via `uv pip install` or `apt-get`.
- **Never break existing security invariants:** `job_config.json` unlinking before recipe execution, constant-time auth, `confirm_high_cost` guard on A100/long runs, and `custom_script` secret isolation remain untouched.

---

## 3. Platform & Runtime Constraints

| Layer | Constraint | Design Impact |
|---|---|---|
| **Cloudflare Worker** | Free Plan (`<1 MB` bundle, `<10 ms` CPU/req, `<50` subrequests) | Keep Worker changes minimal (~100 lines total across `bootstrap.ts`, `webhook.ts`, `registry.ts`, `orchestrator.ts`, `state.ts`). |
| **Google Colab Pro VM** | Ubuntu Linux x86_64, Python 3.11/3.12, pre-installed PyTorch + CUDA, ephemeral `/tmp`, 12h max lifetime | Use `uv venv --system-site-packages` by default so recipes reuse Colab's pre-installed CUDA PyTorch instead of downloading multi-GB wheels. Isolate (`system_site_packages=False`) only when a dependency strictly conflicts with Colab base packages. |
| **Colab Runner Contract** | `runner/colab_runner.py` loads `recipes/<safe_name>.py` and calls `mod.run(ctx: RecipeContext)` | Every Wave 2 recipe exposes `RECIPE_META` and `run(ctx: Any) -> None`, reads inputs from `ctx.input_dir`, writes artifacts to `ctx.output_dir`, uses `ctx.report_progress(...)` and `ctx.save_checkpoint(...)`. |
| **Telegram & Gemini Caps** | `SUMMARY_FOR_GEMINI.md <= 64 KB`; `preview_chart.png <= 1.5 MB` (larger files are ignored by `colab_runner.py:256`) | All Wave 2 charts MUST go through `runner/reporting.py` to enforce `<= 1.5 MB` automatically. |
| **Drive 5 TB Layout** | `Colab-Hub/{inbox, outputs, cache, corpora, models, custom_modules}` | Model weights/datasets cache via `ctx.drive_io.sync_cache_bundle(...)` / `upload_cache_bundle_atomic(...)`; fine-tuned models upload into `Drive:/Colab-Hub/models/<model_name>/`. |
| **GitHub Actions CI** | Runs on `ubuntu-latest` (Node 22/24, Python 3.11/3.12) without GPU, TeX, or network | Every recipe's pure logic (argument validation, SQL/DataFrame transforms, Arabic text processing, acoustic math/parsing, stylometry, reporting, mocked CLI invocation) MUST be unit-tested offline. |

---

## 4. Architectural Approaches Considered & Decision

Three approaches were evaluated before writing this design:

1. **Approach A — Minimal Worker Enablers + 3 Phased Batches (`2A → 2B → 2C`) [SELECTED]**
   - Only add strictly needed Worker/runner enablers; do NOT refactor `OrchestratorCore`.
   - Implement and ship Wave 2 in 3 cohesive batches (Zone 2 CPU → Zone 3 Arabic Lab → Zone 1 & 4 Heavy GPU), each flipping `runnable: true` with green TDD tests and CI.
   - *Why chosen:* Lowest regression risk to production-live Wave 1, fastest incremental value delivery, clean rollback boundary per batch.
2. **Approach B — Refactor `OrchestratorCore` First, Then Implement Wave 2**
   - Splits `src/do/orchestrator.ts` (~1,494 lines) before adding Wave 2.
   - *Rejected:* Adds refactor churn and regression risk to a working production engine without unlocking any Wave 2 capability.
3. **Approach C — Big-Bang Single Release of All 7 Recipes**
   - Implements all 7 recipes in one giant PR/commit.
   - *Rejected:* Harder to review, debug dependency/constraint issues, and verify incrementally on CI and Colab.

---

## 5. Foundation Enablers (Shared Across All Wave 2 Batches)

All 5 enablers below are implemented at the start of **Batch 2A** and stay stable through 2B and 2C.

### 5.1 Dynamic Constraints & Shared Reporting Download (`src/colab/bootstrap.ts`)
Currently, `buildBootstrapPython()` hardcodes downloading only `common.txt`, `ocr.txt`, and `audio.txt` (lines 91–93).

**Change:**
- Download `runner/reporting.py` alongside `runner/colab_runner.py`, `runner/drive_io.py`, and `runner/uv_env.py`:
  ```python
  _dl('runner/reporting.py', '/tmp/colab_hub/runner/reporting.py')
  ```
- Download the recipe-specific constraint file dynamically (optional) while preserving Wave 1 `ocr.txt` and `audio.txt` for backward compatibility:
  ```python
  _dl('recipes/constraints/common.txt', '/tmp/colab_hub/recipes/constraints/common.txt', optional=True)
  _dl('recipes/constraints/ocr.txt', '/tmp/colab_hub/recipes/constraints/ocr.txt', optional=True)
  _dl('recipes/constraints/audio.txt', '/tmp/colab_hub/recipes/constraints/audio.txt', optional=True)
  _dl('recipes/constraints/${safeRecipe}.txt', '/tmp/colab_hub/recipes/constraints/${safeRecipe}.txt', optional=True)
  ```
- Update `tests/colab_bootstrap.test.ts` to assert both `runner/reporting.py` and `recipes/constraints/${safeRecipe}.txt` are present in the generated bootstrap script.

### 5.2 Shared Reporting, Arabic Chart Shaping & Size-Capped Visuals (`runner/reporting.py`)
A lightweight stdlib-first Python module (`runner/reporting.py`) imported by Wave 2 recipes (living in `/tmp/colab_hub/runner/`, already on `sys.path` when `colab_runner.py` runs):

1. **`shape_arabic_text(text: str) -> str`**
   - Attempts to import `arabic_reshaper` and `bidi.algorithm.get_display`.
   - If available, returns `get_display(arabic_reshaper.reshape(text))` so Matplotlib charts render properly connected RTL Arabic titles/labels.
   - If not installed (e.g., offline minimal CI environment), safely returns `text` unchanged without raising.
2. **`save_preview_chart(fig: Any, output_dir: Path, filename: str = "preview_chart.png", max_bytes: int = 1_500_000) -> Path`**
   - Saves a Matplotlib `Figure` (using `fig.savefig(..., dpi=150, bbox_inches="tight")`) or a Pillow `Image`.
   - Checks resulting file size against `max_bytes` (default `1_500_000`, matching `MAX_PREVIEW_CHART_BYTES` in `colab_runner.py:23`).
   - If oversized: re-saves at descending DPI steps (`110`, `85`, `72`) for Matplotlib, or converts/resizes via Pillow (quantize/downscale by `0.75` loop) until `<= max_bytes`.
   - Closes Matplotlib figures (`plt.close(fig)`) to prevent RAM leaks on CPU/GPU VMs.
3. **`render_report_pdf(output_dir: Path, title: str, sections: List[Tuple[str, str]], image_paths: Optional[List[Path]] = None, filename: str = "report.pdf", rtl: bool = False) -> Path`**
   - Produces a clean, readable `report.pdf` for `data_crunch`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, and `lab_arudh_stylometry` without requiring heavy TeX installations.
   - Deterministic strategy:
     - Primary: Use `matplotlib.backends.backend_pdf.PdfPages` (always available in Colab and whenever Matplotlib is installed in recipe venvs) to render a structured multi-page PDF with title banner, key metrics/tables (applying `shape_arabic_text` when `rtl=True`), and embedded chart figures.
     - Fallback (when Matplotlib is not available, e.g., pure stdlib CI test): Emit a valid minimal single-page PDF-1.4 document with ASCII summary lines using pure Python stdlib so `report.pdf` is always a valid `%PDF-1.4` file even in headless unit tests.
4. **`write_summary_markdown(output_dir: Path, title: str, metadata: Dict[str, Any], highlights: List[str], notes: Optional[List[str]] = None) -> Path`**
   - Writes standardized `SUMMARY_FOR_GEMINI.md` with clear sections (`## Metadata`, `## Key Findings`, `## Output Artifacts`, optional `## Notes`), staying cleanly under the 64 KB cap enforced by `colab_runner.py`.

### 5.3 Drive Subfolder & Model Directory Upload (`runner/drive_io.py`)
`finetune_model` must save trained adapters and checkpoints into `Drive:/Colab-Hub/models/<model_name>/`, and some recipes may need nested directory upload or folder lookup.

**Changes in `runner/drive_io.py`:**
1. **`ensure_subfolder(self, parent_id: str, name: str) -> str`**
   - Queries `self.list_files(parent_id, name_equals=name, page_size=5)` and returns the first match whose `mimeType == "application/vnd.google-apps.folder"`.
   - If none exists, creates the folder via `POST {self.drive_api_base}/files?fields=id,name` with `{"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]}` and returns its `id`.
2. **`upload_dir_to_folder(self, local_dir: Path, parent_id: str, exclude_names: Optional[set[str]] = None, replace_existing: bool = False) -> List[Dict[str, Any]]`**
   - Walks `sorted(local_dir.rglob("*"))` and uploads each file to `parent_id` (flattening nested relative paths with `__`), returning the standard `ResultFileMeta` list (`name`, `size_bytes`, `drive_id`, `url`).
   - When `replace_existing=True` (used by `finetune_model` with `overwrite=true`), uploads the new file first and then deletes older Drive files in `parent_id` with the exact same `name` (atomic deduplication, matching `upload_cache_bundle_atomic` and `save_checkpoint`).
   - Refactors `upload_output_dir` to delegate to `upload_dir_to_folder(output_dir, self.drive_folder_ids["job_output"], exclude_names={"_checkpoint.json"})` so there is zero duplicated upload logic.
3. **`resolve_and_download_input` enhancement:**
   - Currently downloads direct non-Google-Apps files inside a folder (`page_size=50`). Keep this exact behavior as default, and also handle 1 level of subdirectories if a folder input contains nested subfolders (e.g., author folders for `lab_arudh_stylometry` or multi-author corpora), preserving relative subfolder names inside `ctx.input_dir` (capped at 200 files total to prevent runaway downloads).

### 5.4 Dynamic Telegram Quick Run & Filename Inference (`src/telegram/webhook.ts`, `src/recipes/registry.ts`)
1. **Dynamic File-Driven Quick Run Recipe List (`src/telegram/webhook.ts`):**
   - Replace static `WAVE1_RECIPES` (`r.wave === 1 && r.name !== "custom_script"`) with a helper `getQuickRunRecipes()` filtering `RECIPES.filter((r) => r.runnable && r.quick_runnable !== false)` where `quick_runnable: false` is set on recipes that require mandatory parameters incompatible with 1-tap Inbox Quick Run (`custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub`). This yields up to **9 file-driven Quick Run recipes** once Wave 2 completes, guaranteeing Quick Run never boots a GPU runtime only to fail on missing required params.
   - **Auto-update GPU profile on recipe switch:** When the user taps `set_recipe` in `renderQuickRunConfig`, automatically update `gpu_profile` to `getRecipe(newRecipe).default_gpu_profile` so switching from `.pdf` (`t4`) to `publish_document` drops to `cpu` (preventing wasted GPU CUs) and switching to `media_restore_upscale` upgrades to `l4`. Users can still override GPU manually via the GPU buttons right after.
   - Lay out recipe buttons in **2-column compact rows** (max 2 buttons per row, truncated to 24 chars each) instead of 1 button per row (at most 5 recipe rows + 2 GPU rows + 1 back row = 8 compact rows).
   - Update GPU picker in `renderQuickRunConfig()` from `["cpu", "t4", "l4", "a100"]` to 2 clean rows:
     - Row 1: `["cpu", "cpu_highram"]` (displayed as `CPU` / `CPU-HR`)
     - Row 2: `["t4", "l4", "a100"]` (displayed as `T4` / `L4` / `A100`)
   - Update Wave 2 notice text in `renderQuickRunPreview()` to be recipe-agnostic (`belum aktif — tap Ganti GPU/Recipe untuk memilih recipe aktif`).
2. **Filename Inference (`src/recipes/registry.ts`):**
   - Add `.md`, `.markdown`, `.tex`, `.typ`, `.docx` → `{ recipe: "publish_document", gpu_profile: "cpu" }` in `inferRecipeFromFilename()` (once `publish_document` is runnable in Batch 2A).

### 5.5 Consistent `needs_hf_token` Handling (`src/do/orchestrator.ts`, `src/do/state.ts`)
- Currently `orchestrator.ts:505` and `state.ts:113` check `s.needs_hf_token === true || (recipe === "audio_lecture_pipeline" && params.diarize === true)`.
- Extend both checks to also honor `params.needs_hf_token === true` (so callers passing `recipe_params: { needs_hf_token: true }` on `finetune_model`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, or `custom_script` trigger both fail-fast validation when `HF_TOKEN` is unset and automatic token brokering when set).
- Update `requires_hf_token_when` metadata on `finetune_model` (and optionally `lab_morphology_semantics` / `lab_acoustic_phonetics`) in `src/recipes/registry.ts` to `"needs_hf_token === true (for gated HF models)"`.
- Note: Existing `confirm_high_cost` guard in `orchestrator.ts` already enforces explicit confirmation when `gpu_profile === "a100"` or `max_runtime_minutes > 180` — this automatically protects heavy `media_restore_upscale` and `finetune_model` runs without extra code.

---

## 6. Detailed Specifications for All 7 Wave 2 Recipes

All recipes follow the exact Wave 1 convention:
- Export `RECIPE_META = { "name": ..., "zone": ..., "wave": 2, "default_gpu_profile": ... }` and `def run(ctx: Any) -> None`.
- Use `uv_env.ensure_recipe_venv(...)` with pinned `recipes/constraints/<recipe>.txt` (when installing packages) and invoke heavy third-party libraries via the isolated venv Python executable (`py_bin`) or direct Python helper script executed under `py_bin` so dependency resolution never breaks the outer `colab_runner.py` stdlib process!
  > **Important Architectural Pattern:** Because `colab_runner.py` runs under Colab's system Python while `ensure_recipe_venv` creates an isolated venv at `/tmp/colab_hub_venvs/<recipe>/`, Wave 2 recipes that install packages into a `uv` venv MUST run the heavy compute step using `subprocess.run([str(py_bin), ...])` (passing a JSON payload/config path and reading results back from disk), just like `ocr_pdf_to_drive.py` and `audio_lecture_pipeline.py` do. Pure-stdlib orchestration, validation, progress reporting, checkpointing, and Drive upload remain in the outer `run(ctx)`.

---

### Batch 2A — Zone 2: Fast CPU Analytics & Arabic Typesetting

#### Recipe 1: `data_crunch` (`recipes/data_crunch.py`)
- **Zone:** `docs` (Zone 2) | **Default GPU:** `cpu_highram` | **Recommended:** `["cpu_highram", "cpu"]`
- **Constraints:** `recipes/constraints/data_crunch.txt` (`duckdb>=1.1.0,<2.0.0`, `polars>=1.12.0,<2.0.0`, `pyarrow>=17.0.0,<20.0.0`, `matplotlib>=3.9.0,<4.0.0`, `openpyxl>=3.1.0,<4.0.0`, `arabic-reshaper>=3.0.0,<4.0.0`, `python-bidi>=0.6.0,<1.0.0`).
- **Parameters (`params_schema`):**
  - `sql_query`: `string (optional)` — DuckDB SQL query where loaded input tables are registered by sanitized stem name (plus convenience alias `data` pointing to the first/primary table). If omitted, runs automatic profiling (row/column counts, null rates, numeric summary stats, top categorical values).
  - `charts`: `boolean (default true)` — Generates up to 4 auto-selected visualizations (numeric histograms / correlation or top-N bar chart) into a single clean dashboard `preview_chart.png` (`<= 1.5 MB`).
  - `chart_x`: `string (optional)` — Explicit X column for chart.
  - `chart_y`: `string (optional)` — Explicit Y column for chart.
  - `export_csv`: `boolean (default false)` — Also exports `output.csv` (capped at 500k rows with warning if larger).
- **Inputs:** Any `.csv`, `.tsv`, `.parquet`, `.jsonl`, `.json`, `.xlsx` files in `ctx.input_dir` (from `drive_input`). Raises clear `FileNotFoundError` if none found.
- **Execution Flow:**
  1. Discover tabular files in `ctx.input_dir`.
  2. Prepare `uv` venv (`data_crunch`) with `recipes/constraints/data_crunch.txt`.
  3. Run worker script inside `py_bin`:
     - Register every input file as a DuckDB view/table (`.csv`/`.tsv` via `read_csv_auto`, `.parquet` via `read_parquet`, `.json`/`.jsonl` via `read_json_auto`, `.xlsx` via `polars.read_excel` → DuckDB registration).
     - Execute `sql_query` if provided (read-only safety note: local ephemeral VM, full DuckDB SQL allowed); otherwise compute profile + sample table via DuckDB/Polars.
     - Export result relation to `ctx.output_dir / "output.parquet"` (ZSTD compression) and optional `output.csv`.
     - Write `profile.json` with schema, row counts, null percentages, numeric min/median/mean/max, and top categories.
     - If `charts=True`: render a multi-panel Matplotlib figure (using `shape_arabic_text` for RTL labels) and save via `reporting.save_preview_chart(..., max_bytes=1_500_000)`.
     - Render `report.pdf` via `reporting.render_report_pdf(...)` embedding summary stats + `preview_chart.png`.
  4. Write `SUMMARY_FOR_GEMINI.md` with dataset dimensions, SQL query executed (if any), schema summary, top statistical takeaways, and output file links.
- **Outputs:** `output.parquet`, `profile.json`, `report.pdf`, `preview_chart.png` (when `charts=true`), optional `output.csv`, `SUMMARY_FOR_GEMINI.md`.

#### Recipe 2: `publish_document` (`recipes/publish_document.py`)
- **Zone:** `docs` (Zone 2) | **Default GPU:** `cpu` | **Recommended:** `["cpu"]`
- **Constraints:** `recipes/constraints/publish_document.txt` (`pyyaml>=6.0,<7.0`, `markdown>=3.7,<4.0`). (Primary compilers are native Linux binaries: `typst`, `xelatex`, `pandoc`.)
- **Parameters (`params_schema`):**
  - `engine`: `'typst' | 'xelatex' | 'pandoc' (default 'typst')`
  - `font`: `string (default 'Amiri')` — Supports `'Amiri'`, `'Scheherazade New'`, `'Noto Naskh Arabic'`, or custom `.ttf`/`.otf` font bundled in `drive_input`.
  - `rtl`: `boolean (default true)` — Enables Arabic right-to-left layout, BiDi paragraph direction, and Arabic font shaping.
  - `title`: `string (optional)` — Document title (inferred from filename or Markdown H1 if omitted).
  - `author`: `string (optional)` — Author metadata.
  - `export_epub`: `boolean (default false)` — Also produces `<stem>.epub` via Pandoc.
  - `paper_size`: `'a4' | 'letter' | 'b5' (default 'a4')`
- **Inputs:** `.md`, `.markdown`, `.tex`, `.typ`, `.docx`, or `.txt` from `ctx.input_dir` (plus optional `.bib`, `.ttf`/`.otf`, and local images in the same input folder). Raises `FileNotFoundError` if no source document is found.
- **Tool Provisioning & Caching Strategy (Fast on Colab Linux):**
  - **Fonts (Amiri & Scheherazade New):** Install via `apt-get install -y fonts-hosny-amiri fonts-sil-scheherazade` (fast ~5s on Ubuntu Colab) or download official SIL/Amiri TTFs into `ctx.cache_dir / "fonts"` and cache atomically (`fonts_arabic` bundle in Drive `cache/`) so repeat runs are instant. Register custom fonts from `ctx.input_dir` (`*.ttf`, `*.otf`).
  - **`typst` engine (default — fastest, ~3s install):** Download pinned static Linux x86_64 `typst` binary (`v0.13.x`) from GitHub Releases (or restore from Drive `cache/typst_bin.tar.zst`) — zero apt bloat and native HarfBuzz Arabic RTL shaping! If input is `.md`, convert cleanly to a styled `.typ` wrapper (with `#set text(font: ..., dir: rtl, lang: "ar")` when `rtl=true`, page numbering, margins, headings, code/quote blocks) and compile `typst compile --font-path ... input.typ output/report.pdf`. If input is already `.typ`, compile directly.
  - **`xelatex` engine (classic scholarly Arabic publishing):** Ensure `texlive-xetex`, `texlive-lang-arabic`, `texlive-fonts-recommended`, `pandoc` via `apt-get` (only installed when `engine == "xelatex"`). If input is `.tex`, compile directly with `xelatex -interaction=nonstopmode` (2 passes for TOC/cross-refs). If input is `.md`/`.docx`, convert via `pandoc --pdf-engine=xelatex` using a clean built-in polyglossia/Amiri template (`\setmainlanguage{arabic}`, `\newfontfamily\arabicfont[Script=Arabic]{Amiri}`).
  - **`pandoc` engine:** Uses `pandoc` with `--pdf-engine=typst` (fast default) or `--pdf-engine=xelatex` if `xelatex` is present, and generates `.epub` cleanly when `export_epub=true` (or always for `.epub` requests).
- **Outputs:** `report.pdf`, optional `book.epub`, compiled intermediate source (`document.typ` or `document.tex` for reproducibility), `SUMMARY_FOR_GEMINI.md` (including page count, engine, font used, warnings).

---

### Batch 2B — Zone 3: Arabic & Turats Computational Linguistics Lab (3 Benches)

#### Recipe 3: `lab_morphology_semantics` (`recipes/lab_morphology_semantics.py` — Meja A: Sharf, Nahwu & Diachronic Semantics)
- **Zone:** `turats` (Zone 3) | **Default GPU:** `t4` | **Recommended:** `["t4", "l4"]`
- **Constraints:** `recipes/constraints/lab_morphology_semantics.txt` (`camel-tools>=1.5.5,<2.0.0`, `sentence-transformers>=3.2.0,<5.0.0`, `faiss-cpu>=1.9.0,<2.0.0`, `polars>=1.12.0,<2.0.0`, `pyarrow>=17.0.0,<20.0.0`, `matplotlib>=3.9.0,<4.0.0`, `scikit-learn>=1.5.0,<2.0.0`, `arabic-reshaper>=3.0.0,<4.0.0`, `python-bidi>=0.6.0,<1.0.0`). Optional `stanza>=1.9.0,<2.0.0` only installed if `enable_stanza=true` to keep base install fast.
- **Parameters (`params_schema`):**
  - `target_root`: `string (optional)` — Target Arabic root or lemma to trace (e.g. `"عقل"`, `"علم"`, `"فقه"`). If omitted, performs corpus-wide root/POS frequency & top-lemma analysis.
  - `century_range`: `[number, number] (default [2, 9])` — Hijri century window `[start_h, end_h]` for diachronic semantic shift tracking.
  - `mode`: `'full' | 'morphology' | 'semantics' (default 'full')` — Allows running fast morphological/root extraction only, semantic embeddings + FAISS only, or both.
  - `disambiguator`: `'bert' | 'mle' (default 'bert')` — `'bert'` uses `BERTUnfactoredDisambiguator.pretrained('ca')` (`CAMeLBERT-CA`, highest Classical Arabic accuracy; requires GPU or slow CPU); `'mle'` uses `MLEDisambiguator.pretrained('calima-msa-r13')` (~100 MB, fast CPU/low-VRAM mode).
  - `enable_stanza`: `boolean (default false)` — Enables Stanza Arabic dependency parsing (UD treebank) on matched sentences.
  - `embedding_model`: `string (default 'BAAI/bge-m3')` — Dense multilingual/Arabic embedding model for semantic drift & FAISS indexing.
  - `max_passages`: `number (default 2000)` — Safety cap on passages embedded per run to bound GPU memory and runtime.
  - `needs_hf_token`: `boolean (default false)` — Optional if user specifies a gated HF model.
- **Inputs:** `.jsonl` (from `shamela_bulk_export`, preserving `book_id`, `author_century_h` / `century_h`, `page`, `vol`, `text`), `.parquet`, `.txt`, `.md`, or OpenITI `.mARkdown` files in `ctx.input_dir`.
  - Automatic metadata extractor parses Hijri century from JSONL fields (`century_h`, `death_ah`, `date_ah`) OR OpenITI filename convention (`0310Tabari...` → century 4H) OR falls back to `"unknown"` bucket so non-dated texts still run cleanly!
- **Drive Caching:**
  - Syncs `camel_data` to `ctx.cache_dir / "camel"` (matching `CAMEL_TOOLS_DATA` env var already set by `colab_runner.py:185`!) via `sync_cache_bundle(f"camel_data_{disambiguator}", ctx.cache_dir / "camel")` + atomic upload after `camel_data` download:
    - `disambiguator == 'bert'`: installs `morphology-db-msa-s31` + `disambig-bert-unfactored-ca` (`CAMeLBERT-CA`).
    - `disambiguator == 'mle'`: installs `morphology-db-msa-r13` + `disambig-mle-calima-msa-r13`.
  - Syncs HF embeddings (`bge-m3`) via `sync_cache_bundle("lab_meja_a_hf", ctx.cache_dir / "hf")`.
- **Execution Flow (Subprocess-Isolated Stages for 16 GB T4 VRAM Safety):**
  1. Parse & normalize input corpus passages (preserving `[ج X / ص Y]` citations where present) into normalized records `(doc_id, citation, century_h, text)`.
  2. **Morphology stage (`mode in ('full', 'morphology')`):** Run in its own `py_bin` subprocess using the selected CAMeL Tools disambiguator (`BERTUnfactoredDisambiguator.pretrained('ca')` or `MLEDisambiguator.pretrained('calima-msa-r13')`) to extract root (`root`), lemma (`lex`), POS (`pos`), and morphological features per token. Filter/tag passages matching `target_root` (matching both normalized root and surface stem fallback so classical spelling variants aren't missed). Exiting this subprocess guarantees 100% GPU VRAM reclamation before loading `bge-m3` on a 16 GB T4! Checkpoint after morphology stage (`stage: "morphology_done"`).
  3. **Diachronic Semantics stage (`mode in ('full', 'semantics')`):** Run in a fresh `py_bin` subprocess: embed matched (or sampled) passages using `embedding_model` (`bge-m3` on CUDA FP16 if GPU available, else CPU), build a FAISS `IndexFlatIP` index (saved as `semantic.index`), compute per-century centroids within `century_range`, measure cosine semantic drift across centuries, and extract top semantic neighbors & representative quotations per century.
  4. **Optional Stanza stage (`enable_stanza=true`):** Parse up to 200 representative target sentences with Stanza Arabic UD parser and store dependency relations in `syntax_trees.jsonl`.
  5. **Visualization & Reporting:** Generate `preview_chart.png` (`<= 1.5 MB`) showing (a) root/lemma frequency & POS distribution across Hijri centuries and (b) 2D PCA/UMAP-like projection or cosine drift trajectory across centuries with shaped Arabic labels. Export `results.parquet`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md` (with top citations `[ج X / ص Y]` per century).
- **Outputs:** `results.parquet`, `semantic.index` (when semantics enabled), optional `syntax_trees.jsonl`, `report.pdf`, `preview_chart.png`, `SUMMARY_FOR_GEMINI.md`.

#### Recipe 4: `lab_acoustic_phonetics` (`recipes/lab_acoustic_phonetics.py` — Meja B: 'Ilm al-Ashwat / Arabic Phonetics)
- **Zone:** `turats` (Zone 3) | **Default GPU:** `t4` | **Recommended:** `["t4"]`
- **Constraints:** `recipes/constraints/lab_acoustic_phonetics.txt` (`praat-parselmouth>=0.4.5,<1.0.0`, `librosa>=0.10.2,<1.0.0`, `soundfile>=0.12.1,<1.0.0`, `scipy>=1.13.0,<2.0.0`, `numpy>=1.26.0,<3.0.0`, `matplotlib>=3.9.0,<4.0.0`, `transformers>=4.46.0,<5.0.0`, `arabic-reshaper>=3.0.0,<4.0.0`, `python-bidi>=0.6.0,<1.0.0`).
- **Parameters (`params_schema`):**
  - `measure_vot`: `boolean (default true)` — Estimates Voice Onset Time (VOT in ms) for detected stop bursts / speech-onset transitions.
  - `export_textgrid`: `boolean (default true)` — Exports Praat-compatible `.TextGrid` files with `intervals` (voiced/unvoiced/silence + optional Wav2Vec2 aligned Arabic character/word intervals) and `points` (burst/VOT markers).
  - `align_arabic`: `boolean (default true)` — Uses `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` (cached in Drive `cache/lab_meja_b_hf`) for CTC forced/frame-level Arabic transcription & segment timing; falls back gracefully to Praat/Librosa voiced-interval segmentation if `align_arabic=false` or audio is non-speech.
  - `f0_min`: `number (default 75)` — Minimum pitch Hz (75 Hz male default; 100 Hz female).
  - `f0_max`: `number (default 500)` — Maximum pitch Hz.
  - `max_formant_hz`: `number (default 5500)` — Praat Burg ceiling (5000 Hz male, 5500 Hz general/female).
  - `needs_hf_token`: `boolean (default false)`
- **Inputs:** Audio/video files (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mkv`) in `ctx.input_dir`. Non-WAV files are converted cleanly to 16 kHz mono PCM WAV via `ffmpeg` before Praat/Wav2Vec2 analysis.
- **Execution Flow:**
  1. Convert each audio input to 16 kHz mono WAV (checkpointing per file via `completed_files`).
  2. **Praat / Parselmouth acoustic extraction:**
     - Pitch contour (`F0` min/mean/median/max Hz) via `snd.to_pitch(pitch_floor=f0_min, pitch_ceiling=f0_max)`.
     - Formants `F1`, `F2`, `F3` (Hz) via `snd.to_formant_burg(max_number_of_formants=5, maximum_formant=max_formant_hz)` sampled over voiced nuclei (useful for Arabic pharyngeal/emphatic *tafkhim* vs *tarqiq* F2 drop analysis!).
     - Intensity (dB) and syllable/vowel nucleus duration in milliseconds (quantifying *harakah* vs *madd* 2/4/6-count duration ratios).
     - If `measure_vot=true`: detect energy-derivative burst onsets preceding periodicity onset to estimate VOT (ms) per stop candidate.
  3. **Optional Wav2Vec2-XLSR-Arabic alignment (`align_arabic=true`):**
     - Run CTC frame decoding with `return_timestamps="word"` (chunked to 30s windows to prevent GPU OOM on long recitations/lectures) to extract word/segment timestamps and Arabic transcript.
  4. **Export `.TextGrid` (`export_textgrid=true`):**
     - Generate standard Praat `ooTextFile` `"TextGrid"` file per input audio containing Tier 1 (`segments` / Arabic words or voiced nuclei) and Tier 2 (`acoustics` / VOT & duration annotations).
  5. **Visualization & Reporting:**
     - Generate `preview_chart.png` (`<= 1.5 MB`) featuring a 3-panel publication acoustic plot of the primary audio clip: (1) Waveform + detected intervals, (2) Wideband Spectrogram with F1/F2/F3 formant tracks & F0 overlay, (3) Vowel/nucleus F1-F2 scatter (inverted axes per IPA/phonetics convention) + duration distribution.
     - Export `measurements.csv`, `*.TextGrid`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md` (with summary statistics for F0, F1/F2/F3, mean vowel/madd durations, VOT stats, and per-file table).
- **Outputs:** `measurements.csv`, `*.TextGrid`, `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`.

#### Recipe 5: `lab_arudh_stylometry` (`recipes/lab_arudh_stylometry.py` — Meja C: 'Arudh Prosody & Authorship Forensics)
- **Zone:** `turats` (Zone 3) | **Default GPU:** `t4` | **Recommended:** `["t4", "l4"]`
- **Constraints:** `recipes/constraints/lab_arudh_stylometry.txt` (`scikit-learn>=1.5.0,<2.0.0`, `scipy>=1.13.0,<2.0.0`, `numpy>=1.26.0,<3.0.0`, `transformers>=4.46.0,<5.0.0`, `sentencepiece>=0.2.0,<1.0.0`, `matplotlib>=3.9.0,<4.0.0`, `arabic-reshaper>=3.0.0,<4.0.0`, `python-bidi>=0.6.0,<1.0.0`).
- **Parameters (`params_schema`):**
  - `task`: `'arudh' | 'stylometry' | 'both' (default 'both')`
  - `arudh_model`: `string (optional)` — Optional ByT5 `'arudh` checkpoint. **Disambiguation convention:**
    - Prefix `drive:<model_name>` or `models/<model_name>` → downloaded from `Drive:/Colab-Hub/models/<model_name>/` (interoperable directly with models fine-tuned by `finetune_model`!).
    - Any other `<org>/<repo>` string → loaded from Hugging Face Hub (using `HF_TOKEN` if `needs_hf_token: true`).
    - When omitted: runs our built-in deterministic **Classical Khalil-bin-Ahmad Algorithmic 'Arudh Scansion Engine** (Arabic orthographic-to-'arudhi writing rules: *tanwin → nun*, *shaddah → geminate*, *al-shamsiyyah/qamariyyah*, *ishba'*, binary *harakah/sukun* `1/0` pattern matching against the 16 classical *buhur* — Tawil, Kamil, Basit, Wafir, Rajaz, Ramal, Khafif, Mutaqarib, Sari', Munsarih, Mutadarik, Madid, Hazaj, Mujtathth, Mudari', Muqtadab — with edit-distance confidence score).
  - `arudh_prompt_prefix`: `string (default 'arudh: ')` — Input prefix passed to ByT5 per hemistich (matching `finetune_model`'s Seq2Seq `{"input_text": "arudh: <hemistich>", "target_text": "..."}` schema). Output parser accepts (a) binary `1/0` prosodic pattern (`[01\s]+`), (b) `bahr: <name> | pattern: <01>`, or (c) Arabic *kitabah 'arudhiyyah* text (converted via our deterministic `1/0` encoder and matched against the 16 *buhur*).
  - `needs_hf_token`: `boolean (default false)` — Required only when `arudh_model` points to a private/gated Hugging Face repo.
  - `poem_lines`: `string[] (optional)` — Direct list of Arabic verse lines (hemistichs separated by `***`, `|`, `\t`, or `   `) if the user doesn't pass `drive_input`.
  - `function_words`: `string[] (optional)` — Custom Arabic *huruf ma'ani* / function word list for stylometry (defaults to a curated 80-word classical Arabic *huruf ma'ani* list: `في، من، على، إلى، عن، أن، إن، ما، لا، قد، ثم، بل، لكن، إذ، إذا، حيث، ...`).
  - `n_mfw`: `number (default 100)` — Top Most Frequent Words (MFW) for Burrows' Delta & PCA.
  - `target_doc`: `string (optional)` — Filename/label of the disputed text (*tahqiq al-nisbah*) whose author attribution distance is ranked against all known author corpora.
- **Inputs:**
  - For `'arudh'`: `poem_lines` param OR `.txt` / `.md` / `.jsonl` files in `ctx.input_dir`.
  - For `'stylometry'`: Multiple `.txt` / `.md` / `.jsonl` files in `ctx.input_dir` (filename prefix `Author__Title.txt` or subfolder `Author/Title.txt` defines author labels; works cleanly with `>= 2` documents).
- **Execution Flow:**
  1. **`arudh` sub-task:**
     - Clean & split Arabic verses into *sadr* + *'ajuz* hemistichs.
     - Run deterministic *kitabah 'arudhiyyah* + binary `1/0` *harakah/sukun* prosodic encoder + 16-*bahr* matcher (with optional ByT5 neural refinement when `arudh_model` is set and cached/loaded).
     - Record per-verse *kitabah 'arudhiyyah*, binary pattern, matched *bahr* (meter), *qafiyah* (rhyme letter *rawi*), and meter confidence score; aggregate dominant *bahr* across the poem.
  2. **`stylometry` sub-task:**
     - Normalize Arabic script (preserving *huruf ma'ani* distinctions while unifying decorative tatwil/kashida).
     - Extract: (a) Classical Arabic *huruf ma'ani* relative frequencies, (b) Top-`n_mfw` word frequencies + character 3–5 gram TF-IDF features.
     - Compute **Burrows' Delta** (z-score Manhattan distance matrix), cosine distance matrix, and **PCA (2D)** via `scikit-learn`.
     - If `target_doc` is specified, rank candidate authors from closest to farthest with Delta confidence scores.
  3. **Visualization & Reporting:**
     - Generate `preview_chart.png` (`<= 1.5 MB`): meter distribution / confidence bar chart (for `arudh`), 2D PCA author scatter + Burrows' Delta heatmap/ranking (for `stylometry`), or side-by-side dual panel (for `both`).
     - Export `analysis.json`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Outputs:** `analysis.json`, `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`.

---

### Batch 2C — Zone 1 & 4: Heavy GPU Restoration & Fine-Tuning

#### Recipe 6: `media_restore_upscale` (`recipes/media_restore_upscale.py`)
- **Zone:** `media` (Zone 1) | **Default GPU:** `l4` | **Recommended:** `["l4", "a100"]`
- **Constraints:** `recipes/constraints/media_restore_upscale.txt` (`pillow>=10.0.0,<12.0.0`, `opencv-python-headless>=4.10.0,<5.0.0`, `numpy>=1.26.0,<3.0.0`, `spandrel>=0.4.0,<1.0.0`, `spandrel-extra-arches>=0.2.0,<1.0.0`, `huggingface-hub>=0.25.0,<1.0.0`).
  > **Modern Python 3.11/3.12 Packaging & Runtime License Decision:**
  > - Legacy `realesrgan` and `basicsr` PyPI packages break on PyTorch 2.4+ / `torchvision>=0.17` (`functional_tensor` removed). Using **`spandrel`** (MIT) + **`spandrel-extra-arches`** (`MAIN_REGISTRY.add(*EXTRA_REGISTRY)`, installed dynamically inside the user's Colab VM — never bundled in this MIT repo; S-Lab non-commercial runtime license noted in `docs/RECIPES.md`) natively loads official **Real-ESRGAN** and **CodeFormer** PyTorch weights cleanly on modern Colab PyTorch 2.x + Python 3.11/3.12.
  > - **Pinned Weight Sources (cached atomically in `Drive:/Colab-Hub/cache/media_restore_weights.tar.zst`):**
  >   - Real-ESRGAN 2×: `https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth`
  >   - Real-ESRGAN 4×: `https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth`
  >   - CodeFormer: `https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth`
  >   - RIFE (`interpolate` mode): Uses pinned **Practical-RIFE PyTorch** (`hzwer/ECCV2022-RIFE` / Hugging Face `AlexWortega/RIFE` `flownet.pkl` running natively on Colab CUDA PyTorch, avoiding Vulkan ICD issues on headless Colab VMs), with automatic graceful fallback to `ffmpeg` `minterpolate` optical-flow filter when CUDA or RIFE weights are unavailable (recording the backend actually used in `SUMMARY_FOR_GEMINI.md`).
- **Parameters (`params_schema`):**
  - `mode`: `'face_restore' | 'upscale' | 'interpolate' (default 'upscale')`
  - `scale`: `number (default 2)` — Upscale factor (`2` or `4`).
  - `fidelity`: `number (default 0.7)` — CodeFormer fidelity weight `w` (`0.0` = max quality, `1.0` = max identity fidelity) when `mode == 'face_restore'`.
  - `fps_multiplier`: `number (default 2)` — Frame-rate multiplier (`2` or `4`) for video `interpolate` mode.
  - `tile_size`: `number (default 512)` — Tile size for tiled GPU inference (prevents CUDA OOM on 4K scans/images!).
- **Inputs:** Images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`) or videos (`.mp4`, `.mkv`, `.mov`, `.webm`) in `ctx.input_dir`.
- **Execution Flow:**
  1. Sync restoration weights cache (`media_restore_weights`) from Drive `cache/` to `ctx.cache_dir / "restore_weights"`.
  2. **`upscale` mode (images & video frames):** Load official Real-ESRGAN `x2plus` / `x4plus` weights via `spandrel.ModelLoader` on CUDA (FP16 on L4/A100/T4) with tiled inference (`tile_size`, 16px overlap) to eliminate seams and OOM. For videos, extract frames via `ffmpeg`, process in batches with per-batch checkpointing (`completed_files`), and re-mux audio + restored video via `ffmpeg` (`libx264` CRF 18).
  3. **`face_restore` mode:** Register `spandrel_extra_arches.EXTRA_REGISTRY` into `spandrel.MAIN_REGISTRY`, detect faces with OpenCV Haar/YuNet detector (or full-image restore if cropped portrait), run CodeFormer (`codeformer.pth`) with `fidelity` parameter `w`, and blend cleanly back into the (optionally Real-ESRGAN upscaled) background.
  4. **`interpolate` mode (video):** Extract frames via `ffmpeg`, run Practical-RIFE PyTorch CUDA frame interpolation (`flownet.pkl`) to multiply FPS by `fps_multiplier` (`2` or `4`), and re-mux audio via `ffmpeg`. If CUDA or RIFE model fetch fails, fall back cleanly to `ffmpeg` `minterpolate` and log a warning in `SUMMARY_FOR_GEMINI.md`.
  5. **Before / After Visual Proof:** Build a crisp side-by-side `"Before | After"` comparison image with labels and resolution metadata via Pillow, saved through `reporting.save_preview_chart(..., max_bytes=1_500_000)` as `preview_chart.png` so it lands directly in Telegram!
  6. Upload newly downloaded weights atomically to Drive `cache/media_restore_weights.tar.zst`.
  7. Write `SUMMARY_FOR_GEMINI.md` with input/output dimensions, mode, backend used, scale, runtime, and output links.
- **Outputs:** Restored image(s)/video(s) (`<stem>_restored.<ext>`), `preview_chart.png` (Before/After comparison `<= 1.5 MB`), `SUMMARY_FOR_GEMINI.md`.

#### Recipe 7: `finetune_model` (`recipes/finetune_model.py`)
- **Zone:** `ai` (Zone 4) | **Default GPU:** `l4` | **Recommended:** `["l4", "a100"]`
- **Constraints:** `recipes/constraints/finetune_model.txt` (`datasets>=3.0.0,<4.0.0`, `peft>=0.13.0,<1.0.0`, `trl>=0.12.0,<1.0.0`, `accelerate>=1.0.0,<2.0.0`, `bitsandbytes>=0.44.0,<1.0.0`, `transformers>=4.46.0,<5.0.0`, `sentencepiece>=0.2.0,<1.0.0`, `matplotlib>=3.9.0,<4.0.0`). For `backend='unsloth'`, installs `unsloth` on top of Colab's pre-installed CUDA PyTorch (`system_site_packages=True`).
- **Parameters (`params_schema`):**
  - `base_model`: `string (required)` — Hugging Face model ID (e.g., `'unsloth/Qwen2.5-3B-Instruct-bnb-4bit'`, `'google/byt5-small'`, `'meta-llama/Llama-3.2-3B-Instruct'`).
  - `model_name`: `string (required)` — Sanitized target folder name inside `Drive:/Colab-Hub/models/<model_name>/` (validated against `^[a-zA-Z0-9._-]{1,64}$`).
  - `backend`: `'auto' | 'unsloth' | 'byt5' | 'peft' (default 'auto')` — `'auto'` picks `'byt5'` when `'byt5'` / `'t5'` is in `base_model.lower()`, else `'unsloth'` (falling back cleanly to standard `peft` + `bitsandbytes` QLoRA if Unsloth fails on a given architecture).
  - `epochs`: `number (default 3)` — Clamped `[1, 20]`.
  - `learning_rate`: `number (default 2e-4)`
  - `batch_size`: `number (default 2)`
  - `grad_accum_steps`: `number (default 4)`
  - `lora_r`: `number (default 16)`
  - `max_seq_len`: `number (default 2048)`
  - `eval_split`: `number (default 0.05)` — Fraction held out for validation loss when dataset has `>= 20` rows.
  - `overwrite`: `boolean (default false)` — Collision policy for `Drive:/Colab-Hub/models/<model_name>/`: when `false` and the target folder already contains files on a fresh (non-resume) run, fail fast before training to protect finished adapters; when `true`, replace/deduplicate matching filenames via `upload_dir_to_folder(..., replace_existing=True)`.
  - `needs_hf_token`: `boolean (default false)` — Set `true` for gated HF base models (passed via token broker as `HF_TOKEN`).
- **Inputs:** Training dataset in `ctx.input_dir` (`.jsonl`, `.json`, `.parquet`, or `.csv`).
  - Supported dataset schemas (auto-detected):
    1. Chat/Messages format: `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`
    2. Instruction format: `{"instruction": ..., "input": ..., "output": ...}`
    3. Seq2Seq / ByT5 format: `{"input_text": ..., "target_text": ...}` (or `{"source": ..., "target": ...}`)
    4. Plain text completion: `{"text": ...}`
- **Mid-Training Checkpointing & Drive Model Persistence (Streaming Subprocess IPC):**
  1. Requires CUDA GPU (fails fast with a clear actionable error if accidentally submitted on `cpu`/`cpu_highram`, unless `allow_cpu_smoke=true` for tiny unit/smoke tests).
  2. Validates `model_name` strictly (prevents path traversal), calls `ctx.drive_io.ensure_subfolder(ctx.drive_io.drive_folder_ids["models"], model_name)` to obtain `model_folder_id`, and enforces the `overwrite` collision policy on fresh runs (fails fast if `not overwrite` and `list_files(model_folder_id)` is non-empty).
  3. **Resume restore:** When `ctx.checkpoint.get("checkpoint_archive")` is set (e.g. `"_ckpt_latest.tar.zst"` in `job_output`), outer `run(ctx)` downloads & extracts it into `/tmp/train_work/resume_ckpt/` and passes its path to the training subprocess (`resume_from_checkpoint=...`).
  4. **Streaming IPC (`subprocess.Popen`):** Outer `run(ctx)` spawns the isolated `py_bin` training script and reads stdout line-by-line for structured JSON event markers (`@@COLAB_HUB_EVENT {...}`):
     - `{"type": "progress", "pct": ..., "message": ...}` → forwards to `ctx.report_progress(...)`.
     - `{"type": "epoch_checkpoint", "epoch": ..., "step": ..., "dir": "..."}` → outer `run(ctx)` compresses the Trainer's `checkpoint-<step>` directory into `_ckpt_latest.tar.zst` (or `.tar.gz` fallback), uploads it to **`job_output`** (deleting the previous `_ckpt_latest.*` copy in `job_output` so Drive quota stays bounded), and updates `ctx.save_checkpoint({"last_checkpoint_step": step, "last_epoch": epoch, "checkpoint_archive": archive_name})`.
     - Note: Trainer saves `save_strategy="epoch"` and `save_total_limit=1` locally so `/tmp` disk never fills up.
  5. **Final adapter upload & cleanup:** On clean training completion, outer `run(ctx)` uploads the final adapter/model weights + tokenizer + `adapter_meta.json` directly into `Drive:/Colab-Hub/models/<model_name>/` via `ctx.drive_io.upload_dir_to_folder(..., replace_existing=overwrite)`, and deletes the temporary `_ckpt_latest.*` tarball from `job_output` so only final clean artifacts remain.
  6. Generates `preview_chart.png` (`<= 1.5 MB`) plotting training loss (and eval loss when available) over steps via `reporting.save_preview_chart(...)`, plus `training_metrics.json` and `SUMMARY_FOR_GEMINI.md` in the job's output folder (linking directly to `https://drive.google.com/drive/folders/<model_folder_id>`).
- **Outputs:**
  - In `Drive:/Colab-Hub/models/<model_name>/`: adapter/model weights, tokenizer files, `adapter_meta.json`.
  - In job output folder (`Drive:/Colab-Hub/outputs/...`): `training_metrics.json`, `preview_chart.png` (loss curve `<= 1.5 MB`), `SUMMARY_FOR_GEMINI.md`.

---

## 7. Phased Rollout Plan (`2A → 2B → 2C`)

Each batch is self-contained, strictly TDD-verified, deployed, and CI-green before starting the next batch:

| Batch | Scope | Files Added / Modified | Runnable Count | Verification Gate |
|---|---|---|---|---|
| **2A** | **Foundation Enablers + Zone 2 (CPU)** (`data_crunch`, `publish_document`) | Add: `runner/reporting.py`, `recipes/data_crunch.py`, `recipes/publish_document.py`, `recipes/constraints/data_crunch.txt`, `recipes/constraints/publish_document.txt`, `tests/python/test_wave2_batch_a.py`. Edit: `src/colab/bootstrap.ts`, `runner/drive_io.py`, `src/telegram/webhook.ts`, `src/recipes/registry.ts`, `src/do/orchestrator.ts`, `src/do/state.ts`, `tests/*.ts`. | `6 → 8` | `npm run check` + `unittest` + GitHub Actions CI 4/4 green + `wrangler deploy` + **1 live CPU smoke test** on Colab Pro (`data_crunch` or `publish_document`) |
| **2B** | **Zone 3 — Arabic Computational Linguistics Lab** (`lab_morphology_semantics`, `lab_acoustic_phonetics`, `lab_arudh_stylometry`) | Add: `recipes/lab_morphology_semantics.py`, `recipes/lab_acoustic_phonetics.py`, `recipes/lab_arudh_stylometry.py`, 3 constraint files, `tests/python/test_wave2_batch_b.py`. Edit: `src/recipes/registry.ts`, `tests/crypto_registry.test.ts`. | `8 → 11` | `npm run check` + `unittest` + GitHub Actions CI 4/4 green + `wrangler deploy` |
| **2C** | **Zone 1 & 4 — Heavy GPU + Docs Sync** (`media_restore_upscale`, `finetune_model`, docs) | Add: `recipes/media_restore_upscale.py`, `recipes/finetune_model.py`, 2 constraint files, `tests/python/test_wave2_batch_c.py`. Edit: `src/recipes/registry.ts`, `tests/crypto_registry.test.ts`, `tests/review_fixes.test.ts`, `README.md`, `README.id.md`, `docs/RECIPES.md`. | `11 → 13` (100% complete) | `npm run check` + `unittest` + GitHub Actions CI 4/4 green + `wrangler deploy` |

### Compatibility Note for Existing Tests
- `tests/crypto_registry.test.ts:43` asserts the runnable count (`6` today) → updated cleanly per batch (`8 → 11 → 13`).
- `tests/review_fixes.test.ts:182` (`C6: blocks Wave 2 non-runnable data_crunch in Telegram Inbox Quick Run confirm`) → during Batch 2A/2B, switches to testing a still-locked Wave 2 recipe (e.g., `finetune_model`) while adding a new assertion that `data_crunch` IS now runnable; in Batch 2C (when all 13 are runnable), tests an unknown/disabled recipe against the `def?.runnable` gate so the guard remains continuously verified!

---

## 8. Testing & Verification Strategy

1. **TypeScript Unit & Integration Tests (Vitest — Offline):**
   - `bootstrap.ts`: verifies `runner/reporting.py` and `recipes/constraints/${safeRecipe}.txt` (optional) are downloaded for every Wave 2 recipe.
   - `telegram/webhook.ts`: verifies dynamic runnable recipe buttons in compact 2-column layout, `cpu_highram` GPU toggle button, and `inferRecipeFromFilename` for `.md`/`.tex`/`.typ` → `publish_document`.
   - `orchestrator.ts` & `state.ts`: verifies `params.needs_hf_token === true` triggers fail-fast validation when `HF_TOKEN` is missing and includes `hf_token` in token broker response when set; verifies `confirm_high_cost` still blocks unconfirmed `a100` submissions for `media_restore_upscale` and `finetune_model`.
   - `registry.ts`: verifies every Wave 2 recipe schema, zone, default GPU profile, and `runnable: true` progression.
2. **Python Unit Tests (`unittest` — Offline, Cross-Platform Linux & Windows):**
   - `test_wave2_batch_a.py`:
     - `reporting.py`: `shape_arabic_text` fallback, `save_preview_chart` enforcing `<= 1.5 MB`, `render_report_pdf` emitting valid `%PDF-1.4`, `write_summary_markdown` formatting.
     - `drive_io.py`: `ensure_subfolder` (reuse existing folder vs create new folder), `upload_dir_to_folder` to `models/<model_name>/`.
     - `data_crunch.py`: input discovery, SQL query wiring, mocked venv execution, `SUMMARY_FOR_GEMINI.md` & error on empty input.
     - `publish_document.py`: Arabic RTL `.md → .typ` template generation (Amiri font + `dir: rtl`), `.tex` XeLaTeX command construction, EPUB Pandoc wiring, error on empty input.
   - `test_wave2_batch_b.py`:
     - `lab_morphology_semantics.py`: OpenITI filename Hijri century parser (`0310Tabari` → 4H), Shamela JSONL citation preservation, root filter & mocked venv execution.
     - `lab_acoustic_phonetics.py`: Praat `.TextGrid` writer format validation (`File type = "ooTextFile"`, `Object class = "TextGrid"`), VOT/formant CSV aggregation, mocked venv + ffmpeg conversion.
     - `lab_arudh_stylometry.py`: deterministic *kitabah 'arudhiyyah* & binary `1/0` meter matching on real classical Arabic verses (Tawil / Kamil / Basit), Burrows' Delta / *huruf ma'ani* calculation on synthetic multi-author texts (pure Python/numpy testable offline!).
   - `test_wave2_batch_c.py`:
     - `media_restore_upscale.py`: image/video mode dispatch (`upscale`, `face_restore`, `interpolate`), before/after comparison composition, tile size & scale clamping, checkpointing.
     - `finetune_model.py`: `model_name` sanitization (rejecting `../` traversal), dataset format auto-detection (chat/instruction/seq2seq/plain), `ensure_subfolder("models", model_name)` upload flow, fail-fast on CPU without `allow_cpu_smoke`, loss curve + summary generation.
3. **CI & Deployment Gates:**
   - Every batch must pass `npm run check` (`tsc --noEmit` + `vitest run` + `wrangler deploy --dry-run`), `python -m unittest discover -s tests/python -v`, and GitHub Actions CI (Node 22/24 + Python 3.11/3.12).
   - Worker bundle size monitored on every `dry-run` (must stay `< 250 KiB`, well under Cloudflare's 1 MB Free Plan ceiling).
   - Batch 2A concludes with 1 live end-to-end CPU smoke test on Google Colab Pro to verify `runner/reporting.py` + dynamic constraints + live `preview_chart.png` delivery to Telegram.

---

## 9. Settled Engineering Decisions (From Fresh Builder Check)

Five implementation-critical ambiguities surfaced by the fresh Builder Check were resolved directly in this spec (each can be overridden before implementation if desired):

1. **`media_restore_upscale` backends & weights:** Dynamically install `spandrel` + `spandrel-extra-arches` inside Colab (`MAIN_REGISTRY.add(*EXTRA_REGISTRY)`) for official Real-ESRGAN (`x2plus`/`x4plus`) and CodeFormer (`codeformer.pth`, S-Lab non-commercial runtime license noted in `docs/RECIPES.md`), and use pinned **Practical-RIFE PyTorch** (`flownet.pkl` on CUDA, avoiding Vulkan ICD issues on headless Colab VMs) with automatic `ffmpeg minterpolate` fallback.
2. **`finetune_model` checkpointing & overwrite safety:** Stream epoch checkpoints over `subprocess.Popen` (`@@COLAB_HUB_EVENT`) so outer `run(ctx)` uploads `_ckpt_latest.tar.zst` to `job_output` (deleting previous temp tarballs on epoch advance & on completion), and add `overwrite: boolean (default false)` to fail fast if `Drive:/Colab-Hub/models/<model_name>/` already has files on a fresh run (or atomically deduplicate/replace when `overwrite=true`).
3. **`lab_arudh_stylometry` ByT5 convention:** `drive:<model_name>` or `models/<model_name>` resolves from `Drive:/Colab-Hub/models/<model_name>/` (interoperable with `finetune_model`); any other `<org>/<repo>` resolves from Hugging Face Hub (with `needs_hf_token`). Default prompt prefix `arudh: ` matches `finetune_model` Seq2Seq schema, and output parser handles binary `1/0`, `bahr | pattern`, or Arabic *kitabah 'arudhiyyah*.
4. **Telegram Inbox Quick Run safety:** Exclude param-required recipes (`custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub`) via `quick_runnable: false` so Quick Run exposes only file-driven recipes, and auto-switch `gpu_profile` to `default_gpu_profile` whenever the user switches recipe in `renderQuickRunConfig`.
5. **`lab_morphology_semantics` disambiguator & T4 VRAM:** Expose `disambiguator: 'bert' | 'mle' (default 'bert')` (`CAMeLBERT-CA` by default for Classical Arabic accuracy, `MLE` for fast CPU/low-VRAM runs) and run Morphology and `bge-m3` Semantics in separate subprocess stages so 100% of 16 GB T4 VRAM is reclaimed between stages.
