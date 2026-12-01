# Colab-Hub Wave 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, test, deploy, and activate all 7 remaining Wave 2 recipes across Zones 1–4 (`data_crunch`, `publish_document`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, `lab_arudh_stylometry`, `media_restore_upscale`, `finetune_model`) with minimal Worker/runner enablers so Colab-Hub reaches 13/13 live recipes.

**Architecture:** Approach A — minimal Worker/runner enablers first (`bootstrap.ts`, `webhook.ts`, `registry.ts`, `orchestrator.ts`, `state.ts`, `runner/reporting.py`, `runner/drive_io.py`), deferring `OrchestratorCore` modularization to keep Wave 1's production alarm engine untouched, followed by 3 CI-verified batches (`2A → 2B → 2C`). Every Wave 2 recipe uses `uv_env.ensure_recipe_venv(...)` with pinned constraints and executes heavy ML/NLP/plotting work inside isolated `py_bin` subprocesses while keeping orchestration, checkpointing, and Drive I/O in the stdlib outer runner.

**Tech Stack:** TypeScript (Cloudflare Workers, Vitest, `node:sqlite`), Python 3.11/3.12 (`unittest`, `uv`, DuckDB, Polars, Typst/XeLaTeX/Pandoc, CAMeL Tools, `bge-m3`/FAISS, Parselmouth/Librosa/Wav2Vec2, `scikit-learn`/ByT5, `spandrel`/`spandrel-extra-arches`/Practical-RIFE, Unsloth/PEFT/TRL).

**Spec:** `docs/superpowers/specs/2026-12-01-colab-hub-wave2-design.md`

---

## Global Constraints

- Cloudflare Workers Free Plan ceilings: bundle `< 1 MB` (target `< 250 KiB`), active CPU `< 10 ms/req`, `< 50` subrequests/req, `$0/month`.
- Repository stays MIT (`LICENSE`): never bundle third-party GPL/non-commercial binaries or weights in git; dynamically install inside Colab VMs at runtime via `uv pip install` / `apt-get` / GitHub/HF downloads.
- Runner output caps: `SUMMARY_FOR_GEMINI.md <= 65_536` bytes; `preview_chart.png <= 1_500_000` bytes (enforced via `runner/reporting.py`).
- Cross-platform offline CI: all Vitest (`npm run check`) and Python `unittest` (`python -m unittest discover -s tests/python -v`) tests must pass on both Windows (dev) and Linux (`ubuntu-latest`, Node 22/24, Python 3.11/3.12) with zero GPU, TeX, or network access.
- Security invariants preserved: `job_config.json` unlinking, `confirm_high_cost` on `a100` / `>180m`, `custom_script` env isolation, constant-time webhook/admin auth, strict `model_name` validation against path traversal.

## Review Focus

Five high-risk failure modes implied by the spec that must be pinned by dedicated unit tests:

1. **Oversized `preview_chart.png` (> 1.5 MB):** `colab_runner.py:256` silently omits charts > `1_500_000` B from Telegram `sendPhoto`. `runner/reporting.py:save_preview_chart` must iteratively downscale/re-save until `<= max_bytes` (pinned in Task 2).
2. **Duplicate Drive filenames & accidental adapter overwrite in `models/<model_name>/`:** Google Drive permits multiple files with identical names in one folder. `finetune_model` must fail fast on non-empty target folders when `overwrite=false`, and `DriveIO.upload_dir_to_folder(..., replace_existing=True)` must delete older copies after upload (pinned in Tasks 2 & 11).
3. **Path traversal or malformed `model_name` / `drive:` references:** Malicious or typoed `model_name` like `../inbox` or `a/b` must be rejected by regex `^[a-zA-Z0-9._-]{1,64}$`, and `lab_arudh_stylometry`'s `arudh_model` must unambiguously distinguish `drive:<name>` / `models/<name>` from Hugging Face `<org>/<repo>` (pinned in Tasks 8 & 11).
4. **Arabic RTL & non-ASCII filenames/SQL identifiers:** Tabular filenames with Arabic characters, spaces, or punctuation in `data_crunch` must sanitize cleanly to valid DuckDB table identifiers (with `data` alias always available), and `publish_document` must escape Typst/LaTeX special characters in titles/metadata without breaking compilation (pinned in Tasks 3 & 4).
5. **Telegram Quick Run recipe switch wasting GPU or booting param-required recipes:** Switching recipe in `renderQuickRunConfig` must auto-update `gpu_profile` to the new recipe's `default_gpu_profile`, and param-required recipes (`custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub`) must be excluded from Quick Run buttons (pinned in Task 1).

---

## Batch 2A — Foundation Enablers & Zone 2 (CPU)

### Task 1: Worker Enablers (`bootstrap.ts`, `registry.ts`, `webhook.ts`, `orchestrator.ts`, `state.ts`)

**Files:**
- Modify: `src/colab/bootstrap.ts:86-96`
- Modify: `src/recipes/registry.ts:3-15,17-264,299-322`
- Modify: `src/telegram/webhook.ts:58-61,262-363,580-635`
- Modify: `src/do/orchestrator.ts:505-516`
- Modify: `src/do/state.ts:113-124`
- Test: `tests/colab_bootstrap.test.ts`, `tests/telegram.test.ts`, `tests/crypto_registry.test.ts`, `tests/orchestrator_mcp.test.ts`

**Interfaces:**
- Consumes: `RECIPES`, `getRecipe`, `GpuProfile` from `src/recipes/registry.ts` and `src/types.ts`.
- Produces:
  - `RecipeDefinition.quick_runnable?: boolean` (defaults to `true`; `false` on `custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub`).
  - `buildBootstrapPython(...)` downloading `runner/reporting.py` and optional `recipes/constraints/${safeRecipe}.txt`.
  - `params.needs_hf_token === true` honored in both `handleSubmitColabJob` (`orchestrator.ts`) and `enqueueSubmission` (`state.ts`).
  - `getQuickRunRecipes()` in `src/telegram/webhook.ts` returning runnable file-driven recipes in 2-column rows, GPU picker including `cpu_highram`, and `set_recipe` auto-updating `gpu_profile` to `getRecipe(newRecipe).default_gpu_profile`.

- [ ] **Step 1: Write failing TypeScript tests for all 5 Worker enablers**
  - In `tests/colab_bootstrap.test.ts`: assert `buildBootstrapPython` for `recipe: "data_crunch"` downloads `'runner/reporting.py'` (non-optional) and `'recipes/constraints/data_crunch.txt'` (`optional=True`) while preserving `common.txt`/`ocr.txt`/`audio.txt`.
  - In `tests/crypto_registry.test.ts`: assert `inferRecipeFromFilename("paper.md", "text/markdown")` and `inferRecipeFromFilename("thesis.tex", "application/x-tex")` return `{ recipe: "publish_document", gpu_profile: "cpu" }`, and assert `quick_runnable === false` for `custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub`.
  - In `tests/telegram.test.ts`: add test verifying `renderQuickRunConfig` renders `CPU-HR` (`cpu_highram`), excludes `download_to_drive` / `bootstrap_hub` / `custom_script`, lays out recipes in max-2-column rows, and tapping `set_recipe` to `"shamela_bulk_export"` from `"ocr_pdf_to_drive" @ "t4"` auto-switches `gpu_profile` to `"cpu"`.
  - In `tests/orchestrator_mcp.test.ts`: add test verifying `submit_colab_job` with `recipe_params: { needs_hf_token: true }` on `custom_script` fails fast when `HF_TOKEN` is missing in `env`, and sets `needs_hf_token = 1` in SQLite when `HF_TOKEN` is present.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `npx vitest run tests/colab_bootstrap.test.ts tests/crypto_registry.test.ts tests/telegram.test.ts tests/orchestrator_mcp.test.ts`
  - Expected: FAIL on all 4 new assertions.

- [ ] **Step 3: Implement minimal Worker enablers**
  - `src/colab/bootstrap.ts`: add `_dl('runner/reporting.py', '/tmp/colab_hub/runner/reporting.py')` and `_dl('recipes/constraints/${safeRecipe}.txt', '/tmp/colab_hub/recipes/constraints/${safeRecipe}.txt', optional=True)`.
  - `src/recipes/registry.ts`: add `quick_runnable?: boolean` to `RecipeDefinition`, mark `custom_script`, `download_to_drive`, `finetune_model`, `bootstrap_hub` with `quick_runnable: false`, add `.md`/`.markdown`/`.tex`/`.typ`/`.docx` → `{ recipe: "publish_document", gpu_profile: "cpu" }` in `inferRecipeFromFilename()`.
  - `src/telegram/webhook.ts`: replace `WAVE1_RECIPES` with `getQuickRunRecipes()`; render GPU picker as 2 rows (`["cpu", "cpu_highram"]` labeled `CPU`/`CPU-HR`, and `["t4", "l4", "a100"]`); render runnable recipes in 2-column rows; in `quick_run_config` callback handler when `set_recipe` is present, set `nextGpu = getRecipe(nextRecipe)?.default_gpu_profile ?? nextGpu`; generalize Wave 2 notice wording in `renderQuickRunPreview`.
  - `src/do/orchestrator.ts` & `src/do/state.ts`: honor `params.needs_hf_token === true` alongside `s.needs_hf_token === true`.

- [ ] **Step 4: Run full TypeScript check & verify green**
  - Run: `npm run check`
  - Expected: `tsc --noEmit` 0 errors, all Vitest tests pass, `wrangler deploy --dry-run` succeeds (`< 200 KiB`).

- [ ] **Step 5: Commit**
  - `git add src/colab/bootstrap.ts src/recipes/registry.ts src/telegram/webhook.ts src/do/orchestrator.ts src/do/state.ts tests/colab_bootstrap.test.ts tests/crypto_registry.test.ts tests/telegram.test.ts tests/orchestrator_mcp.test.ts`
  - `git commit -m "feat(worker): add Wave 2 bootstrap, Quick Run, and HF token enablers"`

---

### Task 2: Python Shared Reporting (`runner/reporting.py`) & `DriveIO` Enhancements (`runner/drive_io.py`)

**Files:**
- Create: `runner/reporting.py`
- Modify: `runner/drive_io.py:160-215,301-348,465-482`
- Create: `tests/python/test_wave2_batch_a.py`

**Interfaces:**
- Consumes: `DriveIO` HTTP/resumable upload primitives in `runner/drive_io.py`.
- Produces:
  - `runner/reporting.py`:
    - `shape_arabic_text(text: str) -> str`
    - `save_preview_chart(fig_or_img: Any, output_dir: Path, filename: str = "preview_chart.png", max_bytes: int = 1_500_000) -> Path`
    - `render_report_pdf(output_dir: Path, title: str, sections: List[Tuple[str, str]], image_paths: Optional[List[Path]] = None, filename: str = "report.pdf", rtl: bool = False) -> Path`
    - `write_summary_markdown(output_dir: Path, title: str, metadata: Dict[str, Any], highlights: List[str], notes: Optional[List[str]] = None) -> Path`
  - `runner/drive_io.py`:
    - `DriveIO.ensure_subfolder(self, parent_id: str, name: str) -> str`
    - `DriveIO.upload_dir_to_folder(self, local_dir: Path, parent_id: str, exclude_names: Optional[set[str]] = None, replace_existing: bool = False) -> List[Dict[str, Any]]`
    - `DriveIO.resolve_and_download_input(...)` supporting 1 level of nested subfolders (capped at 200 files).

- [ ] **Step 1: Write failing Python unit tests in `tests/python/test_wave2_batch_a.py`**
  - `test_shape_arabic_text_fallback_safe`: verifies Arabic string returns cleanly without crashing whether or not `arabic_reshaper`/`python-bidi` are installed.
  - `test_save_preview_chart_enforces_size_cap`: writes an intentionally oversized raw PNG/Pillow image (or stubbed figure writer producing > cap bytes) with `max_bytes=50_000` and asserts resulting `preview_chart.png` exists and `stat().st_size <= 50_000` (pins Review Focus #1).
  - `test_render_report_pdf_emits_valid_pdf_header`: calls `render_report_pdf(...)` and asserts `report.pdf` starts with `b"%PDF-1.4"` and ends with `b"%%EOF"`.
  - `test_write_summary_markdown_formats_sections`: verifies `SUMMARY_FOR_GEMINI.md` includes title, metadata bullets, key findings, output artifacts, and notes.
  - `test_drive_io_ensure_subfolder_reuses_or_creates`: mocks Drive HTTP server (`http.server`) and verifies `ensure_subfolder` returns existing folder ID on hit and POSTs folder creation on miss.
  - `test_drive_io_upload_dir_to_folder_replace_existing_deduplicates`: uploads `adapter.safetensors` twice with `replace_existing=True` and verifies the previous Drive file ID is deleted (pins Review Focus #2).
  - `test_drive_io_resolve_input_downloads_one_level_subfolders`: verifies folder input containing `AuthorA/doc1.txt` downloads to `input_dir / "AuthorA" / "doc1.txt"`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_a.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'reporting'` / `AttributeError: ensure_subfolder`).

- [ ] **Step 3: Implement `runner/reporting.py` and extend `runner/drive_io.py`**
  - `runner/reporting.py`: implement the 4 functions with pure-stdlib PDF-1.4 fallback when Matplotlib is absent, Pillow/Matplotlib progressive downscale/DPI reduction loop for `save_preview_chart`, and safe optional `arabic_reshaper` + `python-bidi` import.
  - `runner/drive_io.py`: implement `ensure_subfolder`, `upload_dir_to_folder(replace_existing=...)`, refactor `upload_output_dir` to delegate to `upload_dir_to_folder`, and add 1-level subfolder traversal (cap 200 files) in `resolve_and_download_input`.

- [ ] **Step 4: Run full Python test suite**
  - Run: `python -m unittest discover -s tests/python -v`
  - Expected: All existing 12 + new 7 tests PASS.

- [ ] **Step 5: Commit**
  - `git add runner/reporting.py runner/drive_io.py tests/python/test_wave2_batch_a.py`
  - `git commit -m "feat(runner): add shared reporting module and DriveIO subfolder/dedup upload"`

---

### Task 3: Recipe `data_crunch` (Zone 2 — DuckDB / Polars / Matplotlib)

**Files:**
- Create: `recipes/data_crunch.py`
- Create: `recipes/constraints/data_crunch.txt`
- Modify: `src/recipes/registry.ts:122-136` (expand `params_schema`, flip `runnable: true`)
- Modify: `tests/python/test_wave2_batch_a.py`
- Modify: `tests/crypto_registry.test.ts` & `tests/review_fixes.test.ts:182`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `reporting.*`.
- Produces: `recipes/data_crunch.py` (`RECIPE_META`, `sanitize_table_name(stem: str) -> str`, `discover_tabular_files(input_dir: Path) -> List[Path]`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests for `data_crunch`**
  - In `tests/python/test_wave2_batch_a.py`:
    - `test_data_crunch_sanitize_table_name_handles_arabic_and_punctuation`: verifies `"مبيعات 2026-Q1.csv"` and `"123-report"` produce valid SQL identifiers `^[a-z_][a-z0-9_]*$` (pins Review Focus #4).
    - `test_data_crunch_raises_on_empty_input`: verifies `FileNotFoundError` when `ctx.input_dir` has no tabular files.
    - `test_data_crunch_run_orchestrates_venv_and_writes_summary`: mocks `ensure_recipe_venv` and `subprocess.run` (writing fake `profile.json`, `output.parquet`, `preview_chart.png`, `report.pdf`), verifies worker config JSON passes `sql_query`, `charts`, `export_csv`, `tables` (including primary `data` alias), and writes `SUMMARY_FOR_GEMINI.md`.
  - In `tests/crypto_registry.test.ts` & `tests/review_fixes.test.ts`:
    - Update `review_fixes.test.ts` `C6` to assert `finetune_model` (still Wave 2 locked) is blocked in Quick Run confirm AND add assertion that `data_crunch` is now runnable (`runnable: true`).

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_a.py -v` and `npx vitest run tests/crypto_registry.test.ts tests/review_fixes.test.ts`
  - Expected: FAIL (`ModuleNotFoundError: data_crunch` / `runnable` mismatch).

- [ ] **Step 3: Implement `recipes/data_crunch.py`, `recipes/constraints/data_crunch.txt`, and activate in `registry.ts`**
  - `recipes/constraints/data_crunch.txt`: pin `duckdb>=1.1.0,<2.0.0`, `polars>=1.12.0,<2.0.0`, `pyarrow>=17.0.0,<20.0.0`, `matplotlib>=3.9.0,<4.0.0`, `openpyxl>=3.1.0,<4.0.0`, `arabic-reshaper>=3.0.0,<4.0.0`, `python-bidi>=0.6.0,<1.0.0`.
  - `recipes/data_crunch.py`: implement `sanitize_table_name`, `discover_tabular_files`, embedded worker script executed via `py_bin` (DuckDB views for `.csv`/`.tsv`/`.parquet`/`.json`/`.jsonl`, Polars for `.xlsx`, primary `data` alias, optional `sql_query`, `output.parquet`, optional `output.csv` capped at 500k rows, `profile.json`, `preview_chart.png` via `reporting.save_preview_chart`, `report.pdf` via `reporting.render_report_pdf`), and outer `run(ctx)` writing `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: update `data_crunch` `params_schema` (`sql_query`, `charts`, `chart_x`, `chart_y`, `export_csv`) and set `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/data_crunch.py recipes/constraints/data_crunch.txt src/recipes/registry.ts tests/python/test_wave2_batch_a.py tests/crypto_registry.test.ts tests/review_fixes.test.ts`
  - `git commit -m "feat(wave2): implement and activate data_crunch recipe"`

---

### Task 4: Recipe `publish_document` (Zone 2 — Typst / XeLaTeX / Pandoc Arabic RTL)

**Files:**
- Create: `recipes/publish_document.py`
- Create: `recipes/constraints/publish_document.txt`
- Modify: `src/recipes/registry.ts:106-120` (expand `params_schema`, flip `runnable: true`)
- Modify: `tests/python/test_wave2_batch_a.py`, `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: `DriveIO` cache sync (`fonts_arabic`, `typst_bin`), `reporting.write_summary_markdown`.
- Produces: `recipes/publish_document.py` (`RECIPE_META`, `markdown_to_typst(md_text: str, title: str, author: str, font: str, rtl: bool, paper_size: str) -> str`, `escape_typst(text: str) -> str`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests for `publish_document`**
  - In `tests/python/test_wave2_batch_a.py`:
    - `test_publish_document_markdown_to_typst_sets_arabic_rtl_and_escapes_title`: verifies `markdown_to_typst` outputs `#set text(font: "Amiri", dir: rtl, lang: "ar")` when `rtl=True`, sets `#set page(paper: "a4")`, and escapes `#`, `$`, `@`, `<`, `>` in titles/authors (pins Review Focus #4).
    - `test_publish_document_raises_on_empty_input`: asserts `FileNotFoundError` on empty `ctx.input_dir`.
    - `test_publish_document_typst_and_epub_invocations`: mocks tool discovery & `subprocess.run` on a `.md` input with `engine="typst"`, `export_epub=True`, verifies `document.typ` is generated, `typst compile` targets `report.pdf`, `pandoc` targets `book.epub`, and `SUMMARY_FOR_GEMINI.md` is written.
    - `test_publish_document_xelatex_passes_two_runs_for_tex`: mocks `.tex` input with `engine="xelatex"`, verifies `xelatex -interaction=nonstopmode` runs twice.
  - In `tests/crypto_registry.test.ts`: update runnable count assertion to `8` (6 Wave 1 + `data_crunch` + `publish_document`).

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_a.py -v` and `npx vitest run tests/crypto_registry.test.ts`
  - Expected: FAIL.

- [ ] **Step 3: Implement `recipes/publish_document.py`, `recipes/constraints/publish_document.txt`, and activate in `registry.ts`**
  - `recipes/constraints/publish_document.txt`: `pyyaml>=6.0,<7.0`, `markdown>=3.7,<4.0`.
  - `recipes/publish_document.py`: implement `escape_typst`, `markdown_to_typst` (headings, bold/italic, blockquotes, lists, fenced code blocks, RTL/LTR `#set text`), Typst static binary installer + Drive cache (`typst_bin`), Arabic font installer (`fonts-hosny-amiri`, `fonts-sil-scheherazade` + Drive cache `fonts_arabic` + custom `.ttf`/`.otf` in `ctx.input_dir`), `xelatex` polyglossia/Amiri pipeline, and `pandoc` PDF/EPUB export.
  - `src/recipes/registry.ts`: expand `publish_document` `params_schema` (`engine`, `font`, `rtl`, `title`, `author`, `export_epub`, `paper_size`) and flip `runnable: true`.

- [ ] **Step 4: Run full TS + Python test suites**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/publish_document.py recipes/constraints/publish_document.txt src/recipes/registry.ts tests/python/test_wave2_batch_a.py tests/crypto_registry.test.ts`
  - `git commit -m "feat(wave2): implement and activate publish_document recipe"`

---

### Task 5: Batch 2A Verification Gate (CI + Deploy + Live CPU Smoke Test)

- [ ] **Step 1: Verify full local suite**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: 0 errors, all tests pass, bundle `< 200 KiB`.
- [ ] **Step 2: Push to `origin/main` & verify GitHub Actions CI 4/4 green**
  - Run: `git push origin main` and check `gh run list --limit 1` until all 4 jobs (Node 22/24, Python 3.11/3.12) pass with 0 warnings.
- [ ] **Step 3: Deploy Cloudflare Worker**
  - Run: `npx wrangler deploy`
  - Expected: Worker deployed cleanly.
- [ ] **Step 4: Run 1 live CPU smoke test on Google Colab Pro (`publish_document` or `data_crunch`)**
  - Trigger a tiny synthetic CPU job via the live Worker MCP endpoint (or `custom_script`/Drive sample) to verify `runner/reporting.py`, dynamic `recipes/constraints/<recipe>.txt` download, and Telegram `preview_chart.png` / `SUMMARY_FOR_GEMINI.md` end-to-end.

---

## Batch 2B — Zone 3: Arabic & Turats Computational Linguistics Lab

### Task 6: Recipe `lab_morphology_semantics` (Meja A — CAMeL Tools, CAMeLBERT-CA, `bge-m3` + FAISS)

**Files:**
- Create: `recipes/lab_morphology_semantics.py`
- Create: `recipes/constraints/lab_morphology_semantics.txt`
- Modify: `src/recipes/registry.ts:165-179` (expand `params_schema`, add `requires_hf_token_when`, flip `runnable: true`)
- Create: `tests/python/test_wave2_batch_b.py`
- Modify: `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `DriveIO.sync_cache_bundle`/`upload_cache_bundle_atomic`, `reporting.*`.
- Produces: `recipes/lab_morphology_semantics.py` (`RECIPE_META`, `extract_hijri_century(record: Dict[str, Any], filename: str) -> Optional[int]`, `load_corpus_passages(input_dir: Path, max_passages: int) -> List[Dict[str, Any]]`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests in `tests/python/test_wave2_batch_b.py`**
  - `test_extract_hijri_century_from_openiti_and_jsonl`: verifies `"0310Tabari.Tarikh.mARkdown"` → `4`, `{"death_ah": 505}` → `6`, `{"century_h": 8}` → `8`, undated → `None`.
  - `test_load_corpus_passages_preserves_shamela_citations`: parses a `.jsonl` with `vol`, `page`, `text` and verifies citation `"[ج 2 / ص 145]"` is preserved.
  - `test_lab_morphology_semantics_runs_two_isolated_subprocesses_for_vram_safety`: mocks `ensure_recipe_venv` and `subprocess.run` with `mode="full"`, `disambiguator="bert"`, asserts morphology and semantics run as **separate** `subprocess.run` calls, checkpoint `stage="morphology_done"` is saved between them, and `SUMMARY_FOR_GEMINI.md` is generated.
  - `test_lab_morphology_semantics_mle_mode_uses_mle_cache_key`: verifies `disambiguator="mle"` syncs `camel_data_mle` cache key.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_b.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `recipes/lab_morphology_semantics.py`, constraints, and activate in `registry.ts`**
  - `recipes/constraints/lab_morphology_semantics.txt`: pin `camel-tools`, `sentence-transformers`, `faiss-cpu`, `polars`, `pyarrow`, `matplotlib`, `scikit-learn`, `arabic-reshaper`, `python-bidi`.
  - `recipes/lab_morphology_semantics.py`: implement corpus loader (`.jsonl`/`.parquet`/`.txt`/`.md`/`.mARkdown`), Hijri century extractor, Drive cache sync (`camel_data_{disambiguator}`, `lab_meja_a_hf`), Stage 1 subprocess (`BERTUnfactoredDisambiguator.pretrained('ca')` vs `MLEDisambiguator.pretrained('calima-msa-r13')`), checkpoint save, Stage 2 subprocess (`bge-m3` FP16 + FAISS `IndexFlatIP` + per-century centroid drift), optional Stanza UD stage (`enable_stanza=true`), `results.parquet`, `preview_chart.png`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: update `params_schema` (`target_root`, `century_range`, `mode`, `disambiguator`, `enable_stanza`, `embedding_model`, `max_passages`, `needs_hf_token`), set `requires_hf_token_when`, flip `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/lab_morphology_semantics.py recipes/constraints/lab_morphology_semantics.txt src/recipes/registry.ts tests/python/test_wave2_batch_b.py tests/crypto_registry.test.ts`
  - `git commit -m "feat(wave2): implement and activate lab_morphology_semantics (Meja A)"`

---

### Task 7: Recipe `lab_acoustic_phonetics` (Meja B — Parselmouth, Librosa, Wav2Vec2-XLSR-Arabic)

**Files:**
- Create: `recipes/lab_acoustic_phonetics.py`
- Create: `recipes/constraints/lab_acoustic_phonetics.txt`
- Modify: `src/recipes/registry.ts:181-195` (expand `params_schema`, add `requires_hf_token_when`, flip `runnable: true`)
- Modify: `tests/python/test_wave2_batch_b.py`, `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `DriveIO.sync_cache_bundle`, `reporting.*`.
- Produces: `recipes/lab_acoustic_phonetics.py` (`RECIPE_META`, `format_textgrid(duration_sec: float, interval_tiers: Dict[str, List[Tuple[float, float, str]]], point_tiers: Optional[Dict[str, List[Tuple[float, str]]]] = None) -> str`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests in `tests/python/test_wave2_batch_b.py`**
  - `test_format_textgrid_emits_valid_praat_ootextfile`: verifies header `File type = "ooTextFile"`, `Object class = "TextGrid"`, non-overlapping sorted intervals covering `[0, duration_sec]`, and `TextTier` points for VOT bursts.
  - `test_lab_acoustic_phonetics_raises_on_no_audio`: verifies `FileNotFoundError` when `ctx.input_dir` has no audio/video files.
  - `test_lab_acoustic_phonetics_converts_mp3_and_checkpoints`: mocks `ffmpeg`, `ensure_recipe_venv`, and worker subprocess; verifies `.mp3` conversion to 16 kHz mono WAV, per-file checkpointing (`completed_files`), `measurements.csv`, `*.TextGrid`, `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_b.py -v`
  - Expected: FAIL.

- [ ] **Step 3: Implement `recipes/lab_acoustic_phonetics.py`, constraints, and activate in `registry.ts`**
  - `recipes/constraints/lab_acoustic_phonetics.txt`: pin `praat-parselmouth`, `librosa`, `soundfile`, `scipy`, `numpy`, `matplotlib`, `transformers`, `arabic-reshaper`, `python-bidi`.
  - `recipes/lab_acoustic_phonetics.py`: implement `format_textgrid`, `ffmpeg` 16 kHz mono WAV normalization, worker script extracting F0/F1/F2/F3/intensity/vowel-madd durations/VOT + optional 30s-chunked `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` alignment, 3-panel acoustic `preview_chart.png` (waveform, spectrogram+formants, inverted F1-F2 vowel chart), `measurements.csv`, `*.TextGrid`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: update `params_schema` (`measure_vot`, `export_textgrid`, `align_arabic`, `f0_min`, `f0_max`, `max_formant_hz`, `needs_hf_token`), set `requires_hf_token_when`, flip `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/lab_acoustic_phonetics.py recipes/constraints/lab_acoustic_phonetics.txt src/recipes/registry.ts tests/python/test_wave2_batch_b.py tests/crypto_registry.test.ts`
  - `git commit -m "feat(wave2): implement and activate lab_acoustic_phonetics (Meja B)"`

---

### Task 8: Recipe `lab_arudh_stylometry` (Meja C — Classical 'Arudh Engine + Optional ByT5 + Burrows' Delta)

**Files:**
- Create: `recipes/lab_arudh_stylometry.py`
- Create: `recipes/constraints/lab_arudh_stylometry.txt`
- Modify: `src/recipes/registry.ts:197-210` (expand `params_schema`, add `requires_hf_token_when`, flip `runnable: true`)
- Modify: `tests/python/test_wave2_batch_b.py`, `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `DriveIO.resolve_and_download_input`, `reporting.*`.
- Produces: `recipes/lab_arudh_stylometry.py` (`RECIPE_META`, `resolve_arudh_model_ref(ref: str) -> Tuple[str, str]`, `parse_byt5_arudh_output(raw: str) -> Dict[str, Any]`, `scan_arabic_verse(line: str) -> Dict[str, Any]`, `compute_burrows_delta(docs: Dict[str, str], function_words: List[str], n_mfw: int = 100) -> Dict[str, Any]`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests in `tests/python/test_wave2_batch_b.py`**
  - `test_resolve_arudh_model_ref_disambiguates_drive_and_hf`: verifies `"drive:arudh-byt5"` → `("drive", "arudh-byt5")`, `"models/arudh-byt5"` → `("drive", "arudh-byt5")`, `"org/byt5-arudh"` → `("hf", "org/byt5-arudh")`, and rejects `"drive:../escape"` with `ValueError` (pins Review Focus #3).
  - `test_parse_byt5_arudh_output_handles_all_three_schemas`: verifies parsing of binary `"101101010110"`, structured `"bahr: الطويل | pattern: 1011010"`, and raw Arabic *kitabah 'arudhiyyah*.
  - `test_scan_arabic_verse_detects_hemistichs_and_meter`: scans a classic diacritized Tawil verse (`"قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"`) and asserts non-empty `kitabah_arudhiyyah`, binary `pattern`, `bahr`, `rawi`, and `0.0 <= confidence <= 1.0`.
  - `test_compute_burrows_delta_ranks_same_author_closest`: runs pure-Python Burrows' Delta on 3 synthetic Arabic texts (`AuthorA__1`, `AuthorA__2`, `AuthorB__1`) with distinct *huruf ma'ani* frequencies and asserts `AuthorA__1` is closer to `AuthorA__2` than to `AuthorB__1`.
  - `test_lab_arudh_stylometry_runs_offline_deterministic_path`: runs `run(ctx)` with `task="arudh"`, `poem_lines=[...]` (no `arudh_model`) and asserts `analysis.json`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md` are produced cleanly.
  - Update `tests/crypto_registry.test.ts` runnable count to `11`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_b.py -v` and `npx vitest run tests/crypto_registry.test.ts`
  - Expected: FAIL.

- [ ] **Step 3: Implement `recipes/lab_arudh_stylometry.py`, constraints, and activate in `registry.ts`**
  - `recipes/constraints/lab_arudh_stylometry.txt`: pin `scikit-learn`, `scipy`, `numpy`, `transformers`, `sentencepiece`, `matplotlib`, `arabic-reshaper`, `python-bidi`.
  - `recipes/lab_arudh_stylometry.py`: implement deterministic Khalil-bin-Ahmad *kitabah 'arudhiyyah* + 16-*bahr* matcher, `resolve_arudh_model_ref`, `parse_byt5_arudh_output`, optional ByT5 neural scansion subprocess (from `Drive:/Colab-Hub/models/<name>/` or HF Hub), curated 80-word classical Arabic *huruf ma'ani* list, pure-Python + `scikit-learn` Burrows' Delta & 2D PCA stylometry, `preview_chart.png`, `analysis.json`, `report.pdf`, `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: update `params_schema` (`task`, `arudh_model`, `arudh_prompt_prefix`, `needs_hf_token`, `poem_lines`, `function_words`, `n_mfw`, `target_doc`), set `requires_hf_token_when`, flip `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/lab_arudh_stylometry.py recipes/constraints/lab_arudh_stylometry.txt src/recipes/registry.ts tests/python/test_wave2_batch_b.py tests/crypto_registry.test.ts`
  - `git commit -m "feat(wave2): implement and activate lab_arudh_stylometry (Meja C)"`

---

### Task 9: Batch 2B Verification Gate (CI + Deploy)

- [ ] **Step 1: Verify full local suite**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
- [ ] **Step 2: Push to `origin/main` & verify GitHub Actions CI 4/4 green**
  - Run: `git push origin main` and verify `gh run list --limit 1`.
- [ ] **Step 3: Deploy Cloudflare Worker**
  - Run: `npx wrangler deploy`

---

## Batch 2C — Zone 1 & 4: Heavy GPU Restoration, Fine-Tuning & Final Docs Sync

### Task 10: Recipe `media_restore_upscale` (Zone 1 — Real-ESRGAN, CodeFormer, Practical-RIFE)

**Files:**
- Create: `recipes/media_restore_upscale.py`
- Create: `recipes/constraints/media_restore_upscale.txt`
- Modify: `src/recipes/registry.ts:65-79` (expand `params_schema`, flip `runnable: true`)
- Create: `tests/python/test_wave2_batch_c.py`
- Modify: `tests/crypto_registry.test.ts`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `DriveIO.sync_cache_bundle`/`upload_cache_bundle_atomic`, `reporting.save_preview_chart`, `reporting.write_summary_markdown`.
- Produces: `recipes/media_restore_upscale.py` (`RECIPE_META`, `WEIGHT_URLS`, `normalize_restore_params(params: Dict[str, Any]) -> Dict[str, Any]`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests in `tests/python/test_wave2_batch_c.py`**
  - `test_normalize_restore_params_clamps_scale_fidelity_and_tile`: verifies invalid `mode` raises `ValueError`, `scale` clamps to `{2, 4}`, `fidelity` clamps `[0.0, 1.0]`, `tile_size` clamps `[128, 2048]`, `fps_multiplier` clamps `{2, 4}`.
  - `test_media_restore_upscale_raises_on_empty_input`: asserts `FileNotFoundError` when `ctx.input_dir` has no image/video files.
  - `test_media_restore_upscale_dispatches_and_checkpoints_images`: mocks `ensure_recipe_venv` and worker subprocess on two `.png` inputs, asserts `media_restore_weights` Drive cache sync, `completed_files` checkpointing, `preview_chart.png` verification, and `SUMMARY_FOR_GEMINI.md` recording mode/backend/scale.
  - `test_media_restore_interpolate_rejects_image_only_input`: asserts clear `ValueError` if `mode="interpolate"` receives only static images with no videos.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_c.py -v`
  - Expected: FAIL.

- [ ] **Step 3: Implement `recipes/media_restore_upscale.py`, constraints, and activate in `registry.ts`**
  - `recipes/constraints/media_restore_upscale.txt`: pin `pillow`, `opencv-python-headless`, `numpy`, `spandrel`, `spandrel-extra-arches`, `huggingface-hub`.
  - `recipes/media_restore_upscale.py`: implement pinned `WEIGHT_URLS` (`RealESRGAN_x2plus.pth`, `RealESRGAN_x4plus.pth`, `codeformer.pth`, Practical-RIFE `flownet.pkl`), tiled `spandrel` Real-ESRGAN upscaling, `spandrel_extra_arches` CodeFormer face restoration, Practical-RIFE CUDA interpolation with `ffmpeg minterpolate` graceful fallback, side-by-side Before/After `preview_chart.png` (`<= 1.5 MB`), atomic `media_restore_weights` Drive cache sync, and `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: expand `params_schema` (`mode`, `scale`, `fidelity`, `fps_multiplier`, `tile_size`) and flip `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/media_restore_upscale.py recipes/constraints/media_restore_upscale.txt src/recipes/registry.ts tests/python/test_wave2_batch_c.py tests/crypto_registry.test.ts`
  - `git commit -m "feat(wave2): implement and activate media_restore_upscale recipe"`

---

### Task 11: Recipe `finetune_model` (Zone 4 — Unsloth QLoRA / PEFT / ByT5 + Streaming Checkpoint IPC)

**Files:**
- Create: `recipes/finetune_model.py`
- Create: `recipes/constraints/finetune_model.txt`
- Modify: `src/recipes/registry.ts:248-263` (expand `params_schema`, add `requires_hf_token_when`, flip `runnable: true`)
- Modify: `tests/python/test_wave2_batch_c.py`, `tests/crypto_registry.test.ts`, `tests/review_fixes.test.ts`

**Interfaces:**
- Consumes: `uv_env.ensure_recipe_venv`, `DriveIO.ensure_subfolder`, `DriveIO.upload_dir_to_folder(replace_existing=...)`, `reporting.save_preview_chart`, `reporting.write_summary_markdown`.
- Produces: `recipes/finetune_model.py` (`RECIPE_META`, `validate_model_name(name: str) -> str`, `detect_dataset_schema(sample: Dict[str, Any]) -> str`, `resolve_backend(base_model: str, requested: str) -> str`, `run(ctx: Any) -> None`).

- [ ] **Step 1: Write failing tests in `tests/python/test_wave2_batch_c.py` and TS tests**
  - `test_validate_model_name_rejects_traversal`: accepts `"arudh-byt5-v1.0"`, rejects `"../inbox"`, `"a/b"`, `""`, and 65-char names (pins Review Focus #3).
  - `test_detect_dataset_schema_all_four_formats`: verifies `"messages"`, `"instruction"`, `"seq2seq"` (`input_text`/`target_text` & `source`/`target`), and `"plain"` (`text`).
  - `test_resolve_backend_auto_detects_byt5`: verifies `"google/byt5-small"` → `"byt5"`, `"unsloth/Qwen2.5-3B-Instruct"` → `"unsloth"`.
  - `test_finetune_model_fails_fast_on_non_empty_folder_when_overwrite_false`: mocks `DriveIO.list_files` returning an existing file in `models/<model_name>/` and asserts `FileExistsError` before launching training (pins Review Focus #2).
  - `test_finetune_model_fails_fast_without_cuda_unless_smoke`: verifies `RuntimeError` when CUDA check fails and `allow_cpu_smoke` is false.
  - `test_finetune_model_streams_epoch_checkpoint_and_cleans_up_on_completion`: mocks `subprocess.Popen` emitting `@@COLAB_HUB_EVENT` lines (`progress`, `epoch_checkpoint`), asserts `_ckpt_latest.*` tarball is uploaded to `job_output`, `save_checkpoint` records `checkpoint_archive`, final adapter is uploaded to `models/<model_name>/`, temp checkpoint tarball is deleted from `job_output` on completion, and `SUMMARY_FOR_GEMINI.md` links the Drive models folder.
  - In `tests/crypto_registry.test.ts`: assert all **13/13** recipes are `runnable: true`.
  - In `tests/review_fixes.test.ts`: update `C6` to test that a disabled/unknown recipe (`"nonexistent_recipe"`) is still blocked by Telegram Quick Run confirm while `data_crunch` and `finetune_model` registry entries are verified cleanly.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `python -m unittest tests/python/test_wave2_batch_c.py -v` and `npx vitest run tests/crypto_registry.test.ts tests/review_fixes.test.ts`
  - Expected: FAIL.

- [ ] **Step 3: Implement `recipes/finetune_model.py`, constraints, and activate in `registry.ts`**
  - `recipes/constraints/finetune_model.txt`: pin `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `transformers`, `sentencepiece`, `matplotlib`.
  - `recipes/finetune_model.py`: implement `validate_model_name`, `detect_dataset_schema`, `resolve_backend`, CUDA preflight check (bypassable with `allow_cpu_smoke=True`), `ensure_subfolder(models, model_name)` + `overwrite` collision check, resume restore of `_ckpt_latest.*` from `job_output`, `subprocess.Popen` streaming `@@COLAB_HUB_EVENT` IPC loop (epoch checkpoint tarball upload/rotation + progress forwarding), final adapter upload to `models/<model_name>/` (`replace_existing=overwrite`), temp checkpoint cleanup, loss curve `preview_chart.png`, `training_metrics.json`, and `SUMMARY_FOR_GEMINI.md`.
  - `src/recipes/registry.ts`: expand `params_schema` (`base_model`, `model_name`, `backend`, `epochs`, `learning_rate`, `batch_size`, `grad_accum_steps`, `lora_r`, `max_seq_len`, `eval_split`, `overwrite`, `needs_hf_token`), set `requires_hf_token_when`, flip `runnable: true`.

- [ ] **Step 4: Run all TS + Python tests**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: All PASS.

- [ ] **Step 5: Commit**
  - `git add recipes/finetune_model.py recipes/constraints/finetune_model.txt src/recipes/registry.ts tests/python/test_wave2_batch_c.py tests/crypto_registry.test.ts tests/review_fixes.test.ts`
  - `git commit -m "feat(wave2): implement and activate finetune_model recipe"`

---

### Task 12: Final Documentation Sync & Batch 2C Verification Gate

**Files:**
- Modify: `README.md`
- Modify: `README.id.md`
- Modify: `docs/RECIPES.md`

- [ ] **Step 1: Update `README.md`, `README.id.md`, and `docs/RECIPES.md`**
  - Update Wave 1 / Wave 2 tables so all **13/13 recipes across 4 zones** are accurately marked as Live & Runnable (preserving honest distinction of which recipes have live smoke-test proof vs offline CI unit coverage).
  - Document exact new Wave 2 parameters, `Drive:/Colab-Hub/models/<model_name>/` interoperability (`finetune_model` → `lab_arudh_stylometry`), and third-party runtime license notes (CodeFormer S-Lab non-commercial runtime license, `spandrel-extra-arches`, Unsloth/CAMeL Tools) in `docs/RECIPES.md` section 5.
  - Sync final verified Vitest + Python `unittest` test counts in `README.md` and `README.id.md`.

- [ ] **Step 2: Run full local verification**
  - Run: `npm run check` and `python -m unittest discover -s tests/python -v`
  - Expected: 0 TS errors, all Vitest & Python tests pass, Worker bundle `< 250 KiB`.

- [ ] **Step 3: Commit, push, deploy Worker, and confirm GitHub Actions CI 4/4 green**
  - `git add README.md README.id.md docs/RECIPES.md`
  - `git commit -m "docs: sync Wave 2 completion (13/13 recipes) and runtime license notes"`
  - `git push origin main`
  - `npx wrangler deploy`
  - Verify `gh run list --limit 1` shows 4/4 CI jobs green (Node 22, Node 24, Python 3.11, Python 3.12).
