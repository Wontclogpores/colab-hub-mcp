# Obsidian Vault Builder (`obsidian_vault_builder`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new Colab-Hub GPU recipe (`obsidian_vault_builder`) that combines 1 to N heterogeneous book/corpus sources (OCR PDF Markdown, Shamela JSONL/Markdown, OpenITI `-ara1`/`mARkdown`, plain text) into a single, map-driven Obsidian Vault with cross-book semantic links (`BAAI/bge-m3`), topic maps, interactive JSON Canvas, Arabic RTL config, and safe `new` / `update` snapshot lifecycles.

**Architecture:** Register `obsidian_vault_builder` in the Cloudflare Worker TypeScript registry/validator and opportunistic `HF_TOKEN` allowlist, add recursive paginated folder download to `runner/drive_io.py`, and decompose the Python implementation into three focused helper modules under `runner/` (`obsidian_ingest.py`, `obsidian_semantics.py`, `obsidian_render.py`) orchestrated by `recipes/obsidian_vault_builder.py` (keeping `recipes/*.py` 1:1 with `RECIPES` for contract test parity). Every `update` run reads the source vault read-only and writes a brand-new output folder snapshot + optional `.zip` to Drive without mutating the source folder.

**Tech Stack:** TypeScript 5.8+ (Cloudflare Workers, Vitest), Python 3.11+ (`unittest`, `numpy`, `sentence-transformers` / `BAAI/bge-m3`, `scikit-learn`, `matplotlib`, `zipfile`).

**Spec:** `docs/superpowers/specs/2026-12-06-obsidian-vault-builder-design.md`

## Global Constraints

- `recipes/*.py` MUST maintain exact 1:1 parity with `RECIPES` in `src/recipes/registry.ts`; helper modules MUST live in `runner/`, never in `recipes/`.
- `RECIPE_META` (`name`, `zone`, `wave`, `default_gpu_profile`) and all `params_schema` keys (except `needs_hf_token`) MUST match 100% between `src/recipes/registry.ts` and `recipes/obsidian_vault_builder.py` (`tests/contract_recipes.test.ts`).
- `obsidian_vault_builder` MUST be added to `OPPORTUNISTIC_HF_TOKEN_RECIPES` in `src/do/orchestrator.ts` (never touching `custom_script` exclusion).
- Zero external paid LLM APIs and zero LLM-generated summaries; original source text and `[ج X / ص Y]` citations MUST be preserved verbatim.
- `mode: "update"` MUST NEVER modify or delete the source Drive folder; all output goes to a fresh Drive output folder snapshot (`ctx.output_dir`), and any file inside `03_Catatan_Saya/` or lacking `generated_by: colab-hub` frontmatter MUST be preserved verbatim.
- `SUMMARY_FOR_GEMINI.md` MUST stay `<= 64 KB` and `preview_chart.png` MUST stay `<= 1.5 MB`.

## Review Focus

- **Empty or non-existent `existing_vault_drive_id` on `mode: "update"`:** Must fail fast with a clear error before writing any output, rather than silently producing a `new` vault. *(Pinned in Task 5 & Task 6 tests.)*
- **Pre-existing personal vault without `.colab_hub/manifest.json` colliding with `00_Peta_Utama.md` or `00_Peta_Visual.canvas`:** Must copy the user's original files verbatim and write Colab-Hub maps to `00_Peta_Utama_ColabHub.md` / `00_Peta_Visual_ColabHub.canvas`. *(Pinned in Task 5 test.)*
- **Single-book corpus (only 1 book ingested):** Cross-book link builder must cleanly fall back to non-adjacent sections within the same book (skipping `idx - 1`, `idx`, `idx + 1`) instead of crashing or emitting empty links. *(Pinned in Task 4 test.)*
- **Arabic / RTL filenames containing illegal Obsidian or OS characters (`/ \ : * ? " < > | ^ # [ ]`):** Slugs and wikilinks must be sanitized identically so every `[[wikilink]]` resolves to an existing `.md` file on disk. *(Pinned in Task 3 & Task 5 tests.)*
- **Deeply nested existing vault (>2 folder levels, >50 files across Drive API pages):** `DriveIO.download_folder_recursive` must follow `nextPageToken` and arbitrary nesting depth (e.g. `01_Buku/Book_A/01_Bab.md`, `.obsidian/snippets/colab-hub-rtl.css`, `.colab_hub/embeddings.npz`) without truncating. *(Pinned in Task 2 test.)*

---

## File Structure

- **Modify:** `src/recipes/registry.ts` — Add `obsidian_vault_builder` definition (`zone: "docs"`, `wave: 2`, `default_gpu_profile: "t4"`).
- **Modify:** `src/recipes/validator.ts` — Validate `obsidian_vault_builder` parameters (`mode`, `vault_name`, `existing_vault_drive_id`, `additional_drive_inputs`, `split_strategy`, `max_section_chars`, `top_k_links`, `min_similarity`, `export_zip`, `rtl`).
- **Modify:** `src/do/orchestrator.ts` — Add `"obsidian_vault_builder"` to `OPPORTUNISTIC_HF_TOKEN_RECIPES`.
- **Create:** `recipes/constraints/obsidian_vault_builder.txt` — Pinned Python dependencies (`sentence-transformers`, `scikit-learn`, `numpy`, `matplotlib`, `PyYAML`).
- **Modify:** `runner/drive_io.py` — Add `download_folder_recursive(folder_ref, dest_dir, max_files=5000)` with full `nextPageToken` pagination and arbitrary folder depth.
- **Create:** `runner/obsidian_ingest.py` — Multi-source ingestion (`corpus.jsonl`, OCR/Markdown, OpenITI, `.txt`), slug sanitization, and `headings`/`pages`/`auto` splitting into `BookDocument` & `SectionRecord`.
- **Create:** `runner/obsidian_semantics.py` — `BAAI/bge-m3` embedding with incremental SHA-256 `.npz` cache, cross-book cosine similarity linking, and theme clustering + multilingual label extraction.
- **Create:** `runner/obsidian_render.py` — Vault filesystem writer (`00_Peta_Utama.md`, `00_Peta_Visual.canvas` JSON Canvas v1.0, `01_Buku/`, `02_Peta_Tema/`, `03_Catatan_Saya/`, `.obsidian/`, `.colab_hub/`), safe `update` snapshot merger, and `.zip` packager.
- **Create:** `recipes/obsidian_vault_builder.py` — Recipe entrypoint (`RECIPE_META`, `run(ctx)`), multi-input download, checkpointing, `preview_chart.png`, and `SUMMARY_FOR_GEMINI.md`.
- **Create:** `tests/python/test_obsidian_vault_builder.py` — Comprehensive offline Python `unittest` suite covering Tasks 2–6.
- **Modify:** `tests/validator_pipeline.test.ts` & `tests/orchestrator_mcp.test.ts` — TypeScript tests for `obsidian_vault_builder` validation and HF allowlist.

---

### Task 1: TypeScript Registry, Validator, HF Allowlist & Recipe Stub

**Files:**
- Modify: `src/recipes/registry.ts`
- Modify: `src/recipes/validator.ts`
- Modify: `src/do/orchestrator.ts:128-137`
- Create: `recipes/constraints/obsidian_vault_builder.txt`
- Create: `recipes/obsidian_vault_builder.py` (minimal parity stub so `contract_recipes.test.ts` passes immediately)
- Test: `tests/validator_pipeline.test.ts`, `tests/orchestrator_mcp.test.ts`, `tests/contract_recipes.test.ts`

**Interfaces:**
- Produces: Registered recipe `"obsidian_vault_builder"` in `RECIPES` with `params_schema` keys: `vault_name`, `mode`, `existing_vault_drive_id`, `additional_drive_inputs`, `split_strategy`, `max_section_chars`, `num_themes`, `top_k_links`, `min_similarity`, `embedding_model`, `export_zip`, `rtl`, `needs_hf_token`.

- [ ] **Step 1: Write failing TypeScript tests for validator & HF allowlist**

In `tests/validator_pipeline.test.ts`, add tests:
```ts
it("validates obsidian_vault_builder new and update modes", () => {
  const missingName = validateAndNormalizeSubmission(
    { name: "Build Vault", recipe: "obsidian_vault_builder", recipe_params: { mode: "new" } },
    { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
  );
  expect(missingName.ok).toBe(false);

  const missingExisting = validateAndNormalizeSubmission(
    { name: "Update Vault", recipe: "obsidian_vault_builder", recipe_params: { mode: "update" } },
    { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
  );
  expect(missingExisting.ok).toBe(false);

  const validNew = validateAndNormalizeSubmission(
    {
      name: "Build Vault",
      recipe: "obsidian_vault_builder",
      drive_input: "outputs/ocr_run",
      recipe_params: {
        vault_name: "Kitab_Fiqh",
        mode: "new",
        additional_drive_inputs: ["outputs/shamela_run"],
        top_k_links: 5,
        min_similarity: 0.55,
      },
    },
    { defaultMaxRuntimeMinutes: 90, hasHfToken: false }
  );
  expect(validNew.ok).toBe(true);
});
```
In `tests/orchestrator_mcp.test.ts`, assert `shouldInjectHfTokenForJob({ recipe: "obsidian_vault_builder", needs_hf_token: 0 }) === true`.

- [ ] **Step 2: Run Vitest to verify tests fail**

Run: `npx vitest run tests/validator_pipeline.test.ts tests/orchestrator_mcp.test.ts`
Expected: FAIL because `obsidian_vault_builder` is not registered yet.

- [ ] **Step 3: Register recipe, add validation rules, update HF allowlist, create constraints & parity stub**

1. In `src/recipes/registry.ts`, add `obsidian_vault_builder` under Zone 2 (`docs`), `wave: 2`, `runnable: true`, `default_gpu_profile: "t4"`, `recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4"]`, with all 13 `params_schema` keys from Spec Section 5.2 and `outputs: ["<vault_name>/", "optional <vault_name>.zip", "preview_chart.png", "SUMMARY_FOR_GEMINI.md"]`.
2. In `src/recipes/validator.ts`, add a `if (recipeName === "obsidian_vault_builder")` block validating:
   - `mode` in `["new", "update"]` (default `"new"`).
   - `mode === "new"` requires non-empty string `vault_name`.
   - `mode === "update"` requires non-empty string `existing_vault_drive_id`.
   - `additional_drive_inputs` (if provided) must be an array of non-empty strings (max 20).
   - `split_strategy` (if provided) in `["headings", "pages", "auto"]`.
   - `max_section_chars` (if provided) finite number `500..50000`.
   - `top_k_links` (if provided) integer `1..15`.
   - `min_similarity` (if provided) finite number `0.0..1.0`.
   - `export_zip` and `rtl` (if provided) boolean.
3. In `src/do/orchestrator.ts`, add `"obsidian_vault_builder"` to `OPPORTUNISTIC_HF_TOKEN_RECIPES`.
4. Create `recipes/constraints/obsidian_vault_builder.txt` pinning `sentence-transformers>=3.0,<4.0`, `scikit-learn>=1.5,<2.0`, `numpy>=1.26,<3.0`, `matplotlib>=3.9,<4.0`, `PyYAML>=6.0,<7.0`.
5. Create `recipes/obsidian_vault_builder.py` with `RECIPE_META` matching `registry.ts` and a minimal `run(ctx)` stub reading all 12 non-orchestrator `ctx.params.get(...)` keys so `tests/contract_recipes.test.ts` passes cleanly.

- [ ] **Step 4: Run Vitest contract and unit tests**

Run: `npx vitest run tests/validator_pipeline.test.ts tests/orchestrator_mcp.test.ts tests/contract_recipes.test.ts`
Expected: PASS (all tests green).

- [ ] **Step 5: Commit**

```bash
git add src/recipes/registry.ts src/recipes/validator.ts src/do/orchestrator.ts recipes/constraints/obsidian_vault_builder.txt recipes/obsidian_vault_builder.py tests/validator_pipeline.test.ts tests/orchestrator_mcp.test.ts
git commit -m "feat: register obsidian_vault_builder recipe, validator, and HF allowlist"
```

---

### Task 2: Recursive Paginated Drive Folder Download (`runner/drive_io.py`)

**Files:**
- Modify: `runner/drive_io.py`
- Create: `tests/python/test_obsidian_vault_builder.py`

**Interfaces:**
- Produces: `DriveIO.download_folder_recursive(self, folder_ref: str, dest_dir: Path, max_files: int = 5000) -> List[Path]`
  - Accepts Drive folder ID, `drive.google.com` URL, or relative path (`outputs/...`, `inbox/...`, `corpora/...`).
  - Recursively downloads arbitrary nesting depth (e.g. `01_Buku/Book_A/01_Bab.md`, `.obsidian/snippets/colab-hub-rtl.css`, `.colab_hub/embeddings.npz`), following `nextPageToken` pagination.
  - Raises `FileNotFoundError` if `folder_ref` does not exist or is trashed; raises `ValueError` if target is not a folder.

- [ ] **Step 1: Write failing Python unit test for deep recursive paginated download**

Create `tests/python/test_obsidian_vault_builder.py` with `TestDriveRecursiveDownload`:
```python
def test_download_folder_recursive_handles_3_levels_and_pagination(self):
    # Mock DriveIO._drive_request returning 2 pages at root + 3-level nested folders:
    # root -> 01_Buku -> Book_A -> 01_Bab.md AND root -> .obsidian -> snippets -> rtl.css
    # Assert both files exist at exact relative paths under dest_dir and total count matches.
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestDriveRecursiveDownload -v`
Expected: FAIL with `AttributeError: 'DriveIO' object has no attribute 'download_folder_recursive'`.

- [ ] **Step 3: Implement `download_folder_recursive` in `runner/drive_io.py`**

Add a private `_list_all_children(self, folder_id: str) -> List[Dict[str, Any]]` helper that loops on `nextPageToken` (`pageSize=100`, `fields="nextPageToken,files(id,name,mimeType,size)"`), resolve `folder_ref` using the same relative-path / Drive-ID / URL logic as `resolve_and_download_input` (extracting ID from `drive.google.com/drive/folders/<id>` if a URL is passed), verify `mimeType == "application/vnd.google-apps.folder"`, and BFS/DFS download all non-Google-native files preserving folder hierarchy up to `max_files`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestDriveRecursiveDownload -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add runner/drive_io.py tests/python/test_obsidian_vault_builder.py
git commit -m "feat(drive_io): add paginated recursive folder download for vault updates"
```

---

### Task 3: Multi-Source Corpus Ingestion & Section Splitting (`runner/obsidian_ingest.py`)

**Files:**
- Create: `runner/obsidian_ingest.py`
- Modify: `tests/python/test_obsidian_vault_builder.py`

**Interfaces:**
- Produces:
  - `@dataclass class SectionRecord`: `section_uid: str`, `book_slug: str`, `book_title: str`, `author: str`, `source_type: str`, `section_index: int`, `section_title: str`, `citations: List[str]`, `text: str`, `content_sha256: str`.
  - `@dataclass class BookDocument`: `book_slug: str`, `book_title: str`, `author: str`, `source_type: str`, `sections: List[SectionRecord]`.
  - `sanitize_obsidian_slug(raw: str, fallback: str = "item", max_len: int = 80) -> str`
  - `ingest_sources(source_dirs: List[Path], split_strategy: str = "auto", max_section_chars: int = 8000) -> List[BookDocument]`

- [ ] **Step 1: Write failing tests for ingestion, Arabic slug sanitization, and splitting**

In `tests/python/test_obsidian_vault_builder.py`, add `TestObsidianIngest`:
- `test_sanitize_obsidian_slug_strips_illegal_chars_and_preserves_arabic`: asserts `"كتاب: الفقه [ج1/ص2]?"` removes `: [ ] / ?` while keeping Arabic letters intact.
- `test_ingest_mixed_sources_shamela_ocr_openiti_txt`: creates temp dirs with a Shamela `corpus.jsonl` (2 books with `[ج 1 / ص 5]`), an OCR `kitab_ocr.md` (with `##` headings + an ignored `SUMMARY_FOR_GEMINI.md`), an OpenITI `0310Tabari.Tarikh-ara1` (with `#META#` + `### |`), and a `notes.txt` exceeding `max_section_chars`. Asserts 5 `BookDocument` objects are returned, `SUMMARY_FOR_GEMINI.md` is excluded, `[ج 1 / ص 5]` is preserved verbatim, and long `.txt` is split on paragraph boundaries `<= max_section_chars`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianIngest -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'obsidian_ingest'`.

- [ ] **Step 3: Implement `runner/obsidian_ingest.py`**

Implement `sanitize_obsidian_slug`, `BookDocument`, `SectionRecord`, and `ingest_sources`:
- Skip `SUMMARY_FOR_GEMINI.md`, `_checkpoint.json`, `index_manifest.json`, and hidden dotfiles.
- Parse `corpus.jsonl` grouped by `book_id` (aggregating pages into sections according to `split_strategy` and `max_section_chars`, preserving `[ج X / ص Y]` citations).
- Parse `.md` files (extracting optional YAML frontmatter `title`/`author`, splitting on `#`/`##` headings or `--- Page N ---` markers in `headings`/`pages`/`auto`, falling back to paragraph-boundary chunking at `max_section_chars`).
- Parse OpenITI (`*-ara1`, `.mARkdown`, `.completed`) headers (`#META#`) and `### |` milestones.
- Parse `.txt` files by paragraph boundaries up to `max_section_chars`.
- Deduplicate colliding `book_slug` values deterministically (`_2`, `_3`) and compute `content_sha256` per section.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianIngest -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add runner/obsidian_ingest.py tests/python/test_obsidian_vault_builder.py
git commit -m "feat(obsidian): add multi-source corpus ingestion and section splitter"
```

---

### Task 4: GPU Semantic Embeddings, Incremental Cache, Cross-Book Links & Clustering (`runner/obsidian_semantics.py`)

**Files:**
- Create: `runner/obsidian_semantics.py`
- Modify: `tests/python/test_obsidian_vault_builder.py`

**Interfaces:**
- Consumes: `SectionRecord` from `runner/obsidian_ingest.py`.
- Produces:
  - `@dataclass class RelatedLink`: `target_uid: str`, `target_book_slug: str`, `target_note_stem: str`, `target_title: str`, `similarity: float`.
  - `@dataclass class ThemeCluster`: `theme_id: int`, `label: str`, `slug: str`, `member_uids: List[str]`.
  - `compute_or_load_embeddings(sections: List[SectionRecord], model_name: str = "BAAI/bge-m3", cache_npz_path: Optional[Path] = None, embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None) -> np.ndarray` (L2-normalized `float32` matrix of shape `(N, D)`).
  - `build_cross_book_links(sections: List[SectionRecord], embeddings: np.ndarray, note_stems: Dict[str, str], top_k: int = 5, min_similarity: float = 0.55) -> Dict[str, List[RelatedLink]]`
  - `cluster_sections_into_themes(sections: List[SectionRecord], embeddings: np.ndarray, num_themes: Union[int, str] = "auto") -> List[ThemeCluster]`

- [ ] **Step 1: Write failing tests for incremental cache, cross-book links, 1-book fallback, and clustering**

In `tests/python/test_obsidian_vault_builder.py`, add `TestObsidianSemantics`:
- `test_compute_or_load_embeddings_reuses_cached_sha256`: passes a spy `embed_fn`, writes cache `.npz`, calls again with 2 unchanged + 1 new section, asserts `embed_fn` is called only for the 1 new section.
- `test_build_cross_book_links_prefers_other_books_and_respects_threshold`: 2 books with known orthogonal/similar unit vectors; asserts links only cross books, sorted descending by cosine similarity, filtered by `min_similarity`, capped at `top_k`.
- `test_build_cross_book_links_single_book_falls_back_to_non_adjacent`: 1 book with 5 sections; asserts section 0 links to similar section 3 while skipping adjacent section 1 and itself.
- `test_cluster_sections_into_themes_produces_clean_labels_for_arabic_and_latin`: asserts `num_themes="auto"` produces deterministic clusters covering every section with non-empty sanitized labels.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianSemantics -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'obsidian_semantics'`.

- [ ] **Step 3: Implement `runner/obsidian_semantics.py`**

- `compute_or_load_embeddings`: loads `{sha256 -> vector}` from `cache_npz_path` if present, embeds only missing texts via `embed_fn` (or lazy-loaded `SentenceTransformer(model_name, device="cuda" if cuda else "cpu")`), L2-normalizes rows, saves updated `.npz` if `cache_npz_path` is provided.
- `build_cross_book_links`: computes `embeddings @ embeddings.T`, masks same-book entries when `len(distinct_books) > 1` (or masks `abs(i - j) <= 1` when single book), filters `>= min_similarity`, takes `top_k`.
- `cluster_sections_into_themes`: when `num_themes == "auto"`, picks `k = max(1, min(12, round(sqrt(N / 2))))` capped at `N`; runs `KMeans(n_clusters=k, n_init=10, random_state=42)` (or single cluster if `N < 2`); derives each cluster's label from highest-centrality section heading or top TF-IDF terms across Arabic/Latin tokens using `sanitize_obsidian_slug`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianSemantics -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add runner/obsidian_semantics.py tests/python/test_obsidian_vault_builder.py
git commit -m "feat(obsidian): add semantic embeddings cache, cross-book links, and theme clustering"
```

---

### Task 5: Vault Renderer, JSON Canvas v1.0, `.obsidian/` RTL Config & Safe `update` Merger (`runner/obsidian_render.py`)

**Files:**
- Create: `runner/obsidian_render.py`
- Modify: `tests/python/test_obsidian_vault_builder.py`

**Interfaces:**
- Consumes: `BookDocument`, `SectionRecord`, `sanitize_obsidian_slug` (`runner/obsidian_ingest.py`); `RelatedLink`, `ThemeCluster` (`runner/obsidian_semantics.py`).
- Produces:
  - `load_existing_vault_for_update(existing_vault_dir: Path) -> Tuple[List[BookDocument], Optional[Path], bool]`
    - Returns `(existing_colab_books, existing_embeddings_npz_or_none, has_colab_manifest)`.
    - Raises `ValueError` if `existing_vault_dir` is empty or missing.
  - `render_vault(vault_dir: Path, vault_name: str, books: List[BookDocument], themes: List[ThemeCluster], related_links: Dict[str, List[RelatedLink]], note_stems: Dict[str, str], rtl: bool = True, existing_vault_dir: Optional[Path] = None, export_zip_path: Optional[Path] = None) -> Dict[str, Any]`
    - Returns stats dict (`book_count`, `section_count`, `theme_count`, `link_count`, `zip_path`, `home_map_name`, `canvas_name`).

- [ ] **Step 1: Write failing tests for vault rendering, Canvas validity, wikilink resolution, and safe `update` adoption**

In `tests/python/test_obsidian_vault_builder.py`, add `TestObsidianRender`:
- `test_render_new_vault_structure_canvas_and_valid_wikilinks`: renders 2 books + 2 themes; asserts `00_Peta_Utama.md`, `00_Peta_Visual.canvas` (valid JSON with `nodes` and `edges`), `01_Buku/<book>/_Peta_<book>.md`, chapter notes with `generated_by: colab-hub`, `02_Peta_Tema/`, `03_Catatan_Saya/`, `.obsidian/graph.json`, `.obsidian/snippets/colab-hub-rtl.css`, `.colab_hub/manifest.json`, and `<vault>.zip` exist; verifies every `[[wikilink]]` resolves to an existing `.md` stem inside `vault_dir`.
- `test_update_mode_preserves_user_notes_and_avoids_personal_vault_collision`: seeds an `existing_vault_dir` *without* `.colab_hub/manifest.json` containing a user's personal `00_Peta_Utama.md`, `00_Peta_Visual.canvas`, `03_Catatan_Saya/ide.md`, and custom `.obsidian/app.json`; runs `render_vault(..., existing_vault_dir=...)` into a *fresh* `vault_dir`. Asserts all personal files are copied verbatim, Colab-Hub writes `00_Peta_Utama_ColabHub.md` and `00_Peta_Visual_ColabHub.canvas`, and the source `existing_vault_dir` is completely unchanged.
- `test_load_existing_vault_fails_fast_on_empty_dir`: asserts `ValueError` is raised on an empty folder.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianRender -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'obsidian_render'`.

- [ ] **Step 3: Implement `runner/obsidian_render.py`**

- `load_existing_vault_for_update`: fails fast if folder missing/empty; parses existing `generated_by: colab-hub` notes under `01_Buku/` back into `BookDocument`s (stripping the generated `## Bagian Terkait di Buku Lain` footer so it regenerates cleanly) and locates `.colab_hub/embeddings.npz` if present.
- `render_vault`:
  - If `existing_vault_dir` is provided, copies all user-owned files (`03_Catatan_Saya/`, any file lacking `generated_by: colab-hub`, and existing `.obsidian/` configs) into `vault_dir` first without modifying `existing_vault_dir`.
  - Resolves `00_Peta_Utama.md` / `00_Peta_Visual.canvas` collision by switching to `00_Peta_Utama_ColabHub.md` / `00_Peta_Visual_ColabHub.canvas` when an unowned file already occupies the default name.
  - Writes chapter notes with YAML frontmatter (`generated_by: colab-hub`, `book`, `author`, `section_index`, `source_hash`, `tags`), verbatim text, and `## Bagian Terkait di Buku Lain` wikilinks.
  - Writes per-book `_Peta_<book_slug>.md`, `02_Peta_Tema/Tema_XX_<slug>.md`, `00_Peta_Utama.md`, and JSON Canvas v1.0 (`00_Peta_Visual.canvas` placing Books in column 1, Themes in column 2, and top representative section links capped at 60 nodes for readability).
  - Writes `.obsidian/graph.json` (color groups per book & theme) and `.obsidian/snippets/colab-hub-rtl.css` + `appearance.json` when `rtl=True` (without overwriting existing user `.obsidian/` files).
  - Writes `.colab_hub/manifest.json` and creates `export_zip_path` when requested.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianRender -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add runner/obsidian_render.py tests/python/test_obsidian_vault_builder.py
git commit -m "feat(obsidian): add vault renderer, JSON Canvas v1.0, RTL config, and safe update merger"
```

---

### Task 6: Recipe Entrypoint (`recipes/obsidian_vault_builder.py`), Preview Chart & Full Suite Verification

**Files:**
- Modify: `recipes/obsidian_vault_builder.py`
- Modify: `tests/python/test_obsidian_vault_builder.py`

**Interfaces:**
- Consumes: `DriveIO.download_folder_recursive` (Task 2), `ingest_sources` (Task 3), `compute_or_load_embeddings` / `build_cross_book_links` / `cluster_sections_into_themes` (Task 4), `load_existing_vault_for_update` / `render_vault` (Task 5).
- Produces: Complete `run(ctx)` entrypoint producing `<vault_name>/`, optional `<vault_name>.zip`, `preview_chart.png` (`<= 1.5 MB`), `SUMMARY_FOR_GEMINI.md` (`<= 64 KB`), and `_checkpoint.json`.

- [ ] **Step 1: Write failing end-to-end tests for `obsidian_vault_builder.run(ctx)`**

In `tests/python/test_obsidian_vault_builder.py`, add `TestObsidianVaultBuilderRecipe`:
- `test_run_new_vault_end_to_end_with_multiple_inputs`: mocks `ctx.drive_io.resolve_and_download_input` for `additional_drive_inputs`, patches `obsidian_semantics.compute_or_load_embeddings` with deterministic vectors, runs `obsidian_vault_builder.run(ctx)`, and asserts `<vault_name>/00_Peta_Utama.md`, `<vault_name>.zip`, `preview_chart.png` (`<= 1.5 MB`), and `SUMMARY_FOR_GEMINI.md` (`<= 64 KB`) are created in `ctx.output_dir`.
- `test_run_update_mode_downloads_existing_vault_and_merges`: mocks `ctx.drive_io.download_folder_recursive`, runs `mode="update"`, asserts combined old + new books appear in the fresh output folder and `ctx.save_checkpoint` is called.
- `test_run_update_mode_fails_fast_on_empty_existing_vault`: asserts `ValueError` / `RuntimeError` is raised cleanly.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests.python.test_obsidian_vault_builder.TestObsidianVaultBuilderRecipe -v`
Expected: FAIL because `recipes/obsidian_vault_builder.py` is still a stub.

- [ ] **Step 3: Implement `recipes/obsidian_vault_builder.py`**

Wire all stages cleanly in `run(ctx)`:
1. Read all 12 params via `ctx.params.get(...)` (maintaining 100% parity with `src/recipes/registry.ts`).
2. Download `additional_drive_inputs` via `ctx.drive_io.resolve_and_download_input()` into `/tmp/obsidian_extra_<i>` alongside `ctx.input_dir`.
3. If `mode == "update"`, download `existing_vault_drive_id` via `ctx.drive_io.download_folder_recursive()` into `/tmp/obsidian_existing_vault` and load via `load_existing_vault_for_update()`.
4. Call `ingest_sources(...)`, merge with existing Colab-Hub books (new ingest overrides same slug, distinct slugs combine), assign unique deterministic `note_stems`.
5. Compute/load embeddings (syncing `BAAI/bge-m3` via `ctx.drive_io.sync_cache_bundle` if available, using incremental `.colab_hub/embeddings.npz` cache), build cross-book links, and cluster themes.
6. Render vault into `ctx.output_dir / safe_vault_name` (+ optional `ctx.output_dir / f"{safe_vault_name}.zip"`), persist updated `.colab_hub/embeddings.npz`.
7. Generate `preview_chart.png` (horizontal bar chart of sections per theme + book count summary, saved `<= 1.5 MB`) and `SUMMARY_FOR_GEMINI.md` (corpus stats, book list, top themes, output paths, `<= 64 KB`), and save checkpoint.

- [ ] **Step 4: Run full TypeScript + Python test suites**

Run:
1. `npx vitest run`
2. `python -m unittest discover -s tests/python -v`
Expected: ALL TypeScript and Python tests PASS (including `tests/contract_recipes.test.ts` 1:1 parity).

- [ ] **Step 5: Commit**

```bash
git add recipes/obsidian_vault_builder.py tests/python/test_obsidian_vault_builder.py
git commit -m "feat(recipes): implement obsidian_vault_builder end-to-end with tests"
```
