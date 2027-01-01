# Changelog

All notable changes to **Colab-Hub MCP** (`Wontclogpores/colab-hub-mcp`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [1.14.0] — 2027-01-01 (Single-Choice Model Stack Migration: Qwen3, Nuqta OCR, ACE-Step 1.5 & Cache Integrity)

### Changed (Single-Choice Model Upgrades — Retired Legacy Weights Removed)
- **Slot 1 — vLLM Structured-JSON Backbone (Meja F, K, I):**
  - Replaced `Qwen/Qwen2.5-14B-Instruct-AWQ` / `Qwen/Qwen2.5-32B-Instruct-AWQ` / `Qwen/Qwen2.5-7B-Instruct-AWQ` with **`Qwen/Qwen3-14B-AWQ`** (`l4`), **`Qwen/Qwen3-32B-AWQ`** (`a100`), and **`Qwen/Qwen3-8B-AWQ`** (`t4` fallback) across `runner/workers/vllm_batch_worker.py`, `recipes/lab_balaghah_rhetoric.py`, `recipes/lab_vllm_linguistic_miner.py`, `recipes/lab_tahqiq_stemma.py`, and `src/recipes/registry.ts`.
  - Pinned `vllm>=0.8.5,<0.12.0` in `recipes/constraints/vllm.txt`.
  - Enforced `enable_thinking=False` in tokenizer chat-template rendering (`try/except TypeError` fallback) and deterministic `<think>...</think>` stripping (`strip_qwen3_think_blocks()`) whenever `json_schema` is active, preserving 100% of V3.1–V3.3C and BAL-001..010 calibration prompts and post-processors.
- **Slot 2 — Embedding & Reranker Stack (5 Recipes):**
  - Replaced `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` with **`Qwen/Qwen3-Embedding-4B`** and **`Qwen/Qwen3-Reranker-4B`** across `runner/obsidian_semantics.py`, `recipes/obsidian_vault_builder.py`, `recipes/query_semantic_index.py`, `recipes/lab_morphology_semantics.py`, `recipes/lab_text_alignment.py`, `recipes/lab_comparative_semitic.py`, `src/recipes/registry.ts`, and `src/do/compute_prefs.ts`.
  - Implemented 3 mandatory anti-error / anti-OOM guards:
    1. Sequential VRAM lifecycle: explicit embedding model unload + `gc.collect()` + `torch.cuda.empty_cache()` before loading `Qwen3-Reranker-4B`, with `default_gpu_profile: "l4"` on the 4B-embedding/reranker recipes.
    2. Precision & MRL contract: `torch.bfloat16` (no `model.half()`), `padding_side="left"`, `prompt_name="query"` on query encoding, MRL `truncate_dim=1024`, official CausalLM `yes`/`no` log-softmax reranking for `Qwen3-Reranker-4B`, and `embedding_model` + `embedding_dim` metadata in `embeddings.npz` to trigger automatic re-embedding when encountering legacy `bge-m3` vaults.
    3. Dependency constraints: pinned `transformers>=4.51.0,<5.0.0` and `sentence-transformers>=3.2.0,<5.0.0` across all 5 constraints files (including new `recipes/constraints/query_semantic_index.txt` and `recipes/constraints/lab_text_alignment.txt`).
- **Slot 3 — Multimodal Vision VLM (`video_multimodal_intel`):**
  - Replaced `Qwen2.5-VL-7B` with **`Qwen/Qwen3-VL-8B-Instruct`** (`Qwen3VLForConditionalGeneration` + `AutoProcessor`, Drive bundle `vision_qwen3_vl_8b`) in `runner/workers/video_vision_worker.py`, `recipes/video_multimodal_intel.py`, and `recipes/constraints/video_multimodal_intel.txt` (`transformers>=4.57.0,<5.0.0`, preserving `surya-ocr>=0.14.0,<0.18.0`).
- **Slot 4 — HyperFrames BGM (`hyperframes_render`):**
  - Replaced `musicgen_small` (`facebook/musicgen-small`) with **`ACE-Music/Ace-Step1.5`** (`bgm_model: "ace_step"`, Drive bundle `audio_ace_step15`) via new isolated worker `runner/workers/ace_step_bgm_worker.py` and `recipes/constraints/hyperframes_ace_step.txt`.
- **Slot 5 — Default Arabic Book OCR (`ocr_pdf_to_drive`):**
  - Made **`nuqta`** (`SalahALHaismawi/Nuqta-Arabic-OCR-4B`, `default_gpu_profile: "l4"`, Drive bundle `ocr_nuqta`) the default GPU engine via new isolated worker `runner/workers/nuqta_ocr_worker.py` and `recipes/constraints/ocr_nuqta.txt`, while preserving `waraqa` (CPU ONNX auto-routing) and `kraken` (manuscripts).
- **Slot 6 — Turats Specialists, Self-Healing Cache & Bootstrap Cleanup:**
  - Preserved all classical Arabic specialists (`CAMeLBERT-CA`, `CAMeLBERT-mix-NER`, `Stanza PADT`, `Wav2Vec2-XLSR-Arabic`, `CohereLabs/cohere-transcribe-2.0`, `Pyannote`).
  - Added shared `build_isolated_hf_env()`, `HF_MODEL_MIN_BYTES`, and `measure_hf_payload_bytes()` in `runner/drive_io.py` so `camelbert-ca` and all Hugging Face cache bundles isolate `HF_HUB_CACHE`/`HUGGINGFACE_HUB_CACHE`, strip inherited `TRANSFORMERS_CACHE`, self-heal corrupt/empty Drive archives on sync, and skip empty cache uploads.
  - Updated `WARM_CACHE_SPECS` in `recipes/bootstrap_hub.py` (removing retired `whisper`, `qwen25_vl_4bit`, `qwen25_omni_7b`, `musicgen_small`, `bge_m3` bundles and adding `nuqta`, `qwen3_vl_8b`, `ace_step`, `qwen3_embedding_4b`, `qwen3_reranker_4b`, `camelbert_ca`) and synced new workers/constraints into `src/colab/bootstrap.ts`.
- **Tests:** Added `tests/python/test_single_choice_model_migration.py` and updated TS/Python regression suites (`npm test`: 159/159, `tsc --noEmit`: 0 errors, Python `unittest`: 416/416 passing with zero calibration assertions loosened).

---

## [1.13.18] — 2026-12-14 (Micro-Patch V3.3C: Meja E, Meja F, Meja H & Obsidian Vault Edge-Case Closure)

### Fixed & Improved
- **Meja E — `lab_diachronic_lexicon` (`recipes/lab_diachronic_lexicon.py`):**
  - Audited and fixed the `cluster_selection_method == "auto"` fallback branch in `reduce_and_cluster_senses()`: whenever HDBSCAN `"eom"` produces `< 2` valid clusters (`label != -1`) or `< 2` post-merge senses on terms with `n >= 40` embeddings, HDBSCAN is re-run with `cluster_selection_method="leaf"` (`eps=0.0`), recording `"hdbscan_method_used": "leaf_fallback"` and `"fallback_reason": "eom_single_cluster_collapse"` in both `clustering_meta` and top-level term entries of `drift_metrics.json`.
- **Meja F — `lab_balaghah_rhetoric` (`recipes/lab_balaghah_rhetoric.py`):**
  - Enforced full-normalization equality rejection (`strip_diacritics` + `أ/إ/آ → ا` + `ى → ي`) before accepting deterministic `jinas_tamm` pairs (`w1 == w2` rejected as lexical repetition, closing `لَقِيَ/لَقَي` and `إِلَهَ/إَلَهٍ`).
  - Added deterministic post-vLLM `tasybih` consistency validation (`_DELETED_ADAT_EXPL_RE`) in `postprocess_majaz_items()`: drops `تشبيه بليغ` items containing explicit simile particles (`كأن`, `مثل`, `شبه`, `كالشمس`/`كالنقس`) when `explanation` claims `"حذفت أداة التشبيه"` (reclassifying to `تشبيه مرسل` otherwise), and drops `تشبيه مرسل` items whose `explanation` claims `"حُذفت فيه أداة التشبيه"` or `"حذفت أداة التشبيه"` (closing `زيد أسد` and `ماء على الرضراض` contradictions).
  - Added `_ANALYTICAL_METADESC_PHRASE_RE` to reject analytical meta-description phrases starting with `تشبيه ... بـ` (`تشبيه الثريا بالعنقود`) or `جعل ما ليس بـ ...`.
  - Updated `MAJAZ_SYSTEM_PROMPT` to explicitly instruct abstaining on `مجاز مرسل` (`واسأل القرية`, `جلّت يده`) and `مجاز عقلي` (`يطؤهم الطريق`) rather than forcing them into `istiarah`, and replaced the unique few-shot phrase `وجه مقنّع` (which leaked into unrelated verse explanations) with the classical Qazwini example `وإذا المنية أنشبت أظفارها`.
- **Meja H — `lab_comparative_semitic` (`recipes/lab_comparative_semitic.py`):**
  - Added two morphological stemmer guards in `_strip_affixes_and_match_wazn()`: `و` + 2-consonant mudha'af verbs (`وقل` → `قلل`, while keeping definite `الوقل` → `وقل` and `وجد`/`وعد` intact) and proclitic `لِ` + defective `اء` masdars (`لبقاء` → `بقي`, blocking `فعلاء` → `لبق`).
- **Obsidian Vault — `obsidian_vault_builder` (`runner/obsidian_semantics.py`):**
  - Added Arabic *jārr + dhamir* function words (`لكم`, `لهم`, `لنا`, `له`, `لها`, `عليهم`, `عليكم`, `علينا`, `فيهم`, `فيكم`, `فينا`, `منهم`, `منكم`, `منا`, `بهم`, `بكم`, `بنا`, `إليهم`, `إليكم`, `إلينا`, and variants) to `_THEME_STOPWORDS` so they are excluded from `02_Peta_Tema` c-TF-IDF labels.
- **Tests:** Added `tests/python/test_v33c_micro_patches.py` and updated `tests/python/test_patch_v3_2_fixes.py` & `tests/python/test_turats_vllm_balaghah.py`; verified 109 Python tests passing across all Meja E, F, H, and Obsidian Vault suites.

---

## [1.13.17] — 2026-12-14 (Patch V3.3B: Phase 3B Audit Fixes — Meja F, Meja G, Meja H & Obsidian Vault)

### Fixed & Improved
- **Meja F — `lab_balaghah_rhetoric` & `vllm_batch_worker` (`recipes/lab_balaghah_rhetoric.py`, `runner/workers/vllm_batch_worker.py`):**
  - Tightened Unicode & Persian leak filters (`_CYRILLIC_LEAK_RE`, `_PERSIAN_WORD_MARKERS_RE`) across both `postprocess_majaz_items()` and `vllm_batch_worker.has_language_leak_in_parsed()` to reject single Cyrillic characters (`[\u0400-\u04FF]`, e.g. `الغрубة`), CJK, and Persian word markers (`آب`, `است`, `سرد`, `نبيذ`).
  - Narrowed `MAJAZ_JSON_SCHEMA` to the 3 primary classes (`istiarah`, `tasybih`, `kinayah`), updated `MAJAZ_SYSTEM_PROMPT` to explicitly distinguish `استعارة مكنية`, `استعارة تصريحية`, and `استعارة تمثيلية`, dropped contradictory `tasybih`/`استعارة مكنية` and `kinayah`/simile-pattern items, reclassified `تشبيه مرسل` with `"دون أداة"` / `"دون الحاجة لأداة"` / `"تشبيه بليغ"` explanations to `تشبيه بليغ`, and added non-majaz filters rejecting generic nahwu examples (`زيد قائم`/`زيد منطلق`/`أفضل من عمرو`), modern bibliography/footnotes (`الأزهر`, `عدد ربيع الأول`, `هـ`, `المرجع المذكور`), and theoretical metalanguage definitions.
  - Hardened deterministic Badi' detectors: blocked identical lemma/root `jinas_tamm` repetitions (`العين/عين`, `داره/دار`, `ضَرْبَ/ضُرِبَ`), added articulatory *makhraj* proximity and final-hamza-seat equivalence guards in `jinas_naqis` (`ضرب/العرب`, `اهل/الابل`, `اقل/العقل`, `تلالا/التلالؤ`), stripped proclitics/suffixes via `_strip_qalb_affixes()` before `jinas_qalb` (`ادراكك/كادراك`, `ادعاه/وباعدها`), blocked `تأوّل` matching `أوّل` and split `جمع`/`خروج` out of `near_far` in `tibaq_ijab`, enforced pairwise-disjoint token sets in `muqabalah`, and raised right-panel legend clearance in `render_balaghah_preview_chart()`.
- **Meja G — `lab_nahwu_syntax_profiler` (`recipes/lab_nahwu_syntax_profiler.py`):**
  - Hardened `hal` guards to reject Stanza MWT proper-name splits (`سيبويه` → `يبوي`), main verbs after interrogative `كيف` (`فكيف يستقيم`), *jawab* `أما` (`وأما ... فقد أوضحنا`), *jumlah tafsiriyyah* after `أي` (`أي تكلم`), discourse enumerators (`أولا`, `ثانيا`, `ثالثا`), and distant *khabar* `كان`/`أصبح`/`صار` within the same clause (`ما كان وضع في الأصل مختلفا` → `مختلفا`).
  - Excluded prepositional negation `بغير` (glued and MWT-split `ب + غير`, e.g. `بغير حشو`) from `istithna` triggers while preserving `syart` and `taqdim` recall.
- **Meja H — `lab_comparative_semitic` & PDF IPA rendering (`recipes/lab_comparative_semitic.py`, `runner/reporting.py`):**
  - Added philologically curated `attested_lexicon` entries for `كرم` (Hebrew *mem sofit* `כרם`, `gez`/`akk` marked `unattested`) and `نطق` (non-Arabic languages marked `unattested`), and isolated `ps_projection` entries in `run_cognate_alignment()` so synthetic projections never contaminate `detected_sound_laws`, `language_distance_matrix`, or attested `mean_similarity`.
  - Closed 4 remaining proclitic/geminate leaks in `_strip_affixes_and_match_wazn()` (`وقلّة` → `قلل`, `وألقى` → `لقي`, `لباقى` → `بقي`, `العم` → `عمم`).
  - Added `sanitize_pdf_ipa_text()` and `DejaVuSans.ttf` IPA-capable font routing in `runner/reporting.py` so `ˤ` (`U+02E4`) and `↔` (`U+2194`) render cleanly or fall back safely (`ʕ`/`'`, `<->`) without blank gaps in `report.pdf`.
- **Obsidian Vault — `obsidian_vault_builder` (`runner/obsidian_semantics.py`):**
  - Added `إلا` and `أنا` to `_THEME_STOPWORDS` and stripped leading conjunction `و` (`ومصطلح` → `مصطلح`, `والتمام` → `التمام`, preserving root-initial `و` lexemes like `وجود`) in `_extract_clean_tokens()` before c-TF-IDF `02_Peta_Tema` label selection.
- **Tests:** Added `tests/python/test_v33b_phase3b_audit_patches.py`; verified 80/80 Python tests passing across all Meja F, G, H, and Obsidian Vault suites.

---

## [1.13.16] — 2026-12-14 (Micro-Patch V3.3: `lab_diachronic_lexicon` (Meja E) & `lab_text_alignment`)

### Fixed & Improved
- **Meja E — `lab_diachronic_lexicon` (`recipes/lab_diachronic_lexicon.py`, `src/recipes/registry.ts`):**
  - Added optional `cluster_selection_method` parameter (`"auto"` | `"eom"` | `"leaf"`, default `"auto"`): in `"auto"` mode, HDBSCAN runs `"eom"` first and automatically falls back to `"leaf"` (`eps=0.0`) whenever `num_senses < 2` for terms with `>= 40` occurrences, preventing single-cluster collapse (`JSD = 0.0000`) and recording `"hdbscan_method_used": "leaf_fallback"` in `drift_metrics.json`.
  - Fixed `_classify_token_definiteness()` (and `_normalize_target_surface_token()`) for radical-ha masdars/forms such as `تشبيه`, `تشبيهاً`, `تشبيهٌ`, and unvocalized `تشبيها` so tokens without definite `ال`/`وال`/`فال`/`بال`/`كال`/`لل` proclitics and without true pronominal enclitics are accurately classified as `nakirah` while `التشبيه`, `بالتشبيه`, and `تشبيهه` remain `marifah`.
  - Improved `_render_diachronic_chart()` (`preview_chart.png`): replaced static `(0.0, 1.0)` Semantic Drift X-axis limits with adaptive `xlim(0.0, min(1.0, max(0.25, max_metric * 1.25)))` and updated UMAP subplot term selection to prioritize terms with `num_senses >= 2` (sorted by `num_senses` desc, `max_jsd` desc, `total_occurrences` desc).
- **Intertextuality — `lab_text_alignment` (`recipes/lab_text_alignment.py`, `src/recipes/registry.ts`):**
  - Added `deduplicate_overlapping_pairs()` post-processing (default `deduplicate_overlapping_pairs=True`): groups overlapping sliding-window / adjacent-page pairs (`source_page` gap `<= 1` and `target_page` gap `<= 1` on the same book pair) into connected components, keeping the highest `combined_score` representative and recording `merged_window_count`.
  - Added optional `strip_editorial_notes` pre-windowing filter (default `True`): strips Shamela footnote blocks below `_____`/`________` dividers and modern muhaqqiq reference lines (`المرجع المذكور`, `المصدر السابق`, numbered `(N)` modern commentary), logging `editorial_notes_blocks_removed` and `editorial_notes_chars_removed` in `alignments.json` and `SUMMARY_FOR_GEMINI.md`.
  - Calibrated `DEFAULT_MIN_SEMANTIC_SIM` from `0.72` to `0.75` (overridable via job parameters) to trim loose semantic matches in the `0.720–0.741` band.
- **Tests:** Added `tests/python/test_patch_v3_3_fixes.py` and updated `tests/python/test_paket2_recipe_fixes.py`; verified 74 Python tests passing across all Meja E & alignment regression suites.

---

## [1.13.15] — 2026-12-14 (Micro-Patch V3.2.1: Meja G & Meja F Final Closure)

### Fixed & Improved
- **Meja G — `lab_nahwu_syntax_profiler` (`recipes/lab_nahwu_syntax_profiler.py`):**
  - Tightened `ism_syart` `ما` filtering to reject post-colon definitions (`: ما ...`), post-`إلا`, and post-`أي` *maushulah* clauses while breaking linear `ما` clause scans on `:` / `أي`.
  - Expanded `مَن` *syarthiyyah* detection (`من`/`ومن`/`فمن` in clause-opening position, excluding `مِن` jar / mudhaf contexts) to capture 2-verb conditional clauses within a `<= 12`-token window even when Stanza PADT mistags `من` as `ADP`/`DET`/`PRON`, passive *fi'il syart* like `كفي` as `NOUN`/`obl`, or *jawab syart* like `أنس` as `PROPN`.
  - Hardened `taqdim` (`obl_before_verb`) to reject candidates immediately preceded by `من`/`إن`/`إذا`/`لو`/`متى` (`كفي -> دخل`) and require an explicit jar preposition (`بـ`/`لـ`/`في`/`على`/`عن`/`إلى`/`من`/`مع`/`عند`/`بعد`/`قبل`) or accusative tanwin/zharf.
- **Meja F — `lab_balaghah_rhetoric` (`recipes/lab_balaghah_rhetoric.py`):**
  - Added participial `مـ` (and mudhara'ah) prefix stem-equivalence checks in `_is_same_root_inflection_or_plural()` to reject same-root *isytiqaq* pairs such as `تاثر / متاثر` (`أ-ث-ر`) and `يتاثر / فتاثر` from `jinas_naqis`.
  - Added foreign/Persian quote context filtering (`"بالفارسية"`, `"الفارسية"`, `"كلام العجم"`, `"بالعجمية"`) in `postprocess_majaz_items()` without falsely blocking pages mentioning `"أبو علي الفارسي"`.
  - Fixed `_has_explicit_tasybih_adat()` to recognize `كما` and proclitic `كـ`+noun forms starting with `كش` (such as `كشدق` in `تمكو فريصته كشدق الأعلم`, keeping `كشف*` excluded), routed explicit-adat items to `tasybih` / `subtype: "تشبيه مرسل"`, and added same-page word-boundary substring deduplication (dropping fragments like `كشدق الأعلم`).
- **Tests:** Added `tests/python/test_patch_v3_2_1_fixes.py`; verified full Python test suite (357 tests passing, 2 skipped).

---

## [1.13.14] — 2026-12-14 (Patch V3.2: Phase 2B Final Bug Fixes)

### Fixed & Improved
- **Paket 1 — `lab_balaghah_rhetoric` & `vllm_batch_worker` (`recipes/lab_balaghah_rhetoric.py`, `runner/workers/vllm_batch_worker.py`):**
  - Eliminated unilateral `istiarah` → `tasybih` (`تشبيه بليغ`) overwrite in `postprocess_majaz_items()` that caused `device` vs `explanation` contradictions; added `_has_explicit_tasybih_adat()` (`كأن`, `مثل`, `شبه`, `نظير`, `كـ`) so explicit-particle reclassifications receive `تشبيه مرسل`, dropped any item whose final `device` still contradicts `explanation`, and rejected short/empty explanations (`len(explanation.strip()) < 15`).
  - Expanded language-leak filtering (`_item_has_language_leak()` and `vllm_batch_worker.has_language_leak_in_parsed()`) across all string fields (`phrase`, `context`, `tenor_mushabbah`, `vehicle_mushabbah_bih`, `explanation`, plus CJK/Persian `[پچژگ]` checks on `subtype`), and hardened `MAJAZ_SYSTEM_PROMPT` with explicit negative rules/examples rejecting lexical definitions (`النجم واحد وجمع`), author biographies/death dates (`المتوفى سنة ٢٧٦`), editorial commentary, and Persian quotes (`ميل زنكي بمستي`, `بايخست`).
  - Closed two rule-based gaps: `_extract_jinas_morph_stem()` now recognizes `فاعل`/`فاعلة` participles so same-root *isytiqaq* pairs like `الممثلة / الماثلة` (`م-ث-ل`) are rejected from `jinas_naqis`, and `_is_pure_pronominal_or_ta_rhyme()` blocks `-ه` pronominal rhymes on same-root pairs (`يفهمه / فهمه`) and weak-vowel stems (`يليه / يؤديه`).
- **Paket 2 — `lab_comparative_semitic` & `reporting.py` (`recipes/lab_comparative_semitic.py`, `runner/reporting.py`):**
  - Removed hardcoded `"وقول": "وقل"` from `_HOLLOW_OR_IRREGULAR_SURFACE_TO_ROOT` and enforced layered definite-article proclitic stripping (`وبال`/`فبال`/`وكال`/`فكال`/`وال`/`فال`/`بال`/`كال`/`ولل`/`فلل`/`لل`/`ال`) plus balanced single-proclitic scoring (`و`/`ف`/`ب`/`ل`/`ك`) in `_strip_affixes_and_match_wazn()`, mapping `وقُولا`/`وقال`/`بقوله` cleanly to `قول` and blocking `والمعنى`/`العامة`/`الأبق` from leaking into `لمع`/`لعم`/`لبق`.
  - Added `_strip_inline_markdown()` across `fpdf2`, `matplotlib` `PdfPages`, and minimal PDF backends so literal backticks (`` `both` ``, `` `قول` ``) never appear in `report.pdf`, rendered `matplotlib` tables column-by-column per cell (preventing RTL full-row reversal against LTR headers), and reset `fpdf2` HarfBuzz direction to LTR after each cell.
- **Paket 3 — `lab_nahwu_syntax_profiler` (`recipes/lab_nahwu_syntax_profiler.py`):**
  - Hardened `ism_syart`: rejected `ما` preceded by prepositions/particles (`فيما`, `مما`, `بما`, `عما`, `فلما`, `إلا ما`) and `ما لا <verb>` *maushulah*, while enabling `مَن` syarthiyyah detection (`من عرف أنس`, `من كفي ... دخل`, including passive verbs and unvocalized `من` tagged `ADP` by Stanza, without false-triggering on MWT `مما`).
  - Hardened `taqdim` (`obl_before_verb`) to reject fronted phrases whose leading token has POS `VERB`, and added 4-hop UD ancestor-chain inspection in `hal` to filter out delayed `isim` and `khabar` of `أنّ`/`إنّ`/`لأنّ`/`كأنّ` (`لأن عليه عائدًا`, `لأنه ... يصلح`).
- **Paket 4 — `lab_diachronic_lexicon` (`recipes/lab_diachronic_lexicon.py`):**
  - Updated `_render_diachronic_chart()` when `num_senses > 8` to cap UMAP legend entries to the top 8 clusters plus `"Other senses"` and place the legend outside the scatter plot (`bbox_to_anchor=(1.02, 1.0)`, `loc="upper left"`, `wspace=0.50`).
  - Added `[MASK]` target masking (`mask_target_surface=True` by default when `normalize_target_surface=True`) in `_EXTRACT_WORKER`, pronominal enclitic stripping in `_normalize_target_surface_token()`, and moderate `cluster_selection_epsilon` / `cos_threshold=0.90` merging to reduce ma'rifah/nakirah `morphological_bias_warning` fragmentation.
- **Paket 5 — `obsidian_vault_builder` (`runner/obsidian_ingest.py`, `runner/obsidian_render.py`, `runner/obsidian_semantics.py`):**
  - Enforced Unicode NFC normalization across `load_existing_vault_for_update()`, `book_slug`, folder/file paths, `manifest.json`, `.obsidian/graph.json`, `00_Peta_Visual.canvas`, and `.zip` archive entries.
  - Stripped empty quote pairs (`«»`) in `sanitize_turats_title()` (cleaning both YAML `section_title` and `# Heading`), and added Arabic function words (`وقال`, `فلما`, `بأنها`, `وإما`) plus numbered heading ordinals (`المسألة الأولى/الثانية/الثالثة`) to `_THEME_STOPWORDS` and `_GENERIC_SECTION_TITLE_RE`.
- **Tests:** Added `tests/python/test_patch_v3_2_fixes.py` and updated `tests/python/test_paket3_precision_sampling.py`; verified 110 Python regression tests passing.

---

## [1.13.13] — 2026-12-14 (Patch V3.1B: Phase 2B Audit Delta Fixes)

### Fixed & Improved
- **Paket 1 — `obsidian_vault_builder` (`recipes/obsidian_vault_builder.py`, `runner/obsidian_render.py`, `runner/obsidian_ingest.py`, `runner/obsidian_semantics.py`):**
  - Fixed `mode: "update"` wrapper-nesting bug via `resolve_vault_root()` (BFS up to depth 2 locating `.colab_hub/manifest.json` / `01_Buku/`), filtered out non-vault wrapper artifacts (`*.zip`, `SUMMARY_FOR_GEMINI.md`, `preview_chart.png`, `_checkpoint.json`), merged old + new books into one unified `01_Buku/` with cross-book wikilinks while preserving `03_Catatan_Saya/`, regenerated `.obsidian/graph.json` across all merged books with distinct `_SYSTEM_GRAPH_COLORS` RGBs, and added pre-zip guard assertions (0 nested `.zip`, exactly 1 Colab-Hub `00_Peta_Utama*.md`).
  - Sanitized YAML `tags` (`_sanitize_obsidian_tag()`, eliminating invalid `—` U+2014) and stripped empty quote/bracket pairs (`«»`, `()`, `[]`) in `sanitize_obsidian_slug()`.
  - Added Arabic structural heading stopwords (`تنبيه`, `فصل`, `باب`, `مسألة`, `خاتمة`, `كتابه`), `الـ`-prefix canonical deduplication, author/book-title token exclusion from c-TF-IDF theme labels, and `constrained_layout=True` + wrapped Arabic labels + full $N \times N$ Cross-Book Link Matrix in `preview_chart.png`.
- **Paket 2 — `lab_balaghah_rhetoric` (`recipes/lab_balaghah_rhetoric.py`, `runner/workers/vllm_batch_worker.py`):**
  - Enabled explicit structured JSON decoding (`StructuredOutputsParams` / `GuidedDecodingParams`) via `build_sampling_params_with_mode()`, added `maxItems: 6` & `max_tokens: 1536`, hardened `MAJAZ_SYSTEM_PROMPT` with negative few-shots (editorial intros, author bios, chapter headings, author-refuted examples, Persian text), and tightened `postprocess_majaz_items()` (exact normalized substring check, `[پچژگ]` Persian filter, `>= 2` meaningful Arabic words, and `device` vs `explanation` consistency check).
  - Added `_HeartbeatEmitter` (45s periodic `heartbeat` events during cold-start HF download / `LLM(...)` init and chunk generation) and persisted real extraction records in `majaz_vllm_checkpoint.jsonl` + `completed_page_ids` in `majaz_vllm_checkpoint.json`.
  - Fixed rule-based `tibaq_salb` (proclitic negation particles `ولم`/`فلم`/`ولا`/`فلا`/`وليس`/`وما` + scholar proper-name exclusion `السبكي`, `الجاحظ`, etc.), `saj'` (preserved pronominal `-ها`/`-نا`/`-ما` against `-ه`, skipped `:` intros, short headings, and numbered lists), and `preview_chart.png` (`sharey=True`, hidden right Y-axis labels, legend moved above panel 2).
- **Paket 3 — `lab_diachronic_lexicon` & Bootstrap Guard (`recipes/lab_diachronic_lexicon.py`, `src/recipes/registry.ts`, `src/colab/bootstrap.ts`, `src/do/orchestrator.ts`):**
  - Respected explicit user `min_cluster_size` in `reduce_and_cluster_senses()`, added automatic `cluster_selection_method="leaf"` fallback when `eom` collapses to `<= 1` cluster for `n >= 20`, and raised `_merge_similar_sense_clusters()` threshold to `0.95`.
  - Changed `normalize_target_surface` default to `True` in `lab_diachronic_lexicon.py` and `src/recipes/registry.ts` to prevent tanwin/`الـ` morphological cluster splits.
  - Upgraded `_render_diachronic_chart()` right panel to paired horizontal bars (`Max JSD` + `Max Cosine Drift`), and added `fcntl.flock` (`/tmp/colab_bootstrap.lock`) + `/tmp/colab_runner.job_id` idempotency guard + `35s` reuse timeout with `last_heartbeat_at` check in `orchestrator.ts` to prevent double-bootstrap.
- **Paket 4 — `shamela_bulk_export` (`runner/corpus_utils.py`):**
  - Expanded `_TOC_HEADER_RE` (`فهرست الجزء`, `فهرست/فهرس الموضوعات`) and marked mid/late-book inter-volume TOC pages with `is_backmatter=True` + `is_frontmatter=True` in `mark_frontmatter_pages()` so `filter_frontmatter_pages()` excludes them when `skip_frontmatter: true`.
- **Tests:** Added `tests/python/test_patch_v3_1b_fixes.py` and expanded `tests/colab_bootstrap.test.ts`; verified 69 Python regression tests and 25 TypeScript tests passing.

---

## [1.13.12] — 2026-12-14 (Centralized Arabic RTL Plotting, Matplotlib 3.11 Native BiDi Guard & Meja J Chart UX)

### Fixed & Improved
- **Centralized Arabic Plotting Helper (`runner/plot_utils.py`, `runner/reporting.py`, `recipes/constraints/*.txt`):**
  - Upgraded `plot_utils.ar(text, max_len=None)` with `clean_label_text()` (NFC normalization, HTML/MathML tag stripping, `_` → space), word-boundary truncation with Unicode ellipsis (`…`), and mixed LTR/RTL BiDi isolation so parentheses in strings like `بكر (1)`, `T1: البلاغة`, and `Obsidian Vault: خزانة التراث (3 books, 2 links)` never flip.
  - Added `_matplotlib_has_native_bidi()` (`hasattr(matplotlib.ft2font, "LayoutItem")`) to prevent double-reversal on Matplotlib 3.11+ (which ships native HarfBuzz/FriBidi shaping), while preserving `arabic_reshaper` + `python-bidi` shaping on Matplotlib ≤ 3.10.
  - Prioritized dedicated Arabic fonts (`Amiri`, `Noto Sans Arabic`, `Noto Naskh Arabic`, `Scheherazade New`) over generic OS fallbacks (`arial.ttf`) in `reporting.find_arabic_font()`, set legible `rcParams` defaults (minimum `10–11pt`), added `apply_text_halo()` (`withStroke(linewidth=3, foreground="white")`) & `adjust_map_labels()` (`adjustText.adjust_text` with leader lines), and upgraded `save_preview_chart()` / `save_figure_safely()` to start at `dpi=200` with `bbox_inches="tight", pad_inches=0.25`.
  - Added `adjustText>=1.2.0,<2.0.0` (plus `arabic-reshaper` & `python-bidi` where missing) across lab `recipes/constraints/*.txt`, `reporting.ensure_arabic_shaping_libs()`, and recipe `ensure_recipe_venv()` calls.
- **All 8 `preview_chart.png` Recipes (`lab_qiraat_phonology`, `obsidian_vault_builder`, `lab_text_alignment`, `lab_diachronic_lexicon`, `lab_balaghah_rhetoric`, `lab_nahwu_syntax_profiler`, `lab_tahqiq_stemma`, `lab_comparative_semitic`):**
  - Migrated `lab_qiraat_phonology` to `plot_utils`, applied `adjustText` anti-overlap + 3px white text halos on the Arabian Peninsula dialect map (preventing Hijaz–Najd corridor label collisions), and hid all-zero phonological phenomenon columns on the heatmap with a concise bottom footnote.
  - Wrapped all Matplotlib text elements (`set_title`, `suptitle`, `set_xlabel`, `set_ylabel`, `set_xticklabels`, `set_yticklabels`, `legend`, `annotate`, `text`, `colorbar` labels) with `ar(...)`, raised minimum chart font sizes to `10–11pt`, and normalized book titles (no `_`, NFC) on `obsidian_vault_builder` and `lab_text_alignment`.
- **Tests:** Updated and expanded `tests/python/test_shared_infra_fixes.py` (word-boundary `…`, underscore/HTML stripping, mixed LTR/RTL isolation, and Matplotlib 3.11+ native BiDi guard); verified `python -m unittest` and visual PNG renders on Meja J & Obsidian Vault.

---

## [1.13.11] — 2026-12-14 (Patch V3.1: Phase 2A Blockers & Meja I/J Polish)

### Fixed
- **Meja H (`recipes/lab_comparative_semitic.py`, `runner/reporting.py`):**
  - Expanded classical *awzan*/affix morphological root extractor (`_strip_affixes_and_match_wazn()`) for Form V/VI/VII/III, `فعلاء`, `تفاعيل/مفاعيل`, and compound proclitics/enclitics (`العلم/يعلم/عالم/معلوم/العلماء`, `عمل/يعمل/مستعمل`, `قلب/ينقلب/يتقلب/تقاليب`, `قبل/مقابل/استقبال`, `كتب/كتاب/مكتوب`), and switched `_extract_contexts_from_corpus()` to **per-root** `passage_id` deduplication so high-frequency roots like `قول` no longer starve co-occurring roots (`قلب`, `علم`, `عمل`).
  - Marked roots with `active_permutations < 2` (or `n_bg < k`) as `status: "insufficient_data"` with `null` (`None`) statistical metrics (`cohesion_score`, `null_mean`, `null_std`, `z_score`, `cohens_d`, `p_value`); on Jalur A, returned `mean_similarity: null` on empty pairs and excluded `cognate_status == "loanword"` entries (`ዓለም`, `ከተበ`) from `language_distance_matrix`.
  - Updated `_render_semitic_chart()` to use `runner/plot_utils.py` (`ar`, `configure_arabic_matplotlib`, `save_figure_safely`) and render `"Insufficient active permutations"` when all scores are `null`; added Markdown pipe-table parsing (`_parse_markdown_body_blocks()`) and native `fpdf2` bordered RTL table rendering in `runner/reporting.py`.
  - Recorded `t_model_load_s` separately in `timings` and checkpoint payloads, and fixed the progress log typo `تقاليد الاشتقاق الأكبر` -> `تقاليب الاشتقاق الأكبر`.
- **Meja G (`recipes/lab_nahwu_syntax_profiler.py`, `runner/corpus_utils.py`, `runner/corpus_loader.py`):**
  - Fixed Shamela metadata in `CLASSICAL_BOOKS_BY_SHAMELA_ID` and `_RAW_CLASSICAL_BOOKS`: `9986` (`الخصائص`) -> `أبو الفتح عثمان بن جني` (`death_ah: 392`, `century_h: 4`), `14246` (`الاقتراح في أصول النحو`) -> `جلال الدين السيوطي` (`death_ah: 911`, `century_h: 10`), treating `unknown_author` placeholders as missing without overwriting valid authors.
  - Expanded `hal` exclusion filters to block khabar of *af'al naqishah* mashdars (`كون`, `صيرورة`, `اصباح`), isim/khabar of `إنّ`/`أنّ`/`لأنّ`, verbs immediately after `حيث`/`إذ`, and quoted lexical citations (`_is_inside_lexical_quote()`).
  - Added linear-clause `ism_syart` fallback (`من عرف أنس`, `من كفي... دخل`) with MWT `إنما` guard, blocked pre-verbal `syart` clauses in `taqdim` even when run standalone, and moved `preview_chart.png` legends outside the bar area (`bbox_to_anchor=(0.5, -0.16)`).
- **Meja F (`recipes/lab_balaghah_rhetoric.py`):**
  - Added `_extract_jinas_morph_stem()` same-root *isytiqaq* filter across `jinas_tamm`, `jinas_naqis`, and `jinas_qalb` (`يشبه/الشبه`, `يعلم/العلم`, `الخبر/المخبر`, `يتحرك/متحرك`, `جمع/تجمع`, `يشدد/الشديد`, `يجمع/جميع`), tightened `_has_letter_aligned_vowel_conflict()` against voice/partial-harakat typos (`لَقِيَ/لَقَي`, `فيَتَصَوَّر/يُتَصَوَّر`), and stripped proclitic `لـ` in `_strip_saj_wordform()` (`ينطلق/لينطلق`).
  - Removed `شفاء` from `CLASSICAL_ANTONYM_AXES` (`health_illness`), tightened `_strip_editorial_footnotes()` for inline `راجع \d+` citations before `muqabalah`, and hid the `Majaz/100w` column in `render_balaghah_preview_chart()` when `enable_majaz_llm=False`.
- **Meja I & Meja J (`recipes/lab_tahqiq_stemma.py`, `recipes/lab_qiraat_phonology.py`):**
  - Stripped attached footnote digit markers (`(٢`, `[٣]`) in `_clean_apparatus_lemma()`.
  - Added `(?<!ابن\s)(?<!بن\s)` negative lookbehind for `مجاهد` in `_compile_qurra_matchers()` and masked negated attribution spans (`لا نعلم...رويت عن`, `لم يرو عن`) in `_NEGATIVE_SPAN_PATTERNS`.
- **Tests:** Added `tests/python/test_patch_v3_1_fixes.py`; verified `npm run check` (`tsc --noEmit`, 20 Vitest files / 152 tests, `wrangler deploy --dry-run`) and `python -m unittest discover -s tests/python -p "test_*.py"` (329 tests OK).

---

## [1.13.10] — 2026-12-14 (Meja E, Meja F & Meja J Critical Methodology Hardening)

### Fixed
- **Bagian A — Meja E (`recipes/lab_diachronic_lexicon.py`, `runner/corpus_utils.py`, `src/recipes/registry.ts`, `src/recipes/validator.ts`):**
  - Integrated Shamela `book_id` / classical title chronological fallback (`CLASSICAL_BOOKS_BY_SHAMELA_ID`, `_RAW_CLASSICAL_BOOKS`, `_resolve_chronological_metadata()`, plus optional `book_metadata`/`shamela_metadata` param) so undated corpora sort by `death_ah` (`255H -> 471H -> 739H`) instead of Arabic alphabetical order.
  - Marked undated pairs in `pairwise_drift` with `comparison_type: "unordered_comparison"`, `unordered_comparison: true`, `direction: "<->"`, and rendered visible chronological warnings on `preview_chart.png` and `report.pdf`.
  - Returned `null` (`None`) for `max_jsd`, `mean_jsd`, and `max_cosine_drift` when `valid_pairs == 0` (`low_sample_size`) instead of misleading `0.0`, with safe `"N/A (low_sample_size)"` formatting in chart/PDF/summary.
  - Hardened POS/lemma & CPU fallback filtering (`_is_nisbah_adjective_form()`, split `_NOUN_POS`/`_ADJ_POS`, tightened `_strict_surface_lemma_match()`) so nisbah adjectives (`البلاغي`) do not leak into masdar targets (`بلاغة`).
  - Added optional `normalize_target_surface` (strips `الـ`/tanwin on target token in `context_window`) and per-cluster ma'rifah/nakirah `cluster_morphology` metrics (`marifah_count`, `nakirah_count`, `marifah_ratio`, `morphological_bias_warning`).
- **Bagian B — Meja F (`recipes/lab_balaghah_rhetoric.py`):**
  - Hardened `jinas_tamm` with proclitic normalization (`_strip_jinas_proclitics()`) and letter-aligned vowel conflict detection (`_has_letter_aligned_vowel_conflict()`), rejecting identical/partial-harakat/proclitic *tikrar* (`المستعَار/والمُستعارِ`, `يُمْنَع/يُمنَع`, `وَجَعَلْنَا/وَجَعَلْنا`, `الدار/والدار`).
  - Hardened `jinas_naqis`/`jinas_qalb`: expanded `_ARABIC_STOPWORDS` (`لكن/ولكن/يكن/اما/الا/مما/فيما/...`), computed Levenshtein on proclitic-only stems requiring ≥3 consonantal letters (`_consonant_count_with_hamza()`), and rejected same-root *isytiqaq* derivations (`تجد/يجد`, `تسمع/سمعت`, `الأصول/الأصل`).
  - Hardened `saj'`: rejected identical normalized endings (`الماء/والماء`), pure pronominal/ta-marbutah suffix rhymes (`_is_pure_pronominal_or_ta_rhyme()`: `امرهما/فيهما`, `صاحبتها/اختها`, `مدرسته/رسالته`), and commas immediately after quote-intro verbs (`تقول،`, `يقال،`).
  - Hardened `tibaq`/`muqabalah`: split composite antonym axes (`CLASSICAL_ANTONYM_AXES`), added `_ANTONYM_BLOCKLIST`/`_WAW_INITIAL_ROOT_WORDS` + `strip_light_affixes()` nisbah/waw guards (eliminating `القوة<->الشدة`, `السلمي<->ابغض`, `تعالي<->الارض`, `وجود<->يمنع`), and stripped editorial footnotes (`_strip_editorial_footnotes()`).
  - Replaced leading-180-char context truncation with centered ±120-char windows (`_extract_centered_context()`) across `jinas`, `tibaq`, `muqabalah`, and `saj'`.
- **Bagian C — Meja J (`recipes/lab_qiraat_phonology.py`):**
  - Enforced strict Arabic word-boundary `(?<![\u0621-\u064A])...(?![\u0621-\u064A])` on tribe patterns (no `ف/ب/ل` proclitics on bare tribe names), removed `يمانية`/`اليمانية` from `يمن` aliases, added `_EXPLICIT_EXCLUDED_TRIBE_TOKENS` (`فيمن`, `يمانية`, `ببكر`), and fixed `_NEGATIVE_SPAN_PATTERNS` (`هذا بكر`, `مررت ببكر`).
  - Expanded phonological phenomena classification (`itba_harakat`, `iskan_takhfif`, plus upgraded `hamz_tahqiq_tashil` and `idgham` patterns) to cut `general_lughah` fallback on *Al-Muhtasab*-style texts.
  - Added `CLASSICAL_QURRA_SPECS` & `extract_qurra_from_sentence()` populating `qurra` in `lahajat_extractions.jsonl` and `qurra_totals`/`qurra_detected`/`qurra_phenomena` in `phonology_summary.json`, and separated `unique_extractions` vs `total_tribe_mentions`.
- **Tests:** Added `tests/python/test_methodology_fixes_efj.py` and updated `tests/python/test_paket3_precision_sampling.py` & `tests/python/test_turats_meja_j_qiraat.py`; verified `npm run check` (`tsc --noEmit` + 20 Vitest files / 152 tests + `wrangler deploy --dry-run`) and `python -m unittest discover -s tests/python -p "test_*.py"` (316 tests OK).

---

## [1.13.9] — 2026-12-14 (Meja I Stemma Distance/Apparatus & Meja G Nahwu Precision Hardening)

### Fixed
- **Bagian A — Meja I (`recipes/lab_tahqiq_stemma.py`):**
  - Replaced variant-only denominator in `compute_stemma_distance_matrix()` with full-loci token-span agreement distance `d(w1, w2) = diff_count / comparable` across all collated loci (`0.0` diagonal) plus Lachmannian `shared_innovations(w1, w2)` where `w1 == w2 != base`.
  - Added distance tie-breaking in `_build_neighbor_joining_tree()` for equal Saitou-Nei `Q` values (including 3-witness topologies where all `Q` values are algebraically identical), ensuring close witnesses `(أ, ج)` cluster together while divergent `ب` separates.
  - Added `_clean_apparatus_lemma()` to strip Arabic/Latin punctuation and brackets (`، . ؛ : ؟ ! " « » ( ) [ ]`) from apparatus lemmas in `format_apparatus_note()` (`critical_edition.md`, `critical_edition.typ`, `critical_edition.tex`) and `variants.jsonl` without altering main body text.
- **Bagian B — Meja G (`recipes/lab_nahwu_syntax_profiler.py`, `runner/corpus_utils.py`, `src/recipes/registry.ts`, `src/recipes/validator.ts`):**
  - Hardened `hal` detector: excluded all 21 *af'al naqishah / muqarabah / syuru'* lemmas + inflections + masdar `كون` (`_is_naqisah_token()`), enforced clause-initial `و` (`CCONJ`/`SCONJ`) for `waw_al_hal` (`_has_clause_initial_waw()`), rejected `NOUN`/`PROPN` majrur preceded by *harf jar* / `Case=Gen`, and rejected *shilah mawshul* (`فيما أعلم`, `كما ترى`, etc.).
  - Hardened `taqdim` detector: enforced intact single clause without `: ؛ . ،` or coordinated `cc` breaks between `obj`/`obl` and `VERB`, rejected jawab-syart `VERB`s, rejected personal names misparsed as `VERB` (`أحمد عارف حكمت`), and rejected title/rubric phrases (`شيخ الإسلام`, `في الاصطلاح:`).
  - Hardened `ism_syart` (`من/ما/مهما/أينما` requiring two distinct `VERB`s — fi'il syart + jawab syart — while rejecting *ism mawshul* and *istifham*) and `istithna` (excluding `وإلا فـ` jawab-syart and non-exception collocations `غير مرة`, `غير قليل`, `غير بعيد`).
  - Added `skip_frontmatter: true` (default active) to `lab_nahwu_syntax_profiler` (`load_corpus_sentences()`, `run()`, `registry.ts`, `validator.ts`) and expanded `is_modern_frontmatter_page()` in `runner/corpus_utils.py` for cover/copyright/bibliographic cards.
- **Tests:** Added regression tests in `tests/python/test_turats_meja_i_tahqiq.py` and `tests/python/test_turats_meja_eg.py`; verified `npm run check` (`tsc --noEmit` + 20 Vitest files / 152 tests + `wrangler deploy --dry-run`) and `python -m unittest discover -s tests/python -p "test_*.py"` (306 tests OK).

---

## [1.13.8] — 2026-12-13 (Phase 0 Metadata/Sanitization, Obsidian Vault Hardening & Text Alignment TOC/RTL Fixes)

### Fixed
- **Bagian A — Fase 0 Metadata, Schema Parity, NFC Filenames & Cleanup (`recipes/shamela_bulk_export.py`, `recipes/merge_corpora.py`, `runner/corpus_utils.py`, `runner/corpus_loader.py`, `runner/colab_runner.py`, `runner/drive_io.py`):**
  - Auto-populated `author`, `death_ah`, and `century_h` from Shamela MCP metadata + classical Arabic book/author lookup fallback (`lookup_classical_book_metadata()`) + optional `books_metadata` overrides.
  - Unified all JSONL and Parquet outputs (both Shamela and `.md`/`.txt`/OpenITI) onto the canonical 15-field `UNIFIED_CORPUS_FIELDS` schema via `normalize_corpus_record()` (`title == book_title`, `juz == volume`, `source_type`, `is_frontmatter`), and normalized `book_id` to Unicode NFC with trailing `_` stripped (`clean_book_id()`).
  - Replaced ASCII-only filename sanitization in `merge_corpora` / `shamela_bulk_export` with `safe_book_filename_id()` (`book_<slug_sha8>.md` in NFC), eliminating `book_unknown.md` collisions across multiple Arabic Markdown books.
  - Added `min_arabic_words=5` default filter (`count_arabic_words()`) to drop empty/dot-only pages without breaking Shamela pagination, plus optional `flag_frontmatter=true` (`mark_frontmatter_pages()`).
  - Moved transient `partial_*.jsonl` and `_checkpoint.json` into `.tmp/` locally (excluded from `DriveIO.upload_output_dir()`) and deleted transient copies from Drive `job_output` root after export; skipped unused `drive_input`/`drive_inputs` downloads in `colab_runner.py` when `shamela_bulk_export` uses `source="shamela_mcp"`.
  - Added lightweight `.md` cleaning (`strip_html_and_mathml()` removing `<math>...</math>`, `<sup>`, `<br>`, `<b>`, and Telegram URLs) plus `detect_ocr_repetition_loop()` warnings (>10 consecutive identical words).
- **Bagian B — `obsidian_vault_builder` (`runner/obsidian_ingest.py`, `runner/obsidian_semantics.py`, `runner/obsidian_render.py`, `recipes/obsidian_vault_builder.py`):**
  - Stripped HTML/MathML tags and expanded Arabic stopwords (`كيف`, `الذي`, `التي`, `في`, `على`, `من`, `إلى`, `هذا`, `ذلك`, etc.) + HTML/MathML boilerplate before c-TF-IDF theme naming (preferring Arabic-only tokens when Arabic content exists).
  - Normalized all filenames, folders, and `[[wikilinks]]` to Unicode NFC and enforced `_` word-boundary slug truncation (`_truncate_slug_on_word_boundary()`) so Arabic words are never sliced mid-word.
  - Read `source_type` (`markdown_ocr` vs `shamela`) and `author` from `index_manifest.json` / `manifest.json` (with classical fallback).
  - Lowered `DEFAULT_MIN_LINK_SIM` from `0.72` to `0.65` with adaptive fallback (floor `0.50`) when cross-book links fall below 20% of notes, and normalized harakat/alif in `_prepare_embed_input()`.
- **Bagian C — `lab_text_alignment` (`recipes/lab_text_alignment.py`, `runner/plot_utils.py`, `src/recipes/registry.ts`, `src/recipes/validator.ts`):**
  - Added `skip_toc: true` (default) to filter *fihris al-maudhu'at* and sequential short numbered chapter TOC pages via `is_toc_page()`, and stripped `<sup>`/`<br>`/HTML tags before sliding-window paragraph chunking.
  - Applied NFC normalization before `arabic_reshaper.reshape()` + `bidi.algorithm.get_display()` in `plot_utils.ar()`, and ensured `ensure_arabic_shaping_libs(auto_install=is_colab)` + Amiri font setup run in `configure_arabic_matplotlib()` and `_render_alignment_matrix_chart()`.
- **Tests:** `npm run check` (`tsc --noEmit` + 20 files / 152 Vitest tests + `wrangler deploy --dry-run`) and `python -m unittest discover -s tests/python -p "test_*.py"` (302 tests OK, including `tests/python/test_phase0_vault_alignment_fixes.py`).

---

## [1.13.7] — 2026-12-13 (P0 Cache Sync, Stall-Aware Watchdog & Meja H Vectorized Monte Carlo)

### Fixed
- **Per-Model Cache Bundles & Resumable Atomic `cache_sync` (`runner/drive_io.py`, `runner/colab_runner.py`, `recipes/*.py`):**
  - Split monolithic `lab_meja_a_hf` bundle into isolated per-model archives via `hf_model_bundle_name()` and `_find_hf_model_rel_paths()` (`bge-m3.tar.zst`, `camelbert-ca.tar.zst`, `bge-reranker-v2-m3.tar.zst`), migrating `lab_comparative_semitic`, `lab_diachronic_lexicon`, `lab_morphology_semantics`, `lab_text_alignment`, `query_semantic_index`, and `bootstrap_hub`.
  - Upgraded `DriveIO.download_file()` and `sync_cache_bundle()` with persistent `.part` HTTP Range (`206`) resume, streaming `zstd -dc | tar -xf -` extraction, atomic `.colab_hub_cache_<bundle>.ready` markers, and safe self-heal (only deleting remote Drive archives on checksum/extract corruption, never on transient network stalls).
  - Emitted 60-second `cache_sync` progress heartbeats containing `bytes_downloaded`, `total_bytes`, and `throughput_mbps` to both stdout and webhook.
- **Stall-Aware `cache_sync` Watchdog & Recursive `list_caches` (`src/do/schema.ts`, `src/do/state.ts`, `src/do/scheduler.ts`, `src/do/orchestrator.ts`, `src/drive/client.ts`):**
  - Bumped DO SQLite `SCHEMA_VERSION` to `"4"` with `phase`, `cache_sync_bytes`, `cache_sync_total_bytes`, `cache_sync_throughput_mbps`, and `cache_sync_last_progress_at` on `jobs`.
  - Decoupled `phase = 'cache_sync'` from hard wall-clock `max_runtime_sec` while bytes advance; `alarmStepWatchdogs()` only terminates `cache_sync` if byte counter stagnates for `> 180s` (`CACHE_SYNC_STALL_WATCHDOG_MS = 180_000`).
  - Added `DriveClient.listFolderRecursive()` and updated `list_caches(area="models")` to recursively index `.tar.zst` archives across both `Colab-Hub/models/` and `Colab-Hub/cache/` subdirectories (`source_folder`, `path`).
- **Meja H (`lab_comparative_semitic`) GPU/Monte Carlo Separation, Checkpointing & T4 Thread Cap (`recipes/lab_comparative_semitic.py`, `src/colab/bootstrap.ts`):**
  - Strictly separated GPU batch encoding (`_embed_target_and_bg()` encoding `E_target` and null pool `E_bg` up to `min(500, len(corpus_records))` in one pass, then releasing VRAM) from CPU Monte Carlo.
  - Vectorized `run_monte_carlo_cohesion_test()` 100% in NumPy using `np.einsum("bkd,bjd->bkj", samples, samples)` and `np.triu_indices(k, k=1)` with a 60s/root soft timeout (`TimeoutError`).
  - Added granular progress (`82%` background pool, `85%–94%` per root with `elapsed_ms`, `95%` chart/PDF, `98%` done), timing telemetry (`t_cache_sync_s`, `t_embed_target_s`, `t_embed_bg_s`, `t_monte_carlo_s`, `embedding_device`) in `semitic_analysis.json`, and `_checkpoint.json` + `embeddings_cache.npz` persistence for zero-recompute resume.
  - Configured `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and `OPENBLAS_NUM_THREADS=2` on `t4` profile in `buildBootstrapPython()`, `colab_runner.py`, and `lab_comparative_semitic.py`.
- **Tests & Verification:** `npm run typecheck` (0 errors), `npm test` (20 files, 152 tests passed), Python `unittest` (60 tests passed), and 4 roots × 500 iterations × 6 permutations (`D=1024`) CPU benchmark completed in **44.64 ms** (`< 1.0s`).

---

## [1.13.6] — 2026-12-13 (Streaming Drive Downloads — Anti-OOM for Multi-GB `.tar.zst` Cache Sync)

### Fixed
- **Streaming `DriveIO.download_file()` (`runner/drive_io.py`):**
  - Replaced in-memory `resp.read()` buffering in `DriveIO.download_file()` with fixed-chunk streaming (4 MiB default) directly to a temporary `.part` file followed by atomic `os.replace()`.
  - Prevents Linux OOM killer (`SIGKILL`) silent crashes during multi-GB `.tar.zst` cache downloads (such as `lab_meja_a_hf.tar.zst` / `bge-m3` in `lab_text_alignment`) on ~12.7 GB T4 Colab runtimes.
  - Preserves retry/backoff for HTTP `401` (with token refresh), `429`/`5xx`, `URLError`/`TimeoutError`/`OSError`, and adds `http.client.IncompleteRead` recovery with automatic `.part` cleanup on failure.
- **Tests & Docs:** Added `tests/python/test_drive_io_streaming.py` (4 unit tests) and documented streaming Drive downloads in `docs/RECIPES.md`.

---

## [1.13.5] — 2026-12-13 (Meja H & Meja J Philological, Statistical & Performance Hardening)

### Fixed
- **Meja H — `lab_comparative_semitic` (`recipes/lab_comparative_semitic.py`, `recipes/constraints/lab_comparative_semitic.txt`):**
  - Replaced raw subsequence regex matching with morphological root extraction (`extract_arabic_root`: optional `CAMeL Tools` `MLEDisambiguator` + classical pattern stemmer validated against `CLASSICAL_TRILITERAL_ROOTS`), eliminating false matches (`قالوا -> قلو`, `وقيل -> وقل`, `كتبت -> كبت`).
  - Enforced strict cross-permutation `passage_id` deduplication (one passage enters at most one permutation) and `min_contexts_per_perm >= 5` before computing permutation centroids.
  - Curated `CURATED_SEMITIC_LEXICON`: removed false cognates (`לבב`/`ܠܒܐ`/`ልብ`/`libbu`/`lb`) from `قلب` (`*qlb` -> `None`/`unattested`) and added authentic `لبب` (`*libb`); removed fictional Akkadian `elēmu` (`علم`) and `kitbu` (`كتب`) -> `None`/`unattested`; added `غرب` (`*ɣrb`); added `cognate_status` (`inherited` | `loanword` | `unattested`) and `null`-safe alignment + Parquet fields (`cognate_status_a`, `cognate_status_b`).
  - Vectorized Monte Carlo permutation test over precomputed cosine similarity matrix `S = E @ E.T` (`_compute_cosine_similarity_matrix`, `< 1s` for 500 iterations), fixed `cohens_d == z_score` bug (true pooled pairwise Cohen's d), added `extract_consonantal_root_skeleton()` (stripping *matres lectionis* & `-ā`/`-u`/`-tu` affixes), and used Arabic reflexes (`ع` vs `غ`) as anchor to disambiguate `PS *ʕ` vs `PS *ɣ`.
  - Moved `preview_chart.png` legend outside plot (`bbox_to_anchor=(1.02, 1)`) and added adaptive white/dark heatmap text.
- **Meja J — `lab_qiraat_phonology` (`recipes/lab_qiraat_phonology.py`, `src/recipes/registry.ts`):**
  - Expanded classical tribe/region dictionary from 10 to 28 entries (`عقيل`, `قريش`, `كنانة`, `ثقيف`, `خزاعة`, `كلب`, `قضاعة`, `عبد القيس`, `غطفان`, `هوازن`, `سليم`, `أهل العالية`, `أهل مكة`, `أهل المدينة`, `أهل الحرمين`, `تغلب`, `ضبة`, `أهل البادية`) + plural nisbahs (`الحجازيون`, `التميميون`, `الهذليون`) and classical verbal patterns `(?:و|ف)?(?:بعض|عامة)? [KABILA] (?:تقول|يقولون|قال|قرأ|يقرؤون|تميل|تهمز|تبدل|تدغم)`.
  - Enforced `MAX_CUE_PROXIMITY_WORDS = 8` between strict dialectal attribution cues and tribe mentions, rejected empty `attribution_cues`, and added span-level negative patterns (`_mask_negative_spans`) excluding scholar/poet names (`ابن ... الأسدي`, `أبو بكر`, `امرؤ القيس`, `عبيد بن عقيل`, `هذا بكر`) and phonological example phrases (`نحو: شيبان وقيس عيلان`, `مثل: ...`).
  - Synchronized map and heatmap rows (`_get_synced_lahajat_rows`), added `general_lughah` (`لغة عامة`) column, auto-white text on dark cells (`v > 0.5 * vmax`), and color + bubble-size map legends.
- **Tests & Regression:** Expanded `tests/python/test_turats_meja_h_semitic.py` & `tests/python/test_turats_meja_j_qiraat.py` (19/19 `unittest` OK) and verified on 60 pages of *Al-Muhtasab* matan (`book_id=704`: 0% FP on rejected cases, positive extraction on `وقيس تقول: اشترءوا الضلالة` and `عقيل`).

---

## [1.13.4] — 2026-12-13 (Paket 3 Precision & Sampling Hardening: Meja E, F, G & K)

### Fixed
- **Meja G — `lab_nahwu_syntax_profiler` (`recipes/lab_nahwu_syntax_profiler.py`):**
  - Applied `clean_shamela_text()` before Stanza parsing and split passages on single-newline title/poetry boundaries and hemistich separators (`...`, `***`, `===`, `//`).
  - Tightened construction rules: `syart` excludes `إنما` and `إن` + enclitic pronouns (`إنها`/`إنك`/`إنه`, whole & MWT-split) and requires `deprel == "mark"` on `advcl` with `VERB` predicate; `istithna` enforces `upos != "VERB"` for `غير` and excludes `وغير ذلك`/`وغيره`/`غير + ADJ`; `hal` excludes `advcl` with `لـ`/`لأن` *ta'līl* markers, `كان`/sisters predicates, and eulogy formulas (`تعالى`/`عز وجل`); `taqdim` excludes transition phrases (`وبهذا`, `ولهذا`, `وعلى هذا`, `وبعد`, `ومن ثم`) and requires `obl` to head directly on the main `VERB`.
  - Migrated `preview_chart.png` rendering to `plot_utils.ar()` and `save_figure_safely(..., bbox_inches="tight")`.
- **Meja K — `lab_vllm_linguistic_miner` (`recipes/lab_vllm_linguistic_miner.py`, `runner/workers/vllm_batch_worker.py`):**
  - Added proportional `stratified_sample_pages()` across all books and canonical `page_id = f"{book_id}::v{vol}p{page}"` aligned with `[ج / ص]` citations.
  - Added `repetition_penalty=1.1` and `presence_penalty=0.4` to vLLM `SamplingParams` to prevent degenerate repetition loops.
  - Tightened `ilal_nahwiyyah` system prompt with explicit negative examples (dictionary glosses, raw poetry without *ta'līl*, bare rule statements) and strict `awlawiyyah` boundaries, and enforced consistent `confidence` fields across JSON schemas.
  - Added deterministic `postprocess_ilal_items()` to deduplicate `(illah_text, example_quote)` per page and reject `len(illah_text) < 15` or `illah_text == example_quote`.
- **Meja E — `lab_diachronic_lexicon` (`recipes/lab_diachronic_lexicon.py`, `src/recipes/registry.ts`):**
  - Integrated CAMeL Tools `MLEDisambiguator` + `MorphologicalAnalyzer` (`lemma` + `POS` + `root` matching, rejecting function POS) with a strict surface-lemma fallback so prepositions/conjunctions (`بين`/`بأن`) never match `بيان` and distinct roots (`الموجز`/`الموجزة`) never match `مجاز`.
  - Added `skip_frontmatter=True` (default) to exclude modern editor paratext (`مقدمة المحقق`) from *Awwal Isti'mal*, chronological ordering by `death_ah`/`century_h` with loud warnings when missing, and exclusion of `n < 5` (`low_sample_size`) groups from `max_jsd`/`max_cosine_drift` aggregation.
  - Fixed `preview_chart.png` with `plot_utils.ar()` and discrete per-Sense-ID legend (+ gray `#9ca3af` noise `-1`) instead of continuous colorbar.
- **Meja F — `lab_balaghah_rhetoric` (`recipes/lab_balaghah_rhetoric.py`):**
  - Applied `stratified_sample_pages()` so `max_pages` covers all books in the corpus.
  - **Jinas:** Enforced distinct lemma/root via CAMeL Tools + `_is_same_root_inflection_or_plural()` (`كتاب/كتبه`, `الشاعر/الشعر`, `رجالا/رجلا`) and expanded stopwords (`الخ`, `ابو`/`ابي`, etc.).
  - **Saj':** Preserved `ة` vs `ه` distinction in `extract_fashilah_rhyme()`, rejected identical word repetitions (`له / له`), and filtered genealogical/isnād name chains (`بن ...`).
  - **Majaz vLLM:** Updated `MAJAZ_SYSTEM_PROMPT` with Al-Qazwini *'Ilm al-Bayān* definitions, negative examples, and explicit *tasybīh* vs *isti'ārah* rule; added `postprocess_majaz_items()` for automatic *tasybīh* reclassification and per-page phrase deduplication.
  - **Chart:** Rendered absolute bar chart (instead of normalized heatmap) when `groups_count == 1`.
- **Tests:** Added `tests/python/test_paket3_precision_sampling.py` (84 Python `unittest` + 6 Vitest contract tests passing).

---

## [1.13.3] — 2026-12-13 (Paket 2 Recipe Hardening: `lab_tahqiq_stemma`, `lab_text_alignment` & `obsidian_vault_builder`)

### Fixed
- **Meja I — `lab_tahqiq_stemma` (`recipes/lab_tahqiq_stemma.py`):**
  - **Witness Whitelist & System Denylist:** Enforces strict `witness_labels` whitelisting when provided (logging warnings for excluded files) and rejects `ERROR_LOG.txt`, `SUMMARY_FOR_GEMINI.md`, `*.log`, `_*`, and analytic outputs via `_is_denied_witness_file()`.
  - **2-Stage Alignment:** Stage 1 (`align_paragraphs_macro` + `_needleman_wunsch_paragraphs`) aligns witness paragraphs by skeletal *rasm* similarity (`>= 0.45`) with `None` gaps on omitted (*saqṭ*) paragraphs to prevent paragraph-index drift; Stage 2 (`_align_section_multi_witness` + `_subalign_replace_by_rasm`) aligns tokens on *rasm* keys and refines multi-word diff blocks into per-word loci while isolating long *saqṭ* spans.
  - **Strict Philological Classification & Markup Preprocessor:** `preprocess_witness_markup()` applies `corpus_utils.clean_shamela_text()`, extracts `Page N` markers to margin metadata, and normalizes `<br>`/`<sup>` tags. `classify_variant()` ignores `Page N`/non-Arabic metadata, guarantees `rasm(base) == rasm(witness)` classifies as `tashif` (never `taqdim_wa_takhir`), and restricts `taqdim_wa_takhir` to exact multi-word permutations (`>= 2` tokens).
  - **Stemma, Typst, Chart & Summary:** Excludes structural/metadata markers from stemma distance matrix; formats `#footnote[...]` with standard *taḥqīq* lemma (`بدل «...»`); converts `<br>`/`<sup>` to `#linebreak()`/`#super[...]` and wraps URLs/Latin in `#text(dir: ltr)[...]` in Typst; replaces tofu-prone chart symbols with `plot_utils.ar()` labels; caps `SUMMARY_FOR_GEMINI.md` sample lines at 220 chars.
- **Intertextuality — `lab_text_alignment` (`recipes/lab_text_alignment.py`):**
  - Added `split_into_paragraph_windows()` (120-word sliding windows with 30-word overlap) in `load_multibook_corpus()` and lowered `DEFAULT_MIN_SEMANTIC_SIM` to `0.72` for cross-book paraphrase detection.
  - Always computes actual cosine `semantic_sim` for Stage 1 MinHash pairs instead of leaving `0.0`.
  - Added horizontal grouped bar chart (`Jaccard` vs `Semantic Sim`) fallback for 1–5 aligned pairs using `plot_utils.ar()` and `save_figure_safely()`.
- **Obsidian Vault Builder (`recipes/obsidian_vault_builder.py`, `runner/obsidian_ingest.py`, `runner/obsidian_semantics.py`, `runner/obsidian_render.py`):**
  - Expanded `_ARABIC_CHAPTER_HEADING_RE` to capture `^(باب|فصل|كتاب|مقدمة|المسألة|مسألة|مبحث|تنبيه|فائدة|خاتمة)\b`.
  - Added `sanitize_turats_title()` and updated `sanitize_obsidian_slug()` to strip Arabic-Indic footnote digits (`[\u0660-\u0669]+`) and punctuation (`[:؟.،]+`).
  - Added Turats boilerplate stopwords (`الله`, `تعالى`, `رحمه`, `صلى`, `عليه`, `وسلم`, `قال`, `قوله`, `بيتا`, `باب`, `فصل`) to c-TF-IDF theme naming, raised default `min_link_sim` to `0.72`, added `cssclasses: ["colab-hub-rtl"]` to `00_Peta_Utama.md`, `02_Peta_Tema/*.md`, and `_Peta_*.md`, and migrated `_generate_preview_chart()` to `plot_utils.ar()` & `save_figure_safely()`.
- **Tests:** Added `tests/python/test_paket2_recipe_fixes.py` (including a 3-witness synthetic `lab_tahqiq_stemma` benchmark with 2–3 middle *saqṭ* paragraphs and 50 *taṣḥīf* words achieving 100% recall, 0 alignment drift, and 0 ghost witnesses).

---

## [1.13.2] — 2026-12-13 (Shared Infrastructure Hardening: `merge_corpora`, Corpus Preprocessing, RTL Plotting & Runtime Bottlenecks)

### Added
- **Shared Corpus Preprocessing & Sampling (`runner/corpus_utils.py`, `runner/corpus_loader.py`):**
  - `clean_shamela_text(text)` strips Arabic-Indic footnote digits attached to Arabic letters/harakat (`(?<=[\u0600-\u065F\u066A-\u06FF])[\u0660-\u0669]+`) without corrupting standalone multi-digit Arabic numbers (e.g. `٥١٦`), and normalizes whitespace/zero-width artifacts.
  - `filter_frontmatter_pages()` and `load_corpus_records(..., skip_frontmatter=True)` filter leading modern editor paratext (`مقدمة المحقق`, `مقدمة عامة`, `تصدير`, `ترجمة المؤلف`, etc.) per book with an all-frontmatter safety guard.
  - `stratified_sample_pages(records, max_pages, group_key="book_id")` performs deterministic round-robin stratified sampling across books so later books are never truncated to 0 pages.
  - `find_local_hf_model_cache()` detects populated local HuggingFace/SentenceTransformer model directories before pulling `.tar.zst` bundles from Google Drive.
- **Centralized Arabic RTL Plotting (`runner/plot_utils.py`):**
  - `ar(text, max_len=None)` truncates logical text first (with `...`) before applying `arabic_reshaper.reshape()` and `bidi.algorithm.get_display()`.
  - `configure_arabic_matplotlib()` configures local `Amiri` with `DejaVu Sans` fallback (`rcParams['font.sans-serif'] = ['Amiri', 'DejaVu Sans']`) without external webfont downloads.
  - `log_plot_failure()` and `save_figure_safely()` log full tracebacks to `stderr`/`report_progress` and never emit silent 1x1 placeholder PNGs.

### Fixed
- **Fan-In `merge_corpora` & Drive Input Deduplication (`recipes/merge_corpora.py`, `runner/drive_io.py`, `runner/colab_runner.py`, `src/do/pipeline.ts`, `src/do/orchestrator.ts`, `src/recipes/registry.ts`):**
  - Added `ingest_markdown_or_text_file()` adapter for standalone `.md`/`.txt`/`.markdown`/`.ara1` files in `drive_inputs` (splitting by page markers, Markdown headings, or paragraphs with `book_id` from frontmatter/filename).
  - Tracked per-source record counts via `.drive_sources.json` and `source_XX/`: logs explicit warnings in `SUMMARY_FOR_GEMINI.md` and `index_manifest.json` when any source yields 0 records, and raises `ValueError` when `strict_sources: true` (or total records == 0).
  - Preserved `author`, `death_ah`, and `century_h` across sidecar manifests and duplicate records without overwriting valid metadata with `null` or `""`.
  - Ignored `partial_*.jsonl` in directories that already contain `corpus.jsonl`, and deduplicated `[drive_input, *drive_inputs]` across TypeScript and Python before downloading.
- **Explicit `cpu` Profile Respect (`src/do/runtime_pool.ts`):**
  - Prevented jobs with `_explicit_gpu_profile: true` and `gpu_profile: "cpu"`/`"cpu_highram"` from being diverted onto locked or standalone unlocked GPU runtimes unless `only_existing_locked: true` or sharing an unlocked GPU with a waiting downstream GPU stage.
- **Runtime Bottlenecks & Bootstrap (`recipes/lab_text_alignment.py`, `recipes/lab_diachronic_lexicon.py`, `runner/reporting.py`, `src/colab/bootstrap.ts`):**
  - `lab_text_alignment.py` checks `find_local_hf_model_cache()` before downloading `lab_meja_a_hf.tar.zst` from Drive and removes the 1x1 PNG placeholder fallback.
  - `reporting.py` disables external webfont downloads by default (`allow_download=False`), enforces a 60-second timeout on `render_report_pdf(..., timeout_sec=60.0)`, and `lab_diachronic_lexicon.py` logs `chart_savefig` and `pdf_render` timings separately.
  - Added `runner/corpus_utils.py` and `runner/plot_utils.py` to `src/colab/bootstrap.ts`.
- **Tests:** Added `tests/python/test_shared_infra_fixes.py` and updated `tests/persistent_runtime.test.ts`, `tests/colab_bootstrap.test.ts`, and `tests/python/test_turats_batch_a.py` (254 Python `unittest` + 150 Vitest passing).

---

## [1.13.1] — 2026-12-13 (Fix `custom_script` `/tmp/job_input/` & `/tmp/job_output/` Path Contract)

### Fixed
- **Canonical `/tmp/job_input/` & `/tmp/job_output/` Path Contract (`runner/colab_runner.py`, `recipes/custom_script.py`, `src/recipes/registry.ts`):**
  - Bound `<work_root>/job_input` and `<work_root>/job_output` symlinks to per-job `input_dir`/`output_dir` in `colab_runner.py` (with automatic fallback directory sync before summary/upload and cleanup on teardown), fixing silent upload loss when scripts wrote directly to `/tmp/job_output/` instead of `$JOB_OUTPUT_DIR`.
  - Updated `recipes/custom_script.py` to bind canonical `/tmp/job_input` & `/tmp/job_output` (symlink with copy fallback), sync `/tmp/job_output/` into `ctx.output_dir` before checking/generating `SUMMARY_FOR_GEMINI.md`, list output files recursively (`rglob("*")`) in both `custom_script.py` and `colab_runner.py::_cap_summary_file`, and export `JOB_INPUT_FILE` when `drive_input` resolves to a single file while keeping `/tmp/job_input/` and `JOB_INPUT_DIR` consistent for both single files and folders.
  - Updated `list_capabilities` (`src/recipes/registry.ts`), `docs/RECIPES.md`, `docs/USAGE.md`, `README.md`, and `README.id.md` to document the `/tmp/job_input/`, `/tmp/job_output/`, `JOB_INPUT_DIR`, `JOB_INPUT_FILE`, and `JOB_OUTPUT_DIR` contract.
  - Added regression tests in `tests/python/test_recipes.py` and `tests/python/test_colab_runner.py`.

---

## [1.13.0] — 2026-12-13 (Drive Cache Manager MCP Tools & Optional Non-Blocking Daily CU Alert)

### Added
- **Drive Cache Manager MCP Tools (`src/drive/client.ts`, `src/mcp/handler.ts`, `src/do/orchestrator.ts`):**
  - **`list_caches`:** Lists cached `.tar.zst` archives, fine-tune adapters, and index caches inside `Drive:/Colab-Hub/models/` (and optionally `corpora/` via `area: 'models' | 'corpora' | 'all'`, default `'models'`), with optional case-insensitive `pattern` substring filter, returning `name`, `drive_id`, `size_mb`, `modified_time`, and total `total_mb` / `total_gb` used.
  - **`prune_caches`:** Safely moves targeted cache files/folders inside `Drive:/Colab-Hub/models/` (matched by `drive_id` or exact filename) to Google Drive Trash via `PATCH { trashed: true }` (never permanent delete), returning total `freed_mb` / `freed_gb`. Defaults to `dry_run: true` and strictly requires `confirm_delete: true` when `dry_run: false`. Enforces fail-closed path-traversal checks and parent folder ID verification so nothing outside `Colab-Hub/models/` can ever be trashed.
  - Extended `DriveClient` with paginated `listAllFolderChildren()`, `trashDriveFile()`, and `parents` metadata retrieval in `getDriveFileMeta()`.
- **Optional Non-Blocking Daily CU Alert (`src/do/compute_prefs.ts`, `src/do/cu_ledger.ts`, `src/do/notifications.ts`):**
  - Added optional `daily_cu_alert_threshold` preference (default `null` / completely disabled). When configured to a positive number via compute prefs, `maybeSendDailyCuAlert()` sends at most 1 informational Telegram notification per UTC day when daily estimated CU usage exceeds the threshold, without blocking jobs or shutting down active GPU runtimes.
  - Added `used_today_cu` and `daily_cu_alert_threshold` to `CuUsageSummary` and wired `maybeSendDailyCuAlert()` into `runTelegramAndRemindersStep()`.
- **Tests & Docs:**
  - Added `tests/cache_manager.test.ts` covering `list_caches`, `prune_caches` (`dry_run`, `confirm_delete` guard, Drive Trash execution, path traversal & parent-folder protection), and non-blocking `cu_ledger` daily alert behavior; updated `tests/contract_recipes.test.ts`, `tests/orchestrator_mcp.test.ts`, and `tests/compute_prefs.test.ts`.
  - Updated `docs/MCP_API.md`, `README.md`, `README.id.md`, and `CHANGELOG.md`.

---

## [1.12.0] — 2026-12-13 (Zone 3 Turats Meja J: Qirāʾāt Acoustic Phonology & Classical Lahajāt Cartography)

### Added
- **Meja J — `lab_qiraat_phonology` (`recipes/lab_qiraat_phonology.py`, `recipes/constraints/lab_qiraat_phonology.txt`):**
  - **Path A (`audio_qiraat`) — Qirāʾāt Acoustic Phonology:** Shares pinned audio constraints (`praat-parselmouth`, `librosa`, `soundfile`, `transformers` Wav2Vec2-XLSR-Arabic) with Meja B (`lab_acoustic_phonetics`) plus a deterministic pure-NumPy LPC/RMS fallback for lightweight CI. Extracts F0 and F1/F2/F3 formants, classifies *fatḥ* vs *taqlīl* (*imālah ṣughrā*) vs *imālah kubrā* with inter-riwāyah ΔF1/ΔF2 shifts in Hz and Bark, normalizes *madd* durations into harakat (`duration_ms / reference_harakah_ms`) with automatic per-qāriʾ *ḥadr*/*tadwīr*/*taḥqīq* tempo calibration to verify 2 / 4 / 5 / 6 harakat ratios, and exports `qiraat_acoustics.parquet` and multi-tier Praat `*.TextGrid` files (`segments`, `imalah_class`, `madd_harakat`).
  - **Path B (`text_lahajat`) — Classical Lahajāt Cartography:** Scans classical grammar, tafsīr, and qirāʾāt corpora (`corpus.jsonl` / `book_*.md`) via `runner/corpus_loader.py` & `runner/arabic_text.py` to extract tribal dialect attributions across 10 default classical tribes (`حجاز`, `تميم`, `هذيل`, `طيئ`, `أسد`, `قيس`, `ربيعة`, `يمن`, `أزد`, `بكر`) and 9 phonological/morphological phenomena (*imālah*, *taḥqīq/tashīl al-hamz*, *ʿanʿanah*, *kaskasah*, *kashkashah*, *ṭamṭamāniyyah*, *fakhfakhah*, *istibdāl*, *idghām*) with verbatim `[الكتاب، ج / ص]` citations, exporting `lahajat_extractions.jsonl`, `lahajat_matrix.parquet`, and a self-contained `matplotlib` schematic Arabian Peninsula dialect map (no external shapefile downloads).
  - **Unified Reporting:** Generates `phonology_summary.json`, RTL-safe `preview_chart.png` (≤ 256 KB), `report.pdf`, and `SUMMARY_FOR_GEMINI.md` across `audio_qiraat`, `text_lahajat`, and `both` modes.
- **Registry, Validator, Orchestrator, Corpus Loader & Telegram (`src/`, `runner/`):**
  - Registered `lab_qiraat_phonology` in `src/recipes/registry.ts` (zone `'turats'`, `default_gpu_profile: 't4'`, `recommended_profiles: ['t4', 't4_highmem', 'l4', 'l4_highmem', 'cpu']`), added parameter validation in `src/recipes/validator.ts`, added to `OPPORTUNISTIC_HF_TOKEN_RECIPES` in `src/do/orchestrator.ts`, excluded `qiraat_acoustics.parquet`, `lahajat_matrix.parquet`, and `lahajat_extractions.jsonl` in `runner/corpus_loader.py`, and updated `/turats` in `src/telegram/webhook.ts` with Meja J (`🎙️ Fonologi Qirāʾāt & Lahajāt`).
- **Tests:** Added `tests/python/test_turats_meja_j_qiraat.py` (synthetic formant WAVs testing *imālah* shift detection & *madd* 2/4/5/6 harakat ratios without heavy CI models, plus *Kitāb Sībawayh*/*al-Khaṣāʾiṣ* *lahajāt* extraction with citations and `mode: "both"`) and updated TypeScript contract/registry/validator/Telegram tests.

---

## [1.11.0] — 2026-12-13 (Zone 3 Turats Meja I: Manuscript Collation, Taḥqīq Variant Classification & Stemma Codicum)

### Added
- **Meja I — `lab_tahqiq_stemma` (`recipes/lab_tahqiq_stemma.py`, `recipes/constraints/lab_tahqiq_stemma.txt`):**
  - **Multi-Witness Ingestion & Anchor-Based Collation:** Ingests 2–15 manuscript witnesses (`.md`, `.txt`, `.jsonl` including direct `ocr_pdf_to_drive` Kraken/Surya outputs) with automatic Arabic sigla (`أ`, `ب`, `ج`, ...) or explicit `witness_labels`, selectable `base_witness` (*al-umm*), configurable `normalize_orthography` (ignoring hamzah/alif maqsurah/harakat during alignment while preserving raw surface forms in footnotes), optional contextual OCR cleanup via `/tmp/venv_vllm` (`enable_llm_ocr_cleanup`), and a deterministic anchor-based multi-sequence alignment engine (`difflib` + monotonic anchor splitting per paragraph) for fast, exact collation across hundreds of pages.
  - **Arabic Philological Variant Classifier:** Deterministic dotless-*rasm* engine classifying `tashif` (تصحيف — identical rasm, differing dots e.g. `نبت`/`بنت`/`ثبت`), `tahrif` (تحريف — rasm edit distance ≤ 2), `saqt` (سقط — omission with `homoeoteleuton` / *intiqāl al-naẓar* detection), `ziyadah` (زيادة — addition), and `ibdal_taqdim` (إبدال/تقديم وتأخير — transposition or lexical substitution).
  - **Stemma Codicum & Apparatus Criticus:** Builds a weighted parsimony/Jaccard distance matrix (upweighting shared *saqṭ* and *ziyādah* over polygenetic *taṣḥīf*), reconstructs Neighbor-Joining / UPGMA phylogenetic trees (`stemma.nwk`, `stemma.graphml`, `stemma_metrics.json`), and exports `collation_table.parquet`, `variants.jsonl`, `critical_edition.md`, `critical_edition.typ` (Typst RTL ready for `publish_document`), optional `critical_edition.tex`, RTL-safe 2-panel `preview_chart.png` (≤ 256 KB), `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Registry, Validator, GPU Guard, Bootstrap & Telegram (`src/`, `runner/`):**
  - Registered `lab_tahqiq_stemma` in `src/recipes/registry.ts` (default `cpu`, recommended `['cpu', 'cpu_highram', 't4', 'l4', 'a100']`), added validation & conditional `l4`/`a100` enforcement when `enable_llm_ocr_cleanup: true` in `src/recipes/validator.ts` & `src/do/compute_prefs.ts`, wired `vllm_batch_worker.py` in `src/colab/bootstrap.ts`, added to `OPPORTUNISTIC_HF_TOKEN_RECIPES` in `src/do/orchestrator.ts`, excluded `collation_table.parquet` & `variants.jsonl` in `runner/corpus_loader.py`, and added Meja I (`📜 Kolasi & Stemma Taḥqīq`) to `/turats` in `src/telegram/webhook.ts`.
- **Tests:** Added `tests/python/test_turats_meja_i_tahqiq.py` (4-witness synthetic corpus verifying *taṣḥīf*, *taḥrīf*, *saqṭ*/*homoeoteleuton*, *ziyādah*, *stemma* topology, and `.typ` output) plus TypeScript contract/validator/registry/Telegram test coverage.

---

## [1.10.0] — 2026-12-13 (Zone 3 Turats Meja H: Comparative Semitic Philology & Ishtiqaaq Akbar Statistical Lab)

### Added
- **Meja H — `lab_comparative_semitic` (`recipes/lab_comparative_semitic.py`, `recipes/constraints/lab_comparative_semitic.txt`):**
  - **Jalur A (`cognate_alignment`):** Loads cognate tables from `drive_input` (CSV/TSV with explicit `sep="\t"` & quoted-field handling, Parquet, JSONL) or projects target Arabic roots via Proto-Semitic correspondences (`ar`, `he`, `syc`, `gez`, `akk`, `uga`). Computes Needleman-Wunsch alignment weighted by articulatory IPA features (deterministic built-in Semitic feature vectors + optional `panphon` verification) and detects regular Proto-Semitic sound laws (`ث/ذ/ظ/ض/ش`).
  - **Jalur B (`ishtiqaaq_akbar`):** Generates all unique permutations of each 3-letter target Arabic root (up to 6), extracts contextual definitions/passages via shared `runner/corpus_loader.py` & `runner/arabic_text.py`, computes permutation centroid embeddings (`BAAI/bge-m3` in isolated GPU uv venv reusing Drive cache `lab_meja_a_hf`, with deterministic TF-IDF fallback on CPU smoke tests), and runs `n_permutations` (100–5000) Monte Carlo random root-cluster trials for empirical *p*-value, z-score, and Cohen's *d* effect size.
  - **Artifacts:** Exports `cognate_matrix.parquet`, `semitic_analysis.json`, `ishtiqaaq_stats.parquet` (with `[الكتاب، ج / ص]` citations), RTL-safe 2-panel `preview_chart.png` (≤ 256 KB), `report.pdf`, and `SUMMARY_FOR_GEMINI.md` with statistical p-value table.
- **Registry, Validator, Bootstrap, Cache Exclusion & Telegram (`src/`, `runner/`):**
  - Registered `lab_comparative_semitic` in `src/recipes/registry.ts`, added strict validation in `src/recipes/validator.ts`, added to `OPPORTUNISTIC_HF_TOKEN_RECIPES` in `src/do/orchestrator.ts`, ensured `runner/arabic_text.py` download in `src/colab/bootstrap.ts`, excluded `cognate_matrix.parquet` & `ishtiqaaq_stats.parquet` from `ANALYTIC_PARQUET_EXCLUSIONS` in `runner/corpus_loader.py`, and added Meja H (`🧬 Komparasi Semitik`) to `/turats` in `src/telegram/webhook.ts`.
- **Tests:** Added `tests/python/test_turats_meja_h_semitic.py` plus contract and validator coverage in `tests/contract_recipes.test.ts`, `tests/validator_pipeline.test.ts`, `tests/crypto_registry.test.ts`, `tests/telegram.test.ts`, and `tests/colab_bootstrap.test.ts`.

---

## [1.9.0] — 2026-12-13 (10-Recipe Turats & Obsidian L4 Audit Hardening, Shared Cache Idempotency & Locked-Runtime Guard)

### Added & Hardened (Shared Infrastructure — S1–S5 & Locked Guard)
- **Idempotent `.tar.zst` Cache Sync & Unified HF Cache (`runner/drive_io.py`, `runner/colab_runner.py`, `runner/uv_env.py`):**
  - Added `.colab_hub_cache_<bundle>.json` local markers + payload verification in `sync_cache_bundle()` (`cache_hit_local` / `cache_hit_drive` / `cache_miss`) and `.colab_hub_uv_sig.json` in `uv_env.py` to skip redundant 6–15 minute re-extractions and `uv pip install` runs on reused runtimes.
  - Unified `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TRANSFORMERS_CACHE`, `SENTENCE_TRANSFORMERS_HOME`, and `CAMEL_TOOLS_DATA` in `colab_runner.py`, plus `RecipeContext.log_stage()` stage observability logs.
- **Shared Arabic Preprocessing & Shamela Metadata (`runner/arabic_text.py`, `runner/corpus_loader.py`, `recipes/shamela_bulk_export.py`):**
  - Added `runner/arabic_text.py` (`strip_tashkil`, `strip_tashkil_with_offsets`, `project_span_to_original`, `normalize_arabic_orthography`, `normalize_for_lexical_matching`).
  - Added sidecar manifest/metadata loading in `corpus_loader.py` and `books` SQLite extraction in `shamela_bulk_export.py` to propagate `book_title`, `author`, `death_ah`, `century_h`, and `juz`.
- **Arabic RTL Chart Shaping & 256 KiB MCP Image Preview (`runner/reporting.py`, `src/drive/client.ts`):**
  - Raised `readDriveFileSlice()` internal cap from 64 KiB to 256 KiB (`262_145` bytes) so `read_drive_artifact(as_image=true)` reads PNGs `<= 256 KB` intact without truncation while keeping text reads capped at 64 KiB.
  - Added cached Arabic font resolution (`configure_matplotlib_arabic_font()`, `/tmp/lab_cache/fonts`) and Pillow palette optimization (`MAX_PREVIEW_CHART_BYTES = 200_000`, `TARGET_COMPACT_CHART_BYTES = 58_000`).
- **Watchdog Queue-Wait Fix, Bootstrap Retry, Parallel Uploads & Temp Checkpoint Cleanup (`src/do/orchestrator.ts`, `runner/drive_io.py`):**
  - Anchored startup watchdog to `started_at ?? provision_started_at ?? created_at` and reset `started_at`/`last_heartbeat_at` on `starting` so queued jobs never suffer premature `401 JobRevokedError`; added 1× in-place retry on bootstrap `executeCode` timeout.
  - Parallelized `upload_dir_to_folder()` with thread-safe `ensure_token()` and excluded temporary checkpoint artifacts (`_checkpoint.json`, `partial_*`, `*_ckpt.jsonl`, `_checkpoints/`) from `upload_output_dir()`.
- **Strict Locked-Runtime Submission Guard (`src/mcp/handler.ts`, `src/recipes/validator.ts`, `src/do/orchestrator.ts`, `tests/locked_only_guard.test.ts`):**
  - Added optional `only_existing_locked: boolean` to `submit_colab_job` so jobs can strictly require an already-idle locked GPU runtime and never provision a new Colab VM.

### Fixed (Per-Recipe P0 / P1 / P2 Quality Hardening)
- **`lab_nahwu_syntax_profiler` (P0):** Strip tashkil before Stanza PADT with `feats`/`start_char`/`end_char` capture; tightened `istithna`, `hal`, `syart` (including `ولو`/`فإن`/`وإذا`), and `taqdim` detectors; comma-balanced sentence splitting & per-book dedup.
- **`lab_turats_network` (P0):** Strip tashkil before CAMeLBERT NER with exact offset projection + `min_ner_score = 0.72`; pronoun/verb/clause blacklist, proclitic/kunyah normalization (`أبا`/`أبي` → `أبو`), span-merging `resolve_passage_entities()`, symmetric co-occurrence edges for PageRank/betweenness, word-boundary Obsidian KWIC excerpts, and new `min_mentions` & `drop_singletons` params (registered in `src/recipes/registry.ts`).
- **`lab_diachronic_lexicon` (P0):** Fixed `build_root_regex` for hollow/4-letter masdar roots (`بيان` → `بين`, eliminating `بنيان` false positives), chronological ordering via `death_ah`/`century_h` with `chronological_order_verified`, separated `total_count`/`clustered_count`/`noise_count` + `low_sample_size`, adaptive UMAP `n_neighbors`, and small-sample cosine K-means fallback.
- **`lab_tashkil_pipeline` (P0):** Implemented `align_harakat_onto_original()` projecting only harakat (`064B–065F`, `0670`) onto original base letters (0 base-letter mutations, preserved `\n` and punctuation spacing, word-level `preserve_existing_harakat`), GPU-enabled line-by-line `_run_camel`, and post-completion Drive/local cleanup of `partial_tashkil.jsonl`.
- **`lab_morphology_semantics` (P0):** Added `normalize_target_root_variants()` (`بيان` → `بين`/`ب.ي.ن`), filtered stopwords & function POS from Top Morphological Roots, explicit `use_gpu` + `disambiguator_device` logging, and propagated `book_id`/`book_title`/`author`/`death_ah`/`juz`/`page` into `results.parquet`.
- **`lab_vllm_linguistic_miner` (P1):** Constrained `bahr_hint` to the 16 canonical Arabic meters enum + `null` with deterministic post-sanitization, made `witness_phrase`/`grammatical_point` optional (`null`), rejected fictional Maqamat narrators (`الحارث بن همام`/`عيسى بن هشام`) from `poet_name` with *marfu'* normalization and hemistich length-balance validation, and replaced truncated JSON dumps in `SUMMARY_FOR_GEMINI.md` with structured fields.
- **`lab_arudh_stylometry` (P1):** Added *majzu'*/*masytur* meter templates and `apply_qasidah_voting()`, fixed *kitabah 'arudhiyyah* (proclitic + `ال`, *syaddah* + *tanwin* order, `ALIF_MAHDZUFAH_MAP`, anti-`000`), fixed vocalized *rawi* extraction + `غير محدد` confidence threshold (`0.55`), sorted `top_function_words` descending, and documented `N=2` chunk-level Cosine Delta scope, `feature_composition`, and `pca` skip status.
- **`lab_text_alignment` (P1):** Unified full lexical normalization via `arabic_text.normalize_for_lexical_matching()`, added CSLS hubness mitigation + `max_pairs_per_passage` cap (default `5`), calibrated `DEFAULT_MIN_SEMANTIC_SIM = 0.78`, exposed `match_mode: "or" | "and"` (registered in `src/recipes/registry.ts`), added Maqamah/sentence-boundary chunking, clamped chart X-axis `>= 0.0` with threshold line, and added `target_text` snippets + `combined_score` to `SUMMARY_FOR_GEMINI.md`.
- **`obsidian_vault_builder` (`runner/obsidian_{ingest,semantics,render}.py`, P1):** Added Arabic Maqamah/chapter heading detection + sentence-boundary snapping, book-wise mean-centering & `min_cluster_size >= 2` for cross-book themes, Arabic c-TF-IDF theme naming, `book_title` link labels, medoid Canvas nodes, `unicode-bidi: plaintext` RTL CSS, and Cross-Book Link Matrix preview chart.
- **`query_semantic_index` (P2):** Applied `strip_tashkil()` consistently before `bge-reranker-v2-m3` scoring (preserving original vocalized text in outputs), fixed multi-line Markdown blockquotes (`> ` per line), and compacted `grouped_by_book` to `doc_index` references without duplicating full passage text.
- **Tests:** Added `tests/phase1_shared_fixes.test.ts`, `tests/locked_only_guard.test.ts`, `tests/python/test_phase1_shared_fixes.py`, `tests/python/test_phase2_p0_fixes.py`, and `tests/python/test_phase2_p1_p2_fixes.py` (**360 automated tests:** 137 Vitest + 223 Python `unittest`).

---

## [1.8.1] — 2026-12-13 (HyperFrames Timeline Duration & Segment Bounds Fix)

### Fixed
- **HyperFrames Segment Range Over-Estimation (`recipes/hyperframes_render.py`, `COLAB-HUB-RUNNER-8` / `COLAB-HUB-CLOUDFLARE-F`):**
  - Replaced cross-tag regex duration estimation (`max(durs) + max(starts)`) in `_estimate_project_timeline()` with `_HyperFramesTimelineParser` (`html.parser.HTMLParser`) evaluating `data-start + data-duration` per element. Previously, root `data-duration` was added to child `data-start`, inflating estimated duration past the compiled film length and causing out-of-range tail segments to fail (`holds no frame`).
  - Added authoritative duration priority in `_estimate_project_timeline()`: `hyperframes check --json` (`duration` or `frames / fps`) → root `data-composition-id` `data-duration` in `index.html` → per-element max in `index.html` → `timings.json` → `compositions/*.html` → `60.0s` fallback.
  - Wired `check_report` into `_estimate_project_timeline()` in `_run_render_mp4_stage()`, and guarded `_build_render_segments()` to merge sub-frame tail remainders (`< 0.05s`) into the previous segment instead of emitting empty segments.
  - Added regression unit tests in `tests/python/test_hyperframes_render.py`.

---

## [1.8.0] — 2026-12-13 (Zone 1 Media: HyperFrames Long-Form Video Production Pipeline & FireRedTTS3 2-Stage Architecture)

### Added
- **Node.js + HyperFrames + Chromium Cache Manager (`runner/node_env.py`):**
  - Bootstraps Node.js `22.23.4`, pinned `hyperframes@0.10.18`, `chrome-headless-shell`, and Ubuntu 24.04 shared libraries into `/tmp/hyperframes_env` with atomic Drive `.tar.zst` caching (`hyperframes_env.tar.zst`).
- **Isolated FireRedTTS3 Worker (`runner/workers/fireredtts3_worker.py`):**
  - Dedicated subprocess worker guaranteeing 100% CUDA VRAM release (0% usage) before ASR transcription or Chromium rendering on `t4_highmem` (16 GB VRAM) and `l4` (24 GB VRAM).
  - Automatic GPU compute-capability guard: patches upstream hardcoded `flash_attention_2` + `bfloat16` to `sdpa` + `float16` on Turing GPUs (`sm_75` / T4) while preserving `bf16` + `flash_attention_2` on Ampere/Ada/Hopper (`sm_80+`).
  - Enforces `Base` variant + reference audio cloning for Indonesian (`id`) and Arabic (`ar`), while supporting `Instruct` voice design for English (`en`).
- **Zone 1 Recipe `hyperframes_render` (`recipes/hyperframes_render.py`, `recipes/constraints/hyperframes_render.txt`):**
  - Supports `drive_bundle` and `template_manifest` project sources across 3 sequential modes: `audio_only` (Stage 0), `snapshot_qa` (Stage 1a, compressed contact sheet `preview_chart.png <= 256 KB`), and `render_mp4` (Stage 1b, segmented chunking with `checkpoint_yield` soft-slice, FFmpeg concat/mux, and `ffprobe` verification).
  - Enforces Strict Output-Dir Verification (fail-fast) so jobs never mark `completed` with only `SUMMARY_FOR_GEMINI.md`.
- **First-Class Drive Trees & Warm Caches (`runner/drive_io.py`, `recipes/bootstrap_hub.py`):**
  - Added `ensure_assets_tree()`, `ensure_video_project_dirs(project_id)`, and `sync_assets_dir()` for `Drive:/Colab-Hub/assets/` and `Drive:/Colab-Hub/video_projects/<project_id>/`.
  - Added `hyperframes_env`, `tts_fireredtts3`, and `musicgen_small` to `WARM_CACHE_SPECS` in `bootstrap_hub.py`.
- **Worker Registry, Validator, GPU Guard, Telegram Label & MCP Image Preview (`src/`):**
  - Registered `hyperframes_render` (25/25 runnable recipes) in `src/recipes/registry.ts`, strict validation in `src/recipes/validator.ts`, conditional bootstrap downloads in `src/colab/bootstrap.ts`, CUDA-only guard for FireRedTTS3 in `src/do/compute_prefs.ts`, opportunistic HF allowlist in `src/do/orchestrator.ts`, and Telegram label `🎬 Render Video HyperFrames` in `src/telegram/webhook.ts`.
  - Added optional `as_image?: boolean` to `read_drive_artifact` (`src/do/orchestrator.ts`, `src/mcp/handler.ts`) with a strict `<= 256 KB` pre-fetch size guard, chunked Base64 encoding, and zero duplication into `structuredContent` to keep Cloudflare Worker CPU `< 10ms`.
- **Starter Template & Tests (`assets/templates/roblox_3d/`, `tests/`):**
  - Added procedural 3D starter template `assets/templates/roblox_3d/` and comprehensive TypeScript + Python unit tests (`tests/python/test_hyperframes_render.py`, `tests/validator_pipeline.test.ts`, `tests/colab_bootstrap.test.ts`, `tests/orchestrator_mcp.test.ts`, `tests/crypto_registry.test.ts`).

---

## [1.7.0] — 2026-12-09 (Zone 3 Turats Meja K & Meja F: Isolated vLLM Linguistic Miner & Hybrid Balaghah/Badi' Rhetoric Lab)

### Added
- **Isolated vLLM Venv, Constraints & Worker (`recipes/constraints/vllm.txt`, `runner/workers/vllm_batch_worker.py`, `runner/uv_env.py`, `recipes/bootstrap_hub.py`, `src/colab/bootstrap.ts`):**
  - Added isolated `/tmp/venv_vllm` provisioning via `ensure_vllm_venv()` (`system_site_packages=False`) with atomic `.tar.zst` Drive cache support (`warm_caches: ["vllm_env"]` in `bootstrap_hub.py`).
  - Built `runner/workers/vllm_batch_worker.py` supporting guided/structured JSON schema decoding, automatic GPU VRAM tier detection (L4 24GB -> `Qwen/Qwen2.5-14B-Instruct-AWQ`, A100 40/80GB -> `Qwen/Qwen2.5-32B-Instruct-AWQ`, T4 16GB -> `Qwen/Qwen2.5-7B-Instruct-AWQ`), and 50-page incremental Drive checkpointing via `@@COLAB_HUB_EVENT`.
- **Meja K — `lab_vllm_linguistic_miner` (`recipes/lab_vllm_linguistic_miner.py`):**
  - Structured batch extractor for `ilal_nahwiyyah`, `syawahid_syiriyyah`, `speech_acts`, and validated `custom_schema` presets with optional `custom_instruction` and `max_pages`.
  - Exports `extractions.jsonl`, `extractions.parquet`, `miner_stats.json`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Meja F — `lab_balaghah_rhetoric` (`recipes/lab_balaghah_rhetoric.py`):**
  - Hybrid 2-layer engine: (a) deterministic-phonological *saj'* density, *jinas tamm/naqis/qalb*, *tibaq (ijab/salb) & muqabalah* (classical Arabic antonym lexicon + semantic axis projection), and *matbu'* vs *masnu'* stylistic scores; (b) optional neural *majaz* stage (`enable_majaz_llm`) invoking `/tmp/venv_vllm` for *isti'arah*, *tasybih*, and *kinayah*.
  - Exports `rhetoric_profile.parquet`, `rhetoric_examples.jsonl`, 2-panel heatmap & *matbu'*/*masnu'* `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Contracts, HF Allowlist & Tests (`src/recipes/registry.ts`, `src/recipes/validator.ts`, `src/do/orchestrator.ts`, `tests/python/test_turats_vllm_balaghah.py`):**
  - Registered both recipes, added strict validator rules, added both to `OPPORTUNISTIC_HF_TOKEN_RECIPES`, and added comprehensive Python unit tests covering classical Arabic *saj'*, *jinas*, *tibaq/muqabalah*, JSON schema validation, and mocked `uv_env` + `vllm_batch_worker` subprocess execution.

---

## [1.6.0] — 2026-12-07 (Zone 3 Turats Meja E & Meja G: Diachronic Word Sense Induction & Nahwu UD Syntax Profiler)

### Added
- **Meja E — `lab_diachronic_lexicon` (`recipes/lab_diachronic_lexicon.py`):**
  - Token-level contextual embedding extraction (mean of last 4 transformer hidden layers) with `CAMeL-Lab/bert-base-arabic-camelbert-ca` reusing `lab_meja_a_hf` and `camel_data_bert` Drive caches from `lab_morphology_semantics.py`.
  - Arabic root/lemma morphological matcher, `UMAP` 2D reduction (with deterministic PCA/SVD fallback), `HDBSCAN` word sense induction (with safe small-sample / all-noise fallback), inter-group base-2 **Jensen-Shannon Divergence (JSD)** & **Cosine Drift** (`group_by: "century" | "book" | "region"`), and chronological ***awwal isti'mal*** recording with `[ج / ص]` citations.
  - Exports `sense_clusters.parquet`, `drift_metrics.json`, RTL-safe UMAP + JSD `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Meja G — `lab_nahwu_syntax_profiler` (`recipes/lab_nahwu_syntax_profiler.py`):**
  - VRAM-aware batched `Stanza` Arabic UD (`padt`, Drive cache `stanza_ar_padt`) profiler computing per-group (`book` / `author` / `century`) *jumlah fi'liyyah* vs *jumlah ismiyyah* ratio, **Mean Dependency Distance (MDD)**, cycle-safe syntactic tree depth, UD relation distribution (`nsubj`, `obj`, `obl`, `advcl`, `acl`), *taqdim wa ta'khir* frequency (`obj_before_verb`, `obl_before_verb`, `khabar_before_mubtada`), and cited construction extraction (`syart`, `hal`, `istithna`, `taqdim`).
  - Exports `syntax_profile.parquet`, `constructions.jsonl`, `syntax_summary.json`, comparative `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Contracts, HF Allowlist, Telegram `/turats` UI & Docs (`src/recipes/registry.ts`, `src/recipes/validator.ts`, `src/do/orchestrator.ts`, `src/telegram/webhook.ts`, `docs/RECIPES.md`, `README.md`, `README.id.md`):**
  - Registered both recipes (total **22/22** runnable recipes, **11** Zone `turats`), added strict parameter validation, added them to `OPPORTUNISTIC_HF_TOKEN_RECIPES`, and upgraded Telegram `/turats` Lab Turats panel into grouped sections (**Korpus, Tashkil & Pencarian** + **Meja Riset Linguistik & Filologi** with `[Meja A/B/C/E/G]` tags & Quick Run labels `🧭 Geser Makna Arab`, `📐 Profil Nahwu UD`).
- **Tests (`tests/python/test_turats_meja_eg.py`, `tests/crypto_registry.test.ts`, `tests/telegram.test.ts`):**
  - Added unit tests for JSD & Cosine Drift math, small-sample clustering fallback, MDD, tree depth, *jumlah fi'liyyah*/*ismiyyah* classification, construction detectors, mocked end-to-end runs, and Telegram `/turats` Meja E/G UI rendering (**282 automated tests:** 129 Vitest + 153 Python `unittest`).

---

## [1.5.0] — 2026-12-07 (Zone 3 Turats Batch A: Semantic Index Query, Mass Neural Tashkil, Intertextuality Alignment, Entity/Isnad Network & Telegram `/turats` Menu)

### Added
- **4 New Zone 3 (`turats`) Recipes (Isolated `uv` venv + `.tar.zst` Drive Cache Reuse):**
  - `query_semantic_index` (`recipes/query_semantic_index.py`): Fast dense retrieval & cross-encoder reranking (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` cached via `bge_reranker_v2_m3_hf`) over `semantic.index` (FAISS) or Obsidian `.colab_hub/embeddings.npz` + `results.parquet`/`corpus.jsonl`, exporting `query_results.json`, `query_results.md` with verbatim Arabic `[الكتاب، ج / ص]` citations & `group_by_book`, and `SUMMARY_FOR_GEMINI.md`.
  - `lab_tashkil_pipeline` (`recipes/lab_tashkil_pipeline.py`): Mass neural Arabic diacritization (`catt` / `camel_tashkeel` / `auto`) over `corpus.jsonl` & `book_*.md` with VRAM-aware `batch_size`, word-level `preserve_existing_harakat`, incremental Drive checkpoints every 50 pages (`partial_tashkil.jsonl`), and `soft_slice_minutes` `checkpoint_yield` resume, exporting `corpus_diacritized.jsonl`, `corpus_diacritized.parquet`, `tashkil_stats.json`, and `SUMMARY_FOR_GEMINI.md`.
  - `lab_text_alignment` (`recipes/lab_text_alignment.py`): 2-stage intertextuality (*Tanaṣṣuṣ* & *Muqābalah*) detection combining Arabic normalization + MinHash/LSH n-gram shingling (verbatim quotes & repeated poetry verses) and GPU `BAAI/bge-m3` dense cosine similarity (cross-book paraphrases), exporting `alignments.parquet`, `alignments.json`, RTL-safe matrix `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
  - `lab_turats_network` (`recipes/lab_turats_network.py`): Classical Arabic `PERSON`, `LOC` (e.g. قرطبة، بغداد، دمشق، نيسابور), and isnad (`أنشدني`, `حدثني`, `أخبرني`, `قال`) network builder via CAMeLBERT NER + kunyah/nasab normalization + `networkx` (PageRank, Betweenness Centrality, community detection), exporting `network.graphml`, `entities.parquet`, `obsidian_entity_notes/` (`[[wikilinks]]`), `preview_chart.png`, `report.pdf`, and `SUMMARY_FOR_GEMINI.md`.
- **Contract Sync, HF Allowlist & Telegram UX (`src/recipes/registry.ts`, `src/recipes/validator.ts`, `src/do/orchestrator.ts`, `src/telegram/webhook.ts`, `src/telegram/client.ts`):**
  - Registered all 4 recipes (total **20/20** runnable recipes, **9** Zone `turats`), added strict parameter validation, and added them to `OPPORTUNISTIC_HF_TOKEN_RECIPES` while preserving `custom_script` isolation.
  - Added Telegram Quick Run labels (`✨ Harakati Kitab`, `🔗 Cek Intertekstual`, `🕸️ Jejaring Tokoh`, `🔎 Cari Makna Kitab`), a dedicated **📚 Lab Turats (Zone 3)** panel on the Main Menu, and the `/turats` bot command.
- **Tests (`tests/python/test_turats_batch_a.py`, `tests/crypto_registry.test.ts`, `tests/telegram.test.ts`):**
  - Expanded automated test suite to **274 tests** (127 Vitest + 147 Python `unittest`) with mocked models and zero heavy CI downloads.

---

## [1.4.0] — 2026-12-07 (Cross-Pipeline Chaining, Multi-Stage Fan-In `merge_corpora`, Strict Preemption Auto-Recovery, Runtime Telemetry & Fast MCP Tools)

### Added
- **Cross-Pipeline Chaining (`src/mcp/handler.ts`, `src/recipes/validator.ts`, `src/do/state.ts`, `src/do/pipeline.ts`, `src/do/scheduler.ts`, `src/do/orchestrator.ts`):**
  - Added optional root `depends_on_job_id` parameter to `submit_colab_job` (for both single jobs and `stages[0]`), validated against existing non-failed/non-cancelled parent jobs.
  - Extended `cascadeBlockedByFailure()` and `unblockDownstreamStages()` to propagate recursively across pipeline boundaries via `depends_on_job_id`, while preserving `PARENT_STAGE_READY_SQL` gating and strict pool caps (`1 GPU` + `2 CPU`).
- **Multi-Stage Fan-In (`drive_inputs` / `$STAGE_N` / `$JOB:<id>`) + New Recipe #16 `merge_corpora` (`src/do/schema.ts`, `src/do/pipeline.ts`, `src/recipes/registry.ts`, `src/recipes/validator.ts`, `runner/drive_io.py`, `runner/colab_runner.py`, `recipes/merge_corpora.py`):**
  - Added schema v3 migration (`jobs.drive_inputs_json`) and `drive_inputs?: string[]` (up to 20 items) supporting Drive IDs/URLs, `$STAGE_0`..`$STAGE_4`, and `$JOB:<job_id>` resolved via `resolveStageDriveInputs()` before provisioning and downloaded into collision-free `source_XX/` subdirectories.
  - Added `recipes/merge_corpora.py` (Zone `turats`, default `cpu`, all GPU profiles including `l4`) to deterministically deduplicate `corpus.jsonl` / `partial_*.jsonl` by `(book_id, page_id)` preserving book & page order and export `corpus.jsonl`, `corpus.parquet`, `book_<id>.md` (`[ج X / ص Y]`), `index_manifest.json`, and `SUMMARY_FOR_GEMINI.md`.
- **Preemption Auto-Reacquire & Auto-Resume (`preempt_recovery: "rehunt_strict"`) (`src/do/state.ts`, `src/do/orchestrator.ts`, `src/recipes/validator.ts`, `src/mcp/handler.ts`):**
  - Added `preempt_recovery?: "none" | "rehunt_strict"` (automatically defaulting to `"rehunt_strict"` when runtime is `locked: true` and `fallback_policy: "strict"`).
  - Updated `alarmStepWatchdogs()` preemption handling to clean dead runtime rows, re-queue the job with `resume_from_checkpoint = 1`, activate 60-minute strict single-profile Auto-Hunter (no T4/CPU downgrade), and notify Telegram (capped at 3 recoveries per job).
- **Runtime Health Telemetry on Active Heartbeat (`runner/colab_runner.py`, `src/do/schema.ts`, `src/do/state.ts`, `src/do/orchestrator.ts`, `src/types.ts`):**
  - Added schema v3 nullable columns (`vram_used_mb`, `vram_total_mb`, `ram_used_gb`, `ram_total_gb`, `tmp_free_gb`, `last_telemetry_at`) on `active_runtimes`.
  - Added non-blocking `collect_runtime_telemetry()` (timeout ≤ 2s via `nvidia-smi`, `/proc/meminfo`, and `shutil.disk_usage('/tmp')`) sent on 60s heartbeats, persisted in pure SQLite (`0` outbound subrequests) in `applyColabWebhook()`, and surfaced in `get_job_status`.
- **New MCP Tool `read_drive_artifact` (`src/mcp/handler.ts`, `src/do/orchestrator.ts`, `src/drive/client.ts`):**
  - Reads text/JSON/JSONL/CSV/Markdown job artifacts via Drive API `Range` header (`offset_bytes`, `max_bytes` default 32 KB / max 64 KB), rejects pure binary files (by extension/MIME or NUL-byte heuristic), and returns `truncated`, `total_bytes`, and `next_offset`.
- **New MCP Tool `run_quick_cell` (`src/mcp/handler.ts`, `src/do/orchestrator.ts`):**
  - Executes lightweight Python snippets (≤ 16 KB, `timeout_sec` default 20s / max 45s) strictly on `idle` runtimes in `active_runtimes` (rejects `busy` runtimes), isolates execution in a clean-env subprocess, scrubs token patterns from `stdout`/`stderr`, and updates `active_runtimes.last_active_at` to reset `idle_sec`.
- **Tests (`tests/v14_pipeline_recovery_fast_tools.test.ts`, `tests/python/test_merge_corpora.py`):**
  - Expanded automated test suite to **266 tests** (124 Vitest + 142 Python `unittest`).

---

## [1.3.2] — 2026-12-07 (Long-Running Active Heartbeat, Incremental Shamela Checkpointing & Soft-Slice Auto-Continuation)

### Added & Hardened
- **Active-Job Heartbeat & Watchdog Race Protection (`runner/colab_runner.py`, `src/do/state.ts`, `src/do/orchestrator.ts`):**
  - Updated `_hb_loop()` daemon thread in `colab_runner.py` to emit `{"event": "heartbeat", "status": "running"}` every 60 seconds while a job is running and perform periodic `stdout`/`stderr` flushes so headless Colab kernel streams never go stale (with zero fake GPU load when idle).
  - Updated `applyColabWebhook()` to refresh `active_runtimes.last_active_at` alongside `jobs.last_heartbeat_at` on active `started`/`heartbeat`/`progress` events.
  - Added a post-probe `last_heartbeat_at` re-check and guarded SQL `UPDATE` in `alarmStepWatchdogs()` so an actively reporting job cannot be mistakenly marked `timed_out` during async runtime probes.
- **True Incremental Checkpointing & Deduplicated Resume (`recipes/shamela_bulk_export.py`, `src/recipes/registry.ts`):**
  - Added `checkpoint_interval_pages` (default `50`) to flush and upload `partial_<book_id>.jsonl` directly to the Drive `job_output` folder and persist `{"completed_books": [...], "current_book": "...", "last_page_id": N}` to `_checkpoint.json` every 50–100 pages and upon completing each book, with live progress updates.
  - Updated resume mode to download all `partial_*.jsonl` files from Drive, skip `completed_books`, continue `current_book` from `last_page_id + 1`, and merge all partials at completion into `corpus.jsonl`, `corpus.parquet` (when `pyarrow`/`pandas` is installed), and `book_<id>.md` with zero duplication.
- **Soft-Slice Auto-Continuation (`recipes/shamela_bulk_export.py`, `runner/colab_runner.py`, `src/do/runtime_pool.ts`, `src/do/state.ts`):**
  - Added `soft_slice_minutes` (default `45`, set `0` to disable) to `shamela_bulk_export.py`. When elapsed time exceeds the soft slice before all books finish, all buffered records and `_checkpoint.json` are flushed to Drive and the runner emits a critical `checkpoint_yield` webhook before exiting cleanly (exit `0`).
  - Handled `checkpoint_yield` in `releaseRuntimeForJob()` and `applyColabWebhook()` to return the runtime to `state = 'idle'` **without** unlocking or deleting locked/persistent GPUs, while automatically re-queuing the job (`resume_from_checkpoint = 1`, `next_provision_at = now + 2000`) for seamless continuation.
- **Tests (`tests/python/test_long_running_checkpoint.py`, `tests/long_running_heartbeat_yield.test.ts`):**
  - Added 6 unit tests covering incremental Drive partial uploads, cross-slice resume & deduplication, soft-slice `checkpoint_yield`, runner heartbeat stdout flush, DO watchdog `last_heartbeat_at` protection, and locked GPU preservation (**248 automated tests:** 111 Vitest + 137 Python `unittest`).

---

## [1.3.1] — 2026-12-07 (Runtime Cleanup Guard, User Script Error Isolation & Explicit GPU Profile Protection)

### Fixed & Hardened
- **Zero Auto-Delete on Locked / Persistent Runtimes (`src/types.ts`, `src/do/runtime_pool.ts`, `src/do/orchestrator.ts`, `src/do/scheduler.ts`, `src/telegram/client.ts`, `src/telegram/webhook.ts`):**
  - Removed automatic Colab `delete_runtime` teardown on `execute_code` / bootstrap errors and timeouts when `runtime.locked === true` or `runtime.retention_mode === "persistent"`.
  - Added the `busy_probe` runtime pool state so `execute_code` timeouts return the VM to the pool (`runtime_cleanup_state = "released_to_pool"`, `state = "busy_probe"`) and promote back to `idle` after the grace window without deleting the VM.
  - Added a defense-in-depth `rt.locked === 1` guard in `alarmStepTeardown()` and enforced `requireForceForLocked` on MCP `release_runtime`, so locked VMs can only be deleted via explicit `release_runtime(force=true)`.
- **User Script Error vs. Infrastructure Failure Separation (`runner/colab_runner.py`, `src/do/state.ts`):**
  - Added `_classify_failure()` in `colab_runner.py` and caught `(Exception, SystemExit)` so non-zero recipe/user script exits (`exit 1`, `CalledProcessError`, Python runtime exceptions) immediately emit a `failed` webhook with `failure_kind: "user_script_error"`, `exit_code`, `retryable: False`, and `auto_resume: False`.
  - Updated `applyColabWebhook()` to clear `resume_from_checkpoint = 0` and `next_provision_at = NULL` on failed jobs and treat user script errors as non-fatal to the underlying persistent/locked VM.
- **Explicit GPU Profile & Lost Locked Runtime Protection (`src/recipes/validator.ts`, `src/do/compute_prefs.ts`, `src/do/orchestrator.ts`):**
  - Recorded `_explicit_gpu_profile: true` whenever `gpu_profile` is explicitly specified on submission (or when a locked runtime is preempted on reuse).
  - Updated `extractJobFallbackPolicy()` and `alarmStepProvisionOne()` to default explicit or locked GPU profiles (e.g. `t4_highmem`) to `"strict"` instead of silently stepping down to a lower tier (`t4`), unless `fallback_policy` is explicitly provided to allow step-down.
- **Tests (`tests/persistent_runtime.test.ts`, `tests/python/test_colab_runner.py`):**
  - Added 4 regression tests covering locked/persistent `execute_code` timeout protection, `release_runtime(force=true)` enforcement, user-script `exit 1` isolation without auto-resume, and explicit `t4_highmem` no-silent-downgrade guarantees (**242 automated tests:** 109 Vitest + 133 Python `unittest`).

---

## [1.3.0] — 2026-12-06 (Obsidian Vault Builder — Multi-Source Semantic Knowledge Vaults)

### Added
- **New Recipe #15: `obsidian_vault_builder` (`src/recipes/registry.ts`, `src/recipes/validator.ts`, `src/do/orchestrator.ts`, `src/colab/bootstrap.ts`, `recipes/obsidian_vault_builder.py`, `runner/obsidian_{ingest,semantics,render}.py`):**
  - Combines 1 to N heterogeneous sources (`drive_input` / `$PREV_OUTPUT` + `additional_drive_inputs`: OCR PDF Markdown, Shamela `corpus.jsonl`, OpenITI `-ara1`/`mARkdown`, plain `.txt`) into a single map-driven Obsidian Vault.
  - Runs local GPU semantic mapping (`BAAI/bge-m3` in isolated `uv` venv with FP16 + OOM backoff, opportunistic `HF_TOKEN`, Drive HF cache sync, and SHA-256 incremental `.npz` embedding reuse keyed by `model_name`) — 100% faithful verbatim source text with zero external paid LLM APIs.
  - Generates `00_Peta_Utama.md`, interactive JSON Canvas v1.0 (`00_Peta_Visual.canvas`), per-book TOCs & chapters (`01_Buku/` with `[ج/ص]` citations & cross-book `[[wikilinks]]`), semantic topic hubs (`02_Peta_Tema/`), protected personal notes zone (`03_Catatan_Saya/`), `.obsidian/` Graph View colors + Arabic RTL CSS snippet, and optional `<vault_name>.zip`.
  - Supports both `mode: "new"` and non-destructive `mode: "update"` (downloads existing vault read-only via paginated `DriveIO.download_folder_recursive`, writes a fresh Drive output snapshot, safely adopts pre-existing personal vaults with `_ColabHub` collision avoidance, and preserves all user notes and custom canvases across repeated updates).
- **DriveIO Enhancements (`runner/drive_io.py`):**
  - Added `download_folder_recursive()` with `nextPageToken` pagination, arbitrary depth, `.obsidian`/`.colab_hub` preservation, and fail-fast `max_files` overflow protection.
  - Added Google Drive URL ID extraction (`/folders/<id>`, `/file/d/<id>`, `?id=<id>`) to `resolve_and_download_input()`.
- **Tests (`tests/python/test_obsidian_vault_builder.py`, `tests/validator_pipeline.test.ts`, `tests/orchestrator_mcp.test.ts`, `tests/colab_bootstrap.test.ts`):**
  - Expanded automated test suite to **237 tests** (105 Vitest + 132 Python `unittest`).

---

## [1.2.5] — 2026-12-06 (Workers CPU, DO SQLite & Edge Routing Optimizations)

### Optimized (Zero UX Change)
- **Durable Object SQLite Indexing, Schema Guard & Log Trimming (`src/do/schema.ts`):**
  - Added 3 partial indexes (`idx_jobs_tg_notify`, `idx_jobs_tg_photo`, `idx_jobs_runtime_name`) to eliminate full table scans on `jobs` during every alarm tick, Colab webhook, and pool occupancy check.
  - Guarded `initSchema()` with `tg_state.schema_version` (`"2"`) so DO cold starts / hibernation wakes execute a single primary-key lookup instead of re-parsing 19 `CREATE TABLE/INDEX IF NOT EXISTS` statements.
  - Replaced `DELETE ... WHERE id NOT IN (SELECT ... LIMIT 100)` in `appendJobLog()` with an index-backed `id <= (SELECT id ... LIMIT 1 OFFSET 100)` cutoff.
- **Stateless Edge Filtering & Native DO RPC (`src/router.ts`, `src/do/durable_object.ts`, `src/mcp/handler.ts`):**
  - Verified `X-Telegram-Bot-Api-Secret-Token` (and HTTP method / presence of `X-Job-Secret` on `/api/jobs/*/(webhook|tokens)`) in the stateless edge router before waking the Durable Object.
  - Served the static `list_capabilities` MCP tool directly from the stateless Worker without touching the DO, and pre-serialized `MCP_TOOLS_RESULT_JSON` once at module load for `tools/list`.
  - Added native Workers RPC method `JobOrchestratorDO.callMcpTool()` to avoid internal HTTP `stub.fetch()` Request/Response creation and double JSON serialize/parse roundtrips (retaining `/internal/mcp-tool` HTTP fallback for mocks/compatibility).
- **Scheduler Query Batching, Alarm Deduplication & Base-URL Write Guard (`src/do/orchestrator.ts`, `src/do/scheduler.ts`, `src/telegram/webhook.ts`):**
  - Eliminated redundant `INSERT OR REPLACE INTO tg_state` writes in `OrchestratorCore.setBaseUrl()` when `origin` has not changed.
  - Cached `scheduledAlarmAt` in DO memory (reset at the start of `runAlarmTick()`) to skip redundant `setAlarm()`/`deleteAlarm()` calls when the computed timestamp is unchanged.
  - Batched `tg_state` lookups in `computeNextAlarmAt()` (6 queries → 1) and `pickNextEligibleJob()` (3 queries → 1).
  - Wrapped multi-button `createTgAction()` writes in `renderMainMenu()` and `renderComputePrefs()` inside a single `transactionSync()` commit.
- **Crypto & Observability Tuning (`src/utils/crypto.ts`, `wrangler.jsonc`):**
  - Reused a module-level `TextEncoder`, cached imported HMAC `CryptoKey`s per isolate, and added `timingSafeEqualFixed()` to compare fixed-length SHA-256/HMAC hex digests without double-hashing (cutting `verifyJobSecret()` from 3 SHA-256 calls to 1).
  - Set `observability.traces.head_sampling_rate: 0.1` in `wrangler.jsonc` to lower per-request trace span serialization CPU.

---

## [1.2.4] — 2026-12-06 (GPU Priority Acquisition, Auto-Hunter & Retention Optimizations)

### Added & Optimized
- **GPU Auto-Hunter / Sniper Mode (`src/do/runtime_pool.ts`, `src/do/orchestrator.ts`, `src/mcp/handler.ts`, `src/telegram/webhook.ts`):**
  - Extended `lock_runtime` MCP tool and `/kunci_gpu` Telegram panel with `gpu_profile: "any"` (**🎯 Buru GPU Apa Saja**) and configurable `hunt_minutes` (`0–180`, default `60`). DO alarms now poll politely across eligible GPU candidates (`l4 → l4_highmem → t4_highmem → t4`) using adaptive health ordering and fresh `requestId`s instead of giving up after 2 attempts.
- **Per-Profile Cooldown & Adaptive Health Memory (`src/do/scheduler.ts`, `src/do/compute_prefs.ts`):**
  - Replaced blanket global cooldowns on `412`/capacity failures with per-profile cooldowns (`gpu_profile_health` in `tg_state`), keeping global short cooldown (`15s → 30s → 60s`) strictly for account-level HTTP `429 rate_limited`. Failures on `l4`/`a100` no longer block immediate provisioning on `t4` or `t4_highmem`.
  - Expanded `STEP_DOWN_CHAINS` (`a100` → `l4_highmem`/`t4_highmem`, `l4` → `t4_highmem`) to tap separate Colab high-RAM machine pools without ever auto-upgrading tiers.
- **Anti-Self-Sabotage GPU Reuse (`src/do/runtime_pool.ts`):**
  - Updated `isRuntimeCompatibleForJob()` so unlocked idle GPUs are reused under `smart_gpu` whenever VRAM requirements are met (`!isHighVramOnlyJob`), preventing eviction of a live GPU just to gamble on creating a new runtime.
- **Active Kernel Keep-Alive Ping (`src/do/orchestrator.ts`):**
  - Added lightweight 10-minute `execute_code("pass")` keep-alive pings for `locked = 1` GPUs in `alarmStepWatchdogs()` to reduce unilateral Colab idle disconnects and immediately detect preempted kernels.
- **0s Smart Adoption, 412 Job Fallback & 1-Click Unowned Rescue (`src/colab/client.ts`, `src/do/orchestrator.ts`, `src/telegram/webhook.ts`):**
  - Added `listRuntimesDetailed()` + `inferProfileFromSpec()` and `invalidateRuntimeSpecsCache()` on capacity/412 failures.
  - Matching unowned live Colab GPUs are adopted directly into `active_runtimes` in 0 seconds; non-matching unowned runtimes trigger a 1-click Telegram button (`cleanup_unowned_and_retry`) that deletes them, resets cooldowns, and immediately retries.
  - Job provisioning (`alarmStepProvisionOne`) now falls back to the next eligible GPU profile after repeated `412`/`429` under `smart_gpu`.
- **Tests (`tests/gpu_acquisition.test.ts`):**
  - Added 7 unit & integration tests covering all GPU acquisition and retention flows (103 Vitest + 109 Python `unittest` = 212 automated tests).

---

## [1.2.3] — 2026-12-06 (Zero-SDK Sentry Envelope Reporter & Worker CPU Optimization)

### Changed & Optimized
- **Zero-SDK Lightweight Sentry Envelope Reporter (`src/utils/sentry.ts`, `package.json`, `wrangler.jsonc`):**
  - Removed `@sentry/cloudflare` (`^11.23.0`) and `nodejs_als` (`AsyncLocalStorage`) compatibility flag, cutting Worker upload bundle size by ~60% from **~810 KiB raw / ~184 KiB gzip** down to **326.47 KiB raw / 73.40 KiB gzip** and eliminating cold-start SDK initialization overhead + `tracesSampleRate` envelopes on lightweight stateless requests.
  - Replaced SDK calls with a native HTTP Envelope reporter (`parseSentryDsn()`, `buildSentryEnvelope()`, `captureExceptionViaEnvelope()`, `captureMessageViaEnvelope()`, `setDefaultSentryDispatcher()`) that performs **0 outbound fetches** on healthy requests while preserving `/mcp/[REDACTED]` URL scrubbing, sensitive header redaction, release tags (`CF_VERSION_METADATA`), headline extraction, and normalized error fingerprinting.
- **Direct Error Wrapping on Stateless Worker & Durable Object (`src/index.ts`, `src/do/durable_object.ts`):**
  - Removed `withSentry` and `instrumentDurableObjectWithSentry` wrappers in favor of lightweight `try / catch` + `ctx.waitUntil(captureExceptionViaEnvelope(...))`, eliminating double-instrumentation and hidden `__SENTRY_TRACE_LINK__alarm` KV writes on every `setAlarm()`.
- **Alarm Storage Pruning Throttle (`src/do/orchestrator.ts`):**
  - Throttled `pruneStorage()` inside `OrchestratorCore.runAlarmTick()` via `PRUNE_INTERVAL_MS` (6 hours, cached in-memory and persisted to `tg_state.last_prune_at`) instead of running 5 SQLite `DELETE` queries on every 2-minute alarm tick.
- **Tests & Documentation (`tests/sentry_config.test.ts`, `README.md`, `README.id.md`, `CHANGELOG.md`):**
  - Updated Sentry unit tests for the Zero-SDK Envelope Reporter and added `OrchestratorCore` `pruneStorage()` throttling tests across warm ticks and cold wakes (96 Vitest + 109 Python `unittest` = 205 automated tests).

---

## [1.2.2] — 2026-12-06 (Telegram Inbox Live-GPU Reuse, Short Task Labels & Sentry/OCR Fixes)

### Added & Changed
- **Telegram Inbox Quick Run UX (`src/telegram/webhook.ts`):**
  - Added `resolveLiveGpuStatus()` so selecting any inbox file or subfolder (`⚡ Jalankan Folder Ini`) automatically pins and reuses any currently running (`getLiveGpuRuntime`) or starting (`getGpuLockRequest`) GPU, **hiding** `⚙️ Pilih GPU` and GPU picker buttons even when switching tasks.
  - Added short, non-technical Indonesian task labels (`QUICK_RUN_TASK_LABELS` / `quickRunTaskLabel()`) for all 9 quick-runnable tasks and moved the 2-column task selector directly onto `renderQuickRunPreview()`. When no GPU is live, `⚙️ Pilih GPU` remains available in `renderQuickRunConfig()`.

### Fixed
- **Surya OCR T4 CUDA OOM (`recipes/ocr_pdf_to_drive.py` — `COLAB-HUB-RUNNER-2`):**
  - Enabled `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, VRAM-aware batch defaults (`PDF_BATCH_SIZE=4`, `DETECTOR_BATCH_SIZE=2`, `RECOGNITION_BATCH_SIZE=8` on `<= 16.5 GiB` GPUs), and `run_surya_pages_with_oom_fallback()` to split OOM batches down to single pages and lower render scales (`1.5`, `1.25`) instead of aborting.
- **Sentry Grouping & Duplicate Failure Events (`src/utils/sentry.ts`, `src/do/schema.ts`, `src/do/state.ts` — `COLAB-HUB-CLOUDFLARE-4` / `-5`):**
  - Set `attachStacktrace: false` on Cloudflare Sentry options, added `extractEventHeadline()` + `normalizeSentryFingerprint()` in `reportWorkerEvent()` so distinct failures are titled and grouped cleanly instead of collapsing under `Object.withScope`, and added `{ skipSentry: true }` to `appendJobLog()` inside `applyColabWebhook()` to prevent duplicate reports alongside `handleColabWebhook()`.

---

## [1.2.1] — 2026-12-06 (Telegram Inbox Folder Browsing & Pagination)

### Added
- **Direct Folder Listing (`src/drive/client.ts`, `src/do/orchestrator.ts`):**
  - Added optional `folderId` parameter to `DriveClient.listDriveFiles()` so nested folders can be listed directly without re-resolving hub area roots.
  - Updated `OrchestratorCore.handleTelegram()` `listInboxFiles(folderId?)` to pass `folderId` and raise the Drive fetch cap to `limit: 50`.
- **Nested Inbox Navigation & Pagination (`src/telegram/webhook.ts`):**
  - Updated `renderInboxList()` so tapping a `📁` folder in `/inbox` opens that folder (with `InboxTrailEntry` breadcrumb header `Drive:/Colab-Hub/inbox/...`, folder-first sorting, 10-item pagination via `⬅️ Sebelumnya` / `Berikutnya ➡️`, and parent back navigation `⬅️ Kembali ke ...` + `🏠 Menu Utama`).
  - Added `[⚡ Jalankan Folder Ini]` inside non-empty subfolders to run an entire folder as `drive_input`, and preserved `inbox_trail` / `inbox_page` across `quick_run_preview` and `quick_run_config` so `[❌ Batal]` returns to the exact folder and page.
- **Documentation & Tests (`tests/telegram.test.ts`, `README.md`, `README.id.md`, `docs/USAGE.md`):**
  - Added unit tests for nested folder browsing, pagination, context-preserving cancel, folder quick run, and `DriveClient.listDriveFiles({ folderId })` (89 Vitest + 109 Python `unittest` = 198 automated tests).

---

## [1.2.1] — 2026-12-06 (G4 GPU Support & Dynamic Colab Account Sync in Telegram)

### Added
- **NVIDIA G4 (RTX PRO 6000 96 GB VRAM) GPU Profile (`g4`):**
  - Added `g4` across `GPU_PROFILES`, `LOCKABLE_GPU_PROFILES`, `ColabClient` (`SHAPE_STANDARD`), `STEP_DOWN_CHAINS`, `CU_RATE_PER_HOUR` (`~9.50 CU/hr`), `GPU_TIER_RANK`, `isHighVramProfile` (supports `omni`), and `isHighCostGpuProfile` (`confirm_high_cost` & Quick Run warning).
- **Dynamic Telegram GPU Filtering (`src/telegram/webhook.ts`, `src/do/orchestrator.ts`):**
  - Telegram `/gpu`, `/kunci_gpu`, and Inbox Quick Run config panels now dynamically filter options against the account's live/cached `ColabClient.listRuntimeSpecs` (`available_profiles`), automatically showing `G4` and hiding options not offered by the user's Colab account (such as `L4-HM`).

---

## [1.2.0] — 2026-12-06 (HighMem GPU Profiles & Telegram Control Center Sync)

### Added
- **HighMem GPU Profiles (`t4_highmem`, `l4_highmem`, `a100_highmem`):**
  - Expanded `GPU_PROFILES` and `LOCKABLE_GPU_PROFILES` in `src/types.ts` to include High-RAM variants for every existing GPU tier alongside `cpu_highram`.
  - Updated `ColabClient` (`src/colab/client.ts`) `STATIC_FALLBACK_SPECS` and `matchProfileSpec` so `_highmem` profiles strictly require `SHAPE_HIGHMEM` / `HIGHMEM` runtime specs without silently falling back to standard memory, while standard profiles keep backward-compatible matching.
  - Updated `STEP_DOWN_CHAINS` (`src/do/compute_prefs.ts`), `GPU_TIER_RANK` (`src/do/runtime_pool.ts`), `CU_RATE_PER_HOUR` (`src/do/cu_ledger.ts`), `MCP_TOOLS` (`src/mcp/handler.ts`), `validateAndNormalizeSubmission` (`src/recipes/validator.ts`), and `OrchestratorCore` (`src/do/orchestrator.ts`), including `confirm_high_cost` enforcement for `a100_highmem` and blocking `t4_highmem` for VRAM-bound `omni` jobs.
- **Telegram UI & Command Updates (`src/telegram/webhook.ts`, `src/telegram/client.ts`):**
  - Added `T4-HM`, `L4-HM`, and `A100-HM` inline buttons to `/gpu`, `/kunci_gpu`, and Inbox Quick Run GPU pickers, plus `HIGH COST (A100-HM)` confirmation warnings and compact HighMem labels on job cards and `/cu` dashboards.
  - Added `/gpu` and `/kunci_gpu` text command alias normalization (`t4_highmem`, `t4-hm`, `t4hm`, `l4_highmem`, `l4-hm`, `a100_highmem`, `a100-hm`, etc.).
- **Documentation & Test Updates:**
  - Synced `README.md`, `README.id.md`, `SECURITY.md`, `CHANGELOG.md`, `docs/MCP_API.md`, `docs/SETUP.md`, and `docs/USAGE.md`, and expanded Vitest coverage across `tests/` (87 Vitest + 109 Python `unittest` = 196 automated tests).

---

## [1.1.1] — 2026-12-06 (Meja C `'Arudh` & Stylometry Hardening + Arabic Unicode PDF)

### Added
- **Arabic Unicode PDF Rendering (`runner/reporting.py`, `recipes/constraints/lab_arudh_stylometry.txt`):**
  - Added `find_arabic_font` (local/system *Amiri* / *Noto Naskh Arabic* discovery with auto-fetch fallback & caching) and `_render_pdf_fpdf2` using `fpdf2 >= 2.7.9` + `uharfbuzz` RTL/LTR per-line shaping, preserving `/ToUnicode` mappings so Arabic strings (`"الطويل"`, `"وأبيض"`) extract cleanly from `report.pdf`.
  - Updated Matplotlib `PdfPages` fallback with `pdf.fonttype = 42` and explicit `FontProperties`.
- **Single-Document Stylometry & Intra-Document Rolling Delta (`recipes/lab_arudh_stylometry.py`):**
  - Always emits `"stylometry"` in `analysis.json` whenever `task in ("stylometry", "both")`.
  - Added `compute_univariate_stylometry` (top-*huruf ma'ani* & MFW with absolute + per-1,000-word frequencies, token count, TTR, *hapax legomena* ratio, and average sentence length) and `compute_intra_document_rolling_delta` (5–10 uniform segments for documents $\ge 4,000$ words) when `documents_loaded == 1`, with explicit single-doc fallback reporting in `SUMMARY_FOR_GEMINI.md` and `report.pdf`.
- **OCR/Markdown Sanitizer, Poetry Gate & Post-Gate Even Sampling (`recipes/lab_arudh_stylometry.py`, `src/recipes/registry.ts`):**
  - Added `input_mode` (`'auto' | 'poetry_only' | 'mixed_prose'`) and `max_verses` (default `500`, applied *after* sanitization & Poetry Gate via `sample_evenly`).
  - Added `sanitize_line`, `sanitize_document_for_stylometry`, `detect_input_mode`, and `extract_candidate_verses` to strip Markdown headings, technical metadata, bidi controls, OCR noise (`0 0 7 : 0 0 3 ال ١`, standalone `٠`), and prose paragraphs before scansion.
- **Regression Test Suite (`tests/python/test_lab_arudh_stylometry_regression.py`):**
  - Added 14 golden-case and end-to-end regression tests covering all 5 defect groups and `pypdf` Arabic text extraction from `report.pdf`.

### Fixed
- **Classical `'Arudh` Phonological Engine (`recipes/lab_arudh_stylometry.py`):**
  - Excluded non-*al-ta'rif* words (`الى`, `إلى`, `الا`, `إلا`, `الله`, `اللهم`, `الوان`, etc.) from hamzah-washl reduction; fixed *ism maushul* (`الذي`, `التي`, `الذين`) to geminate *lam* (`أَلْلَذِي` / `لْلَذِي`); fixed *tanwin manshub* (`اً` $\rightarrow$ `َنْ`, `ةً` $\rightarrow$ `تَنْ`, `ءً` $\rightarrow$ `ءَنْ`) to delete orthographic alif; enforced `assert not pattern.startswith("0")` (*la yubda'u bi-sakin*); restricted `_extract_rawi` to pure Arabic letters `[\u0621-\u063A\u0641-\u064A]` with *ithlaq* stripping; and hardened `split_hemistichs` against false OCR `|` splits inside prose.
- **Confidence Calibration & Dual-Hemistich Scoring (`recipes/lab_arudh_stylometry.py`):**
  - Added `CLASSICAL_BUHUR_TEMPLATES` with standard *zihafat*/*ilal* variants, dual-hemistich scoring (`_match_bahr_pair`), dynamic midpoint inference (`midpoint_inferred`), unvocalized/OCR-noise penalties, `vocalized_ratio`, and `evaluation_mode`.

---

## [1.1.0] — 2026-12-02 (Hardening Batch A & B + Logic Stress Suite)

### Added
- **Cross-VM Checkpoint Resume (`recipes/video_multimodal_intel.py` — Task A1):**
  - Added `_persist_checkpoint_file` / `_restore_checkpoint_file` helpers using deduplicated Drive `job_output` uploads for Phase 1 (`segments.json`, `transcript.md`, `transcript.srt`, optional `lecture_deck.apkg`), Phase 2 (`keyframes_index.json`), and Phase 3 (`visual_events.json`).
  - Phase 2 resume fast-extracts only missing local keyframe JPEGs via `extract_single_frame` so both partial Phase 3 and Phase 4 (`preview_chart.png`, `SUMMARY_FOR_GEMINI.md`) remain intact across fresh VMs.
  - Phase 3 evaluates `pending_kfs` **before** syncing multi-GB caches or building `/tmp/venv_vision` / `/tmp/venv_omni`, skipping GPU setup completely when all keyframes are already checkpointed.
- **Shared CUDA Runtime Helpers (`runner/uv_env.py` — Tasks A2 & A3):**
  - Promoted `build_cuda_ld_library_path(venv_python, base_env)` and `is_cuda_shared_lib_error(exc)` into `runner/uv_env.py` as a single source of truth across all recipes.
- **Watchdog-Safe Cache Upload Heartbeat & GPU Size-Cap (`runner/drive_io.py`, `recipes/video_multimodal_intel.py`, `src/recipes/registry.ts`, `src/recipes/validator.ts` — Task A4):**
  - Added optional `on_heartbeat` (`<= 45s`) and chunk progress reporting with immediate `JobRevokedError` termination in `DriveIO.upload_cache_bundle_atomic`.
  - Added `MAX_GPU_AUTO_CACHE_UPLOAD_BYTES = 2_500_000_000` (~2.5 GB, with hardlink/symlink inode deduplication) and `cache_upload_large` boolean override; oversized GPU cache uploads are skipped (`miss_skipped_large_on_gpu`) with a `bootstrap_hub` CPU (`0.08 CU/jam`) warmup recommendation in `SUMMARY_FOR_GEMINI.md`.
- **VLM/Omni Output Language Consistency & Deictic Cooldown (`recipes/video_multimodal_intel.py` — Task A5):**
  - Added `build_visual_prompt(language, analysis_focus, omni)` wired through `VisualBackend.build_subprocess_config` so `scene_summary` and `audio_cues` strictly follow `language` (`en`, `id`, `ar`, `auto`) while keeping `visible_text` verbatim in its original script.
  - Added `cooldown_sec: float = 6.0` to `extract_deictic_triggers` to prevent repeated lecture cues from exhausting `max_keyframes` early.
- **Opportunistic `HF_TOKEN` Allowlist & Secret Redaction (`src/do/orchestrator.ts`, `runner/colab_runner.py`, `SECURITY.md` — Task B1):**
  - Added `OPPORTUNISTIC_HF_TOKEN_RECIPES` (strictly 8 first-party HF recipes: `audio_lecture_pipeline`, `video_multimodal_intel`, `ocr_pdf_to_drive`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, `lab_arudh_stylometry`, `finetune_model`, `bootstrap_hub`) while **strictly excluding `custom_script`** (explicit `needs_hf_token: true` opt-in only).
  - Added `redact_secrets` in `runner/colab_runner.py` and `redactSensitiveTokens` in `src/do/orchestrator.ts` (including JSON-escaped newline safety) so `hf_token`, `job_secret`, OAuth `ya29.*`, `ghp_*`, `Bearer`, and `X-Job-Secret` values never leak to SQLite logs, `live_tail`, or Telegram.
- **Extracted Multimodal Worker Modules (`runner/workers/` & `src/colab/bootstrap.ts` — Task B2):**
  - Extracted inline `<string>` subprocess scripts from `video_multimodal_intel.py` into lintable modules: `runner/workers/video_audio_worker.py`, `runner/workers/video_vision_worker.py`, and `runner/workers/video_omni_worker.py`, downloaded conditionally by `bootstrap.ts` only for `video_multimodal_intel`.
- **Total Logic Stress Test Suite (`tests/python/test_stress_batch_ab.py`, `tests/orchestrator_mcp.test.ts`, `tests/colab_bootstrap.test.ts`):**
  - Expanded test coverage to **159 automated tests** (74 Vitest + 85 Python `unittest`), including full `py_compile` audit, 14-recipe token broker allowlist matrix, JSON-escaped log redaction, hardlink inode deduplication, mid-upload revocation, 500-segment deictic cooldown stress, and real subprocess worker tests.

### Fixed
- **Sibling Recipe Python 3.13 / Surya Drift (`recipes/audio_lecture_pipeline.py`, `recipes/ocr_pdf_to_drive.py`, `recipes/bootstrap_hub.py` — Tasks A2 & A4):**
  - `audio_lecture_pipeline.py`: bundled `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`, injected `LD_LIBRARY_PATH` & `HF_TOKEN`, added `ffmpeg` 16kHz mono WAV pre-conversion + `wave`/`numpy` decoding (bypassing PyAV 16+), fixed `language="auto"`, and narrowed CUDA fallback to shared-lib errors only.
  - `ocr_pdf_to_drive.py`: replaced broken `surya.scripts.ocr_text --langs` CLI with the `FoundationPredictor` + `inspect.signature` Python API adaptor, `pypdfium2` PDF page rendering, Markdown + JSON output generation, and `MODEL_CACHE_DIR` / `LD_LIBRARY_PATH` wiring.
  - `bootstrap_hub.py`: updated `WARM_CACHE_SPECS["surya"]` (`kind: "surya_datalab"`) to warm `surya-ocr>=0.14.0,<0.18.0` Datalab S3 checkpoints directly into `MODEL_CACHE_DIR` (`surya_models/`), aligned with `video_multimodal_intel.py` and `ocr_pdf_to_drive.py`.
- **Narrowed CUDA → CPU `int8` Fallback (Task A3):** Removed overly broad `"cuda"` substring check so `CUDA out of memory`, `OOM`, and `device-side assert` fail fast instead of silently burning GPU Compute Units on CPU fallback.

---

## [1.0.2] — 2026-12-02 (Video Multimodal Intel, Colab Py3.13 & Fast Cache Compression)

### Added
- **`video_multimodal_intel` Recipe (`d983789`, `95fe03b`):** Isolated multi-venv multimodal video pipeline (`/tmp/venv_audio`, `/tmp/venv_vision`, `/tmp/venv_omni`) supporting `slides_ocr`, `scene_vlm`, `hybrid`, and `omni` (`Qwen2.5-Omni-7B` on L4/A100), 3-layer VFR-safe smart keyframe sampling, temporal alignment, and UTF-8/Arabic-safe 58 KB summary capping.
- **`download_to_drive` Enhancements (`95fe03b`):** Default 720p H.264/MP4 selector (`max_height`, `prefer_h264`) and `yt_metadata.json` extraction (chapters, heatmap, subtitles).
- **Telegram `/gpu` Selector & Safe Step-Down Fallback (`2bbefe6`):** Added `/gpu` hardware preference, `fallback_policy` (`smart_gpu`, `step_down_cpu`, `strict`), and CUDA/high-VRAM step-down guards (`compute_prefs.ts`, `validator.ts`).
- **Fast Cache Compression & Hardlink Staging (`d983789`):** Enabled `pigz -1` / `gzip -1` fallback compression in `runner/drive_io.py` and `os.link` hardlink staging in `video_multimodal_intel.py`.

### Fixed
- **Colab Python 3.13 Compatibility (`0f1b811`, `9e2384c`, `921eae8`, `282b7cf`):** Pinned `surya-ocr>=0.14.0,<0.18.0` for local PyTorch inference, allowed PyAV 15+/16+ wheels, captured `uv pip` stderr, added stdlib `wave + numpy` WAV decoding, and bundled `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`.

---

## [1.0.0] — 2026-12-01 (Wave 1 & Wave 2 Initial Production Release)

### Added
- **Control Plane (`src/`):** Cloudflare Workers Free Plan + SQLite Durable Object (`JobOrchestratorDO`), 8 anti-timeout Streamable HTTP MCP tools, Telegram Interactive Control Center with live job cards, `/cu` + `/setcu` CU ledger, and Day-6 / mid-job HTTP `503` Google OAuth rescue.
- **All 13 Wave 1 + Wave 2 Recipes (`recipes/`, `runner/`):** `bootstrap_hub`, `shamela_bulk_export`, `download_to_drive`, `ocr_pdf_to_drive`, `audio_lecture_pipeline`, `custom_script`, `data_crunch`, `publish_document`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, `lab_arudh_stylometry`, `media_restore_upscale`, and `finetune_model`.
- **Contract & Security Tests (`tests/`):** Cross-layer TS ↔ Python recipe schema parity tests, Shamela MCP contract tests, anti-zombie teardown race tests, and `SECURITY.md` threat model.
