import type { GpuProfile, RecipeZone } from "../types";

export interface RecipeDefinition {
  name: string;
  zone: RecipeZone;
  zone_label: string;
  wave: 1 | 2;
  runnable: boolean;
  quick_runnable?: boolean;
  default_gpu_profile: GpuProfile;
  recommended_profiles: GpuProfile[];
  description: string;
  params_schema: Record<string, string>;
  outputs: string[];
  requires_hf_token_when?: string;
}

export const RECIPES: readonly RecipeDefinition[] = [
  // Zone 1: Media, Audio & GPU Restoration
  {
    name: "download_to_drive",
    zone: "media",
    zone_label: "Media, Audio & GPU Restoration",
    wave: 1,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu"],
    description:
      "Download media/archives via yt-dlp & aria2c (YouTube, Archive.org, Waqfeya) directly into Drive.",
    params_schema: {
      urls: "string[] (required)",
      mode: "'video' | 'audio' | 'direct' (default 'video')",
      quality: "string (optional, e.g. 'best')",
      cookies_drive_id: "string (optional Drive ID in inbox/)",
      max_height: "number (optional, default 720 for video when quality not explicit)",
      prefer_h264: "boolean (default true, prioritize MP4/H.264 over AV1/VP9)",
      extract_metadata: "boolean (default true, writes yt_metadata.json via yt-dlp --dump-json)",
    },
    outputs: ["media files", "manifest.json", "optional yt_metadata.json", "SUMMARY_FOR_GEMINI.md"],
  },
  {
    name: "audio_lecture_pipeline",
    zone: "media",
    zone_label: "Media, Audio & GPU Restoration",
    wave: 1,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4", "a100"],
    description:
      "CohereLabs/cohere-transcribe-2.0 (Apache 2.0) ASR with 10ms word timestamps, VAD macro-windowing (5-8 min anti-OOM), Arabic script sanitization, and sequential isolated Pyannote speaker diarization.",
    params_schema: {
      language:
        "string | null (default 'ar'; supports 14 Cohere Transcribe 2 languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, or null/'auto' for automatic detection)",
      transcript_mode: "'clean' | 'verbatim' (default 'clean')",
      enable_diarization:
        "boolean (default true; runs isolated Pyannote diarization sequentially after ASR unload, requires HF_TOKEN when true)",
      denoise: "boolean (default false, optional Demucs vocal isolation)",
      export_srt: "boolean (default true)",
      export_anki: "boolean (default false)",
    },
    outputs: [
      "*.transcript.md ([MM:SS] + [SPEAKER_XX])",
      "*.segments.json",
      "*.words.json",
      "*.srt",
      "optional *.apkg",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "enable_diarization !== false",
  },
  {
    name: "video_multimodal_intel",
    zone: "media",
    zone_label: "Media, Audio & GPU Restoration",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "Isolated multi-venv multimodal video analysis: Faster-Whisper large-v3 ASR + 3-layer smart keyframe sampler + pluggable visual backend (Surya OCR <0.18 / Qwen3-VL-8B-Instruct / Hybrid) + temporal alignment.",
    params_schema: {
      language: "string (default 'ar'; supports 'id', 'en', 'auto')",
      visual_mode: "'slides_ocr' | 'scene_vlm' | 'hybrid' | 'omni' (default 'hybrid'; scene_vlm/hybrid use Qwen/Qwen3-VL-8B-Instruct + Surya OCR <0.18)",
      sampling_strategy: "'smart_hybrid' | 'scene_only' | 'interval' (default 'smart_hybrid')",
      max_keyframes: "number (1-300, default 90)",
      denoise: "boolean (default false, Demucs)",
      diarize: "boolean (default false, Pyannote; requires HF_TOKEN)",
      tashkeel: "boolean (default false, CATT/CAMeLBERT-Tashkeel for Arabic slides_ocr/hybrid)",
      analysis_focus: "string (optional VLM focus prompt, e.g. nahwu tables, maps, charts, visual pacing)",
      export_anki: "boolean (default false)",
      cache_upload_large: "boolean (default false; allow synchronous upload of >2.5 GB model caches on GPU jobs instead of recommending CPU bootstrap_hub)",
      needs_hf_token: "boolean (default false)",
    },
    outputs: [
      "multimodal_full.md",
      "multimodal_timeline.json",
      "transcript.srt",
      "keyframes/",
      "preview_chart.png",
      "report.pdf",
      "optional .apkg",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "diarize === true || needs_hf_token === true",
  },
  {
    name: "media_restore_upscale",
    zone: "media",
    zone_label: "Media, Audio & GPU Restoration",
    wave: 2,
    runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "GPU photo/video restoration & upscaling via Real-ESRGAN, CodeFormer (spandrel), and Practical-RIFE / ffmpeg with Before/After preview.",
    params_schema: {
      mode: "'upscale' | 'face_restore' | 'interpolate' (default 'upscale')",
      scale: "number (2 or 4, default 2)",
      fidelity: "number (0.0–1.0 CodeFormer w, default 0.7)",
      fps_multiplier: "number (2 or 4 for interpolate, default 2)",
      tile_size: "number (128–2048 tiled GPU inference, default 512)",
    },
    outputs: ["*_restored.png / .mp4", "preview_chart.png (Before/After)", "SUMMARY_FOR_GEMINI.md"],
  },
  {
    name: "hyperframes_render",
    zone: "media",
    zone_label: "Media, Audio & GPU Restoration",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4_highmem", "g4", "a100", "cpu_highram"],
    description:
      "2-stage HyperFrames long-form video pipeline (9:16/16:9, 1–15+ min): FireRedTTS3 Base/Instruct + word-level transcribe (audio_only) -> visual QA snapshots (snapshot_qa) -> segmented GPU MP4 render with checkpoint_yield & ffprobe verification (render_mp4).",
    params_schema: {
      project_id: "string (required slug [a-z0-9_-], anti-path-traversal)",
      project_source: "'drive_bundle' | 'template_manifest' (default 'drive_bundle')",
      mode: "'audio_only' | 'snapshot_qa' | 'render_mp4' (default 'snapshot_qa')",
      template_id: "string (default 'roblox_3d')",
      resolution: "'portrait' | 'landscape' | 'square' | 'from_project' (default 'from_project' for drive_bundle)",
      fps: "number (24 | 30 | 60, default 30)",
      quality: "'draft' | 'looks' | 'delivery' (default 'delivery' for render_mp4)",
      chunk_strategy: "'by_seconds' | 'by_composition' | 'single' (default 'by_seconds')",
      segment_seconds: "number (10–1800, default 120)",
      soft_slice_minutes: "number (0–180, default 25; 0 disables checkpoint_yield)",
      workers: "number (optional 1–24; auto based on VRAM/RAM: 6 on L4, 4 on t4_highmem)",
      run_check_gate: "boolean (default true; runs doctor -> lint -> check --json)",
      transcribe_vo: "boolean (default true in audio_only, false if timings.json exists)",
      scenario_manifest: "object (optional JSON manifest within MAX_PARAMS_JSON_BYTES 80 KB)",
      scene_overrides: "Record<string, string> (optional safe relative path overrides)",
      tts: "object ({ engine: 'fireredtts3'|'prebuilt_assets'|'edge_tts', variant?: 'base'|'instruct', dtype?: 'auto'|'bf16'|'fp32'|'int8', attention?: 'auto'|'sdpa'|'flash_attention', reference_audio_drive_id?, reference_text?, voice_instruction?, language?: 'id'|'en'|'ar'|'auto', pause_between_acts_sec? })",
      bgm: "object ({ source: 'prebuilt_assets'|'ace_step'|'drive_asset'|'none', prompt?, model?, bpm?, seed?, asset_filename?, duck_db?, fade_out_sec? })",
      snapshot_times: "number[] (optional timestamps in seconds for snapshot_qa)",
      needs_hf_token: "boolean (default false)",
    },
    outputs: [
      "narration.wav / mixed_audio.m4a / timings.json (audio_only)",
      "snapshots/*.png / preview_chart.png <= 256 KB (snapshot_qa)",
      "<project_id>_final.mp4 / segments/seg_XX.mp4 / preview_chart.png (render_mp4)",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },

  // Zone 2: Documents, OCR, Publishing & Big Data
  {
    name: "ocr_pdf_to_drive",
    zone: "docs",
    zone_label: "Documents, OCR, Publishing & Big Data",
    wave: 1,
    runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "cpu", "cpu_highram", "g4"],
    description:
      "Arabic/RTL PDF & book OCR: Nuqta-Arabic-OCR-4B (default GPU Arabic book VLM with faithful printed tashkil), Waraqa (CPU-only ONNX specialist for printed Arabic/turath books), and Kraken (handwritten manuscripts, Lab Meja D).",
    params_schema: {
      engine: "'nuqta' | 'waraqa' | 'kraken' (default 'nuqta'; use 'waraqa' for CPU ONNX or 'kraken' for manuscripts)",
      model_id: "string (optional HF model ID for nuqta engine; default 'SalahALHaismawi/Nuqta-Arabic-OCR-4B')",
      kraken_model: "string (optional Zenodo DOI or local .safetensors/.mlmodel path for kraken engine; default '10.5281/zenodo.10592716')",
      languages: "string[] (default ['ar', 'en']; ignored by nuqta/waraqa which are Arabic-specialized)",
      tashkeel: "boolean (default false; unnecessary for nuqta/waraqa which read printed tashkil natively)",
      outputs: "('markdown' | 'searchable_pdf' | 'epub' | 'docx' | 'jsonl' | 'html')[] (default ['markdown', 'searchable_pdf'])",
      workers: "number (optional 1-8 for waraqa CPU worker threads, default 4)",
      page_breaks: "boolean (optional for waraqa, default true to preserve strict page breaks)",
      max_pages: "number (optional max PDF pages to OCR for nuqta, default 0 = all pages)",
    },
    outputs: [
      "*.md",
      "report.pdf / searchable PDF",
      "optional .epub / .docx / .jsonl / .html",
      "SUMMARY_FOR_GEMINI.md",
    ],
  },
  {
    name: "publish_document",
    zone: "docs",
    zone_label: "Documents, OCR, Publishing & Big Data",
    wave: 2,
    runnable: true,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu"],
    description:
      "Publication-grade Arabic RTL PDF/EPUB typesetting via Typst (default), XeLaTeX (Amiri/Scheherazade), and Pandoc.",
    params_schema: {
      engine: "'typst' | 'xelatex' | 'pandoc' (default 'typst')",
      font: "string (default 'Amiri')",
      rtl: "boolean (default true)",
      title: "string (optional, inferred from H1 or filename)",
      author: "string (optional)",
      export_epub: "boolean (default false)",
      paper_size: "'a4' | 'letter' | 'b5' (default 'a4')",
    },
    outputs: ["report.pdf", "document.typ / .tex", "optional book.epub", "SUMMARY_FOR_GEMINI.md"],
  },
  {
    name: "data_crunch",
    zone: "docs",
    zone_label: "Documents, OCR, Publishing & Big Data",
    wave: 2,
    runnable: true,
    default_gpu_profile: "cpu_highram",
    recommended_profiles: ["cpu_highram", "cpu"],
    description:
      "Multi-GB CSV/TSV/Parquet/JSONL/Excel analytics using DuckDB, Polars, and Matplotlib with auto-profiling & RTL-safe charts.",
    params_schema: {
      sql_query: "string (optional DuckDB SQL; primary table aliased as 'data')",
      charts: "boolean (default true)",
      chart_x: "string (optional X column)",
      chart_y: "string (optional Y column)",
      export_csv: "boolean (default false, capped at 500k rows)",
    },
    outputs: ["output.parquet", "profile.json", "report.pdf", "preview_chart.png", "SUMMARY_FOR_GEMINI.md"],
  },
  {
    name: "obsidian_vault_builder",
    zone: "docs",
    zone_label: "Documents, OCR, Publishing & Big Data",
    wave: 2,
    runnable: true,
    quick_runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "g4"],
    description:
      "Combine 1..N OCR PDF, Shamela, OpenITI, or Markdown sources into one map-driven Obsidian Vault with GPU semantic cross-book links (Qwen3-Embedding-4B MRL 1024-d), topic hubs, JSON Canvas, RTL config, and safe new/update snapshots.",
    params_schema: {
      vault_name: "string (required for mode='new'; optional for mode='update')",
      mode: "'new' | 'update' (default 'new')",
      existing_vault_drive_id: "string (required when mode='update'; Drive folder ID, URL, or relative path)",
      additional_drive_inputs: "string[] (optional extra Drive IDs/URLs/paths to merge alongside drive_input, max 20)",
      split_strategy: "'headings' | 'pages' | 'auto' (default 'auto')",
      max_section_chars: "number (500..50000, default 8000)",
      num_themes: "number | 'auto' (default 'auto')",
      top_k_links: "number (1..15, default 5)",
      min_similarity: "number (0.0..1.0, default 0.65)",
      min_link_sim: "number (0.0..1.0, optional alias for min_similarity, default 0.65)",
      embedding_model: "string (default 'Qwen/Qwen3-Embedding-4B')",
      export_zip: "boolean (default true)",
      rtl: "boolean (default true)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: ["<vault_name>/", "optional <vault_name>.zip", "preview_chart.png", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },

  // Zone 3: Arabic & Turats Research
  {
    name: "shamela_bulk_export",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 1,
    runnable: true,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu", "cpu_highram", "t4", "t4_highmem"],
    description:
      "Bulk Arabic Turats exporter via Shamela MCP (c=1, 1.2s delay, 3s fail-fast probe) or Turath.io Portal MCP (turath_mcp: 67k+ Turath/Al-Waqfeya/Masjid Nabawi books, up to 11p/req batch window) + Drive dump extraction preserving [ج X / ص Y].",
    params_schema: {
      source: "'shamela_mcp' | 'turath_mcp' | 'drive_dump' (default 'shamela_mcp')",
      book_ids: "string[] (optional)",
      books_metadata: "Record<string, { author?: string; death_ah?: number; century_h?: number }> (optional per-book metadata overrides)",
      max_pages: "number (default 300)",
      max_pages_per_book: "number (optional, default max_pages / book_ids.length)",
      start_page: "number (default 1)",
      turath_context_window: "number (0-5, default 5; pages before/after per turath_az_get_page call, up to 11 pages/request)",
      formats: "('jsonl' | 'parquet' | 'markdown' | 'obsidian' | 'epub')[] (default ['jsonl', 'markdown'])",
      preserve_citations: "boolean (default true)",
      min_arabic_words: "number (default 5; drop empty/dot-only pages with fewer Arabic words)",
      flag_frontmatter: "boolean (default true; annotate modern editor frontmatter pages with is_frontmatter)",
      checkpoint_interval_pages: "number (optional, default 50; flush partial_<book_id>.jsonl + _checkpoint.json every N pages)",
      soft_slice_minutes: "number (optional, default 45; clean checkpoint_yield auto-continuation limit in minutes, 0 disables)",
    },
    outputs: [
      "corpus.jsonl / .parquet",
      "markdown / obsidian vault",
      "index_manifest.json",
      "SUMMARY_FOR_GEMINI.md",
    ],
  },
  {
    name: "merge_corpora",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "cpu",
    recommended_profiles: [
      "cpu",
      "cpu_highram",
      "t4",
      "t4_highmem",
      "l4",
      "l4_highmem",
      "g4",
      "a100",
      "a100_highmem",
    ],
    description:
      "Fan-in merger for multiple Shamela/OpenITI/corpus Drive folders (drive_input + drive_inputs): deterministically deduplicates by (book_id, page_id) preserving order and exports corpus.jsonl, corpus.parquet, book_<id>.md ([ج X / ص Y]), index_manifest.json, and SUMMARY_FOR_GEMINI.md.",
    params_schema: {
      formats: "('jsonl' | 'parquet' | 'markdown')[] (default ['jsonl', 'parquet', 'markdown'])",
      preserve_citations: "boolean (default true)",
      sort_books: "boolean (default true)",
      strict_sources: "boolean (default false; raise ValueError when any drive_inputs source yields 0 records)",
      min_arabic_words: "number (default 5; drop empty/dot-only pages with fewer Arabic words)",
      flag_frontmatter: "boolean (default true; annotate modern editor frontmatter pages with is_frontmatter)",
    },
    outputs: [
      "corpus.jsonl",
      "corpus.parquet",
      "book_<id>.md",
      "index_manifest.json",
      "SUMMARY_FOR_GEMINI.md",
    ],
  },
  {
    name: "lab_morphology_semantics",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "g4"],
    description:
      "Meja A (Sharf & Nahwu): CAMeL Tools (CAMeLBERT-CA / MLE), optional Stanza UD, and Qwen3-Embedding-4B (MRL 1024-d) + FAISS diachronic semantic evolution (2H–9H).",
    params_schema: {
      target_root: "string (optional Arabic root/lemma, e.g. 'عقل')",
      century_range: "[number, number] (default [2, 9])",
      mode: "'full' | 'morphology' | 'semantics' (default 'full')",
      disambiguator: "'bert' | 'mle' (default 'bert' CAMeLBERT-CA)",
      enable_stanza: "boolean (default false)",
      embedding_model: "string (default 'Qwen/Qwen3-Embedding-4B')",
      max_passages: "number (default 2000)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: ["results.parquet", "semantic.index", "optional syntax_trees.jsonl", "report.pdf", "preview_chart.png", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_acoustic_phonetics",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem"],
    description:
      "Meja B ('Ilm al-Ashwat): Parselmouth (Praat), Librosa, and w2v-bert-2.0-arabic-phoneme-asr for F0, F1/F2/F3 formants, mad/harakah ms, VOT, TextGrid & spectrograms.",
    params_schema: {
      measure_vot: "boolean (default true)",
      export_textgrid: "boolean (default true)",
      align_arabic: "boolean (default true, Arabic phoneme-level alignment via w2v-bert-2.0)",
      asr_model: "string (default 'MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr')",
      f0_min: "number (default 75)",
      f0_max: "number (default 500)",
      max_formant_hz: "number (default 5500)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: ["measurements.csv", "*.TextGrid", "preview_chart.png", "report.pdf", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_arudh_stylometry",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu", "t4", "t4_highmem", "l4", "l4_highmem"],
    description:
      "Meja C ('Arudh & Forensik): Classical 16-bahr Arabic scansion & Burrows' Delta stylometry (runs fast on CPU; use t4/l4 only when passing neural ByT5 arudh_model).",
    params_schema: {
      task: "'arudh' | 'stylometry' | 'both' (default 'both')",
      input_mode: "'auto' | 'poetry_only' | 'mixed_prose' (default 'auto')",
      max_verses: "number (default 500, applied after sanitization & poetry gate with even sampling)",
      arudh_model: "string (optional 'drive:<name>', 'models/<name>', or HF repo ID)",
      arudh_prompt_prefix: "string (default 'arudh: ')",
      needs_hf_token: "boolean (default false, for private/gated HF models)",
      poem_lines: "string[] (optional direct verses when no drive_input)",
      function_words: "string[] (optional custom huruf ma'ani list)",
      n_mfw: "number (default 100)",
      target_doc: "string (optional disputed text label for ranking)",
    },
    outputs: ["analysis.json", "preview_chart.png", "report.pdf", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "query_semantic_index",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "g4", "cpu", "cpu_highram"],
    description:
      "Fast semantic search & CausalLM reranking (Qwen/Qwen3-Embedding-4B MRL 1024-d + Qwen/Qwen3-Reranker-4B) over FAISS semantic.index or Obsidian embeddings.npz (auto re-embeds legacy vaults) with verbatim Arabic [الكتاب، ج / ص] citations.",
    params_schema: {
      queries: "string[] (required, 1-30 Arabic/research queries)",
      top_k: "number (1-100, default 10)",
      use_reranker: "boolean (default true, Qwen/Qwen3-Reranker-4B with sequential VRAM unload & Drive .tar.zst cache)",
      group_by_book: "boolean (default true)",
      embedding_model: "string (default 'Qwen/Qwen3-Embedding-4B')",
      reranker_model: "string (default 'Qwen/Qwen3-Reranker-4B')",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: ["query_results.json", "query_results.md", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_tashkil_pipeline",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4", "a100"],
    description:
      "Mass neural Arabic diacritization (CATT / CAMeLBERT-Tashkeel) over corpus.jsonl / book_*.md with harakat preservation, incremental Drive checkpoints per 50 pages, and soft-slice yield.",
    params_schema: {
      engine: "'catt' | 'camel_tashkeel' | 'auto' (default 'auto' — prioritizes CATT via catt-tashkeel / catt_model_id for Turats, with safe fallback to CAMeLBERT-MSA camel_tashkeel)",
      catt_model_id: "string (optional HF repo ID or local path for custom CATT token-classification model)",
      batch_size: "number (optional VRAM-aware batch size, 1-256)",
      preserve_existing_harakat: "boolean (default true)",
      max_pages: "number (optional page cap)",
      checkpoint_interval_pages: "number (default 50)",
      soft_slice_minutes: "number (default 45, 0 to disable soft-slice yield)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "corpus_diacritized.jsonl",
      "corpus_diacritized.parquet",
      "tashkil_stats.json",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_text_alignment",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "g4"],
    description:
      "Intertextuality (Tanassus & Muqabalah) detector across multi-book corpora via 2-stage MinHash/LSH n-gram shingling + GPU Qwen3-Embedding-4B (MRL 1024-d) dense cosine similarity with RTL matrix chart & PDF report.",
    params_schema: {
      min_ngram_jaccard: "number (0.0-1.0, default 0.35)",
      min_semantic_sim: "number (0.0-1.0, default 0.78)",
      window_words: "number (50-300, default 120; sliding paragraph window size in words)",
      overlap_words: "number (0-100, default 30; word overlap between consecutive windows)",
      match_mode: "'or' | 'and' (default 'or')",
      max_pairs_per_passage: "number (1-500, default 5, hubness cap per passage)",
      cross_book_only: "boolean (default true)",
      skip_toc: "boolean (default true; filter table-of-contents / fihris pages before alignment)",
      strip_editorial_notes: "boolean (default true; strip Shamela footnote dividers and modern muhaqqiq ta'liq before windowing)",
      deduplicate_overlapping_pairs: "boolean (default true; merge overlapping sliding-window pairs on adjacent pages)",
      max_pairs: "number (1-10000, default 500)",
      embedding_model: "string (default 'Qwen/Qwen3-Embedding-4B')",
      max_passages: "number (default 3000)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "alignments.parquet",
      "alignments.json",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_turats_network",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4"],
    description:
      "Classical Arabic PERSON/LOC/Isnad network builder (CAMeLBERT NER + kunyah/nasab normalization + NetworkX PageRank/Betweenness/communities) with GraphML & Obsidian [[wikilinks]] notes.",
    params_schema: {
      ner_model: "string (default 'CAMeL-Lab/bert-base-arabic-camelbert-mix-ner')",
      min_edge_weight: "number (default 1)",
      min_mentions: "number (default 1, filter entities with fewer mentions)",
      drop_singletons: "boolean (default false, drop degree-0 isolated nodes)",
      max_passages: "number (default 3000)",
      include_locations: "boolean (default true)",
      export_obsidian_notes: "boolean (default true)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "network.graphml",
      "entities.parquet",
      "obsidian_entity_notes.zip",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_diachronic_lexicon",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4"],
    description:
      "Meja E (Induksi Makna & Pergeseran Semantik): Token-level CAMeLBERT-CA contextual embeddings (last-4-layer mean), UMAP + HDBSCAN word sense induction, JSD & Cosine Drift across groups, and Awwal Isti'mal citations.",
    params_schema: {
      target_terms: "string[] (required, 1-30 Arabic roots/lemmas, e.g. ['عشق', 'حبب', 'هوى'])",
      group_by: "'century' | 'book' | 'region' (default 'book')",
      model_name: "string (default 'CAMeL-Lab/bert-base-arabic-camelbert-ca')",
      min_cluster_size: "number (2-200, default 5)",
      cluster_selection_method: "'auto' | 'eom' | 'leaf' (default 'auto'; fallback eom -> leaf when num_senses < 2 and occurrences >= 40)",
      max_occurrences_per_term: "number (1-10000, default 1500)",
      skip_frontmatter: "boolean (default true, skip modern editor frontmatter like مقدمة المحقق)",
      normalize_target_surface: "boolean (default true, strip الـ/tanwin/enclitics on target token in context_window)",
      mask_target_surface: "boolean (default = normalize_target_surface, mask target token with [MASK] during CAMeLBERT extraction to reduce ma'rifah/nakirah bias)",
      book_metadata: "Record<string, {death_ah?: number, century_h?: number}> (optional Shamela book_id chronological fallback)",
      shamela_metadata: "Record<string, {death_ah?: number, century_h?: number}> (optional alias for book_metadata)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "sense_clusters.parquet",
      "drift_metrics.json",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_nahwu_syntax_profiler",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "g4"],
    description:
      "Meja G (Profil Sintaksis & Uji Kaidah Nahwu): Batched Stanza Arabic UD (PADT) profiler for Jumlah Fi'liyyah vs Ismiyyah ratio, Mean Dependency Distance (MDD), tree depth, UD relation distribution, Taqdim wa Ta'khir, and cited Syart/Hal/Istithna constructions.",
    params_schema: {
      max_sentences_per_book: "number (1-50000, default 3000)",
      group_by: "'book' | 'author' | 'century' (default 'book')",
      extract_constructions: "('syart' | 'hal' | 'istithna' | 'taqdim')[] (default all 4)",
      batch_size: "number (optional VRAM-aware batch size, 0=auto, 1-512)",
      skip_frontmatter: "boolean (default true, skip cover/copyright/editor frontmatter pages)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "syntax_profile.parquet",
      "constructions.jsonl",
      "syntax_summary.json",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_vllm_linguistic_miner",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "Meja K (Ekstraktor 'Ilal, Syawahid & Anotator Massal): Isolated /tmp/venv_vllm structured-JSON batch miner with VRAM-aware Qwen3 14B/32B AWQ selection (enable_thinking=False) and 50-page incremental Drive checkpoints.",
    params_schema: {
      task_preset: "'ilal_nahwiyyah' | 'syawahid_syiriyyah' | 'speech_acts' | 'custom_schema' (default 'ilal_nahwiyyah')",
      model_id: "string (optional HF model ID; auto-defaults to 'Qwen/Qwen3-14B-AWQ' on L4 or 'Qwen/Qwen3-32B-AWQ' on A100)",
      custom_json_schema: "object (required when task_preset === 'custom_schema'; valid JSON Schema with type='object' and properties)",
      custom_instruction: "string (optional extra scholarly instruction for the system prompt)",
      skip_non_grammatical_pages: "boolean (optional for ilal_nahwiyyah, default true; pre-filter non-grammatical pages lacking nahwu/ta'lil signals)",
      max_pages: "number (1-50000, default 500)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "extractions.jsonl",
      "extractions.parquet",
      "miner_stats.json",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_balaghah_rhetoric",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "l4",
    recommended_profiles: ["cpu", "t4", "l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "Meja F (Laboratorium Balaghah, Badi' & Deteksi Majaz): Hybrid 2-layer engine — deterministic-phonological Saj', Jinas Tamm/Naqis, Tibaq/Muqabalah & Matbu'/Masnu' index + optional vLLM neural Isti'arah/Tasybih/Kinayah annotator.",
    params_schema: {
      enable_majaz_llm: "boolean (default true on L4/A100 VRAM >= 20GB, false on CPU/T4)",
      model_id: "string (optional HF model ID for neural Majaz stage; auto-selected by VRAM)",
      group_by: "'chapter' | 'book' | 'author' | 'century' (default 'chapter')",
      max_pages: "number (1-50000, default 500)",
      min_saj_run: "number (2-20, default 2, minimum rhyming fawashil chain for Saj')",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "rhetoric_profile.parquet",
      "rhetoric_examples.jsonl",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_comparative_semitic",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "t4", "t4_highmem", "g4", "cpu"],
    description:
      "Meja H (Filologi Semitik Komparatif & Uji Statistik Ishtiqaaq Akbar ala Ibn Jinni): Penyelarasan kognat Proto-Semitik (ar/he/syc/gez/akk/uga) berbobot fitur artikulatoris + uji permutasi Monte Carlo kohesi semantik (Qwen/Qwen3-Embedding-4B MRL 1024-d GPU / fallback TF-IDF CPU).",
    params_schema: {
      mode: "'cognate_alignment' | 'ishtiqaaq_akbar' | 'both' (default 'both')",
      target_roots: "string[] (optional, 1-50 Arabic triliteral/quadriliteral roots e.g. ['قول', 'قلب', 'رئة', 'ودد']; required if no cognate CSV/TSV/JSONL in drive_input)",
      languages: "('ar' | 'he' | 'syc' | 'gez' | 'akk' | 'uga')[] (default ['ar', 'he', 'syc', 'gez', 'akk'])",
      embedding_model: "string (default 'Qwen/Qwen3-Embedding-4B')",
      n_permutations: "number (100-5000, default 1000)",
      max_corpus_entries: "number (100-50000, default 5000)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "cognate_matrix.parquet",
      "semitic_analysis.json",
      "ishtiqaaq_stats.parquet",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_tahqiq_stemma",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu", "cpu_highram", "t4", "l4", "a100"],
    description:
      "Meja I (Kolasi Manuskrip, Klasifikasi Varian Taḥqīq, Rekonstruksi Stemma Codicum & Draf Ḥāshiyat al-Taḥqīq): Penyelarasan 2-15 saksi naskah (.md/.txt/.jsonl), klasifikasi taṣḥīf/taḥrīf/saqṭ (homoeoteleuton)/ziyādah/ibdāl, pohon Neighbor-Joining/UPGMA (.nwk/.graphml), dan ekspor edisi kritis Typst/Markdown/XeLaTeX.",
    params_schema: {
      base_witness: "string (optional, filename or siglum of base manuscript al-umm; defaults to longest/first witness)",
      witness_labels: "Record<string, string> (optional, filename-to-Arabic-siglum map e.g. {'ms_top.md': 'أ', 'ms_cairo.md': 'ب'})",
      normalize_orthography: "boolean (default true, ignore hamzah/alif maqsurah/harakat during alignment while preserving raw text in apparatus)",
      preprocess_markup: "boolean (default true, extract Page N markers to margin metadata and normalize <br>/<sup> tags)",
      enable_llm_ocr_cleanup: "boolean (default false; optional contextual OCR cleanup via /tmp/venv_vllm, requires GPU l4/a100)",
      export_apparatus_format: "('typst' | 'xelatex' | 'markdown')[] (default ['typst', 'markdown'])",
      max_sections: "number (1-5000, default 500)",
      needs_hf_token: "boolean (default false, for gated HF models when enable_llm_ocr_cleanup is true)",
    },
    outputs: [
      "collation_table.parquet",
      "variants.jsonl",
      "stemma.nwk",
      "stemma.graphml",
      "stemma_metrics.json",
      "critical_edition.md",
      "critical_edition.typ",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "lab_qiraat_phonology",
    zone: "turats",
    zone_label: "Arabic & Turats Research",
    wave: 2,
    runnable: true,
    default_gpu_profile: "t4",
    recommended_profiles: ["t4", "t4_highmem", "l4", "l4_highmem", "cpu"],
    description:
      "Meja J (Fonologi Akustik Qirāʾāt & Kartografi Lahajāt Klasik): Ekstraksi forman F1/F2/F3 (Praat/Parselmouth + w2v-bert-2.0-arabic-phoneme-asr) untuk peta ruang vokal fatḥ/taqlīl/imālah kubrā (Hz & Bark), normalisasi durasi madd per harakat (2/4/5/6), TextGrid, serta ekstraksi atribusi lahajāt kabilah klasik + peta skematik Jazirah Arab.",
    params_schema: {
      mode: "'audio_qiraat' | 'text_lahajat' | 'both' (default 'audio_qiraat')",
      riwayah_labels:
        "Record<string, string> (optional, e.g. {'hafs.wav': 'حفص', 'warsh.wav': 'ورش', 'kisai.wav': 'الكسائي'})",
      target_phenomena: "('imalah' | 'madd' | 'idgham' | 'tashil')[] (default ['imalah', 'madd'])",
      f0_min: "number (default 75)",
      f0_max: "number (default 500)",
      max_formant_hz: "number (default 5500)",
      reference_harakah_ms:
        "number (optional; auto-computed from median short-vowel duration per qāriʾ for ḥadr/tadwīr/taḥqīq tempo normalization)",
      asr_model:
        "string (default 'MostafaMaroof/w2v-bert-2.0-arabic-phoneme-asr')",
      tribes_filter:
        "string[] (optional for text_lahajat; defaults to 28 classical tribes & dialect regions including حجاز, تميم, هذيل, عقيل, قريش, أهل العالية, أهل مكة, أهل المدينة, أهل الحرمين)",
      max_passages: "number (100-50000, default 5000)",
      needs_hf_token: "boolean (default false, for gated HF models)",
    },
    outputs: [
      "qiraat_acoustics.parquet",
      "*.TextGrid",
      "lahajat_extractions.jsonl",
      "lahajat_matrix.parquet",
      "phonology_summary.json",
      "preview_chart.png",
      "report.pdf",
      "SUMMARY_FOR_GEMINI.md",
    ],
    requires_hf_token_when: "needs_hf_token === true",
  },

  // Zone 4: AI Training & Open Experimentation
  {
    name: "bootstrap_hub",
    zone: "ai",
    zone_label: "AI Training & Open Experimentation",
    wave: 1,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu", "t4", "t4_highmem"],
    description:
      "One-time Day-0 initializer: verifies Drive:/Colab-Hub/ tree and pre-warms core .tar.zst caches.",
    params_schema: {
      warm_caches: "string[] (optional, e.g. ['cohere_transcribe', 'surya', 'waraqa', 'nuqta', 'qwen3_vl_8b', 'vllm_env', 'ace_step', 'qwen3_embedding_4b', 'qwen3_reranker_4b', 'camelbert_ca'])",
    },
    outputs: ["bootstrap_report.json", "SUMMARY_FOR_GEMINI.md"],
  },
  {
    name: "custom_script",
    zone: "ai",
    zone_label: "AI Training & Open Experimentation",
    wave: 1,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "cpu",
    recommended_profiles: ["cpu", "cpu_highram", "t4", "t4_highmem", "l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "Full Python escape hatch (<= 64 KB) with automatic PYTHONPATH=/tmp/custom_modules, drive_input available at /tmp/job_input/ (env JOB_INPUT_DIR; single-file input also exported as JOB_INPUT_FILE), and automatic /tmp/job_output/ (env JOB_OUTPUT_DIR) upload.",
    params_schema: {
      custom_code: "string (required, <= 64 KB)",
      pip_packages: "string[] (optional)",
      needs_hf_token: "boolean (default false)",
    },
    outputs: ["all files in /tmp/job_output/ (or $JOB_OUTPUT_DIR)", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
  {
    name: "rust_build",
    zone: "ai",
    zone_label: "AI Training & Open Experimentation",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "cpu_highram",
    recommended_profiles: ["cpu_highram", "cpu"],
    description:
      "Strict CPU-pool Rust build/test/gate offloading (Ubuntu 24.04 / GLIBC 2.39, 8 vCPU, 51 GB RAM) with 2-layer Drive .tar.zst caching (rust_env_colab.tar.zst + rust_warm_cache_colab.tar.zst), dirty-flag cooldown auto-update, sccache + mold, binary + .sha256 export, and SUMMARY_FOR_GEMINI.md.",
    params_schema: {
      build_cmd:
        "string (default 'cargo build --release'; bash command executed after sourcing /opt/rust-colab/env.sh)",
      binary_paths:
        "string[] (optional relative paths inside build workspace to copy into $JOB_OUTPUT_DIR with .sha256, e.g. ['target/release/vmfree-mcp'])",
      source_subdir:
        "string (optional relative working subfolder inside extracted $JOB_INPUT_DIR)",
      auto_update: "'smart' | 'force' | 'off' (default 'smart')",
      update_cooldown_hours:
        "number (default 168; hours between smart toolchain/CLI update checks)",
      save_warm_cache:
        "boolean (default true; saves Layer 2 rust_warm_cache_colab.tar.zst on exit 0 when crates or sccache objects changed)",
    },
    outputs: [
      "copied binaries + *.sha256 (from binary_paths)",
      "SUMMARY_FOR_GEMINI.md",
    ],
  },
  {
    name: "finetune_model",
    zone: "ai",
    zone_label: "AI Training & Open Experimentation",
    wave: 2,
    runnable: true,
    quick_runnable: false,
    default_gpu_profile: "l4",
    recommended_profiles: ["l4", "l4_highmem", "g4", "a100", "a100_highmem"],
    description:
      "Unsloth QLoRA, PEFT, or ByT5 fine-tuning with epoch checkpoint streaming & final adapter upload to Drive:/Colab-Hub/models/<model_name>/.",
    params_schema: {
      base_model: "string (required HF model ID, e.g. 'google/byt5-small' or 'unsloth/Qwen2.5-3B-Instruct-bnb-4bit')",
      model_name: "string (required 1-64 chars [a-zA-Z0-9._-] inside Drive:/Colab-Hub/models/)",
      backend: "'auto' | 'unsloth' | 'byt5' | 'peft' (default 'auto')",
      epochs: "number (1-20, default 3)",
      learning_rate: "number (default 2e-4)",
      batch_size: "number (default 2)",
      grad_accum_steps: "number (default 4)",
      lora_r: "number (default 16)",
      max_seq_len: "number (default 2048)",
      eval_split: "number (default 0.05)",
      overwrite: "boolean (default false, fail fast if models/<model_name>/ non-empty)",
      allow_cpu_smoke: "boolean (default false, bypasses CUDA check for CI/smoke tests)",
      needs_hf_token: "boolean (default false, set true for gated HF models)",
    },
    outputs: ["adapter in Drive:/Colab-Hub/models/<model_name>/", "training_metrics.json", "preview_chart.png (loss curve)", "SUMMARY_FOR_GEMINI.md"],
    requires_hf_token_when: "needs_hf_token === true",
  },
] as const;

const RECIPE_MAP = new Map<string, RecipeDefinition>(
  RECIPES.map((r) => [r.name, r])
);

export function getRecipe(name: string): RecipeDefinition | undefined {
  return RECIPE_MAP.get(name);
}

export function listCapabilities(
  zone?: string,
  recipe?: string
): {
  zones: Array<{ id: RecipeZone; label: string }>;
  recipes: RecipeDefinition[];
} {
  let filtered = [...RECIPES];
  if (zone) {
    filtered = filtered.filter((r) => r.zone === zone);
  }
  if (recipe) {
    filtered = filtered.filter((r) => r.name === recipe);
  }
  return {
    zones: [
      { id: "media", label: "Zone 1: Media, Audio & GPU Restoration" },
      { id: "docs", label: "Zone 2: Documents, OCR, Publishing & Big Data" },
      { id: "turats", label: "Zone 3: Arabic & Turats Research" },
      { id: "ai", label: "Zone 4: AI Training & Open Experimentation" },
    ],
    recipes: filtered,
  };
}

export function inferRecipeFromFilename(
  name: string,
  mimeType: string
): { recipe: string; gpu_profile: GpuProfile } {
  if (mimeType === "application/vnd.google-apps.folder") {
    return { recipe: "ocr_pdf_to_drive", gpu_profile: "t4" };
  }
  const lower = name.toLowerCase();
  const ext = lower.includes(".") ? lower.slice(lower.lastIndexOf(".")) : "";

  if ([".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"].includes(ext)) {
    return { recipe: "ocr_pdf_to_drive", gpu_profile: "t4" };
  }
  if ([".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm"].includes(ext)) {
    return { recipe: "audio_lecture_pipeline", gpu_profile: "t4" };
  }
  if ([".csv", ".parquet", ".xlsx", ".tsv"].includes(ext)) {
    return { recipe: "data_crunch", gpu_profile: "cpu_highram" };
  }
  if ([".md", ".markdown", ".tex", ".typ", ".docx"].includes(ext)) {
    return { recipe: "publish_document", gpu_profile: "cpu" };
  }
  if ([".zip", ".bok", ".sqlite", ".db", ".jsonl", ".txt"].includes(ext)) {
    return { recipe: "shamela_bulk_export", gpu_profile: "cpu" };
  }
  return { recipe: "ocr_pdf_to_drive", gpu_profile: "t4" };
}
