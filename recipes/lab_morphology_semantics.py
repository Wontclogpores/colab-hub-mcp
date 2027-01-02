"""Wave 2 Recipe (Zone 3 — Meja A): Arabic Morphology (CAMeLBERT-CA / MLE), Stanza UD, and Diachronic Semantics (Qwen3-Embedding-4B + FAISS)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from corpus_loader import load_corpus_records
from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv
try:
    from drive_io import hf_model_bundle_name
except ImportError:
    from runner.drive_io import hf_model_bundle_name

RECIPE_META = {
    "name": "lab_morphology_semantics",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_EMBEDDING_DIM = 1024

CORPUS_EXTS = (".jsonl", ".txt", ".md", ".markdown", ".ara1")
IGNORED_CAMEL_ROOTS = frozenset({"NTWS", "PUNC", "O", "DIGIT", "FOREIGN", "NA", "UNK", "NOAN"})
CAMEL_ROOT_PLACEHOLDER_MAP: Dict[str, str] = {
    "ق#ل": "قول",
    "#نن": "أنن",
    "عل#": "علو",
    "#صل": "أصل",
    "ك#ن": "كون",
    "س#ر": "سير",
    "ج#ء": "جيء",
    "ر#ي": "رأي",
    "ش#ء": "شيء",
    "#خذ": "أخذ",
    "#كل": "أكل",
    "#مر": "أمر",
    "#من": "أمن",
    "#تي": "أتي",
    "دع#": "دعو",
    "بن#": "بني",
    "هد#": "هدي",
    "رم#": "رمي",
    "قض#": "قضي",
    "رض#": "رضو",
    "سم#": "سمو",
    "نج#": "نجو",
}
_CONTENT_POS_SET = frozenset({"noun", "verb", "adj", "noun_prop", "adj_comp", "verb_pseudo"})
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")


def normalize_camel_root(raw_root: str) -> str:
    """Normalize CAMeL Tools '#' weak/hamza root placeholders to standard Arabic dictionary roots."""
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", (raw_root or "").replace(".", "")).strip()
    if not cleaned:
        return ""
    if cleaned in CAMEL_ROOT_PLACEHOLDER_MAP:
        return CAMEL_ROOT_PLACEHOLDER_MAP[cleaned]
    if "#" in cleaned:
        if cleaned.startswith("#"):
            return "أ" + cleaned[1:].replace("#", "و")
        return cleaned.replace("#", "و")
    return cleaned


def is_valid_arabic_root(raw_root: str) -> bool:
    """Return True for genuine Arabic roots while filtering CAMeL pseudo-tags (PUNC, O, NTWS, etc.)."""
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", (raw_root or "").replace(".", "")).strip()
    if not cleaned:
        return False
    if cleaned.upper() in IGNORED_CAMEL_ROOTS:
        return False
    return bool(_ARABIC_LETTER_RE.search(cleaned))


def discover_parquet_files(input_dir: Path) -> List[Path]:
    return sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".parquet")


def extract_hijri_century(record: Dict[str, Any], filename: str) -> Optional[int]:
    """Extract Hijri century from JSONL metadata fields or OpenITI filename prefix (e.g. 0310Tabari -> 4)."""
    for key in ("century_h", "author_century_h", "century"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    for key in ("death_ah", "date_ah", "year_h"):
        val = record.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return (int(val) - 1) // 100 + 1

    m = re.match(r"^(\d{4})[A-Za-z]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return (year_ah - 1) // 100 + 1
    return None


def _format_citation(rec: Dict[str, Any], fallback_id: str) -> str:
    if rec.get("citation"):
        return str(rec["citation"])
    vol = rec.get("vol") or rec.get("volume") or rec.get("part")
    page = rec.get("page") or rec.get("page_num")
    if vol is not None and page is not None:
        return f"[ج {vol} / ص {page}]"
    if page is not None:
        return f"[ص {page}]"
    return fallback_id


def normalize_target_root_variants(raw_root: str, disambig: Any = None) -> Tuple[str, set]:
    """Normalize a user-supplied target_root (dotted 'ب.ي.ن', undotted 'بين', or masdar 'بيان').

    Returns `(canonical_root, match_candidates)` so both dotted/undotted roots and masdar inputs
    match all derivations cleanly.
    """
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", raw_root or "").strip()
    cleaned = re.sub(r"[إأآٱ]", "ا", cleaned).replace("ى", "ي")
    if not cleaned:
        return "", set()
    undotted = cleaned.replace(".", "").replace(" ", "")
    candidates = {undotted}
    if "." in cleaned:
        candidates.add(cleaned)

    canonical = undotted
    # If input looks like a 4+ letter surface/masdar form (e.g. 'بيان'), ask CAMeL disambiguator first
    if disambig is not None and "." not in cleaned and len(undotted) >= 4:
        try:
            res = disambig.disambiguate([cleaned])
            if res and res[0].analyses:
                r_raw = str(res[0].analyses[0].analysis.get("root") or "")
                r_clean = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", r_raw)
                r_clean = re.sub(r"[إأآٱ]", "ا", r_clean).replace("ى", "ي").replace(".", "").strip()
                if r_clean and len(r_clean) >= 3 and r_clean.upper() not in ("NTWS", "OOV", "UNK"):
                    canonical = r_clean
                    candidates.add(r_clean)
        except Exception:
            pass

    # Deterministic fallback for common 4-letter masdar patterns (بيان -> بين, كلام -> كلم)
    if len(canonical) == 4 and canonical[2] in ("ا", "و", "ي") and canonical[0] != "ا":
        tri = canonical[0] + canonical[1] + canonical[3]
        canonical = tri
        candidates.add(tri)

    if len(canonical) in (3, 4):
        candidates.add(".".join(canonical))
    return canonical, candidates


def load_corpus_passages(input_dir: Path, max_passages: int = 2000) -> List[Dict[str, Any]]:
    """Load Arabic corpus passages via shared runner/corpus_loader.py with strict format precedence."""
    records = load_corpus_records(input_dir, max_pages=max_passages, min_chars=10)
    passages: List[Dict[str, Any]] = []
    for rec in records:
        passages.append(
            {
                "page_id": rec["page_id"],
                "doc_id": rec["book_id"],
                "book_id": rec["book_id"],
                "book_title": rec["book_title"],
                "author": rec.get("author", ""),
                "death_ah": rec.get("death_ah"),
                "juz": rec.get("juz", rec.get("volume")),
                "volume": rec.get("volume"),
                "page": rec.get("page"),
                "chapter": rec["chapter"],
                "source_file": rec["source_file"],
                "citation": _format_citation(
                    {"vol": rec["volume"], "page": rec["page"]},
                    rec["page_id"],
                ),
                "century_h": rec["century_h"],
                "text": str(rec["text"])[:2000],
            }
        )
    return passages


_STAGE_WORKER = r'''
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])
import reporting

stage = cfg["stage"]
output_dir = Path(cfg["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)


def _norm_ar(s: str) -> str:
    s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", s or "")
    s = re.sub(r"[إأآا]", "ا", s)
    return s.strip()


_IGNORED_ROOTS = frozenset({"NTWS", "PUNC", "O", "DIGIT", "FOREIGN", "NA", "UNK", "NOAN"})
_CONTENT_POS = frozenset({"noun", "verb", "adj", "noun_prop", "adj_comp", "verb_pseudo"})
_PLACEHOLDER_ROOT_MAP = {
    "ق#ل": "قول", "#نن": "أنن", "عل#": "علو", "#صل": "أصل", "ك#ن": "كون",
    "س#ر": "سير", "ج#ء": "جيء", "ر#ي": "رأي", "ش#ء": "شيء", "#خذ": "أخذ",
    "#كل": "أكل", "#مر": "أمر", "#من": "أمن", "#تي": "أتي", "دع#": "دعو",
    "بن#": "بني", "هد#": "هدي", "رم#": "رمي", "قض#": "قضي", "رض#": "رضو",
    "سم#": "سمو", "نج#": "نجو",
}
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")


def _norm_camel_root(raw_root: str) -> str:
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", (raw_root or "").replace(".", "")).strip()
    if cleaned in _PLACEHOLDER_ROOT_MAP:
        return _PLACEHOLDER_ROOT_MAP[cleaned]
    if "#" in cleaned:
        return ("أ" + cleaned[1:].replace("#", "و")) if cleaned.startswith("#") else cleaned.replace("#", "و")
    return _norm_ar(cleaned)


def _is_valid_root(r: str) -> bool:
    if not r or r.upper() in _IGNORED_ROOTS:
        return False
    return bool(_ARABIC_LETTER_RE.search(r))


if stage == "morphology":
    import shutil
    passages = json.loads(Path(cfg["passages_path"]).read_text(encoding="utf-8"))
    parquet_files = cfg.get("parquet_files") or []
    max_passages = int(cfg.get("max_passages") or 2000)
    if parquet_files and len(passages) < max_passages:
        import polars as pl
        for pf in parquet_files:
            if len(passages) >= max_passages:
                break
            df_p = pl.read_parquet(pf)
            text_col = next((c for c in ("text", "body", "content") if c in df_p.columns), None)
            if not text_col:
                continue
            for idx, row in enumerate(df_p.head(max_passages - len(passages)).iter_rows(named=True)):
                txt = str(row.get(text_col) or "").strip()
                if not txt:
                    continue
                ch = row.get("century_h") or row.get("author_century_h")
                passages.append(
                    {
                        "doc_id": str(row.get("book_id") or Path(pf).stem),
                        "source_file": Path(pf).name,
                        "citation": str(row.get("citation") or f"{Path(pf).stem}:{idx + 1}"),
                        "century_h": int(ch) if isinstance(ch, (int, float)) and ch > 0 else None,
                        "text": txt[:2000],
                    }
                )
    disambig_mode = cfg.get("disambiguator", "bert")
    raw_target_root = str(cfg.get("target_root") or "").strip()

    # Resolve camel_data inside the active uv venv bin directory (not bare PATH)
    venv_camel_data = Path(sys.executable).parent / ("camel_data.exe" if os.name == "nt" else "camel_data")
    camel_data_bin = str(venv_camel_data) if venv_camel_data.exists() else shutil.which("camel_data")
    camel_data_dir = Path(os.environ.get("CAMEL_TOOLS_DATA", "/tmp/lab_cache/camel"))
    if camel_data_bin and (not camel_data_dir.exists() or not any(camel_data_dir.rglob("*"))):
        try:
            # Always install publicly available MSA r13 DB + MLE fallback; add BERT MSA if requested
            subprocess.run([camel_data_bin, "-i", "morphology-db-msa-r13"], check=False)
            subprocess.run([camel_data_bin, "-i", "disambig-mle-calima-msa-r13"], check=False)
            if disambig_mode == "bert":
                subprocess.run([camel_data_bin, "-i", "disambig-bert-unfactored-msa"], check=False)
        except Exception:
            pass

    import torch as _torch
    use_gpu = bool(_torch.cuda.is_available())
    disambig_device = "cuda" if use_gpu else "cpu"
    disambig = None
    try:
        if disambig_mode == "bert":
            from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
            disambig = BERTUnfactoredDisambiguator.pretrained("msa", use_gpu=use_gpu)
        else:
            from camel_tools.disambig.mle import MLEDisambiguator
            disambig = MLEDisambiguator.pretrained("calima-msa-r13")
            disambig_device = "cpu"
    except Exception:
        try:
            from camel_tools.disambig.mle import MLEDisambiguator
            disambig = MLEDisambiguator.pretrained("calima-msa-r13")
            disambig_device = "cpu"
        except Exception:
            disambig = None
            disambig_device = "none"

    print(f"[lab_morphology_semantics] disambiguator={disambig_mode} device={disambig_device} use_gpu={use_gpu}", flush=True)

    # Normalize target_root (supports 'ب.ي.ن', 'بين', or masdar 'بيان' -> canonical triliteral 'بين')
    target_root = _norm_camel_root(raw_target_root)
    target_candidates = {target_root} if target_root else set()
    if raw_target_root:
        if disambig is not None and "." not in raw_target_root and len(target_root) >= 4:
            try:
                tr_res = disambig.disambiguate([raw_target_root])
                if tr_res and tr_res[0].analyses:
                    r_cand = _norm_camel_root(str(tr_res[0].analyses[0].analysis.get("root") or ""))
                    if _is_valid_root(r_cand):
                        target_root = r_cand
                        target_candidates.add(r_cand)
            except Exception:
                pass
        if len(target_root) == 4 and target_root[2] in ("ا", "و", "ي") and target_root[0] != "ا":
            tri = target_root[0] + target_root[1] + target_root[3]
            target_root = tri
            target_candidates.add(tri)
        if len(target_root) in (3, 4):
            target_candidates.add(".".join(target_root))

    from camel_tools.tokenizers.word import simple_word_tokenize

    _FUNCTION_STOP_ROOTS = frozenset({
        "من", "انن", "فو", "لو", "الو", "في", "علي", "الي", "عن", "كون", "كان", "ليس",
        "هذا", "ذلك", "التي", "الذي", "قد", "لم", "لن", "ما", "لا", "ان", "او", "ثم",
    })
    _FUNCTION_POS = frozenset({"prep", "conj", "conj_sub", "part", "part_neg", "part_verb", "part_fut", "part_interrog", "pron", "pron_dem", "pron_rel", "pron_interrog", "punc"})

    matched = []
    root_freq = Counter()
    content_root_freq = Counter()
    function_root_freq = Counter()
    pos_freq = Counter()

    for p in passages:
        tokens = simple_word_tokenize(p["text"])[:256]
        roots = []
        lemmas = []
        pos_counts = Counter()
        if disambig is not None and tokens:
            try:
                disambig_out = disambig.disambiguate(tokens)
                for dw in disambig_out:
                    if dw.analyses:
                        a = dw.analyses[0].analysis
                        r = _norm_camel_root(str(a.get("root") or ""))
                        l = _norm_ar(str(a.get("lex") or ""))
                        pos = str(a.get("pos") or "unk").lower()
                        if _is_valid_root(r):
                            roots.append(r)
                            root_freq[r] += 1
                            if pos in _CONTENT_POS and pos not in _FUNCTION_POS and r not in _FUNCTION_STOP_ROOTS:
                                content_root_freq[r] += 1
                            else:
                                function_root_freq[r] += 1
                        if l and l.upper() not in _IGNORED_ROOTS:
                            lemmas.append(l)
                        pos_counts[pos] += 1
                        pos_freq[pos] += 1
            except Exception:
                pass
        else:
            for tok in tokens:
                nt = _norm_ar(tok)
                if len(nt) >= 3 and _is_valid_root(nt):
                    roots.append(nt)
                    root_freq[nt] += 1
                    if nt not in _FUNCTION_STOP_ROOTS:
                        content_root_freq[nt] += 1

        is_hit = True
        if target_candidates:
            norm_text = _norm_ar(p["text"])
            root_set = set(roots)
            lemma_set = set(lemmas)
            is_hit = bool(
                (target_candidates & root_set)
                or (target_candidates & lemma_set)
                or any(c and "." not in c and c in norm_text for c in target_candidates)
            )
        if is_hit:
            matched.append(
                {
                    **p,
                    "roots": roots[:40],
                    "lemmas": lemmas[:40],
                    "pos_counts": dict(pos_counts),
                }
            )

    display_roots = content_root_freq.most_common(25) or root_freq.most_common(25)
    highlights = [
        f"Analyzed {len(passages)} passages ({len(matched)} matched target root `{target_root or 'ALL'}` from input `{raw_target_root or 'ALL'}`).",
        f"Disambiguator: `{disambig_mode if disambig is not None else 'surface_fallback'}` on `{disambig_device}`.",
        f"Top content roots: {', '.join(f'{r} ({c})' for r, c in display_roots[:6]) or 'n/a'}.",
    ]
    if disambig is None:
        highlights.append("WARNING: CAMeL Tools disambiguator unavailable — fell back to surface_fallback.")

    out_obj = {
        "total_passages": len(passages),
        "matched_count": len(matched),
        "target_root_input": raw_target_root,
        "target_root_canonical": target_root,
        "disambiguator_used": disambig_mode if disambig is not None else "surface_fallback",
        "disambiguator_device": disambig_device,
        "top_roots": display_roots,
        "top_content_roots": content_root_freq.most_common(25),
        "top_function_roots": function_root_freq.most_common(15),
        "pos_distribution": dict(pos_freq.most_common(15)),
        "matched": matched,
        "highlights": highlights,
    }
    Path(cfg["morph_out"]).write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")

    if cfg.get("mode") == "morphology":
        import polars as pl
        rows = [
            {
                "doc_id": m["doc_id"],
                "book_id": m.get("book_id") or m["doc_id"],
                "book_title": m.get("book_title") or m["doc_id"],
                "author": m.get("author", ""),
                "death_ah": m.get("death_ah"),
                "juz": m.get("juz", m.get("volume")),
                "page": m.get("page"),
                "citation": m["citation"],
                "century_h": m.get("century_h"),
                "text": m["text"],
                "roots": " ".join(m.get("roots") or []),
            }
            for m in matched
        ] or [
            {
                "doc_id": "",
                "book_id": "",
                "book_title": "",
                "author": "",
                "death_ah": None,
                "juz": None,
                "page": None,
                "citation": "",
                "century_h": None,
                "text": "",
                "roots": "",
            }
        ]
        pl.DataFrame(rows).write_parquet(output_dir / "results.parquet")
        reporting.render_report_pdf(
            output_dir,
            title=f"Meja A Morphology Report ({target_root or 'Corpus'})",
            sections=[("Summary", "\n".join(out_obj["highlights"]))],
            rtl=True,
        )

elif stage == "semantics":
    import faiss
    import matplotlib
    import gc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import torch
    from sentence_transformers import SentenceTransformer

    hf_root = Path(cfg.get("hf_cache_dir") or os.environ.get("HF_HOME") or "/tmp/hf_cache")
    hub_dir = hf_root / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(hf_root)
    os.environ.pop("TRANSFORMERS_CACHE", None)

    morph_data = json.loads(Path(cfg["morph_out"]).read_text(encoding="utf-8"))
    matched = morph_data.get("matched") or []
    c_start, c_end = cfg.get("century_range") or [2, 9]
    emb_model = cfg.get("embedding_model") or "Qwen/Qwen3-Embedding-4B"
    truncate_dim = int(cfg.get("truncate_dim") or 1024)
    target_root = cfg.get("target_root") or "Corpus"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st_kwargs = {
        "device": device,
        "truncate_dim": truncate_dim,
        "tokenizer_kwargs": {"padding_side": "left"},
    }
    if device == "cuda":
        st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    model = SentenceTransformer(emb_model, **st_kwargs)

    texts = [m["text"] for m in matched]
    try:
        if texts:
            embs = None
            for bs in (32, 16, 8, 4, 1):
                try:
                    embs = model.encode(
                        texts,
                        normalize_embeddings=True,
                        batch_size=bs,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                        torch.cuda.empty_cache()
                        continue
                    raise
            embs = np.asarray(embs, dtype="float32")
            index = faiss.IndexFlatIP(embs.shape[1])
            index.add(embs)
            faiss.write_index(index, str(output_dir / "semantic.index"))
        else:
            embs = np.zeros((0, 1), dtype="float32")
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    by_cent = defaultdict(list)
    for idx, m in enumerate(matched):
        ch = m.get("century_h")
        if ch is not None and c_start <= ch <= c_end:
            by_cent[int(ch)].append(idx)

    centuries = sorted(by_cent.keys())
    centroids = {}
    for c in centuries:
        vec = embs[by_cent[c]].mean(axis=0)
        norm = np.linalg.norm(vec)
        centroids[c] = vec / norm if norm > 0 else vec

    drift = []
    for i in range(1, len(centuries)):
        c_prev, c_cur = centuries[i - 1], centuries[i]
        cos_sim = float(np.dot(centroids[c_prev], centroids[c_cur]))
        drift.append({"from_h": c_prev, "to_h": c_cur, "cosine_shift": round(1.0 - cos_sim, 4)})

    rows = [
        {
            "doc_id": m["doc_id"],
            "book_id": m.get("book_id") or m["doc_id"],
            "book_title": m.get("book_title") or m["doc_id"],
            "author": m.get("author", ""),
            "death_ah": m.get("death_ah"),
            "juz": m.get("juz", m.get("volume")),
            "page": m.get("page"),
            "citation": m["citation"],
            "century_h": m.get("century_h"),
            "text": m["text"],
            "roots": " ".join(m.get("roots") or []),
        }
        for m in matched
    ] or [
        {
            "doc_id": "",
            "book_id": "",
            "book_title": "",
            "author": "",
            "death_ah": None,
            "juz": None,
            "page": None,
            "citation": "",
            "century_h": None,
            "text": "",
            "roots": "",
        }
    ]
    pl.DataFrame(rows).write_parquet(output_dir / "results.parquet")

    reporting.configure_matplotlib_arabic_font()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if centuries:
        axes[0].bar([f"{c}H" for c in centuries], [len(by_cent[c]) for c in centuries], color="#2563eb")
        axes[0].set_title(reporting.format_arabic_label(f"Occurrences by Century ({target_root})"))
    else:
        top_r = morph_data.get("top_roots") or []
        if top_r:
            axes[0].barh([reporting.format_arabic_label(r) for r, _ in top_r[:10]][::-1], [c for _, c in top_r[:10]][::-1], color="#2563eb")
        axes[0].set_title(reporting.format_arabic_label("Top Morphological Roots"))

    if drift:
        axes[1].plot([f"{d['from_h']}H->{d['to_h']}H" for d in drift], [d["cosine_shift"] for d in drift], marker="o", color="#dc2626")
        axes[1].set_title(reporting.shape_arabic_text(f"Diachronic Semantic Shift ({target_root})"))
        axes[1].set_ylabel("1 - Cosine Similarity")
    else:
        pos_d = morph_data.get("pos_distribution") or {"passages": len(matched)}
        axes[1].bar(list(pos_d.keys())[:8], list(pos_d.values())[:8], color="#0d9488")
        axes[1].set_title("POS Distribution")
        axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    chart_path = reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")

    highlights = list(morph_data.get("highlights") or [])
    highlights.append(f"Embedded {len(texts)} passages with `{emb_model}` on `{device}` into `semantic.index`.")
    if drift:
        max_d = max(drift, key=lambda x: x["cosine_shift"])
        highlights.append(
            f"Largest semantic shift: {max_d['from_h']}H -> {max_d['to_h']}H (cosine shift = {max_d['cosine_shift']})."
        )

    rep_quotes = [f"- ({m.get('century_h') or '?'}H) {m['citation']}: {m['text'][:160]}" for m in matched[:8]]
    reporting.render_report_pdf(
        output_dir,
        title=f"Meja A Morphology & Semantic Evolution ({target_root})",
        sections=[
            ("Key Findings", "\n".join(highlights)),
            ("Representative Citations", "\n".join(rep_quotes) or "No matched passages."),
        ],
        image_paths=[chart_path],
        rtl=True,
    )
    Path(cfg["sem_out"]).write_text(json.dumps({"drift": drift, "highlights": highlights}, ensure_ascii=False), encoding="utf-8")

elif stage == "stanza":
    import stanza

    morph_data = json.loads(Path(cfg["morph_out"]).read_text(encoding="utf-8"))
    matched = (morph_data.get("matched") or [])[:200]
    nlp = stanza.Pipeline("ar", processors="tokenize,pos,lemma,depparse", verbose=False)
    out_file = output_dir / "syntax_trees.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for m in matched:
            doc = nlp(m["text"][:400])
            deps = [
                {"text": w.text, "upos": w.upos, "head": w.head, "deprel": w.deprel}
                for s in doc.sentences
                for w in s.words
            ]
            fh.write(json.dumps({"citation": m["citation"], "century_h": m.get("century_h"), "deps": deps}, ensure_ascii=False) + "\n")
'''


def _run_worker_stage(py_bin: Path, worker_py: Path, cfg_path: Path, stage_name: str) -> None:
    res = subprocess.run(
        [str(py_bin), str(worker_py), str(cfg_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        tail = (
            (getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")
        ).strip()[-3000:]
        raise RuntimeError(f"Meja A stage '{stage_name}' gagal (exit {res.returncode}):\n{tail}")


def run(ctx: Any) -> None:
    mode = str(ctx.params.get("mode") or "full").lower()
    if mode not in ("full", "morphology", "semantics"):
        raise ValueError(f"Mode tidak valid: '{mode}'. Gunakan 'full', 'morphology', atau 'semantics'.")
    disambiguator = str(ctx.params.get("disambiguator") or "bert").lower()
    if disambiguator not in ("bert", "mle"):
        raise ValueError(f"Disambiguator tidak valid: '{disambiguator}'. Gunakan 'bert' atau 'mle'.")

    target_root = str(ctx.params.get("target_root") or "").strip()
    century_range = list(ctx.params.get("century_range") or [2, 9])
    enable_stanza = bool(ctx.params.get("enable_stanza", False))
    embedding_model = str(ctx.params.get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
    max_passages = max(1, min(10_000, int(ctx.params.get("max_passages") or 2000)))

    passages = load_corpus_passages(ctx.input_dir, max_passages=max_passages)
    parquet_files = [str(p) for p in discover_parquet_files(ctx.input_dir)]
    if not passages and not parquet_files:
        raise FileNotFoundError("Tidak ada korpus teks (.jsonl/.parquet/.mARkdown/.txt/.md) ditemukan pada drive_input.")

    if ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    camel_bundle = f"camel_data_{disambiguator}"
    hf_bundle = hf_model_bundle_name(embedding_model)
    hf_synced = False
    if ctx.cache_hf_to_drive and ctx.drive_io:
        ctx.report_progress(10, f"Menyinkronkan cache {camel_bundle} & {hf_bundle} dari Google Drive...")
        ctx.drive_io.sync_cache_bundle(camel_bundle, ctx.cache_dir / "camel")
        if mode in ("full", "semantics"):
            if hasattr(ctx.drive_io, "sync_hf_model_cache"):
                hf_synced = bool(ctx.drive_io.sync_hf_model_cache(embedding_model, ctx.cache_dir / "hf"))
            else:
                hf_synced = bool(ctx.drive_io.sync_cache_bundle(hf_bundle, ctx.cache_dir / "hf"))

    packages = [
        "camel-tools",
        "polars",
        "pyarrow",
        "matplotlib",
        "scikit-learn",
        "arabic-reshaper",
        "python-bidi",
        "fpdf2",
        "uharfbuzz",
    ]
    if mode in ("full", "semantics") or disambiguator == "bert":
        packages.append("transformers")
    if mode in ("full", "semantics"):
        packages.extend(["sentence-transformers", "faiss-cpu"])
    if enable_stanza:
        packages.append("stanza")

    ctx.report_progress(20, "Menyiapkan environment uv untuk Meja A (CAMeL Tools + FAISS)...")
    constraints = Path("/tmp/colab_hub/recipes/constraints/lab_morphology_semantics.txt")
    py_bin = ensure_recipe_venv(
        "lab_morphology_semantics",
        packages=packages,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    runner_dir = str(Path(__file__).resolve().parents[1] / "runner")
    highlights: List[str] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "meja_a_worker.py"
        worker_py.write_text(_STAGE_WORKER, encoding="utf-8")
        passages_path = tdir / "passages.json"
        passages_path.write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")
        morph_out = tdir / "morph_out.json"
        sem_out = tdir / "sem_out.json"

        # Stage 1: Morphology in its own subprocess so GPU VRAM is 100% freed before bge-m3!
        if mode in ("full", "morphology"):
            ctx.report_progress(35, f"Menjalankan analisis morfologi Arab ({disambiguator.upper()})...")
            cfg1 = tdir / "cfg_morph.json"
            cfg1.write_text(
                json.dumps(
                    {
                        "stage": "morphology",
                        "runner_dir": runner_dir,
                        "output_dir": str(ctx.output_dir),
                        "passages_path": str(passages_path),
                        "parquet_files": parquet_files,
                        "max_passages": max_passages,
                        "morph_out": str(morph_out),
                        "target_root": target_root,
                        "disambiguator": disambiguator,
                        "mode": mode,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _run_worker_stage(py_bin, worker_py, cfg1, "morphology")
            ctx.save_checkpoint({"stage": "morphology_done", "target_root": target_root})
            if morph_out.exists():
                m_res = json.loads(morph_out.read_text(encoding="utf-8"))
                highlights.extend(m_res.get("highlights") or [])
        else:
            morph_out.write_text(json.dumps({"matched": passages, "highlights": []}), encoding="utf-8")

        # Stage 2: Semantics in a fresh subprocess (clean VRAM for bge-m3 + FAISS)
        if mode in ("full", "semantics"):
            ctx.report_progress(65, f"Menjalankan embedding semantik diakronik ({embedding_model}) + FAISS...")
            cfg2 = tdir / "cfg_sem.json"
            cfg2.write_text(
                json.dumps(
                    {
                        "stage": "semantics",
                        "runner_dir": runner_dir,
                        "output_dir": str(ctx.output_dir),
                        "morph_out": str(morph_out),
                        "sem_out": str(sem_out),
                        "target_root": target_root,
                        "century_range": century_range,
                        "embedding_model": embedding_model,
                        "truncate_dim": DEFAULT_EMBEDDING_DIM,
                        "hf_cache_dir": str(ctx.cache_dir / "hf"),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _run_worker_stage(py_bin, worker_py, cfg2, "semantics")
            if sem_out.exists():
                s_res = json.loads(sem_out.read_text(encoding="utf-8"))
                highlights = list(s_res.get("highlights") or highlights)

        # Stage 3: Optional Stanza dependency parsing
        if enable_stanza:
            ctx.report_progress(82, "Menjalankan Stanza Arabic UD dependency parsing...")
            cfg3 = tdir / "cfg_stanza.json"
            cfg3.write_text(
                json.dumps(
                    {
                        "stage": "stanza",
                        "runner_dir": runner_dir,
                        "output_dir": str(ctx.output_dir),
                        "morph_out": str(morph_out),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _run_worker_stage(py_bin, worker_py, cfg3, "stanza")

    if ctx.cache_hf_to_drive and ctx.drive_io:
        if (ctx.cache_dir / "camel").exists():
            ctx.drive_io.upload_cache_bundle_atomic(camel_bundle, ctx.cache_dir / "camel")
        if mode in ("full", "semantics") and not hf_synced and (ctx.cache_dir / "hf").exists():
            if hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
                ctx.drive_io.upload_hf_model_cache_atomic(embedding_model, ctx.cache_dir / "hf")
            else:
                ctx.drive_io.upload_cache_bundle_atomic(hf_bundle, ctx.cache_dir / "hf")

    write_summary_markdown(
        ctx.output_dir,
        title=f"Meja A — Morphology & Diachronic Semantics ({target_root or 'Full Corpus'})",
        metadata={
            "mode": mode,
            "disambiguator": disambiguator,
            "target_root": target_root or "(all)",
            "century_range": century_range,
            "embedding_model": embedding_model if mode in ("full", "semantics") else "none",
            "passages_loaded": len(passages),
            "enable_stanza": enable_stanza,
        },
        highlights=highlights or ["Analisis Meja A selesai."],
    )
    ctx.report_progress(92, "Meja A selesai.")
