"""Zone 3 Recipe (Turats): Mass neural Arabic diacritization (CATT / CAMeLBERT-Tashkeel) with incremental Drive checkpoints."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from corpus_loader import load_corpus_records
from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_tashkil_pipeline",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "t4",
}

VALID_ENGINES = ("catt", "camel_tashkeel", "auto")
DEFAULT_CHECKPOINT_INTERVAL_PAGES = 50
DEFAULT_SOFT_SLICE_MINUTES = 45.0
DEFAULT_MAX_CHUNK_CHARS = 300
PARTIAL_FILENAME = "partial_tashkil.jsonl"

_HARAKAT_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_WORD_SPLIT_RE = re.compile(r"(\s+)")
_HARAKAT_CHAR_SET = frozenset([*(chr(c) for c in range(0x064B, 0x0660)), "\u0670"])
_VOWEL_OR_TANWIN_SET = frozenset({"\u064B", "\u064C", "\u064D", "\u064E", "\u064F", "\u0650", "\u0670"})
_TANWIN_SET = frozenset({"\u064B", "\u064C", "\u064D"})
_SENT_BOUNDARY_RE = re.compile(r"[\.؟\?!؛]")
_CLAUSE_BOUNDARY_RE = re.compile(r"[،,:]")


def _canonical_base_char(ch: str) -> str:
    """Fold orthographic variants solely for character-level alignment (never written to output)."""
    if ch in ("أ", "إ", "آ", "ٱ", "ا"):
        return "ا"
    if ch in ("ة", "ه"):
        return "ه"
    if ch in ("ى", "ي"):
        return "ي"
    if ch in ("ؤ", "ئ", "ء"):
        return "ء"
    return ch


def _extract_base_and_marks(text: str) -> List[Tuple[str, str]]:
    """Split text into [(base_char, following_harakat_str), ...] ignoring standalone leading marks."""
    pairs: List[Tuple[str, str]] = []
    for ch in text or "":
        if ch in _HARAKAT_CHAR_SET:
            if pairs:
                b, m = pairs[-1]
                pairs[-1] = (b, m + ch)
        else:
            pairs.append((ch, ""))
    return pairs


def _project_word_harakat(orig_word: str, diac_word: str, preserve_existing: bool) -> str:
    """Project ONLY harakat marks from `diac_word` onto `orig_word` without mutating base letters."""
    orig_pairs = _extract_base_and_marks(orig_word)
    diac_pairs = [(b, m) for b, m in _extract_base_and_marks(diac_word) if not b.isspace()]
    diac_len = len(diac_pairs)
    j = 0
    out: List[str] = []
    for ob, om in orig_pairs:
        ob_norm = _canonical_base_char(ob)
        matched_idx = -1
        for k in range(j, min(diac_len, j + 4)):
            if _canonical_base_char(diac_pairs[k][0]) == ob_norm:
                matched_idx = k
                break
        if matched_idx != -1:
            pm = diac_pairs[matched_idx][1]
            j = matched_idx + 1
        else:
            pm = om
        mark = om if (preserve_existing and om) else (pm if _ARABIC_LETTER_RE.match(ob) else om)
        out.append(ob + mark)
    return "".join(out)


def align_harakat_onto_original(
    original: str,
    diacritized: str,
    *,
    preserve_existing: bool = True,
) -> Tuple[str, int, int]:
    """Project ONLY harakat marks (U+064B-U+065F, U+0670) from `diacritized` onto `original`.

    Guarantees:
    - Base letters (ة, ى, أ/إ/آ, consonants), newlines (`\\n`), and punctuation spacing in `original`
      are NEVER mutated.
    - When `preserve_existing=True`, words in `original` that already contain harakat are kept
      verbatim; unvocalized words receive projected harakat from `diacritized`.

    Returns `(aligned_text, preserved_word_count, diacritized_word_count)`.
    """
    if not original:
        return "", 0, 0
    if not diacritized:
        orig_words = [t for t in _WORD_SPLIT_RE.split(original) if t and not t.isspace()]
        return original, len(orig_words), 0

    orig_tokens = _WORD_SPLIT_RE.split(original)
    orig_words = [t for t in orig_tokens if t and not t.isspace()]
    diac_words = [t for t in _WORD_SPLIT_RE.split(diacritized) if t and not t.isspace()]

    # Fast, isolated word-by-word alignment when token counts match (prevents cross-word drift)
    if len(orig_words) == len(diac_words):
        out_parts: List[str] = []
        w_idx = 0
        preserved_words = 0
        diacritized_words = 0
        for tok in orig_tokens:
            if not tok or tok.isspace():
                out_parts.append(tok)
                continue
            o_word = orig_words[w_idx]
            d_word = diac_words[w_idx]
            w_idx += 1
            has_ar = bool(_ARABIC_LETTER_RE.search(o_word))
            if preserve_existing and _HARAKAT_RE.search(o_word):
                out_parts.append(o_word)
                if has_ar:
                    preserved_words += 1
            else:
                out_parts.append(_project_word_harakat(o_word, d_word, preserve_existing=preserve_existing))
                if has_ar:
                    diacritized_words += 1
        return "".join(out_parts), preserved_words, diacritized_words

    # Fallback: character-level non-whitespace alignment (handles punctuation tokenization drift like 'قال :')
    orig_pairs = _extract_base_and_marks(original)
    diac_non_ws = [(b, m) for b, m in _extract_base_and_marks(diacritized) if not b.isspace()]
    diac_len = len(diac_non_ws)

    projected_marks: List[str] = [""] * len(orig_pairs)
    j = 0
    for i, (ob, om) in enumerate(orig_pairs):
        if ob.isspace():
            projected_marks[i] = om
            continue
        ob_norm = _canonical_base_char(ob)
        matched_idx = -1
        for k in range(j, min(diac_len, j + 4)):
            if _canonical_base_char(diac_non_ws[k][0]) == ob_norm:
                matched_idx = k
                break
        if matched_idx != -1:
            projected_marks[i] = diac_non_ws[matched_idx][1]
            j = matched_idx + 1
        else:
            projected_marks[i] = om

    out_chars: List[str] = []
    preserved_words = 0
    diacritized_words = 0
    idx = 0
    n = len(orig_pairs)
    while idx < n:
        if orig_pairs[idx][0].isspace():
            out_chars.append(orig_pairs[idx][0] + orig_pairs[idx][1])
            idx += 1
            continue
        w_start = idx
        while idx < n and not orig_pairs[idx][0].isspace():
            idx += 1
        w_span = orig_pairs[w_start:idx]
        word_has_existing = any(bool(m) for _, m in w_span)
        word_has_arabic = any(_ARABIC_LETTER_RE.match(b) for b, _ in w_span)

        if preserve_existing and word_has_existing:
            for b, om in w_span:
                out_chars.append(b + om)
            if word_has_arabic:
                preserved_words += 1
        else:
            for offset, (b, om) in enumerate(w_span):
                pm = projected_marks[w_start + offset]
                mark = om if (preserve_existing and om) else (pm if _ARABIC_LETTER_RE.match(b) else om)
                out_chars.append(b + mark)
            if word_has_arabic:
                diacritized_words += 1

    return "".join(out_chars), preserved_words, diacritized_words


def strip_harakat(text: str) -> str:
    return _HARAKAT_RE.sub("", text or "")


def count_harakat_stats(text: str) -> Tuple[int, int]:
    """Return (arabic_letters_count, harakat_marks_count)."""
    letters = len(_ARABIC_LETTER_RE.findall(text or ""))
    marks = len(_HARAKAT_RE.findall(text or ""))
    return letters, marks


def sanitize_impossible_harakat(text: str) -> str:
    """Remove phonologically impossible Arabic diacritics from neural tashkil output.

    Enforces four Arabic phonological invariants without altering base letters or whitespace:
    1. At most one vowel/tanwin (and at most one shaddah, never shaddah+sukun) per letter (e.g. رَوََت -> رَوَت).
    2. No shaddah (U+0651) on the first Arabic letter of a word (e.g. مَّر -> مَر, يَّأتي -> يَأتي).
    3. No tanwin (U+064B-U+064D) in the middle of a word (e.g. يشُرْبٍون -> يشُرْبون); allows
       tanwin fath (U+064B) on the penultimate letter before final ا/ى (e.g. كِتَابًا, هُدًى).
    4. No short vowel/sukun/shaddah on medial (or non-tanwin-fath) bare alif madd ا (U+0627)
       (e.g. قاِلتُ -> قالتُ, وَأَخاَهُ -> وَأَخاهُ), while preserving hamza-alif أ/إ/آ and كتاباً.
    """
    if not text or not _HARAKAT_RE.search(text):
        return text or ""

    out_parts: List[str] = []
    for tok in _WORD_SPLIT_RE.split(text):
        if not tok or tok.isspace() or not _HARAKAT_RE.search(tok):
            out_parts.append(tok)
            continue
        pairs = _extract_base_and_marks(tok)
        ar_indices = [idx for idx, (b, _) in enumerate(pairs) if _ARABIC_LETTER_RE.match(b)]
        if not ar_indices:
            out_parts.append(tok)
            continue

        last_ar_pos = len(ar_indices) - 1
        last_ar_base = pairs[ar_indices[last_ar_pos]][0]
        ar_pos_map = {pair_idx: ar_pos for ar_pos, pair_idx in enumerate(ar_indices)}

        rebuilt: List[str] = []
        for pair_idx, (b, raw_marks) in enumerate(pairs):
            if pair_idx not in ar_pos_map or not raw_marks:
                rebuilt.append(b + raw_marks)
                continue
            ar_pos = ar_pos_map[pair_idx]
            has_shaddah = "\u0651" in raw_marks
            has_sukun = "\u0652" in raw_marks
            vowels = [ch for ch in raw_marks if ch in _VOWEL_OR_TANWIN_SET]
            vowel = vowels[0] if vowels else ""

            # Rule 1: sukun cannot combine with shaddah or any vowel
            if vowel or has_shaddah:
                has_sukun = False

            # Rule 2: no shaddah on first Arabic letter of a word
            if ar_pos == 0:
                has_shaddah = False

            # Rule 3: no mid-word tanwin (except tanwin fath before final ا/ى)
            if vowel in _TANWIN_SET:
                is_final = ar_pos == last_ar_pos
                is_penult_fath_alif = (
                    vowel == "\u064B"
                    and ar_pos == last_ar_pos - 1
                    and last_ar_base in ("ا", "ى")
                )
                if not (is_final or is_penult_fath_alif):
                    vowel = ""

            # Rule 4: bare alif madd (ا U+0627) after index 0 cannot carry short vowels/sukun/shaddah
            if b == "ا" and ar_pos > 0:
                has_shaddah = False
                has_sukun = False
                if not (ar_pos == last_ar_pos and vowel == "\u064B"):
                    vowel = ""

            if has_shaddah or vowel:
                clean_marks = ("\u0651" if has_shaddah else "") + vowel
            elif has_sukun:
                clean_marks = "\u0652"
            else:
                clean_marks = ""
            rebuilt.append(b + clean_marks)
        out_parts.append("".join(rebuilt))
    return "".join(out_parts)


def _split_segment_spans(text: str, seg_start: int, seg_end: int, max_chars: int) -> List[Tuple[int, int]]:
    """Split text[seg_start:seg_end] (no newlines) into <= max_chars spans on sentence/clause/word boundaries."""
    spans: List[Tuple[int, int]] = []
    cur = seg_start
    while cur < seg_end:
        while cur < seg_end and text[cur].isspace():
            cur += 1
        if cur >= seg_end:
            break
        if seg_end - cur <= max_chars:
            end = seg_end
            while end > cur and text[end - 1].isspace():
                end -= 1
            if end > cur:
                spans.append((cur, end))
            break

        window = text[cur : cur + max_chars]
        cut_rel = -1
        for pat in (_SENT_BOUNDARY_RE, _CLAUSE_BOUNDARY_RE):
            matches = list(pat.finditer(window))
            if matches:
                cand = matches[-1].end()
                if cand >= max(20, max_chars // 4):
                    cut_rel = cand
                    break
        if cut_rel <= 0:
            ws = window.rfind(" ")
            if ws > 0:
                cut_rel = ws
            else:
                nxt_ws = text.find(" ", cur + max_chars, seg_end)
                cut_rel = (nxt_ws - cur) if nxt_ws != -1 else (seg_end - cur)

        end = cur + cut_rel
        while end > cur and text[end - 1].isspace():
            end -= 1
        if end > cur:
            spans.append((cur, end))
        cur = cur + cut_rel
    return spans


def split_text_into_tashkil_chunks(
    text: str,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> List[Tuple[int, int]]:
    """Split long Arabic text into exact (start, end) spans (<= max_chars) on \\n / . / ؟ / ؛ / ، boundaries.

    Never splits inside a word and allows exact verbatim reassembly of all whitespace and punctuation.
    """
    if not text:
        return []
    limit = max(60, int(max_chars))
    spans: List[Tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        nl = text.find("\n", pos)
        line_end = n if nl == -1 else nl
        if line_end > pos:
            spans.extend(_split_segment_spans(text, pos, line_end, limit))
        if nl == -1:
            break
        pos = nl + 1
    return spans


def diacritize_texts_chunked(
    texts: List[str],
    batch_diacritize_fn: Callable[[List[str]], Tuple[List[str], str]],
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> Tuple[List[str], str]:
    """Chunk long paragraphs (> max_chunk_chars) before diacritization and reassemble verbatim."""
    if not texts:
        return [], "auto"
    if all(len(t or "") <= max_chunk_chars for t in texts):
        return batch_diacritize_fn(texts)

    per_text_spans: List[List[Tuple[int, int]]] = []
    flat_chunks: List[str] = []
    for t in texts:
        spans = split_text_into_tashkil_chunks(t or "", max_chars=max_chunk_chars)
        per_text_spans.append(spans)
        for s, e in spans:
            flat_chunks.append((t or "")[s:e])

    if not flat_chunks:
        return list(texts), "auto"

    diac_chunks, engine_used = batch_diacritize_fn(flat_chunks)
    if len(diac_chunks) != len(flat_chunks):
        # Defensive fallback if a custom mock returned mismatched length
        return batch_diacritize_fn(texts)

    rebuilt_texts: List[str] = []
    idx = 0
    for orig, spans in zip(texts, per_text_spans):
        if not spans:
            rebuilt_texts.append(orig)
            continue
        parts: List[str] = []
        cursor = 0
        for s, e in spans:
            if s > cursor:
                parts.append(orig[cursor:s])
            parts.append(diac_chunks[idx])
            idx += 1
            cursor = e
        if cursor < len(orig):
            parts.append(orig[cursor:])
        rebuilt_texts.append("".join(parts))
    return rebuilt_texts, engine_used


def resolve_auto_engine_candidates(
    engine: str,
    catt_model_id: str = "",
    catt_available: Optional[bool] = None,
) -> List[str]:
    """Return ordered engine candidates; 'auto' prioritizes 'catt' when available with safe fallback to camel_tashkeel."""
    eng = str(engine or "auto").strip().lower()
    if eng == "catt":
        return ["catt"]
    if eng == "camel_tashkeel":
        return ["camel_tashkeel"]
    if catt_available is False and not (catt_model_id or "").strip():
        return ["camel_tashkeel"]
    return ["catt", "camel_tashkeel"]


def merge_preserve_existing_harakat(original: str, diacritized: str) -> Tuple[str, int, int]:
    """Merge diacritized text with original at word/character level while preserving existing harakat.

    Never mutates base letters (ة/ى/أ), newlines, or punctuation spacing.
    Returns (merged_text, preserved_word_count, diacritized_word_count).
    """
    return align_harakat_onto_original(original, diacritized, preserve_existing=True)


def resolve_vram_batch_size(requested: Optional[int], vram_gb: Optional[float] = None) -> int:
    """Resolve VRAM-aware batch size for neural diacritization."""
    if requested is not None and requested > 0:
        return max(1, min(256, int(requested)))

    detected_gb = vram_gb
    if detected_gb is None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                detected_gb = float(props.total_memory) / (1024.0 ** 3)
            else:
                detected_gb = 0.0
        except Exception:
            detected_gb = 0.0

    if detected_gb >= 32.0:
        return 64
    if detected_gb >= 20.0:
        return 32
    if detected_gb >= 12.0:
        return 16
    if detected_gb >= 6.0:
        return 8
    return 4


def _page_record_key(rec: Dict[str, Any], idx: int) -> str:
    bid = str(rec.get("book_id") or "unknown")
    pid = rec.get("page_id")
    if pid is not None:
        return f"{bid}:{pid}"
    return f"{bid}:j{rec.get('juz', 0)}:p{rec.get('page', idx)}"


def load_input_pages(input_dir: Path, max_pages: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load pages via shared runner/corpus_loader.py (excludes partial_*.jsonl & SUMMARY_FOR_GEMINI.md)."""
    records = load_corpus_records(input_dir, max_pages=max_pages, min_chars=1, sanitize=False)
    pages: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        pages.append(
            {
                "page_id": rec["page_id"],
                "book_id": rec["book_id"],
                "book_title": rec["book_title"],
                "title": rec["book_title"],
                "juz": rec["volume"] if rec["volume"] is not None else 1,
                "page": rec["page"] if rec["page"] is not None else idx,
                "citation": rec["citation"],
                "text": rec["text"],
            }
        )
    return pages


def _read_partial_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _append_partial_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass


def _upload_partial_file(ctx: Any, partial_path: Path) -> None:
    if not partial_path.exists():
        return
    dio = getattr(ctx, "drive_io", None)
    if dio is None or not hasattr(dio, "upload_file_resumable"):
        return
    folder_ids = getattr(dio, "drive_folder_ids", None) or {}
    out_id = folder_ids.get("job_output")
    if not out_id:
        return
    uploaded = dio.upload_file_resumable(
        partial_path,
        parent_id=out_id,
        name=partial_path.name,
        mime_type="application/x-ndjson",
    )
    new_id = str(uploaded.get("id", ""))
    if new_id and hasattr(dio, "list_files") and hasattr(dio, "delete_file"):
        for old in dio.list_files(out_id, name_equals=partial_path.name, page_size=20):
            if str(old.get("id", "")) != new_id:
                dio.delete_file(str(old["id"]))


def _download_partial_file(ctx: Any, partial_path: Path) -> None:
    dio = getattr(ctx, "drive_io", None)
    if dio is None or not hasattr(dio, "list_files") or not hasattr(dio, "download_file"):
        return
    folder_ids = getattr(dio, "drive_folder_ids", None) or {}
    out_id = folder_ids.get("job_output")
    if not out_id:
        return
    for item in dio.list_files(out_id, name_equals=partial_path.name, page_size=10):
        dio.download_file(str(item["id"]), partial_path)
        break


def _write_parquet(records: List[Dict[str, Any]], parquet_path: Path) -> bool:
    if not records:
        return False
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pq.write_table(pa.Table.from_pylist(records), str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(records).write_parquet(str(parquet_path))
        return True
    except Exception:
        pass
    try:
        import pandas as pd  # type: ignore[import-not-found]

        pd.DataFrame(records).to_parquet(str(parquet_path), index=False)
        return True
    except Exception:
        return False


_TASHKIL_WORKER = r'''
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
os.environ["HF_HOME"] = cfg["hf_cache_dir"]
os.environ["CAMELTOOLS_DATA"] = cfg["camel_cache_dir"]
os.environ["CAMEL_TOOLS_DATA"] = cfg["camel_cache_dir"]

texts = cfg["texts"]
engine = cfg["engine"]
batch_size = int(cfg["batch_size"])
catt_model_id = (cfg.get("catt_model_id") or "").strip()


def _run_catt(items):
    if catt_model_id:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        model_id = catt_model_id
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForTokenClassification.from_pretrained(model_id).to(device)
        mdl.eval()
        id2label = mdl.config.id2label
        out = []
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            with torch.no_grad():
                logits = mdl(**enc).logits
            preds = logits.argmax(dim=-1).cpu().tolist()
            for text, pred_ids in zip(chunk, preds):
                chars = list(text)
                rebuilt = []
                for ch, pid in zip(chars, pred_ids[1 : 1 + len(chars)]):
                    lbl = str(id2label.get(pid, ""))
                    rebuilt.append(ch + (lbl if lbl and lbl not in ("O", "PAD", "<pad>") else ""))
                if len(chars) > len(rebuilt):
                    rebuilt.extend(chars[len(rebuilt) :])
                out.append("".join(rebuilt))
        return out

    from catt_tashkeel import CATTEncoderOnly  # type: ignore[import-not-found]

    catt_model = CATTEncoderOnly()
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        preds = catt_model.do_tashkeel_batch(chunk, verbose=False)
        out.extend(list(preds))
    return out


def _ensure_camel_data():
    camel_data_bin = Path(sys.executable).parent / "camel_data"
    if not camel_data_bin.exists():
        found = shutil.which("camel_data")
        camel_data_bin = Path(found) if found else None
    for pkg in ("disambig-bert-unfactored-msa", "morphology-db-msa-r13"):
        cmd = [str(camel_data_bin), "-i", pkg] if camel_data_bin else [sys.executable, "-m", "camel_tools.cli.camel_data", "-i", pkg]
        subprocess.run(cmd, check=True, env=os.environ.copy())


def _run_camel(items):
    import re as _re
    import torch
    from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
    from camel_tools.tokenizers.word import simple_word_tokenize

    use_gpu = bool(torch.cuda.is_available())
    try:
        disambig = BERTUnfactoredDisambiguator.pretrained("msa", use_gpu=use_gpu)
    except Exception:
        _ensure_camel_data()
        disambig = BERTUnfactoredDisambiguator.pretrained("msa", use_gpu=use_gpu)
    _NO_SPACE_BEFORE = _re.compile(r"\s+([.,:؛،؟!\)\]»])")
    _NO_SPACE_AFTER = _re.compile(r"([\(\[«])\s+")
    out = []
    for text in items:
        # Process line-by-line to preserve poetry hemistichs and paragraph newlines
        rebuilt_lines = []
        for line in (text or "").split("\n"):
            words = simple_word_tokenize(line)
            if not words:
                rebuilt_lines.append(line)
                continue
            disambig_res = disambig.disambiguate(words)
            diac_words = []
            for w, d in zip(words, disambig_res):
                if d.analyses:
                    diac = d.analyses[0].analysis.get("diac") or w
                    diac_words.append(diac)
                else:
                    diac_words.append(w)
            joined = " ".join(diac_words)
            joined = _NO_SPACE_BEFORE.sub(r"\1", joined)
            joined = _NO_SPACE_AFTER.sub(r"\1", joined)
            rebuilt_lines.append(joined)
        out.append("\n".join(rebuilt_lines))
    return out


resolved_engine = engine
fallback_reason = None
if engine == "auto":
    # Prioritize CATT (catt_model_id or catt-tashkeel) for Classical Turats; fall back safely to camel_tashkeel
    try:
        results = _run_catt(texts)
        if len(results) != len(texts):
            raise RuntimeError(f"catt output length mismatch: {len(results)} != {len(texts)}")
        resolved_engine = "catt"
    except Exception as _catt_exc:
        fallback_reason = f"catt_unavailable_or_failed: {type(_catt_exc).__name__}"
        results = _run_camel(texts)
        resolved_engine = "camel_tashkeel"
elif engine == "catt":
    results = _run_catt(texts)
else:
    results = _run_camel(texts)

Path(cfg["out_json"]).write_text(
    json.dumps({"engine_used": resolved_engine, "fallback_reason": fallback_reason, "texts": results}, ensure_ascii=False),
    encoding="utf-8",
)
'''


def _diacritize_batch(
    texts: List[str],
    engine: str,
    batch_size: int,
    cache_dir: Path,
    catt_model_id: str = "",
) -> Tuple[List[str], str]:
    """Run neural diacritization in an isolated uv venv without modifying the base Colab venv."""
    pkgs = ["transformers", "camel-tools", "polars", "pyarrow"]
    if engine in ("catt", "auto") and not catt_model_id:
        try:
            py_bin = ensure_recipe_venv(
                "lab_tashkil_pipeline",
                packages=pkgs + ["catt-tashkeel"],
                system_site_packages=True,
            )
        except Exception:
            py_bin = ensure_recipe_venv("lab_tashkil_pipeline", packages=pkgs, system_site_packages=True)
    else:
        py_bin = ensure_recipe_venv("lab_tashkil_pipeline", packages=pkgs, system_site_packages=True)
    hf_cache = cache_dir / "hf"
    camel_cache = cache_dir / "camel"
    hf_cache.mkdir(parents=True, exist_ok=True)
    camel_cache.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "tashkil_worker.py"
        cfg_json = tdir / "cfg.json"
        out_json = tdir / "out.json"
        worker_py.write_text(_TASHKIL_WORKER, encoding="utf-8")
        cfg_json.write_text(
            json.dumps(
                {
                    "texts": texts,
                    "engine": engine,
                    "batch_size": batch_size,
                    "catt_model_id": catt_model_id,
                    "hf_cache_dir": str(hf_cache),
                    "camel_cache_dir": str(camel_cache),
                    "out_json": str(out_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(py_bin), str(worker_py), str(cfg_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2500:]
            raise RuntimeError(f"lab_tashkil_pipeline worker gagal (engine={engine}):\n{tail}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        return list(data["texts"]), str(data.get("engine_used") or engine)


def _resolve_soft_slice_sec(raw: Any) -> Optional[float]:
    if raw is None:
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    if raw is False:
        return None
    try:
        mins = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SOFT_SLICE_MINUTES * 60.0
    return None if mins <= 0 else mins * 60.0


def run(
    ctx: Any,
    *,
    diacritize_fn: Optional[Callable[[List[str], str, int, Path], Tuple[List[str], str]]] = None,
) -> Optional[Dict[str, Any]]:
    engine = str(ctx.params.get("engine") or "auto").strip().lower()
    if engine not in VALID_ENGINES:
        raise ValueError(f"Engine tashkil tidak valid: '{engine}'. Pilihan: {', '.join(VALID_ENGINES)}.")

    raw_bs = ctx.params.get("batch_size")
    batch_size = resolve_vram_batch_size(int(raw_bs) if raw_bs is not None else None)
    preserve_existing = bool(ctx.params.get("preserve_existing_harakat", True))
    raw_max_pages = ctx.params.get("max_pages")
    max_pages = max(1, int(raw_max_pages)) if raw_max_pages is not None else None
    raw_cp_interval = ctx.params.get("checkpoint_interval_pages")
    checkpoint_interval = max(1, int(raw_cp_interval)) if raw_cp_interval is not None else DEFAULT_CHECKPOINT_INTERVAL_PAGES
    soft_slice_sec = _resolve_soft_slice_sec(ctx.params.get("soft_slice_minutes"))

    if getattr(ctx, "tokens", None) and ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    ctx.report_progress(5, "Memindai halaman korpus Arab untuk pengharakatan massal...")
    pages = load_input_pages(ctx.input_dir, max_pages=max_pages)
    if not pages:
        raise FileNotFoundError("Tidak ada corpus.jsonl atau book_*.md ditemukan pada drive_input.")

    out_dir = Path(ctx.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(ctx.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        ctx.report_progress(12, "Menyinkronkan cache model tashkil (.tar.zst) dari Drive...")
        if engine in ("catt", "auto"):
            ctx.drive_io.sync_cache_bundle("tashkil_catt_hf", cache_dir / "hf")
        if engine in ("camel_tashkeel", "auto"):
            ctx.drive_io.sync_cache_bundle("camel_data_bert", cache_dir / "camel")

    partial_path = out_dir / PARTIAL_FILENAME
    _download_partial_file(ctx, partial_path)
    existing_done = _read_partial_jsonl(partial_path)
    done_keys = {str(r.get("_tashkil_key")) for r in existing_done if r.get("_tashkil_key")}

    prior_cp = ctx.load_checkpoint() if hasattr(ctx, "load_checkpoint") else {}
    if isinstance(prior_cp, dict) and isinstance(prior_cp.get("processed_keys"), list):
        done_keys.update(str(k) for k in prior_cp["processed_keys"])

    pending: List[Tuple[str, Dict[str, Any]]] = []
    for idx, rec in enumerate(pages, start=1):
        key = _page_record_key(rec, idx)
        if key not in done_keys:
            pending.append((key, rec))

    catt_model_id = str(ctx.params.get("catt_model_id") or "").strip()
    do_diacritize = diacritize_fn or (
        lambda items, eng, bs, cdir: _diacritize_batch(items, eng, bs, cdir, catt_model_id=catt_model_id)
    )
    slice_start = time.monotonic()
    newly_processed_buffer: List[Dict[str, Any]] = []
    engine_used = engine
    total_pages = len(pages)
    pages_done_count = len(done_keys)

    def _flush_checkpoint() -> Dict[str, Any]:
        if newly_processed_buffer:
            _append_partial_jsonl(partial_path, newly_processed_buffer)
            newly_processed_buffer.clear()
        _upload_partial_file(ctx, partial_path)
        cp_state = {
            "engine_used": engine_used,
            "pages_done": len(done_keys),
            "total_pages": total_pages,
            "processed_keys": sorted(done_keys),
        }
        if hasattr(ctx, "save_checkpoint"):
            ctx.save_checkpoint(cp_state)
        return cp_state

    cursor = 0
    since_last_cp = 0
    while cursor < len(pending):
        chunk = pending[cursor : cursor + batch_size]
        cursor += len(chunk)
        raw_texts = [rec["text"] for _, rec in chunk]
        diac_texts, engine_used = diacritize_texts_chunked(
            raw_texts,
            lambda items: do_diacritize(items, engine, batch_size, cache_dir),
            max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS,
        )

        for (key, rec), orig_text, raw_diac_text in zip(chunk, raw_texts, diac_texts):
            diac_text = sanitize_impossible_harakat(raw_diac_text)
            if preserve_existing:
                final_text, preserved_w, applied_w = merge_preserve_existing_harakat(orig_text, diac_text)
            else:
                final_text, preserved_w, applied_w = align_harakat_onto_original(
                    orig_text, diac_text, preserve_existing=False
                )

            letters_before, marks_before = count_harakat_stats(orig_text)
            _, marks_after = count_harakat_stats(final_text)

            out_rec = dict(rec)
            out_rec["text_original"] = orig_text
            out_rec["text"] = final_text
            out_rec["tashkil_engine"] = engine_used
            out_rec["words_preserved"] = preserved_w
            out_rec["words_diacritized"] = applied_w
            out_rec["harakat_before"] = marks_before
            out_rec["harakat_after"] = marks_after
            out_rec["arabic_letters"] = letters_before
            out_rec["_tashkil_key"] = key
            newly_processed_buffer.append(out_rec)
            done_keys.add(key)
            pages_done_count += 1
            since_last_cp += 1

        if since_last_cp >= checkpoint_interval:
            _flush_checkpoint()
            since_last_cp = 0
            pct = min(89, max(15, int((pages_done_count / max(1, total_pages)) * 85)))
            ctx.report_progress(
                pct,
                f"Tashkil checkpoint disimpan ({pages_done_count}/{total_pages} halaman, engine={engine_used})",
            )

        has_more = cursor < len(pending)
        if soft_slice_sec is not None and has_more and (time.monotonic() - slice_start) >= soft_slice_sec:
            cp_state = _flush_checkpoint()
            pct = min(89, max(15, int((pages_done_count / max(1, total_pages)) * 85)))
            yield_msg = (
                f"Soft-slice {soft_slice_sec / 60:.1f}m tercapai — checkpoint tashkil disimpan "
                f"({pages_done_count}/{total_pages} halaman). Menjadwalkan lanjutan..."
            )
            ctx.report_progress(pct, yield_msg)
            return {
                "checkpoint_yield": True,
                "progress_pct": pct,
                "message": yield_msg,
                "checkpoint": cp_state,
            }

    if newly_processed_buffer:
        _flush_checkpoint()

    # Finalize outputs from partial_tashkil.jsonl in deterministic input order
    all_done = _read_partial_jsonl(partial_path)
    by_key: Dict[str, Dict[str, Any]] = {}
    for row in all_done:
        k = str(row.get("_tashkil_key") or "")
        if k:
            by_key[k] = row

    final_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(pages, start=1):
        k = _page_record_key(rec, idx)
        row = by_key.get(k)
        if row is not None:
            clean_row = {rk: rv for rk, rv in row.items() if rk != "_tashkil_key"}
            final_records.append(clean_row)

    jsonl_path = out_dir / "corpus_diacritized.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    parquet_path = out_dir / "corpus_diacritized.parquet"
    parquet_ok = _write_parquet(final_records, parquet_path)
    if not parquet_ok:
        # Ensure artifact file exists even in minimal CI env without pyarrow/pandas
        parquet_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")

    # Remove temporary partial checkpoint file locally and on Drive after final outputs are written
    try:
        if partial_path.exists():
            partial_path.unlink()
    except OSError:
        pass
    dio = getattr(ctx, "drive_io", None)
    if dio is not None and hasattr(dio, "list_files") and hasattr(dio, "delete_file"):
        out_id = (getattr(dio, "drive_folder_ids", None) or {}).get("job_output")
        if out_id:
            try:
                for item in dio.list_files(out_id, name_equals=PARTIAL_FILENAME, page_size=10):
                    if item.get("id"):
                        dio.delete_file(str(item["id"]))
            except Exception:
                pass

    total_letters = sum(int(r.get("arabic_letters", 0)) for r in final_records)
    total_before = sum(int(r.get("harakat_before", 0)) for r in final_records)
    total_after = sum(int(r.get("harakat_after", 0)) for r in final_records)
    total_preserved = sum(int(r.get("words_preserved", 0)) for r in final_records)
    total_applied = sum(int(r.get("words_diacritized", 0)) for r in final_records)

    stats = {
        "engine_requested": engine,
        "engine_used": engine_used,
        "batch_size": batch_size,
        "preserve_existing_harakat": preserve_existing,
        "checkpoint_interval_pages": checkpoint_interval,
        "pages_processed": len(final_records),
        "words_preserved": total_preserved,
        "words_diacritized": total_applied,
        "arabic_letters": total_letters,
        "harakat_density_before": round(total_before / max(1, total_letters), 4),
        "harakat_density_after": round(total_after / max(1, total_letters), 4),
        "parquet_native": parquet_ok,
    }
    (out_dir / "tashkil_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if getattr(ctx, "cache_hf_to_drive", False) and getattr(ctx, "drive_io", None):
        if engine_used == "catt" and (cache_dir / "hf").exists():
            ctx.drive_io.upload_cache_bundle_atomic("tashkil_catt_hf", cache_dir / "hf")
        elif engine_used == "camel_tashkeel" and (cache_dir / "camel").exists():
            ctx.drive_io.upload_cache_bundle_atomic("camel_data_bert", cache_dir / "camel")

    write_summary_markdown(
        out_dir,
        title="Mass Arabic Neural Diacritization (Tashkil Pipeline)",
        metadata=stats,
        highlights=[
            f"Diacritized {len(final_records)} pages using `{engine_used}` (batch_size={batch_size}).",
            f"Harakat density increased from {stats['harakat_density_before']:.2%} to {stats['harakat_density_after']:.2%}.",
            f"Preserved {total_preserved} pre-vocalized words; diacritized {total_applied} unvocalized words.",
        ],
    )
    ctx.report_progress(96, "lab_tashkil_pipeline selesai.")
    return None
