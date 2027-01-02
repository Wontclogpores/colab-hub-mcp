"""Wave 1 Recipe: Arabic/RTL PDF & Manuscript OCR (Nuqta-Arabic-OCR-4B GPU default, Waraqa CPU ONNX, Kraken manuscripts)."""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from drive_io import build_isolated_hf_env
except ImportError:
    from runner.drive_io import build_isolated_hf_env
from uv_env import build_cuda_ld_library_path, ensure_recipe_venv, resolve_worker_script_path

RECIPE_META = {
    "name": "ocr_pdf_to_drive",
    "zone": "docs",
    "wave": 1,
    "default_gpu_profile": "l4",
}

DEFAULT_OCR_ENGINE = "nuqta"
NUQTA_MODEL_ID = "SalahALHaismawi/Nuqta-Arabic-OCR-4B"
DEFAULT_KRAKEN_MODEL = "10.5281/zenodo.10592716"
VALID_OCR_ENGINES = ("nuqta", "waraqa", "kraken")

_ANY_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
_ARABIC_WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")
_ARABIC_HARAKAT_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ORPHAN_LEADING_DIACRITIC_RE = re.compile(
    r"(?:^|(?<=[\s،؛؟.!,:;\-–—()\[\]«»\"'/]))[\u064B-\u065F\u0670]+"
)
_INVALID_ALIF_CLUSTER_RE = re.compile(r"(?:[اأإآ]{3,}|ا[أإآ]|أإ|إأ|إإ)")
_DOUBLE_VOWEL_DIACRITIC_RE = re.compile(r"[\u064B-\u0650\u0652]{2,}")
_SAFE_PUNCT_CHARS = frozenset("،؛؟.!,:;-–—()[]«»\"'/\n\r\t ")
_PDF_PAGE_OBJ_RE = re.compile(rb"/Type\s*/Page(?![sA-Za-z0-9])")
_PDF_PAGES_COUNT_RE = re.compile(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", re.DOTALL)
_SOURCE_PATH_FIELDS = ("source_path", "file_path", "input_path", "pdf_path", "source_file")


def normalize_printed_page(val: Any) -> Optional[str]:
    """Normalize printed_page, returning None when empty or punctuation/noise without any digit."""
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or not _ANY_DIGIT_RE.search(s):
        return None
    return s


def sanitize_source_path(raw_path: Any, fallback_name: str = "") -> str:
    """Return a clean filename basename instead of leaking temporary paths like /tmp/colab_hub_jobs/..."""
    clean_fallback = os.path.basename(str(fallback_name or "").replace("\\", "/")).strip()
    if clean_fallback:
        return clean_fallback
    if raw_path is None:
        return ""
    return os.path.basename(str(raw_path).replace("\\", "/")).strip()


def assess_ocr_page_noise(text: str) -> Dict[str, Any]:
    """Detect extreme garbled/calligraphic-cover OCR noise without halting the pipeline."""
    raw = str(text or "")
    stripped = _ARABIC_HARAKAT_RE.sub("", raw)
    non_ws = [c for c in stripped if not c.isspace()]
    if not non_ws:
        return {
            "is_noisy_page": False,
            "noise_ratio": 0.0,
            "arabic_char_ratio": 0.0,
            "noise_reason": None,
        }

    total_n = len(non_ws)
    arabic_cnt = sum(1 for c in non_ws if _ARABIC_LETTER_RE.match(c))
    arabic_ratio = arabic_cnt / float(total_n)
    sym_cnt = sum(
        1
        for c in non_ws
        if not _ARABIC_LETTER_RE.match(c) and not _ANY_DIGIT_RE.match(c) and c not in _SAFE_PUNCT_CHARS
    )
    non_alnum_cnt = sum(
        1 for c in non_ws if not _ARABIC_LETTER_RE.match(c) and not _ANY_DIGIT_RE.match(c)
    )
    sym_noise_ratio = sym_cnt / float(total_n)
    non_alnum_ratio = non_alnum_cnt / float(total_n)

    ar_words = _ARABIC_WORD_RE.findall(stripped)
    single_letter_ratio = (
        sum(1 for w in ar_words if len(w) == 1) / float(len(ar_words)) if ar_words else 0.0
    )
    avg_word_len = (sum(len(w) for w in ar_words) / float(len(ar_words))) if ar_words else 0.0

    # Arabic OCR calligraphic/garbled orthography anomaly checks (e.g. orphan leading harakat,
    # impossible alif/hamzah clusters like 'اأا', or consecutive vowel diacritics without shaddah)
    raw_ar_tokens = [
        tok
        for tok in re.split(r"\s+", raw.strip())
        if tok and (_ARABIC_LETTER_RE.search(tok) or _ARABIC_HARAKAT_RE.search(tok))
    ]
    orphan_diacritic_words = 0
    invalid_alif_words = 0
    double_diacritic_words = 0
    anomalous_words = 0
    for tok in raw_ar_tokens:
        has_orphan = bool(_ORPHAN_LEADING_DIACRITIC_RE.search(tok))
        has_alif_err = bool(_INVALID_ALIF_CLUSTER_RE.search(tok))
        has_double_v = bool(_DOUBLE_VOWEL_DIACRITIC_RE.search(tok))
        if has_orphan:
            orphan_diacritic_words += 1
        if has_alif_err:
            invalid_alif_words += 1
        if has_double_v:
            double_diacritic_words += 1
        if has_orphan or has_alif_err or has_double_v:
            anomalous_words += 1
    ortho_anomaly_ratio = (anomalous_words / float(len(raw_ar_tokens))) if raw_ar_tokens else 0.0
    orphan_word_ratio = (orphan_diacritic_words / float(len(raw_ar_tokens))) if raw_ar_tokens else 0.0

    is_noisy = False
    reason: Optional[str] = None
    if total_n >= 6:
        if sym_noise_ratio >= 0.35:
            is_noisy = True
            reason = "extreme_symbol_noise"
        elif arabic_ratio < 0.35 and non_alnum_ratio >= 0.45:
            is_noisy = True
            reason = "calligraphic_or_garbled_cover"
        elif len(ar_words) >= 6 and single_letter_ratio >= 0.55 and avg_word_len < 1.9:
            is_noisy = True
            reason = "fragmented_calligraphy_glyphs"
        elif len(raw_ar_tokens) >= 4 and (
            (anomalous_words >= 2 and ortho_anomaly_ratio >= 0.20)
            or (orphan_diacritic_words >= 3 and orphan_word_ratio >= 0.12)
        ):
            is_noisy = True
            reason = "arabic_ocr_orthographic_noise"

    eff_noise = sym_noise_ratio
    if is_noisy:
        eff_noise = max(
            sym_noise_ratio,
            non_alnum_ratio if arabic_ratio < 0.35 else 0.0,
            single_letter_ratio if (len(ar_words) >= 6 and avg_word_len < 1.9) else 0.0,
            ortho_anomaly_ratio if reason == "arabic_ocr_orthographic_noise" else 0.0,
        )
    return {
        "is_noisy_page": is_noisy,
        "noise_ratio": round(min(1.0, eff_noise), 4),
        "arabic_char_ratio": round(arabic_ratio, 4),
        "orthographic_anomaly_ratio": round(ortho_anomaly_ratio, 4),
        "noise_reason": reason,
    }


def _count_pdf_pages(src: Path, py_bin: Optional[Path] = None, worker_env: Optional[Dict[str, str]] = None) -> Optional[int]:
    """Count pages in a PDF using available backends (fitz, pypdfium2, pypdf, venv fallback, or PDF regex)."""
    if src.suffix.lower() != ".pdf":
        return 1

    try:
        import pymupdf  # type: ignore[import-not-found]

        with pymupdf.open(str(src)) as doc:
            return len(doc)
    except Exception:
        pass

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        pdf = pdfium.PdfDocument(str(src))
        try:
            return len(pdf)
        finally:
            pdf.close()
    except Exception:
        pass

    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        return len(PdfReader(str(src)).pages)
    except Exception:
        pass

    if py_bin is not None and py_bin.is_file() and py_bin.stat().st_size > 0:
        code = (
            "import sys; p = sys.argv[1]\n"
            "for mod in ('fitz', 'pypdfium2', 'pypdf'):\n"
            "    try:\n"
            "        if mod == 'fitz':\n"
            "            import fitz; d = fitz.open(p); print(len(d)); d.close(); sys.exit(0)\n"
            "        elif mod == 'pypdfium2':\n"
            "            import pypdfium2 as pdfium; d = pdfium.PdfDocument(p); print(len(d)); d.close(); sys.exit(0)\n"
            "        else:\n"
            "            from pypdf import PdfReader; print(len(PdfReader(p).pages)); sys.exit(0)\n"
            "    except Exception:\n"
            "        pass\n"
            "sys.exit(1)\n"
        )
        try:
            probe = subprocess.run(
                [str(py_bin), "-c", code, str(src)],
                env=worker_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if probe.returncode == 0 and probe.stdout.strip().isdigit():
                return int(probe.stdout.strip())
        except Exception:
            pass

    try:
        raw = src.read_bytes()
        obj_hits = len(_PDF_PAGE_OBJ_RE.findall(raw))
        if obj_hits > 0:
            return obj_hits
        m_cnt = _PDF_PAGES_COUNT_RE.search(raw)
        if m_cnt:
            return int(m_cnt.group(1))
    except OSError:
        pass
    return None


def _slice_pdf_pages(
    src: Path,
    dst: Path,
    start_page: int,
    end_page: int,
    py_bin: Optional[Path] = None,
    worker_env: Optional[Dict[str, str]] = None,
) -> bool:
    """Write 1-based inclusive page range [start_page..end_page] from src PDF into dst."""
    if start_page < 1 or end_page < start_page:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        import pymupdf  # type: ignore[import-not-found]

        with pymupdf.open(str(src)) as doc:
            clamped_end = min(len(doc), end_page)
            if start_page > clamped_end:
                return False
            out = pymupdf.open()
            try:
                out.insert_pdf(doc, from_page=start_page - 1, to_page=clamped_end - 1)
                out.save(str(dst))
            finally:
                out.close()
        return dst.is_file() and dst.stat().st_size > 0
    except Exception:
        pass

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        pdf = pdfium.PdfDocument(str(src))
        try:
            clamped_end = min(len(pdf), end_page)
            if start_page > clamped_end:
                return False
            out = pdfium.PdfDocument.new()
            try:
                out.import_pages(pdf, list(range(start_page - 1, clamped_end)))
                out.save(str(dst))
            finally:
                out.close()
        finally:
            pdf.close()
        return dst.is_file() and dst.stat().st_size > 0
    except Exception:
        pass

    try:
        from pypdf import PdfReader, PdfWriter  # type: ignore[import-not-found]

        reader = PdfReader(str(src))
        clamped_end = min(len(reader.pages), end_page)
        if start_page > clamped_end:
            return False
        writer = PdfWriter()
        for p_idx in range(start_page - 1, clamped_end):
            writer.add_page(reader.pages[p_idx])
        with dst.open("wb") as fh:
            writer.write(fh)
        return dst.is_file() and dst.stat().st_size > 0
    except Exception:
        pass

    if py_bin is not None and py_bin.is_file() and py_bin.stat().st_size > 0:
        code = (
            "import sys\n"
            "src, dst, sp, ep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])\n"
            "try:\n"
            "    import fitz\n"
            "    with fitz.open(src) as d:\n"
            "        ce = min(len(d), ep)\n"
            "        o = fitz.open(); o.insert_pdf(d, from_page=sp-1, to_page=ce-1); o.save(dst); o.close()\n"
            "    sys.exit(0)\n"
            "except Exception:\n"
            "    pass\n"
            "try:\n"
            "    import pypdfium2 as pdfium\n"
            "    d = pdfium.PdfDocument(src); ce = min(len(d), ep)\n"
            "    o = pdfium.PdfDocument.new(); o.import_pages(d, list(range(sp-1, ce))); o.save(dst); o.close(); d.close()\n"
            "    sys.exit(0)\n"
            "except Exception:\n"
            "    pass\n"
            "try:\n"
            "    from pypdf import PdfReader, PdfWriter\n"
            "    r = PdfReader(src); ce = min(len(r.pages), ep); w = PdfWriter()\n"
            "    for i in range(sp-1, ce): w.add_page(r.pages[i])\n"
            "    with open(dst, 'wb') as f: w.write(f)\n"
            "    sys.exit(0)\n"
            "except Exception:\n"
            "    pass\n"
            "sys.exit(1)\n"
        )
        try:
            res = subprocess.run(
                [str(py_bin), "-c", code, str(src), str(dst), str(start_page), str(end_page)],
                env=worker_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                return True
        except Exception:
            pass

    # Pure-Python fallback for simple uncompressed single-Pages-node PDF-1.4 files (e.g. minimal CI envs)
    try:
        raw = src.read_bytes()
        m_pages = re.search(
            rb"(\d+)\s+0\s+obj\s*<<(?P<body>[^>]*?/Type\s*/Pages\b[^>]*?)>>\s*endobj",
            raw,
            re.DOTALL,
        )
        if m_pages:
            body = m_pages.group("body")
            m_kids = re.search(rb"/Kids\s*\[\s*([^\]]+)\]", body, re.DOTALL)
            if m_kids:
                kid_refs = re.findall(rb"(\d+)\s+0\s+R", m_kids.group(1))
                clamped_end = min(len(kid_refs), end_page)
                if kid_refs and start_page <= clamped_end:
                    kept_refs = kid_refs[start_page - 1 : clamped_end]
                    dropped_ids = set(kid_refs) - set(kept_refs)
                    new_kids = b"/Kids [" + b" ".join(ref + b" 0 R" for ref in kept_refs) + b"]"
                    new_body = re.sub(rb"/Kids\s*\[[^\]]+\]", new_kids, body, count=1, flags=re.DOTALL)
                    new_body = re.sub(
                        rb"/Count\s+\d+",
                        f"/Count {len(kept_refs)}".encode("ascii"),
                        new_body,
                        count=1,
                    )
                    pages_obj_num = m_pages.group(1)
                    objs: List[Tuple[int, bytes]] = []
                    for obj_m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", raw, re.DOTALL):
                        oid_b = obj_m.group(1)
                        if oid_b in dropped_ids:
                            continue
                        if oid_b == pages_obj_num:
                            obj_bytes = oid_b + b" 0 obj\n<<" + new_body + b">>\nendobj\n"
                        else:
                            obj_bytes = obj_m.group(0) + b"\n"
                        objs.append((int(oid_b), obj_bytes))
                    if objs:
                        max_id = max(oid for oid, _ in objs)
                        buf = bytearray(b"%PDF-1.4\n")
                        off_map: Dict[int, int] = {}
                        for oid, ob in objs:
                            off_map[oid] = len(buf)
                            buf.extend(ob)
                        xref_pos = len(buf)
                        buf.extend(f"xref\n0 {max_id + 1}\n0000000000 65535 f \n".encode("ascii"))
                        for oid in range(1, max_id + 1):
                            if oid in off_map:
                                buf.extend(f"{off_map[oid]:010d} 00000 n \n".encode("ascii"))
                            else:
                                buf.extend(b"0000000000 65535 f \n")
                        m_root = re.search(rb"/Root\s+\d+\s+0\s+R", raw)
                        root_ref = m_root.group(0) if m_root else b"/Root 1 0 R"
                        buf.extend(
                            f"trailer\n<< /Size {max_id + 1} ".encode("ascii")
                            + root_ref
                            + f" >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
                        )
                        dst.write_bytes(bytes(buf))
                        return dst.is_file() and dst.stat().st_size > 0
    except Exception:
        pass

    return False


def _resolve_page_window(
    total_pages: Optional[int],
    start_page: int,
    end_page: Optional[int],
    max_pages: int,
) -> Tuple[int, Optional[int], bool, bool]:
    """Compute (eff_start, eff_end, needs_slice, truncated_by_max_pages) for a 1-based page window."""
    eff_start = max(1, int(start_page or 1))
    eff_end: Optional[int] = max(eff_start, int(end_page)) if (end_page is not None and int(end_page) > 0) else None
    truncated_by_max_pages = False

    if max_pages > 0:
        cap_end = eff_start + max_pages - 1
        if eff_end is None or cap_end < eff_end:
            eff_end = cap_end
        if total_pages is not None and total_pages > 0:
            if eff_end < total_pages:
                truncated_by_max_pages = True
            eff_end = min(eff_end, total_pages)
        else:
            truncated_by_max_pages = True
    elif total_pages is not None and total_pages > 0:
        eff_end = min(eff_end, total_pages) if eff_end is not None else total_pages

    if total_pages is not None and total_pages > 0:
        eff_start = min(eff_start, total_pages)
        if eff_end is not None and eff_end < eff_start:
            eff_end = eff_start

    needs_slice = (eff_start > 1) or (
        eff_end is not None and (total_pages is None or eff_end < total_pages)
    )
    return eff_start, eff_end, needs_slice, truncated_by_max_pages


def _sanitize_waraqa_jsonl(
    jsonl_path: Path,
    clean_source_name: str,
    *,
    eff_start: int = 1,
    max_records: Optional[int] = None,
    was_pre_sliced: bool = False,
) -> Dict[str, Any]:
    """Sanitize Waraqa JSONL records: strip /tmp source_path, normalize printed_page, flag noisy pages, enforce cap."""
    if not jsonl_path.is_file():
        return {"records_count": 0, "noisy_pages": []}

    raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    sanitized_rows: List[Dict[str, Any]] = []
    noisy_pages: List[int] = []

    for idx, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue

        if max_records is not None and max_records > 0 and len(sanitized_rows) >= max_records:
            break

        # Sanitize any leaking temporary/absolute paths to clean filename basename
        for field in _SOURCE_PATH_FIELDS:
            if field in rec and rec[field] is not None:
                rec[field] = sanitize_source_path(rec[field], fallback_name=clean_source_name)

        # Remap 1-based page numbers when PDF was sliced starting at eff_start > 1
        if was_pre_sliced and eff_start > 1:
            for p_field in ("page_number", "page"):
                if isinstance(rec.get(p_field), int) and rec[p_field] >= 1:
                    rec[p_field] = rec[p_field] + (eff_start - 1)

        if "printed_page" in rec:
            rec["printed_page"] = normalize_printed_page(rec.get("printed_page"))

        page_text = str(rec.get("text") or rec.get("markdown") or rec.get("content") or "")
        noise = assess_ocr_page_noise(page_text)
        rec["is_noisy_page"] = noise["is_noisy_page"]
        rec["noise_ratio"] = noise["noise_ratio"]
        if noise["is_noisy_page"]:
            rec["noise_reason"] = noise["noise_reason"]
            pnum = rec.get("page_number") or rec.get("page") or idx
            try:
                noisy_pages.append(int(pnum))
            except (TypeError, ValueError):
                noisy_pages.append(idx)

        sanitized_rows.append(rec)

    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sanitized_rows) + ("\n" if sanitized_rows else ""),
        encoding="utf-8",
    )
    return {"records_count": len(sanitized_rows), "noisy_pages": noisy_pages}


def _build_ocr_env(
    py_bin: Path,
    cache_hf_dir: Path,
    hf_token: str = "",
    engine: str = DEFAULT_OCR_ENGINE,
) -> Dict[str, str]:
    env = build_isolated_hf_env(cache_hf_dir, hf_token=hf_token)
    if engine == "waraqa":
        return env
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ld_path = build_cuda_ld_library_path(py_bin, env)
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    return env


def _resolve_ocr_constraints(filename: str) -> Optional[Path]:
    for cand in (
        Path("/tmp/colab_hub/recipes/constraints") / filename,
        Path(__file__).resolve().parent / "constraints" / filename,
    ):
        if cand.exists():
            return cand
    return None


def _resolve_waraqa_cmd(py_bin: Path) -> List[str]:
    waraqa_bin = py_bin.parent / ("waraqa.exe" if py_bin.suffix == ".exe" else "waraqa")
    if waraqa_bin.exists():
        return [str(waraqa_bin)]
    return [str(py_bin), "-m", "waraqa.cli"]


def _first_output_file(work_out: Path, preferred: str, glob_pat: str) -> Optional[Path]:
    pref = work_out / preferred
    if pref.is_file():
        return pref
    for cand in sorted(work_out.glob(glob_pat)):
        if cand.is_file():
            return cand
    return None


def _collect_waraqa_outputs(
    work_out: Path,
    output_dir: Path,
    stem: str,
    requested_outputs: List[str],
    stdout_fallback: str = "",
    *,
    clean_source_name: str = "",
    eff_start: int = 1,
    max_pages_cap: Optional[int] = None,
    was_pre_sliced: bool = False,
) -> Tuple[List[str], Dict[str, Any]]:
    req = {str(o).strip().lower() for o in requested_outputs} or {"markdown", "searchable_pdf"}
    mapped: List[str] = []
    jsonl_stats: Dict[str, Any] = {"records_count": 0, "noisy_pages": []}

    if "markdown" in req:
        dst_md = output_dir / f"{stem}.md"
        md_src = _first_output_file(work_out, "book.md", "*.md")
        if md_src is not None:
            shutil.copy2(md_src, dst_md)
            mapped.append(dst_md.name)
        else:
            txt_src = _first_output_file(work_out, "book.txt", "*.txt")
            if txt_src is not None:
                shutil.copy2(txt_src, dst_md)
                mapped.append(dst_md.name)
            elif stdout_fallback.strip():
                dst_md.write_text(stdout_fallback.strip() + "\n", encoding="utf-8")
                mapped.append(dst_md.name)

    if "searchable_pdf" in req:
        pdf_src = _first_output_file(work_out, "searchable.pdf", "*.pdf")
        if pdf_src is not None:
            dst_pdf = output_dir / f"{stem}_searchable.pdf"
            shutil.copy2(pdf_src, dst_pdf)
            mapped.append(dst_pdf.name)

    format_specs = (
        ("epub", "book.epub", "*.epub", ".epub"),
        ("docx", "book.docx", "*.docx", ".docx"),
        ("jsonl", "book.jsonl", "*.jsonl", ".jsonl"),
        ("html", "book.html", "*.html", ".html"),
    )
    for key, preferred, glob_pat, ext in format_specs:
        if key not in req:
            continue
        src_file = _first_output_file(work_out, preferred, glob_pat)
        if src_file is not None:
            dst_file = output_dir / f"{stem}{ext}"
            shutil.copy2(src_file, dst_file)
            if key == "jsonl":
                jsonl_stats = _sanitize_waraqa_jsonl(
                    dst_file,
                    clean_source_name=clean_source_name or f"{stem}.pdf",
                    eff_start=eff_start,
                    max_records=max_pages_cap,
                    was_pre_sliced=was_pre_sliced,
                )
            mapped.append(dst_file.name)

    if ("markdown" in req or "html" in req) and (work_out / "assets").is_dir():
        asset_files = [p for p in sorted((work_out / "assets").iterdir()) if p.is_file()]
        if asset_files:
            dst_assets = output_dir / "assets"
            dst_assets.mkdir(parents=True, exist_ok=True)
            for af in asset_files:
                shutil.copy2(af, dst_assets / af.name)

    return mapped, jsonl_stats


def _find_kraken_model_file(search_dirs: List[Path], preferred_name: str = "") -> Optional[Path]:
    """Find an existing Kraken model file (.safetensors / .mlmodel) in local cache directories."""
    pref = Path(preferred_name).name.lower() if preferred_name else ""
    candidates: List[Path] = []
    for root in search_dirs:
        if not root or not root.exists():
            continue
        for ext in ("*.safetensors", "*.mlmodel"):
            for p in sorted(root.rglob(ext)):
                if p.is_file() and p.stat().st_size > 1024:
                    if pref and p.name.lower() == pref:
                        return p
                    candidates.append(p)
    return candidates[0] if candidates else None


def _ensure_kraken_model(
    kraken_bin: Path,
    kraken_model: str,
    kraken_cache_dir: Path,
    worker_env: Dict[str, str],
    report_progress: Optional[Any] = None,
) -> Path:
    """Resolve local Kraken model or download via `kraken get <model_id>` into cache with periodic heartbeat."""
    import threading
    import time

    kraken_cache_dir.mkdir(parents=True, exist_ok=True)
    raw_spec = (kraken_model or DEFAULT_KRAKEN_MODEL).strip()
    explicit_path = Path(raw_spec)
    if explicit_path.is_file():
        return explicit_path

    xdg_data_dir = kraken_cache_dir / "xdg_data"
    xdg_data_dir.mkdir(parents=True, exist_ok=True)
    search_dirs = [kraken_cache_dir, xdg_data_dir]
    existing = _find_kraken_model_file(search_dirs, preferred_name=raw_spec)
    if existing is not None:
        return existing

    dl_env = dict(worker_env)
    dl_env["XDG_DATA_HOME"] = str(xdg_data_dir)
    if callable(report_progress):
        report_progress(22, f"Mengunduh model Kraken '{raw_spec}' ke cache Drive...")

    stop_hb = threading.Event()
    t0 = time.monotonic()

    def _hb_worker() -> None:
        while not stop_hb.wait(30.0):
            if callable(report_progress):
                try:
                    report_progress(
                        23,
                        f"Mengunduh model Kraken '{raw_spec}' ({int(time.monotonic() - t0)}s)...",
                        "info",
                    )
                except Exception:
                    pass

    hb_t = threading.Thread(target=_hb_worker, daemon=True)
    hb_t.start()
    try:
        res = subprocess.run(
            [str(kraken_bin), "get", raw_spec],
            cwd=str(kraken_cache_dir),
            env=dl_env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        stop_hb.set()
        hb_t.join(timeout=1.0)

    if res.returncode != 0:
        tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-2000:]
        raise RuntimeError(
            f"Preflight `kraken get {raw_spec}` gagal (exit {res.returncode}):\n{tail}"
        )

    # Check stdout for saved path or scan cache/XDG directories
    found = _find_kraken_model_file(search_dirs, preferred_name=raw_spec)
    if found is None:
        for home_cand in (
            Path.home() / ".local" / "share" / "htrmopo",
            Path.home() / ".local" / "share" / "kraken",
        ):
            found = _find_kraken_model_file([home_cand], preferred_name=raw_spec)
            if found is not None:
                dst = kraken_cache_dir / found.name
                if not dst.exists():
                    shutil.copy2(found, dst)
                found = dst
                break
    if found is None:
        raise FileNotFoundError(
            f"Model Kraken '{raw_spec}' tidak ditemukan di {kraken_cache_dir} setelah `kraken get`."
        )
    return found


def _write_nuqta_jsonl(
    nuqta_rows: List[Dict[str, Any]],
    out_jsonl: Path,
    *,
    clean_source_name: str,
    eff_start: int = 1,
    was_pre_sliced: bool = False,
) -> Dict[str, Any]:
    """Write Nuqta OCR page records to standard per-page JSONL with noise assessment."""
    jsonl_rows: List[Dict[str, Any]] = []
    noisy_pages: List[int] = []
    for idx, row in enumerate(nuqta_rows, start=1):
        if not isinstance(row, dict):
            continue
        raw_page = row.get("page")
        page_num = int(raw_page) if isinstance(raw_page, int) and raw_page >= 1 else idx
        if was_pre_sliced and eff_start > 1:
            page_num = page_num + (eff_start - 1)
        page_text = str(row.get("text") or "")
        lines = row.get("lines")
        if not isinstance(lines, list):
            lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        noise = assess_ocr_page_noise(page_text)
        rec: Dict[str, Any] = {
            "source_file": sanitize_source_path(clean_source_name, fallback_name=clean_source_name),
            "page": page_num,
            "page_number": page_num,
            "text": page_text,
            "lines": lines,
            "arabic_char_ratio": float(row.get("arabic_char_ratio") or noise["arabic_char_ratio"]),
            "is_noisy_page": noise["is_noisy_page"],
            "noise_ratio": noise["noise_ratio"],
            "model_id": str(row.get("model_id") or NUQTA_MODEL_ID),
        }
        if noise["is_noisy_page"]:
            rec["noise_reason"] = noise["noise_reason"]
            noisy_pages.append(page_num)
        jsonl_rows.append(rec)
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in jsonl_rows) + ("\n" if jsonl_rows else ""),
        encoding="utf-8",
    )
    return {"records_count": len(jsonl_rows), "noisy_pages": noisy_pages}


def run(ctx: Any) -> None:
    engine = str(ctx.params.get("engine") or DEFAULT_OCR_ENGINE).strip().lower()
    if engine not in VALID_OCR_ENGINES:
        raise ValueError(
            f"Engine OCR '{engine}' tidak didukung. Pilihan valid: {', '.join(VALID_OCR_ENGINES)}."
        )
    languages: List[str] = list(ctx.params.get("languages") or ["ar", "en"])
    tashkeel = bool(ctx.params.get("tashkeel", False))
    outputs = [
        str(o).strip().lower()
        for o in (ctx.params.get("outputs") or ["markdown", "searchable_pdf"])
    ]
    workers = max(1, min(8, int(ctx.params.get("workers") or 4)))
    page_breaks = bool(ctx.params.get("page_breaks", True))
    model_id = str(ctx.params.get("model_id") or NUQTA_MODEL_ID).strip()
    kraken_model = str(ctx.params.get("kraken_model") or DEFAULT_KRAKEN_MODEL).strip()
    try:
        max_pages = max(0, int(ctx.params.get("max_pages") or 0))
    except (TypeError, ValueError):
        max_pages = 0
    start_page = 1
    end_page: Optional[int] = None

    inputs = sorted(
        p for p in ctx.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
    )
    if not inputs:
        raise FileNotFoundError("Tidak ada file PDF/gambar ditemukan pada drive_input.")

    hf_cache_dir = ctx.cache_dir / "hf"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    kraken_cache_dir = ctx.cache_dir / "kraken"
    if engine == "kraken":
        kraken_cache_dir.mkdir(parents=True, exist_ok=True)
    if ctx.cache_hf_to_drive:
        ctx.report_progress(12, f"Menyinkronkan cache model OCR ({engine}) dari Google Drive...")
        if engine == "nuqta" and hasattr(ctx.drive_io, "sync_hf_model_cache"):
            ctx.drive_io.sync_hf_model_cache(model_id, hf_cache_dir)
        elif engine == "kraken":
            ctx.drive_io.sync_cache_bundle("ocr_kraken", kraken_cache_dir)
        else:
            ctx.drive_io.sync_cache_bundle(f"ocr_{engine}", hf_cache_dir)

    if engine == "waraqa":
        constraints = _resolve_ocr_constraints("ocr_waraqa.txt")
        packages = ["waraqa"]
    elif engine == "kraken":
        constraints = _resolve_ocr_constraints("ocr.txt")
        packages = ["kraken"]
    else:
        constraints = _resolve_ocr_constraints("ocr_nuqta.txt")
        packages = ["transformers", "accelerate", "bitsandbytes", "pillow", "pypdfium2"]

    ctx.report_progress(20, f"Menyiapkan environment uv untuk engine OCR '{engine}'...")
    py_bin = ensure_recipe_venv(
        f"ocr_{engine}",
        packages=packages,
        constraints_path=constraints,
        system_site_packages=(engine not in ("kraken", "waraqa")),
    )
    worker_env = _build_ocr_env(
        py_bin,
        hf_cache_dir,
        hf_token=str((ctx.tokens or {}).get("hf_token") or ""),
        engine=engine,
    )

    completed_files = set(ctx.checkpoint.get("completed_files") or [])
    processed_names: List[str] = []
    waraqa_mapped_outputs: List[str] = []
    total_pages_processed = 0
    total_pdf_pages_all = 0
    any_truncated_by_max_pages = False
    noisy_pages_summary: List[str] = []
    per_file_page_reports: List[str] = []

    nuqta_worker_script: Optional[Path] = None
    nuqta_mapped_outputs: List[str] = []
    nuqta_unsupported_outputs: List[str] = []
    resolved_kraken_model: Optional[Path] = None
    if engine == "nuqta":
        nuqta_worker_script = resolve_worker_script_path("nuqta_ocr_worker.py")
        for req_out in outputs:
            if req_out not in ("markdown", "jsonl") and req_out not in nuqta_unsupported_outputs:
                nuqta_unsupported_outputs.append(req_out)
    elif engine == "kraken":
        kraken_bin_preflight = py_bin.parent / ("kraken.exe" if py_bin.suffix == ".exe" else "kraken")
        resolved_kraken_model = _ensure_kraken_model(
            kraken_bin_preflight,
            kraken_model,
            kraken_cache_dir,
            worker_env,
            report_progress=ctx.report_progress,
        )

    with tempfile.TemporaryDirectory() as td:
        for idx, src in enumerate(inputs):
            if src.name in completed_files:
                continue
            pct = 25 + int((idx / max(1, len(inputs))) * 60)
            ctx.report_progress(pct, f"Menjalankan OCR ({engine}) pada {src.name} ({idx + 1}/{len(inputs)})...")

            total_doc_pages = _count_pdf_pages(src, py_bin=py_bin, worker_env=worker_env)
            eff_start, eff_end, needs_slice, truncated_by_cap = _resolve_page_window(
                total_doc_pages,
                start_page=start_page,
                end_page=end_page,
                max_pages=max_pages,
            )
            if truncated_by_cap:
                any_truncated_by_max_pages = True

            ocr_input_path = src
            was_pre_sliced = False
            if src.suffix.lower() == ".pdf" and needs_slice and eff_end is not None:
                slice_dst = Path(td) / f"slice_{idx}" / src.name
                if _slice_pdf_pages(
                    src,
                    slice_dst,
                    eff_start,
                    eff_end,
                    py_bin=py_bin,
                    worker_env=worker_env,
                ):
                    ocr_input_path = slice_dst
                    was_pre_sliced = True

            expected_page_cap: Optional[int] = None
            if eff_end is not None:
                expected_page_cap = max(1, eff_end - eff_start + 1)
            elif max_pages > 0:
                expected_page_cap = max_pages

            out_md = ctx.output_dir / f"{src.stem}.md"
            work_out: Optional[Path] = None
            if engine == "waraqa":
                work_out = Path(td) / f"waraqa_{idx}"
                work_out.mkdir(parents=True, exist_ok=True)
                waraqa_cmd = _resolve_waraqa_cmd(py_bin)
                cmd = [*waraqa_cmd, str(ocr_input_path)]
                if src.suffix.lower() != ".pdf":
                    cmd.append("--page")
                elif needs_slice and not was_pre_sliced and eff_end is not None:
                    cmd.extend(["--pages", f"{eff_start}-{eff_end}"])
                cmd.extend(["-o", str(work_out), "--workers", str(workers)])
                if page_breaks:
                    cmd.append("--page-breaks")
            elif engine == "kraken":
                kraken_bin = py_bin.parent / ("kraken.exe" if py_bin.suffix == ".exe" else "kraken")
                assert resolved_kraken_model is not None
                cmd = [
                    str(kraken_bin),
                    "-i",
                    str(ocr_input_path),
                    str(out_md),
                    "binarize",
                    "segment",
                    "ocr",
                    "-m",
                    str(resolved_kraken_model),
                ]
            else:
                assert nuqta_worker_script is not None
                out_json = ctx.output_dir / f"{src.stem}.nuqta.json"
                cmd = [
                    str(py_bin),
                    str(nuqta_worker_script),
                    str(ocr_input_path),
                    str(out_md),
                    str(out_json),
                    model_id,
                ]
                if expected_page_cap is not None and (max_pages > 0 or needs_slice):
                    cmd.append(str(expected_page_cap))

            res = subprocess.run(
                cmd,
                env=worker_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                tail = (
                    (getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")
                ).strip()[-3000:]
                raise RuntimeError(f"OCR ({engine}) gagal (exit {res.returncode}) pada {src.name}:\n{tail}")

            file_processed_pages: Optional[int] = None
            if engine == "waraqa" and work_out is not None:
                mapped, jsonl_stats = _collect_waraqa_outputs(
                    work_out,
                    ctx.output_dir,
                    src.stem,
                    outputs,
                    stdout_fallback=getattr(res, "stdout", "") or "",
                    clean_source_name=src.name,
                    eff_start=eff_start,
                    max_pages_cap=expected_page_cap if (max_pages > 0 or needs_slice) else None,
                    was_pre_sliced=was_pre_sliced,
                )
                waraqa_mapped_outputs.extend(mapped)
                if jsonl_stats.get("records_count", 0) > 0:
                    file_processed_pages = int(jsonl_stats["records_count"])
                if jsonl_stats.get("noisy_pages"):
                    noisy_pages_summary.append(
                        f"{src.name}: pages {', '.join(str(p) for p in jsonl_stats['noisy_pages'][:15])}"
                    )
            elif engine == "nuqta":
                if "markdown" in outputs and out_md.is_file():
                    nuqta_mapped_outputs.append(out_md.name)
                elif "markdown" not in outputs and out_md.is_file():
                    out_md.unlink(missing_ok=True)
                out_json = ctx.output_dir / f"{src.stem}.nuqta.json"
                if out_json.is_file():
                    try:
                        nuqta_rows = json.loads(out_json.read_text(encoding="utf-8"))
                        if isinstance(nuqta_rows, list):
                            file_processed_pages = len(nuqta_rows)
                            if "jsonl" in outputs:
                                out_jsonl = ctx.output_dir / f"{src.stem}.jsonl"
                                n_stats = _write_nuqta_jsonl(
                                    nuqta_rows,
                                    out_jsonl,
                                    clean_source_name=src.name,
                                    eff_start=eff_start,
                                    was_pre_sliced=was_pre_sliced,
                                )
                                nuqta_mapped_outputs.append(out_jsonl.name)
                                if n_stats.get("noisy_pages"):
                                    noisy_pages_summary.append(
                                        f"{src.name}: pages {', '.join(str(p) for p in n_stats['noisy_pages'][:15])}"
                                    )
                    except Exception:
                        pass

            if file_processed_pages is None:
                if expected_page_cap is not None and (max_pages > 0 or needs_slice):
                    file_processed_pages = expected_page_cap
                elif total_doc_pages is not None:
                    file_processed_pages = total_doc_pages
                else:
                    file_processed_pages = 1

            doc_total_for_summary = total_doc_pages if total_doc_pages is not None else file_processed_pages
            total_pages_processed += file_processed_pages
            total_pdf_pages_all += doc_total_for_summary
            per_file_page_reports.append(
                f"{src.name}: {file_processed_pages}/{doc_total_for_summary} pages"
                + (" (truncated by max_pages)" if truncated_by_cap else "")
            )

            completed_files.add(src.name)
            processed_names.append(src.name)
            ctx.save_checkpoint({"completed_files": sorted(completed_files)})

    cache_upload_dir = kraken_cache_dir if engine == "kraken" else hf_cache_dir
    if ctx.cache_hf_to_drive and cache_upload_dir.exists():
        ctx.report_progress(88, "Menyimpan cache OCR atomik ke Google Drive 5 TB...")
        if engine == "nuqta" and hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
            ctx.drive_io.upload_hf_model_cache_atomic(
                model_id,
                hf_cache_dir,
                on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
            )
        else:
            upload_fn = ctx.drive_io.upload_cache_bundle_atomic
            if "on_heartbeat" in inspect.signature(upload_fn).parameters:
                upload_fn(
                    f"ocr_{engine}",
                    cache_upload_dir,
                    on_heartbeat=lambda msg: ctx.report_progress(88, msg, "info"),
                )
            else:
                upload_fn(f"ocr_{engine}", cache_upload_dir)

    notes = []
    if engine == "nuqta":
        notes.append(f"Nuqta GPU Arabic OCR model: `{model_id}` (faithful printed tashkil transcription).")
        if nuqta_mapped_outputs:
            notes.append(
                f"Generated Nuqta output artifacts ({len(nuqta_mapped_outputs)}): {', '.join(nuqta_mapped_outputs[:30])}"
            )
        if nuqta_unsupported_outputs:
            notes.append(
                f"WARNING: Requested output format(s) [{', '.join(nuqta_unsupported_outputs)}] are not natively "
                "supported by Nuqta VLM OCR (Nuqta outputs Unicode text without word bounding boxes for searchable_pdf overlays; "
                "use engine='waraqa' for searchable_pdf/epub/docx/html)."
            )
        if tashkeel:
            notes.append("Note: Nuqta reads printed Arabic tashkil natively; post-OCR auto-tashkeel stage was skipped.")
    elif engine == "waraqa":
        notes.append(
            f"Waraqa CPU ONNX config: workers={workers}, page_breaks={page_breaks}, "
            f"requested_outputs=[{', '.join(outputs)}]."
        )
        if waraqa_mapped_outputs:
            notes.append(
                f"Mapped output artifacts ({len(waraqa_mapped_outputs)}): {', '.join(waraqa_mapped_outputs[:30])}"
            )
        if tashkeel:
            notes.append(
                "Note: Waraqa reads printed Arabic tashkil natively; post-OCR auto-tashkeel stage was skipped."
            )
        notes.append(
            "Note: Waraqa is specialized for printed Arabic/turath books on CPU (ONNX). "
            "Use engine='nuqta' for GPU Arabic VLM OCR and engine='kraken' for handwritten manuscripts."
        )
    else:
        if tashkeel:
            notes.append("Note: auto-tashkeel requires Wave 2 CATT/CAMeLBERT model weights (skipped in Wave 1 base OCR).")
        if "epub" in outputs:
            notes.append("Note: EPUB conversion uses pandoc when present in environment.")

    if per_file_page_reports:
        notes.append(f"Per-file page coverage: {'; '.join(per_file_page_reports[:20])}")
    if noisy_pages_summary:
        notes.append(
            f"Noisy/garbled pages flagged (e.g. calligraphic covers, pipeline continued): {'; '.join(noisy_pages_summary[:20])}"
        )

    trunc_label = f"`true` (max_pages={max_pages})" if any_truncated_by_max_pages else "`false`"
    (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(
        f"# OCR Pipeline Summary\n\n"
        f"- Engine: `{engine}`\n"
        f"- Languages: `{', '.join(languages)}`\n"
        f"- Processed files ({len(processed_names)}): {', '.join(processed_names[:20])}\n"
        f"- Pages processed: `{total_pages_processed}`\n"
        f"- Total PDF pages: `{total_pdf_pages_all}`\n"
        f"- Truncated by max_pages: {trunc_label}\n"
        + ("\n".join(f"- {n}" for n in notes) + "\n" if notes else ""),
        encoding="utf-8",
    )
    ctx.report_progress(92, f"OCR selesai untuk {len(processed_names)} file.")
