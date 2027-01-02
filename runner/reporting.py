"""Shared reporting, Arabic RTL chart shaping, size-capped preview charts, and PDF helpers."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_PREVIEW_CHART_BYTES = 200_000
TARGET_COMPACT_CHART_BYTES = 58_000
MAX_SUMMARY_BYTES = 65_536
_CACHED_ARABIC_FONT: Optional[Path] = None

_HAS_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
ARABIC_FONT_URLS: Tuple[Tuple[str, str], ...] = (
    ("Amiri-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf"),
    (
        "NotoSansArabic-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansarabic/NotoSansArabic%5Bwght%5D.ttf",
    ),
    (
        "NotoNaskhArabic-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf",
    ),
)
_FONT_MAGIC_HEADERS = (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")


def truncate_utf8_bytes(text: str, max_bytes: int, suffix: str = "") -> str:
    """Truncate text so its UTF-8 byte length is <= max_bytes without splitting multi-byte chars or combining marks."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix_bytes = suffix.encode("utf-8")
    budget = max(0, max_bytes - len(suffix_bytes))
    if budget == 0:
        if max_bytes <= 0:
            return ""
        end = min(max_bytes, len(suffix_bytes))
        if end < len(suffix_bytes):
            while end > 0 and (suffix_bytes[end] & 0xC0) == 0x80:
                end -= 1
        return suffix_bytes[:end].decode("utf-8", errors="ignore")

    end = budget
    while end > 0 and (raw[end] & 0xC0) == 0x80:
        end -= 1
    prefix = raw[:end].decode("utf-8", errors="strict")
    # Avoid leaving a dangling combining diacritic (e.g. Arabic harakat/tashkeel) at the truncation edge
    while prefix and unicodedata.category(prefix[-1]) in ("Mn", "Mc", "Me"):
        prefix = prefix[:-1]
    return prefix + suffix


def ensure_arabic_shaping_libs(auto_install: bool = False) -> bool:
    """Ensure arabic-reshaper, python-bidi, and adjustText are importable, optionally installing them at runtime."""
    has_reshaper = importlib.util.find_spec("arabic_reshaper") is not None
    has_bidi = importlib.util.find_spec("bidi") is not None
    has_adjust = importlib.util.find_spec("adjustText") is not None
    if has_reshaper and has_bidi and has_adjust:
        return True
    if not auto_install:
        return has_reshaper and has_bidi
    try:
        import subprocess
        import sys

        missing: List[str] = []
        if not has_reshaper:
            missing.append("arabic-reshaper>=3.0.0,<4.0.0")
        if not has_bidi:
            missing.append("python-bidi>=0.6.0,<1.0.0")
        if not has_adjust:
            missing.append("adjustText>=1.2.0,<2.0.0")
        if missing:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", *missing],
                check=False,
                timeout=90,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            importlib.invalidate_caches()
        return (
            importlib.util.find_spec("arabic_reshaper") is not None
            and importlib.util.find_spec("bidi") is not None
        )
    except Exception:
        return False


_ARABIC_CHARS = r"\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"
_ARABIC_PRES_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
# Keep Arabic pairs connected by `/`, `<->`, `↔`, `—`, `؛`, `،` inside a single RTL unit so
# `الرحيم / القديم` or `الرحيم <-> القديم` never invert into `القديم / الرحيم` on LTR-led lines.
_ARABIC_RUN_RE = re.compile(
    rf"[{_ARABIC_CHARS}]+(?:(?:[ \t]+|[ \t]*(?:/|<->|↔|—|؛|،)[ \t]*)[{_ARABIC_CHARS}]+)*"
)
_ARABIC_BRACKET_CIT_RE = re.compile(rf"\[(?=[^\]]*[{_ARABIC_CHARS}])([^\[\]\n]+)\]")
_LTR_META_PREFIX_RE = re.compile(r"^\s*(?:[-*]\s*\[|Term\s+|Figure\s+\d+|\[[A-Za-z0-9_/\-]+\])")
_LTR_STRUCTURAL_OP_RE = re.compile(r"(?:->|<-|=>|\|)")
_LTR_ARROW_OP_RE = re.compile(r"(?<!\u200E)(->|<-|=>)(?!\u200E)")
_BIDI_CONTROL_CHARS_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069]")
_PDF_RENDER_PIP_SPECS: Tuple[str, ...] = ("fpdf2>=2.7.9,<3.0.0", "uharfbuzz>=0.39.0,<1.0.0")


def _wrap_ltr_arrows(text: str) -> str:
    """Wrap ASCII arrow operators with LRM so UBA Rule N1 never reverses 'A -> B' between Arabic words."""
    if not text or not _LTR_ARROW_OP_RE.search(text):
        return text
    return _LTR_ARROW_OP_RE.sub(lambda m: f"\u200E{m.group(1)}\u200E", text)


def _needs_ltr_base(line: str) -> bool:
    """True when a line carries LTR metadata/operators so brackets, colons, and arrows must not flip."""
    if not line:
        return False
    if _LTR_META_PREFIX_RE.search(line) or _LTR_STRUCTURAL_OP_RE.search(line):
        return True
    lat_cnt = len(_LATIN_CHAR_RE.findall(line))
    if lat_cnt >= 2:
        return True
    if lat_cnt > 0:
        first_strong = re.search(rf"[A-Za-z{_ARABIC_CHARS}]", line)
        if first_strong and first_strong.group(0).isascii():
            return True
    return False


def _matplotlib_has_native_bidi() -> bool:
    """True when Matplotlib >= 3.11 lays out Arabic/BiDi natively (pre-shaped text would double-reverse)."""
    try:
        import matplotlib.ft2font as ft2  # type: ignore

        return hasattr(ft2, "LayoutItem")
    except Exception:
        return False


def _bidi_display(reshaped: str, get_display: Any, base_dir: Optional[str] = None) -> str:
    if base_dir is not None:
        try:
            return str(get_display(reshaped, base_dir=base_dir))
        except TypeError:
            pass
    return str(get_display(reshaped))


def _shape_bidi_line(
    line: str,
    reshaper: Any,
    get_display: Any,
    *,
    force_ltr: Optional[bool] = None,
) -> str:
    """Shape one logical line into visual order without flipping Latin tokens, brackets, or arrows.

    - Pure Arabic lines without LTR metadata/operators: reshape + BiDi with an RTL base.
    - Mixed Arabic-Latin lines, ASCII metadata lines (`- [...]`, `Term ...`, `Figure ...`), or lines
      containing ASCII structural arrows (`->`, `<-`): keep an LTR base, isolate bracketed Arabic
      numeric citations (`[الخصائص، ج 1 / ص 18]`) as one RTL unit inside unflipped brackets, and
      isolate each remaining contiguous Arabic run so Latin words, digits, `=`, `:`, `->`, and
      `(j. 1 / p. 18)` stay in logical LTR order.
    """
    if not _HAS_ARABIC_RE.search(line):
        return line
    use_ltr = _needs_ltr_base(line) if force_ltr is None else force_ltr
    if use_ltr:

        def _isolate(match: "re.Match[str]") -> str:
            return _bidi_display(reshaper.reshape(match.group(0)), get_display, base_dir="R")

        def _shape_ltr_segment(seg: str) -> str:
            if not seg or not _HAS_ARABIC_RE.search(seg):
                return seg
            return _ARABIC_RUN_RE.sub(_isolate, seg)

        if _ARABIC_BRACKET_CIT_RE.search(line):
            parts: List[str] = []
            last = 0
            for m in _ARABIC_BRACKET_CIT_RE.finditer(line):
                parts.append(_shape_ltr_segment(line[last : m.start()]))
                parts.append("[" + _bidi_display(reshaper.reshape(m.group(1)), get_display, base_dir="R") + "]")
                last = m.end()
            parts.append(_shape_ltr_segment(line[last:]))
            return "".join(parts)

        return _shape_ltr_segment(line)
    return _bidi_display(reshaper.reshape(line), get_display, base_dir="R")


def wrap_and_shape_bidi_lines(
    text: str,
    width: int = 85,
    *,
    rtl: bool = True,
    native_bidi: bool = False,
) -> List[str]:
    """Wrap logical text FIRST, then apply Arabic reshaping + BiDi per wrapped line.

    Wrapping in logical order before BiDi guarantees natural line order (line 1 -> line 2 -> line 3)
    so the beginning of an Arabic sentence never falls onto a later line, while locking the LTR/RTL
    base direction at the paragraph level so continuation chunks never flip mid-paragraph.
    """
    if not text:
        return [""]
    logical_lines: List[Tuple[str, bool]] = []
    safe_width = max(12, int(width))
    for para in str(text).split("\n"):
        if not para.strip():
            logical_lines.append(("", False))
        else:
            para_is_ltr = _needs_ltr_base(para)
            wrapped = textwrap.wrap(
                para,
                width=safe_width,
                break_long_words=False,
                break_on_hyphens=False,
            )
            for chunk in wrapped or [para]:
                logical_lines.append((chunk, para_is_ltr))

    out: List[str] = []
    for ln, para_is_ltr in logical_lines:
        if not rtl or not _HAS_ARABIC_RE.search(ln):
            out.append(ln)
        elif native_bidi:
            # Matplotlib >= 3.11 runs native HarfBuzz/FriBidi: keep logical text, prepend LRM for LTR-led metadata.
            out.append(("\u200E" + _wrap_ltr_arrows(ln)) if para_is_ltr else ln)
        else:
            try:
                out.append(shape_arabic_text(ln, force_ltr=para_is_ltr))
            except TypeError:
                out.append(shape_arabic_text(ln))
    return out


def shape_arabic_text(text: str, *, force_ltr: Optional[bool] = None) -> str:
    """Reshape and apply BiDi display ordering to (possibly mixed Arabic-Latin) text when optional libs exist."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    # Idempotency guard: text already containing Arabic Presentation Forms was shaped once -> do not double-reverse.
    if _ARABIC_PRES_FORMS_RE.search(s):
        return s
    try:
        import arabic_reshaper  # type: ignore
        try:
            from bidi.algorithm import get_display  # type: ignore
        except ImportError:
            from bidi import get_display  # type: ignore

        return "\n".join(
            _shape_bidi_line(ln, arabic_reshaper, get_display, force_ltr=force_ltr)
            for ln in s.split("\n")
        )
    except Exception:
        return s


def ensure_pdf_rendering_libs(auto_install: bool = False) -> bool:
    """Ensure fpdf2 (+ uharfbuzz shaping) are importable; optionally pip-install them at runtime."""
    has_fpdf = importlib.util.find_spec("fpdf") is not None
    has_hb = importlib.util.find_spec("uharfbuzz") is not None
    if has_fpdf and has_hb:
        return True
    if auto_install:
        try:
            import subprocess

            missing = []
            if not has_fpdf:
                missing.append(_PDF_RENDER_PIP_SPECS[0])
            if not has_hb:
                missing.append(_PDF_RENDER_PIP_SPECS[1])
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", *missing],
                check=False,
                timeout=120,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            importlib.invalidate_caches()
        except Exception:
            pass
    return importlib.util.find_spec("fpdf") is not None


def _humanize_image_caption(img_p: Path, report_title: str = "", fig_index: int = 1) -> str:
    """Turn a raw image filename (e.g. preview_chart.png) into a tidy figure title."""
    stem = re.sub(r"[_\-]+", " ", img_p.stem).strip()
    generic = {"", "preview chart", "preview", "chart", "figure", "plot", "image"}
    if stem.lower() in generic:
        subject = (report_title or "Report").strip()
        return f"Figure {fig_index}: {subject} — Visual Summary"
    return f"Figure {fig_index}: {stem.title()}"


_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")


def _strip_inline_markdown(text: str) -> str:
    """Remove inline Markdown code backticks and bold markers before PDF text rendering."""
    if not text:
        return ""
    s = _INLINE_CODE_RE.sub(r"\1", str(text))
    s = _INLINE_BOLD_RE.sub(r"\1", s)
    return s.replace("`", "")


def _clean_md_cell(cell: str) -> str:
    return _strip_inline_markdown(cell.strip()).strip()


def _split_md_table_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [_clean_md_cell(c) for c in s.split("|")]


def _parse_md_alignments(sep_line: str, ncols: int) -> List[str]:
    raw_cells = _split_md_table_row(sep_line)
    aligns: List[str] = []
    for idx in range(ncols):
        tok = raw_cells[idx].strip() if idx < len(raw_cells) else ""
        if tok.startswith(":") and tok.endswith(":"):
            aligns.append("C")
        elif tok.endswith(":"):
            aligns.append("R")
        else:
            aligns.append("L")
    return aligns


def _parse_markdown_body_blocks(body: str) -> List[Tuple[str, Any]]:
    """Parse section body into ('text', line) and ('table', {headers, rows, alignments}) blocks."""
    lines = body.splitlines()
    blocks: List[Tuple[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if i + 1 < n and "|" in ln and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_table_row(ln)
            ncols = len(headers)
            if ncols >= 2:
                aligns = _parse_md_alignments(lines[i + 1], ncols)
                rows: List[List[str]] = []
                j = i + 2
                while j < n and "|" in lines[j] and lines[j].strip():
                    if _MD_TABLE_SEP_RE.match(lines[j]):
                        j += 1
                        continue
                    row_cells = _split_md_table_row(lines[j])
                    if len(row_cells) < ncols:
                        row_cells.extend([""] * (ncols - len(row_cells)))
                    elif len(row_cells) > ncols:
                        row_cells = row_cells[:ncols]
                    rows.append(row_cells)
                    j += 1
                blocks.append(("table", {"headers": headers, "rows": rows, "alignments": aligns}))
                i = j
                continue
        blocks.append(("text", ln))
        i += 1
    return blocks


def format_arabic_label(
    text: str,
    max_len: Optional[int] = None,
    *,
    max_chars: Optional[int] = None,
) -> str:
    """Format an Arabic or mixed label for Matplotlib rendering via plot_utils.ar()."""
    if not text:
        return ""
    limit = max_len if max_len is not None else max_chars
    try:
        try:
            import plot_utils  # type: ignore
        except ImportError:
            from runner import plot_utils  # type: ignore

        return plot_utils.ar(text, max_len=limit)
    except Exception:
        s = str(text)
        if limit is not None and limit > 0 and len(s) > limit:
            s = s[:limit] if limit <= 3 else (s[: limit - 3].rstrip() + "...")
        if _HAS_ARABIC_RE.search(s):
            return shape_arabic_text(s)
        return s


def _downscale_png_with_pillow(path: Path, max_bytes: int) -> None:
    try:
        from PIL import Image  # type: ignore
    except Exception:
        return

    with Image.open(path) as img:
        cur = img.convert("RGB")
        for _ in range(8):
            if path.stat().st_size <= max_bytes:
                return
            w, h = cur.size
            if w <= 320 or h <= 240:
                break
            cur = cur.resize((max(320, int(w * 0.75)), max(240, int(h * 0.75))))
            cur.save(path, format="PNG", optimize=True)


def _optimize_png_with_pillow(path: Path, target_bytes: int) -> None:
    """Losslessly optimize (and gently palette-quantize if needed) a PNG to stay compact."""
    try:
        from PIL import Image  # type: ignore
    except Exception:
        return
    if not path.exists() or path.stat().st_size <= target_bytes:
        return
    try:
        with Image.open(path) as img:
            opt_path = path.with_suffix(".opt.png")
            quant = img.convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
            quant.save(opt_path, format="PNG", optimize=True)
            if opt_path.exists() and opt_path.stat().st_size < path.stat().st_size:
                opt_path.replace(path)
            elif opt_path.exists():
                opt_path.unlink()
    except Exception:
        pass


def configure_matplotlib_arabic_font(
    cache_dir: Optional[Path] = None,
    allow_download: bool = False,
) -> Optional[str]:
    """Register a local Arabic-capable TTF/OTF font with Matplotlib (Amiri -> DejaVu Sans)."""
    font_path = find_arabic_font(cache_dir=cache_dir, allow_download=allow_download)
    try:
        import matplotlib  # type: ignore
        from matplotlib import font_manager  # type: ignore

        family: Optional[str] = None
        if font_path is not None:
            font_manager.fontManager.addfont(str(font_path))
            prop = font_manager.FontProperties(fname=str(font_path))
            family = prop.get_name() or None

        sans_serif: List[str] = ["Amiri", "DejaVu Sans"]
        if family and family not in sans_serif:
            if family.lower().startswith("amiri"):
                sans_serif = ["Amiri", "DejaVu Sans"]
            else:
                sans_serif = [family, "Amiri", "DejaVu Sans"]
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = sans_serif
        matplotlib.rcParams["axes.unicode_minus"] = False
        return family or "Amiri"
    except Exception:
        return None


def save_preview_chart(
    fig_or_img: Any,
    output_dir: Path,
    filename: str = "preview_chart.png",
    max_bytes: int = MAX_PREVIEW_CHART_BYTES,
    *,
    dpi: int = 200,
    pad_inches: float = 0.25,
) -> Path:
    """Save a Matplotlib figure or Pillow image while guaranteeing size <= max_bytes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename

    if hasattr(fig_or_img, "savefig"):
        dpi_ladder = [dpi] + [d for d in (200, 160, 130, 100, 80, 64, 48) if d < dpi]
        for cur_dpi in dpi_ladder:
            try:
                fig_or_img.savefig(out_path, dpi=cur_dpi, bbox_inches="tight", pad_inches=pad_inches)
            except TypeError:
                fig_or_img.savefig(out_path, dpi=cur_dpi, bbox_inches="tight")
            if out_path.exists() and out_path.stat().st_size > TARGET_COMPACT_CHART_BYTES:
                _optimize_png_with_pillow(out_path, min(max_bytes, TARGET_COMPACT_CHART_BYTES))
            if out_path.exists() and out_path.stat().st_size <= max_bytes:
                break
        if out_path.exists() and out_path.stat().st_size > max_bytes:
            _downscale_png_with_pillow(out_path, max_bytes)
        try:
            import matplotlib.pyplot as plt  # type: ignore

            plt.close(fig_or_img)
        except Exception:
            pass
        return out_path

    if hasattr(fig_or_img, "save"):
        fig_or_img.save(out_path, format="PNG", optimize=True)
        if out_path.exists() and out_path.stat().st_size > TARGET_COMPACT_CHART_BYTES:
            _optimize_png_with_pillow(out_path, min(max_bytes, TARGET_COMPACT_CHART_BYTES))
        if out_path.exists() and out_path.stat().st_size > max_bytes:
            _downscale_png_with_pillow(out_path, max_bytes)
        return out_path

    raise TypeError("fig_or_img must be a Matplotlib Figure or Pillow Image")


def _pdf_escape_ascii(text: str) -> str:
    pre = (
        (text or "")
        .replace("\u2194", "<->")
        .replace("\u02e4", "'")
        .replace("\u0295", "'")
        .replace("\u0294", "'")
        .replace("\u2205", "0")
    )
    safe = pre.encode("ascii", errors="replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_minimal_pdf(out_path: Path, title: str, sections: List[Tuple[str, str]]) -> Path:
    """Pure-stdlib valid PDF-1.4 fallback when Matplotlib is unavailable."""
    lines: List[str] = [title, "=" * min(72, max(12, len(title))), ""]
    for heading, body in sections:
        lines.append(heading)
        lines.append("-" * min(60, max(8, len(heading))))
        for kind, payload in _parse_markdown_body_blocks(body):
            if kind == "table":
                hdr = " | ".join(payload["headers"])
                lines.extend(textwrap.wrap(hdr, width=82) or [""])
                for r in payload["rows"]:
                    row_s = " | ".join(r)
                    lines.extend(textwrap.wrap(row_s, width=82) or [""])
            else:
                wrapped = textwrap.wrap(_strip_inline_markdown(str(payload)), width=82) or [""]
                lines.extend(wrapped)
        lines.append("")

    # Cap to 48 lines per single-page fallback
    lines = lines[:48]
    stream_cmds = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
    for idx, ln in enumerate(lines):
        esc = _pdf_escape_ascii(ln)
        if idx == 0:
            stream_cmds.append(f"({esc}) Tj")
        else:
            stream_cmds.append(f"T* ({esc}) Tj")
    stream_cmds.append("ET")
    stream_bytes = ("\n".join(stream_cmds) + "\n").encode("ascii")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"endstream\nendobj\n",
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: List[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    out_path.write_bytes(bytes(buf))
    return out_path


def _is_valid_font_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 10_000:
            return False
        with path.open("rb") as fh:
            hdr = fh.read(4)
        return hdr in _FONT_MAGIC_HEADERS
    except OSError:
        return False


def find_arabic_font(cache_dir: Optional[Path] = None, allow_download: bool = False) -> Optional[Path]:
    """Locate a local Unicode Arabic TrueType/OpenType font (Amiri -> Noto -> DejaVu Sans).

    External URL fetching is disabled by default (`allow_download=False`) to prevent
    runtime hangs during PDF/chart rendering.
    """
    global _CACHED_ARABIC_FONT
    env_font = os.environ.get("COLAB_HUB_ARABIC_FONT", "").strip()
    if env_font:
        p = Path(env_font)
        if _is_valid_font_file(p):
            return p

    if cache_dir is None and _CACHED_ARABIC_FONT is not None and _is_valid_font_file(_CACHED_ARABIC_FONT):
        return _CACHED_ARABIC_FONT

    preferred_names = (
        "Amiri-Regular.ttf",
        "NotoNaskhArabic-Regular.ttf",
        "NotoSansArabic-Regular.ttf",
        "ScheherazadeNew-Regular.ttf",
    )
    cache_candidates: List[Path] = []
    if cache_dir is not None:
        cache_candidates.append(Path(cache_dir) / "fonts")
    cache_candidates.append(Path("/tmp/lab_cache/fonts"))
    cache_candidates.append(Path("/tmp/colab_hub_cache/fonts"))
    cache_candidates.append(Path.home() / ".cache" / "colab_hub" / "fonts")

    for cdir in cache_candidates:
        for fname in preferred_names:
            cand = cdir / fname
            if _is_valid_font_file(cand):
                _CACHED_ARABIC_FONT = cand
                return cand

    dedicated_system_candidates: List[Path] = [
        # Linux / Colab dedicated Arabic fonts
        Path("/usr/share/fonts/truetype/amiri/Amiri-Regular.ttf"),
        Path("/usr/share/fonts/truetype/hosny-amiri/Amiri-Regular.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"),
        Path("/usr/share/fonts/truetype/scheherazade/ScheherazadeNew-Regular.ttf"),
        # Windows dedicated Arabic fonts
        Path("C:/Windows/Fonts/Amiri-Regular.ttf"),
        Path("C:/Windows/Fonts/NotoSansArabic-Regular.ttf"),
        Path("C:/Windows/Fonts/NotoNaskhArabic-Regular.ttf"),
    ]
    for cand in dedicated_system_candidates:
        if _is_valid_font_file(cand):
            _CACHED_ARABIC_FONT = cand
            return cand

    linux_fonts_root = Path("/usr/share/fonts")
    if linux_fonts_root.exists():
        for pattern in ("*amiri*regular*.ttf", "*notosansarabic*.ttf", "*notonaskharabic*.ttf"):
            for cand in sorted(linux_fonts_root.rglob(pattern)):
                if _is_valid_font_file(cand):
                    _CACHED_ARABIC_FONT = cand
                    return cand

    if allow_download:
        target_dir: Optional[Path] = None
        if cache_dir is not None:
            target_dir = Path(cache_dir) / "fonts"
        elif os.name == "posix":
            target_dir = Path("/tmp/colab_hub_cache/fonts")
        else:
            target_dir = Path.home() / ".cache" / "colab_hub" / "fonts"

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname, url in ARABIC_FONT_URLS:
                dst = target_dir / fname
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "ColabHubRunner/1.0"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        data = resp.read()
                    if len(data) > 10_000 and data[:4] in _FONT_MAGIC_HEADERS:
                        fd, tmp_name = tempfile.mkstemp(dir=str(target_dir), suffix=".tmp")
                        os.close(fd)
                        tmp_path = Path(tmp_name)
                        tmp_path.write_bytes(data)
                        tmp_path.replace(dst)
                        _CACHED_ARABIC_FONT = dst
                        return dst
                except Exception:
                    continue
        except Exception:
            pass

    generic_system_candidates: List[Path] = [
        # Windows generic fallbacks
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/trado.ttf"),
        # macOS generic fallbacks
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    ]
    for cand in generic_system_candidates:
        if _is_valid_font_file(cand):
            return cand

    dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if _is_valid_font_file(dejavu):
        return dejavu
    try:
        import matplotlib  # type: ignore

        mpl_dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if _is_valid_font_file(mpl_dejavu):
            return mpl_dejavu
    except Exception:
        pass
    return None


_FONT_CMAP_CACHE: Dict[str, frozenset[int]] = {}


def _get_font_cmap(font_path: Optional[Path]) -> frozenset[int]:
    """Return the set of supported Unicode codepoints for a TTF/OTF font file (cached)."""
    if font_path is None:
        return frozenset()
    key = str(font_path)
    if key in _FONT_CMAP_CACHE:
        return _FONT_CMAP_CACHE[key]
    cps: set[int] = set()
    try:
        from fontTools.ttLib import TTFont  # type: ignore

        with TTFont(key, lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
            cps.update(int(k) for k in cmap.keys())
    except Exception:
        try:
            from matplotlib.ft2font import FT2Font  # type: ignore

            ft = FT2Font(key)
            cps.update(int(k) for k in ft.get_charmap().keys())
        except Exception:
            pass
    result = frozenset(cps)
    _FONT_CMAP_CACHE[key] = result
    return result


def sanitize_pdf_ipa_text(text: str, active_font: Optional[Path]) -> str:
    """Replace IPA/arrow glyphs (ˤ U+02E4, ↔ U+2194, ∅ U+2205) with safe fallbacks if missing from active_font."""
    if not text:
        return text
    if not any(ch in text for ch in ("\u02e4", "\u2194", "\u2205", "\u0295", "\u0294")):
        return text
    cmap = _get_font_cmap(active_font)
    out = text
    if "\u02e4" in out and 0x02E4 not in cmap:
        out = out.replace("\u02e4", "\u0295" if 0x0295 in cmap else "'")
    if "\u0295" in out and 0x0295 not in cmap:
        out = out.replace("\u0295", "'")
    if "\u0294" in out and 0x0294 not in cmap:
        out = out.replace("\u0294", "'")
    if "\u2194" in out and 0x2194 not in cmap:
        out = out.replace("\u2194", "<->")
    if "\u2205" in out and 0x2205 not in cmap:
        out = out.replace("\u2205", "0")
    return out


def _find_latin_fallback_font(exclude: Optional[Path] = None) -> Optional[Path]:
    candidates: List[Path] = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    try:
        import matplotlib  # type: ignore

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    except Exception:
        pass
    candidates.extend([
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ])
    ex_resolved = exclude.resolve() if exclude is not None else None
    for cand in candidates:
        if _is_valid_font_file(cand):
            if ex_resolved is not None and cand.resolve() == ex_resolved:
                continue
            return cand
    return None


def _render_pdf_fpdf2(
    out_path: Path,
    title: str,
    sections: List[Tuple[str, str]],
    image_paths: Optional[List[Path]],
    rtl: bool,
    font_path: Path,
    image_captions: Optional[Dict[str, str]] = None,
) -> bool:
    """Render report PDF via fpdf2 with optional HarfBuzz RTL shaping and Unicode /ToUnicode preservation."""
    from fpdf import FPDF  # type: ignore

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    pdf.add_font("ArabicFont", fname=str(font_path))
    pdf.set_font("ArabicFont", size=11)

    fallback_font = _find_latin_fallback_font(exclude=font_path)
    has_latin_fallback = False
    if fallback_font is not None and hasattr(pdf, "set_fallback_fonts"):
        try:
            pdf.add_font("LatinFallback", fname=str(fallback_font))
            pdf.set_fallback_fonts(["LatinFallback"])
            has_latin_fallback = True
        except Exception:
            pass
    elif fallback_font is not None:
        try:
            pdf.add_font("LatinFallback", fname=str(fallback_font))
            has_latin_fallback = True
        except Exception:
            pass

    fallback_cmap = _get_font_cmap(fallback_font) if has_latin_fallback else frozenset()
    fallback_has_ipa = (0x02E4 in fallback_cmap and 0x2194 in fallback_cmap)

    has_harfbuzz = (
        importlib.util.find_spec("uharfbuzz") is not None
        and hasattr(pdf, "set_text_shaping")
    )

    def _is_mostly_arabic(text: str) -> bool:
        ar_cnt = len(_HAS_ARABIC_RE.findall(text))
        if ar_cnt == 0:
            return False
        lat_cnt = len(_LATIN_CHAR_RE.findall(text))
        return ar_cnt >= lat_cnt

    def _select_font_and_prepare(
        text: str,
        font_size: float,
        *,
        force_ltr: Optional[bool] = None,
    ) -> str:
        has_ar = bool(_HAS_ARABIC_RE.search(text))
        if not has_ar and has_latin_fallback and fallback_has_ipa and any(
            ch in text for ch in ("\u02e4", "\u2194", "\u2205", "\u0295", "\u0294")
        ):
            pdf.set_font("LatinFallback", size=font_size)
            if has_harfbuzz:
                pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")
            return sanitize_pdf_ipa_text(text, fallback_font)
        pdf.set_font("ArabicFont", size=font_size)
        safe_txt = sanitize_pdf_ipa_text(text, font_path)
        if rtl and has_ar:
            use_ltr = _needs_ltr_base(safe_txt) if force_ltr is None else force_ltr
            if has_harfbuzz and not use_ltr:
                # Pure Arabic without LTR metadata/operators: HarfBuzz RTL shaping handles ordering natively.
                pdf.set_text_shaping(use_shaping_engine=True, direction="rtl", script="arab", language="ara")
                return safe_txt
            # Mixed Arabic-Latin / LTR-metadata / arrow lines (or no HarfBuzz): disable the shaping engine
            # and emit explicit visual order with isolated Arabic runs so Latin tokens & brackets never flip.
            if has_harfbuzz:
                pdf.set_text_shaping(use_shaping_engine=False)
            clean_visual_src = _BIDI_CONTROL_CHARS_RE.sub("", safe_txt)
            try:
                shaped = shape_arabic_text(clean_visual_src, force_ltr=use_ltr)
            except TypeError:
                shaped = shape_arabic_text(clean_visual_src)
            return _BIDI_CONTROL_CHARS_RE.sub("", shaped)
        if has_harfbuzz:
            pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")
        return safe_txt

    def _ensure_space(min_h: float) -> None:
        """Start a new page when less than `min_h` mm remain (keep-with-next / anti-orphan)."""
        if pdf.get_y() + min_h > pdf.page_break_trigger:
            pdf.add_page()

    def _wrap_logical_for_width(
        text: str,
        max_mm: float,
        font_size: float,
        *,
        force_ltr: Optional[bool] = None,
    ) -> List[str]:
        """Wrap logical text BEFORE BiDi/shaping so line 1 -> 2 -> 3 stay in natural reading order."""
        est_chars = max(18, int(max_mm / max(1.2, font_size * 0.215)))
        lines: List[str] = []
        for para in str(text).split("\n"):
            if not para.strip():
                lines.append("")
                continue
            wrapped = textwrap.wrap(
                para,
                width=est_chars,
                break_long_words=False,
                break_on_hyphens=False,
            ) or [para]
            # Tighten wrap width if a shaped line still exceeds `max_mm` so multi_cell never re-wraps BiDi text.
            for chunk in wrapped:
                shaped_probe = _select_font_and_prepare(chunk, font_size, force_ltr=force_ltr)
                try:
                    w_mm = float(pdf.get_string_width(shaped_probe))
                except Exception:
                    w_mm = 0.0
                if w_mm > max_mm * 0.98 and len(chunk) > 20:
                    narrower = max(14, int(len(chunk) * (max_mm * 0.92 / max(w_mm, 1.0))))
                    lines.extend(
                        textwrap.wrap(
                            chunk,
                            width=narrower,
                            break_long_words=False,
                            break_on_hyphens=False,
                        )
                        or [chunk]
                    )
                else:
                    lines.append(chunk)
        return lines

    def _write_line(line: str, line_h: float, font_size: float, *, keep_with_next: float = 0.0) -> None:
        clean_line = _strip_inline_markdown(line)
        if not clean_line.strip():
            pdf.ln(line_h * 0.6)
            return
        line_is_ltr = _needs_ltr_base(clean_line)
        is_pure_arabic_rtl = bool(rtl and (not line_is_ltr) and _HAS_ARABIC_RE.search(clean_line))
        logical_chunks = _wrap_logical_for_width(
            clean_line,
            float(pdf.epw),
            font_size,
            force_ltr=line_is_ltr,
        )
        n_lines = max(1, len(logical_chunks))
        avail_lines = int(max(0.0, pdf.page_break_trigger - pdf.get_y()) // line_h)
        if n_lines > avail_lines and (n_lines <= 4 or avail_lines < 2):
            # Short paragraphs stay together; never leave a lone 1-line orphan at the page bottom.
            pdf.add_page()
        elif keep_with_next > 0.0:
            _ensure_space(n_lines * line_h + keep_with_next)
        for chunk in logical_chunks:
            if not chunk.strip():
                pdf.ln(line_h * 0.5)
                continue
            _ensure_space(line_h)
            rendered = _select_font_and_prepare(chunk, font_size, force_ltr=line_is_ltr)
            pdf.set_x(pdf.l_margin)
            cell_align = "R" if is_pure_arabic_rtl else "L"
            pdf.multi_cell(pdf.epw, line_h, rendered, align=cell_align, new_x="LMARGIN", new_y="NEXT")
            if has_harfbuzz:
                pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")

    def _render_table(tbl: Dict[str, Any]) -> None:
        headers: List[str] = tbl["headers"]
        rows: List[List[str]] = tbl["rows"]
        aligns: List[str] = tbl["alignments"]
        ncols = len(headers)
        if ncols == 0:
            return
        max_lens = [max([len(headers[c])] + [len(r[c]) for r in rows]) for c in range(ncols)]
        weights = [max(4.0, min(32.0, float(ml))) for ml in max_lens]
        total_w = sum(weights) or float(ncols)
        col_widths = [float(pdf.epw) * (w / total_w) for w in weights]
        line_h = 4.5
        pad_y = 1.2

        def _draw_row(cells: List[str], *, is_header: bool) -> None:
            # Wrap each cell in LOGICAL order BEFORE BiDi/shaping so wrapped Arabic lines stay in
            # natural reading order (line 1 -> line 2) and never get re-wrapped after visual shaping.
            wrapped_logical_cells: List[Tuple[List[str], bool]] = []
            max_lines = 1
            for c_idx, raw_c in enumerate(cells):
                clean_c = _strip_inline_markdown(raw_c)
                cell_is_ltr = _needs_ltr_base(clean_c)
                if not clean_c.strip():
                    wrapped_logical_cells.append(([""], cell_is_ltr))
                    continue
                cw_in = max(4.0, col_widths[c_idx] - 2.0)
                cell_lines = _wrap_logical_for_width(
                    clean_c,
                    cw_in,
                    8.0,
                    force_ltr=cell_is_ltr,
                )
                wrapped_logical_cells.append((cell_lines or [clean_c], cell_is_ltr))
                max_lines = max(max_lines, len(cell_lines) if cell_lines else 1)
            row_h = max_lines * line_h + 2.0 * pad_y
            if pdf.get_y() + row_h > pdf.page_break_trigger:
                pdf.add_page()
                if not is_header:
                    _draw_row(headers, is_header=True)
            y0 = pdf.get_y()
            x0 = pdf.l_margin
            pdf.set_draw_color(203, 213, 225)
            pdf.set_fill_color(241, 245, 249) if is_header else pdf.set_fill_color(255, 255, 255)
            prev_auto = getattr(pdf, "auto_page_break", True)
            prev_b_margin = getattr(pdf, "b_margin", 15.0)
            pdf.set_auto_page_break(False)
            try:
                for c_idx, (logical_lines, cell_is_ltr) in enumerate(wrapped_logical_cells):
                    cw = col_widths[c_idx]
                    pdf.rect(x0, y0, cw, row_h, style="DF" if is_header else "D")
                    if any(ln.strip() for ln in logical_lines):
                        al = "C" if is_header else aligns[c_idx]
                        if (
                            not is_header
                            and al == "L"
                            and rtl
                            and (not cell_is_ltr)
                            and any(_HAS_ARABIC_RE.search(ln) for ln in logical_lines)
                        ):
                            al = "R"
                        cw_in = max(2.0, cw - 2.0)
                        for l_idx, logical_ln in enumerate(logical_lines):
                            if not logical_ln.strip():
                                continue
                            rendered_ln = _select_font_and_prepare(
                                logical_ln,
                                8.0,
                                force_ltr=cell_is_ltr,
                            )
                            pdf.set_xy(x0 + 1.0, y0 + pad_y + l_idx * line_h)
                            pdf.multi_cell(cw_in, line_h, rendered_ln, align=al)
                            if has_harfbuzz:
                                pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")
                    x0 += cw
            finally:
                pdf.set_auto_page_break(prev_auto, margin=prev_b_margin)
            pdf.set_y(y0 + row_h)

        pdf.ln(1.5)
        _draw_row(headers, is_header=True)
        for row in rows:
            _draw_row(row, is_header=False)
        pdf.ln(2.0)

    _write_line(title, 8.5, 15)
    pdf.ln(3)
    for heading, body in sections:
        # Keep the heading with at least two body lines so it is never stranded at a page bottom.
        _write_line(heading, 7.5, 12, keep_with_next=2 * 5.5 + 1.0)
        pdf.ln(1)
        for kind, payload in _parse_markdown_body_blocks(body):
            if kind == "table":
                _render_table(payload)
            else:
                _write_line(str(payload), 5.5, 9.5)
        pdf.ln(3)

    fig_no = 0
    for img_p in image_paths or []:
        if not img_p.exists():
            continue
        fig_no += 1
        caption = (image_captions or {}).get(img_p.name) or (image_captions or {}).get(str(img_p))
        if not caption:
            caption = _humanize_image_caption(img_p, report_title=title, fig_index=fig_no)
        img_w = min(180.0, float(pdf.epw))
        img_h = img_w * 0.6
        try:
            from PIL import Image as _PILImage  # type: ignore

            with _PILImage.open(str(img_p)) as _im:
                if _im.width > 0:
                    img_h = img_w * (float(_im.height) / float(_im.width))
        except Exception:
            pass
        # Reuse the current page when caption + figure fit; otherwise start a fresh page.
        if pdf.get_y() + 7.0 + 2.0 + img_h > pdf.page_break_trigger:
            pdf.add_page()
        _write_line(caption, 7.0, 11)
        pdf.ln(2)
        pdf.set_x(pdf.l_margin)
        pdf.image(str(img_p), w=img_w)
        pdf.ln(3)

    pdf.output(str(out_path))
    return True


def render_report_pdf(
    output_dir: Path,
    title: str,
    sections: List[Tuple[str, str]],
    image_paths: Optional[List[Path]] = None,
    filename: str = "report.pdf",
    rtl: bool = False,
    cache_dir: Optional[Path] = None,
    image_captions: Optional[Dict[str, str]] = None,
    allow_font_download: bool = False,
    timeout_sec: float = 60.0,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Path:
    """Render a multi-section PDF report with local fonts and a strict timeout (default 60s)."""
    logger = logging.getLogger("colab_hub.reporting")

    def _log(msg: str, *, is_error: bool = False) -> None:
        if is_error:
            logger.error(msg)
        else:
            logger.info(msg)
        if callable(log_fn):
            try:
                log_fn(msg)
            except Exception:
                pass
        try:
            stream = sys.stderr if is_error else sys.stdout
            stream.write(msg if msg.endswith("\n") else msg + "\n")
            stream.flush()
        except Exception:
            pass

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    t0 = time.monotonic()
    is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists())
    if rtl:
        ensure_arabic_shaping_libs(auto_install=is_colab)
    ensure_pdf_rendering_libs(auto_install=is_colab)
    font_path = find_arabic_font(cache_dir=cache_dir, allow_download=allow_font_download)
    _log(
        f"[pdf_render] start filename={filename} timeout={timeout_sec:.1f}s "
        f"rtl={rtl} font={font_path if font_path else 'none'}"
    )

    tmp_pdf = output_dir / f".{filename}.{os.getpid()}.tmp"
    result_state: Dict[str, Any] = {"ok": False, "backend": None, "error": None}

    def _render_worker() -> None:
        if font_path is not None:
            try:
                if _render_pdf_fpdf2(
                    tmp_pdf, title, sections, image_paths, rtl, font_path, image_captions=image_captions
                ):
                    result_state["ok"] = True
                    result_state["backend"] = "fpdf2"
                    return
            except Exception as exc:
                _log(f"[pdf_render] fpdf2 failed: {exc!r}\n{traceback.format_exc()}", is_error=True)

        try:
            import matplotlib

            matplotlib.use("Agg")
            matplotlib.rcParams["pdf.fonttype"] = 42
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = ["Amiri", "DejaVu Sans"]
            import matplotlib.image as mpimg  # type: ignore
            import matplotlib.pyplot as plt  # type: ignore
            from matplotlib.backends.backend_pdf import PdfPages  # type: ignore
            from matplotlib.font_manager import FontProperties  # type: ignore

            font_prop = FontProperties(fname=str(font_path)) if font_path is not None else None
            native_bidi = _matplotlib_has_native_bidi()
            if not rtl:
                fmt = lambda s: s  # noqa: E731
            elif native_bidi:
                # Matplotlib >= 3.11 runs HarfBuzz/FriBidi itself: feed logical text (no pre-shaping => no double reversal).
                fmt = lambda s: s  # noqa: E731
            else:
                fmt = lambda s: shape_arabic_text(s) if _HAS_ARABIC_RE.search(s) else s  # noqa: E731
            fp_kw: Dict[str, Any] = {"fontproperties": font_prop} if font_prop is not None else {}

            with PdfPages(tmp_pdf) as pdf:
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.text(0.08, 0.94, fmt(title), fontsize=16, fontweight="bold", va="top", **fp_kw)
                y = 0.89
                for heading, body in sections:
                    if y < 0.18:
                        pdf.savefig(fig)
                        plt.close(fig)
                        fig = plt.figure(figsize=(8.27, 11.69))
                        y = 0.94
                    fig.text(0.08, y, fmt(heading), fontsize=12, fontweight="bold", va="top", **fp_kw)
                    y -= 0.03
                    for kind, payload in _parse_markdown_body_blocks(body):
                        if kind == "table":
                            headers_t: List[str] = payload["headers"]
                            rows_t: List[List[str]] = payload["rows"]
                            aligns_t: List[str] = payload["alignments"]
                            ncols_t = len(headers_t)
                            if ncols_t == 0:
                                continue
                            max_lens_t = [
                                max([len(headers_t[c])] + [len(r[c]) for r in rows_t])
                                for c in range(ncols_t)
                            ]
                            weights_t = [max(4.0, min(28.0, float(ml))) for ml in max_lens_t]
                            tot_wt = sum(weights_t) or float(ncols_t)
                            tbl_x0 = 0.08
                            tbl_w = 0.84
                            col_ws = [tbl_w * (w / tot_wt) for w in weights_t]
                            col_xs: List[float] = []
                            cx = tbl_x0
                            for cw in col_ws:
                                col_xs.append(cx)
                                cx += cw

                            def _draw_mpl_table_row(cells_r: List[str], is_hdr: bool) -> None:
                                nonlocal fig, y
                                if y < 0.08:
                                    pdf.savefig(fig)
                                    plt.close(fig)
                                    fig = plt.figure(figsize=(8.27, 11.69))
                                    y = 0.94
                                for c_i, raw_cell in enumerate(cells_r):
                                    clean_c = _strip_inline_markdown(raw_cell)
                                    al_code = "C" if is_hdr else aligns_t[c_i]
                                    if al_code == "C":
                                        ha = "center"
                                        tx = col_xs[c_i] + col_ws[c_i] * 0.5
                                    elif al_code == "R":
                                        ha = "right"
                                        tx = col_xs[c_i] + col_ws[c_i] - 0.004
                                    else:
                                        ha = "left"
                                        tx = col_xs[c_i] + 0.004
                                    cell_disp = fmt(clean_c)
                                    fig.text(
                                        tx,
                                        y,
                                        cell_disp,
                                        fontsize=8.0,
                                        fontweight="bold" if is_hdr else "normal",
                                        ha=ha,
                                        va="top",
                                        **fp_kw,
                                    )
                                y -= 0.022

                            _draw_mpl_table_row(headers_t, is_hdr=True)
                            for row_t in rows_t:
                                _draw_mpl_table_row(row_t, is_hdr=False)
                            y -= 0.010
                        else:
                            clean_txt = _strip_inline_markdown(str(payload))
                            wrapped_chunks = wrap_and_shape_bidi_lines(
                                clean_txt, width=90, rtl=rtl, native_bidi=native_bidi
                            )
                            if len(wrapped_chunks) <= 3 and y - 0.022 * len(wrapped_chunks) < 0.08:
                                # Keep short paragraphs together; avoid orphaned 1-2 line pages.
                                pdf.savefig(fig)
                                plt.close(fig)
                                fig = plt.figure(figsize=(8.27, 11.69))
                                y = 0.94
                            for chunk in wrapped_chunks:
                                if y < 0.08:
                                    pdf.savefig(fig)
                                    plt.close(fig)
                                    fig = plt.figure(figsize=(8.27, 11.69))
                                    y = 0.94
                                fig.text(0.09, y, chunk, fontsize=9.5, va="top", **fp_kw)
                                y -= 0.022
                    y -= 0.018
                pdf.savefig(fig)
                plt.close(fig)

                fig_no_m = 0
                for img_p in image_paths or []:
                    if not img_p.exists():
                        continue
                    fig_no_m += 1
                    img = mpimg.imread(str(img_p))
                    fig_i, ax = plt.subplots(figsize=(8.27, 6.0))
                    ax.imshow(img)
                    ax.axis("off")
                    caption = (image_captions or {}).get(img_p.name) or (image_captions or {}).get(str(img_p))
                    if not caption:
                        caption = _humanize_image_caption(img_p, report_title=title, fig_index=fig_no_m)
                    ax.set_title(fmt(caption), fontsize=11, **fp_kw)
                    pdf.savefig(fig_i, bbox_inches="tight")
                    plt.close(fig_i)
            result_state["ok"] = True
            result_state["backend"] = "matplotlib"
        except Exception as exc:
            result_state["error"] = exc
            _log(f"[pdf_render] matplotlib PdfPages failed: {exc!r}\n{traceback.format_exc()}", is_error=True)

    worker = threading.Thread(target=_render_worker, name="colab-hub-pdf-render", daemon=True)
    worker.start()
    worker.join(timeout=max(0.05, float(timeout_sec)))

    if worker.is_alive():
        elapsed = time.monotonic() - t0
        _log(
            f"[pdf_render] TIMEOUT after {elapsed:.2f}s (limit={timeout_sec:.1f}s) — "
            f"falling back to minimal stdlib PDF",
            is_error=True,
        )
        return _write_minimal_pdf(out_path, title, sections)

    if result_state["ok"] and tmp_pdf.exists():
        tmp_pdf.replace(out_path)
        elapsed = time.monotonic() - t0
        _log(
            f"[pdf_render] done backend={result_state['backend']} elapsed={elapsed:.2f}s "
            f"bytes={out_path.stat().st_size}"
        )
        return out_path

    if tmp_pdf.exists():
        try:
            tmp_pdf.unlink()
        except OSError:
            pass
    elapsed = time.monotonic() - t0
    _log(f"[pdf_render] fallback_minimal_pdf elapsed={elapsed:.2f}s")
    return _write_minimal_pdf(out_path, title, sections)


def write_summary_markdown(
    output_dir: Path,
    title: str,
    metadata: Dict[str, Any],
    highlights: List[str],
    notes: Optional[List[str]] = None,
) -> Path:
    """Write standardized SUMMARY_FOR_GEMINI.md for Gemini & Telegram inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "SUMMARY_FOR_GEMINI.md"

    parts: List[str] = [f"# {title}\n"]

    if metadata:
        parts.append("## Metadata")
        for k, v in metadata.items():
            parts.append(f"- `{k}`: `{v}`")
        parts.append("")

    if highlights:
        parts.append("## Key Findings")
        for item in highlights:
            clean_item = re.sub(r"^\s*-\s+", "", str(item))
            parts.append(f"- {clean_item}")
        parts.append("")

    artifacts = [
        f"- `{p.name}` ({p.stat().st_size:,} B)"
        for p in sorted(output_dir.iterdir())
        if p.is_file() and p.name not in ("SUMMARY_FOR_GEMINI.md", "_checkpoint.json")
    ]
    parts.append("## Output Artifacts")
    parts.extend(artifacts or ["- (none)"])
    parts.append("")

    if notes:
        parts.append("## Notes")
        for n in notes:
            parts.append(f"- {n}")
        parts.append("")

    text = "\n".join(parts)
    capped = truncate_utf8_bytes(text, MAX_SUMMARY_BYTES, "\n\n... (truncated to 64 KB cap)\n")
    summary_path.write_bytes(capped.encode("utf-8"))
    return summary_path
