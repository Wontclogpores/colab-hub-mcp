"""Shared reporting, Arabic RTL chart shaping, size-capped preview charts, and PDF helpers."""

from __future__ import annotations

import textwrap
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_PREVIEW_CHART_BYTES = 1_500_000
MAX_SUMMARY_BYTES = 65_536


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


def shape_arabic_text(text: str) -> str:
    """Reshape and apply BiDi display ordering to Arabic text when optional libs exist."""
    if not text:
        return ""
    try:
        import arabic_reshaper  # type: ignore
        from bidi.algorithm import get_display  # type: ignore

        return str(get_display(arabic_reshaper.reshape(text)))
    except Exception:
        return text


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


def save_preview_chart(
    fig_or_img: Any,
    output_dir: Path,
    filename: str = "preview_chart.png",
    max_bytes: int = MAX_PREVIEW_CHART_BYTES,
) -> Path:
    """Save a Matplotlib figure or Pillow image while guaranteeing size <= max_bytes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename

    if hasattr(fig_or_img, "savefig"):
        for dpi in (150, 110, 85, 72, 56, 42):
            fig_or_img.savefig(out_path, dpi=dpi, bbox_inches="tight")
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
        if out_path.exists() and out_path.stat().st_size > max_bytes:
            _downscale_png_with_pillow(out_path, max_bytes)
        return out_path

    raise TypeError("fig_or_img must be a Matplotlib Figure or Pillow Image")


def _pdf_escape_ascii(text: str) -> str:
    safe = text.encode("ascii", errors="replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_minimal_pdf(out_path: Path, title: str, sections: List[Tuple[str, str]]) -> Path:
    """Pure-stdlib valid PDF-1.4 fallback when Matplotlib is unavailable."""
    lines: List[str] = [title, "=" * min(72, max(12, len(title))), ""]
    for heading, body in sections:
        lines.append(heading)
        lines.append("-" * min(60, max(8, len(heading))))
        for raw_line in body.splitlines():
            wrapped = textwrap.wrap(raw_line, width=82) or [""]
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


def render_report_pdf(
    output_dir: Path,
    title: str,
    sections: List[Tuple[str, str]],
    image_paths: Optional[List[Path]] = None,
    filename: str = "report.pdf",
    rtl: bool = False,
) -> Path:
    """Render a multi-section PDF report using Matplotlib PdfPages or stdlib PDF-1.4 fallback."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.image as mpimg  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.backends.backend_pdf import PdfPages  # type: ignore

        fmt = (lambda s: shape_arabic_text(s)) if rtl else (lambda s: s)
        with PdfPages(out_path) as pdf:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.94, fmt(title), fontsize=16, fontweight="bold", va="top")
            y = 0.89
            for heading, body in sections:
                if y < 0.14:
                    pdf.savefig(fig)
                    plt.close(fig)
                    fig = plt.figure(figsize=(8.27, 11.69))
                    y = 0.94
                fig.text(0.08, y, fmt(heading), fontsize=12, fontweight="bold", va="top")
                y -= 0.03
                for raw_line in body.splitlines():
                    for chunk in textwrap.wrap(raw_line, width=90) or [""]:
                        if y < 0.08:
                            pdf.savefig(fig)
                            plt.close(fig)
                            fig = plt.figure(figsize=(8.27, 11.69))
                            y = 0.94
                        fig.text(0.09, y, fmt(chunk), fontsize=9.5, va="top")
                        y -= 0.022
                y -= 0.018
            pdf.savefig(fig)
            plt.close(fig)

            for img_p in image_paths or []:
                if not img_p.exists():
                    continue
                img = mpimg.imread(str(img_p))
                fig_i, ax = plt.subplots(figsize=(8.27, 6.0))
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(fmt(img_p.name), fontsize=11)
                pdf.savefig(fig_i, bbox_inches="tight")
                plt.close(fig_i)
        return out_path
    except Exception:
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
            parts.append(f"- {item}")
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
