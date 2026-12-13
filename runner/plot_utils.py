"""Centralized Arabic RTL Matplotlib plotting, font setup, and failure logging helpers."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any, List, Optional

_LOGGER = logging.getLogger("colab_hub.plot")
_HAS_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_WARNED_MISSING_SHAPING = False


def log_plot_failure(
    stage: str,
    exc: BaseException,
    *,
    report_progress: Any = None,
) -> str:
    """Log full traceback for a plotting/rendering failure; never emit a 1x1 placeholder PNG."""
    tb = traceback.format_exc()
    msg = f"[plot_error] stage={stage} exc={exc!r}\n{tb}"
    _LOGGER.error(msg)
    try:
        sys.stderr.write(msg if msg.endswith("\n") else msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass
    if callable(report_progress):
        try:
            report_progress(None, f"Plot error ({stage}): {exc}", level="error")
        except Exception:
            pass
    return tb


def _truncate_logical_text(text: str, max_len: Optional[int]) -> str:
    if max_len is None or max_len <= 0 or len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    prefix = text[: max_len - 3]
    while prefix and unicodedata.category(prefix[-1]) in ("Mn", "Mc", "Me"):
        prefix = prefix[:-1]
    prefix = prefix.rstrip()
    return f"{prefix}..."


def ar(text: Any, max_len: Optional[int] = None) -> str:
    """Normalize to NFC, truncate logical Arabic/mixed text, then reshape and apply BiDi display."""
    global _WARNED_MISSING_SHAPING
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    if not s:
        return ""

    s = _truncate_logical_text(s, max_len)
    if not _HAS_ARABIC_RE.search(s):
        return s

    try:
        import arabic_reshaper  # type: ignore
        try:
            from bidi.algorithm import get_display  # type: ignore
        except ImportError:
            from bidi import get_display  # type: ignore

        return str(get_display(arabic_reshaper.reshape(s)))
    except ImportError:
        if not _WARNED_MISSING_SHAPING:
            _WARNED_MISSING_SHAPING = True
            _LOGGER.warning(
                "[plot_utils] arabic_reshaper or python-bidi is not installed; returning unshaped Arabic text."
            )
        return s
    except Exception as exc:
        log_plot_failure("ar_shaping", exc)
        return s


def configure_arabic_matplotlib(cache_dir: Optional[Path] = None) -> Optional[str]:
    """Configure local Amiri -> DejaVu Sans fonts in Matplotlib without external webfont requests."""
    try:
        import matplotlib  # type: ignore
        from matplotlib import font_manager  # type: ignore
    except Exception as exc:
        log_plot_failure("configure_arabic_matplotlib.import", exc)
        return None

    is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists())
    font_path: Optional[Path] = None
    try:
        try:
            import reporting  # type: ignore
        except ImportError:
            from runner import reporting  # type: ignore

        reporting.ensure_arabic_shaping_libs(auto_install=is_colab)
        font_path = reporting.find_arabic_font(cache_dir=cache_dir, allow_download=is_colab)
    except Exception:
        font_path = None

    family: Optional[str] = None
    if font_path is not None:
        try:
            font_manager.fontManager.addfont(str(font_path))
            prop = font_manager.FontProperties(fname=str(font_path))
            family = prop.get_name() or None
        except Exception as exc:
            log_plot_failure("configure_arabic_matplotlib.addfont", exc)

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


def save_figure_safely(
    fig: Any,
    output_dir: Path,
    filename: str = "preview_chart.png",
    *,
    max_bytes: int = 200_000,
    stage: str = "savefig",
    report_progress: Any = None,
) -> Optional[Path]:
    """Save a Matplotlib figure via reporting.save_preview_chart with timing logs; never emit 1x1 PNG."""
    out_path = Path(output_dir) / filename
    t0 = time.monotonic()
    try:
        sys.stdout.write(f"[plot] {stage} start -> {out_path}\n")
        sys.stdout.flush()
    except Exception:
        pass

    try:
        try:
            import reporting  # type: ignore
        except ImportError:
            from runner import reporting  # type: ignore

        saved = reporting.save_preview_chart(fig, Path(output_dir), filename=filename, max_bytes=max_bytes)
        elapsed = time.monotonic() - t0
        size_bytes = saved.stat().st_size if saved.exists() else 0
        try:
            sys.stdout.write(f"[plot] {stage} done elapsed={elapsed:.2f}s bytes={size_bytes}\n")
            sys.stdout.flush()
        except Exception:
            pass
        return saved
    except Exception as exc:
        log_plot_failure(stage, exc, report_progress=report_progress)
        return None
