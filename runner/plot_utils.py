"""Centralized Arabic RTL Matplotlib plotting, font setup, and failure logging helpers."""

from __future__ import annotations

import html
import logging
import os
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any, List, Optional, Sequence

_LOGGER = logging.getLogger("colab_hub.plot")
_HAS_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_ARABIC_PRES_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_FIRST_STRONG_RE = re.compile(r"[A-Za-z\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_ARABIC_RUN_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+"
    r"(?:(?:[ \t]+|[ \t]*(?:/|<->|↔|—|؛|،)[ \t]*)[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+)*"
)
_HTML_MATHML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_WARNED_MISSING_SHAPING = False
_WARNED_MISSING_ADJUST_TEXT = False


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


def clean_label_text(text: Any) -> str:
    """Normalize text to NFC, strip HTML/MathML tags, and replace underscores with spaces."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    if not s:
        return ""
    if "<" in s and ">" in s:
        s = _HTML_MATHML_TAG_RE.sub(" ", s)
    if "&" in s:
        s = html.unescape(s)
    s = s.replace("_", " ")
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    return "\n".join(lines).strip()


def _truncate_logical_text(text: str, max_len: Optional[int]) -> str:
    """Truncate text at a word boundary (never mid-Arabic word) and append '…'."""
    if max_len is None or max_len <= 0 or len(text) <= max_len:
        return text
    if max_len == 1:
        return "…"
    budget = max_len - 1
    cut = text.rfind(" ", 0, budget + 1)
    if cut > 0:
        prefix = text[:cut]
    else:
        prefix = text[:budget]
        while prefix and unicodedata.category(prefix[-1]) in ("Mn", "Mc", "Me"):
            prefix = prefix[:-1]
    prefix = prefix.rstrip(" \t-_.,;:/")
    if not prefix:
        prefix = text[:budget].rstrip()
    return f"{prefix}…"


def _bidi_display(reshaped: str, get_display: Any, base_dir: Optional[str] = None) -> str:
    if base_dir is not None:
        try:
            return str(get_display(reshaped, base_dir=base_dir))
        except TypeError:
            pass
    return str(get_display(reshaped))


def _shape_line(line: str, arabic_reshaper: Any, get_display: Any) -> str:
    if not _HAS_ARABIC_RE.search(line):
        return line
    first_strong = _FIRST_STRONG_RE.search(line)
    if first_strong and first_strong.group(0).isascii():
        # LTR-leading mixed text (e.g., "T1: ...", "Obsidian Vault: ... (3 books)"):
        # isolate each Arabic run so surrounding Latin text & parentheses never flip.
        def _replace_ar_run(match: re.Match[str]) -> str:
            seg = match.group(0)
            return _bidi_display(arabic_reshaper.reshape(seg), get_display, base_dir="R")

        return _ARABIC_RUN_RE.sub(_replace_ar_run, line)
    return _bidi_display(arabic_reshaper.reshape(line), get_display, base_dir="R")


def _matplotlib_has_native_bidi() -> bool:
    """Return True when Matplotlib >= 3.11 native HarfBuzz/FriBidi text layout is active.

    Matplotlib 3.11+ performs contextual Arabic shaping and Unicode BiDi reordering natively
    via ``matplotlib.ft2font.LayoutItem``. Passing pre-reshaped/BiDi-reversed strings from
    ``arabic_reshaper`` + ``python-bidi`` into Matplotlib 3.11+ causes double-reversal.
    """
    try:
        import matplotlib.ft2font as ft2  # type: ignore

        return hasattr(ft2, "LayoutItem")
    except Exception:
        return False


def ar(text: Any, max_len: Optional[int] = None) -> str:
    """Clean, NFC-normalize, word-boundary truncate, and shape/BiDi Arabic text when needed."""
    global _WARNED_MISSING_SHAPING
    if text is None:
        return ""
    s = clean_label_text(text)
    if not s:
        return ""

    s = _truncate_logical_text(s, max_len)
    if not _HAS_ARABIC_RE.search(s):
        return s

    # Idempotency guard: already reshaped into Arabic Presentation Forms -> never double-reverse.
    if _ARABIC_PRES_FORMS_RE.search(s):
        return s

    if _matplotlib_has_native_bidi():
        return s

    try:
        import arabic_reshaper  # type: ignore
        try:
            from bidi.algorithm import get_display  # type: ignore
        except ImportError:
            from bidi import get_display  # type: ignore

        if "\n" in s:
            return "\n".join(_shape_line(ln, arabic_reshaper, get_display) for ln in s.splitlines())
        return _shape_line(s, arabic_reshaper, get_display)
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
    """Configure local Arabic fonts (Amiri / Noto Sans Arabic -> DejaVu Sans) & readable defaults."""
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
    matplotlib.rcParams["font.size"] = 10
    matplotlib.rcParams["axes.titlesize"] = 11
    matplotlib.rcParams["axes.labelsize"] = 10
    matplotlib.rcParams["xtick.labelsize"] = 10
    matplotlib.rcParams["ytick.labelsize"] = 10
    matplotlib.rcParams["legend.fontsize"] = 10
    return family or "Amiri"


def apply_text_halo(text_artist: Any, *, linewidth: float = 3.0, foreground: str = "white") -> Any:
    """Attach a crisp white stroke halo around a Matplotlib Text artist for map/chart legibility."""
    try:
        import matplotlib.patheffects as pe  # type: ignore

        text_artist.set_path_effects([pe.withStroke(linewidth=linewidth, foreground=foreground)])
    except Exception:
        pass
    return text_artist


def adjust_map_labels(
    ax: Any,
    texts: Sequence[Any],
    *,
    x: Optional[Sequence[float]] = None,
    y: Optional[Sequence[float]] = None,
    arrowprops: Optional[dict] = None,
) -> bool:
    """Repel overlapping map/scatter labels using adjustText with leader lines."""
    global _WARNED_MISSING_ADJUST_TEXT
    if not texts:
        return False
    try:
        from adjustText import adjust_text  # type: ignore

        arrow_cfg = arrowprops if arrowprops is not None else {"arrowstyle": "-", "color": "#555", "lw": 0.7}
        kwargs: dict = {"ax": ax, "arrowprops": arrow_cfg}
        if x is not None and y is not None:
            kwargs["x"] = list(x)
            kwargs["y"] = list(y)
        adjust_text(list(texts), **kwargs)
        return True
    except ImportError:
        if not _WARNED_MISSING_ADJUST_TEXT:
            _WARNED_MISSING_ADJUST_TEXT = True
            _LOGGER.warning("[plot_utils] adjustText is not installed; skipping automatic label repulsion.")
        return False
    except Exception as exc:
        log_plot_failure("adjust_map_labels", exc)
        return False


def save_figure_safely(
    fig: Any,
    output_dir: Path,
    filename: str = "preview_chart.png",
    *,
    max_bytes: int = 200_000,
    dpi: int = 200,
    pad_inches: float = 0.25,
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

        try:
            saved = reporting.save_preview_chart(
                fig,
                Path(output_dir),
                filename=filename,
                max_bytes=max_bytes,
                dpi=dpi,
                pad_inches=pad_inches,
            )
        except TypeError:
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
