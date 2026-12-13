"""Shared Classical/MSA Arabic preprocessing helpers for Zone 3 Turats recipes.

Provides diacritic (tashkil) stripping with exact character offset mapping back
to the original vocalized text, plus configurable Arabic orthographic
normalization for MSA models (Stanza PADT, CAMeLBERT NER, bge-reranker-v2-m3)
and lexical/LSH matching — without mutating original display/output text.
"""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

# Arabic combining diacritics (harakat, tanwin, shadda, sukun, superscript alif, Qur'anic marks)
ARABIC_TASHKIL_CHARS = frozenset(
    [
        *(chr(cp) for cp in range(0x064B, 0x0660)),  # Fathatan..Wavy Hamza Below
        "\u0670",  # Superscript Alif
        *(chr(cp) for cp in range(0x06D6, 0x06EE)),  # Qur'anic annotation signs
    ]
)
ARABIC_TATWIL = "\u0640"

TASHKIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
TASHKIL_AND_TATWIL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
ALIF_VARIANTS_RE = re.compile(r"[أإآٱ]")
HAMZA_CARRIERS_RE = re.compile(r"[ؤئ]")
ARABIC_PUNCT_RE = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4\u00AB\u00BB\"'`~!@#$%^&*()\-_=+\[\]{};:,.<>/?\\|،؛؟«»…]+")
WHITESPACE_RE = re.compile(r"\s+")


def is_tashkil_char(ch: str, *, include_tatwil: bool = False) -> bool:
    """Return True if `ch` is an Arabic diacritic mark (and optionally tatwil)."""
    if not ch:
        return False
    if ch in ARABIC_TASHKIL_CHARS:
        return True
    return include_tatwil and ch == ARABIC_TATWIL


def strip_tashkil(text: str, *, strip_tatwil: bool = True) -> str:
    """Remove Arabic harakat/tashkil (and optionally tatwil) without altering base letters."""
    if not text:
        return ""
    pattern = TASHKIL_AND_TATWIL_RE if strip_tatwil else TASHKIL_RE
    return pattern.sub("", text)


def strip_tashkil_with_offsets(
    text: str,
    *,
    strip_tatwil: bool = True,
) -> Tuple[str, List[int]]:
    """Strip tashkil and return `(stripped_text, orig_offsets)`.

    `orig_offsets[i]` is the exact character index in `text` corresponding to
    `stripped_text[i]`, enabling lossless projection of model spans/tokens back
    to the vocalized source string.
    """
    if not text:
        return "", []
    chars: List[str] = []
    offsets: List[int] = []
    for idx, ch in enumerate(text):
        if is_tashkil_char(ch, include_tatwil=strip_tatwil):
            continue
        chars.append(ch)
        offsets.append(idx)
    return "".join(chars), offsets


def project_span_to_original(
    original_text: str,
    orig_offsets: Sequence[int],
    start: int,
    end: int,
    *,
    include_trailing_tashkil: bool = True,
) -> Tuple[int, int]:
    """Map a `[start, end)` span in stripped text back to `[orig_start, orig_end)` in `original_text`."""
    n_stripped = len(orig_offsets)
    if n_stripped == 0 or not original_text:
        return 0, 0
    s = max(0, min(start, n_stripped))
    e = max(s, min(end, n_stripped))
    if s == n_stripped:
        return len(original_text), len(original_text)
    orig_start = orig_offsets[s]
    if e <= s:
        return orig_start, orig_start
    orig_end = orig_offsets[e - 1] + 1
    if include_trailing_tashkil:
        n_orig = len(original_text)
        while orig_end < n_orig and is_tashkil_char(original_text[orig_end], include_tatwil=False):
            orig_end += 1
    return orig_start, orig_end


def normalize_arabic_orthography(
    text: str,
    *,
    strip_diacritics: bool = True,
    strip_tatwil: bool = True,
    normalize_alif: bool = True,
    normalize_ta_marbuta: bool = False,
    normalize_alif_maqsura: bool = False,
    normalize_hamza: bool = False,
    strip_punctuation: bool = False,
    collapse_whitespace: bool = False,
) -> str:
    """Normalize Arabic text for model inference or lexical/LSH matching.

    Keep `normalize_ta_marbuta` and `normalize_alif_maqsura` False when feeding
    MSA neural models (Stanza/CAMeLBERT), and enable them only for fuzzy lexical
    or n-gram/LSH matching. Never overwrite output display text with this result.
    """
    if not text:
        return ""
    out = strip_tashkil(text, strip_tatwil=strip_tatwil) if strip_diacritics else text
    if normalize_alif:
        out = ALIF_VARIANTS_RE.sub("ا", out)
    if normalize_hamza:
        out = HAMZA_CARRIERS_RE.sub("ء", out)
    if normalize_ta_marbuta:
        out = out.replace("ة", "ه")
    if normalize_alif_maqsura:
        out = out.replace("ى", "ي")
    if strip_punctuation:
        out = ARABIC_PUNCT_RE.sub(" ", out)
    if collapse_whitespace:
        out = WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_for_lexical_matching(text: str) -> str:
    """Full normalization preset for 5-gram Jaccard, MinHash/LSH, and lexical matching."""
    return normalize_arabic_orthography(
        text,
        strip_diacritics=True,
        strip_tatwil=True,
        normalize_alif=True,
        normalize_ta_marbuta=True,
        normalize_alif_maqsura=True,
        strip_punctuation=True,
        collapse_whitespace=True,
    )
