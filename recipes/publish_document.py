"""Wave 2 Recipe (Zone 2): Publication-grade Arabic RTL PDF/EPUB typesetting via Typst, XeLaTeX, and Pandoc."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reporting import write_summary_markdown

RECIPE_META = {
    "name": "publish_document",
    "zone": "docs",
    "wave": 2,
    "default_gpu_profile": "cpu",
}

DOC_EXTS = (".md", ".markdown", ".tex", ".typ", ".docx", ".txt")
MD_EXTS = (".md", ".markdown")
TYPST_VERSION = "v0.13.1"
TYPST_LINUX_URL = (
    f"https://github.com/typst/typst/releases/download/{TYPST_VERSION}/typst-x86_64-unknown-linux-musl.tar.xz"
)
EXCLUDED_DOC_FILENAMES = frozenset(
    {
        "summary_for_gemini.md",
        "readme.md",
        "error_log.txt",
        "changelog.md",
        "license.md",
    }
)
_YAML_FRONTMATTER_RE = re.compile(r"\A\s*---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_LATIN_OR_URL_RUN_RE = re.compile(
    r"(https?://[^\s\])<>`]+|www\.[^\s\])<>`]+|"
    r"[A-Za-z][A-Za-z0-9_./:@?&=%+-]*(?:\s+[A-Za-z0-9][A-Za-z0-9_./:@?&=%+-]*)*)"
)
_HTML_OPEN_TAG_RE = re.compile(r"<html\b([^>]*)>", re.IGNORECASE)
_OPF_SPINE_TAG_RE = re.compile(r"<spine\b([^>]*)>", re.IGNORECASE)
_HTML_BIDI_ENTITY_RE = re.compile(r"&(?:rlm|lrm|#8207|#x200f|#8206|#x200e);", re.IGNORECASE)
_HTML_NBSP_ENTITY_RE = re.compile(r"&(?:nbsp|#160|#xa0);", re.IGNORECASE)
_HTML_ZERO_WIDTH_ENTITY_RE = re.compile(r"&(?:zwj|zwnj|#8205|#x200d|#8204|#x200c);", re.IGNORECASE)


def _clean_html_entities_for_typst(text: str) -> str:
    """Strip BiDi/zero-width HTML entities (&rlm;, &lrm;, &zwj;, &zwnj;) and unescape others before LTR wrapping."""
    if not text or "&" not in text:
        return text
    s = _HTML_BIDI_ENTITY_RE.sub("", text)
    s = _HTML_NBSP_ENTITY_RE.sub(" ", s)
    s = _HTML_ZERO_WIDTH_ENTITY_RE.sub("", s)
    return html.unescape(s)


def escape_typst(text: str) -> str:
    """Escape Typst markup & comment meta-characters cleanly while preserving Arabic Unicode."""
    out = text.replace("\\", r"\\")
    out = out.replace("//", r"\/\/")
    for ch in ("#", "$", "@", "<", ">", "*", "_", "`", "[", "]"):
        out = out.replace(ch, f"\\{ch}")
    return out


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters for safe XeLaTeX / Pandoc metadata variables."""
    repl = {
        "\\": r"\textbackslash{}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def _wrap_ltr_runs_typst(text: str, *, rtl: bool = True) -> str:
    """Escape text for Typst and isolate Latin/URL runs with `#text(dir: ltr)[...]` in RTL mode."""
    cleaned = _clean_html_entities_for_typst(text)
    if not rtl or not cleaned:
        return escape_typst(cleaned)
    out: List[str] = []
    pos = 0
    for m in _LATIN_OR_URL_RUN_RE.finditer(cleaned):
        if m.start() > pos:
            out.append(escape_typst(cleaned[pos : m.start()]))
        span = m.group(0)
        out.append(f"#text(dir: ltr)[{escape_typst(span)}]")
        pos = m.end()
    if pos < len(cleaned):
        out.append(escape_typst(cleaned[pos:]))
    return "".join(out)


def _convert_inline_md_to_typst(line: str, *, rtl: bool = True) -> str:
    # Preserve inline code spans (styled LTR via `#show raw: set text(dir: ltr)`) while escaping surrounding markup
    parts = re.split(r"(`[^`]+`)", line)
    rendered: List[str] = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            rendered.append(part)
        else:
            # Handle **bold** temporarily via placeholders
            bold_chunks = re.split(r"(\*\*[^*]+\*\*)", part)
            for b in bold_chunks:
                if b.startswith("**") and b.endswith("**") and len(b) > 4:
                    rendered.append(f"*{_wrap_ltr_runs_typst(b[2:-2], rtl=rtl)}*")
                else:
                    rendered.append(_wrap_ltr_runs_typst(b, rtl=rtl))
    return "".join(rendered)


def markdown_to_typst(
    md_text: str,
    title: str,
    author: str = "",
    font: str = "Amiri",
    rtl: bool = True,
    paper_size: str = "a4",
) -> str:
    """Convert Markdown text into a clean publication-grade Typst document."""
    safe_paper = paper_size if paper_size in ("a4", "letter", "b5") else "a4"
    safe_font = font.replace('"', "").strip() or "Amiri"
    dir_cfg = 'dir: rtl, lang: "ar"' if rtl else 'dir: ltr, lang: "en"'

    header: List[str] = [
        f'#set page(paper: "{safe_paper}", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")',
        f'#set text(font: "{safe_font}", {dir_cfg}, size: 12pt)',
    ]
    if rtl:
        header.append("#show raw: set text(dir: ltr)")
    header.extend(
        [
            "#set par(justify: true, leading: 0.78em)",
            "#set heading(numbering: none)",
            "",
        ]
    )

    if title:
        header.append(f'#align(center)[#text(size: 20pt, weight: "bold")[{_wrap_ltr_runs_typst(title, rtl=rtl)}]]')
    if author:
        header.append(f"#align(center)[#text(size: 12pt)[{_wrap_ltr_runs_typst(author, rtl=rtl)}]]")
    if title or author:
        header.append("#v(1.2em)")
        header.append("#line(length: 100%, stroke: 0.5pt + luma(160))")
        header.append("#v(0.8em)")

    body_lines: List[str] = []
    in_code = False
    for raw in md_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            body_lines.append("```" if not in_code else stripped)
            continue
        if in_code:
            body_lines.append(raw)
            continue
        if not stripped:
            body_lines.append("")
            continue
        m_h = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m_h:
            level = "=" * len(m_h.group(1))
            body_lines.append(f"{level} {_wrap_ltr_runs_typst(m_h.group(2).strip(), rtl=rtl)}")
            continue
        if stripped.startswith("> "):
            body_lines.append(f'#quote(block: true)[{_convert_inline_md_to_typst(stripped[2:].strip(), rtl=rtl)}]')
            continue
        if stripped.startswith("- ") or stripped.startswith("* "):
            body_lines.append(f"- {_convert_inline_md_to_typst(stripped[2:].strip(), rtl=rtl)}")
            continue
        body_lines.append(_convert_inline_md_to_typst(raw, rtl=rtl))

    return "\n".join(header + body_lines) + "\n"


def ensure_typst_binary(cache_dir: Path, drive_io: Any = None, cache_to_drive: bool = True) -> Path:
    existing = shutil.which("typst")
    if existing:
        return Path(existing)

    bin_dir = cache_dir / "typst_bin"
    local_bin = bin_dir / "typst"
    if local_bin.exists():
        return local_bin

    if drive_io and cache_to_drive:
        if drive_io.sync_cache_bundle("typst_bin", bin_dir) and local_bin.exists():
            os.chmod(local_bin, 0o755)
            return local_bin

    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "typst.tar.xz"
        urllib.request.urlretrieve(TYPST_LINUX_URL, tar_path)
        with tarfile.open(tar_path, "r:xz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("/typst") or member.name == "typst":
                    f = tf.extractfile(member)
                    if f:
                        local_bin.write_bytes(f.read())
                        os.chmod(local_bin, 0o755)
                        break

    if not local_bin.exists():
        raise RuntimeError("Gagal mengunduh binary Typst.")
    if drive_io and cache_to_drive:
        try:
            drive_io.upload_cache_bundle_atomic("typst_bin", bin_dir)
        except Exception:
            pass
    return local_bin


def ensure_arabic_fonts(cache_dir: Path, input_dir: Path, drive_io: Any = None, cache_to_drive: bool = True) -> List[Path]:
    font_dirs: List[Path] = []
    if any(input_dir.rglob("*.ttf")) or any(input_dir.rglob("*.otf")):
        font_dirs.append(input_dir)

    cached_fonts = cache_dir / "fonts"
    if drive_io and cache_to_drive and not any(cached_fonts.glob("*.ttf")):
        drive_io.sync_cache_bundle("fonts_arabic", cached_fonts)

    sys_fonts = Path("/usr/share/fonts")
    if not any(cached_fonts.glob("*.ttf")) and shutil.which("apt-get"):
        try:
            subprocess.run(
                ["apt-get", "update", "-qq"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "apt-get",
                    "install",
                    "-y",
                    "-qq",
                    "fonts-hosny-amiri",
                    "fonts-sil-scheherazade",
                    "fontconfig",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(["fc-cache", "-f"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Populate local font cache and sync to Drive for fast warm starts
            cached_fonts.mkdir(parents=True, exist_ok=True)
            copied = False
            for ttf in sys_fonts.rglob("*.ttf"):
                lname = ttf.name.lower()
                if "amiri" in lname or "scheherazade" in lname:
                    shutil.copy2(ttf, cached_fonts / ttf.name)
                    copied = True
            if copied and drive_io and cache_to_drive:
                try:
                    drive_io.upload_cache_bundle_atomic("fonts_arabic", cached_fonts)
                except Exception:
                    pass
        except Exception:
            pass

    if cached_fonts.exists():
        font_dirs.append(cached_fonts)
    if sys_fonts.exists():
        font_dirs.append(sys_fonts)
    return font_dirs


def ensure_pandoc_binary() -> str:
    existing = shutil.which("pandoc")
    if existing:
        return existing
    if shutil.which("apt-get"):
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "pandoc"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return shutil.which("pandoc") or "pandoc"


def ensure_xelatex_toolchain() -> str:
    existing = shutil.which("xelatex")
    if existing:
        return existing
    if shutil.which("apt-get"):
        subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            [
                "apt-get",
                "install",
                "-y",
                "-qq",
                "texlive-xetex",
                "texlive-lang-arabic",
                "texlive-fonts-recommended",
                "pandoc",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return shutil.which("xelatex") or "xelatex"


def _natural_sort_key(path: Path, base_dir: Optional[Path] = None) -> List[Any]:
    """Natural sort key so book_2.md precedes book_10.md and chapter order is preserved."""
    try:
        rel = path.relative_to(base_dir).as_posix() if base_dir is not None else path.name
    except ValueError:
        rel = path.name
    parts = re.split(r"(\d+)", rel.lower())
    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in parts if tok]


def _is_excluded_doc_file(path: Path, input_dir: Path) -> bool:
    """Exclude system/metadata/checkpoint files from automatic content document discovery."""
    name = path.name
    low = name.lower()
    if name.startswith(".") or name.startswith("_"):
        return True
    if low in EXCLUDED_DOC_FILENAMES:
        return True
    if low.startswith("manifest") and path.suffix.lower() in MD_EXTS:
        return True
    if low.startswith("_checkpoint"):
        return True
    try:
        rel_parts = path.relative_to(input_dir).parts
        if any(part.startswith(".") or part.startswith("_") for part in rel_parts):
            return True
    except ValueError:
        pass
    return False


def _strip_yaml_frontmatter(text: str) -> Tuple[Dict[str, str], str]:
    m = _YAML_FRONTMATTER_RE.match(text or "")
    if not m:
        return {}, text or ""
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k_clean = k.strip().lower()
        v_clean = v.strip().strip('"').strip("'")
        if k_clean and v_clean:
            meta[k_clean] = v_clean
    return meta, (text or "")[m.end() :]


def _discover_source_docs(input_dir: Path, explicit_source: Optional[str] = None) -> List[Path]:
    """Discover content documents in natural order, excluding system metadata unless explicitly selected."""
    if explicit_source and str(explicit_source).strip():
        target_raw = str(explicit_source).strip().replace("\\", "/")
        direct = input_dir / target_raw
        if direct.is_file():
            return [direct]
        all_files = sorted(
            (p for p in input_dir.rglob("*") if p.is_file()),
            key=lambda p: _natural_sort_key(p, input_dir),
        )
        for p in all_files:
            rel = p.relative_to(input_dir).as_posix()
            if target_raw in (rel, p.name, p.stem):
                return [p]
        raise FileNotFoundError(
            f"File dokumen eksplisit '{explicit_source}' tidak ditemukan pada drive_input."
        )

    candidates = sorted(
        (
            p
            for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in DOC_EXTS and not _is_excluded_doc_file(p, input_dir)
        ),
        key=lambda p: _natural_sort_key(p, input_dir),
    )
    if not candidates:
        raise FileNotFoundError(
            "Tidak ada file dokumen (.md/.tex/.typ/.docx/.txt) ditemukan pada drive_input."
        )

    md_candidates = [p for p in candidates if p.suffix.lower() in MD_EXTS]
    if len(md_candidates) > 1 and candidates[0].suffix.lower() in MD_EXTS:
        return md_candidates
    return [candidates[0]]


def _discover_source_doc(input_dir: Path) -> Path:
    return _discover_source_docs(input_dir)[0]


def _merge_markdown_sources(docs: List[Path]) -> Tuple[str, Dict[str, str]]:
    """Combine multiple Markdown content files in natural order, stripping embedded YAML frontmatter."""
    merged_parts: List[str] = []
    first_meta: Dict[str, str] = {}
    for idx, doc_path in enumerate(docs):
        raw = doc_path.read_text(encoding="utf-8", errors="replace")
        meta, body = _strip_yaml_frontmatter(raw)
        if idx == 0:
            first_meta = meta
        cleaned = body.strip()
        if cleaned:
            merged_parts.append(cleaned)
    return ("\n\n".join(merged_parts) + ("\n" if merged_parts else "")), first_meta


def _patch_xhtml_rtl(xhtml_text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        attrs = m.group(1) or ""
        attrs = re.sub(r'\s+\b(?:dir|lang|xml:lang)\s*=\s*"[^"]*"', "", attrs, flags=re.IGNORECASE)
        attrs = re.sub(r"\s+\b(?:dir|lang|xml:lang)\s*=\s*'[^']*'", "", attrs, flags=re.IGNORECASE)
        return f'<html{attrs} dir="rtl" xml:lang="ar" lang="ar">'

    return _HTML_OPEN_TAG_RE.sub(_repl, xhtml_text, count=1)


def _patch_opf_rtl(opf_text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        attrs = m.group(1) or ""
        attrs = re.sub(
            r'\s+\bpage-progression-direction\s*=\s*"[^"]*"',
            "",
            attrs,
            flags=re.IGNORECASE,
        )
        attrs = re.sub(
            r"\s+\bpage-progression-direction\s*=\s*'[^']*'",
            "",
            attrs,
            flags=re.IGNORECASE,
        )
        return f'<spine{attrs} page-progression-direction="rtl">'

    return _OPF_SPINE_TAG_RE.sub(_repl, opf_text, count=1)


def enforce_epub_rtl(epub_path: Path) -> bool:
    """Enforce RTL attributes in EPUB XHTML (`dir="rtl" xml:lang="ar" lang="ar"`) and OPF `<spine>`."""
    if not epub_path.is_file() or not zipfile.is_zipfile(epub_path):
        return False

    entries: List[Tuple[str, bytes]] = []
    with zipfile.ZipFile(epub_path, "r") as zin:
        for info in zin.infolist():
            data = zin.read(info.filename)
            low = info.filename.lower()
            if low.endswith((".xhtml", ".html", ".htm")):
                text = data.decode("utf-8", errors="replace")
                data = _patch_xhtml_rtl(text).encode("utf-8")
            elif low.endswith(".opf"):
                text = data.decode("utf-8", errors="replace")
                data = _patch_opf_rtl(text).encode("utf-8")
            entries.append((info.filename, data))

    tmp_path = epub_path.with_suffix(".rtl_tmp.epub")
    try:
        with zipfile.ZipFile(tmp_path, "w") as zout:
            # EPUB OCF spec: mimetype must be the first uncompressed entry when present
            for fname, data in entries:
                if fname == "mimetype":
                    zout.writestr("mimetype", data, compress_type=zipfile.ZIP_STORED)
            for fname, data in entries:
                if fname == "mimetype":
                    continue
                zout.writestr(fname, data, compress_type=zipfile.ZIP_DEFLATED)
        tmp_path.replace(epub_path)
        return True
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def _infer_title(src: Path, raw_text: str) -> str:
    for line in raw_text.splitlines()[:15]:
        m = re.match(r"^#\s+(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    return src.stem.replace("_", " ").replace("-", " ")


def run(ctx: Any) -> None:
    source_docs = _discover_source_docs(ctx.input_dir)
    src = source_docs[0]
    engine = str(ctx.params.get("engine") or "typst").lower().strip()
    if engine not in ("typst", "xelatex", "pandoc"):
        raise ValueError(f"Engine tidak didukung: '{engine}'. Gunakan 'typst', 'xelatex', atau 'pandoc'.")

    font = str(ctx.params.get("font") or "Amiri")
    rtl = bool(ctx.params.get("rtl", True))
    paper_size = str(ctx.params.get("paper_size") or "a4").lower()
    export_epub = bool(ctx.params.get("export_epub", False))

    frontmatter_meta: Dict[str, str] = {}
    if len(source_docs) > 1 and all(p.suffix.lower() in MD_EXTS for p in source_docs):
        raw_text, frontmatter_meta = _merge_markdown_sources(source_docs)
    elif src.suffix.lower() in MD_EXTS:
        raw_full = src.read_text(encoding="utf-8", errors="replace")
        frontmatter_meta, raw_text = _strip_yaml_frontmatter(raw_full)
    elif src.suffix.lower() != ".docx":
        raw_text = src.read_text(encoding="utf-8", errors="replace")
    else:
        raw_text = ""

    author = str(ctx.params.get("author") or frontmatter_meta.get("author") or "")
    inferred_fm_title = frontmatter_meta.get("book_title") or frontmatter_meta.get("title") or ""
    title = str(ctx.params.get("title") or inferred_fm_title or _infer_title(src, raw_text))
    source_label = (
        src.name
        if len(source_docs) == 1
        else f"{source_docs[0].name} + {len(source_docs) - 1} more ({len(source_docs)} files)"
    )

    ctx.report_progress(15, f"Menyiapkan font Arab ({font}) dan engine '{engine}'...")
    font_dirs = ensure_arabic_fonts(ctx.cache_dir, ctx.input_dir, ctx.drive_io, ctx.cache_hf_to_drive)
    out_pdf = ctx.output_dir / "report.pdf"
    notes: List[str] = []

    safe_tex_title = escape_latex(title)
    safe_tex_author = escape_latex(author)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        effective_src = src
        if len(source_docs) > 1 and all(p.suffix.lower() in MD_EXTS for p in source_docs):
            combined_md = tmp_dir / "combined_source.md"
            combined_md.write_text(raw_text, encoding="utf-8")
            effective_src = combined_md

        if engine == "typst":
            typst_bin = ensure_typst_binary(ctx.cache_dir, ctx.drive_io, ctx.cache_hf_to_drive)
            typ_path = ctx.output_dir / "document.typ"
            if effective_src.suffix.lower() == ".typ":
                typ_path.write_text(raw_text, encoding="utf-8")
            else:
                md_source = raw_text
                if effective_src.suffix.lower() == ".docx":
                    pandoc_bin = ensure_pandoc_binary()
                    md_tmp = tmp_dir / "_converted.md"
                    subprocess.run([pandoc_bin, str(effective_src), "-t", "markdown", "-o", str(md_tmp)], check=True)
                    md_source = md_tmp.read_text(encoding="utf-8", errors="replace")
                typ_content = markdown_to_typst(md_source, title=title, author=author, font=font, rtl=rtl, paper_size=paper_size)
                typ_path.write_text(typ_content, encoding="utf-8")

            ctx.report_progress(55, "Mengompilasi PDF Arabic RTL dengan Typst...")
            cmd = [str(typst_bin), "compile"]
            for fd in font_dirs:
                cmd.extend(["--font-path", str(fd)])
            cmd.extend([str(typ_path), str(out_pdf)])
            subprocess.run(cmd, check=True)

        elif engine == "xelatex":
            xelatex_bin = ensure_xelatex_toolchain()
            if effective_src.suffix.lower() == ".tex":
                tex_path = ctx.output_dir / "document.tex"
                tex_path.write_text(raw_text, encoding="utf-8")
                ctx.report_progress(55, "Mengompilasi dokumen LaTeX (2 pass XeLaTeX)...")
                for _ in range(2):
                    subprocess.run(
                        [
                            xelatex_bin,
                            "-interaction=nonstopmode",
                            f"-output-directory={ctx.output_dir}",
                            str(tex_path),
                        ],
                        check=True,
                    )
                compiled = ctx.output_dir / "document.pdf"
                if compiled.exists() and not out_pdf.exists():
                    compiled.replace(out_pdf)
            else:
                pandoc_bin = ensure_pandoc_binary()
                ctx.report_progress(55, "Mengonversi dokumen ke PDF via Pandoc + XeLaTeX...")
                cmd = [
                    pandoc_bin,
                    str(effective_src),
                    "--pdf-engine=xelatex",
                    "-V",
                    f"mainfont={font}",
                    "-V",
                    f"papersize={paper_size}",
                    "-V",
                    f"title={safe_tex_title}",
                ]
                if rtl:
                    cmd.extend(["-V", "dir=rtl", "-V", "lang=ar"])
                if author:
                    cmd.extend(["-V", f"author={safe_tex_author}"])
                cmd.extend(["-o", str(out_pdf)])
                subprocess.run(cmd, check=True)

        else:  # pandoc (compatible with Ubuntu 22.04 Pandoc 2.9.x by compiling PDF via XeLaTeX if present, else Pandoc->Markdown->Typst)
            pandoc_bin = ensure_pandoc_binary()
            if shutil.which("xelatex"):
                ctx.report_progress(55, "Mengonversi dokumen via Pandoc (--pdf-engine=xelatex)...")
                cmd = [
                    pandoc_bin,
                    str(effective_src),
                    "--pdf-engine=xelatex",
                    "-V",
                    f"mainfont={font}",
                    "-V",
                    f"title={safe_tex_title}",
                    "-o",
                    str(out_pdf),
                ]
                if rtl:
                    cmd.extend(["-V", "dir=rtl", "-V", "lang=ar"])
                if author:
                    cmd.extend(["-V", f"author={safe_tex_author}"])
                subprocess.run(cmd, check=True)
            else:
                ctx.report_progress(55, "Mengonversi dokumen via Pandoc -> Markdown -> Typst...")
                md_tmp = tmp_dir / "pandoc_out.md"
                if effective_src.suffix.lower() in (".md", ".markdown", ".txt"):
                    md_source = raw_text
                else:
                    subprocess.run([pandoc_bin, str(effective_src), "-t", "markdown", "-o", str(md_tmp)], check=True)
                    md_source = md_tmp.read_text(encoding="utf-8", errors="replace")
                typ_path = ctx.output_dir / "document.typ"
                typ_path.write_text(
                    markdown_to_typst(md_source, title=title, author=author, font=font, rtl=rtl, paper_size=paper_size),
                    encoding="utf-8",
                )
                typst_bin = ensure_typst_binary(ctx.cache_dir, ctx.drive_io, ctx.cache_hf_to_drive)
                cmd = [str(typst_bin), "compile"]
                for fd in font_dirs:
                    cmd.extend(["--font-path", str(fd)])
                cmd.extend([str(typ_path), str(out_pdf)])
                subprocess.run(cmd, check=True)

        if export_epub:
            ctx.report_progress(80, "Menghasilkan publikasi EPUB via Pandoc...")
            pandoc_bin = ensure_pandoc_binary()
            epub_out = ctx.output_dir / "book.epub"
            epub_src = effective_src
            extra_fmt: List[str] = []
            if effective_src.suffix.lower() in (".txt", ".typ"):
                # Pandoc 2.9 does not support .typ/.txt directly; feed as markdown
                epub_md = tmp_dir / "epub_source.md"
                epub_md.write_text(raw_text, encoding="utf-8")
                epub_src = epub_md
                extra_fmt = ["-f", "markdown"]
            cmd = [pandoc_bin, *extra_fmt, str(epub_src), "-o", str(epub_out), "--metadata", f"title={title}"]
            if author:
                cmd.extend(["--metadata", f"author={author}"])
            if rtl:
                cmd.extend(
                    [
                        "-V",
                        "dir=rtl",
                        "-V",
                        "lang=ar",
                        "--metadata",
                        "lang=ar",
                        "--metadata",
                        "dir=rtl",
                        "--metadata",
                        "page-progression-direction=rtl",
                    ]
                )
            subprocess.run(cmd, check=True)
            if rtl:
                enforce_epub_rtl(epub_out)

    pdf_size = out_pdf.stat().st_size if out_pdf.exists() else 0
    write_summary_markdown(
        ctx.output_dir,
        title=f"Document Publishing Summary — {title}",
        metadata={
            "source_file": source_label,
            "source_files": [p.name for p in source_docs],
            "engine": engine,
            "font": font,
            "rtl": rtl,
            "paper_size": paper_size,
            "export_epub": export_epub,
            "report_pdf_bytes": pdf_size,
        },
        highlights=[
            f"Successfully typeset `{source_label}` using `{engine}` ({font}, {'RTL' if rtl else 'LTR'}).",
            f"Generated `report.pdf` ({pdf_size:,} bytes)." + (" Also exported `book.epub`." if export_epub else ""),
        ],
        notes=notes or None,
    )
    ctx.report_progress(92, "Typesetting dokumen selesai.")
