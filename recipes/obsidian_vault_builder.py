"""Wave 2 Recipe (Zone 2): Multi-source Obsidian Vault Builder with GPU semantic mapping (Qwen3-Embedding-4B)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import textwrap
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

try:
    from corpus_utils import find_local_hf_model_cache, normalize_nfc
except ImportError:
    from runner.corpus_utils import find_local_hf_model_cache, normalize_nfc
from obsidian_ingest import BookDocument, SectionRecord, _truncate_slug_on_word_boundary, ingest_sources, sanitize_obsidian_slug
from obsidian_render import load_existing_vault_for_update, render_vault, resolve_vault_root
from obsidian_semantics import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MIN_LINK_SIM,
    ThemeCluster,
    build_cross_book_links,
    cluster_sections_into_themes,
    compute_or_load_embeddings,
)
try:
    from drive_io import build_isolated_hf_env, hf_model_bundle_name
except ImportError:
    from runner.drive_io import build_isolated_hf_env, hf_model_bundle_name
try:
    from plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
except ImportError:
    from runner.plot_utils import ar, configure_arabic_matplotlib, log_plot_failure, save_figure_safely
from reporting import truncate_utf8_bytes
from uv_env import ensure_recipe_venv, run_worker_subprocess

RECIPE_META = {
    "name": "obsidian_vault_builder",
    "zone": "docs",
    "wave": 2,
    "default_gpu_profile": "l4",
}

MAX_SUMMARY_BYTES = 65_536


_EMBED_SUBPROCESS_SCRIPT = r"""
import gc, json, sys
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

model_name, texts_path, out_npy = sys.argv[1], sys.argv[2], sys.argv[3]
truncate_dim = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
texts = json.loads(open(texts_path, "r", encoding="utf-8").read())
device = "cuda" if torch.cuda.is_available() else "cpu"
st_kwargs = {
    "device": device,
    "truncate_dim": truncate_dim,
    "tokenizer_kwargs": {"padding_side": "left"},
}
if device == "cuda":
    st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
model = SentenceTransformer(model_name, **st_kwargs)
try:
    for bs in (32, 16, 8, 4, 1):
        try:
            vecs = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
            np.save(out_npy, np.asarray(vecs, dtype=np.float32))
            sys.exit(0)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1 and device == "cuda":
                torch.cuda.empty_cache()
                continue
            raise
    sys.exit(1)
finally:
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
"""


def _build_embed_fn(
    model_name: str,
    hf_cache_dir: Optional[Path] = None,
    hf_token: str = "",
) -> Optional[Callable[[List[str]], np.ndarray]]:
    """Provision isolated uv venv with pinned constraints and return a subprocess embedder callable."""
    constraints = Path("/tmp/colab_hub/recipes/constraints/obsidian_vault_builder.txt")
    if not constraints.exists():
        constraints = Path(__file__).resolve().parent / "constraints" / "obsidian_vault_builder.txt"
    py_bin = ensure_recipe_venv(
        "obsidian_vault_builder",
        packages=["transformers", "sentence-transformers", "scikit-learn", "numpy", "matplotlib", "arabic-reshaper", "python-bidi", "adjustText", "PyYAML"],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    def _embed_in_venv(texts: List[str]) -> np.ndarray:
        with tempfile.TemporaryDirectory(prefix="obsidian_emb_") as td:
            tdir = Path(td)
            worker = tdir / "embed_worker.py"
            texts_json = tdir / "texts.json"
            out_npy = tdir / "vecs.npy"
            worker.write_text(_EMBED_SUBPROCESS_SCRIPT, encoding="utf-8")
            texts_json.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
            env = build_isolated_hf_env(hf_cache_dir, hf_token=hf_token) if hf_cache_dir else None
            run_worker_subprocess(
                [str(py_bin), str(worker), model_name, str(texts_json), str(out_npy), str(DEFAULT_EMBEDDING_DIM)],
                env=env,
                label="obsidian_vault_builder embed",
                stderr_tail_lines=40,
            )
            return np.load(out_npy).astype(np.float32)

    return _embed_in_venv


def _assign_note_stems(books: List[BookDocument]) -> Dict[str, str]:
    """Assign unique, NFC-normalized, word-boundary-safe Obsidian note filenames bounded <= 200 UTF-8 bytes."""
    stems: Dict[str, str] = {}
    used: set[str] = set()
    for book in books:
        for sec in book.sections:
            title_slug = sanitize_obsidian_slug(sec.section_title, fallback=f"bagian_{sec.section_index}", max_len=80)
            base = normalize_nfc(f"{book.book_slug}_{sec.section_index:02d}_{title_slug}")
            if len(base.encode("utf-8")) > 190:
                short_hash = hashlib.sha256(base.encode("utf-8")).hexdigest()[:8]
                trimmed = _truncate_slug_on_word_boundary(base, 180)
                base = normalize_nfc(f"{trimmed}_{short_hash}" if trimmed else short_hash)
            cand = base
            n = 2
            while cand in used:
                cand = normalize_nfc(f"{base}_{n}")
                n += 1
            used.add(cand)
            stems[sec.section_uid] = cand
    return stems


def _write_fallback_png(path: Path) -> None:
    """Write a minimal valid 1x1 PNG if matplotlib is unavailable."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\x3b\x82\xf6"))
    iend = _chunk(b"IEND", b"")
    path.write_bytes(sig + ihdr + idat + iend)


def _wrap_ar_label(raw: str, width: int = 22, max_lines: int = 2) -> str:
    """Wrap a long label into up to `max_lines` lines and apply `ar()` per line."""
    text = normalize_nfc(str(raw or "")).strip()
    if not text:
        return ""
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [text]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip() + "…"
    return "\n".join(ar(ln) for ln in lines)


def _format_theme_bar_label(theme_id: int, label: str, width: int = 18, max_lines: int = 2) -> str:
    """Keep the LTR `T{i}: ` prefix separated from Arabic BiDi shaping so words never invert or flip."""
    prefix = f"T{theme_id}: "
    clean_lbl = normalize_nfc(str(label or "")).strip()
    if not clean_lbl:
        return prefix.strip()
    wrapped = textwrap.wrap(clean_lbl, width=width, break_long_words=False, break_on_hyphens=False) or [clean_lbl]
    if len(wrapped) > max_lines:
        wrapped = wrapped[:max_lines]
        wrapped[-1] = wrapped[-1].rstrip() + "…"
    shaped_lines = [ar(ln) for ln in wrapped]
    try:
        from plot_utils import _matplotlib_has_native_bidi
        native_bidi = _matplotlib_has_native_bidi()
    except Exception:
        native_bidi = False
    if native_bidi:
        shaped_lines[0] = f"\u200E{prefix}\u2067{shaped_lines[0]}\u2069"
    else:
        shaped_lines[0] = f"{prefix}{shaped_lines[0]}"
    return "\n".join(shaped_lines)


def _generate_preview_chart(
    out_path: Path,
    vault_name: str,
    books: List[BookDocument],
    themes: List[ThemeCluster],
    link_count: int,
    related_links: Optional[Dict[str, List[Any]]] = None,
    cache_dir: Optional[Path] = None,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        configure_arabic_matplotlib(cache_dir=cache_dir)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200, constrained_layout=True)
        fig.suptitle(
            ar(f"Obsidian Vault: {vault_name} ({len(books)} books, {link_count} links)"),
            fontsize=12,
            fontweight="bold",
        )

        shown_books = books[:10]
        book_labels = [_wrap_ar_label(b.book_title or b.book_slug, width=20) for b in shown_books]
        if len(shown_books) >= 2:
            slug_to_idx = {b.book_slug: i for i, b in enumerate(shown_books)}
            uid_to_slug = {s.section_uid: b.book_slug for b in shown_books for s in b.sections}
            mat = np.zeros((len(shown_books), len(shown_books)), dtype=np.float32)
            for src_uid, links in (related_links or {}).items():
                src_slug = uid_to_slug.get(src_uid)
                if src_slug not in slug_to_idx:
                    continue
                si = slug_to_idx[src_slug]
                for lk in links:
                    ti = slug_to_idx.get(lk.target_book_slug)
                    if ti is not None:
                        mat[si, ti] += 1.0
            im = ax1.imshow(mat, cmap="Blues", aspect="auto")
            ax1.set_xticks(range(len(shown_books)))
            ax1.set_yticks(range(len(shown_books)))
            ax1.set_xticklabels(book_labels, rotation=28, ha="right", fontsize=9)
            ax1.set_yticklabels(book_labels, fontsize=9)
            max_val = float(mat.max()) if mat.size else 0.0
            for i in range(len(shown_books)):
                for j in range(len(shown_books)):
                    val_int = int(mat[i, j])
                    txt_col = "#ffffff" if (max_val > 0 and mat[i, j] > 0.55 * max_val) else "#111111"
                    ax1.text(j, i, str(val_int), ha="center", va="center", fontsize=8.5, color=txt_col)
            ax1.set_title(ar("Cross-Book Link Matrix"), fontsize=11, fontweight="bold")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label=ar("Links"))
        else:
            book_counts = [len(b.sections) for b in shown_books]
            ax1.barh(book_labels[::-1], book_counts[::-1], color="#3b82f6")
            ax1.set_title(ar("Sections per Book"), fontsize=11, fontweight="bold")
            ax1.set_xlabel(ar("Sections"), fontsize=10)
            if hasattr(ax1, "tick_params"):
                ax1.tick_params(axis="both", labelsize=9.5)

        theme_labels = [
            _format_theme_bar_label(t.theme_id, t.label, width=18)
            for t in themes[:10]
        ]
        theme_counts = [len(t.member_uids) for t in themes[:10]]
        ax2.barh(theme_labels[::-1], theme_counts[::-1], color="#8b5cf6")
        ax2.set_title(ar("Sections per Theme"), fontsize=11, fontweight="bold")
        ax2.set_xlabel(ar("Sections"), fontsize=10)
        if hasattr(ax2, "tick_params"):
            ax2.tick_params(axis="both", labelsize=9.5)

        saved = save_figure_safely(
            fig,
            out_path.parent,
            filename=out_path.name,
            dpi=200,
            pad_inches=0.25,
            stage="obsidian_vault_builder._generate_preview_chart",
        )
        if saved is None:
            _write_fallback_png(out_path)
    except Exception as exc:
        log_plot_failure("obsidian_vault_builder._generate_preview_chart", exc)
        _write_fallback_png(out_path)


def run(ctx: Any) -> None:
    """Build or update a map-driven Obsidian Vault from multi-source Drive corpora."""
    vault_name_raw = ctx.params.get("vault_name")
    mode = str(ctx.params.get("mode", "new") or "new").strip().lower()
    existing_vault_ref = ctx.params.get("existing_vault_drive_id")
    additional_inputs = ctx.params.get("additional_drive_inputs") or []
    split_strategy = str(ctx.params.get("split_strategy", "auto") or "auto").strip().lower()
    max_section_chars = int(ctx.params.get("max_section_chars", 8000) or 8000)
    num_themes = ctx.params.get("num_themes", "auto")
    top_k_links = int(ctx.params.get("top_k_links", 5) or 5)
    raw_min_link = ctx.params.get("min_link_sim")
    if raw_min_link is None:
        raw_min_link = ctx.params.get("min_similarity")
    min_similarity = float(raw_min_link if raw_min_link is not None else DEFAULT_MIN_LINK_SIM)
    embedding_model = str(ctx.params.get("embedding_model", DEFAULT_EMBEDDING_MODEL) or DEFAULT_EMBEDDING_MODEL).strip()
    export_zip = bool(ctx.params.get("export_zip", True))
    rtl = bool(ctx.params.get("rtl", True))

    if mode not in ("new", "update"):
        raise ValueError(f"Mode tidak valid: '{mode}'. Gunakan 'new' atau 'update'.")

    hf_token = str(ctx.tokens.get("hf_token") or "") if getattr(ctx, "tokens", None) else ""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    hf_cache_dir = ctx.cache_dir / "hf"
    hf_synced = False
    if getattr(ctx, "cache_hf_to_drive", False) and ctx.drive_io:
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        for k, v in build_isolated_hf_env(hf_cache_dir, hf_token=hf_token).items():
            os.environ[k] = v
        os.environ.pop("TRANSFORMERS_CACHE", None)
        local_cached = find_local_hf_model_cache(embedding_model, [hf_cache_dir, ctx.cache_dir])
        if local_cached is None:
            if hasattr(ctx.drive_io, "sync_hf_model_cache"):
                hf_synced = bool(ctx.drive_io.sync_hf_model_cache(embedding_model, hf_cache_dir))
            else:
                hf_synced = bool(ctx.drive_io.sync_cache_bundle(hf_model_bundle_name(embedding_model), hf_cache_dir))
        else:
            hf_synced = True

    work_tmp = Path(tempfile.mkdtemp(prefix="colab_hub_obsidian_"))
    try:
        existing_vault_dir: Optional[Path] = None
        existing_books: List[BookDocument] = []
        existing_npz: Optional[Path] = None

        if mode == "update":
            if not existing_vault_ref or not str(existing_vault_ref).strip():
                raise ValueError("Mode 'update' memerlukan parameter existing_vault_drive_id.")
            ctx.report_progress(10, "Mengunduh vault Obsidian lama dari Drive (read-only)...")
            raw_existing_dir = work_tmp / "existing_vault_raw"
            ctx.drive_io.download_folder_recursive(str(existing_vault_ref).strip(), raw_existing_dir)
            existing_vault_dir = resolve_vault_root(raw_existing_dir, max_depth=2)
            existing_books, existing_npz, _ = load_existing_vault_for_update(existing_vault_dir)

        inferred_name = ""
        if existing_vault_dir is not None:
            manifest_f = existing_vault_dir / ".colab_hub" / "manifest.json"
            if manifest_f.exists():
                try:
                    inferred_name = str(json.loads(manifest_f.read_text(encoding="utf-8")).get("vault_name", ""))
                except Exception:
                    inferred_name = ""
        vault_name = str(vault_name_raw or inferred_name or "ColabHub_Vault").strip()
        safe_vault_name = sanitize_obsidian_slug(vault_name, fallback="ColabHub_Vault")

        # Collect primary input_dir + any additional_drive_inputs
        source_dirs: List[Path] = [ctx.input_dir]
        if isinstance(additional_inputs, list) and additional_inputs:
            ctx.report_progress(20, f"Mengunduh {len(additional_inputs)} sumber tambahan dari Drive...")
            for idx, ref in enumerate(additional_inputs):
                extra_dir = work_tmp / f"extra_src_{idx:02d}"
                ctx.drive_io.resolve_and_download_input(str(ref).strip(), extra_dir)
                source_dirs.append(extra_dir)

        ctx.report_progress(35, "Membaca & memecah kitab/dokumen menjadi bagian terstruktur...")
        new_books = ingest_sources(
            source_dirs=source_dirs,
            split_strategy=split_strategy,
            max_section_chars=max_section_chars,
        )

        # Merge existing Colab-Hub books with newly ingested books (new overrides same slug)
        merged_by_slug: Dict[str, BookDocument] = {b.book_slug: b for b in existing_books}
        for b in new_books:
            merged_by_slug[b.book_slug] = b
        books = list(merged_by_slug.values())

        if not books:
            raise RuntimeError(
                "Tidak ada buku atau dokumen yang berhasil dibaca. "
                "Periksa drive_input / additional_drive_inputs (format didukung: JSONL, Markdown, OpenITI, TXT)."
            )

        all_sections: List[SectionRecord] = [sec for b in books for sec in b.sections]
        note_stems = _assign_note_stems(books)

        ctx.report_progress(
            55,
            f"Menghitung peta makna GPU ({embedding_model}) untuk {len(all_sections)} bagian dari {len(books)} buku...",
        )
        vault_out_dir = ctx.output_dir / safe_vault_name
        cache_npz_out = vault_out_dir / ".colab_hub" / "embeddings.npz"
        if existing_npz is not None and existing_npz.exists():
            cache_npz_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(existing_npz, cache_npz_out)

        embed_fn = _build_embed_fn(embedding_model, hf_cache_dir=hf_cache_dir, hf_token=hf_token)
        embeddings = compute_or_load_embeddings(
            sections=all_sections,
            model_name=embedding_model,
            cache_npz_path=cache_npz_out,
            embed_fn=embed_fn,
            expected_dim=DEFAULT_EMBEDDING_DIM,
        )
        if getattr(ctx, "cache_hf_to_drive", False) and ctx.drive_io and not hf_synced and hf_cache_dir.exists():
            if hasattr(ctx.drive_io, "upload_hf_model_cache_atomic"):
                ctx.drive_io.upload_hf_model_cache_atomic(embedding_model, hf_cache_dir)

        ctx.report_progress(75, "Membangun tautan lintas-buku dan pengelompokan peta tema...")
        related_links = build_cross_book_links(
            sections=all_sections,
            embeddings=embeddings,
            note_stems=note_stems,
            top_k=top_k_links,
            min_similarity=min_similarity,
        )
        themes = cluster_sections_into_themes(
            sections=all_sections,
            embeddings=embeddings,
            num_themes=num_themes,
        )

        ctx.report_progress(85, "Menulis Vault Obsidian, Canvas, dan konfigurasi RTL...")
        zip_out_path = (ctx.output_dir / f"{safe_vault_name}.zip") if export_zip else None
        stats = render_vault(
            vault_dir=vault_out_dir,
            vault_name=vault_name,
            books=books,
            themes=themes,
            related_links=related_links,
            note_stems=note_stems,
            rtl=rtl,
            existing_vault_dir=existing_vault_dir,
            export_zip_path=zip_out_path,
        )

        _generate_preview_chart(
            out_path=ctx.output_dir / "preview_chart.png",
            vault_name=vault_name,
            books=books,
            themes=themes,
            link_count=stats["link_count"],
            related_links=related_links,
            cache_dir=getattr(ctx, "cache_dir", None),
        )

        summary_lines = [
            f"# Obsidian Vault Summary — {vault_name}",
            "",
            f"- **Mode:** `{mode}` (snapshot folder baru di Drive)",
            f"- **Total Buku:** `{stats['book_count']}`",
            f"- **Total Bagian:** `{stats['section_count']}`",
            f"- **Total Peta Tema:** `{stats['theme_count']}`",
            f"- **Total Tautan Lintas-Buku:** `{stats['link_count']}`",
            f"- **Peta Utama:** `{safe_vault_name}/{stats['home_map_name']}`",
            f"- **Peta Visual Canvas:** `{safe_vault_name}/{stats['canvas_name']}`",
            f"- **Arsip ZIP:** `{safe_vault_name}.zip`" if export_zip else "- **Arsip ZIP:** dinonaktifkan",
            "",
            "## Daftar Buku di Vault",
        ]
        for b in books[:30]:
            summary_lines.append(f"- **{b.book_title}** (`{b.book_slug}` · {len(b.sections)} bagian · {b.source_type})")
        summary_lines.append("")
        summary_lines.append("## Peta Tema Utama")
        for t in themes[:20]:
            summary_lines.append(f"- **{t.label}** (`{t.slug}.md` · {len(t.member_uids)} bagian)")

        summary_text = truncate_utf8_bytes("\n".join(summary_lines) + "\n", MAX_SUMMARY_BYTES)
        (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_text(summary_text, encoding="utf-8")

        ctx.save_checkpoint(
            {
                "vault_name": vault_name,
                "mode": mode,
                "book_count": stats["book_count"],
                "section_count": stats["section_count"],
                "theme_count": stats["theme_count"],
                "link_count": stats["link_count"],
            }
        )
        ctx.report_progress(
            95,
            f"Vault '{vault_name}' selesai ({stats['book_count']} buku, {stats['theme_count']} tema, {stats['link_count']} tautan).",
        )
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)
