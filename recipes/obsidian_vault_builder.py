"""Wave 2 Recipe (Zone 2): Multi-source Obsidian Vault Builder with GPU semantic mapping (bge-m3)."""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from obsidian_ingest import BookDocument, SectionRecord, ingest_sources, sanitize_obsidian_slug
from obsidian_render import load_existing_vault_for_update, render_vault
from obsidian_semantics import (
    ThemeCluster,
    build_cross_book_links,
    cluster_sections_into_themes,
    compute_or_load_embeddings,
)

RECIPE_META = {
    "name": "obsidian_vault_builder",
    "zone": "docs",
    "wave": 2,
    "default_gpu_profile": "t4",
}

MAX_SUMMARY_BYTES = 65_536


def _build_embed_fn(model_name: str) -> Optional[Callable[[List[str]], np.ndarray]]:
    """Return None to use obsidian_semantics default SentenceTransformer loader (patchable in tests)."""
    _ = model_name
    return None


def _assign_note_stems(books: List[BookDocument]) -> Dict[str, str]:
    """Assign unique, Obsidian-safe note filenames (stems) for every section across all books."""
    stems: Dict[str, str] = {}
    used: set[str] = set()
    for book in books:
        for sec in book.sections:
            title_slug = sanitize_obsidian_slug(sec.section_title, fallback=f"bagian_{sec.section_index}", max_len=45)
            base = f"{book.book_slug}_{sec.section_index:02d}_{title_slug}"
            cand = base
            n = 2
            while cand in used:
                cand = f"{base}_{n}"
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


def _generate_preview_chart(
    out_path: Path,
    vault_name: str,
    books: List[BookDocument],
    themes: List[ThemeCluster],
    link_count: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=120)
        fig.suptitle(f"Obsidian Vault: {vault_name} ({len(books)} books, {link_count} links)", fontsize=11)

        book_labels = [b.book_slug[:24] for b in books[:10]]
        book_counts = [len(b.sections) for b in books[:10]]
        ax1.barh(book_labels[::-1], book_counts[::-1], color="#3b82f6")
        ax1.set_title("Sections per Book")
        ax1.set_xlabel("Sections")

        theme_labels = [f"T{t.theme_id}: {t.slug.split('_', 2)[-1][:18]}" for t in themes[:10]]
        theme_counts = [len(t.member_uids) for t in themes[:10]]
        ax2.barh(theme_labels[::-1], theme_counts[::-1], color="#8b5cf6")
        ax2.set_title("Sections per Theme")
        ax2.set_xlabel("Sections")

        fig.tight_layout()
        fig.savefig(out_path, format="png", bbox_inches="tight")
        plt.close(fig)
    except Exception:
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
    min_similarity = float(ctx.params.get("min_similarity", 0.55) if ctx.params.get("min_similarity") is not None else 0.55)
    embedding_model = str(ctx.params.get("embedding_model", "BAAI/bge-m3") or "BAAI/bge-m3").strip()
    export_zip = bool(ctx.params.get("export_zip", True))
    rtl = bool(ctx.params.get("rtl", True))

    if mode not in ("new", "update"):
        raise ValueError(f"Mode tidak valid: '{mode}'. Gunakan 'new' atau 'update'.")

    work_tmp = Path(tempfile.mkdtemp(prefix="colab_hub_obsidian_"))
    try:
        existing_vault_dir: Optional[Path] = None
        existing_books: List[BookDocument] = []
        existing_npz: Optional[Path] = None

        if mode == "update":
            if not existing_vault_ref or not str(existing_vault_ref).strip():
                raise ValueError("Mode 'update' memerlukan parameter existing_vault_drive_id.")
            ctx.report_progress(10, "Mengunduh vault Obsidian lama dari Drive (read-only)...")
            existing_vault_dir = work_tmp / "existing_vault"
            ctx.drive_io.download_folder_recursive(str(existing_vault_ref).strip(), existing_vault_dir)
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

        embed_fn = _build_embed_fn(embedding_model)
        embeddings = compute_or_load_embeddings(
            sections=all_sections,
            model_name=embedding_model,
            cache_npz_path=cache_npz_out,
            embed_fn=embed_fn,
        )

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

        summary_bytes = ("\n".join(summary_lines) + "\n").encode("utf-8")[:MAX_SUMMARY_BYTES]
        (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").write_bytes(summary_bytes)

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
