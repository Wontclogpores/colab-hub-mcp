"""Obsidian Vault renderer, JSON Canvas v1.0 builder, RTL config, and safe update snapshot merger."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import unicodedata
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from obsidian_ingest import BookDocument, SectionRecord, sanitize_obsidian_slug
from obsidian_semantics import RelatedLink, ThemeCluster

_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
_CITATION_RE = re.compile(r"\[ج\s*\d+\s*/\s*ص\s*\d+\]")
_RELATED_FOOTER_MARKER = "\n---\n## Bagian Terkait di Buku Lain\n"
_NON_VAULT_WRAPPER_NAMES = frozenset({"SUMMARY_FOR_GEMINI.md", "preview_chart.png", "_checkpoint.json"})
_INVALID_TAG_CHARS_RE = re.compile(r"[^\w\-/]", re.UNICODE)
_MULTI_DASH_RE = re.compile(r"-{2,}")

_SYSTEM_GRAPH_COLORS = {
    "peta_utama": {"a": 1, "rgb": 16763904},   # bright amber
    "peta_tema": {"a": 1, "rgb": 9055202},     # indigo-violet
    "catatan_saya": {"a": 1, "rgb": 2067276},  # emerald
}

_GRAPH_PALETTE = [
    {"a": 1, "rgb": 3447003},   # blue
    {"a": 1, "rgb": 15105570},  # orange
    {"a": 1, "rgb": 15158332},  # red
    {"a": 1, "rgb": 1752220},   # teal
    {"a": 1, "rgb": 12320855},  # pink
    {"a": 1, "rgb": 5763719},   # lime-green (distinct from 2067276)
    {"a": 1, "rgb": 13565952},  # crimson
    {"a": 1, "rgb": 2588365},   # navy
]

_RTL_CSS_SNIPPET = """/* Colab-Hub Obsidian RTL Typography & Arabic Readability */
.markdown-preview-view.is-rtl,
.markdown-source-view.is-rtl,
.colab-hub-rtl {
  direction: rtl;
  unicode-bidi: plaintext;
  text-align: start;
  line-height: 1.85;
  font-family: "Amiri", "Scheherazade New", "Noto Naskh Arabic", serif;
}
.colab-hub-rtl p,
.colab-hub-rtl li,
.colab-hub-rtl blockquote,
.colab-hub-rtl h1,
.colab-hub-rtl h2,
.colab-hub-rtl h3 {
  unicode-bidi: plaintext;
  text-align: start;
}
.colab-hub-rtl code,
.colab-hub-rtl pre {
  direction: ltr;
  unicode-bidi: isolate;
  text-align: left;
}
"""


def _parse_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    fm_block = m.group(1)
    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(fm_block)
        if isinstance(loaded, dict):
            return {str(k): str(v) for k, v in loaded.items() if v is not None}, raw[m.end() :]
    except Exception:
        pass
    meta: Dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        val = v.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        elif len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1]
        meta[k.strip()] = val
    return meta, raw[m.end() :]


def _nfc(val: Any) -> str:
    return unicodedata.normalize("NFC", str(val or ""))


def _sanitize_alias(raw: str) -> str:
    """Strip characters that break Obsidian [[stem|alias]] wikilink syntax."""
    return _nfc(raw).replace("|", " - ").replace("[", "(").replace("]", ")").replace("\r", " ").replace("\n", " ").strip()


def _is_colab_hub_markdown(path: Path) -> bool:
    if not path.exists() or path.suffix.lower() != ".md":
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:1024]
    except Exception:
        return False
    meta, _ = _parse_frontmatter(head)
    return meta.get("generated_by") == "colab-hub"


def _sanitize_obsidian_tag(raw: str) -> str:
    """Sanitize a YAML frontmatter tag so only Obsidian-valid chars (letters, digits, _, -, /) remain."""
    s = _nfc(raw).replace("—", "-").replace("–", "-").replace(" ", "_")
    s = _INVALID_TAG_CHARS_RE.sub("-", s)
    s = _MULTI_DASH_RE.sub("-", s)
    parts = [p.strip("-_") for p in s.split("/") if p.strip("-_")]
    return "/".join(parts) or "tag"


def resolve_vault_root(download_dir: Path, max_depth: int = 2) -> Path:
    """Locate the actual Obsidian vault root inside a downloaded Drive job output wrapper (BFS up to max_depth)."""
    if not download_dir.exists() or not download_dir.is_dir():
        return download_dir

    queue: deque[Tuple[Path, int]] = deque([(download_dir, 0)])
    fallback_buku_dir: Optional[Path] = None
    while queue:
        cur, depth = queue.popleft()
        if (cur / ".colab_hub" / "manifest.json").is_file():
            return cur
        if fallback_buku_dir is None and (cur / "01_Buku").is_dir():
            fallback_buku_dir = cur
        if depth < max_depth:
            for child in sorted(cur.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    queue.append((child, depth + 1))

    return fallback_buku_dir or download_dir


def load_existing_vault_for_update(
    existing_vault_dir: Path,
) -> Tuple[List[BookDocument], Optional[Path], bool]:
    """Load Colab-Hub-owned books and cached embeddings from an existing vault directory (read-only)."""
    if not existing_vault_dir.exists() or not existing_vault_dir.is_dir():
        raise ValueError(f"Folder vault lama tidak ditemukan: {existing_vault_dir}")
    existing_vault_dir = resolve_vault_root(existing_vault_dir, max_depth=2)
    all_files = [p for p in existing_vault_dir.rglob("*") if p.is_file()]
    if not all_files:
        raise ValueError(f"Folder vault lama kosong (0 file): {existing_vault_dir}")

    manifest_path = existing_vault_dir / ".colab_hub" / "manifest.json"
    has_manifest = manifest_path.exists()
    emb_npz = existing_vault_dir / ".colab_hub" / "embeddings.npz"
    existing_npz = emb_npz if emb_npz.exists() else None

    books_by_slug: Dict[str, BookDocument] = {}
    buku_root = existing_vault_dir / "01_Buku"
    if buku_root.exists():
        for book_dir in sorted(p for p in buku_root.iterdir() if p.is_dir()):
            for md_file in sorted(book_dir.glob("*.md")):
                if md_file.name.startswith("_Peta_"):
                    continue
                raw = md_file.read_text(encoding="utf-8", errors="ignore")
                meta, body = _parse_frontmatter(raw)
                if meta.get("generated_by") != "colab-hub":
                    continue
                if _RELATED_FOOTER_MARKER in body:
                    body = body.split(_RELATED_FOOTER_MARKER, 1)[0]
                body = body.strip()
                # Remove leading "# <section_title>" and generated "> Navigasi:" header lines
                lines = body.splitlines()
                if lines and lines[0].startswith("# "):
                    lines = lines[1:]
                while lines and not lines[0].strip():
                    lines = lines[1:]
                if lines and lines[0].startswith("> Navigasi:"):
                    lines = lines[1:]
                body = "\n".join(lines).strip()
                book_slug = _nfc(meta.get("book_slug") or book_dir.name)
                book_title = _nfc(meta.get("book_title") or book_slug)
                author = _nfc(meta.get("author") or "")
                source_type = _nfc(meta.get("source_type") or "markdown")
                try:
                    sec_idx = int(meta.get("section_index") or "1")
                except ValueError:
                    sec_idx = 1
                sec_title = _nfc(meta.get("section_title") or md_file.stem)
                sha = meta.get("source_hash") or hashlib.sha256(body.encode("utf-8")).hexdigest()
                uid = _nfc(f"{book_slug}::{sec_idx:04d}")

                doc = books_by_slug.setdefault(
                    book_slug,
                    BookDocument(
                        book_slug=book_slug,
                        book_title=book_title,
                        author=author,
                        source_type=source_type,
                        sections=[],
                    ),
                )
                doc.sections.append(
                    SectionRecord(
                        section_uid=uid,
                        book_slug=book_slug,
                        book_title=book_title,
                        author=author,
                        source_type=source_type,
                        section_index=sec_idx,
                        section_title=sec_title,
                        citations=list(dict.fromkeys(_CITATION_RE.findall(body))),
                        text=body,
                        content_sha256=sha,
                    )
                )
    for doc in books_by_slug.values():
        doc.sections.sort(key=lambda s: s.section_index)

    return list(books_by_slug.values()), existing_npz, has_manifest


def _copy_user_owned_files(existing_vault_dir: Path, vault_dir: Path) -> None:
    """Copy all user-authored files and existing .obsidian/ settings into the fresh vault snapshot."""
    existing_vault_dir = resolve_vault_root(existing_vault_dir, max_depth=2)
    manifest_file = existing_vault_dir / ".colab_hub" / "manifest.json"
    has_manifest = manifest_file.is_file()
    prev_canvas_name = ""
    if has_manifest:
        try:
            prev_canvas_name = str(json.loads(manifest_file.read_text(encoding="utf-8")).get("canvas_name") or "")
        except Exception:
            prev_canvas_name = ""
    for src in existing_vault_dir.rglob("*"):
        if not src.is_file():
            continue
        if src.suffix.lower() == ".zip" or src.name in _NON_VAULT_WRAPPER_NAMES:
            continue
        rel = src.relative_to(existing_vault_dir)
        top = rel.parts[0] if rel.parts else ""
        # Skip Colab-Hub internal machine state and regenerated theme hubs
        if top == ".colab_hub":
            continue
        if top == "02_Peta_Tema" and _is_colab_hub_markdown(src):
            continue
        if top == "01_Buku" and _is_colab_hub_markdown(src):
            continue
        if len(rel.parts) == 1 and _is_colab_hub_markdown(src):
            continue
        if has_manifest and len(rel.parts) == 1 and prev_canvas_name and src.name == prev_canvas_name:
            continue
        # Copy 03_Catatan_Saya/, .obsidian/, personal top-level notes/canvas, and any non-owned note verbatim
        dst = vault_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _yaml_escape(val: str) -> str:
    return str(val or "").replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")


def _build_canvas_json(
    books: List[BookDocument],
    themes: List[ThemeCluster],
    sections_by_uid: Dict[str, SectionRecord],
    note_stems: Dict[str, str],
) -> Dict[str, Any]:
    """Build valid Obsidian JSON Canvas v1.0 connecting Books <-> Themes <-> Representative Sections (capped <= 60 nodes)."""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    edge_idx = 0

    max_books = 20
    max_themes = 20
    shown_books = books[:max_books]
    shown_themes = themes[:max_themes]

    book_node_ids: Dict[str, str] = {}
    for bi, book in enumerate(shown_books):
        nid = f"book_{bi}"
        bslug_nfc = _nfc(book.book_slug)
        book_node_ids[bslug_nfc] = nid
        nodes.append(
            {
                "id": nid,
                "type": "file",
                "file": _nfc(f"01_Buku/{bslug_nfc}/_Peta_{bslug_nfc}.md"),
                "x": 0,
                "y": bi * 180,
                "width": 320,
                "height": 130,
                "color": str((bi % 6) + 1),
            }
        )

    remaining_budget = max(0, 60 - len(shown_books) - len(shown_themes))
    sec_node_ids: Dict[str, str] = {}
    sec_y = 0

    for ti, theme in enumerate(shown_themes):
        tid = f"theme_{ti}"
        nodes.append(
            {
                "id": tid,
                "type": "file",
                "file": _nfc(f"02_Peta_Tema/{_nfc(theme.slug)}.md"),
                "x": 460,
                "y": ti * 180,
                "width": 340,
                "height": 130,
                "color": "4",
            }
        )
        # Connect each participating book to this theme
        linked_books = sorted({_nfc(sections_by_uid[uid].book_slug) for uid in theme.member_uids if uid in sections_by_uid})
        for bslug in linked_books:
            if bslug in book_node_ids:
                edge_idx += 1
                edges.append(
                    {
                        "id": f"e_{edge_idx}",
                        "fromNode": book_node_ids[bslug],
                        "fromSide": "right",
                        "toNode": tid,
                        "toSide": "left",
                    }
                )
        # Add up to 1 representative (medoid) section node per theme within 60-node cap
        if remaining_budget > 0 and theme.member_uids:
            rep_uid = (
                theme.representative_uid
                if (getattr(theme, "representative_uid", "") and theme.representative_uid in sections_by_uid)
                else theme.member_uids[0]
            )
            if rep_uid in sections_by_uid and rep_uid not in sec_node_ids:
                sec = sections_by_uid[rep_uid]
                sid = f"sec_{len(sec_node_ids)}"
                sec_node_ids[rep_uid] = sid
                nodes.append(
                    {
                        "id": sid,
                        "type": "file",
                        "file": _nfc(f"01_Buku/{_nfc(sec.book_slug)}/{_nfc(note_stems[rep_uid])}.md"),
                        "x": 940,
                        "y": sec_y,
                        "width": 320,
                        "height": 120,
                    }
                )
                sec_y += 160
                remaining_budget -= 1
                edge_idx += 1
                edges.append(
                    {
                        "id": f"e_{edge_idx}",
                        "fromNode": tid,
                        "fromSide": "right",
                        "toNode": sid,
                        "toSide": "left",
                    }
                )

    return {"nodes": nodes, "edges": edges}


def render_vault(
    vault_dir: Path,
    vault_name: str,
    books: List[BookDocument],
    themes: List[ThemeCluster],
    related_links: Dict[str, List[RelatedLink]],
    note_stems: Dict[str, str],
    rtl: bool = True,
    existing_vault_dir: Optional[Path] = None,
    export_zip_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render a complete, map-driven Obsidian Vault snapshot (and optional .zip archive)."""
    vault_dir.mkdir(parents=True, exist_ok=True)
    has_existing_manifest = False
    prev_manifest: Dict[str, Any] = {}

    if existing_vault_dir is not None:
        manifest_file = existing_vault_dir / ".colab_hub" / "manifest.json"
        if manifest_file.exists():
            has_existing_manifest = True
            try:
                prev_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception:
                prev_manifest = {}
        _copy_user_owned_files(existing_vault_dir, vault_dir)

    # Collision check for top-level maps when adopting a pre-existing personal vault (persisted across repeated updates)
    home_map_name = "00_Peta_Utama.md"
    if (vault_dir / home_map_name).exists() and not _is_colab_hub_markdown(vault_dir / home_map_name):
        home_map_name = "00_Peta_Utama_ColabHub.md"

    canvas_name = "00_Peta_Visual.canvas"
    prev_canvas_name = str(prev_manifest.get("canvas_name") or "")
    if (vault_dir / canvas_name).exists() and (
        not has_existing_manifest or prev_canvas_name == "00_Peta_Visual_ColabHub.canvas"
    ):
        canvas_name = "00_Peta_Visual_ColabHub.canvas"

    sections_by_uid: Dict[str, SectionRecord] = {}
    for b in books:
        for s in b.sections:
            sections_by_uid[s.section_uid] = s

    # Map section_uid -> ThemeCluster for backlinks
    theme_by_uid: Dict[str, ThemeCluster] = {}
    for t in themes:
        for uid in t.member_uids:
            theme_by_uid[uid] = t

    # 1. Write 01_Buku/<book_slug>/ chapter notes + per-book map
    total_links = 0
    for book in books:
        book_slug = _nfc(book.book_slug)
        book_dir = vault_dir / "01_Buku" / book_slug
        book_dir.mkdir(parents=True, exist_ok=True)
        book_map_stem = _nfc(f"_Peta_{book_slug}")
        book_themes_seen: List[ThemeCluster] = []

        for sec in book.sections:
            stem = _nfc(note_stems[sec.section_uid])
            t_cluster = theme_by_uid.get(sec.section_uid)
            if t_cluster and t_cluster not in book_themes_seen:
                book_themes_seen.append(t_cluster)

            tags = [_sanitize_obsidian_tag(f"buku/{book_slug}")]
            if t_cluster:
                tags.append(_sanitize_obsidian_tag(f"tema/{_nfc(t_cluster.slug)}"))

            cssclasses_line = 'cssclasses: ["colab-hub-rtl"]\n' if rtl else ""
            fm = (
                "---\n"
                'generated_by: "colab-hub"\n'
                f'book_slug: "{_yaml_escape(book_slug)}"\n'
                f'book_title: "{_yaml_escape(_nfc(book.book_title))}"\n'
                f'author: "{_yaml_escape(_nfc(book.author))}"\n'
                f'source_type: "{_yaml_escape(_nfc(book.source_type))}"\n'
                f"section_index: {sec.section_index}\n"
                f'section_title: "{_yaml_escape(_nfc(sec.section_title))}"\n'
                f'source_hash: "{sec.content_sha256}"\n'
                f"{cssclasses_line}"
                f"tags: [{', '.join(tags)}]\n"
                "---\n\n"
            )
            nav_parts = [
                f"[[{Path(home_map_name).stem}|Peta Utama]]",
                f"[[{book_map_stem}|{_sanitize_alias(book.book_title)}]]",
            ]
            if t_cluster:
                nav_parts.append(f"[[{_nfc(t_cluster.slug)}|{_sanitize_alias(t_cluster.label)}]]")

            lines = [
                fm + f"# {_nfc(sec.section_title)}",
                "",
                f"> Navigasi: {' · '.join(nav_parts)}",
                "",
                _nfc(sec.text),
            ]

            links = related_links.get(sec.section_uid, [])
            if links:
                total_links += len(links)
                lines.append(_RELATED_FOOTER_MARKER.rstrip("\n"))
                for lk in links:
                    pct = int(round(lk.similarity * 100))
                    tgt_book_display = _nfc(
                        getattr(lk, "target_book_title", "")
                        or (sections_by_uid[lk.target_uid].book_title if lk.target_uid in sections_by_uid else "")
                        or lk.target_book_slug
                    )
                    lines.append(
                        f"- [[{_nfc(lk.target_note_stem)}|{_sanitize_alias(lk.target_title)}]] — *{tgt_book_display}* ({pct}%)"
                    )

            (book_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Per-book map
        rtl_line = ['cssclasses: ["colab-hub-rtl"]'] if rtl else []
        bmap_lines = [
            "---",
            'generated_by: "colab-hub"',
            f'book_slug: "{_yaml_escape(book_slug)}"',
            f'book_title: "{_yaml_escape(_nfc(book.book_title))}"',
            f'author: "{_yaml_escape(_nfc(book.author))}"',
            *rtl_line,
            "tags: [peta-buku]",
            "---",
            "",
            f"# Peta Buku: {_nfc(book.book_title)}",
            "",
            f"- **Kembali ke:** [[{Path(home_map_name).stem}|Peta Utama]]",
            f"- **Penulis:** {_nfc(book.author) or '-'}",
            f"- **Jumlah Bagian:** {len(book.sections)}",
            "",
        ]
        if book_themes_seen:
            bmap_lines.append("## Tema Utama di Buku Ini")
            for tc in book_themes_seen:
                bmap_lines.append(f"- [[{_nfc(tc.slug)}|{_sanitize_alias(tc.label)}]]")
            bmap_lines.append("")
        bmap_lines.append("## Daftar Bagian")
        for sec in book.sections:
            bmap_lines.append(f"{sec.section_index}. [[{_nfc(note_stems[sec.section_uid])}|{_sanitize_alias(sec.section_title)}]]")
        (book_dir / f"{book_map_stem}.md").write_text("\n".join(bmap_lines) + "\n", encoding="utf-8")

    # 2. Write 02_Peta_Tema/ hubs
    tema_dir = vault_dir / "02_Peta_Tema"
    tema_dir.mkdir(parents=True, exist_ok=True)
    rtl_frontmatter_line = ['cssclasses: ["colab-hub-rtl"]'] if rtl else []
    for t in themes:
        t_lines = [
            "---",
            'generated_by: "colab-hub"',
            f"theme_id: {t.theme_id}",
            f'theme_label: "{_yaml_escape(t.label)}"',
            *rtl_frontmatter_line,
            "tags: [peta-tema]",
            "---",
            "",
            f"# Tema {t.theme_id}: {t.label}",
            "",
            f"> Kembali ke [[{Path(home_map_name).stem}|Peta Utama]]",
            "",
        ]
        by_book: Dict[str, List[SectionRecord]] = {}
        for uid in t.member_uids:
            if uid in sections_by_uid:
                sec = sections_by_uid[uid]
                by_book.setdefault(_nfc(sec.book_slug), []).append(sec)
        for bslug, bsecs in by_book.items():
            btitle = _nfc(bsecs[0].book_title)
            t_lines.append(f"## [[_Peta_{bslug}|{_sanitize_alias(btitle)}]]")
            for sec in bsecs:
                t_lines.append(f"- [[{_nfc(note_stems[sec.section_uid])}|{_sanitize_alias(sec.section_title)}]]")
            t_lines.append("")
        (tema_dir / f"{_nfc(t.slug)}.md").write_text("\n".join(t_lines), encoding="utf-8")

    # 3. Write 03_Catatan_Saya/ safe zone (never overwrite if exists)
    notes_dir = vault_dir / "03_Catatan_Saya"
    notes_dir.mkdir(parents=True, exist_ok=True)
    readme_notes = notes_dir / "README.md"
    if not readme_notes.exists():
        readme_notes.write_text(
            "# Catatan Pribadi\n\n"
            "Tulis semua catatan, ringkasan, dan refleksi pribadimu di folder ini.\n"
            "Colab-Hub **tidak pernah** menimpa atau menghapus file di folder ini saat mode `update`.\n",
            encoding="utf-8",
        )

    # 4. Write Home Map (00_Peta_Utama.md or _ColabHub.md)
    home_lines = [
        "---",
        'generated_by: "colab-hub"',
        f'vault_name: "{_yaml_escape(vault_name)}"',
        *rtl_frontmatter_line,
        "tags: [peta-utama]",
        "---",
        "",
        f"# Peta Utama — {vault_name}",
        "",
        f"- **Total Buku:** {len(books)}",
        f"- **Total Bagian:** {len(sections_by_uid)}",
        f"- **Total Peta Tema:** {len(themes)}",
        f"- **Total Tautan Lintas-Buku:** {total_links}",
        f"- **Peta Visual:** Buka `{canvas_name}` di Obsidian Canvas",
        "",
        "## Daftar Buku",
    ]
    for book in books:
        home_lines.append(
            f"- [[_Peta_{_nfc(book.book_slug)}|{_sanitize_alias(book.book_title)}]] ({len(book.sections)} bagian · {_nfc(book.source_type)})"
        )
    home_lines.append("")
    home_lines.append("## Peta Tema Lintas Buku")
    for t in themes:
        home_lines.append(f"- [[{_nfc(t.slug)}|{_sanitize_alias(t.label)}]] ({len(t.member_uids)} bagian)")
    (vault_dir / home_map_name).write_text("\n".join(home_lines) + "\n", encoding="utf-8")

    # 5. Write Obsidian Canvas v1.0
    canvas_data = _build_canvas_json(books, themes, sections_by_uid, note_stems)
    (vault_dir / canvas_name).write_text(
        json.dumps(canvas_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 6. Write .obsidian/ config (merge book colorGroups on update while preserving custom user groups)
    obs_dir = vault_dir / ".obsidian"
    obs_dir.mkdir(parents=True, exist_ok=True)
    graph_path = obs_dir / "graph.json"
    existing_graph_cfg: Dict[str, Any] = {}
    custom_color_groups: List[Dict[str, Any]] = []
    if graph_path.exists():
        try:
            loaded_graph = json.loads(graph_path.read_text(encoding="utf-8"))
            if isinstance(loaded_graph, dict):
                existing_graph_cfg = loaded_graph
                for cg in loaded_graph.get("colorGroups") or []:
                    if not isinstance(cg, dict):
                        continue
                    q = str(cg.get("query") or "")
                    if not (
                        q.startswith("path:01_Buku/")
                        or q == "tag:#peta-utama"
                        or q == "tag:#peta-tema"
                        or q == "path:03_Catatan_Saya"
                    ):
                        custom_color_groups.append(cg)
        except Exception:
            existing_graph_cfg = {}

    color_groups: List[Dict[str, Any]] = [
        {"query": "tag:#peta-utama", "color": _SYSTEM_GRAPH_COLORS["peta_utama"]},
        {"query": "tag:#peta-tema", "color": _SYSTEM_GRAPH_COLORS["peta_tema"]},
        {"query": "path:03_Catatan_Saya", "color": _SYSTEM_GRAPH_COLORS["catatan_saya"]},
    ]
    for idx, book in enumerate(books[:24]):
        color_groups.append(
            {
                "query": _nfc(f"path:01_Buku/{_nfc(book.book_slug)}"),
                "color": _GRAPH_PALETTE[idx % len(_GRAPH_PALETTE)],
            }
        )
    color_groups.extend(custom_color_groups)
    graph_payload = {
        "showTags": False,
        "showAttachments": False,
        **existing_graph_cfg,
        "colorGroups": color_groups,
    }
    graph_path.write_text(json.dumps(graph_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if rtl:
        snip_dir = obs_dir / "snippets"
        snip_dir.mkdir(parents=True, exist_ok=True)
        css_path = snip_dir / "colab-hub-rtl.css"
        if not css_path.exists():
            css_path.write_text(_RTL_CSS_SNIPPET, encoding="utf-8")
        app_path = obs_dir / "appearance.json"
        if not app_path.exists():
            app_path.write_text(
                json.dumps({"enabledCssSnippets": ["colab-hub-rtl"]}, indent=2),
                encoding="utf-8",
            )

    # 7. Write .colab_hub/manifest.json
    meta_dir = vault_dir / ".colab_hub"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "vault_name": _nfc(vault_name),
        "home_map_name": _nfc(home_map_name),
        "canvas_name": _nfc(canvas_name),
        "books": [
            {
                "book_slug": _nfc(b.book_slug),
                "book_title": _nfc(b.book_title),
                "author": _nfc(b.author),
                "source_type": _nfc(b.source_type),
                "section_count": len(b.sections),
            }
            for b in books
        ],
        "theme_count": len(themes),
        "link_count": total_links,
    }
    (meta_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 8. Guard assertions & optional .zip archive
    nested_zips = [p for p in vault_dir.rglob("*.zip") if p.is_file()]
    if nested_zips:
        raise RuntimeError(
            f"Guard assertion failed: ditemukan {len(nested_zips)} file .zip bersarang di dalam staging vault: "
            f"{[str(p.relative_to(vault_dir)) for p in nested_zips[:5]]}"
        )
    home_maps = [
        p for p in vault_dir.rglob("00_Peta_Utama*.md")
        if p.is_file() and _is_colab_hub_markdown(p)
    ]
    if len(home_maps) != 1:
        raise RuntimeError(
            f"Guard assertion failed: diharapkan tepat 1 file 00_Peta_Utama*.md milik Colab-Hub, ditemukan {len(home_maps)}: "
            f"{[str(p.relative_to(vault_dir)) for p in home_maps[:5]]}"
        )

    zip_out: Optional[str] = None
    if export_zip_path is not None:
        export_zip_path.parent.mkdir(parents=True, exist_ok=True)
        safe_root = _nfc(sanitize_obsidian_slug(vault_name, fallback="ObsidianVault"))
        with zipfile.ZipFile(export_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(p for p in vault_dir.rglob("*") if p.is_file()):
                arcname = _nfc(f"{safe_root}/{f.relative_to(vault_dir).as_posix()}")
                zf.write(f, arcname=arcname)
        zip_out = str(export_zip_path)

    return {
        "book_count": len(books),
        "section_count": len(sections_by_uid),
        "theme_count": len(themes),
        "link_count": total_links,
        "zip_path": zip_out,
        "home_map_name": home_map_name,
        "canvas_name": canvas_name,
    }
