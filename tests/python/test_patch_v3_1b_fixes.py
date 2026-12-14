"""Regression tests for Patch V3.1B (Fase 2B audit delta fixes)."""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "runner"), str(ROOT / "recipes"), str(ROOT / "runner" / "workers")):
    if p not in sys.path:
        sys.path.insert(0, p)

from corpus_utils import filter_frontmatter_pages, is_toc_page, mark_frontmatter_pages  # noqa: E402
from lab_balaghah_rhetoric import (  # noqa: E402
    MAJAZ_JSON_SCHEMA,
    MAJAZ_SYSTEM_PROMPT,
    detect_saj,
    detect_tibaq_and_muqabalah,
    postprocess_majaz_items,
    render_balaghah_preview_chart,
)
from lab_diachronic_lexicon import (  # noqa: E402
    _render_diachronic_chart,
    find_term_occurrences,
    reduce_and_cluster_senses,
)
from obsidian_ingest import BookDocument, SectionRecord, sanitize_obsidian_slug  # noqa: E402
from obsidian_render import (  # noqa: E402
    _SYSTEM_GRAPH_COLORS,
    load_existing_vault_for_update,
    render_vault,
    resolve_vault_root,
)
from obsidian_semantics import build_cross_book_links, cluster_sections_into_themes  # noqa: E402
from obsidian_vault_builder import _generate_preview_chart  # noqa: E402
from vllm_batch_worker import _HeartbeatEmitter, build_sampling_params_with_mode  # noqa: E402


# ---------------------------------------------------------------------------
# Paket 1: obsidian_vault_builder
# ---------------------------------------------------------------------------


def _make_book(slug: str, title: str, author: str, texts: List[str]) -> BookDocument:
    secs = []
    for idx, txt in enumerate(texts, start=1):
        secs.append(
            SectionRecord(
                section_uid=f"{slug}::{idx:04d}",
                book_slug=slug,
                book_title=title,
                author=author,
                source_type="shamela",
                section_index=idx,
                section_title=f"القسم {idx}",
                citations=[],
                text=txt,
                content_sha256=f"sha_{slug}_{idx}",
            )
        )
    return BookDocument(book_slug=slug, book_title=title, author=author, source_type="shamela", sections=secs)


def test_obsidian_update_unwraps_wrapper_merges_6_books_and_guards_zip(tmp_path: Path) -> None:
    # Build initial 3-book vault
    old_books = [
        _make_book("book_1", "الكتاب الأول", "المؤلف أ", ["المجاز العقلي والاستعارة في البيان العربي"]),
        _make_book("book_2", "الكتاب الثاني", "المؤلف ب", ["الاستعارة المكنية والتشبيه البليغ"]),
        _make_book("book_3", "الكتاب الثالث", "المؤلف ج", ["الكناية والمجاز المرسل عند السكاكي"]),
    ]
    old_secs = [s for b in old_books for s in b.sections]
    rng = np.random.default_rng(7)
    old_embs = rng.normal(size=(len(old_secs), 8)).astype(np.float32)
    old_embs /= np.linalg.norm(old_embs, axis=1, keepdims=True)
    old_stems = {s.section_uid: f"{s.book_slug}_01" for s in old_secs}
    old_themes = cluster_sections_into_themes(old_secs, old_embs, num_themes=2)
    old_links = build_cross_book_links(old_secs, old_embs, old_stems, top_k=2, min_similarity=-1.0)

    # Simulate Drive job output wrapper containing vault subdir + wrapper artifacts
    wrapper_dir = tmp_path / "drive_wrapper"
    old_vault_dir = wrapper_dir / "MyVault"
    render_vault(
        vault_dir=old_vault_dir,
        vault_name="MyVault",
        books=old_books,
        themes=old_themes,
        related_links=old_links,
        note_stems=old_stems,
        export_zip_path=wrapper_dir / "MyVault.zip",
    )
    (wrapper_dir / "SUMMARY_FOR_GEMINI.md").write_text("# Old summary", encoding="utf-8")
    (wrapper_dir / "preview_chart.png").write_bytes(b"png")
    (wrapper_dir / "_checkpoint.json").write_text("{}", encoding="utf-8")
    # Add user-owned note in 03_Catatan_Saya
    (old_vault_dir / "03_Catatan_Saya" / "catatan_pribadi.md").write_text("# My Note\nKeep me.", encoding="utf-8")

    # Verify resolve_vault_root unwraps wrapper_dir -> old_vault_dir
    unwrapped = resolve_vault_root(wrapper_dir, max_depth=2)
    assert unwrapped == old_vault_dir

    loaded_books, _, has_manifest = load_existing_vault_for_update(wrapper_dir)
    assert has_manifest is True
    assert len(loaded_books) == 3

    # Merge 3 old + 3 new books
    new_books = [
        _make_book("book_4", "الكتاب الرابع", "المؤلف د", ["المجاز العقلي والاستعارة في البيان"]),
        _make_book("book_5", "الكتاب الخامس", "المؤلف هـ", ["التشبيه البليغ والاستعارة التصريحية"]),
        _make_book("book_6", "الكتاب السادس", "المؤلف و", ["الكناية وأثرها في علم المعاني"]),
    ]
    merged_books = loaded_books + new_books
    all_secs = [s for b in merged_books for s in b.sections]
    # Give identical embeddings to old & new so cross-book links connect old <-> new
    base_vec = np.array([1.0, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    base_vec /= np.linalg.norm(base_vec)
    all_embs = np.tile(base_vec, (len(all_secs), 1))
    all_stems = {s.section_uid: f"{s.book_slug}_01" for s in all_secs}
    all_themes = cluster_sections_into_themes(all_secs, all_embs, num_themes=2)
    all_links = build_cross_book_links(all_secs, all_embs, all_stems, top_k=3, min_similarity=0.5)

    out_vault = tmp_path / "out" / "MyVault"
    out_zip = tmp_path / "out" / "MyVault.zip"
    stats = render_vault(
        vault_dir=out_vault,
        vault_name="MyVault",
        books=merged_books,
        themes=all_themes,
        related_links=all_links,
        note_stems=all_stems,
        existing_vault_dir=unwrapped,
        export_zip_path=out_zip,
    )

    assert stats["book_count"] == 6
    assert len(list((out_vault / "01_Buku").iterdir())) == 6
    assert list(out_vault.rglob("*.zip")) == []
    assert not (out_vault / "SUMMARY_FOR_GEMINI.md").exists()
    assert not (out_vault / "preview_chart.png").exists()
    assert len(list(out_vault.rglob("00_Peta_Utama*.md"))) == 1
    assert (out_vault / "03_Catatan_Saya" / "catatan_pribadi.md").exists()

    # Verify cross-book wikilink exists from old book to new book
    old_note_text = (out_vault / "01_Buku" / "book_1" / "book_1_01.md").read_text(encoding="utf-8")
    assert "—" not in [line for line in old_note_text.splitlines() if line.startswith("tags:")][0]
    assert any(lk.target_book_slug.startswith("book_") for lk in all_links["book_1::0001"])

    # Verify graph.json includes all 6 books and system colors do not collide with book palette
    graph_cfg = json.loads((out_vault / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
    book_queries = [g for g in graph_cfg["colorGroups"] if g["query"].startswith("path:01_Buku/")]
    assert len(book_queries) == 6
    catatan_rgb = _SYSTEM_GRAPH_COLORS["catatan_saya"]["rgb"]
    assert all(g["color"]["rgb"] != catatan_rgb for g in book_queries)

    # Verify zip contains no nested zip and only 1 00_Peta_Utama.md
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith(".zip") for n in names)
        assert sum(1 for n in names if n.endswith("00_Peta_Utama.md")) == 1

    # Verify 6x6 preview_chart renders
    chart_path = tmp_path / "out" / "preview_chart.png"
    _generate_preview_chart(chart_path, "MyVault", merged_books, all_themes, stats["link_count"], related_links=all_links)
    assert chart_path.exists() and chart_path.stat().st_size > 100


def test_obsidian_slug_and_theme_label_cleanup() -> None:
    slug = sanitize_obsidian_slug("باب في ذكر المعلمين «»")
    assert "«" not in slug and "»" not in slug
    assert slug == "باب_في_ذكر_المعلمين"

    books = [
        _make_book("b1", "البيان والتبيين", "الجاحظ", [
            "المجاز العقلي ومجاز الكلام عند العرب",
            "المجاز المرسل والاستعارة في الشعر",
        ]),
        _make_book("b2", "أسرار البلاغة", "الجرجاني", [
            "التشبيه والاستعارة والمجاز في الكلام",
            "الكناية والمجاز والتمثيل",
        ]),
    ]
    secs = [s for b in books for s in b.sections]
    for s in secs:
        s.section_title = "تنبيه آخر"
    embs = np.array([
        [1.0, 0.0, 0.0],
        [0.98, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.98, 0.0],
    ], dtype=np.float32)
    themes = cluster_sections_into_themes(secs, embs, num_themes=2)
    for t in themes:
        assert "تنبيه" not in t.label
        assert "الجاحظ" not in t.label
        assert "البيان" not in t.label
        # Ensure المجاز and مجاز are deduplicated
        parts = [p.strip() for p in t.label.split("—")]
        canon_parts = [p[2:] if p.startswith("ال") and len(p) > 4 else p for p in parts]
        assert len(canon_parts) == len(set(canon_parts))


# ---------------------------------------------------------------------------
# Paket 2: lab_balaghah_rhetoric (Meja F)
# ---------------------------------------------------------------------------


def test_majaz_schema_prompt_and_heartbeat() -> None:
    assert MAJAZ_JSON_SCHEMA["properties"]["items"]["maxItems"] == 6
    assert MAJAZ_JSON_SCHEMA["additionalProperties"] is False
    assert "دور باد" in MAJAZ_SYSTEM_PROMPT
    assert "ليس بشيء" in MAJAZ_SYSTEM_PROMPT

    # Verify _HeartbeatEmitter emits at least 1 heartbeat on short interval
    events: List[Dict[str, Any]] = []
    import vllm_batch_worker as vbw

    orig_emit = vbw.emit
    vbw.emit = lambda obj: events.append(obj)
    try:
        with _HeartbeatEmitter("loading_model", "Qwen/Qwen2.5-14B-Instruct-AWQ", interval_sec=0.05):
            import time

            time.sleep(0.14)
    finally:
        vbw.emit = orig_emit
    assert any(ev.get("type") == "heartbeat" and ev.get("stage") == "loading_model" for ev in events)


def test_postprocess_majaz_filters_persian_short_mismatch_and_contradiction() -> None:
    page_text = (
        "هذا نص عربي فيه كشف لك قناع المعنى وقوله ماء صاف كقضيب البلور "
        "وذكر أيضا پنجره دور باد وباب في الاستعارة."
    )
    items = [
        # Persian text (contains پ) -> filtered
        {
            "majaz_type": "istiarah",
            "phrase": "پنجره دور باد",
            "explanation": "تعبير مجازي",
        },
        # Non-exact corrupted phrase -> filtered
        {
            "majaz_type": "istiarah",
            "phrase": "تجذب للاقطة عدلت",
            "explanation": "استعارة مكنية",
        },
        # Chapter heading prefix -> filtered
        {
            "majaz_type": "istiarah",
            "phrase": "باب في الاستعارة",
            "explanation": "استعارة",
        },
        # Contradiction: device=tasybih, explanation=استعارة مكنية (no تشبيه, not both explicit) -> reclassified to istiarah
        {
            "majaz_type": "tasybih",
            "subtype": "تشبيه",
            "phrase": "كشف لك قناع المعنى",
            "tenor_mushabbah": "المعنى",
            "vehicle_mushabbah_bih": "وجه مقنع",
            "explanation": "استعارة مكنية شبه فيها المعنى بإنسان مقنع.",
        },
        # Valid tasybih
        {
            "majaz_type": "tasybih",
            "subtype": "تشبيه مرسل",
            "phrase": "ماء صاف كقضيب البلور",
            "tenor_mushabbah": "ماء صاف",
            "vehicle_mushabbah_bih": "قضيب البلور",
            "explanation": "تشبيه مرسل للماء الصافي بالبلور.",
        },
    ]
    cleaned, counts = postprocess_majaz_items(items, page_text=page_text)
    assert len(cleaned) == 2
    assert counts["language_leak_filtered_count"] == 1
    assert counts["phrase_mismatch_filtered_count"] == 1
    assert counts["persian_or_short_filtered_count"] == 1
    assert counts["device_explanation_reclassified_count"] == 1
    reclassified = [it for it in cleaned if "قناع" in it["phrase"]][0]
    assert reclassified["majaz_type"] == "istiarah"


def test_tibaq_salb_double_negation_and_proper_names() -> None:
    # Both occurrences are negated ("لم أجد ... ولم أجد") -> 0 tibaq_salb
    res1 = detect_tibaq_and_muqabalah("لم أجد ذلك في الكتاب ولم أجد له أثرا عند المتقدمين.")
    salb1 = [h for h in res1["tibaq_examples"] if h["subtype"] == "tibaq_salb"]
    assert salb1 == []

    # Proper scholar name ("السبكي ... لا السبكي") -> 0 tibaq_salb
    res2 = detect_tibaq_and_muqabalah("قال السبكي هذا القول لا السبكي المتأخر.")
    salb2 = [h for h in res2["tibaq_examples"] if h["subtype"] == "tibaq_salb"]
    assert salb2 == []

    # True tibaq_salb ("يعلم ... ولا يعلم") -> detected
    res3 = detect_tibaq_and_muqabalah("العاقل يعلم عاقبة أمره والجاهل لا يعلم ما يصنع.")
    salb3 = [h for h in res3["tibaq_examples"] if h["subtype"] == "tibaq_salb"]
    assert len(salb3) == 1


def test_saj_rejects_ha_vs_hu_colons_headings_and_numbered_lists() -> None:
    # -ها vs -ه must NOT count as saj'
    res_ha = detect_saj("سمعت قوله، ثم فرحت بوصلها.")
    assert res_ha["rhymed_clauses"] == 0

    # Intro colon + numbered list + heading must NOT form saj'
    res_list = detect_saj(
        "باب في البيان\n"
        "قوله:\n"
        "١- العلم نور يهتدي به السائر،\n"
        "٢- والجهل ظلام يضل فيه الحائر."
    )
    assert res_list["rhymed_clauses"] == 0


def test_balaghah_preview_chart_renders_cleanly(tmp_path: Path) -> None:
    rows = [
        {
            "group_key": "البيان والتبيين",
            "saj_density": 0.25,
            "jinas_per_100w": 1.2,
            "tibaq_per_100w": 1.8,
            "majaz_per_100w": 2.4,
            "matbu_score": 0.65,
            "masnu_score": 0.35,
        },
        {
            "group_key": "الإيضاح في علوم البلاغة",
            "saj_density": 0.15,
            "jinas_per_100w": 0.8,
            "tibaq_per_100w": 1.1,
            "majaz_per_100w": 3.1,
            "matbu_score": 0.52,
            "masnu_score": 0.48,
        },
    ]
    out = render_balaghah_preview_chart(rows, tmp_path, enable_majaz_llm=True)
    assert out.exists() and out.stat().st_size > 100


# ---------------------------------------------------------------------------
# Paket 3: lab_diachronic_lexicon (Meja E)
# ---------------------------------------------------------------------------


def test_meja_e_respects_explicit_min_cluster_size_and_default_norm_surface(tmp_path: Path) -> None:
    # Verify find_term_occurrences defaults normalize_target_surface=True
    passages = [
        {
            "book_id": "b1",
            "book_title": "الكتاب",
            "author": "المؤلف",
            "death_ah": 255,
            "century_h": 3,
            "chapter": "باب",
            "text": "هذا مجازًا واضحًا في الكلام.",
            "is_frontmatter": False,
        }
    ]
    occ = find_term_occurrences(passages, ["مجاز"])
    assert len(occ["مجاز"]) == 1
    assert "مجازًا" not in occ["مجاز"][0]["context_window"]
    assert "مجاز" in occ["مجاز"][0]["context_window"]

    # Verify explicit min_cluster_size=3 is respected on n=60 and produces >=2 clusters
    rng = np.random.default_rng(11)
    c1 = rng.normal(loc=[2.0, 0.0, 0.0, 0.0], scale=0.1, size=(20, 4))
    c2 = rng.normal(loc=[0.0, 2.0, 0.0, 0.0], scale=0.1, size=(20, 4))
    c3 = rng.normal(loc=[0.0, 0.0, 2.0, 0.0], scale=0.1, size=(20, 4))
    embs = np.vstack([c1, c2, c3]).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    _coords, labels, meta = reduce_and_cluster_senses(
        embs,
        min_cluster_size=3,
        use_umap=False,
        explicit_min_cluster_size=True,
    )
    assert meta["min_cluster_size"] == 3
    assert len({int(x) for x in labels if int(x) >= 0}) >= 2

    # Verify _render_diachronic_chart renders paired JSD + Cosine Drift even when max_jsd == 0
    term_metrics = [
        {"term": "بيان", "total_occurrences": 10, "max_jsd": 0.0, "max_cosine_drift": 0.42, "chronological_order_verified": True},
        {"term": "بلاغة", "total_occurrences": 8, "max_jsd": None, "max_cosine_drift": 0.31, "chronological_order_verified": True},
    ]
    cluster_rows = [
        {"term": "بيان", "sense_id": 0, "umap_x": float(i), "umap_y": float(i % 3)}
        for i in range(10)
    ]
    chart = _render_diachronic_chart(cluster_rows, term_metrics, tmp_path)
    assert chart is not None and chart.exists() and chart.stat().st_size > 100


# ---------------------------------------------------------------------------
# Paket 4: shamela_bulk_export inter-volume TOC
# ---------------------------------------------------------------------------


def test_intervolume_toc_marked_and_filtered() -> None:
    recs = [
        {"book_id": "b1", "page": 1, "chapter": "مقدمة المحقق", "text": "مقدمة المحقق في طبعة الكتاب"},
        {"book_id": "b1", "page": 2, "chapter": "باب البيان", "text": "البيان هو الكشف والإيضاح في كلام العرب."},
        {"book_id": "b1", "page": 250, "chapter": "فهرست الجزء الأول", "text": "فهرست الجزء الأول\nباب الأول 2\nباب الثاني 15"},
        {"book_id": "b1", "page": 251, "chapter": "باب البديع", "text": "الجزء الثاني يبدأ بباب البديع والجناس."},
        {"book_id": "b1", "page": 500, "chapter": "فهرس الموضوعات", "text": "فهرس الموضوعات\nباب البديع 251"},
    ]
    assert is_toc_page(recs[2]) is True
    assert is_toc_page(recs[4]) is True

    marked = mark_frontmatter_pages(recs)
    assert marked[0]["is_frontmatter"] is True
    assert marked[1]["is_frontmatter"] is False
    assert marked[2]["is_frontmatter"] is True
    assert marked[2].get("is_backmatter") is True
    assert marked[3]["is_frontmatter"] is False
    assert marked[4]["is_frontmatter"] is True
    assert marked[4].get("is_backmatter") is True

    filtered = filter_frontmatter_pages(marked)
    assert [r["page"] for r in filtered] == [2, 251]
