import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

from drive_io import DriveIO  # noqa: E402


def _make_mock_drive_io() -> DriveIO:
    dio = DriveIO.__new__(DriveIO)
    dio.drive_api_base = "https://www.googleapis.com/drive/v3"
    dio.drive_folder_ids = {
        "root": "fld_root",
        "inbox": "fld_inbox",
        "outputs": "fld_outputs",
        "cache": "fld_cache",
        "corpora": "fld_corpora",
        "models": "fld_models",
        "custom_modules": "fld_custom",
    }
    return dio


class TestDriveRecursiveDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_download_folder_recursive_handles_3_levels_and_pagination(self):
        dio = _make_mock_drive_io()

        folder_pages: Dict[str, List[Dict[str, Any]]] = {
            "fld_vault": [
                {
                    "files": [
                        {"id": "f_home", "name": "00_Peta_Utama.md", "mimeType": "text/markdown"},
                        {"id": "d_buku", "name": "01_Buku", "mimeType": "application/vnd.google-apps.folder"},
                    ],
                    "nextPageToken": "page_2",
                },
                {
                    "files": [
                        {"id": "d_obs", "name": ".obsidian", "mimeType": "application/vnd.google-apps.folder"},
                        {"id": "d_meta", "name": ".colab_hub", "mimeType": "application/vnd.google-apps.folder"},
                    ],
                },
            ],
            "d_buku": [
                {"files": [{"id": "d_book_a", "name": "Book_A", "mimeType": "application/vnd.google-apps.folder"}]}
            ],
            "d_book_a": [
                {"files": [{"id": "f_bab1", "name": "01_Bab.md", "mimeType": "text/markdown"}]}
            ],
            "d_obs": [
                {"files": [{"id": "d_snip", "name": "snippets", "mimeType": "application/vnd.google-apps.folder"}]}
            ],
            "d_snip": [
                {"files": [{"id": "f_css", "name": "colab-hub-rtl.css", "mimeType": "text/css"}]}
            ],
            "d_meta": [
                {"files": [{"id": "f_man", "name": "manifest.json", "mimeType": "application/json"}]}
            ],
        }
        file_contents = {
            "f_home": b"# Home\n",
            "f_bab1": b"# Bab 1\n",
            "f_css": b".cm-content { direction: rtl; }\n",
            "f_man": b'{"version": 1}',
        }

        def fake_get_meta(file_id: str) -> Dict[str, Any]:
            if file_id == "fld_vault":
                return {"id": "fld_vault", "name": "MyVault", "mimeType": "application/vnd.google-apps.folder"}
            raise FileNotFoundError(file_id)

        def fake_drive_request(method: str, url: str, **kwargs: Any):
            import urllib.parse

            parsed = urllib.parse.urlparse(url)
            qs = urllib.parse.parse_qs(parsed.query)
            q = qs.get("q", [""])[0]
            page_token = qs.get("pageToken", [None])[0]
            for fid, pages in folder_pages.items():
                if f"'{fid}' in parents" in q:
                    page_idx = 1 if page_token == "page_2" else 0
                    return (200, {}, json.dumps(pages[page_idx]).encode("utf-8"))
            return (200, {}, json.dumps({"files": []}).encode("utf-8"))

        def fake_download(file_id: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(file_contents[file_id])
            return dest

        dio.get_file_meta = MagicMock(side_effect=fake_get_meta)
        dio._drive_request = MagicMock(side_effect=fake_drive_request)
        dio.download_file = MagicMock(side_effect=fake_download)

        dest = self.tmp_path / "vault_dl"
        downloaded = dio.download_folder_recursive("https://drive.google.com/drive/folders/fld_vault?usp=sharing", dest)

        self.assertEqual(len(downloaded), 4)
        self.assertTrue((dest / "00_Peta_Utama.md").exists())
        self.assertTrue((dest / "01_Buku" / "Book_A" / "01_Bab.md").exists())
        self.assertTrue((dest / ".obsidian" / "snippets" / "colab-hub-rtl.css").exists())
        self.assertTrue((dest / ".colab_hub" / "manifest.json").exists())


class TestObsidianIngest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sanitize_obsidian_slug_strips_illegal_chars_and_preserves_arabic(self):
        from obsidian_ingest import sanitize_obsidian_slug

        slug = sanitize_obsidian_slug('كتاب: الفقه [ج1/ص2]? *"باب#^|')
        for bad in ('/', '\\', ':', '*', '?', '"', '<', '>', '|', '^', '#', '[', ']'):
            self.assertNotIn(bad, slug)
        self.assertIn("كتاب", slug)
        self.assertIn("الفقه", slug)

    def test_ingest_mixed_sources_shamela_ocr_openiti_txt(self):
        from obsidian_ingest import ingest_sources

        src1 = self.tmp_path / "src_shamela"
        src1.mkdir()
        (src1 / "corpus.jsonl").write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "book_id": "101",
                            "title": "الرسالة",
                            "author": "الشافعي",
                            "juz": 1,
                            "page": 5,
                            "text": "باب بيان الفرائض في كتاب الله.",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "book_id": "102",
                            "title": "الموافقات",
                            "author": "الشاطبي",
                            "juz": 2,
                            "page": 10,
                            "text": "المقاصد الشرعية في التكليف.",
                        },
                        ensure_ascii=False,
                    ),
                ]
            ),
            encoding="utf-8",
        )

        src2 = self.tmp_path / "src_ocr"
        src2.mkdir()
        (src2 / "SUMMARY_FOR_GEMINI.md").write_text("# Ignore me", encoding="utf-8")
        (src2 / "kitab_ocr.md").write_text(
            "---\ntitle: \"Kitab OCR\"\nauthor: \"Imam X\"\n---\n\n## Bab Pertama\nIsi bab pertama.\n\n## Bab Kedua\nIsi bab kedua.\n",
            encoding="utf-8",
        )

        src3 = self.tmp_path / "src_openiti"
        src3.mkdir()
        (src3 / "0310Tabari.Tarikh-ara1").write_text(
            "######OpenITI#\n#META# 000.BookTitle :: Tarikh al-Tabari\n#META# 000.Author :: al-Tabari\n#META#Header#End#\n"
            "### | ذكر ابتداء الخلق\nقال أبو جعفر الطبري PageV01P001.\n"
            "### | ذكر آدم\nوخلق الله آدم PageV01P015.\n",
            encoding="utf-8",
        )

        src4 = self.tmp_path / "src_txt"
        src4.mkdir()
        para = "Paragraf panjang untuk uji pemecahan otomatis. " * 20
        (src4 / "notes.txt").write_text(f"{para}\n\n{para}\n\n{para}", encoding="utf-8")

        books = ingest_sources([src1, src2, src3, src4], split_strategy="auto", max_section_chars=1200)
        self.assertEqual(len(books), 5)
        titles = {b.book_title for b in books}
        self.assertIn("الرسالة", titles)
        self.assertIn("الموافقات", titles)
        self.assertIn("Kitab OCR", titles)
        self.assertIn("Tarikh al-Tabari", titles)
        self.assertNotIn("Ignore me", titles)

        risalah = next(b for b in books if b.book_title == "الرسالة")
        self.assertTrue(any("[ج 1 / ص 5]" in c for s in risalah.sections for c in s.citations))

        notes_book = next(b for b in books if b.book_slug.startswith("notes"))
        self.assertGreaterEqual(len(notes_book.sections), 2)
        for sec in notes_book.sections:
            self.assertLessEqual(len(sec.text), 1300)


class TestObsidianSemantics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _sec(self, uid: str, book: str, idx: int, title: str, text: str, sha: str):
        from obsidian_ingest import SectionRecord

        return SectionRecord(
            section_uid=uid,
            book_slug=book,
            book_title=book,
            author="",
            source_type="markdown",
            section_index=idx,
            section_title=title,
            citations=[],
            text=text,
            content_sha256=sha,
        )

    def test_compute_or_load_embeddings_reuses_cached_sha256(self):
        import numpy as np
        from obsidian_semantics import compute_or_load_embeddings

        calls: List[List[str]] = []

        def fake_embed(texts: List[str]):
            calls.append(list(texts))
            arr = np.zeros((len(texts), 4), dtype=np.float32)
            for i, t in enumerate(texts):
                arr[i, len(t) % 4] = 1.0
            return arr

        cache_path = self.tmp_path / "embeddings.npz"
        s1 = self._sec("a::1", "book_a", 1, "T1", "alpha", "sha_1")
        s2 = self._sec("a::2", "book_a", 2, "T2", "beta_text", "sha_2")
        emb1 = compute_or_load_embeddings([s1, s2], cache_npz_path=cache_path, embed_fn=fake_embed)
        self.assertEqual(emb1.shape, (2, 4))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 2)

        s3 = self._sec("b::1", "book_b", 1, "T3", "gamma_new", "sha_3")
        emb2 = compute_or_load_embeddings([s1, s2, s3], cache_npz_path=cache_path, embed_fn=fake_embed)
        self.assertEqual(emb2.shape, (3, 4))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[1]), 1)

    def test_build_cross_book_links_prefers_other_books_and_respects_threshold(self):
        import numpy as np
        from obsidian_semantics import build_cross_book_links

        sections = [
            self._sec("a::1", "book_a", 1, "A1", "fiqh", "h1"),
            self._sec("a::2", "book_a", 2, "A2", "fiqh2", "h2"),
            self._sec("b::1", "book_b", 1, "B1", "fiqh_match", "h3"),
            self._sec("b::2", "book_b", 2, "B2", "unrelated", "h4"),
        ]
        emb = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.14, 0.0],
                [0.95, 0.31, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        stems = {s.section_uid: f"note_{s.book_slug}_{s.section_index}" for s in sections}
        links = build_cross_book_links(sections, emb, stems, top_k=5, min_similarity=0.55)

        a1_targets = [lk.target_uid for lk in links["a::1"]]
        self.assertEqual(a1_targets, ["b::1"])
        self.assertNotIn("a::2", a1_targets)
        self.assertNotIn("b::2", a1_targets)

    def test_build_cross_book_links_single_book_falls_back_to_non_adjacent(self):
        import numpy as np
        from obsidian_semantics import build_cross_book_links

        sections = [
            self._sec(f"a::{i}", "book_a", i, f"Bab {i}", f"text {i}", f"h{i}") for i in range(1, 6)
        ]
        emb = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],  # adjacent to 0 -> must be skipped
                [0.0, 1.0],
                [0.95, 0.31],  # non-adjacent & high sim -> must match
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        stems = {s.section_uid: f"bab_{s.section_index}" for s in sections}
        links = build_cross_book_links(sections, emb, stems, top_k=3, min_similarity=0.55)
        self.assertEqual([lk.target_uid for lk in links["a::1"]], ["a::4"])

    def test_cluster_sections_into_themes_produces_clean_labels_for_arabic_and_latin(self):
        import numpy as np
        from obsidian_semantics import cluster_sections_into_themes

        sections = [
            self._sec("a::1", "book_a", 1, "أصول الفقه والقياس", "أصول الفقه والقياس الشرعي", "h1"),
            self._sec("b::1", "book_b", 1, "باب القياس والأصول", "بيان القياس في أصول الفقه", "h2"),
            self._sec("a::2", "book_a", 2, "Sejarah Peradaban Islam", "Sejarah peradaban dan ilmu pengetahuan", "h3"),
            self._sec("b::2", "book_b", 2, "Ilmu Sejarah Klasik", "Perkembangan sejarah peradaban klasik", "h4"),
        ]
        emb = np.array(
            [
                [1.0, 0.0],
                [0.98, 0.2],
                [0.0, 1.0],
                [0.15, 0.99],
            ],
            dtype=np.float32,
        )
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        themes = cluster_sections_into_themes(sections, emb, num_themes=2)
        self.assertEqual(len(themes), 2)
        all_members = {uid for t in themes for uid in t.member_uids}
        self.assertEqual(all_members, {"a::1", "b::1", "a::2", "b::2"})
        for t in themes:
            self.assertTrue(bool(t.label.strip()))
            self.assertTrue(bool(t.slug.strip()))


class TestObsidianRender(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _sample_books(self):
        from obsidian_ingest import BookDocument, SectionRecord

        s1 = SectionRecord(
            section_uid="kitab_a::0001",
            book_slug="kitab_a",
            book_title="كتاب الأصول",
            author="المؤلف أ",
            source_type="shamela",
            section_index=1,
            section_title="باب القياس",
            citations=["[ج 1 / ص 10]"],
            text="هذا نص أصلي في باب القياس [ج 1 / ص 10].",
            content_sha256="sha_a1",
        )
        s2 = SectionRecord(
            section_uid="kitab_b::0001",
            book_slug="kitab_b",
            book_title="كتاب الفروع",
            author="المؤلف ب",
            source_type="markdown",
            section_index=1,
            section_title="فصل الاجتهاد",
            citations=[],
            text="نص في فصل الاجتهاد والقياس.",
            content_sha256="sha_b1",
        )
        b1 = BookDocument("kitab_a", "كتاب الأصول", "المؤلف أ", "shamela", [s1])
        b2 = BookDocument("kitab_b", "كتاب الفروع", "المؤلف ب", "markdown", [s2])
        return [b1, b2]

    def test_render_new_vault_structure_canvas_and_valid_wikilinks(self):
        import re
        import zipfile
        from obsidian_render import render_vault
        from obsidian_semantics import RelatedLink, ThemeCluster

        books = self._sample_books()
        note_stems = {
            "kitab_a::0001": "kitab_a_01_باب_القياس",
            "kitab_b::0001": "kitab_b_01_فصل_الاجتهاد",
        }
        themes = [
            ThemeCluster(
                theme_id=1,
                label="باب القياس",
                slug="Tema_01_باب_القياس",
                member_uids=["kitab_a::0001", "kitab_b::0001"],
            )
        ]
        related = {
            "kitab_a::0001": [
                RelatedLink("kitab_b::0001", "kitab_b", note_stems["kitab_b::0001"], "فصل الاجتهاد", 0.87)
            ],
            "kitab_b::0001": [
                RelatedLink("kitab_a::0001", "kitab_a", note_stems["kitab_a::0001"], "باب القياس", 0.87)
            ],
        }
        vault_dir = self.tmp_path / "MyVault"
        zip_path = self.tmp_path / "MyVault.zip"
        stats = render_vault(
            vault_dir=vault_dir,
            vault_name="MyVault",
            books=books,
            themes=themes,
            related_links=related,
            note_stems=note_stems,
            rtl=True,
            export_zip_path=zip_path,
        )

        self.assertEqual(stats["book_count"], 2)
        self.assertEqual(stats["section_count"], 2)
        self.assertTrue((vault_dir / "00_Peta_Utama.md").exists())
        self.assertTrue((vault_dir / "00_Peta_Visual.canvas").exists())
        self.assertTrue((vault_dir / "01_Buku" / "kitab_a" / "_Peta_kitab_a.md").exists())
        self.assertTrue((vault_dir / "02_Peta_Tema" / "Tema_01_باب_القياس.md").exists())
        self.assertTrue((vault_dir / "03_Catatan_Saya" / "README.md").exists())
        self.assertTrue((vault_dir / ".obsidian" / "graph.json").exists())
        self.assertTrue((vault_dir / ".obsidian" / "snippets" / "colab-hub-rtl.css").exists())
        self.assertTrue((vault_dir / ".colab_hub" / "manifest.json").exists())
        self.assertTrue(zip_path.exists())
        with zipfile.ZipFile(zip_path, "r") as zf:
            self.assertIn("MyVault/00_Peta_Utama.md", zf.namelist())

        canvas = json.loads((vault_dir / "00_Peta_Visual.canvas").read_text(encoding="utf-8"))
        self.assertIn("nodes", canvas)
        self.assertIn("edges", canvas)
        self.assertGreaterEqual(len(canvas["nodes"]), 3)

        # Verify every [[wikilink]] in every generated .md resolves to an existing .md stem
        all_stems = {p.stem for p in vault_dir.rglob("*.md")}
        for md_file in vault_dir.rglob("*.md"):
            content = md_file.read_text(encoding="utf-8")
            for link in re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", content):
                self.assertIn(link, all_stems, f"Broken wikilink [[{link}]] in {md_file}")

    def test_update_mode_preserves_user_notes_and_avoids_personal_vault_collision(self):
        from obsidian_render import load_existing_vault_for_update, render_vault
        from obsidian_semantics import ThemeCluster

        existing = self.tmp_path / "PersonalVault"
        (existing / "03_Catatan_Saya").mkdir(parents=True)
        (existing / ".obsidian").mkdir(parents=True)
        (existing / "00_Peta_Utama.md").write_text("# My Personal Home\nDo not overwrite!", encoding="utf-8")
        (existing / "00_Peta_Visual.canvas").write_text('{"nodes":[],"edges":[]}', encoding="utf-8")
        (existing / "03_Catatan_Saya" / "ide.md").write_text("Catatan pribadi rahasia.", encoding="utf-8")
        (existing / ".obsidian" / "app.json").write_text('{"custom": true}', encoding="utf-8")

        existing_books, existing_npz, has_manifest = load_existing_vault_for_update(existing)
        self.assertEqual(existing_books, [])
        self.assertIsNone(existing_npz)
        self.assertFalse(has_manifest)

        books = self._sample_books()[:1]
        stems = {"kitab_a::0001": "kitab_a_01_باب_القياس"}
        themes = [ThemeCluster(1, "باب القياس", "Tema_01_باب_القياس", ["kitab_a::0001"])]
        out_vault = self.tmp_path / "UpdatedSnapshot"
        stats = render_vault(
            vault_dir=out_vault,
            vault_name="UpdatedSnapshot",
            books=books,
            themes=themes,
            related_links={"kitab_a::0001": []},
            note_stems=stems,
            rtl=True,
            existing_vault_dir=existing,
        )

        self.assertEqual(stats["home_map_name"], "00_Peta_Utama_ColabHub.md")
        self.assertEqual(stats["canvas_name"], "00_Peta_Visual_ColabHub.canvas")
        self.assertEqual((out_vault / "00_Peta_Utama.md").read_text(encoding="utf-8"), "# My Personal Home\nDo not overwrite!")
        self.assertTrue((out_vault / "00_Peta_Utama_ColabHub.md").exists())
        self.assertTrue((out_vault / "00_Peta_Visual_ColabHub.canvas").exists())
        self.assertEqual((out_vault / "03_Catatan_Saya" / "ide.md").read_text(encoding="utf-8"), "Catatan pribadi rahasia.")
        self.assertEqual((out_vault / ".obsidian" / "app.json").read_text(encoding="utf-8"), '{"custom": true}')
        # Source folder never mutated
        self.assertFalse((existing / "00_Peta_Utama_ColabHub.md").exists())

    def test_load_existing_vault_fails_fast_on_empty_dir(self):
        from obsidian_render import load_existing_vault_for_update

        empty = self.tmp_path / "EmptyVault"
        empty.mkdir()
        with self.assertRaises(ValueError):
            load_existing_vault_for_update(empty)


class TestObsidianVaultBuilderRecipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_ctx(self, params: Dict[str, Any]):
        from types import SimpleNamespace

        input_dir = self.tmp_path / "input"
        output_dir = self.tmp_path / "output"
        cache_dir = self.tmp_path / "cache"
        for d in (input_dir, output_dir, cache_dir):
            d.mkdir(parents=True, exist_ok=True)
        saved_cp: Dict[str, Any] = {}
        progress: List[Any] = []

        def save_cp(data):
            saved_cp.clear()
            saved_cp.update(data)

        def rep(pct, msg, level="info"):
            progress.append((pct, msg, level))

        drive_io = SimpleNamespace(
            drive_folder_ids={"root": "r", "outputs": "o", "cache": "ca", "corpora": "co"},
            resolve_and_download_input=MagicMock(),
            download_folder_recursive=MagicMock(),
            sync_cache_bundle=MagicMock(),
        )
        ctx = SimpleNamespace(
            job_id="job_obs_test",
            recipe="obsidian_vault_builder",
            params=params,
            input_dir=input_dir,
            output_dir=output_dir,
            cache_dir=cache_dir,
            drive_io=drive_io,
            tokens={},
            checkpoint={},
            cache_hf_to_drive=False,
            save_checkpoint=save_cp,
            report_progress=rep,
        )
        return ctx, saved_cp, progress

    def test_run_new_vault_end_to_end_with_multiple_inputs(self):
        import numpy as np
        from unittest.mock import patch
        import obsidian_vault_builder

        ctx, saved_cp, _ = self._make_ctx(
            {
                "vault_name": "Fiqh_Vault",
                "mode": "new",
                "additional_drive_inputs": ["outputs/extra_book"],
                "top_k_links": 3,
                "min_similarity": 0.5,
                "export_zip": True,
                "rtl": True,
            }
        )
        (ctx.input_dir / "book_a.md").write_text("# Kitab A\n\n## Bab 1\nTeks pertama tentang ushul fiqh.\n", encoding="utf-8")

        def fake_extra_dl(ref: str, dst: Path):
            dst.mkdir(parents=True, exist_ok=True)
            f = dst / "book_b.md"
            f.write_text("# Kitab B\n\n## Pasal 1\nTeks kedua tentang ushul fiqh.\n", encoding="utf-8")
            return [f]

        ctx.drive_io.resolve_and_download_input.side_effect = fake_extra_dl

        def fake_embed(texts: List[str]):
            return np.ones((len(texts), 4), dtype=np.float32)

        with patch("obsidian_vault_builder._build_embed_fn", return_value=fake_embed):
            obsidian_vault_builder.run(ctx)

        vault_out = ctx.output_dir / "Fiqh_Vault"
        self.assertTrue((vault_out / "00_Peta_Utama.md").exists())
        self.assertTrue((vault_out / "00_Peta_Visual.canvas").exists())
        self.assertTrue((ctx.output_dir / "Fiqh_Vault.zip").exists())
        self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())
        self.assertLessEqual((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").stat().st_size, 65_536)
        self.assertTrue((ctx.output_dir / "preview_chart.png").exists())
        self.assertLessEqual((ctx.output_dir / "preview_chart.png").stat().st_size, 1_500_000)
        self.assertEqual(saved_cp.get("book_count"), 2)

    def test_run_update_mode_downloads_existing_vault_and_merges(self):
        import numpy as np
        from unittest.mock import patch
        import obsidian_vault_builder

        ctx, saved_cp, _ = self._make_ctx(
            {
                "vault_name": "Fiqh_Vault_V2",
                "mode": "update",
                "existing_vault_drive_id": "fld_old_vault",
                "export_zip": False,
            }
        )
        (ctx.input_dir / "book_new.md").write_text("# Kitab Baru\n\n## Bab Baru\nPembahasan baru.\n", encoding="utf-8")

        def fake_existing_dl(ref: str, dst: Path, max_files: int = 5000):
            (dst / "01_Buku" / "kitab_lama").mkdir(parents=True, exist_ok=True)
            (dst / "03_Catatan_Saya").mkdir(parents=True, exist_ok=True)
            old_note = dst / "01_Buku" / "kitab_lama" / "kitab_lama_01_Bab_Lama.md"
            old_note.write_text(
                '---\ngenerated_by: "colab-hub"\nbook_slug: "kitab_lama"\nbook_title: "Kitab Lama"\nsection_index: 1\nsection_title: "Bab Lama"\nsource_hash: "oldsha"\n---\n\n# Bab Lama\n\nIsi kitab lama.\n',
                encoding="utf-8",
            )
            user_note = dst / "03_Catatan_Saya" / "catatan.md"
            user_note.write_text("Catatan penting saya.", encoding="utf-8")
            return [old_note, user_note]

        ctx.drive_io.download_folder_recursive.side_effect = fake_existing_dl

        def fake_embed(texts: List[str]):
            return np.ones((len(texts), 4), dtype=np.float32)

        with patch("obsidian_vault_builder._build_embed_fn", return_value=fake_embed):
            obsidian_vault_builder.run(ctx)

        vault_out = ctx.output_dir / "Fiqh_Vault_V2"
        self.assertEqual(saved_cp.get("book_count"), 2)
        self.assertEqual((vault_out / "03_Catatan_Saya" / "catatan.md").read_text(encoding="utf-8"), "Catatan penting saya.")
        self.assertFalse((ctx.output_dir / "Fiqh_Vault_V2.zip").exists())

    def test_run_update_mode_fails_fast_on_empty_existing_vault(self):
        import obsidian_vault_builder

        ctx, _, _ = self._make_ctx(
            {
                "mode": "update",
                "existing_vault_drive_id": "fld_empty",
            }
        )
        ctx.drive_io.download_folder_recursive.side_effect = lambda ref, dst, max_files=5000: (
            dst.mkdir(parents=True, exist_ok=True) or []
        )
        with self.assertRaises(ValueError):
            obsidian_vault_builder.run(ctx)


class TestReviewFixPass(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_f2_hf_token_cache_sync_and_venv_embedder(self):
        import os
        import numpy as np
        from unittest.mock import patch
        import obsidian_vault_builder

        helper = TestObsidianVaultBuilderRecipe()
        helper.tmp_path = self.tmp_path
        ctx, _, _ = helper._make_ctx({"vault_name": "V_HF", "mode": "new", "export_zip": False})
        ctx.tokens = {"hf_token": "hf_test_token_123456"}
        ctx.cache_hf_to_drive = True
        (ctx.input_dir / "b.md").write_text("# Book\n\n## Ch1\nHello world.\n", encoding="utf-8")

        def fake_embed(texts):
            return np.ones((len(texts), 4), dtype=np.float32)

        with patch("obsidian_vault_builder._build_embed_fn", return_value=fake_embed):
            obsidian_vault_builder.run(ctx)

        self.assertEqual(os.environ.get("HF_TOKEN"), "hf_test_token_123456")
        ctx.drive_io.sync_cache_bundle.assert_called_once()

    def test_f3_second_update_preserves_personal_canvas(self):
        from obsidian_ingest import BookDocument, SectionRecord
        from obsidian_render import load_existing_vault_for_update, render_vault
        from obsidian_semantics import ThemeCluster

        personal = self.tmp_path / "Personal"
        personal.mkdir()
        (personal / "00_Peta_Visual.canvas").write_text('{"nodes":[{"id":"mine"}],"edges":[]}', encoding="utf-8")
        (personal / "00_Peta_Utama.md").write_text("# Personal Home", encoding="utf-8")

        s1 = SectionRecord("b1::0001", "b1", "Book 1", "", "markdown", 1, "Bab 1", ["[ج 1 / ص 10]"], "Teks [ج 1 / ص 10]", "sha1")
        b1 = BookDocument("b1", "Book 1", "", "markdown", [s1])
        run1_dir = self.tmp_path / "Run1"
        render_vault(run1_dir, "V", [b1], [ThemeCluster(1, "Bab 1", "Tema_01_Bab_1", ["b1::0001"])], {"b1::0001": []}, {"b1::0001": "b1_01_Bab_1"}, existing_vault_dir=personal)

        # Second update on Run1 snapshot must STILL preserve personal 00_Peta_Visual.canvas!
        existing_books, _, has_manifest = load_existing_vault_for_update(run1_dir)
        self.assertTrue(has_manifest)
        run2_dir = self.tmp_path / "Run2"
        stats2 = render_vault(run2_dir, "V", existing_books, [ThemeCluster(1, "Bab 1", "Tema_01_Bab_1", ["b1::0001"])], {"b1::0001": []}, {"b1::0001": "b1_01_Bab_1"}, existing_vault_dir=run1_dir)
        self.assertEqual(stats2["canvas_name"], "00_Peta_Visual_ColabHub.canvas")
        self.assertEqual((run2_dir / "00_Peta_Visual.canvas").read_text(encoding="utf-8"), '{"nodes":[{"id":"mine"}],"edges":[]}')

    def test_f4_arabic_slug_and_note_stem_stay_under_255_utf8_bytes(self):
        from obsidian_ingest import BookDocument, SectionRecord, sanitize_obsidian_slug
        import obsidian_vault_builder

        long_ar_book = "كتاب_الفقه_الإسلامي_المقارن_" * 10
        long_ar_sec = "باب_بيان_الأحكام_الشرعية_والقياس_" * 10
        slug = sanitize_obsidian_slug(long_ar_book)
        self.assertLessEqual(len(slug.encode("utf-8")), 90)
        sec = SectionRecord("u1", slug, long_ar_book, "", "shamela", 1, long_ar_sec, [], "text", "sha")
        stems = obsidian_vault_builder._assign_note_stems([BookDocument(slug, long_ar_book, "", "shamela", [sec])])
        self.assertLessEqual(len((stems["u1"] + ".md").encode("utf-8")), 240)

    def test_f5_summary_uses_safe_utf8_truncation(self):
        from reporting import truncate_utf8_bytes
        import obsidian_vault_builder

        # Confirm module imports/uses truncate_utf8_bytes cleanly on Arabic text
        self.assertTrue(hasattr(obsidian_vault_builder, "truncate_utf8_bytes"))
        sample = ("ك" * 40000)
        truncated = truncate_utf8_bytes(sample, 65_536)
        self.assertLessEqual(len(truncated.encode("utf-8")), 65_536)

    def test_f6_update_roundtrip_does_not_duplicate_navigasi_or_drop_citations_or_grow_backslashes(self):
        from obsidian_ingest import BookDocument, SectionRecord
        from obsidian_render import load_existing_vault_for_update, render_vault
        from obsidian_semantics import ThemeCluster

        s1 = SectionRecord("b1::0001", "b1", 'Kitab "A" \\ 1', "Author", "shamela", 1, "Bab 1", ["[ج 1 / ص 10]"], "Isi asli [ج 1 / ص 10].", "sha1")
        b1 = BookDocument("b1", 'Kitab "A" \\ 1', "Author", "shamela", [s1])
        run1 = self.tmp_path / "R1"
        render_vault(run1, "V", [b1], [ThemeCluster(1, "Bab 1", "Tema_01_Bab_1", ["b1::0001"])], {"b1::0001": []}, {"b1::0001": "b1_01_Bab_1"})

        loaded_books, _, _ = load_existing_vault_for_update(run1)
        loaded_sec = loaded_books[0].sections[0]
        self.assertNotIn("> Navigasi:", loaded_sec.text)
        self.assertIn("[ج 1 / ص 10]", loaded_sec.citations)
        self.assertEqual(loaded_books[0].book_title, 'Kitab "A" \\ 1')

    def test_f7_shamela_jsonl_and_md_in_same_dir_not_duplicated(self):
        from obsidian_ingest import ingest_sources

        d = self.tmp_path / "shamela_out"
        d.mkdir()
        (d / "corpus.jsonl").write_text(
            json.dumps({"book_id": "101", "title": "الرسالة", "author": "الشافعي", "juz": 1, "page": 1, "text": "نص الرسالة"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (d / "book_101.md").write_text('---\nbook_id: "101"\ntitle: "الرسالة"\n---\n\n# الرسالة\nنص الرسالة\n', encoding="utf-8")
        books = ingest_sources([d])
        self.assertEqual(len(books), 1)

    def test_f8_resolve_and_download_input_accepts_drive_urls(self):
        dio = _make_mock_drive_io()
        dio.get_file_meta = MagicMock(return_value={"id": "file_xyz", "name": "doc.md", "mimeType": "text/markdown"})
        dio.download_file = MagicMock(side_effect=lambda fid, dst: (dst.parent.mkdir(parents=True, exist_ok=True), dst.write_text("ok"), dst)[2])
        out = dio.resolve_and_download_input("https://drive.google.com/file/d/file_xyz/view?usp=sharing", self.tmp_path / "dl")
        self.assertEqual(len(out), 1)
        dio.get_file_meta.assert_called_with("file_xyz")

    def test_f9_embeddings_cache_invalidates_on_model_mismatch(self):
        import numpy as np
        from obsidian_ingest import SectionRecord
        from obsidian_semantics import compute_or_load_embeddings

        s1 = SectionRecord("a::1", "a", "A", "", "md", 1, "T", [], "hello", "sha_a")
        cache = self.tmp_path / "emb.npz"
        compute_or_load_embeddings([s1], model_name="model_v1", cache_npz_path=cache, embed_fn=lambda ts: np.ones((len(ts), 4), dtype=np.float32))
        calls = []
        emb2 = compute_or_load_embeddings(
            [s1],
            model_name="model_v2",
            cache_npz_path=cache,
            embed_fn=lambda ts: (calls.append(ts), np.ones((len(ts), 8), dtype=np.float32))[1],
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(emb2.shape, (1, 8))

    def test_f10_download_folder_recursive_raises_on_max_files_exceeded(self):
        dio = _make_mock_drive_io()
        dio.get_file_meta = MagicMock(return_value={"id": "fld_big", "name": "Big", "mimeType": "application/vnd.google-apps.folder"})
        dio._list_all_children = MagicMock(
            return_value=[
                {"id": f"f{i}", "name": f"note_{i}.md", "mimeType": "text/markdown"} for i in range(5)
            ]
        )
        dio.download_file = MagicMock(side_effect=lambda fid, dst: (dst.parent.mkdir(parents=True, exist_ok=True), dst.write_text("x"), dst)[2])
        with self.assertRaises(RuntimeError):
            dio.download_folder_recursive("fld_big", self.tmp_path / "big_dl", max_files=2)

    def test_f11_wikilink_alias_sanitized_and_ocr_page_marker_split(self):
        from obsidian_ingest import BookDocument, SectionRecord, ingest_sources
        from obsidian_render import render_vault
        from obsidian_semantics import ThemeCluster

        d = self.tmp_path / "ocr_pages"
        d.mkdir()
        (d / "scan.md").write_text("## Page 1\nHalaman satu.\n\n## Page 2\nHalaman dua.\n", encoding="utf-8")
        books = ingest_sources([d], split_strategy="pages")
        self.assertEqual(len(books[0].sections), 2)

        s1 = SectionRecord("b::1", "b", "Book | [Special]", "", "md", 1, "Sec | [1]", [], "Body", "sha")
        out = self.tmp_path / "alias_vault"
        render_vault(out, "V", [BookDocument("b", "Book | [Special]", "", "md", [s1])], [ThemeCluster(1, "Theme | [A]", "Tema_01_A", ["b::1"])], {"b::1": []}, {"b::1": "b_01_Sec"})
        home = (out / "00_Peta_Utama.md").read_text(encoding="utf-8")
        self.assertNotIn("|Book | [Special]]]", home)
        self.assertNotIn("|Theme | [A]]]", home)


if __name__ == "__main__":
    unittest.main()
