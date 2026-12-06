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


if __name__ == "__main__":
    unittest.main()
