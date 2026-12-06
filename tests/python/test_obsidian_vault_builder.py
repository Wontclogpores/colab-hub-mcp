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


if __name__ == "__main__":
    unittest.main()
