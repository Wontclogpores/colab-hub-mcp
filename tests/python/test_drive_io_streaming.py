"""Unit tests for streaming DriveIO.download_file (prevents OOM on large .tar.zst bundles)."""

from __future__ import annotations

import http.client
import io
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(ROOT / "runner"))

from drive_io import DriveIO  # type: ignore[import-not-found]


class _ChunkedResponse:
    """Fake HTTP response that enforces bounded chunked reads (fails if full read() is called)."""

    def __init__(self, chunks: list[bytes], status: int = 200, fail_after: int | None = None):
        self._chunks = list(chunks)
        self.status = status
        self._fail_after = fail_after
        self.read_sizes: list[int | None] = []
        self._reads = 0

    def __enter__(self) -> "_ChunkedResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def read(self, amt: int | None = None) -> bytes:
        self.read_sizes.append(amt)
        if amt is None or amt <= 0:
            raise AssertionError("Unbounded resp.read() called; download_file must stream in fixed chunks")
        if self._fail_after is not None and self._reads >= self._fail_after:
            raise http.client.IncompleteRead(b"partial", expected=1024)
        self._reads += 1
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


def _make_drive_io() -> DriveIO:
    dio = DriveIO(
        worker_base_url="https://example.workers.dev",
        job_id="job_test",
        job_secret="sec_test",
        drive_folder_ids={"cache": "folder_cache"},
    )
    dio.ensure_token = lambda force_refresh=False: "tok_refreshed" if force_refresh else "tok_initial"  # type: ignore[method-assign]
    return dio


class TestDriveIOStreamingDownload(unittest.TestCase):
    def test_download_file_streams_in_chunks_atomically(self) -> None:
        dio = _make_drive_io()
        chunks = [b"A" * 65536, b"B" * 65536, b"C" * 1234]
        fake_resp = _ChunkedResponse(chunks)

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lab_meja_a_hf.tar.zst"
            with patch("drive_io.urllib.request.urlopen", return_value=fake_resp):
                out = dio.download_file("file_123", dst, chunk_size=65536)

            self.assertEqual(out, dst)
            self.assertEqual(dst.read_bytes(), b"".join(chunks))
            self.assertTrue(all(sz == 65536 for sz in fake_resp.read_sizes))
            # No leftover .part files
            self.assertEqual([p.name for p in Path(td).iterdir()], ["lab_meja_a_hf.tar.zst"])

    def test_download_file_retries_on_401_with_token_refresh(self) -> None:
        dio = _make_drive_io()
        refresh_flags: list[bool] = []

        def fake_ensure_token(force_refresh: bool = False) -> str:
            refresh_flags.append(force_refresh)
            return "tok_refreshed" if force_refresh else "tok_expired"

        dio.ensure_token = fake_ensure_token  # type: ignore[method-assign]
        err_401 = urllib.error.HTTPError(
            url="https://www.googleapis.com/drive/v3/files/f1?alt=media",
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"unauthorized"),
        )
        ok_resp = _ChunkedResponse([b"hello ", b"world"])

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "out.bin"
            with patch("drive_io.urllib.request.urlopen", side_effect=[err_401, ok_resp]):
                dio.download_file("f1", dst, chunk_size=65536)

            self.assertEqual(dst.read_bytes(), b"hello world")
            self.assertEqual(refresh_flags, [False, True])

    def test_download_file_retries_on_incomplete_read_and_cleans_part_file(self) -> None:
        dio = _make_drive_io()
        broken_resp = _ChunkedResponse([b"chunk1", b"chunk2"], fail_after=1)
        ok_resp = _ChunkedResponse([b"full-payload"])

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "archive.tar.zst"
            with patch("drive_io.urllib.request.urlopen", side_effect=[broken_resp, ok_resp]), patch(
                "drive_io.time.sleep"
            ):
                dio.download_file("f2", dst, chunk_size=65536)

            self.assertEqual(dst.read_bytes(), b"full-payload")
            self.assertEqual([p.name for p in Path(td).iterdir()], ["archive.tar.zst"])

    def test_download_file_404_raises_and_leaves_no_part_file(self) -> None:
        dio = _make_drive_io()
        err_404 = urllib.error.HTTPError(
            url="https://www.googleapis.com/drive/v3/files/missing?alt=media",
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"not found"),
        )

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "missing.bin"
            with patch("drive_io.urllib.request.urlopen", side_effect=err_404):
                with self.assertRaises(RuntimeError) as ctx:
                    dio.download_file("missing", dst, chunk_size=65536)

            self.assertIn("HTTP 404", str(ctx.exception))
            self.assertEqual(list(Path(td).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
