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

    def test_download_file_resumes_from_part_with_http_range_206(self) -> None:
        dio = _make_drive_io()
        captured_headers: list[dict[str, str]] = []

        class _Range206Response(_ChunkedResponse):
            def __init__(self, chunks: list[bytes], total_len: int, start: int):
                super().__init__(chunks, status=206)
                self.headers = {"Content-Range": f"bytes {start}-{total_len - 1}/{total_len}"}

        def fake_urlopen(req, timeout=60):
            captured_headers.append(dict(req.headers))
            return _Range206Response([b"WORLD!"], total_len=11, start=5)

        with tempfile.TemporaryDirectory() as td:
            part = Path(td) / ".bge-m3.tar.zst.part"
            part.write_bytes(b"HELLO")
            dst = Path(td) / "bge-m3.tar.zst"
            with patch("drive_io.urllib.request.urlopen", side_effect=fake_urlopen):
                out = dio.download_file(
                    "file_range",
                    dst,
                    part_path=part,
                    expected_total_bytes=11,
                    chunk_size=65536,
                )

            self.assertEqual(out, dst)
            self.assertEqual(dst.read_bytes(), b"HELLOWORLD!")
            self.assertEqual(captured_headers[0].get("Range"), "bytes=5-")
            self.assertFalse(part.exists())

    def test_extract_archive_uses_streaming_zstd_pipe(self) -> None:
        dio = _make_drive_io()
        spawned_cmds: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd):
                self.cmd = cmd
                self.stdout = io.BytesIO(b"tar-stream")
                self.returncode = 0

            def communicate(self):
                return b"", b""

        def fake_popen(cmd, **kwargs):
            spawned_cmds.append(list(cmd))
            return _FakeProc(cmd)

        with tempfile.TemporaryDirectory() as td:
            arch = Path(td) / "bge-m3.tar.zst"
            arch.write_bytes(b"zstd-dummy")
            dst = Path(td) / "hf"
            with patch("drive_io.subprocess.Popen", side_effect=fake_popen):
                dio._extract_archive(arch, dst)

        self.assertEqual(len(spawned_cmds), 2)
        self.assertEqual(spawned_cmds[0][:2], ["zstd", "-dc"])
        self.assertEqual(spawned_cmds[1][:3], ["tar", "-xf", "-"])

    def test_hf_model_bundle_name_and_isolated_model_upload(self) -> None:
        from drive_io import hf_model_bundle_name  # type: ignore[import-not-found]

        self.assertEqual(hf_model_bundle_name("BAAI/bge-m3"), "bge-m3")
        self.assertEqual(
            hf_model_bundle_name("CAMeL-Lab/bert-base-arabic-camelbert-ca"), "camelbert-ca"
        )
        self.assertEqual(hf_model_bundle_name("BAAI/bge-reranker-v2-m3"), "bge-reranker-v2-m3")

        dio = _make_drive_io()
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "hf"
            bge_dir = hf_dir / "hub" / "models--BAAI--bge-m3"
            camel_dir = hf_dir / "hub" / "models--CAMeL-Lab--bert-base-arabic-camelbert-ca"
            bge_dir.mkdir(parents=True)
            camel_dir.mkdir(parents=True)
            (bge_dir / "model.bin").write_bytes(b"bge-weights")
            (camel_dir / "model.bin").write_bytes(b"camel-weights")

            captured_include: list[object] = []

            def fake_upload_atomic(bundle_name, src_dir, **kwargs):
                captured_include.append((bundle_name, kwargs.get("include_paths")))
                return "file_bge"

            with patch.object(dio, "upload_cache_bundle_atomic", side_effect=fake_upload_atomic):
                fid = dio.upload_hf_model_cache_atomic("BAAI/bge-m3", hf_dir)

            self.assertEqual(fid, "file_bge")
            self.assertEqual(captured_include, [("bge-m3", ["hub/models--BAAI--bge-m3"])])

    def test_sync_cache_bundle_emits_ready_marker_progress_hb_and_preserves_remote_on_stall(self) -> None:
        import hashlib
        import tarfile

        dio = _make_drive_io()
        dio.use_zstd = False

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "weights.bin").write_bytes(b"model-payload-123")
            arch = root / "bge-m3.tar.gz"
            with tarfile.open(arch, "w:gz") as tf:
                tf.add(src / "weights.bin", arcname="weights.bin")
            arch_bytes = arch.read_bytes()
            sha = hashlib.sha256(arch_bytes).hexdigest()

            dio.list_files = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {
                    "id": "f_bge",
                    "name": "bge-m3.tar.gz",
                    "size": str(len(arch_bytes)),
                    "appProperties": {"sha256": sha},
                }
            ]
            deleted: list[str] = []
            dio.delete_file = lambda fid: deleted.append(fid)  # type: ignore[method-assign]

            hb_events: list[dict] = []

            def fake_urlopen(_req, timeout=60):
                return _ChunkedResponse([arch_bytes[:8], arch_bytes[8:]])

            dst = root / "dst_hf"
            with patch("drive_io.urllib.request.urlopen", side_effect=fake_urlopen):
                ok = dio.sync_cache_bundle(
                    "bge-m3",
                    dst,
                    on_heartbeat=lambda p: hb_events.append(p),
                    heartbeat_interval_sec=0.05,
                )

            self.assertTrue(ok)
            self.assertTrue((dst / ".colab_hub_cache_bge-m3.ready").exists())
            self.assertEqual((dst / "weights.bin").read_bytes(), b"model-payload-123")
            self.assertTrue(dio.sync_cache_bundle("bge-m3", dst))
            self.assertEqual(dio.cache_events[-1]["status"], "cache_hit_local")

            # Transient stall/TimeoutError must NOT delete valid remote Drive archive
            dst2 = root / "dst_stall"
            with patch("drive_io.urllib.request.urlopen", side_effect=TimeoutError("stalled")), patch(
                "drive_io.time.sleep"
            ):
                ok_stall = dio.sync_cache_bundle("bge-m3", dst2, heartbeat_interval_sec=0.05)
            self.assertFalse(ok_stall)
            self.assertEqual(deleted, [])


if __name__ == "__main__":
    unittest.main()
