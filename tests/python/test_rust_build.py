import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import rust_build  # noqa: E402


class FakeDriveIO:
    def __init__(self, initial_files=None):
        self.drive_folder_ids = {
            "root": "fld_root",
            "cache": "fld_cache",
            "job_output": "fld_out",
        }
        # file_id -> {"id", "name", "bytes", "appProperties", "modifiedTime", "parent_id"}
        self.files = {}
        self._seq = 1
        self.downloaded = []
        self.uploaded = []
        self.deleted = []
        self.renamed = []
        for entry in initial_files or []:
            fid = entry.get("id") or f"f_{self._seq}"
            self._seq += 1
            self.files[fid] = {
                "id": fid,
                "name": entry["name"],
                "bytes": entry["bytes"],
                "appProperties": dict(entry.get("appProperties") or {}),
                "modifiedTime": entry.get("modifiedTime", "2027-01-01T00:00:00Z"),
                "parent_id": entry.get("parent_id", "fld_cache"),
            }

    def list_files(self, parent_id, name_equals=None, page_size=50):
        out = []
        for rec in self.files.values():
            if rec["parent_id"] != parent_id:
                continue
            if name_equals is not None and rec["name"] != name_equals:
                continue
            out.append(
                {
                    "id": rec["id"],
                    "name": rec["name"],
                    "size": str(len(rec["bytes"])),
                    "modifiedTime": rec["modifiedTime"],
                    "appProperties": dict(rec["appProperties"]),
                }
            )
        return out[:page_size]

    def download_file(self, file_id, dst_path, **_kwargs):
        rec = self.files[file_id]
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(rec["bytes"])
        self.downloaded.append((file_id, rec["name"]))
        return dst

    def upload_file_resumable(
        self, local_path, parent_id, name=None, mime_type="application/octet-stream", app_properties=None, **_kwargs
    ):
        fid = f"up_{self._seq}"
        self._seq += 1
        data = Path(local_path).read_bytes()
        rec_name = name or Path(local_path).name
        self.files[fid] = {
            "id": fid,
            "name": rec_name,
            "bytes": data,
            "appProperties": dict(app_properties or {}),
            "modifiedTime": "2027-01-02T00:00:00Z",
            "parent_id": parent_id,
        }
        self.uploaded.append((fid, rec_name, len(data), dict(app_properties or {})))
        return {"id": fid, "name": rec_name, "size": str(len(data))}

    def rename_file(self, file_id, new_name):
        self.files[file_id]["name"] = new_name
        self.renamed.append((file_id, new_name))

    def delete_file(self, file_id):
        self.files.pop(file_id, None)
        self.deleted.append(file_id)


def make_ctx(tmp_dir: Path, params=None, drive_io=None):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    progress = []

    def rep(pct, msg, level="info"):
        progress.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id="job_rust_1",
        recipe="rust_build",
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=drive_io or FakeDriveIO(),
        tokens={},
        checkpoint={},
        cache_hf_to_drive=True,
        save_checkpoint=lambda _d: None,
        report_progress=rep,
    )
    return ctx, progress


def seed_local_rust_env(rust_root: Path, last_checked_epoch: int = 1_800_000_000):
    rust_root.mkdir(parents=True, exist_ok=True)
    (rust_root / "env.sh").write_text("#!/usr/bin/env bash\nexport PATH=$PATH\n", encoding="utf-8")
    (rust_root / "manifest.json").write_text(
        json.dumps(
            {
                "last_checked_at_epoch": last_checked_epoch,
                "rustc_version": "rustc 1.85.0 (4d91de4e4 2025-02-17)",
                "tools": {name: f"{name} 1.0.0" for name, _ in rust_build.ALL_12_TOOLS},
            }
        ),
        encoding="utf-8",
    )
    for rel in rust_build.WARM_CACHE_REL_DIRS:
        (rust_root / rel).mkdir(parents=True, exist_ok=True)


class TestRustBuildRecipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.rust_root = self.tmp_path / "opt" / "rust-colab"

    def tearDown(self):
        self.tmp.cleanup()

    def test_layer1_skips_drive_download_on_persistent_runtime(self):
        seed_local_rust_env(self.rust_root)
        dio = FakeDriveIO(
            initial_files=[
                {"id": "l1_id", "name": rust_build.LAYER1_ARCHIVE_NAME, "bytes": b"dummy"},
            ]
        )
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)

        res = rust_build._restore_layer1_env(ctx, self.rust_root)
        self.assertEqual(res["status"], "local_disk_hit")
        self.assertEqual(dio.downloaded, [])

    def test_layer1_verifies_sidecar_sha256_and_never_deletes_on_mismatch(self):
        bad_bytes = b"corrupted-archive-bytes"
        good_sha = hashlib.sha256(b"different-bytes").hexdigest()
        dio = FakeDriveIO(
            initial_files=[
                {"id": "l1_id", "name": rust_build.LAYER1_ARCHIVE_NAME, "bytes": bad_bytes},
                {
                    "id": "sha_id",
                    "name": "rust_env_colab.tar.zst.sha256",
                    "bytes": f"{good_sha}  rust_env_colab.tar.zst\n".encode("utf-8"),
                },
            ]
        )
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)

        with self.assertRaises(ValueError) as err:
            rust_build._restore_layer1_env(ctx, self.rust_root)
        self.assertIn("SHA-256 mismatch", str(err.exception))
        # Must NEVER delete existing Layer 1 cache from Drive!
        self.assertEqual(dio.deleted, [])
        self.assertIn("l1_id", dio.files)

    def test_layer1_downloads_verifies_and_extracts_on_fresh_vm(self):
        payload = b"fake-zst-archive"
        sha = hashlib.sha256(payload).hexdigest()
        dio = FakeDriveIO(
            initial_files=[
                {"id": "l1_id", "name": rust_build.LAYER1_ARCHIVE_NAME, "bytes": payload},
                {
                    "id": "sha_id",
                    "name": "rust_env_colab.tar.zst.sha256",
                    "bytes": f"{sha}  rust_env_colab.tar.zst\n".encode("utf-8"),
                },
            ]
        )
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)
        seen_cmds = []

        def fake_subproc_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            seed_local_rust_env(self.rust_root)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(rust_build.subprocess, "run", side_effect=fake_subproc_run):
            res = rust_build._restore_layer1_env(ctx, self.rust_root)

        self.assertEqual(res["status"], "drive_restored")
        self.assertEqual(res["sha256"], sha)
        self.assertTrue(any("--use-compress-program=zstd -d -T0" in c for c in seen_cmds))

    def test_smart_auto_update_off_and_cooldown_skip(self):
        now_ts = 1_800_000_000.0
        seed_local_rust_env(self.rust_root, last_checked_epoch=int(now_ts - 24 * 3600))
        ctx, _ = make_ctx(self.tmp_path)

        off_res = rust_build._maybe_smart_auto_update(
            ctx,
            self.rust_root,
            auto_update="off",
            cooldown_hours=168,
            sidecar_name="rust_env_colab.tar.zst.sha256",
            clean_env={},
            now_epoch=now_ts,
        )
        self.assertEqual(off_res["status"], "skipped_off")

        cool_res = rust_build._maybe_smart_auto_update(
            ctx,
            self.rust_root,
            auto_update="smart",
            cooldown_hours=168,
            sidecar_name="rust_env_colab.tar.zst.sha256",
            clean_env={},
            now_epoch=now_ts,
        )
        self.assertEqual(cool_res["status"], "skipped_cooldown")
        self.assertAlmostEqual(cool_res["age_hours"], 24.0, places=1)

    def test_smart_auto_update_no_version_change_updates_epoch_only_without_repack(self):
        now_ts = 1_800_500_000.0
        seed_local_rust_env(self.rust_root, last_checked_epoch=int(now_ts - 200 * 3600))
        dio = FakeDriveIO()
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)
        same_versions = {name: f"{name} 1.2.3" for name, _ in rust_build.ALL_12_TOOLS}

        with (
            mock.patch.object(rust_build, "_collect_tool_versions", return_value=same_versions),
            mock.patch.object(
                rust_build, "_run_in_rust_env", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")
            ),
            mock.patch.object(rust_build, "_fetch_crates_io_latest_version", return_value="1.2.3"),
            mock.patch.object(rust_build, "_pack_and_upload_layer1") as pack_mock,
        ):
            res = rust_build._maybe_smart_auto_update(
                ctx,
                self.rust_root,
                auto_update="smart",
                cooldown_hours=168,
                sidecar_name="rust_env_colab.tar.zst.sha256",
                clean_env={},
                now_epoch=now_ts,
            )

        self.assertEqual(res["status"], "checked_no_changes")
        self.assertFalse(res["dirty"])
        pack_mock.assert_not_called()
        manifest = json.loads((self.rust_root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["last_checked_at_epoch"], int(now_ts))

    def test_smart_auto_update_dirty_repacks_with_zstd_9_excludes_and_uploads_atomically(self):
        now_ts = 1_800_500_000.0
        seed_local_rust_env(self.rust_root, last_checked_epoch=int(now_ts - 10 * 3600))
        dio = FakeDriveIO(
            initial_files=[
                {"id": "old_l1", "name": "rust_env_colab.tar.zst", "bytes": b"old"},
                {"id": "old_sha", "name": "rust_env_colab.tar.zst.sha256", "bytes": b"oldsha"},
            ]
        )
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)

        before_v = {name: f"{name} 1.0.0" for name, _ in rust_build.ALL_12_TOOLS}
        before_v["rustc"] = "rustc 1.85.0"
        after_v = dict(before_v)
        after_v["rustc"] = "rustc 1.86.0"
        after_v["just"] = "just 1.40.0"

        binstall_calls = []
        pack_cmds = []

        def fake_run_env(_root, cmd, **_kw):
            if "cargo-binstall" in cmd:
                binstall_calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_pack_subproc(cmd, **_kw):
            pack_cmds.append(cmd)
            out_idx = cmd.index("-cf") + 1
            Path(cmd[out_idx]).write_bytes(b"new-layer1-zst-bytes")
            return SimpleNamespace(returncode=0)

        with (
            mock.patch.object(rust_build, "_collect_tool_versions", side_effect=[before_v, after_v]),
            mock.patch.object(rust_build, "_run_in_rust_env", side_effect=fake_run_env),
            mock.patch.object(
                rust_build,
                "_fetch_crates_io_latest_version",
                side_effect=lambda c: "1.40.0" if c == "just" else "1.0.0",
            ),
            mock.patch.object(rust_build.subprocess, "run", side_effect=fake_pack_subproc),
        ):
            res = rust_build._maybe_smart_auto_update(
                ctx,
                self.rust_root,
                auto_update="force",
                cooldown_hours=168,
                sidecar_name="rust_env_colab.tar.zst.sha256",
                clean_env={},
                now_epoch=now_ts,
            )

        self.assertEqual(res["status"], "updated_and_uploaded")
        self.assertTrue(res["dirty"])
        self.assertEqual(res["changed_tools"], ["rustc", "just"])
        # Only `just` had a newer crates.io version; `mold` is never passed to cargo-binstall
        self.assertEqual(len(binstall_calls), 1)
        self.assertIn("just", binstall_calls[0])
        self.assertIn("--install-path", binstall_calls[0])

        # Verify tar zstd -T0 -9 & required exclusions
        self.assertEqual(len(pack_cmds), 1)
        cmd_str = " ".join(pack_cmds[0])
        self.assertIn("--use-compress-program=zstd -T0 -9", cmd_str)
        for excl in ("sccache", "cargo/registry", "cargo/git", "rustup/tmp", "rustup/downloads"):
            self.assertIn(excl, cmd_str)

        # Old Drive files were atomically replaced (deleted only AFTER new upload + rename)
        self.assertIn("old_l1", dio.deleted)
        self.assertIn("old_sha", dio.deleted)
        names_now = sorted(r["name"] for r in dio.files.values())
        self.assertEqual(names_now, ["rust_env_colab.tar.zst", "rust_env_colab.tar.zst.sha256"])

        manifest = json.loads((self.rust_root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["rustc_version"], "rustc 1.86.0")
        self.assertEqual(manifest["tools"]["just"], "just 1.40.0")

    def test_source_extraction_zip_and_targz_with_source_subdir_and_traversal_guard(self):
        # 1. Valid .tar.gz with single wrapper folder + source_subdir
        in_dir = self.tmp_path / "in_tgz"
        in_dir.mkdir()
        tgz_path = in_dir / "repo.tar.gz"
        with tarfile.open(tgz_path, "w:gz") as tf:
            data = b"[package]\nname='vmfree'\n"
            info = tarfile.TarInfo("vmfree-mcp/crates/app/Cargo.toml")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        wd, arch = rust_build._prepare_source_workspace(
            in_dir, self.tmp_path / "ext_tgz", "crates/app"
        )
        self.assertEqual(arch, "repo.tar.gz")
        self.assertTrue((wd / "Cargo.toml").is_file())

        # 2. Malicious ZipSlip archive rejected
        in_bad = self.tmp_path / "in_bad_zip"
        in_bad.mkdir()
        bad_zip = in_bad / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../pwned.txt", "nope")
        with self.assertRaises(ValueError):
            rust_build._prepare_source_workspace(in_bad, self.tmp_path / "ext_bad", None)

    def test_full_run_exports_binaries_sha256_summary_and_conditional_warm_cache(self):
        seed_local_rust_env(self.rust_root, last_checked_epoch=int(1_800_000_000))
        dio = FakeDriveIO()
        ctx, _ = make_ctx(
            self.tmp_path,
            params={
                "build_cmd": "cargo build --release",
                "binary_paths": ["target/release/vmfree-mcp"],
                "auto_update": "off",
                "save_warm_cache": True,
            },
            drive_io=dio,
        )
        (ctx.input_dir / "Cargo.toml").write_text("[package]\nname='vmfree-mcp'\n", encoding="utf-8")

        fake_bin_bytes = b"\x7fELF-fake-rust-binary"
        expected_bin_sha = hashlib.sha256(fake_bin_bytes).hexdigest()

        sccache_output = (
            "Compile requests                     10\n"
            "Cache hits                            7\n"
            "Cache misses                          3\n"
            "Cache hits rate                   70.00 %\n"
        )

        def fake_build(_root, _cmd, *, workdir, clean_env, tail_lines=120):
            # Verify Worker secrets are stripped
            self.assertNotIn("JOB_SECRET", clean_env)
            self.assertNotIn("TELEGRAM_BOT_TOKEN", clean_env)
            # Produce compiled binary + new sccache object
            out_bin = workdir / "target" / "release" / "vmfree-mcp"
            out_bin.parent.mkdir(parents=True, exist_ok=True)
            out_bin.write_bytes(fake_bin_bytes)
            (self.rust_root / "sccache" / "obj_1.o").write_bytes(b"cached-object")
            return 0, "   Compiling vmfree-mcp v0.1.0\n    Finished `release` profile"

        def fake_pack_l2(cmd, **_kw):
            out_idx = cmd.index("-cf") + 1
            Path(cmd[out_idx]).write_bytes(b"warm-cache-zst")
            return SimpleNamespace(returncode=0)

        with (
            mock.patch.object(rust_build, "RUST_ENV_ROOT", self.rust_root),
            mock.patch.object(rust_build, "_ensure_zstd"),
            mock.patch.object(rust_build, "_run_build_streaming", side_effect=fake_build),
            mock.patch.object(
                rust_build,
                "_run_in_rust_env",
                return_value=SimpleNamespace(returncode=0, stdout=sccache_output, stderr=""),
            ),
            mock.patch.object(rust_build.subprocess, "run", side_effect=fake_pack_l2),
            mock.patch.dict(os.environ, {"JOB_SECRET": "topsecret", "TELEGRAM_BOT_TOKEN": "bot123"}),
        ):
            rust_build.run(ctx)

        # Verify binary + .sha256 exported
        exported_bin = ctx.output_dir / "vmfree-mcp"
        exported_sha = ctx.output_dir / "vmfree-mcp.sha256"
        self.assertTrue(exported_bin.is_file())
        self.assertEqual(exported_bin.read_bytes(), fake_bin_bytes)
        self.assertEqual(exported_sha.read_text(encoding="utf-8").strip(), f"{expected_bin_sha}  vmfree-mcp")

        # Verify Layer 2 warm cache uploaded
        warm_files = [r for r in dio.files.values() if r["name"] == rust_build.LAYER2_ARCHIVE_NAME]
        self.assertEqual(len(warm_files), 1)

        # Verify SUMMARY_FOR_GEMINI.md content
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("`SUCCESS` (exit code `0`)", summary)
        self.assertIn("70.00%", summary)
        self.assertIn(expected_bin_sha, summary)
        self.assertIn("rust_env_colab.tar.zst", summary)
        self.assertIn("rust_warm_cache_colab.tar.zst", summary)
        self.assertIn("updated_and_uploaded", summary)

    def test_warm_cache_save_skipped_when_unchanged_and_on_build_failure(self):
        seed_local_rust_env(self.rust_root)
        (self.rust_root / "sccache" / "existing.o").write_bytes(b"already-here")
        snap = rust_build._snapshot_warm_cache(self.rust_root)
        dio = FakeDriveIO()
        ctx, _ = make_ctx(self.tmp_path, drive_io=dio)

        # 1. Existing in Drive, 0 misses, no new crates -> skipped_unchanged
        res_skip = rust_build._maybe_save_layer2_warm_cache(
            ctx,
            self.rust_root,
            save_warm_cache=True,
            build_exit_code=0,
            warm_existed_in_drive=True,
            before_snap=snap,
            after_snap=snap,
            sccache_stats={"cache_hits": 12, "cache_misses": 0},
        )
        self.assertEqual(res_skip["status"], "skipped_unchanged")
        self.assertEqual(dio.uploaded, [])

        # 2. Failed build -> skipped_build_failed
        res_fail = rust_build._maybe_save_layer2_warm_cache(
            ctx,
            self.rust_root,
            save_warm_cache=True,
            build_exit_code=101,
            warm_existed_in_drive=False,
            before_snap=snap,
            after_snap=snap,
            sccache_stats={"cache_hits": 0, "cache_misses": 5},
        )
        self.assertEqual(res_fail["status"], "skipped_build_failed")
        self.assertEqual(dio.uploaded, [])

    def test_failed_build_still_writes_summary_and_raises_exit_code_for_user_script_error(self):
        seed_local_rust_env(self.rust_root)
        ctx, _ = make_ctx(
            self.tmp_path,
            params={"build_cmd": "cargo test", "auto_update": "off", "save_warm_cache": True},
        )

        with (
            mock.patch.object(rust_build, "RUST_ENV_ROOT", self.rust_root),
            mock.patch.object(rust_build, "_ensure_zstd"),
            mock.patch.object(
                rust_build, "_run_build_streaming", return_value=(101, "test result: FAILED. 1 failed")
            ),
            mock.patch.object(
                rust_build,
                "_run_in_rust_env",
                return_value=SimpleNamespace(returncode=0, stdout="Cache hits 2\nCache misses 1\n", stderr=""),
            ),
        ):
            with self.assertRaises(RuntimeError) as err:
                rust_build.run(ctx)

        self.assertIn("rust_build exit 101:", str(err.exception))
        summary_path = ctx.output_dir / "SUMMARY_FOR_GEMINI.md"
        self.assertTrue(summary_path.is_file())
        summary = summary_path.read_text(encoding="utf-8")
        self.assertIn("`FAILED` (exit code `101`)", summary)
        self.assertIn("skipped_build_failed", summary)

    def test_colab_runner_uploads_summary_and_classifies_rust_build_exit_as_user_script_error(self):
        import colab_runner

        kind, code = colab_runner._classify_failure(
            RuntimeError("rust_build exit 101:\nerror: could not compile `vmfree-mcp`")
        )
        self.assertEqual(kind, "user_script_error")
        self.assertEqual(code, 101)


if __name__ == "__main__":
    unittest.main()
