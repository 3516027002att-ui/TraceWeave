"""离线数据命令测试。所有附件、目录与身份占位均为临时生成，外部调用一律模拟。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from traceweave import data
from traceweave.common import Problem

try:
    import zstandard
except ImportError:
    zstandard = None


SLUG = "tiny-demo"
CIPHER = b"synthetic-cipher"
FILES = [("source/a", b"one"), ("cache/b", b"two")]
PRIVATE = dict(private=True, full_name=data.REPO, id=1512039175)
PUBLIC = dict(PRIVATE, private=False, visibility="public")
DRAFT = dict(id=data.RELEASE, tag_name=data.TAG, draft=True, published_at=None)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def archive(entries, *, package=SLUG, after=False):
    """独立构造末尾清单，允许重复名、非普通成员和清单后成员作负例。"""
    manifest = {"schema": 1, "package": package, "files": {
        name: [len(blob), sha(blob)] for name, blob in entries if blob is not None
    }}
    raw = json.dumps(manifest).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        items = [*entries, ("traceweave.json", raw)]
        if after:
            items.append(("source/late", b"x"))
        for name, blob in items:
            member = tarfile.TarInfo(name)
            if blob is None:
                member.type = tarfile.SYMTYPE
                member.linkname = "a"
                tar.addfile(member)
            else:
                member.size = len(blob)
                tar.addfile(member, io.BytesIO(blob))
    info = dict(name=SLUG + data.SUFFIX, asset_id=5, bytes=len(CIPHER), sha256=sha(CIPHER),
                manifest_sha256=sha(raw), files=len(entries), unpacked=sum(len(b or b"") for _, b in entries),
                group="old", observations=1, windows=1, inputs=["a" * 64])
    return buf.getvalue(), info


class DataTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.base / "result"
        self.file = self.base / "cipher"
        self.file.write_bytes(CIPHER)
        self.identity = self.base / "synthetic-id"
        self.identity.touch()
        self.exe = self.base / "mock-age"
        self.exe.touch()
        self.enterContext(patch.object(data, "HOME", self.base))
        self.enterContext(patch.object(data, "IDENTITY", self.identity))
        self.enterContext(patch.object(data, "FILE", self.base / "manifest.json"))
        self.enterContext(patch.object(data.shutil, "which", return_value="mock-gh"))
        self.gh = self.enterContext(patch.object(subprocess, "run", side_effect=AssertionError("意外联网")))
        self.age = self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("意外解密")))
        self.parser = argparse.ArgumentParser()
        data.register(self.parser.add_subparsers(required=True))
        self.tar, self.info = archive(FILES)
        self.catalog(self.info)

    def catalog(self, *assets):
        doc = dict(schema=1, repository=data.REPO, release=data.RELEASE, tag=data.TAG, assets=assets)
        data.FILE.write_text(json.dumps(doc), encoding="utf-8")

    def invoke(self, *argv):
        args = self.parser.parse_args(["data", *map(str, argv)])
        result = args.handler(args)
        json.dumps(result, allow_nan=False)
        return result

    def fail_with(self, code, *argv):
        with self.assertRaises(Problem) as ctx:
            self.invoke(*argv)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def download(self, blob=CIPHER, rc=0, repository=PRIVATE):
        def reply(cmd, *, stdout, **kwargs):
            if stdout == subprocess.PIPE:
                repo = "repos/" + data.REPO
                responses = {repo: repository, f"{repo}/releases/{data.RELEASE}": DRAFT}
                return subprocess.CompletedProcess(cmd, 0, json.dumps(responses[cmd[-1]]).encode())
            self.assertIn("repos/" + data.REPO + "/releases/assets/5", cmd)
            self.assertIn("Accept: application/octet-stream", cmd)
            stdout.write(blob)
            return subprocess.CompletedProcess(cmd, rc)
        self.gh.side_effect = reply

    def unpack(self, file, folder, info, exe, identity):
        self.assertEqual(file.read_bytes(), CIPHER)
        self.assertEqual(identity, self.identity)
        with tarfile.open(fileobj=io.BytesIO(self.tar), mode="r|") as stream:
            return data._stream(stream, folder, info)

    @property
    def restore(self):
        return ("restore", SLUG, "--file", self.file, "--dest", self.dest, "--age", self.exe)

    @property
    def fetch(self):
        return ("fetch", SLUG, "--dest", self.dest, "--encrypted-only")

    def test_list_filters_paginates_and_sums_before_pagination(self):
        other = dict(self.info, name="other-data" + data.SUFFIX, group="more",
                     asset_id=6, inputs=["b" * 64], observations=2)
        self.catalog(self.info, other)
        result = self.invoke("list", "--limit", 1, "--offset", 1)
        self.assertEqual((result["total"], result["bytes"], result["observations"]), (2, len(CIPHER) * 2, 3))
        self.assertEqual(result["groups"], {"old": 1, "more": 1})
        self.assertEqual(result["items"][0]["package"], "other-data")
        self.assertNotIn("inputs", result["items"][0])
        filtered = self.invoke("list", "--sha", "A" * 8, "--group", "old", "--inputs")
        self.assertEqual(filtered["items"], [dict(self.info, package=SLUG)])
        self.assertEqual(self.invoke("list", "--sha", "A" * 8, "--group", "more")["total"], 0)
        for option, value in (("--limit", 0), ("--limit", 1001), ("--offset", -1), ("--sha", "abc")):
            with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                self.invoke("list", option, value)

    def test_list_rejects_duplicates_bad_names_and_invalid_counts(self):
        for change in (dict(asset_id=6), dict(name="other" + data.SUFFIX),
                       dict(asset_id=6, name="../test" + data.SUFFIX)):
            with self.subTest(change=change):
                self.catalog(self.info, dict(self.info, **change))
                self.fail_with("integrity", "list")
        for change in (dict(windows=2, inputs=self.info["inputs"] * 2), dict(files=True),
                       dict(bytes=0), dict(unpacked=2**32), dict(sha256="bad")):
            with self.subTest(change=change):
                self.catalog(dict(self.info, **change))
                self.fail_with("integrity", "list")

    def test_malformed_listing_metadata_is_an_integrity_error(self):
        invalid = [{k: v for k, v in self.info.items() if k != missing}
                   for missing in ("group", "observations")]
        invalid.extend([dict(self.info, windows=True), dict(self.info, observations=-1)])
        for index, item in enumerate(invalid):
            with self.subTest(index=index):
                self.catalog(item)
                self.fail_with("integrity", "list")

    def test_verify_checks_size_and_digest_and_requires_known_package(self):
        self.assertEqual(self.invoke("verify", SLUG, "--file", self.file)["verified"], "ciphertext")
        self.fail_with("not_found", "verify", "other", "--file", self.file)
        for broken in (CIPHER[:-1], b"?" * len(CIPHER)):
            self.file.write_bytes(broken)
            self.fail_with("integrity", "verify", SLUG, "--file", self.file)

    def test_verify_contents_does_not_create_directories_or_write_plaintext(self):
        before = set(self.base.rglob("*"))
        with patch.object(data, "decrypt", side_effect=self.unpack) as call:
            result = self.invoke("verify", SLUG, "--file", self.file, "--age", self.exe, "--contents")
        self.assertIsNone(call.call_args.args[1])
        self.assertFalse(result["installed"])
        self.assertEqual(result["verified"], "ciphertext+manifest+files")
        self.assertEqual((result["files"], result["unpacked"]), (2, 6))
        self.assertEqual(set(self.base.rglob("*")), before)
        self.gh.assert_not_called()

    def test_verify_contents_rejects_damaged_members_or_invalid_paths(self):
        for entries in (FILES, [("source/../bad", b"one")], [("cache/a", b"one")] * 2):
            self.tar, info = archive(entries)
            self.catalog(info)
            if entries == FILES:
                self.tar = self.tar.replace(b"one", b"bad", 1)
            with self.subTest(entries=entries), patch.object(data, "decrypt", side_effect=self.unpack):
                with self.assertRaises((Problem, ValueError)):
                    self.invoke("verify", SLUG, "--file", self.file, "--age", self.exe, "--contents")

    def test_remote_checks_each_page_and_reports_extras(self):
        row = dict(name=self.info["name"], id=5, size=len(CIPHER), state="uploaded",
                   digest="sha256:" + sha(CIPHER))
        extra = [dict(row, name=f"other-{i}", id=i + 100) for i in range(100)]
        with patch.object(data, "github", side_effect=[PRIVATE, DRAFT, extra, [row]]) as api:
            result = self.invoke("remote")
            self.assertEqual((result["matched"], result["remote_assets"], len(result["extra"])), (1, 101, 100))
            self.assertTrue(result["private"])
            self.assertTrue(result["draft"])
            self.assertIn("page=2", api.call_args.args[0])
        for change in (dict(digest="wrong"), dict(id=6), dict(size=0), dict(state="new")):
            with self.subTest(change=change), patch.object(data, "github", side_effect=[PRIVATE, DRAFT, [dict(row, **change)]]):
                self.assertEqual(self.fail_with("integrity", "remote").detail["failed"], [SLUG])

    def test_remote_rejects_duplicate_name_even_if_last_row_matches(self):
        row = dict(name=self.info["name"], id=5, size=len(CIPHER), state="uploaded",
                   digest="sha256:" + sha(CIPHER))
        with patch.object(data, "github", side_effect=[PRIVATE, DRAFT, [dict(row, id=99), row]]):
            self.fail_with("integrity", "remote")

    def test_unknown_visibility_or_wrong_repository_stops_before_any_asset_request(self):
        for change in (dict(private=False), dict(private=False, visibility="internal"),
                       dict(private=None), dict(id=0), dict(full_name="wrong/name")):
            with self.subTest(change=change), patch.object(data, "github", return_value=dict(PRIVATE, **change)) as api:
                self.fail_with("integrity", *self.fetch)
                api.assert_called_once_with("")
                self.assertEqual(list(self.dest.iterdir()), [])

    def test_public_repository_with_authorized_draft_access(self):
        row = dict(name=self.info["name"], id=5, size=len(CIPHER), state="uploaded",
                   digest="sha256:" + sha(CIPHER))
        with patch.object(data, "github", side_effect=[PUBLIC, DRAFT, [row]]):
            result = self.invoke("remote")
            self.assertFalse(result["private"])
            self.assertTrue(result["draft"])
            self.assertEqual(result["matched"], 1)
        self.download(repository=PUBLIC)
        self.assertEqual(self.invoke(*self.fetch)["verified"], "ciphertext")

    def test_wrong_or_published_release_stops_before_assets(self):
        for release in (None, {}, dict(DRAFT, draft=False), dict(DRAFT, published_at="2026-01-01"),
                        dict(DRAFT, id=0), dict(DRAFT, tag_name="other")):
            for args in (["remote"], self.fetch):
                with self.subTest(release=release, args=args), patch.object(
                    data, "github", side_effect=[PUBLIC, release]
                ) as api:
                    self.fail_with("integrity", *args)
                    self.assertEqual(api.call_count, 2)
                    api.assert_called_with(f"/releases/{data.RELEASE}")

    def test_no_draft_access_stops_before_assets(self):
        with patch.object(data, "github", side_effect=[PUBLIC, Problem("github", "无权读取草稿", 7)]) as api:
            self.fail_with("github", *self.fetch)
            self.assertEqual(api.call_count, 2)
            self.assertEqual(list(self.dest.iterdir()), [])

    def test_fetch_cipher_needs_no_identity_and_does_not_overwrite(self):
        self.identity.unlink()
        self.download()
        result = self.invoke(*self.fetch)
        target = Path(result["file"])
        self.assertEqual(target.read_bytes(), CIPHER)
        self.assertEqual(self.invoke(*self.fetch)["verified"], "ciphertext")
        target.write_bytes(b"old")
        self.fail_with("integrity", *self.fetch)
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual(list(self.dest.iterdir()), [target])

    def test_failed_partial_or_corrupt_download_removes_staging(self):
        for rc, code in ((1, "github"), (0, "integrity")):
            with self.subTest(rc=rc):
                self.download(CIPHER[:3], rc)
                self.fail_with(code, *self.fetch)
                self.assertEqual(list(self.dest.iterdir()), [])
        self.gh.side_effect = subprocess.TimeoutExpired(["mock-gh"], 1)
        self.fail_with("timeout", *self.fetch)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_room_and_identity_checked_before_fetch(self):
        with patch.object(data.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            self.assertEqual(self.fail_with("over_budget", *self.fetch).exit_code, 5)
        self.identity.unlink()
        self.fail_with("identity_missing", *self.fetch[:-1], "--age", self.exe)
        self.gh.assert_not_called()

    def test_fetch_then_restore_reuses_verified_files(self):
        self.download()
        with patch.object(data, "decrypt", side_effect=self.unpack):
            result = self.invoke(*self.fetch[:-1], "--age", self.exe)
            self.assertEqual((result["added"], result["reused"]), (2, 0))
            result = self.invoke(*self.restore)
            self.assertEqual((result["added"], result["reused"]), (0, 2))
        for name, blob in FILES:
            self.assertEqual((self.dest / name).read_bytes(), blob)
        self.assertEqual(set(p.name for p in self.dest.iterdir()), {"source", "cache"})

    def test_corrupt_cipher_rejected_before_decryption(self):
        self.file.write_bytes(bytes(len(CIPHER)))
        self.fail_with("integrity", *self.restore)
        self.age.assert_not_called()
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_missing_zstandard_has_dependency_error_before_age(self):
        with patch.dict(sys.modules, {"zstandard": None}):
            self.assertEqual(self.fail_with("dependency", *self.restore).exit_code, 3)
        self.age.assert_not_called()
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_conflict_detected_before_installing_any_files(self):
        old = self.dest / "cache/b"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")
        with patch.object(data, "decrypt", side_effect=self.unpack):
            self.assertEqual(self.fail_with("destination_conflict", *self.restore).exit_code, 6)
        self.assertEqual(old.read_bytes(), b"old")
        self.assertFalse((self.dest / "source/a").exists())
        self.assertEqual(list(self.dest.iterdir()), [old.parent])

    def test_member_paths_links_duplicates_bounds_and_manifest(self):
        cases = [
            (archive([(name, b"x")]), {}) for name in (
                "unlisted/a", "source/../../escape", "source//a", "cache/./b", "source/a:b", "cache/..\\b"
            )
        ] + [
            (archive([("source/link", None), *FILES]), {}),
            (archive([FILES[0], FILES[0]]), {}),
            (archive(FILES, after=True), {}),
            (archive(FILES, package="wrong"), {}),
            (archive(FILES), {"unpacked": 5}),
            (archive(FILES), {"files": 1}),
            (archive(FILES), {"manifest_sha256": "f" * 64}),
            ((self.tar.replace(b"one", b"bad", 1), self.info), {}),
        ]
        for i, ((self.tar, info), change) in enumerate(cases):
            self.catalog(dict(info, **change))
            with self.subTest(case=i), patch.object(data, "decrypt", side_effect=self.unpack):
                with self.assertRaises((Problem, ValueError)):
                    self.invoke(*self.restore)
                self.assertFalse((self.base / "escape").exists())
                self.assertEqual(list(self.dest.iterdir()), [])

    @unittest.skipIf(zstandard is None, "可选 zstandard 未安装")
    def test_decompression_and_age_exit_status(self):
        self.age.side_effect = None
        proc = self.age.return_value.__enter__.return_value
        for rc in (1, 0):
            proc.stdout = io.BytesIO(zstandard.ZstdCompressor().compress(self.tar))
            proc.wait.return_value = proc.poll.return_value = rc
            if rc:
                self.fail_with("integrity", *self.restore)
                self.assertEqual(list(self.dest.iterdir()), [])
            else:
                self.assertEqual(self.invoke(*self.restore)["added"], 2)
        self.assertEqual(self.age.call_args.args[0][1:4], ["-d", "-i", str(self.identity.resolve())])

    @unittest.skipIf(zstandard is None, "可选 zstandard 未安装")
    def test_nonzero_trailer_in_tar_read_ahead_is_rejected_before_install(self):
        self.age.side_effect = None
        proc = self.age.return_value.__enter__.return_value
        proc.stdout = io.BytesIO(zstandard.ZstdCompressor().compress(self.tar + b"extra"))
        proc.wait.return_value = proc.poll.return_value = 0
        self.fail_with("integrity", *self.restore)
        self.assertEqual(list(self.dest.iterdir()), [])
