"""离线演练多包同步。真实参数解析、清单、收据、校验和安装，模拟远端及解密。"""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from traceweave import data
from traceweave.__main__ import run
from traceweave.common import Problem, canonical


SHARED = "abcde123" + "a" * 56
DIFFERENT = "abcde123" + "b" * 56
PAIR = ("--group", "old")
ONE = ("--package", "first")


def sha(body):
    return hashlib.sha256(body).hexdigest()


class SyncTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dest = self.root / "恢复"
        self.offline = self.root / "密文"
        self.offline.mkdir()
        self.identity = self.root / "empty-test-identity"
        self.identity.touch()
        self.enterContext(patch.multiple(data, FILE=self.root / "manifest.json",
                                         HOME=self.root, IDENTITY=self.identity))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("意外启动外部进程")))
        self.space = self.enterContext(patch.object(data.shutil, "disk_usage",
                                                   return_value=SimpleNamespace(free=1 << 34)))
        self.tool = self.enterContext(patch.object(data, "age_tool", return_value="mock-age"))
        self.decrypt = self.enterContext(patch.object(data, "decrypt", side_effect=self.unpack))
        self.api = self.enterContext(patch.object(data, "github", side_effect=self.fetch))
        self.fail_on = None
        self.requests = []
        self.assets, self.ciphers, self.members, self.receipts = {}, {}, {}, {}
        for i, slug in enumerate(("first", "second", "third"), start=1):
            files = {f"source/{slug}.txt": slug.encode(), f"cache/{slug}.bin": bytes([i]) * 8}
            self.members[slug] = files
            self.receipts[slug] = canonical({
                "schema": 1, "package": slug,
                "files": {name: [len(blob), sha(blob)] for name, blob in files.items()},
            }).encode()
            self.ciphers[slug] = body = ("synthetic-" + slug).encode()
            info = dict(name=slug + data.SUFFIX, asset_id=i, bytes=len(body), sha256=sha(body),
                        manifest_sha256=sha(self.receipts[slug]), files=len(files),
                        unpacked=sum(map(len, files.values())), group="old" if i < 3 else "new",
                        windows=1, observations=1, inputs=[SHARED if i < 3 else DIFFERENT])
            self.assets[slug] = info
            (self.offline / info["name"]).write_bytes(body)
        doc = dict(schema=1, repository=data.REPO, release=data.RELEASE, tag=data.TAG,
                   assets=list(self.assets.values()))
        data.FILE.write_text(json.dumps(doc), encoding="utf-8")

    def fetch(self, endpoint, output=None):
        if endpoint == "":
            return {"private": False, "visibility": "public", "full_name": data.REPO, "id": 1512039175}
        if endpoint == f"/releases/{data.RELEASE}":
            return {"id": data.RELEASE, "tag_name": data.TAG, "draft": True, "published_at": None}
        slug = next(k for k, a in self.assets.items() if endpoint == f"/releases/assets/{a['asset_id']}")
        self.requests.append(slug)
        if slug == self.fail_on:
            output.write(b"partial")
            raise Problem("github", "模拟传输中断", 7)
        output.write(self.ciphers[slug])

    def unpack(self, file, folder, info, exe, identity):
        slug = info["name"].removesuffix(data.SUFFIX)
        self.assertEqual((exe, identity), ("mock-age", self.identity))
        self.assertEqual(file.read_bytes(), self.ciphers[slug])
        members = {}
        for rel, body in self.members[slug].items():
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            members[rel] = [len(body), sha(body)]
        return members

    def cli(self, op, *args, error=None):
        code, doc = run(["data", op, "--dest", str(self.dest), *map(str, args)])
        self.assertEqual(code, error[0] if error else 0, doc)
        self.assertEqual(doc["ok"], error is None)
        if error:
            self.assertEqual(doc["error"]["code"], error[1], doc)
            return doc["error"]["detail"]
        return doc["result"]

    def receipt(self, slug):
        return self.dest / ".traceweave" / "receipts" / (slug + ".json")

    def verify(self, slug):
        self.assertEqual(self.receipt(slug).read_bytes(), self.receipts[slug])
        for rel, body in self.members[slug].items():
            self.assertEqual((self.dest / rel).read_bytes(), body)

    def test_explicit_selection_and_mutually_exclusive_modes(self):
        for op in ("plan", "sync"):
            for args in [(), (*ONE, "--all"), (*PAIR, *ONE), (*ONE, "--encrypted-only", "--from-dir", self.offline)]:
                with self.subTest(op=op, args=args):
                    self.cli(op, *args, error=(2, "usage"))
            self.cli(op, "--package", "absent", error=(3, "not_found"))
            self.cli(op, "--group", "old", "--group", "absent", error=(3, "not_found"))
            self.cli(op, "--sha", "0" * 8, error=(3, "not_found"))
            self.cli(op, "--sha", "abc", error=(2, "invalid_argument"))
        self.api.assert_not_called()
        self.tool.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_plan_deduplicates_and_distinguishes_one_input_in_multiple_packages(self):
        one = self.cli("plan", *ONE, *ONE)
        self.assertEqual(one["pending"], ["first"])
        self.assertEqual(one["download_bytes"], len(self.ciphers["first"]))
        self.assertEqual(self.cli("plan", *PAIR, *PAIR)["packages"], 2)
        self.assertEqual(self.cli("plan", "--all")["packages"], 3)
        self.cli("plan", "--sha", SHARED[:8], error=(6, "ambiguous"))
        result = self.cli("plan", "--sha", SHARED[:9].upper())
        self.assertEqual(result["pending"], ["first", "second"])
        self.assertEqual(result["download_bytes"], sum(len(self.ciphers[k]) for k in ("first", "second")))
        self.api.assert_not_called()
        self.tool.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_budget_enforced_before_any_transfer_or_destination_write(self):
        report = self.cli("plan", *PAIR)
        cap, peak = report["download_bytes"], report["peak_extra_bytes"]
        self.assertGreater(peak, sum(self.assets[k]["unpacked"] for k in ("first", "second")))
        for op in ("plan", "sync"):
            self.cli(op, *PAIR, "--reserve-bytes", -1, error=(2, "invalid_argument"))
            self.cli(op, *PAIR, "--max-download-bytes", -1, error=(2, "invalid_argument"))
            result = self.cli(op, *PAIR, "--max-download-bytes", cap - 1, error=(5, "over_budget"))
            self.assertEqual(result["download_bytes"], cap)
            self.assertFalse(result["fits"])
        self.space.return_value = SimpleNamespace(free=peak + 9)
        self.cli("sync", *PAIR, "--reserve-bytes", 10, error=(5, "over_budget"))
        self.api.assert_not_called()
        self.tool.assert_not_called()
        self.assertFalse(self.dest.exists())
        result = self.cli("sync", *PAIR, "--reserve-bytes", 9, "--max-download-bytes", cap)
        self.assertEqual(result["downloaded_bytes"], cap)
        self.assertEqual(self.requests, ["first", "second"])

    def test_recheck_free_space_before_next_package(self):
        def free_space(_):
            return SimpleNamespace(free=0 if self.receipt("first").exists() else 1 << 34)

        self.space.side_effect = free_space
        report = self.cli("sync", *PAIR, error=(5, "over_budget"))
        self.assertEqual((report["package"], report["finished"]), ("second", ["first"]))
        self.assertEqual(self.requests, ["first"])
        self.verify("first")
        self.assertFalse(self.receipt("second").exists())

    def test_wrong_inner_manifest_never_reaches_destination(self):
        self.members["first"]["source/first.txt"] = b"wrong"
        self.cli("sync", *ONE, "--from-dir", self.offline, error=(4, "integrity"))
        self.assertEqual(list(self.dest.iterdir()), [])
        self.api.assert_not_called()

    def test_mid_download_failure_then_resume_only_missing_package(self):
        self.fail_on = "second"
        failure = self.cli("sync", *PAIR, error=(7, "github"))
        self.assertEqual((failure["package"], failure["finished"]), ("second", ["first"]))
        self.verify("first")
        self.assertFalse(self.receipt("second").exists())
        self.assertEqual(list(self.dest.glob(".tw-*")), [])
        self.fail_on = None
        plan = self.cli("plan", *PAIR)
        self.assertEqual((plan["verified"], plan["pending"]), (["first"], ["second"]))
        cap = len(self.ciphers["second"])
        self.assertEqual(plan["download_bytes"], cap)
        result = self.cli("sync", *PAIR, "--max-download-bytes", cap)
        self.assertEqual(result["restored"], ["second"])
        self.assertEqual(self.requests, ["first", "second", "second"])
        self.verify("second")
        self.identity.unlink()
        self.api.reset_mock()
        self.tool.reset_mock()
        no_work = self.cli("sync", *PAIR, "--max-download-bytes", 0)
        self.assertEqual((no_work["restored"], no_work["downloaded_bytes"]), ([], 0))
        self.api.assert_not_called()
        self.tool.assert_not_called()

    def test_partial_install_never_publishes_receipt_and_retries_in_place(self):
        link = os.link

        def interrupted(src, target):
            if target == self.receipt("first"):
                raise OSError("模拟收据发布前中断")
            link(src, target)

        with patch.object(data.os, "link", side_effect=interrupted):
            self.cli("sync", *ONE, error=(4, "io_error"))
        self.assertFalse(self.receipt("first").exists())
        existing = self.dest / "source/first.txt"
        inode = existing.stat().st_ino
        self.assertEqual(self.cli("plan", *ONE)["pending"], ["first"])
        self.cli("sync", *ONE)
        self.verify("first")
        self.assertEqual(existing.stat().st_ino, inode)

    def test_missing_member_restores_just_its_package(self):
        self.cli("sync", *PAIR)
        (self.dest / "cache/first.bin").unlink()
        self.assertTrue(self.receipt("first").exists())
        plan = self.cli("plan", *PAIR)
        self.assertEqual((plan["verified"], plan["pending"]), (["second"], ["first"]))
        self.assertEqual(self.cli("sync", *PAIR)["restored"], ["first"])
        self.assertEqual(self.requests, ["first", "second", "first"])
        self.verify("first")
        self.verify("second")

    def test_conflicting_file_without_receipt_is_not_overwritten(self):
        existing = self.dest / "cache/first.bin"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"12345678")
        self.cli("sync", *ONE, error=(6, "destination_conflict"))
        self.assertEqual(existing.read_bytes(), b"12345678")
        self.assertFalse((self.dest / "source/first.txt").exists())
        self.assertFalse(self.receipt("first").exists())

    def test_corrupt_receipt_or_changed_member_prevents_new_downloads(self):
        self.cli("sync", *ONE)
        self.api.reset_mock()
        existing = self.dest / "source/first.txt"
        existing.write_bytes(b"other")
        self.cli("sync", *PAIR, error=(6, "destination_conflict"))
        self.assertEqual(existing.read_bytes(), b"other")
        self.receipt("first").write_bytes(b"bad")
        self.cli("sync", *PAIR, error=(4, "integrity"))
        self.assertEqual(self.receipt("first").read_bytes(), b"bad")
        self.api.assert_not_called()

    def test_offline_all_inputs_must_pass_checks_before_unpack(self):
        args = (*PAIR, "--from-dir", self.offline, "--max-download-bytes", 0)
        second = self.offline / self.assets["second"]["name"]
        second.unlink()
        self.cli("sync", *args, error=(3, "not_found"))
        second.write_bytes(b"!" * len(self.ciphers["second"]))
        self.cli("sync", *args, error=(4, "integrity"))
        self.decrypt.assert_not_called()
        self.assertFalse(self.dest.exists())
        second.write_bytes(self.ciphers["second"])
        result = self.cli("sync", *args)
        self.assertEqual((result["mode"], result["downloaded_bytes"]), ("offline", 0))
        self.assertEqual(self.decrypt.call_count, 2)
        self.verify("first")
        self.verify("second")
        second.unlink()
        self.assertEqual(self.cli("sync", *args)["restored"], [])
        self.api.assert_not_called()

    def test_encrypted_only_without_identity_deduplicates_and_checks_existing_cipher(self):
        self.identity.unlink()
        args = (*ONE, *ONE, "--encrypted-only")
        result = self.cli("sync", *args)
        self.assertEqual((result["mode"], result["restored"]), ("encrypted", ["first"]))
        target = self.dest / self.assets["first"]["name"]
        self.assertEqual(list(self.dest.iterdir()), [target])
        self.assertEqual(target.read_bytes(), self.ciphers["first"])
        self.assertEqual(self.cli("sync", *args, "--max-download-bytes", 0)["verified"], ["first"])
        target.write_bytes(b"x" * len(self.ciphers["first"]))
        self.cli("sync", *args, error=(4, "integrity"))
        self.assertEqual(target.read_bytes(), b"x" * len(self.ciphers["first"]))
        self.assertEqual(self.requests, ["first"])
        self.tool.assert_not_called()
        self.decrypt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
