"""旧数组目录、路径复用和分包校验，使用合成数据。"""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from traceweave import data, legacy
from traceweave.__main__ import run
from traceweave.common import canonical


def digest(b):
    return sha256(b).hexdigest()


def info(slug, group, members):
    receipt = {"schema": 1, "package": slug, "files": members}
    return dict(group=group, files=len(members), unpacked=sum(m[0] for m in members.values()),
                manifest_sha256=digest(canonical(receipt).encode()), bytes=31)


class LegacyTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(legacy, "LIMIT", 6))
        self.rows = []
        self.catalog = {}
        self.enterContext(patch.object(data, "catalog", return_value=self.catalog))
        self.meta = self.root / "provenance/extra_inventory.json"
        self.meta.parent.mkdir()
        for i, (key, body, kind) in enumerate([
            ("source/原/a.npz", b"abc", "reading"),
            ("cache/old/b.npy", b"abc", "reading"),
            ("cache/tmp/c.bin", b"cdef", "prediction"),
            ("source/原/d.npz", b"last", "reading"),
        ]):
            volume, path = key.split("/", 1)
            (self.root / key).parent.mkdir(parents=True, exist_ok=True)
            (self.root / key).write_bytes(body)
            self.rows.append(dict(path=path, volume=volume, bytes=len(body), sha256=digest(body),
                                  kind=kind, anchor=f"test/{i}"))
        for name, kind, keys in [("reading-001", "reading", [0, 1]), ("prediction-001", "prediction", [2]),
                                 ("reading-002", "reading", [3])]:
            files = {}
            for i in keys:
                row = self.rows[i]
                files[row["volume"] + "/" + row["path"]] = [row["bytes"], row["sha256"]]
            self.catalog["legacy-" + name] = info("legacy-" + name, "legacy/" + kind, files)
        self.save()

    def save(self):
        raw = canonical(dict(schema=1, files=self.rows)).encode()
        self.meta.write_bytes(raw)
        self.catalog["legacy-index"] = info("legacy-index", "provenance", {
            "provenance/extra_inventory.json": [len(raw), digest(raw)]})

    def invoke(self, *args, code=0):
        status, resp = run(["legacy", "--root", str(self.root), *map(str, args)])
        self.assertEqual(status, code, resp)
        return resp["error" if status else "result"]

    def test_duplicate_content_distinct_paths_and_package_bytes(self):
        result = self.invoke("--sha", digest(b"abc")[:12].upper(), "--limit", 1, "--offset", 1)
        self.assertEqual((result["total"], result["bytes"], result["distinct_files"]), (2, 6, 1))
        self.assertEqual(result["items"][0]["volume"], "cache")
        self.assertEqual(result["packages"], ["legacy-reading-001"])
        self.assertEqual(result["package_bytes"], 31)
        self.assertEqual(self.invoke("--path", "原\\d.npz")["packages"], ["legacy-reading-002"])
        self.assertEqual(self.invoke("--volume", "cache", "--kind", "reading")["total"], 1)
        self.assertEqual(self.invoke("--path", "absent")["total"], 0)

    def test_partial_catalog_and_declared_but_altered_asset(self):
        self.catalog.pop("legacy-reading-002")
        result = self.invoke()
        self.assertEqual(result["missing_packages"], 1)
        self.assertIsNone(result["items"][-1]["package"])
        self.catalog["legacy-reading-001"]["manifest_sha256"] = "1" * 64
        self.assertEqual(self.invoke(code=4)["code"], "integrity")

    def test_all_hits_checked_before_pagination_and_nothing_written(self):
        self.assertEqual(self.invoke("--limit", 1, "--check-dir", self.root)["checked"], 4)
        target = self.root / "source/原/d.npz"
        target.write_bytes(b"bad!")
        self.assertEqual(self.invoke("--limit", 1, "--check-dir", self.root, code=4)["code"], "integrity")
        self.assertEqual(target.read_bytes(), b"bad!")
        target.unlink()
        self.assertEqual(self.invoke("--check-dir", self.root, code=3)["code"], "not_found")

    def test_reject_repackaged_reordered_inventory_and_unsafe_member(self):
        self.rows[0], self.rows[-1] = self.rows[-1], self.rows[0]
        self.save()
        self.invoke(code=4)
        self.rows[0]["path"] = "../escape.npz"
        self.save()
        self.invoke(code=4)
        self.rows[0] = self.rows[1]
        self.save()
        self.invoke(code=4)

    def test_damaged_or_missing_inventory_and_usage(self):
        self.invoke("--limit", 0, code=2)
        self.invoke("--offset", -1, code=2)
        self.invoke("--sha", "dead", code=2)
        self.invoke("--path", " ", code=2)
        self.meta.write_bytes(self.meta.read_bytes().replace(b"test", b"junk"))
        self.invoke(code=4)
        self.meta.unlink()
        self.invoke(code=3)
