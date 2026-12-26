"""在离线目录层检出整包遗失、伪造自洽的件数和输入替换。"""
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from traceweave import coverage, data
from traceweave.__main__ import run


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.items = {
            "base-001": dict(name="base-001.tar.zst.age", group="base", bytes=14, unpacked=17, files=5,
                             windows=1, models=["qwen"], inputs=["f" * 64], observations=1),
            "legacy-reading-001": dict(name="legacy-reading-001.tar.zst.age", group="legacy/reading",
                                       bytes=20, unpacked=31, files=3, windows=0,
                                       models=[], inputs=[], observations=0),
        }
        layout = {}
        for k, a in self.items.items():
            blob = json.dumps({key: v for key, v in a.items() if key != "bytes"}, sort_keys=True,
                              separators=(",", ":")).encode()
            layout[k] = sha256(blob).hexdigest()
        self.enterContext(patch.object(data, "github", side_effect=AssertionError("offline only")))
        self.enterContext(patch.object(data, "catalog", return_value=self.items))
        self.enterContext(patch.object(coverage, "layouts", return_value=layout))

    def check(self, strict=False, code=0):
        rc, obj = run(["data", "audit"] + (["--require-complete"] if strict else []))
        self.assertEqual(rc, code, obj)
        return obj["result" if rc == 0 else "error"]

    def test_missing_whole_asset_cannot_pass_strict(self):
        r = self.check(True)
        self.assertTrue(r["complete"])
        self.assertEqual((r["observations"], r["legacy_arrays"], r["member_occurrences"]), (1, 3, 8))
        self.items.pop("base-001")
        self.assertEqual(self.check()["missing"], ["base-001"])
        self.assertEqual(self.check(True, 4)["code"], "incomplete")

    def test_conflicting_asset_even_if_not_strict(self):
        row = self.items["base-001"]
        for change in [dict(inputs=["e" * 64]), dict(files=1), dict(group="x"), dict(models=["dec"])]:
            with self.subTest(change=change), patch.dict(row, change):
                self.assertEqual(self.check(code=4)["detail"]["changed"], ["base-001"])
        self.items["extra"] = dict(row)
        self.assertEqual(self.check(code=4)["detail"]["unexpected"], ["extra"])


class ReleaseTest(unittest.TestCase):
    def test_versioned_catalog_is_subset_of_planned_release(self):
        expected = coverage.layouts()
        self.assertEqual(len(expected), 302)
        report = coverage.audit(data.catalog(), False)
        self.assertEqual(report["packages"] + len(report["missing"]), 302)
        if report["complete"]:
            self.assertEqual((report["observations"], report["inputs"], report["batch_inputs"],
                              report["legacy_arrays"], report["metadata_packages"],
                              report["unpacked"], report["member_occurrences"]),
                             (4536, 1468, 1481, 5785, 3, 262251404966, 22815))

    def test_layout_pin(self):
        with patch.object(coverage, "LAYOUT_SHA", "0" * 64):
            self.assertEqual(run(["data", "audit"])[0], 4)
