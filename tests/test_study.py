"""研究登记的离线契约，仅用临时合成文件。"""

import argparse
import hashlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from traceweave import study
from traceweave.common import Problem


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = self.root / "registry"
        self.file = self.root / "study.json"
        self.parser = argparse.ArgumentParser()
        study.register(self.parser.add_subparsers(required=True))
        self.spec = {
            "id": "dev-1", "hypothesis": "对照组没有高于新方法。",
            "falsifier": "对照组比新方法命中更多。", "control": "相同样本上的原方法",
            "visible_prefix": "首句", "scoring_unit": "每句一次", "denominator": 10,
            "split": "development", "private_graph_sha256": "f" * 64,
            "dependencies": [{"stage": name, "path": name + ".py"}
                             for name in ("capture", "readout", "score")],
        }
        for dep in self.spec["dependencies"]:
            (self.root / dep["path"]).write_bytes(dep["stage"].encode())
        self.file.write_text(json.dumps(self.spec, ensure_ascii=False), encoding="utf-8")

    def cli(self, *args):
        parsed = self.parser.parse_args(["study", "--dir", str(self.registry),
                                         "--source", str(self.root), *args])
        result = parsed.handler(parsed)
        json.dumps(result, allow_nan=False)
        return result

    def add(self, data=None):
        if data is None:
            return self.cli("add", "--file", str(self.file))
        raw = data if isinstance(data, str) else json.dumps(data)
        with patch("sys.stdin", io.StringIO(raw)):
            return self.cli("add", "--file", "-")

    def test_roundtrip_and_no_index(self):
        self.assertEqual(self.cli("list"), {"count": 0, "studies": []})
        self.assertFalse(self.registry.exists())
        first = self.add()
        self.assertEqual(self.cli("show", "dev-1"), first)
        for dep in first["study"]["dependencies"]:
            self.assertEqual(dep["sha256"], hashlib.sha256(dep["stage"].encode()).hexdigest())
        self.add(self.spec | {"id": "dev-0", "split": "validation"})
        records = self.cli("list")["studies"]
        self.assertEqual([r["id"] for r in records], ["dev-0", "dev-1"])
        self.assertEqual(records[1]["record_sha256"], first["record_sha256"])
        self.assertEqual(self.cli("impact")["count"], 2)
        row, = self.cli("impact", "dev-1")["studies"]
        self.assertEqual((row["changes"], row["affected_stages"], row["action"]), ([], [], "none"))
        self.assertEqual({p.name for p in self.registry.iterdir()}, {"dev-0.json", "dev-1.json"})

    def test_concurrent_add_only_once(self):
        def attempt(_):
            try:
                return self.add()["record_sha256"]
            except Problem as error:
                self.assertEqual((error.code, error.exit_code), ("study_exists", 6))
                return None
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(attempt, range(16)))
        record = self.cli("show", "dev-1")
        self.assertEqual([r for r in results if r], [record["record_sha256"]])
        self.assertEqual([p.name for p in self.registry.iterdir()], ["dev-1.json"])
        with self.assertRaises(Problem) as cm:
            self.add(self.spec | {"hypothesis": "改动"})
        self.assertEqual(cm.exception.exit_code, 6)
        self.assertEqual(record, self.cli("show", "dev-1"))

    def test_stage_changes_missing_and_unreadable(self):
        first = self.add()
        (self.root / "score.py").write_bytes(b"new")
        row, = self.cli("impact")["studies"]
        self.assertEqual(row["affected_stages"], ["score"])
        self.assertEqual(row["action"], "rescore")
        self.assertEqual(row["changes"][0]["actual_sha256"], hashlib.sha256(b"new").hexdigest())
        (self.root / "readout.py").unlink()
        row, = self.cli("impact")["studies"]
        self.assertEqual(row["affected_stages"], ["readout", "score"])
        self.assertEqual(row["action"], "check_cache_then_readout")
        (self.root / "capture.py").unlink()
        (self.root / "capture.py").mkdir()
        row, = self.cli("impact")["studies"]
        self.assertEqual(row["affected_stages"], ["capture", "readout", "score"])
        self.assertEqual([r["status"] for r in row["changes"]], ["unreadable", "missing", "changed"])
        self.assertEqual(self.cli("show", "dev-1"), first)

    def test_bad_inputs_never_publish(self):
        for delta in [
            {"id": "../a"}, {"id": "CON"}, {"id": "xx.json"}, {"id": "a/b"},
            {"private_graph_sha256": "q" * 64}, {"private_graph_sha256": None},
            {"split": "unknown"}, {"denominator": True}, {"denominator": 0}, {"control": " "},
            {"extra": "unknown"}, {"dependencies": []}, {"dependencies": [None]},
            {"dependencies": self.spec["dependencies"] * 2},
            {"dependencies": [{"stage": "score", "path": "score.py", "sha256": None}]},
            {"dependencies": [{"stage": "score", "path": ".", "unk": 1}]},
            {"dependencies": [{"stage": "other", "path": "score.py"}]},
        ]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.add(self.spec | delta)
        for key in self.spec:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.add({k: v for k, v in self.spec.items() if k != key})
        with self.assertRaises(ValueError):
            self.add('{"id":"dev-1","id":"dev-2"}')
        with patch("sys.stdin") as stdin, self.assertRaises(ValueError):
            stdin.isatty.return_value = True
            self.cli("add", "--file", "-")
        stdin.read.assert_not_called()
        self.assertFalse(self.registry.exists())

    def test_unsafe_or_missing_paths(self):
        for path in ["/abs", "D:/escape", "a:b", "a\\b", "dir/../file", "dir//file", "NUL", "."]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.add(self.spec | {"dependencies": [{"stage": "score", "path": path}]})
        with self.assertRaises(FileNotFoundError):
            self.add(self.spec | {"dependencies": [{"stage": "score", "path": "missing.py"}]})
        with self.assertRaises(Problem) as cm:
            self.cli("show", "unknown")
        self.assertEqual(cm.exception.exit_code, 3)
        with self.assertRaises(ValueError):
            self.cli("show", "../escape")
        self.assertFalse(self.registry.exists())

    def test_hash_mismatch_and_record_corruption(self):
        with self.assertRaises(Problem) as cm:
            self.add(self.spec | {"dependencies": [
                {"path": "score.py", "stage": "score", "sha256": "0" * 64},
            ]})
        self.assertEqual((cm.exception.code, cm.exception.exit_code), ("dependency_mismatch", 4))
        self.assertFalse(self.registry.exists())
        record = self.add()
        record["study"]["denominator"] += 1
        (self.registry / "dev-1.json").write_text(json.dumps(record), encoding="utf-8")
        for cmd in [("show", "dev-1"), ("list",), ("impact",)]:
            with self.subTest(cmd=cmd), self.assertRaises(Problem) as cm:
                self.cli(*cmd)
            self.assertEqual((cm.exception.code, cm.exception.exit_code), ("study_corrupt", 4))

    def test_linked_dependency_is_not_read(self):
        with patch("traceweave.common.linked", side_effect=lambda p: p.name == "capture.py"), \
                patch.object(study, "digest") as hashed, self.assertRaises(Problem) as cm:
            self.add()
        self.assertEqual(cm.exception.code, "unsafe_path")
        hashed.assert_not_called()
        self.assertFalse(self.registry.exists())

    def test_unpublished_file_is_cleaned_up_on_error(self):
        with patch.object(study.os, "link", side_effect=OSError("unavailable")), self.assertRaises(OSError):
            self.add()
        self.assertEqual(list(self.registry.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
