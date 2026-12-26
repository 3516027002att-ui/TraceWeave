"""临时两卷、合成收据及手写 NPY，离线检查索引和复用契约。"""

import hashlib
import json
import math
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from traceweave import index, observation
from traceweave.__main__ import run
from traceweave.layout import Batch


TEXT = "甲乙".encode()
KEY = hashlib.sha256(TEXT).hexdigest()
PIN = {"expected_sha256": "1" * 64, "config": "2" * 64, "tokenizer": "3" * 64}
JOB = "qwen/r1.done.json"
BATCHES = {
    "base": Batch("source", "runs/base", "text/base"),
    "mediation": Batch("cache", "runs/mediation", "text/mediation"),
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return _sha(path)


def _arrays(path, *, value=0.0, wrong=False):
    """两词片 Qwen，直接按约定写 NPY v1，形状不依赖被测实现。"""
    shapes = {name: (2, 1024) for name in ("h0", "h12", "hend", "norm")}
    shapes.update(q12=(2, 8, 256), qend=(2, 8, 256), k12=(2, 2, 256), kend=(2, 2, 256))
    if wrong:
        shapes["q12"] = (1, 8, 256)
    with zipfile.ZipFile(path, "w") as archive:
        for name, shape in shapes.items():
            header = repr({"descr": "<f4", "fortran_order": False, "shape": shape}).encode("ascii")
            header = header.ljust(117) + b"\n"
            payload = struct.pack("<f", value) * math.prod(shape)
            archive.writestr(zipfile.ZipInfo(name + ".npy"),
                             b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload)


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source, self.cache = self.root / "原文", self.root / "缓存"
        self.db = self.root / "查询" / "index.db"
        self.cache.mkdir()
        self.worker = self.root / "code" / "record.py"
        self.worker.parent.mkdir()
        self.worker.write_bytes(b"# fixture, never executed\n")
        self.pins = {name: {} for name in BATCHES}
        self.enterContext(patch.multiple(index, BATCHES=BATCHES, anchor_map=lambda: self.pins))
        self.enterContext(patch.multiple(observation, BATCHES=BATCHES, ROOT=self.root, SCALE="code"))
        self.base = self.fixture("base")

    def fixture(self, name, *, value=0.0, wrong_shape=False, bad_state=False, bad_offsets=False):
        batch = BATCHES[name]
        volume = self.cache if batch.volume == "cache" else self.source
        job = volume / batch.runs / JOB
        folder = job.parent / KEY
        folder.mkdir(parents=True, exist_ok=True)
        window = self.source / batch.text / (KEY + ".txt")
        window.parent.mkdir(parents=True, exist_ok=True)
        window.write_bytes(TEXT)
        out, receipt, npz = folder / "output.json", folder / "receipt.json", folder / "observations.npz"
        _arrays(npz, value=value, wrong=wrong_shape)
        output_hash = _write(out, {
            "ids": [1, 2], "offsets": [[0, 1], [1, 3 if bad_offsets else 2]],
            "best": [1, 2], "logz": [1.0, 1.0], "maxlogit": [0.0, 0.0],
            "true_logit": [0.0], "rank": [1], "logp": [-1.0],
        })
        receipt_hash = _write(receipt, {
            "model": "qwen", "sha": KEY, "size": 2, "weight": PIN["expected_sha256"], "layers": 24,
            "torch": "test", "version": "test", "module": "test", "chunk": None,
            "files": {"observations.npz": "bad" if bad_state else _sha(npz), "output.json": output_hash},
        })
        self.pins[name][JOB] = _write(job, {
            "model": "qwen", "rc": 0, "inputs": [KEY], "receipts": {KEY: receipt_hash},
            "pin": PIN, "worker": _sha(self.worker), "chunk": None,
            "before": {"record.py": _sha(self.worker), f"text/{KEY}.txt": KEY},
        })
        return SimpleNamespace(job=job, window=window, receipt=receipt, output=out, npz=npz)

    def cli(self, command, *args, error=None):
        argv = [command, "--db", str(self.db)]
        if command == "scan":
            argv += ["--source", str(self.source), "--cache", str(self.cache)]
        if command == "reuse":
            argv += ["--model", "qwen", "--sha", KEY[:10].upper()]
        code, doc = run(argv + list(args))
        self.assertEqual(code, 0 if error is None else error[0], doc)
        self.assertEqual(doc["ok"], error is None)
        if error:
            self.assertEqual(doc["error"]["code"], error[1], doc)
            return doc["error"]["detail"]
        return doc["result"]

    def test_incremental_lookup_then_full_reverification(self):
        self.cli("lookup", error=(3, "no_index"))
        self.assertFalse(self.db.exists())
        scan = self.cli("scan", "--require-complete")
        self.assertTrue(scan["complete"])
        self.assertEqual((scan["records"], scan["changed"], scan["previously_hashed"]), (1, 1, 0))
        self.assertEqual(self.cli("scan")["unchanged"], 1)
        result = self.cli("lookup", "--sha", KEY[:8].upper(), "--model", "qwen", "--details")
        self.assertFalse(result["verified_now"])
        item, = result["items"]
        self.assertFalse(item["hashed_at_scan"])
        self.assertEqual(item["state_sha256"], _sha(self.base.npz))
        self.assertEqual(item["recipe"]["tokenizer"], PIN["tokenizer"])
        hit = self.cli("reuse", "--weight", PIN["expected_sha256"], "--chunk", "0",
                       "--tokenizer", PIN["tokenizer"], "--config", PIN["config"],
                       "--worker", _sha(self.worker), "--recipe", item["recipe_sha256"],
                       "--array", "q12", "--array", "norm", "--position", "0", "--position", "1")
        self.assertTrue(hit["reusable"])
        self.assertEqual(hit["forward_calls"], 0)
        self.assertEqual(tuple(hit["arrays"]["q12"]), (2, 8, 256))
        self.assertEqual(hit["receipt_sha256"], _sha(self.base.receipt))
        self.assertEqual(Path(hit["paths"]["observations"]), self.base.npz)
        self.assertEqual(self.cli("scan", "--full")["previously_hashed"], 1)
        self.assertTrue(self.cli("lookup")["items"][0]["hashed_at_scan"])

    def test_probe_positions_characters_and_sealed_payload(self):
        self.fixture("base", value=1.5)
        self.cli("scan")
        options = ["--sha", KEY, "--model", "qwen"]
        report = self.cli("probe", *options, "--position", "1", "--position", "0", "--position", "1",
                          "--array", "h12", "--array", "q12")
        self.assertEqual(report["tokens"], 2)
        self.assertEqual(report["forward_calls"], 0)
        self.assertEqual(report["row_shapes"], {"h12": (1024,), "q12": (8, 256)})
        second, first = report["rows"]
        self.assertNotIn("text", second)
        self.assertIsNone(first["observed"])
        self.assertEqual(second["observed"]["predicted_at"], 0)
        self.assertAlmostEqual(second["observed"]["probability"], math.exp(-1))
        self.assertAlmostEqual(second["observed"]["surprisal_bits"], math.log2(math.e))
        self.assertEqual(second["vectors"]["h12"]["l2"], 1.5 * 32)
        self.assertEqual(second["vectors"]["q12"]["mean"], 1.5)
        self.assertEqual(second["vectors"]["q12"]["row_sha256"],
                         hashlib.sha256(struct.pack("<f", 1.5) * 2048).hexdigest())
        selected = self.cli("probe", *options, "--span", "1:2", "--text")["rows"]
        self.assertEqual([s["text"] for s in selected], ["乙"])
        self.assertEqual(selected[0]["vectors"], {})
        for span in ("0:0", "0:3", "-1:1", "1", "1:"):
            self.cli("probe", *options, "--span=" + span, error=(2, "invalid_argument"))
        self.cli("probe", *options, "--span", "-1:1", error=(2, "usage"))
        self.cli("probe", *options, "--position", "2", error=(4, "incompatible"))
        self.cli("probe", *options, "--position", "1", "--array", "q13", error=(4, "incompatible"))
        self.cli("probe", *options, "--position", "1", "--span", "0:1", error=(2, "usage"))
        self.base.npz.write_bytes(b"truncated")
        self.cli("probe", *options, "--position", "0", error=(4, "invalid_cache"))

    def test_overlapping_offsets_and_first_word(self):
        from traceweave.probe import _positions
        offsets = [[0, 1], [0, 1], [1, 3], [3, 5]]
        args = SimpleNamespace(position=None, span="0:2")
        self.assertEqual(_positions(args, offsets, 5), [0, 1, 2])
        args.span = "0:1"
        with self.assertRaises(ValueError):
            _positions(args, [[0, 1]] * 65, 1)

    def test_probe_rejects_inconsistent_original_probability(self):
        output = json.loads(self.base.output.read_bytes())
        output["logp"] = [-3.5]
        receipt = json.loads(self.base.receipt.read_bytes())
        receipt["files"]["output.json"] = _write(self.base.output, output)
        job = json.loads(self.base.job.read_bytes())
        job["receipts"][KEY] = _write(self.base.receipt, receipt)
        self.pins["base"][JOB] = _write(self.base.job, job)
        self.cli("scan", error=(4, "invalid_observations"))

    def test_missing_and_illegal_requests(self):
        self.cli("scan")
        self.cli("reuse", "--batch", "mediation", error=(3, "cache_miss"))
        self.cli("reuse", "--state", "0" * 64, error=(3, "cache_miss"))
        for option, value in [("--sha", "short"), ("--limit", "0"), ("--offset", "-1")]:
            with self.subTest(option=option):
                self.cli("lookup", option, value, error=(2, "invalid_argument"))
        for option, value in [("--state", ""), ("--chunk", "-1"), ("--state", "0" * 8),
                              ("--config", "x" * 64), ("--worker", "abc"), ("--weight", "short"),
                              ("--recipe", "1"), ("--tokenizer", "2")]:
            with self.subTest(option=option, value=value):
                self.cli("reuse", option, value, error=(2, "invalid_argument"))

    def test_unmet_requirements_include_recomputation_size(self):
        self.cli("scan")
        failure = self.cli("reuse", "--position", "-1", "--position", "2", "--array", "q11",
                           "--chunk", "128", "--weight", "0" * 64, error=(4, "incompatible"))
        self.assertFalse(failure["reusable"])
        self.assertCountEqual(failure["unmet"], ["weight", "position:-1", "position:2", "array:q11", "chunk"])
        self.assertEqual(failure["array_bytes_if_recaptured"], 2 * 36_864)

    def test_variants_kept_and_disambiguated(self):
        other = self.fixture("mediation", value=1.0)
        report = self.cli("scan", "--full")
        self.assertEqual((report["records"], report["windows"], report["distinct_states"],
                          report["variant_groups"]), (2, 1, 2, 1))
        result = self.cli("lookup", "--limit", "1", "--offset", "1")
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["by_batch"], {"base": 1, "mediation": 1})
        self.assertEqual(result["items"][0]["batch"], "mediation")
        self.cli("reuse", error=(6, "variant"))
        self.assertEqual(self.cli("reuse", "--batch", "base")["state_sha256"], _sha(self.base.npz))
        self.assertEqual(self.cli("reuse", "--state", _sha(other.npz).upper())["batch"], "mediation")

    def test_identical_copies_and_same_arrays_with_different_tokenizer(self):
        other = self.fixture("mediation")
        report = self.cli("scan")
        self.assertEqual((report["records"], report["distinct_states"], report["variant_groups"]), (2, 1, 0))
        self.assertTrue(self.cli("reuse")["reusable"])
        alternate = json.loads(other.job.read_bytes())
        alternate["pin"]["tokenizer"] = "4" * 64
        self.pins["mediation"][JOB] = _write(other.job, alternate)
        self.assertEqual(self.cli("scan")["changed"], 1)
        self.cli("reuse", "--state", _sha(other.npz), error=(6, "variant"))
        failure = self.cli("reuse", "--batch", "mediation", "--tokenizer", PIN["tokenizer"],
                           error=(4, "incompatible"))
        self.assertEqual(failure["unmet"], ["tokenizer"])

    def test_index_cannot_be_rebound(self):
        self.cli("scan")
        alternate = self.root / "other"
        alternate.mkdir()
        with patch.object(self, "source", alternate):
            self.cli("scan", error=(6, "other_roots"))
        self.assertTrue(self.cli("reuse")["reusable"])
        self.source.rename(self.root / "offline")
        self.cli("scan", error=(3, "missing_source"))
        self.assertEqual(self.cli("lookup")["total"], 1)

    def test_stale_row_and_updated_archive(self):
        self.cli("scan")
        before = self.cli("lookup")["items"][0]["state_sha256"]
        self.fixture("base", value=2.0)
        self.cli("reuse", error=(4, "invalid_cache"))
        self.assertEqual(self.cli("lookup")["items"][0]["state_sha256"], before)
        self.assertEqual(self.cli("scan")["changed"], 1)
        self.assertEqual(self.cli("reuse")["state_sha256"], _sha(self.base.npz))

    def test_changed_payload_with_original_size_and_mtime(self):
        self.cli("scan", "--full")
        npz = self.base.npz
        old = npz.stat()
        _arrays(npz, value=1.5)
        os.utime(npz, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertEqual(old.st_size, npz.stat().st_size)
        self.assertFalse(self.cli("lookup")["verified_now"])
        self.cli("reuse", error=(4, "invalid_cache"))
        report = self.cli("scan", "--full", error=(4, "invalid_observations"))
        self.assertEqual((report["removed"], report["invalid"]), (1, 1))
        self.cli("reuse", error=(3, "cache_miss"))

    def test_damaged_or_absent_member_is_removed_without_losing_other_batch(self):
        self.fixture("mediation", value=1.0)
        for member in ("job", "window", "receipt", "output", "npz"):
            with self.subTest(member=member):
                self.fixture("base")
                self.cli("scan", "--full")
                path = getattr(self.base, member)
                if member == "npz":
                    path.unlink()
                else:
                    path.write_bytes(b"broken")
                self.cli("reuse", "--batch", "base", error=(4, "invalid_cache"))
                report = self.cli("scan", error=(4, "invalid_observations"))
                self.assertEqual((report["invalid"], report["records"], report["removed"]), (1, 1, 1))
                self.assertEqual(self.cli("lookup")["by_batch"], {"mediation": 1})

    def test_bad_shape_offset_or_state_pin_even_when_receipt_matches(self):
        for field in ("wrong_shape", "bad_offsets", "bad_state"):
            with self.subTest(field=field):
                self.fixture("base", **{field: True})
                report = self.cli("scan", error=(4, "invalid_observations"))
                self.assertEqual(report["records"], 0)

    def test_missing_jobs_and_missing_windows_have_explicit_counts(self):
        other = self.fixture("mediation")
        self.cli("scan")
        other.job.unlink()
        report = self.cli("scan")
        self.assertFalse(report["complete"])
        self.assertEqual(report["missing_jobs"], ["mediation/" + JOB])
        self.assertEqual(report["removed"], 1)
        self.cli("scan", "--require-complete", error=(3, "incomplete"))
        self.fixture("mediation")
        other.npz.parent.rename(other.npz.parent.with_name("absent"))
        report = self.cli("scan", "--require-complete", error=(3, "incomplete"))
        self.assertEqual(report["missing_windows_in_jobs"], 1)

    def test_missing_volume_preserves_original_index(self):
        self.fixture("mediation")
        self.cli("scan")
        self.cache.rename(self.root / "offline")
        self.cli("scan", error=(3, "missing_cache"))
        self.assertEqual(self.cli("lookup")["total"], 2)
        self.cli("reuse", "--batch", "mediation", error=(4, "invalid_cache"))


if __name__ == "__main__":
    unittest.main()
