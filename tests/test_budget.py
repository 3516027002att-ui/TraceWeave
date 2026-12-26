"""Offline command-contract checks for storage estimates."""

import argparse
import io
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from traceweave import budget
from traceweave.common import Problem


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        budget.register(self.parser.add_subparsers(required=True))
        self.usage = self.enterContext(patch.object(budget.shutil, "disk_usage"))
        self.usage.return_value = SimpleNamespace(free=10**12)

    def invoke(self, *arguments):
        args = self.parser.parse_args(["budget", *arguments])
        result = args.handler(args)
        json.dumps(result, allow_nan=False)
        return result

    def plan(self, obj):
        raw = obj if isinstance(obj, str) else json.dumps(obj)
        with patch("sys.stdin", io.StringIO(raw)):
            return self.invoke("--plan", "-")

    def test_four_model_reference_prices(self):
        result = self.invoke("--each", "100000")
        self.assertTrue(result["fits"])
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["array_bytes"], 13_209_600_000)
        self.assertEqual(result["peak_bytes"], result["array_bytes"])
        self.assertEqual(result["bytes_per_token"], {
            "qwen": 36_864, "dec": 36_864, "bloom": 32_768, "smol": 25_600,
        })
        with patch.object(budget, "read_json", return_value={
            "targets": [{"path": ".", "tokens": {
                "Qwen": 182, "decider": 182, "BLOOM": 160, "SmolLM2": 181,
            }}],
        }):
            self.assertEqual(self.invoke("--plan", __file__)["array_bytes"], 23_294_976)

    def test_cache_and_temp_only_charge_new_work(self):
        result = self.invoke(
            "--tokens", "qwen=12", "--cached", "QWEN=10",
            "--tokens", "BLOOM=5", "--cached", "bloom=5",
            "--container-bytes", "100", "--native-bytes", "30", "--proposal-bytes", "5",
            "--temp-bytes", "20", "--parallel", "4",
        )
        self.assertEqual(result["array_bytes"], 2 * 36_864)
        self.assertEqual(result["peak_bytes"], 2 * 36_864 + 135 + 80)
        target, = result["targets"]
        self.assertEqual(target["models"]["bloom"]["uncached"], 0)
        self.assertEqual(target["models"]["qwen"]["uncached"], 2)
        self.assertEqual(target["temp_peak_bytes"], 80)
        self.assertEqual(target["volume"], target["temp_volume"])

    def test_same_volume_combines_sibling_directories_at_exact_limit(self):
        self.usage.return_value = SimpleNamespace(free=1000)
        absent = Path("tests") / "traceweave-missing-plan-dir"
        self.assertFalse(absent.exists())
        result = self.plan({
            "reserve_bytes": 999, "budget_bytes": 900,
            "targets": [
                {"path": str(absent), "tokens": {"qwen": 0}, "native_bytes": 500},
                {"path": "traceweave", "tokens": {"bloom": 0},
                 "temp_path": "tests", "temp_bytes": 200, "parallel": 2},
            ],
            "volumes": [{"path": ".", "reserve_bytes": 100, "budget_bytes": 900}],
        })
        self.assertFalse(absent.exists())
        self.usage.assert_called_once()
        volume, = result["volumes"]
        self.assertEqual(volume["peak_bytes"], 900)
        self.assertEqual(volume["free_after_bytes"], 100)
        self.assertEqual(volume["reserve_bytes"], 100)
        self.assertTrue(result["fits"])

    def test_split_scratch_volume_reports_all_shortfalls(self):
        def resolve(raw, label):
            return raw, Path(raw), 42 if raw == "scratch" else 91

        self.usage.side_effect = lambda path: SimpleNamespace(
            free=1000 if path.name == "scratch" else 100_000
        )
        with patch.object(budget, "_directory", side_effect=resolve), self.assertRaises(Problem) as cm:
            self.plan({
                "reserve_bytes": 100, "budget_bytes": 33_700,
                "targets": [
                    {"path": "results", "tokens": {"bloom": 1}, "temp_path": "scratch",
                     "temp_bytes": 300, "parallel": 3},
                    {"path": "scratch", "tokens": {"qwen": 0}, "proposal_bytes": 50},
                ],
                "volumes": [{"path": "scratch", "budget_bytes": 920}],
            })
        err = cm.exception
        self.assertEqual((err.code, err.exit_code), ("over_budget", 5))
        result = err.detail
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["fits"])
        self.assertEqual(result["peak_bytes"], 33_718)
        self.assertEqual(result["array_bytes"], 32_768)
        self.assertEqual(self.usage.call_count, 2)
        self.assertEqual([v["peak_bytes"] for v in result["volumes"]], [32_768, 950])
        self.assertEqual(result["reasons"], [
            {"code": "insufficient_space", "volume": "42", "shortfall_bytes": 50},
            {"code": "volume_budget_exceeded", "volume": "42", "shortfall_bytes": 30},
            {"code": "batch_budget_exceeded", "shortfall_bytes": 18},
        ])

    def test_zero_budget_means_zero_bytes(self):
        with self.assertRaises(Problem) as cm:
            self.invoke("--tokens", "smollm2=1", "--budget-bytes", "0")
        self.assertEqual(cm.exception.detail["reasons"][0]["shortfall_bytes"], 25_600)
        result = self.invoke("--tokens", "smol=1", "--cached", "smollm2=1",
                             "--budget-bytes", "0")
        self.assertEqual(result["peak_bytes"], 0)

    def test_bad_quick_inputs_are_rejected(self):
        for args in [
            ["--tokens", "qwen=1", "--tokens", "QWEN=2"],
            ["--tokens", "dec=1", "--tokens", "decider=1"], ["--tokens", "other=2"], ["--tokens", "qwen"],
            ["--each", "2", "--cached", "qwen=3"], ["--each", "1.5"],
            ["--each", "1", "--parallel", "0"], ["--each", "1", "--reserve-bytes", "-3"],
            ["--plan", "-", "--budget-bytes", "100"], ["--each", "1", "--target", ""],
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.invoke(*args)

    def test_invalid_plans_are_rejected(self):
        target = {"path": ".", "tokens": {"bloom": 1}}
        for obj in [
            None, [], {}, {"targets": []}, {"targets": [None]},
            '{"targets": [], "targets": []}', {"targets": [target], "volumes": {}},
            {"targets": [target], "budget_bytes": None},
            {"targets": [target], "volumes": [{"path": "."}]},
            {"targets": [target], "volumes": [
                {"path": ".", "reserve_bytes": 0}, {"path": "tests", "budget_bytes": 1},
            ]},
            {"targets": [target], "reserve_bytes": -1},
            {"targets": [target], "reserve_byes": 0},
            *({"targets": [target | fields]} for fields in (
                {"path": __file__}, {"path": 0}, {"path": "a\x00b"}, {"tokens": {}},
                {"tokens": {"bloom": 1, "BLOOM": 2}}, {"tokens": {"qwen": True}},
                {"cached": {"qwen": 1}}, {"cached": {"bloom": 2}}, {"cached": []},
                {"temp_bytes": -1}, {"parallel": 0}, {"parallel": 1.5},
                {"native_bytes": 2**63}, {"container_bytes": "1"}, {"proposals_bytes": 2},
            )),
        ]:
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                self.plan(obj)

    def test_plan_requires_regular_file_or_pipe(self):
        with self.assertRaises(ValueError):
            self.invoke("--plan", ".")
        with patch("sys.stdin", None), self.assertRaises(ValueError):
            self.invoke("--plan", "-")
        with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(
            b'{"targets":[{"path":".","tokens":{"smol":1}}]}'
        ))) as stdin:
            self.addCleanup(stdin.close)
            self.assertEqual(self.invoke("--plan", "-")["array_bytes"], 25_600)

    @unittest.skipUnless(os.name == "nt", "Windows 路径")
    def test_invalid_windows_paths(self):
        for path in ["NUL", "CON", "aux.txt", "C:unrooted", "tmp:stream", "x?y", "x."]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.invoke("--target", path, "--each", "1")

    def test_interactive_stdin_is_rejected(self):
        with patch("sys.stdin") as stdin, self.assertRaises(ValueError):
            stdin.isatty.return_value = True
            self.invoke("--plan", "-")
        stdin.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
