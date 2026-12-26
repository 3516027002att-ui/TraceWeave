"""从两个真实启动入口核对离线 CLI 的进程契约与证据索引。"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import 读 as archive
from traceweave import __version__
from traceweave.__main__ import run
from traceweave.common import ROOT


class CLITest(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="迹织 test ")))

    def invoke(self, *argv, script=False, stdin=b"", status=0, error=None):
        entry = [str(ROOT / "tw.py")] if script else ["-m", "traceweave"]
        # 不继承 PYTHONPATH，不加载第三方包，真实管道按字节核对 UTF-8 和物理行数。
        proc = subprocess.run(
            [sys.executable, "-B", "-E", "-S", "-X", "utf8", *entry, *argv],
            cwd=self.cwd if script else ROOT, input=stdin, capture_output=True, timeout=30,
        )
        self.assertEqual(proc.stderr, b"")
        self.assertEqual(proc.returncode, status, proc.stdout)
        self.assertTrue(proc.stdout.endswith(b"\n"))
        self.assertEqual(proc.stdout.count(b"\n"), 1)
        doc = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(doc["schema"], 1)
        self.assertEqual(doc["version"], __version__)
        self.assertEqual(doc["command"], argv[0] if argv and not argv[0].startswith("-") else None)
        self.assertIs(doc["ok"], status == 0)
        if status:
            self.assertNotIn("result", doc)
            self.assertEqual(doc["error"]["code"], error)
            self.assertTrue(doc["error"]["message"])
            return doc["error"]
        self.assertNotIn("error", doc)
        return doc["result"]

    def test_absolute_launcher_from_other_cwd_matches_module_and_finds_snapshot(self):
        args = ("evidence", "--id", "53", "--lines")
        result = self.invoke(*args, script=True)
        self.assertEqual(result, self.invoke(*args))
        self.assertEqual(list(self.cwd.iterdir()), [])
        self.assertEqual((result["total"], result["offset"]), (1, 0))
        item, = result["items"]
        self.assertEqual((item["id"], item["topic"], item["lines"]), ("53", "深度不可辨", "40-44,51-53"))
        self.assertEqual(item["path"], "研究主线/从增量Token到逻辑网.md")
        lines = (ROOT / item["path"]).read_text(encoding="utf-8-sig").splitlines()
        expected = "\n".join([*lines[39:44], "…", *lines[50:53]])
        self.assertEqual(item["excerpt"], expected)
        self.assertEqual(item["excerpt_sha256"], hashlib.sha256(expected.encode()).hexdigest())
        self.assertTrue(item["excerpt_sha256"].startswith("ba27f81e472a2f5e8222"))

    def test_help_and_version_are_json_even_with_multiline_help(self):
        for script in (True, False):
            with self.subTest(script=script):
                root = self.invoke("--help", script=script)["help"]
                self.assertIn("迹织", root)
                self.assertIn("\n", root)
                self.assertIn("evidence", root)
                self.assertEqual(self.invoke("--version", script=script), {"version": __version__})
        help_text = self.invoke("evidence", "--help", script=True)["help"]
        for option in ("--id", "--query", "--lines", "--offset", "--limit"):
            self.assertIn(option, help_text)

    def test_usage_errors_unknown_and_abbreviated_options_do_not_print_plaintext(self):
        cases = [(), ("bogus",), ("replay", "--all", "--sha", "01152c52"),
                 ("evidence", "--unknown"), ("evidence", "--qu", "Token"),
                 ("evidence", "--limit", "x"), ("evidence", "--id", "1", "--query", "取证")]
        for i, args in enumerate(cases):
            with self.subTest(args=args):
                problem = self.invoke(*args, script=bool(i % 2), status=2, error="usage")
                self.assertIn("traceweave", problem["detail"]["usage"])

    def test_real_ids_are_strings_and_related_commands_keep_distinct_scopes(self):
        first = self.invoke("evidence", "--id", "1")["items"][0]
        self.assertEqual(first["id"], "01")
        self.assertEqual(first["topic"], "取证")
        self.assertEqual(set(first), {"id", "path", "topic", "lines", "summary", "excerpt_sha256"})
        page = self.invoke("evidence", "--id", "276-279", "--offset", "1", "--limit", "2")
        self.assertEqual((page["total"], page["offset"]), (4, 1))
        self.assertEqual([item["id"] for item in page["items"]], ["277", "278"])
        proposal, budget = page["items"]
        self.assertEqual(proposal["topic"], "数值角色")
        self.assertEqual(proposal["related"]["scope"], "mediation/old")
        self.assertEqual(proposal["related"]["command"], ["replay", "--sha", "01152c527507"])
        self.assertEqual(budget["related"]["command"], ["budget", "--each", "100000"])
        self.assertEqual(self.invoke("evidence", "--id", "1-2", "--offset", "2"),
                         {"total": 2, "offset": 2, "items": []})

    def test_keyword_matches_path_topic_or_summary_and_preserves_total(self):
        page = self.invoke("evidence", "--query", "  逻辑网  ", "--limit", "1", "--offset", "1")
        self.assertGreaterEqual(page["total"], 2)
        self.assertEqual([item["id"] for item in page["items"]], ["53"])
        self.assertEqual(self.invoke("evidence", "--query", "tOkEn", "--limit", "1")["items"][0]["id"], "53")
        for term in ("数值角色", "标准误同印"):
            with self.subTest(term=term):
                hits = self.invoke("evidence", "--query", term, "--limit", "300")
                self.assertIn("277", [item["id"] for item in hits["items"]])
        self.assertEqual(self.invoke("evidence", "--query", "不存在的条目_f6ac81")["total"], 0)

    def test_reversed_malformed_and_unknown_ranges_have_different_exit_codes(self):
        for value in ("0", "9-2", "1--2", "x", "1-"):
            with self.subTest(value=value):
                self.invoke("evidence", "--id", value, status=2, error="invalid_argument")
        for option, value in (("--query", " "), ("--limit", "0"), ("--limit", "301"), ("--offset", "-1")):
            with self.subTest(option=option, value=value):
                code, doc = run(["evidence", option, value])
                self.assertEqual((code, doc["error"]["code"]), (2, "invalid_argument"))
        self.invoke("evidence", "--id", "999999", status=3, error="not_found")
        self.invoke("evidence", "--id", "279-999999", "--limit", "1", status=3, error="not_found")

    def test_changed_excerpt_stops_even_without_lines_flag(self):
        original = archive.lines

        def drift(path):
            rows = original(path)
            if path.name == "从增量Token到逻辑网.md":
                rows[50] += "临时变动"
            return rows

        with patch.object(archive, "lines", side_effect=drift):
            code, doc = run(["evidence", "--id", "53"])
        self.assertEqual((code, doc["error"]["code"]), (4, "evidence_mismatch"))
        self.assertIs(doc["ok"], False)
        self.assertNotIn("result", doc)
        self.assertNotIn("临时变动", json.dumps(doc, ensure_ascii=False))

    def test_utf8_budget_pipe_uses_callers_cwd_and_rejects_bad_input(self):
        plan = {"targets": [{"path": "试算 目录", "tokens": {"qwen": 3, "smol": 2},
                             "cached": {"qwen": 2}, "temp_bytes": 11, "parallel": 3}]}
        args = ("budget", "--plan", "-")
        raw = json.dumps(plan, ensure_ascii=False).encode()
        result = self.invoke(*args, stdin=raw, script=True)
        expected = 36_864 + 2 * 25_600 + 33
        self.assertEqual(result["peak_bytes"], expected)
        self.assertEqual(Path(result["targets"][0]["path"]), (self.cwd / "试算 目录").resolve())
        self.assertEqual(list(self.cwd.iterdir()), [])
        plan["budget_bytes"] = expected - 1
        err = self.invoke(*args, stdin=json.dumps(plan).encode(), status=5, error="over_budget")
        self.assertIn({"code": "batch_budget_exceeded", "shortfall_bytes": 1}, err["detail"]["reasons"])
        duplicate = b'{"targets":[],' + raw[1:]  # 保留最后一个值会让此计划错误地通过。
        for bad in (b"", b"{", duplicate):
            with self.subTest(raw=bad):
                self.invoke(*args, stdin=bad, status=2, error="invalid_argument")
