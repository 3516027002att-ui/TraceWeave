"""合成一窗，只在内存中组装原生文件和两条封印链。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from traceweave import replay
from traceweave.common import MODELS, ROOT, Problem

try:
    import numpy as np
except ImportError:
    np = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


TEXT = b"Alpha beta gamma .25"
KEY = sha(TEXT)
SCRIPTS = {
    "locate.py": "098a355f5daa54f6b451e14287daadbe592ae953fe2478d5932b4c3e7ac38e51",
    "surface.py": "a605ef4418143821cc3ab83c98b01a23b9c059c38d97e04a588b66f924e939e8",
}


def fixture(fault=None):
    med = Path("source") / replay.MED
    old = med / "old"
    run = Path("cache") / replay.RUNS / "qwen"
    job = old / "blind/qwen/r1"
    fs = {med / k: (ROOT / replay.MED / k).read_bytes() for k in SCRIPTS}

    def put(path, data):
        blob = data if isinstance(data, bytes) else json.dumps(data).encode()
        fs[path] = blob
        return sha(blob)

    put(old / "text" / (KEY + ".txt"), TEXT)
    plan = put(old / "plan.json", dict(batch="old", order=[KEY]))
    criteria = put(old / "criteria.json", dict(pins=SCRIPTS))
    code = {n: sha(n.encode()) for n in ("record.py", "pool.py", "operations.md",
                                         "decisions/collect_states.py")}
    pin = dict(tokenizer="a" * 64, expected_sha256="b" * 64)
    lock = dict(plan=plan, scripts=SCRIPTS, code=code, batch="old", models=dict.fromkeys(MODELS, pin))
    forward = put(old / "forward.json", dict(lock=lock))

    z = {name: np.zeros((4, 1, 2) if name[0] in "qk" else (4, 2), dtype="f4")
         for name in ("h0", "norm", "q12", "k12", "h12", "qend", "kend", "hend")}
    if fault == "position":
        z["q12"] = z["q12"][:-1]
    buf = io.BytesIO()
    np.savez(buf, **z)
    out = dict(ids=[1, 2, 3, 4], offsets=[[0, 5], [5, 10], [10, 16], [16, 20]], logp=[-1.] * 3)
    files = {"observations.npz": put(run / KEY / "observations.npz", buf.getvalue()),
             "output.json": put(run / KEY / "output.json", out)}
    weight = "c" * 64 if fault == "weight" else pin["expected_sha256"]
    receipt = put(run / KEY / "receipt.json", dict(model="qwen", size=4, sha=KEY, weight=weight, files=files))
    before = {f"text/{KEY}.txt": KEY, "record.py": code["record.py"]}
    done = dict(group="old", model="qwen", rc=0, before=before, inputs=[KEY], receipts={KEY: receipt},
                pin=pin, worker=code["record.py"], launcher=code["pool.py"], ops=code["operations.md"])
    log = put(run / "r1.done.json", done)
    state = dict(files={KEY: files}, logs={"r1.done.json": log})
    states = put(old / "states.json", dict(plan=plan, adapter=code["decisions/collect_states.py"],
                                            pins=code, models=dict.fromkeys(MODELS, state)))

    inputs = {**SCRIPTS, "tokenizer.json": pin["tokenizer"],
              **{f"data/{KEY}/{k}": v for k, v in {**files, "input.txt": KEY}.items()}}
    if fault == "inputs":
        inputs[f"data/{KEY}/observations.npz"] = "f" * 64
    start = put(job / "start.json", dict(entry="locate.py", args=["qwen"], inputs=inputs,
                                          pin=dict(lock=forward, observations=states, model="qwen")))
    rank = {name: [[2, 1, 0]] * 3 for name in ("near", "content", "syntax", "parallel", "native")}
    rank.update({name: [[2, 0, 1]] * 3 for name in ("h12", "hend", "hidden")})
    rank["geo"] = [[0, 1, 2]] * 3
    if fault == "rank":
        rank["syntax"][2] = [1, 2, 0]  # 首位不变，交换次席和末席。
    proposal = dict(sha=KEY, model="qwen", n=4, words=[[0, 5, "Alpha"], [6, 10, "beta"], [11, 16, "gamma"]],
                    locations=[[17, 20]], spans=[[3, 4], [0, 1], [1, 2], [2, 3]], ranks=[rank])
    name = KEY + ".json"
    result = put(job / name, proposal)
    receipt = put(job / "done.json", dict(start=start, rc=0, stop=None, outputs={name: result}))
    seal = put(job.parent / "seal.json", dict(receipt=receipt, tag="r1"))
    info = dict(tag="r1", receipt=receipt, seal=seal)
    blind = put(old / "blind.json", dict(lock=forward, states=states, models=dict.fromkeys(MODELS, info)))
    root = put(old / "scored.json", dict(criterion=criteria, plan=plan, development=True, blind=blind))
    return fs, root


@unittest.skipIf(np is None, "回放需要 NumPy")
class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        replay.register(self.parser.add_subparsers(required=True))

    def invoke(self, fs, root, prefix=KEY[:12]):
        args = self.parser.parse_args(["replay", "--source", "source", "--cache", "cache",
                                       "--model", "qwen", "--sha", prefix])
        with patch.object(Path, "read_bytes", lambda path: fs[path]), patch.object(replay, "SCORED", root):
            return args.handler(args)

    def all_windows(self, args=(), fault=None):
        fs, root = fixture(fault)
        req = self.parser.parse_args(["replay", "--source", "source", "--cache", "cache",
                                      "--all", *args])
        with patch.object(Path, "read_bytes", lambda path: fs[path]), patch.object(replay, "SCORED", root):
            return req.handler(req)

    def test_all_with_model_is_counted_but_does_not_claim_all_model_pin(self):
        report = self.all_windows(["--model", "qwen"])
        self.assertFalse(report["counts_pinned"])
        self.assertEqual((report["observations"], report["rank_lists"]), (1, 27))
        expected = '{"forward_calls":0,"input":"' + KEY + '","models":1,"rank_lists":27}\n'
        self.assertEqual(report["counts_sha256"], sha(expected.encode()))
        self.assertEqual(report["forward_calls"], 0)
        self.assertTrue(report["rankings_equal"])
        self.assertNotIn("Alpha", str(report))

    def test_all_fails_on_mismatch_at_non_top_rank_and_identifies_window(self):
        with self.assertRaises(Problem) as caught:
            self.all_windows(["--model", "qwen"], "rank")
        self.assertEqual(caught.exception.detail["input"], KEY)
        self.assertEqual(caught.exception.detail["finished"], 0)

    def test_all_model_counts_must_match_pin(self):
        with patch.object(replay, "_one", return_value={"rank_lists": 1}):
            with self.assertRaises(Problem) as caught:
                self.all_windows()
            self.assertIn("计数", str(caught.exception))
            with patch.object(replay, "ROLLUP", caught.exception.detail["got"]):
                self.assertTrue(self.all_windows()["counts_pinned"])

    def test_full_window_with_sealed_offsets_and_no_hooks(self):
        before = sys.path[:]
        with patch.object(sys, "addaudithook", side_effect=AssertionError("不应安装全局钩子")):
            result = self.invoke(*fixture(), prefix=KEY.upper())
        self.assertEqual(before, sys.path)
        self.assertNotIn("Alpha", json.dumps(result, allow_nan=False))
        self.assertEqual(result["input_sha256"], KEY)
        self.assertEqual(result["forward_calls"], 0)
        self.assertEqual(result["rank_lists"], 27)
        self.assertEqual(result["models"][0]["preceding_word"],
                         dict(eligible=1, hidden_mediator_top_tie_inclusive=0))

    def test_each_required_file_is_sealed(self):
        fs, root = fixture()
        for path, content in fs.items():
            with self.subTest(path=path), self.assertRaises(Problem) as ctx:
                self.invoke({**fs, path: content + b" "}, root)
            self.assertEqual(ctx.exception.code, "integrity")
            self.assertEqual(ctx.exception.exit_code, 4)

    def test_inconsistent_receipts_or_replay_fail_even_if_remanifested(self):
        for fault in ("weight", "inputs", "position", "rank"):
            with self.subTest(fault=fault), self.assertRaises(Problem) as ctx:
                self.invoke(*fixture(fault))
            self.assertEqual(ctx.exception.code, "integrity")

    def test_empty_or_unknown_prefix_cannot_fall_back_to_first_window(self):
        fs, root = fixture()
        for prefix in ("", "ffffffff", "../bogus"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                self.invoke(fs, root, prefix=prefix)

    def test_missing_numpy_has_an_actionable_error(self):
        fs, root = fixture()
        with patch.dict(sys.modules, {"numpy": None}), self.assertRaisesRegex(OSError, "NumPy"):
            self.invoke(fs, root)

    def test_comparison_excludes_no_preceding_word_and_includes_ties(self):
        row = {name: [[0, 0]] * 3 for name in replay.METHODS}
        result = dict(words=[[5, 6, "A"], [7, 8, "B"]], locations=[[0, 3], [9, 12]],
                      n=4, ranks=[row, row])
        stats = replay._compare(result, result, "qwen")
        self.assertEqual(stats["preceding_word"], dict(eligible=1, hidden_mediator_top_tie_inclusive=1))
