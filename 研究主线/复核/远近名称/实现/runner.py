"""Batched whole-document native-token prefix-tree passes."""

from pathlib import Path
import sys
import os
import time
import argparse
import hashlib
import json
from collections import Counter

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)

import numpy as np
import psutil
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
INHASH = "e0eae363b0f08e9645cd1909f4e031b37183fd12c7f88585bb6737cb597977ba"
GROUPHASH = "43d69fe600eba20a565245ba3c8ba279c1d7f4947b08af244acb5dd9e4453654"
CORE = "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"
BATCHES = [f"{i:03d}" for i in range(37)]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_core():
    for path in (HERE / "four_readers.py", HERE.parent / "four_readers.py"):
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("four_readers.py")


CORE_PATH = find_core()
sys.path.insert(0, str(CORE_PATH.parent))
import four_readers as base

assert Path(base.__file__).resolve() == CORE_PATH


def folder(key):
    root = (
        Path.home() / ".cache/huggingface/hub"
        if key == "dec"
        else Path("D:/model/OpenO1")
    )
    return root / base.FOLDERS[key]


def guard(limit, history):
    for _ in range(51):
        free = psutil.virtual_memory().available / 2**20
        pm = psutil.Process().memory_info()
        peak = getattr(pm, "peak_wset", pm.rss) / 2**20
        if peak > 800:
            raise MemoryError(peak)
        if free >= limit:
            history.append((free, peak))
            return
        time.sleep(5)
    raise MemoryError(free)


class Tree:
    def __init__(self, tokenizer, records):
        self.records = records
        self.nodes_parent = []
        self.nodes_ids = []
        self.nodes_pos = []
        transitions = {}
        flat_nodes = []
        self.refs = []

        for record in records:
            assert isinstance(record, list) and len(record) == 7
            month, parent_id, version, local_name, text, name_start, name_end = record
            assert isinstance(month, str) and isinstance(parent_id, int)
            assert isinstance(version, str) and isinstance(local_name, str)
            assert isinstance(text, str) and text
            assert isinstance(name_start, int) and isinstance(name_end, int)
            assert 0 <= name_start < name_end <= len(text)

            encoded = tokenizer.encode(text, add_special_tokens=False)
            ids = encoded.ids
            assert tokenizer.decode(ids, skip_special_tokens=False) == text
            n = len(ids)
            assert 0 < n <= 3450
            offsets = encoded.offsets
            assert len(offsets) == n

            inds = [
                i
                for i, (u, v) in enumerate(offsets)
                if v > name_start and u < name_end
            ]
            assert inds and inds == list(range(inds[0], inds[-1] + 1))
            u = offsets[inds[0]][0]
            v = offsets[inds[-1]][1]
            assert 0 < inds[0] and u <= name_start and v >= name_end

            seq_nodes = []
            parent = -1
            for pos, token in enumerate(ids):
                key = (parent, int(token))
                node = transitions.get(key)
                if node is None:
                    assert len(self.nodes_ids) < 3300, "tree nodes exceed 3300"
                    node = len(self.nodes_ids)
                    transitions[key] = node
                    self.nodes_parent.append(parent)
                    self.nodes_ids.append(int(token))
                    self.nodes_pos.append(pos)
                else:
                    assert self.nodes_parent[node] == parent
                    assert self.nodes_ids[node] == int(token)
                    assert self.nodes_pos[node] == pos
                seq_nodes.append(node)
                parent = node

            child_nodes = [
                seq_nodes[i] for i in range(inds[0], inds[-1] + 1)
            ]
            flat_start = len(flat_nodes)
            flat_nodes.extend(child_nodes)
            flat_end = len(flat_nodes)
            assert flat_end - flat_start == inds[-1] + 1 - inds[0]
            self.refs.append(
                [
                    int(inds[0]),
                    int(inds[-1] + 1),
                    int(flat_start),
                    int(flat_end),
                ]
            )

        assert self.nodes_ids
        self.parent = np.asarray(self.nodes_parent, dtype=np.int64)
        self.ids = np.asarray(self.nodes_ids, dtype=np.int64)
        self.pos = np.asarray(self.nodes_pos, dtype=np.int64)
        self.uses = Counter(self.parent)
        self.flat_nodes = np.asarray(flat_nodes, dtype=np.int64)
        assert 0 < len(self.ids) <= 3300

        n = len(self.ids)
        self.forbidden = np.ones((n, n), dtype=bool)
        for i, parent in enumerate(self.parent):
            assert parent < i
            if parent >= 0:
                self.forbidden[i] = self.forbidden[parent]
            self.forbidden[i, i] = False
        assert np.array_equal((~self.forbidden).sum(axis=1), self.pos + 1)

        cursor = 0
        for left, right, start, end in self.refs:
            assert left > 0 and right > left
            assert start == cursor and end - start == right - left
            cursor = end
        assert cursor == len(self.flat_nodes)

        state_row = {}
        flat_rows = []
        for node in flat_nodes:
            parent = int(self.parent[node])
            assert parent >= 0
            if parent not in state_row:
                state_row[parent] = len(state_row)
            flat_rows.append(state_row[parent])
        self.targets = {parent: row for parent, row in state_row.items()}
        self.flat_rows = np.asarray(flat_rows, dtype=np.int64)
        assert len(self.flat_rows) == len(self.flat_nodes)


def score(weights, tree, hidden):
    ans = tree.ids[tree.flat_nodes]
    assert np.all((ans >= 0) & (ans < weights.vocab))
    raw = np.full(len(ans), np.nan)
    logz = np.full(len(hidden), -np.inf, dtype="f8")
    rows_for_obs = tree.flat_rows
    for i in range(0, weights.vocab, 1024):
        weight = weights(weights.embed, i, min(1024, weights.vocab - i))
        logits = (hidden @ weight.T).astype("f8")
        rows = np.flatnonzero((ans >= i) & (ans < i + len(weight)))
        raw[rows] = logits[rows_for_obs[rows], ans[rows] - i]
        high = logits.max(axis=1)
        logz = np.logaddexp(
            logz, high + np.log(np.exp(logits - high[:, None]).sum(axis=1))
        )
    diff = raw - logz[rows_for_obs]
    assert np.isfinite(diff).all() and np.max(diff) < 1.0e-6
    return diff.tolist()


def run(key, dry, only):
    assert __debug__ and sha(CORE_PATH) == CORE
    assert sha(HERE / "inputs.json") == INHASH
    assert sha(HERE / "groups.json") == GROUPHASH
    cases = json.loads((HERE / "cases.json").read_bytes())
    assert isinstance(cases, dict) and list(cases) == BATCHES
    for records in cases.values():
        assert isinstance(records, list) and records
        for record in records:
            assert isinstance(record, list) and len(record) == 7

    path = folder(key)
    guard(2300, [])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    config = json.loads((path / "config.json").read_bytes())
    layers = [0, 1, 16, 32] if key == "smol" else [0, 1, 12, 24]
    if not dry:
        [model] = list(path.glob("*.safetensors"))
        assert sha(model) == base.HASH[key]
        (HERE / key).mkdir(exist_ok=True)

    width = []
    for g, records in cases.items():
        if only and g not in only:
            continue
        started = time.perf_counter()
        history = []
        guard(2150, history)
        tree = Tree(tokenizer, records)
        width.append((len(tree.ids), len(tree.flat_nodes)))
        if dry:
            continue

        output = HERE / key / g
        saved = output.with_suffix(".npz")
        assert not saved.exists() and not output.with_suffix(".json").exists()

        def check():
            guard(1750, history)

        values = {}

        def capture(current, states):
            layer = layers[len(values)]
            array = states[current.flat_nodes].copy()
            assert array.shape[0] == len(current.flat_nodes)
            assert np.isfinite(array).all()
            values[str(layer)] = array
            check()
            return layer

        base.geometry = capture
        base.scores = score
        with model.open("rb") as stream:
            weights = base.Weights(stream, key)
            _, lp = base.run_model(weights, tree, key, config, check)
        check()
        assert list(values) == list(map(str, layers))
        assert len(lp) == len(tree.flat_nodes)

        with saved.open("xb") as stream:
            np.savez(stream, **values)
        info = dict(
            key=key,
            g=g,
            core=CORE,
            input=INHASH,
            script=sha(__file__),
            revision=base.FOLDERS[key],
            tokenizer=sha(path / "tokenizer.json"),
            config=sha(path / "config.json"),
            weight=base.HASH[key],
            arrays=sha(saved),
            weight_bytes=weights.count,
            count=len(tree.ids),
            obs=tree.flat_nodes.tolist(),
            ids=tree.ids[tree.flat_nodes].tolist(),
            refs=tree.refs,
            lp=lp,
            layers=layers,
            seconds=time.perf_counter() - started,
            min_free=min(a for a, b in history),
            peak=max(b for a, b in history),
        )
        with output.with_suffix(".json").open("x", encoding="utf8") as stream:
            json.dump(info, stream, allow_nan=False)
        print(
            "ok",
            key,
            g,
            len(lp),
            round(info["min_free"]),
            round(info["peak"]),
            round(info["seconds"], 1),
            flush=True,
        )
        del tree, values

    if dry:
        print(
            key,
            len(width),
            max((a for a, b in width), default=0),
            max((b for a, b in width), default=0),
            sum(a for a, b in width),
            sum(b for a, b in width),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=base.FOLDERS)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--only", nargs="+", choices=BATCHES)
    args = parser.parse_args()
    run(args.key, args.dry, args.only)
