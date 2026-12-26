"""核对同一比较词的两种作用，复用四模型前向与续写读数。"""

import os, math, sys

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent.parent))

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
from pathlib import Path
from collections import Counter
import argparse
import json
import time
import hashlib
import numpy as np
from tokenizers import Tokenizer
import psutil
import four_readers as base

HERE = Path(__file__).resolve().parent
INHASH = "2f0ee4025fd20cc28dfb3bd359ae66a7da7ac52dcee8fafadd8ebccbd42f762f"
CORE = "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(k):
    root = (
        Path.home() / ".cache/huggingface/hub"
        if k == "dec"
        else Path("D:/model/OpenO1")
    )
    return root / base.FOLDERS[k]


class Tree:
    def __init__(self, t, rows, k):
        def enc(s):
            return t.encode(s, add_special_tokens=False).ids

        self.records = []
        self.targets = {}
        self.observe = []
        self.nodes = []
        transitions = {}

        def follow(seq):
            parent = -1
            for pos, token in enumerate(seq):
                ix = (parent, token)
                if ix not in transitions:
                    assert len(transitions) < 1800
                    transitions[ix] = len(transitions)
                    self.nodes.append((parent, token, pos))
                parent = transitions[ix]
            return parent

        self.key = k
        for row in rows:
            body = enc(row["body"])
            stem=row["body"]
            first=enc(stem[:stem.index(" than ")+5])
            second=enc(stem[:stem.rindex(" than ")+5])
            assert body[:len(first)]==first and body[:len(second)]==second
            self.observe.extend([follow(first),follow(body[:len(first)+1]),follow(second),follow(body)])
            for j, p in enumerate(row["prompts"]):
                ids = enc(p)
                if k == "bloom":
                    assert ids[: len(body)] == enc(row["body"] + "\n")
                    assert ids[: len(body) - 1] == body[:-1]
                    assert (
                        t.decode([body[-1]]) == "."
                        and t.decode([ids[len(body) - 1]]) == ".\n"
                    )
                else:
                    assert ids[: len(body)] == body
                self.observe.append(follow(ids))
                paths = []
                for name in [" No", " Yes"]:
                    extended = enc(p + name)
                    assert extended[: len(ids)] == ids and len(extended) > len(ids)
                    oneway = []
                    for pos in range(len(ids), len(extended)):
                        i = follow(extended[:pos])
                        oneway.append((i, extended[pos]))
                        self.targets.setdefault(i, len(self.targets))
                    paths.append(oneway)
                self.records.append((row["id"], j, len(ids), paths))
        self.parent, self.ids, self.pos = np.array(self.nodes, dtype=np.int64).T
        self.uses = Counter(self.parent)
        n = len(self.ids)
        self.forbidden = np.ones((n, n), dtype=bool)
        for i, h in enumerate(self.parent):
            assert h < i
            if h >= 0:
                self.forbidden[i] = self.forbidden[h]
            self.forbidden[i, i] = False
        assert np.array_equal((~self.forbidden).sum(axis=1), self.pos + 1)
        assert len(self.observe)==40 and len(self.records)==24
        addr=np.array(self.observe).reshape(4,10)
        assert len(set(addr[:,0]))==1 and len(set(addr[:,1]))==2
        assert len(set(addr[:,3]))==4 and len(set(addr[:,4:].flat))==24
        assert len(set(self.ids[addr[:,0]]))==len(set(self.ids[addr[:,2]]))==1
        assert len(set(self.ids[addr[:,4:]].flat))==1


def guard(threshold, checks, pause):
    for j in range(41 if pause else 1):
        vm = psutil.virtual_memory().available / 2**20
        if vm >= threshold:
            break
        if pause and j < 40:
            time.sleep(6)
        else:
            raise MemoryError(("available", vm, threshold))
    p = psutil.Process().memory_info()
    peak = getattr(p, "peak_wset", p.rss)
    checks.append([vm, peak])
    if peak > 550 * 2**20:
        raise MemoryError(("peak", peak))


def run(key, dry, only):
    assert (
        __debug__ and sha(base.__file__) == CORE and sha(HERE / "inputs.json") == INHASH
    )
    dat = json.loads((HERE / "inputs.json").read_bytes())
    fp = folder(key)
    checks = []
    guard(2300, checks, True)
    tk = Tokenizer.from_file(str(fp / "tokenizer.json"))
    cfg = json.loads((fp / "config.json").read_bytes())
    nl = 24 if key == "bloom" else cfg.get("text_config", cfg)["num_hidden_layers"]
    layers = [0, 1, nl // 2, nl]
    folderout = HERE / key
    if not dry:
        folderout.mkdir(exist_ok=True)
        [model] = list(fp.glob("*.safetensors"))
        assert sha(model) == base.HASH[key]
    for g in (f"{a:03}" for a in range(16)):
        if only and g not in only:
            continue
        t0 = time.perf_counter()
        checks = []
        guard(2600, checks, True)
        rows = [row for row in dat if row["id"][:3] == g]
        assert len(rows) == 4
        path = folderout / (g + ".json")
        saved = folderout / (g + ".npz")
        tree = Tree(tk, rows, key)
        print(key, g, len(tree.ids), len(tree.targets), flush=True)
        if dry:
            continue
        if path.exists() or saved.exists():
            raise FileExistsError(path)

        def check():
            guard(2100, checks, True)

        check()
        arrays = {}

        def capture(tree, x):
            layer = layers[len(arrays)]
            val = x[tree.observe].copy()
            assert val.shape[0] == 40 and np.isfinite(val).all()
            arrays[str(layer)] = val
            check()
            return layer

        base.geometry = capture
        with model.open("rb") as f:
            w = base.Weights(f, key)
            _, ans = base.run_model(w, tree, key, cfg, check)
        assert list(map(int, arrays)) == layers and len(ans) == 24
        check()
        with saved.open("xb") as fh:
            np.savez(fh, **arrays)
        info = dict(
            key=key,
            g=g,
            shape=list(arrays["0"].shape),
            layers=layers,
            obs=tree.observe,
            output_ids=tree.ids[tree.observe].tolist(),
            output_pos=tree.pos[tree.observe].tolist(),
            count=len(tree.ids),
            positions=len(tree.targets),
            raw=sum(e["length"] for e in ans),
            weight_bytes=w.count,
            arrays=sha(saved),
            input=INHASH,
            revision=base.FOLDERS[key],
            weight=base.HASH[key],
            tokenizer=sha(fp / "tokenizer.json"),
            config=sha(fp / "config.json"),
            core=CORE,
            script=sha(__file__),
            seconds=time.perf_counter() - t0,
            peak=max(i[1] for i in checks),
            available=min(i[0] for i in checks),
        )
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(
                dict(meta=info, answers=ans), f, ensure_ascii=False, allow_nan=False
            )
        print(
            "OK",
            round(info["seconds"], 3),
            round(info["peak"] / 2**20, 1),
            round(info["available"], 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "dec", "bloom", "smol"])
    p.add_argument("--dry", action="store_true")
    p.add_argument("--only", nargs="+", choices=[f"{a:03}" for a in range(16)])
    args = p.parse_args()
    run(args.model, args.dry, args.only)
