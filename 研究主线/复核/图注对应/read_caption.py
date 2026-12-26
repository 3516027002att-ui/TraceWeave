"""从图注的两列和后写的规则取得固定位置内积、续词对数概率。只运行 Qwen 的小型开发检查。"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
import numpy as np
import psutil
import tokenizers

ROOT = Path(__file__).resolve().parent
SPEC = "86d303dbfdab0f038c9a28c586154a97325730917bc6de4dbc7a7b8d2816be16"
CORE = "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"
INPUT = "4546bc20222e10a49bef1ba47b690c0e7ec6f9950534040a762aca0d8f510934"
ENDS = {
    "R": ", respectively.",
    "D": ". The first symbol denotes the first group and the second symbol denotes the second group.",
    "V": ". The first symbol denotes the second group and the second symbol denotes the first group.",
    "U": ", in no specified order.",
}
QUERIES = [
    " Here, the " + mark + " indicate the extreme values for the"
    for mark in ("diamonds", "crosses")
]
ANSWERS = [" test", " control"]


def digest(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def texts():
    assert digest(ROOT / "cases.txt") == INPUT
    lines = (ROOT / "cases.txt").read_text("utf8").splitlines()[:4]
    assert all(v.endswith(ENDS["R"]) for v in lines)
    for name, suffix in ENDS.items():
        for i, line in enumerate(lines):
            yield name + f"{i:02b}", line.removesuffix(ENDS["R"]) + suffix


class Tree:
    def __init__(self, tok):
        t = tokenizers.Tokenizer.from_file(str(tok))

        def enc(s):
            out = t.encode(s, add_special_tokens=False)
            assert t.decode(out.ids) == s
            return tuple(out.ids)

        self.index, self.targets, self.records = {}, {}, []
        self.stems = {key: enc(text) for key, text in texts()}
        self.early = []
        for key, text in texts():
            stem = self.stems[key]
            cut = text.index("extreme values for the ") + len("extreme values for the")
            early = enc(text[:cut])
            assert stem[: len(early)] == early and t.decode([stem[-1]]) == "."
            for query, suffix in enumerate(QUERIES):
                prompt = enc(text + suffix)
                assert prompt[: len(stem)] == stem
                for j in range(1, len(prompt) + 1):
                    self.index.setdefault(prompt[:j], len(self.index))
                node = self.index[prompt]
                self.targets.setdefault(node, len(self.targets))
                paths = []
                for answer in ANSWERS:
                    target = enc(text + suffix + answer)
                    assert (
                        target == prompt + enc(answer)
                        and len(target) == len(prompt) + 1
                    )
                    paths.append([(node, target[-1])])
                self.records.append([key, query, len(prompt), paths])
            self.early.append(self.index[early])
        assert len(self.targets) == 32 and len(self.index) <= 900
        assert all(self.early[i] == self.early[i % 4 // 2 * 2] for i in range(16))
        self.take = [self.index[t] for t in self.stems.values()]
        self.group = [self.index[s[:-1]] for k, s in self.stems.items() if k[0] in "DV"]
        for i in range(4):
            a, b = [self.stems[k + f"{i:02b}"] for k in "DV"]
            assert t.decode([a[-2]]) == t.decode([b[-2]]) == " group"
            diff = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
            assert diff == [(1118, 2018), (2018, 1118)]
        self.ids = np.array([s[-1] for s in self.index])
        self.pos = np.array([len(s) - 1 for s in self.index])
        self.parent = np.array([self.index.get(s[:-1], -1) for s in self.index])
        self.uses = Counter(self.parent)
        self.forbidden = np.ones((len(self.ids), len(self.ids)), dtype=bool)
        for s, i in self.index.items():
            self.forbidden[i, [self.index[s[:j]] for j in range(1, len(s) + 1)]] = False
        assert (self.forbidden.sum(axis=1) == len(self.ids) - self.pos - 1).all()


def moments(tree, x):
    def gram(take):
        h = x[take].astype("f8")
        return (h @ h.T).tolist()

    ctrl = x[tree.early].astype("f8").reshape(4, 4, -1)
    assert not (ctrl[:, ::2] - ctrl[:, 1::2]).any()
    return {"dot": gram(tree.take), "group": gram(tree.group), "pre": gram(tree.early)}


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path, help="不传时仅核分词和预算，不读取权重")
    cli.add_argument("--folder", type=Path)
    args = cli.parse_args()
    if args.save and args.save.exists():
        raise FileExistsError(args.save)
    started = time.perf_counter()
    free = []

    def check():
        avail = psutil.virtual_memory().available / 2**20
        if avail < (400 if free else 600):
            raise MemoryError("物理内存余量不足，停止")
        free.append(avail)

    check()
    assert digest(ROOT / "后写的配对-看输出前.md") == SPEC
    assert digest(ROOT.parent / "four_readers.py") == CORE
    sys.path.insert(0, str(ROOT.parent))
    import four_readers as base

    folder = args.folder or Path("D:/model/OpenO1") / base.FOLDERS["qwen"]
    tok, cfg = folder / "tokenizer.json", folder / "config.json"
    assert (
        digest(tok)
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tree = Tree(tok)
    check()
    print(
        "前缀",
        len(tree.ids),
        "取分",
        len(tree.targets),
        "各版长度",
        list(map(len, tree.stems.values())),
    )
    if not args.save:
        return
    (p,) = folder.glob("*.safetensors")
    assert digest(p) == base.HASH["qwen"]
    check()
    base.geometry = moments
    with p.open("rb") as f:
        w = base.Weights(f, "qwen")
        geo, ans = base.run_model(w, tree, "qwen", json.loads(cfg.read_bytes()), check)
    check()
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    obj = {
        "meta": dict(
            plan=SPEC,
            core=CORE,
            program=digest(Path(__file__)),
            source=INPUT,
            model=base.FOLDERS["qwen"],
            weight=base.HASH["qwen"],
            config=digest(cfg),
            tokenizer=digest(tok),
            numpy=np.__version__,
            tokenizers=tokenizers.__version__,
            nodes=len(tree.ids),
            n_positions=len(tree.targets),
            input_positions=sum(n for _, _, n, _ in tree.records),
            weight_bytes=w.count,
            min_free_mib=min(free),
            peak_bytes=peak,
            seconds=time.perf_counter() - started,
        ),
        "endings": ENDS,
        "queries": QUERIES,
        "choices": ANSWERS,
        "captions": dict(texts()),
        "tokens": tree.stems,
        "geometry": geo,
        "answers": ans,
    }
    with args.save.open("xb") as f:
        f.write(
            (
                json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
            ).encode()
        )
    print(
        "MiB",
        peak / 2**20 if peak else None,
        "层间最低可用 MiB",
        min(free),
        "秒",
        obj["meta"]["seconds"],
        "摘要",
        digest(args.save),
    )


if __name__ == "__main__":
    main()
