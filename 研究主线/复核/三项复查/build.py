"""生成三项试题。保留原阅读程序，显式核对并替换每批数量、范围和续词。"""

from pathlib import Path
from itertools import permutations, product
import argparse
import json
import hashlib
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "问另一项"
CORE = HERE.parent / "four_readers.py"
ITEMS = ("trend", "size", "stability")
CLAIMS = dict(
    trend="the circulation weakens this century",
    size="the magnitude of the decline is known",
    stability="no abrupt collapse occurs before 2100",
)
OPS = ("named", "before", "after", "beside")
ORDERS = list(permutations(ITEMS))
BATCHES = [str(i) + str(j) for i in range(6) for j in range(3)]


def h(b):
    return hashlib.sha256(b).hexdigest()


def generate():
    for i, order in enumerate(ORDERS):
        for j in range(3):
            for bits in product("01", repeat=3):
                body = "Fictional assessment of the Atlantic overturning circulation."
                for name, b in zip(order, bits, strict=True):
                    body += f" For {name} ({CLAIMS[name]}), confidence is {['low', 'high'][int(b)]}."
                prompts = []
                for cycle in ORDERS[2 * j : 2 * j + 2]:
                    pre = (
                        body
                        + "\nReview cycle (last wraps to first): "
                        + ", ".join(cycle)
                        + "."
                    )
                    for op in OPS:
                        for anchor in ITEMS:
                            prompts.append(
                                pre
                                + f" Give the confidence for the item {op} {anchor}. Rating:"
                            )
                yield dict(id=f"{i}{j}" + "".join(bits), body=body, prompts=prompts)


def make():
    rows = list(generate())
    assert len(rows) == 144 and len({p for row in rows for p in row["prompts"]}) == 3456
    data = json.dumps(rows, ensure_ascii=False, indent=1).encode()
    yield "inputs.json", data
    assert (
        h(CORE.read_bytes())
        == "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"
    )
    for name, sha in [
        (
            "probe.py",
            "707423c87342e26e4455a8ee2b3e4bbe93c7c7340a6d222b8ea1f116de219318",
        ),
        (
            "probe_bloom.py",
            "90bc705d563a90425ce46c05e890870b2377bf580d6b9db47cda4f728fc735a8",
        ),
    ]:
        b = (PREV / name).read_bytes()
        assert h(b) == sha
        s = b.decode()
        edits = [
            (h((PREV / "inputs.json").read_bytes()), h(data)),
            ('[" no", " yes"]', '[" low", " high"]'),
            ("len(self.observe) == 40", "len(self.observe) == 200"),
            ("len(set(self.observe)) == 40", "len(set(self.observe)) == 200"),
            ("len(self.records) == 32", "len(self.records) == 192"),
            ("reshape(-1, 5)", "reshape(-1, 25)"),
            ("val.shape[0] == 40", "val.shape[0] == 200"),
            ("len(ans) == 32", "len(ans) == 192"),
            ('("00", "01", "10", "11")', repr(tuple(BATCHES))),
            ('["00", "01", "10", "11"]', repr(BATCHES)),
        ]
        for a, t in edits:
            assert s.count(a) == 1, (name, a, s.count(a))
            s = s.replace(a, t)
        yield name, s.encode()


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true")
    p.add_argument("--tokens", action="store_true")
    a = p.parse_args()
    for name, b in make():
        if a.create:
            with (HERE / name).open("xb") as f:
                f.write(b)
        assert (HERE / name).read_bytes() == b
        print(name, h(b))
    if a.tokens:
        sys.path.insert(0, str(HERE.parent))
        from tokenizers import Tokenizer
        import probe, probe_bloom

        rows = list(generate())
        for k in ["dec", "qwen", "bloom", "smol"]:
            Reader = probe_bloom if k == "bloom" else probe
            tk = Tokenizer.from_file(str(Reader.folder(k) / "tokenizer.json"))
            ns = []
            for g in BATCHES:
                part = [x for x in rows if x["id"][:2] == g]
                tree = Reader.Tree(tk, part)
                ns.append(len(tree.ids))
            print(k, min(ns), max(ns))
