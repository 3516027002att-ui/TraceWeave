"""将段内词位投回全文。只接收文本和句法结果，未提供标签、题目或后续程序。"""

from collections import defaultdict
from pathlib import Path
import time
import json
import gzip
import hashlib
from origin import origins
from links import links


def extract(texts, parts):
    para = defaultdict(list)
    start = 0
    starts = []
    for t in texts:
        starts.append(start)
        start += len(t) + 1
    for sid, part in enumerate(parts):
        p = part["p"]
        w = para[p]
        off = len(w)
        for a, b, l, u, h, d in part["words"]:
            w.append(
                dict(
                    t=texts[p][a:b],
                    l=l,
                    u=u,
                    h=h - 1 + off if h else -1,
                    d=d,
                    s=sid,
                    a=starts[p] + a,
                    b=starts[p] + b,
                )
            )
    events = []
    for idx, w in para.items():

        def span(i, j=None):
            if j is None:
                j = i + 1
            assert 0 <= i < j <= len(w)
            return [w[i]["a"], w[j - 1]["b"]]

        def obj(v):
            roots = [
                i
                for i, y in enumerate(w)
                if y["h"] == v and y["d"] in ["obj", "nsubj:pass"]
            ]
            if not roots:
                return None
            i = roots[0]
            a = i
            while (
                a > 0
                and w[a - 1]["s"] == w[v]["s"]
                and w[a - 1]["u"] in ("ADJ", "NOUN", "PROPN", "NUM")
            ):
                a -= 1
            return span(a, i + 1)

        def scopes(p, v):
            out = []
            for i, word in enumerate(w):
                if word["s"] not in {w[p]["s"], w[v]["s"]} or word["l"] not in (
                    "for",
                    "at",
                    "per",
                    "within",
                    "by",
                    "in",
                ):
                    continue
                if i + 1 >= len(w):
                    continue
                if word["l"] not in ("for", "per") and w[i + 1]["l"] not in (
                    "each",
                    "every",
                ):
                    continue
                j = i + 1
                while (
                    j < len(w)
                    and w[j]["s"] == word["s"]
                    and w[j]["u"]
                    in ("DET", "PRON", "NOUN", "PART", "PROPN", "ADJ", "NUM")
                    and j < i + 10
                ):
                    if w[j]["l"] == "to":
                        break
                    j += 1
                if j > i + 1 and any(
                    tok["u"] in ("NOUN", "PROPN") for tok in w[i + 1 : j]
                ):
                    out.append(span(i, j))
            return out

        prods = origins(w)
        for p, a, b, m, v, status, rule in links(w, prods):
            assert status in ["deny", "possible", "unknown", "assert"]
            assert rule in ("shared", "pronoun", "direct", "ordinal", "result", "weak")
            event = dict(
                p=idx,
                producer=span(p),
                source=span(a, b),
                marker=span(m),
                receiver=span(v),
                object=obj(v),
                scope=scopes(p, v),
                status=status,
                rule=rule,
                strength=int(rule != "weak" and status != "unknown"),
            )
            events.append(event)
    seen = set()
    out = []
    for e in sorted(
        events,
        key=lambda z: (
            -z["strength"],
            z["marker"],
            z["producer"],
            z["source"],
            z["receiver"],
        ),
    ):
        key = tuple(e["producer"] + e["source"] + e["receiver"] + [e["status"]])
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def read(p):
    data = p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix == ".gz" else data)


def run(root):
    yield (
        "base",
        read(root / "text.json")["text"],
        read(root / "local.json.gz")["parts"],
    )
    for k, doc in read(root / "cases.json").items():
        assert hashlib.sha256("\n".join(doc["text"]).encode()).hexdigest() == k
        yield k, doc["text"], read(root / "out" / (k + ".json.gz"))["entry"]["parts"]
    for k in "abcd":
        yield k, read(root / k / "text.json")["text"], read(root / k / "parts.json")


if __name__ == "__main__":
    assert __debug__
    import psutil

    root = Path(".")
    proc = psutil.Process()
    tick = time.perf_counter()
    compute = 0
    n = 0
    with (root / "edges.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for k, t, w in run(root):
            if psutil.virtual_memory().available < 220 * 2**20:
                raise MemoryError("low memory")
            t0 = time.perf_counter()
            rows = extract(t, w)
            compute += time.perf_counter() - t0
            out.write(
                json.dumps([k, rows], ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            out.flush()
            n += 1
    assert n == 33
    m = proc.memory_info()
    print(
        json.dumps(
            dict(
                n=n,
                wall=time.perf_counter() - tick,
                extract=compute,
                peak=getattr(m, "peak_wset", m.rss),
            )
        )
    )
