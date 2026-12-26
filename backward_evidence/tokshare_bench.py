"""One-core differential benchmark of reversible slot templates. No network access."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import collections
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import struct
import sys
import tempfile
from time import perf_counter_ns as ns

import psutil
from tokshare_core import (Slots, PieceCache, native, restore, TOKENIZER, REV,
                           TK_SHA, PIECE, VALID)

ROOT = Path(__file__).resolve().parent
DATA = Path(tempfile.gettempdir()) / "openo1-proofext-181233-ba19"
HASHES = {1: "380bad7c88f5b02ad91b06fbaa4c47a1ea6fe02d6c7841c5bc41f5623a680bab",
          5: "c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842"}
SEED, REPS, BATCH = 401831, 7, 16
PROCESS = psutil.Process()


def memory():
    return dict(available_MiB=round(psutil.virtual_memory().available/2**20, 2),
                peak_MiB=round(PROCESS.memory_info().peak_wset/2**20, 2))


def pin():
    eligible = [i for i in PROCESS.cpu_affinity() if i != 19]
    PROCESS.cpu_affinity([2 if 2 in eligible else eligible[0]])
    PROCESS.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def documents(depth):
    h = sha256()
    out = []
    with (DATA/f"OWA-depth-{depth}-meta-test.jsonl").open("rb") as stream:
        for row in stream:
            h.update(row)
            header = json.loads(row[:row.index(b',"triples":')] + b'}')
            s = header["theory"]
            assert VALID.fullmatch(s)
            out.append(s)
    assert h.hexdigest() == HASHES[depth]
    assert len(set(out)) == len(out)
    return out


def snapshot(results):
    h = sha256()
    n = 0
    add = struct.Struct("<III").pack
    for ids, offsets in results:
        assert len(ids) == len(offsets)
        h.update(struct.pack("<I", len(ids)))
        n += len(ids)
        for i, (x, y) in zip(ids, offsets):
            h.update(add(i, x, y))
    return h.hexdigest(), n


def validate_config():
    assert sha(TOKENIZER) == TK_SHA
    with TOKENIZER.open(encoding="utf8") as f:
        spec = json.loads(f.read(20000).split('"vocab": {')[0] + '"vocab":{},"merges":[]}}')
    assert spec["normalizer"] == {"type": "NFC"}
    assert all(t["content"].startswith("<") for t in spec["added_tokens"])
    split, byte = spec["pre_tokenizer"]["pretokenizers"]
    assert split["behavior"] == "Isolated" and not split["invert"]
    assert byte["type"] == "ByteLevel" and not byte["add_prefix_space"] and not byte["use_regex"]
    assert not spec["post_processor"]["trim_offsets"]
    model = spec["model"]
    assert model["type"] == "BPE" and not any(model[m] for m in model if m != "type")
    return split["pattern"]["Regex"], [t["content"] for t in spec["added_tokens"]]


def stress(tk, added, frozen):
    rng = random.Random(SEED)
    rows = ["", " ", "x     b", "x", "a.", "a,b.", "a. b. c", "A" * 129, "A" * 128,
            "b,c", "Ð", "中文", "ё", "👨‍👩‍👦", "e\u0301", "A\tB", "A. B\n", "A. B   ", "\x00"]
    rows += ["A " + x + " hello" for x in added]
    for _ in range(500):
        rows.append(" ".join("".join(rng.choices("abCDexyz", k=rng.randint(1, 12))) +
                             rng.choice([".", ",", ""]) for _ in range(rng.randint(1, 12))))
    for _ in range(500):
        rows.append("".join(rng.choices("aaxZ .,123\n!\u0301👩中文\0", k=rng.randint(0,35))))
    online, strict = Slots(tk), Slots(tk, frozen)
    for s in rows:
        assert native(tk, s) == online(s) == strict(s)
    return dict(n=len(rows), online_fallback=online.fallbacks, frozen_fallback=strict.fallbacks)


def counts(tk, docs):
    terms, doc_terms = collections.Counter(), []
    for s in docs:
        keys = PIECE.findall(s)
        assert "".join(keys) == s
        terms.update(keys)
        doc_terms.append(set(keys))
    lengths = {k: len(native(tk, k)[0]) for k in terms}
    cost = {k: len(k) - n for k, n in lengths.items()}
    assert all(v >= 0 for v in cost.values())
    assert max(map(len, terms)) < 128
    merges = sum(terms[k] * cost[k] for k in terms)
    per_doc = sum(sum(cost[k] for k in keys) for keys in doc_terms)
    global_unique = sum(cost.values())
    widths = {}
    for w in [1, 2, 4, 8, 16]:
        by_lane = [set().union(*doc_terms[i::w]) for i in range(w)]
        by_wave = [set().union(*doc_terms[i:i+w]) for i in range(0, len(docs), w)]
        assert all(len(x) <= 4096//w for x in by_lane)
        widths[w] = dict(private=sum(sum(cost[k] for k in lane) for lane in by_lane),
                         wave_reset=sum(sum(cost[k] for k in batch) for batch in by_wave),
                         entries=sum(map(len, by_lane)))
    return dict(documents=len(docs), characters=sum(map(len, docs)), terms=len(terms),
                pieces=sum(terms.values()), no_cache=merges, per_document=per_doc,
                global_unique=global_unique, by_width=widths)


def bench(tk, docs, frozen=None):
    rng = random.Random(SEED)
    metrics = counts(tk, docs)
    ref = [native(tk, s) for s in docs]
    metrics["sha"], metrics["ids"] = snapshot(ref)
    assert metrics["characters"] - metrics["ids"] == metrics["no_cache"]
    methods = ["native", "batch", "pieces", "slots"] + ([] if frozen is None else ["frozen"])
    samples, diag = [], {}
    batches = [docs[i:i+BATCH] for i in range(0, len(docs), BATCH)]
    for _ in range(REPS):
        order = methods.copy()
        rng.shuffle(order)
        row = {}
        for method in order:
            tk.model._clear_cache()
            start = ns()
            if method == "batch":
                test = [(e.ids, e.offsets) for batch in batches
                        for e in tk.encode_batch(batch, add_special_tokens=False)]
            elif method == "native":
                test = [native(tk, s) for s in docs]
            else:
                engine = (PieceCache(tk) if method == "pieces" else
                          Slots(tk, frozen if method == "frozen" else None))
                test = [engine(s) for s in docs]
            row[method] = (ns() - start)/1e6
            assert test == ref
            if method in ("slots", "frozen"):
                record = dict(calls=engine.encodes, ids=engine.new_ids, fallbacks=engine.fallbacks,
                              head=len(engine.head), tail=len(engine.tail))
                assert diag.setdefault(method, record) == record
            del test
        samples.append(row)
    metrics.update(orders=[list(r) for r in samples], elapsed_ms=samples, diag=diag,
                   median_ms={k: median(r[k] for r in samples) for k in methods},
                   ratios={k: [r[k]/min(r["native"], r["batch"]) for r in samples]
                           for k in methods})
    return metrics, ref


def main():
    pin()
    d1, d5 = documents(1), documents(5)
    assert not set(d1) & set(d5)
    import tokenizers
    assert tokenizers.__version__ == "0.23.2"
    resources = [memory()]
    if resources[0]["available_MiB"] <= 950:
        sys.exit("insufficient memory for tokenizer, retry later")
    pattern, added = validate_config()
    resources.append(memory())
    if resources[-1]["available_MiB"] <= 950:
        sys.exit("insufficient memory for tokenizer, retry later")
    start = ns()
    tk = tokenizers.Tokenizer.from_file(str(TOKENIZER))
    load_ms = (ns()-start)/1e6
    tk.model._resize_cache(10000)
    resources.append(memory())
    print("loaded", resources, flush=True)
    r1, ref = bench(tk, d1)
    resources.append(memory())
    print("D1", r1["median_ms"], r1["diag"], resources[-1], flush=True)
    tk.model._clear_cache()
    start = ns()
    train = Slots(tk)
    replay = [train(s) for s in d1]
    blob = train.export()
    build = (ns()-start)/1e6
    assert replay == ref
    del replay, ref
    start = ns()
    frozen = restore(blob)
    decode = (ns()-start)/1e6
    r5, ref = bench(tk, d5, frozen)
    resources.append(memory())
    print("D5", r5["median_ms"], r5["diag"], resources[-1], flush=True)
    strict = Slots(frozen=frozen)
    assert all(strict(s)==expected for s,expected in zip(d5,ref))
    del ref
    checks = stress(tk, added, frozen)
    resources.append(memory())
    report = dict(inputs=HASHES, revision=REV, tokenizer=TK_SHA, regex=pattern,
                  seed=SEED, reps=REPS, batch=BATCH, cpu=PROCESS.cpu_affinity(),
                  python=platform.python_version(), tokenizers=tokenizers.__version__,
                  load_ms=load_ms, resources=resources, d1=r1, d5=r5, checks=checks,
                  table=dict(build_ms=build, restore_ms=decode, bytes=len(blob),
                             sha256=sha256(blob).hexdigest()),
                  files={k: sha(ROOT/k) for k in ("tokshare_core.py", "tokshare_bench.py")})
    (ROOT/"tokshare_templates.json").write_bytes(blob)
    (ROOT/"tokshare_results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(checks, resources[-1], flush=True)


if __name__ == "__main__":
    main()
