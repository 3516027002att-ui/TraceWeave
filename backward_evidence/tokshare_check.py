"""Replay the D1-frozen table in a fresh process with no tokenizer or weights."""
import json
import sys
from statistics import median
from time import perf_counter_ns as ns
from tokshare_core import Slots, restore, SLOT, TK_SHA
from tokshare_bench import ROOT, HASHES, documents, pin, sha, memory, snapshot


def keys(text):
    parts = text.split(" ")
    return {(0, parts[0])} | {(1, v) for v in parts[1:]}


def main():
    pin()
    r = json.loads((ROOT/"tokshare_results.json").read_bytes())
    assert r["tokenizer"] == TK_SHA
    assert r["inputs"] == {str(i): h for i,h in HASHES.items()}
    assert all(sha(ROOT/k) == v for k,v in r["files"].items())
    table = ROOT/"tokshare_templates.json"
    assert sha(table) == r["table"]["sha256"]
    assert table.stat().st_size == r["table"]["bytes"]
    start = ns()
    frozen = restore(table.read_bytes())
    restore_ms = (ns()-start)/1e6
    assert len(frozen) == 2
    for j, part in enumerate(frozen):
        for word, seq in part.items():
            assert SLOT.fullmatch(word) and len(word) <= 128
            assert all(i >= 0 for i,_ in seq)
            ends = [0] + [z for i,z in seq]
            assert ends[-1] == len(word) + j
            assert all(x < y for x,y in zip(ends, ends[1:]))
    for depth in (1, 5):
        record = r[f"d{depth}"]
        samples = record["elapsed_ms"]
        assert len(samples) == r["reps"]
        assert [list(x) for x in samples] == record["orders"]
        assert record["ids"] + record["no_cache"] == record["characters"]
        for key, mid in record["median_ms"].items():
            assert mid == median(x[key] for x in samples)
            assert record["ratios"][key] == [x[key]/min(x["native"], x["batch"]) for x in samples]
        print(f"D{depth}", "paired speedup over native and pieces",
              round(median(1./x for x in record["ratios"]["slots"]), 3),
              round(median(x["pieces"]/x["slots"] for x in samples), 3))
    if "--summary" in sys.argv:
        return
    details = {}
    engine = Slots(frozen=frozen)
    for depth in (5, 1):
        docs = documents(depth)
        record = r[f"d{depth}"]
        assert len(docs) == record["documents"]
        assert sum(map(len, docs)) == record["characters"]
        elapsed = []
        for _ in range(7):
            start = ns()
            results = [engine(s) for s in docs]
            elapsed.append((ns()-start)/1e6)
            assert snapshot(results) == (record["sha"], record["ids"])
            del results
        details[depth] = dict(elapsed_ms=elapsed, median_ms=median(elapsed),
                              memory=memory(), digest=record["sha"])
        if depth == 5:
            unseen = list(map(keys, docs))
        else:
            splits = []
            for n in [1,2,4,8,16,32,64,128,256,512,1024,len(docs)]:
                active = set().union(*(keys(s) for s in docs[:n]))
                accepted = sum(group <= active for group in unseen)
                splits.append(dict(d1_prefix=n, entries=len(active), d5_accepted=accepted))
            assert active == {(j, word) for j,d in enumerate(frozen) for word in d}
    assert not engine.fallbacks and not engine.encodes
    try:
        engine("Bob is red. <unseen>")
    except KeyError:
        pass
    else:
        raise AssertionError("out-of-support test must not emit partial output")
    assert "tokenizers" not in sys.modules
    print(splits, details)
    if "--record" in sys.argv:
        report = dict(files={k:sha(ROOT/k) for k in ("tokshare_check.py", "tokshare_results.json")},
                      standalone=details, prefixes=splits, load_ms=restore_ms,
                      native_library_imported=False, resources=memory())
        (ROOT/"tokshare_check.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
