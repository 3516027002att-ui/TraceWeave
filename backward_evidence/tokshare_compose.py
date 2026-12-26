"""Build component tables only from a given source prefix. Recombine at load time."""
import json
from statistics import median
from time import perf_counter_ns as ns
import random
import sys
from tokshare_bench import (pin, documents, ROOT, memory, sha, SEED, REPS, snapshot,
                            validate_config, TOKENIZER, TK_SHA)
from tokshare_core import Slots, native, PIECE, VALID


def build(tk, texts):
    # A leading space belongs to the word. Punctuation forms a separate block.
    seen = {}
    for text in texts:
        assert VALID.fullmatch(text)
        for piece in PIECE.findall(text):
            if piece not in seen:
                ids, spans = native(tk, piece)
                assert spans and spans[0][0] == 0 and spans[-1][1] == len(piece)
                assert all(a[1] == b[0] for a,b in zip(spans,spans[1:]))
                seen[piece] = [(i, y) for i,(_,y) in zip(ids,spans)]
    return json.dumps(dict(sha=TK_SHA, pieces=seen), separators=(",", ":"), sort_keys=True).encode()


def expand(blob):
    pack = json.loads(blob)
    if pack["sha"] != TK_SHA:
        raise ValueError("tokenizer mismatch")
    pieces = pack["pieces"]
    marks = {k:pieces.pop(k) for k in (".", ",") if k in pieces}
    tables = ({}, {})
    for piece, code in pieces.items():
        j = int(piece.startswith(" "))
        key = piece[j:]
        stem = tuple(map(tuple, code))
        tables[j][key] = stem
        for m, punct in marks.items():
            tables[j][key+m] = stem + tuple((i,len(piece)+y) for i,y in punct)
    return tables


def coverage(d1,d5):
    def parts(s):
        first, *more = s.split(" ")
        return {first} | {" "+k for k in more}
    seen, basic = {}, {}
    for n,s in enumerate(d1,1):
        for z in parts(s):
            seen.setdefault(z,n)
        for z in PIECE.findall(s):
            basic.setdefault(z,n)
    need_raw = [max(seen[k] for k in parts(s)) for s in d5]
    need_comp = [max(basic[k] for k in PIECE.findall(s)) for s in d5]
    assert all(i<=j for i,j in zip(need_comp,need_raw))
    return dict(first_raw=max(need_raw), first_comp=max(need_comp),
                prefixes=[dict(d1=n, raw=sum(i<=n for i in need_raw),
                               comp=sum(i<=n for i in need_comp))
                          for n in (1,2,4,8,16,32,64,128,256,512,1024,len(d1))])


def verify():
    pack = json.loads((ROOT/"tokshare_compose.json").read_bytes())
    assert all(sha(ROOT/k) == v for k,v in pack["files"].items())
    blob = (ROOT/"tokshare_components.json").read_bytes()
    engine = Slots(frozen=expand(blob))
    d1,d5 = documents(1),documents(5)
    assert coverage(d1,d5) == pack["coverage"]
    assert set(json.loads(blob)["pieces"]) == {p for t in d1[:128] for p in PIECE.findall(t)}
    record = json.loads((ROOT/"tokshare_results.json").read_bytes())["d5"]
    assert snapshot([engine(s) for s in d5]) == (record["sha"], record["ids"])
    assert "tokenizers" not in sys.modules and not engine.fallbacks and not engine.encodes
    print("D5 exact", pack["coverage"], memory())


def run():
    d1,d5 = documents(1),documents(5)
    import tokenizers
    assert tokenizers.__version__ == "0.23.2"
    resources = [memory()]
    if resources[0]["available_MiB"] <= 950:
        sys.exit("insufficient memory")
    validate_config()
    resources.append(memory())
    if resources[-1]["available_MiB"] <= 950:
        sys.exit("insufficient memory")
    tk = tokenizers.Tokenizer.from_file(str(TOKENIZER))
    tk.model._resize_cache(10000)
    resources.append(memory())
    # Construct all tables before examining D5 output or target-key coverage.
    tables = {}
    sizes = {}
    for n in (8,16,32,64,128):
        tk.model._clear_cache()
        start = ns()
        blob = build(tk,d1[:n])
        built = ns()
        tables[n] = expand(blob)
        end = ns()
        sizes[n] = dict(bytes=len(blob), components=len(json.loads(blob)["pieces"]),
                        slots=sum(map(len,tables[n])), build_ms=(built-start)/1e6,
                        expand_ms=(end-built)/1e6)
    proof = coverage(d1,d5)
    expected = {j["d1"]:j["comp"] for j in proof["prefixes"]}
    ref = [native(tk,s) for s in d5]
    baseline = json.loads((ROOT/"tokshare_results.json").read_bytes())["d5"]
    assert snapshot(ref) == (baseline["sha"],baseline["ids"])
    for n, frozen in tables.items():
        # Exercise *every* compiled combination, including unobserved combinations.
        for j,d in enumerate(frozen):
            for word,seq in d.items():
                ids,spans = native(tk," "*j+word)
                assert ids == [i for i,_ in seq]
                ends = [0]+[z for i,z in seq]
                assert spans == list(zip(ends,ends[1:]))
    orders = ["native","online"] + list(tables)
    rng = random.Random(SEED)
    samples=[]
    for _ in range(REPS):
        rng.shuffle(orders)
        row={}
        for m in orders:
            tk.model._clear_cache()
            start=ns()
            if m=="native":
                output=[native(tk,s) for s in d5]
            else:
                eng=Slots(tk,tables.get(m))
                output=[eng(s) for s in d5]
            row[m]=(ns()-start)/1e6
            assert output == ref
            if m in tables:
                assert not eng.encodes
                assert eng.fallbacks == len(d5)-expected[m]
                sizes[m]["fallbacks"]=eng.fallbacks
            del output
        samples.append(row)
    resources.append(memory())
    summary={m:median(row[m] for row in samples) for m in orders}
    print("D5",summary,sizes,proof,resources)
    (ROOT/"tokshare_components.json").write_bytes(blob)
    record=dict(files={k:sha(ROOT/k) for k in ("tokshare_compose.py","tokshare_components.json",
              "tokshare_core.py","tokshare_bench.py","tokshare_results.json")},
              sizes=sizes, median_ms=summary, elapsed_ms=samples, coverage=proof,
              resources=resources)
    (ROOT/"tokshare_compose.json").write_text(json.dumps(record,indent=2),encoding="utf8")


if __name__ == "__main__":
    pin()
    if "--verify" in sys.argv:
        verify()
    else:
        run()
