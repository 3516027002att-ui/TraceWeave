"""Reproducible stress tests for exact shared suffix repair. No neural model."""
from __future__ import annotations

from sharedstream_core import (pack, check_text, run, lookup_bytes, spans_from_ids,
                               ThreadPoolExecutor, get_native_id, Barrier, cpu, ns)
from seam_core import tokenizer, SHA, controls, encode, Stream, tokenizers
from evidence_units import BASE, load, fingerprints
from pathlib import Path
from tempfile import gettempdir
from seam_bench import make_jobs
from collections import Counter
from statistics import median
import json
import platform
import hashlib
import random
import psutil


SEED = 938311
METHODS = ("private", "root", "siblings", "lookup", "both")
FIELDS = ("calls", "encoded_chars", "encoded_bytes", "encoded_ids")


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def file_data(f):
    return json.loads((BASE/f).read_bytes())


def sources():
    old = file_data("seam_bench.json")
    assert fingerprints(*old["code"]) == old["code"]
    all_laws = [s for _, _, row, _ in load() for s in row.values()]
    docs = []
    for item in file_data("crossdoc_sources.json")["rows"]:
        key = item["sha256"]
        cached = Path(gettempdir()) / "crossdoc_text_v1" / f"crossdoc_{key}.md"
        if not cached.is_file():
            from urllib.request import urlopen
            assert item["url"].startswith("https://raw.githubusercontent.com/vuejs-translations/docs-zh-cn/")
            with urlopen(item["url"], timeout=25) as f:
                b = f.read(500001)
        else:
            b = cached.read_bytes()
        assert hash_bytes(b) == key
        docs.append(b.decode("utf8"))
    for name, root, tails, step, _ in make_jobs(all_laws, docs):
        if name in {"laws_k8_b8", "markdown_k8_b8"}:
            sig = hash_bytes("".join([root, *tails]).encode())
            if name.startswith("laws"):
                assert old["tests"][name]["input_sha"] == sig
            assert step == 8 and len(tails) == 8
            yield "laws" if name.startswith("laws") else "vue", root, tails


def planned(tails, k, design):
    seqs = []
    for lane in range(k):
        seq = []
        for j in range(48):
            src = {"private": lane, "same": 0, "pairs": lane//2,
                   "fork": (0 if j < 24 else lane),
                   "fanout": lane % min(k, 1 << (j//12)),
                   "converge": (lane if j < 24 else 0)}[design]
            seq.append(tails[src][8*j:8*j+8])
        seqs.append(seq)
    return seqs


def reference(tk, text, seqs):
    root = encode(tk, text)
    rows = {}
    totals = Counter()
    for i, seq in enumerate(seqs):
        current = text
        previous = root
        for j, part in enumerate(seq):
            current += part
            gold = encode(tk, current)
            common = 0
            while common < min(len(gold), len(previous)) and gold[common] == previous[common]:
                common += 1
            pops = len(previous)-common
            pushes = len(gold)-common
            totals.update(retracted=pops, delivered=pushes, any_retraction=int(pops > 0),
                          multi_retraction=int(pops > 1), full_prefix_ids=len(gold),
                          full_prefix_chars=len(current), full_prefix_bytes=len(current.encode()),
                          new_chars=len(part), new_bytes=len(part.encode()), appends=1)
            totals["worst_retraction"] = max(totals["worst_retraction"], pops)
            rows[i, j] = pack(gold)
            previous = gold
    return dict(root=pack(root), root_drift=check_text(tk, root, text), rows=rows,
                totals=totals, root_ids=len(root), root_chars=len(text), root_bytes=len(text.encode()))


def expected(events, seqs, mode, ref):
    """Predict all four cost units from just one independent-worker replay."""
    r = len(seqs) if mode == "private" else 1
    forecast = Counter(calls=r, encoded_chars=ref["root_chars"]*r,
                       encoded_bytes=ref["root_bytes"]*r, encoded_ids=ref["root_ids"]*r)
    edges = repeated = shifted = 0
    for t in range(len(seqs[0])):
        groups = {}
        unique = {}
        for i, seq in enumerate(seqs):
            prefix = tuple(seq[:t+1])
            if prefix not in groups:
                groups[prefix] = events[i][t]
                edges += 1
            else:
                assert groups[prefix] == events[i][t]
                if mode in ("siblings", "both"):
                    continue
            for text, size, pos in events[i][t]:
                if text in unique:
                    repeated += 1
                    shifted += int(unique[text][1] != pos)
                    assert unique[text][0] == size
                    if mode in ("both", "lookup"):
                        continue
                unique[text] = size, pos
                forecast.update(calls=1, encoded_chars=len(text),
                                encoded_bytes=len(text.encode()), encoded_ids=size)
    return forecast, dict(unique_path_edges=edges, repeated_local_inputs=repeated,
                          repeated_with_offset_shift=shifted)


def run_case(tk, ctrl, root, seqs, repeats=0, width=2, methods=METHODS):
    ref = reference(tk, root, seqs)
    info = {k: v for k, v in ref.items() if k not in {"root", "rows"}}
    info.update(width=width, input_sha=hash_bytes(json.dumps([root, seqs], ensure_ascii=False).encode()),
                oracle_sha=hash_bytes(ref["root"] + b"".join(ref["rows"].values())),
                workers=len(seqs), rounds=len(seqs[0]), methods={})
    first = trace = None
    for mode in methods:
        sig, result, events = run(tk, ctrl, root, seqs, mode, width=width, reference=ref)
        if first is None:
            first, trace = sig, events
        assert sig == first and events == trace
        pred, raw = expected(trace, seqs, mode, ref)
        counts = result["physical"]
        assert all(counts[k] == pred[k] for k in FIELDS), (mode, counts, pred)
        assert result["tails"]["delivered_patches"] == ref["totals"]["delivered"]
        assert result["tails"]["delivered_pops"] == ref["totals"]["retracted"]
        assert result["tails"]["verified_appends"] == ref["totals"]["appends"]
        if mode in ("lookup", "both"):
            assert raw["repeated_local_inputs"] == result["tails"]["call_hits"]
        if mode in ("siblings", "both"):
            assert raw["unique_path_edges"] == result["tails"]["updates"]
        info["methods"][mode] = dict(**result, forecast=raw, wall_ms=[], cpu_ms=[])
    rng = random.Random(SEED)
    if repeats:
        order = list(methods)
        for iteration in range(repeats+1):
            rng.shuffle(order)
            for mode in order:
                out, ms, work = run(tk, ctrl, root, seqs, mode, width=width)
                assert out == first
                if iteration:
                    info["methods"][mode]["wall_ms"].append(round(ms, 4))
                    info["methods"][mode]["cpu_ms"].append(round(work, 4))
        for row in info["methods"].values():
            row["median_ms"] = median(row["wall_ms"])
    return info


def generator_case(tk, root, tails):
    """Canonical generator replay: keep IDs, reconstruct offsets without encode.

    Inputs are synthesized from ordinary NFC text, independently checked for
    canonical equality at every cut. The setup cost is part of the test oracle.
    """
    read = lookup_bytes(tk)
    variants = []
    # Canonical prefixes taken from the *final* native encoding, not from
    # independent text chunks. Locate shared root on a scalar-aligned ID cut.
    all_rows = [encode(tk, root+tail) for tail in tails]
    common = 0
    while len({row[common] for row in all_rows}) == 1:
        common += 1
    while common and any(v[common-1][2] > v[common][1] for v in all_rows):
        common -= 1
    assert common > 0
    first = all_rows[0][:common]
    initial_ids = tuple(i for i, _, _ in first)
    shared, shared_text = spans_from_ids(initial_ids, 0, read)
    assert first == shared == encode(tk, shared_text)
    assert check_text(tk, shared, shared_text) == 0
    for row in all_rows:
        at = common
        seq = []
        while at < len(row):
            last = min(at+4, len(row))
            while last < len(row) and row[last-1][2] > row[last][1]:
                last += 1
            seq.append(tuple(i for i, _, _ in row[at:last]))
            at = last
        variants.append(seq)
    start = Barrier(len(tails), timeout=40)

    def worker(i):
        start.wait()
        text = shared_text
        output = []
        count = Counter()
        for block in variants[i]:
            triples, new = spans_from_ids(block, len(text), read)
            text += new
            output.extend(triples)
            assert shared+output == encode(tk, text)
            assert tk.decode([v[0] for v in shared+output], skip_special_tokens=False) == text
            count.update(appends=1, new_bytes=len(new.encode()), new_ids=len(triples),
                         new_chars=len(new), offset_token_lookups=len(block))
        assert text == root+tails[i] and shared+output == all_rows[i]
        return get_native_id(), count

    with ThreadPoolExecutor(max_workers=len(tails)) as pool:
        out = list(pool.map(worker, range(len(tails))))
    assert len({v[0] for v in out}) == len(tails)
    op = sum((v[1] for v in out), Counter())
    op.update(root_ids=common, root_chars=len(shared_text), root_bytes=len(shared_text.encode()),
              native_encode_calls_for_id_replay=0, threads=len(tails))
    return dict(counts=op, supplied_ids=common+op["new_ids"],
                canonical_sha=hash_bytes(b"".join(pack(r) for r in all_rows)))


def adversarial(tk, ctrl):
    cases = {}
    hard = "人力"
    cases["short"] = run_case(tk, ctrl, hard, [
        ["资源", "部", "门", "管理"],
        ["的", "部", "门", "管理"],
        ["资源", "部", "门", "管理"],
        ["的", "部", "门", "管理"],
    ])
    cases["fallback"] = run_case(tk, ctrl, "现有文本e", [
        ["\u0301", "继续", "说明", "。"],
        ["\u0301", "继续", "说明", "。"],
        ["<|im", "_start|>", "说明", "。"],
        ["可", "正常", "说明", "。"],
    ])
    cases["shift"] = run_case(tk, ctrl, "资料", [
        [s, "同一", "追加1", "下一段2"] for s in ["1", "分支2", "不同长度3", "4"]
    ])
    cases["long_space"] = run_case(tk, ctrl, " " * 512, [[" "]*16 for _ in range(4)])
    cases["long_symbols"] = run_case(tk, ctrl, "+-*/"*128, [["+-"]*16 for _ in range(4)])
    cases["long_letter"] = run_case(tk, ctrl, "a"*512, [["a"]*16 for _ in range(4)])
    # Same chunk alone cannot be a sufficient key for a text patch.
    tails = []
    for before in ("人力", "产品"):
        s = Stream(tk, ctrl)
        s.append(before)
        a = s.materialize()
        remove, z = s.append("资源")
        assert s.materialize() == tuple(encode(tk, before+"资源"))
        tails.append(dict(before=before, prior=a, pop=remove, push=z))
    assert tails[0]["pop"] != tails[1]["pop"] or tails[0]["push"] != tails[1]["push"]
    # Generator IDs may intentionally spell a canonical token as two IDs.
    original = [v[0] for bit in ("人民", "政府") for v in encode(tk, bit)]
    triples, text = spans_from_ids(original, 0, lookup_bytes(tk))
    native = encode(tk, text)
    assert triples != native and tk.decode(original) == text == "人民政府"
    return dict(tests=cases, wrong_chunk_key=tails, generator_mismatch=dict(
        original=triples, restored_text=text, retokenized=native))


def main():
    assert __debug__
    if psutil.virtual_memory().available < 1536*2**20:
        raise SystemExit("Insufficient host memory before tokenizer load")
    start = ns()
    t0 = ns()
    tk = tokenizer()
    load_ms = round((ns()-t0)/1e6, 4)
    # Disable opaque Rust caching. Count actual calls rather than assuming
    # that every repeated pretoken must pay the same merge cost.
    tk.model._resize_cache(0)
    ctrl = controls(tk)
    result = dict(seed=SEED, sha=SHA, tokenizers=tokenizers.__version__, python=platform.python_version(),
                  load_ms=load_ms, code=fingerprints("sharedstream_core.py", "sharedstream_bench.py",
                  "seam_core.py", "seam_bench.py", "seam_bench.json", "seam_audit.py", "seam_audit.json",
                  "stream_workload.py", "evidence_units.py", "natural_ref_sources.json", "resource_run.py",
                  "crossdoc_sources.json"),
                  plan="One thread per lane, barrier each wave. Exact ID and offset replay, no neural inference. Native BPE cache explicitly disabled. Count physical calls incl. root and retries, distinguish outbound delivery. Audit untimed. No world throughput estimate.",
                  tests={}, generator={}, width={})
    result["stress"] = adversarial(tk, ctrl)
    print("adversarial pass", flush=True)
    for corpus, root, tails in sources():
        result["generator"][corpus] = generator_case(tk, root, tails)
        for n in [1, 2, 4, 8]:
            for design in (["private"] if n == 1 else
                           ["private", "same", "fork", "converge"] if n < 8 else
                           ["private", "same", "fork", "converge", "fanout", "pairs"]):
                key = f"{corpus}_{n}_{design}"
                seqs = planned(tails, n, design)
                reps = 5 if design in {"private", "same", "fork", "converge"} else 0
                record = run_case(tk, ctrl, root, seqs, repeats=reps)
                result["tests"][key] = record
                print(key, [v["physical"]["encoded_ids"] for v in record["methods"].values()],
                      round(psutil.Process().memory_info().peak_wset/2**20, 1),
                      round(psutil.virtual_memory().available/2**20, 1), flush=True)
        for width in [1, 4, 8]:
            result["width"][f"{corpus}_{width}"] = run_case(
                tk, ctrl, root, planned(tails, 8, "private"), width=width, methods=("root",))
    result["elapsed_seconds"] = round((ns()-start)/1e9, 3)
    result["peak_mib"] = round(psutil.Process().memory_info().peak_wset/2**20, 2)
    (BASE/"sharedstream_results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
