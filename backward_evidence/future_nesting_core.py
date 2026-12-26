"""Certify the complete antichain of inclusion-minimal robust keep sets.

Offline analysis of existing D1 and D5 traces. No tokenizer or model imports.
The independent interval checker works on the official signed Horn formulae.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import psutil
import future_interval_audit as audit
import future_verify as v

ROOT = Path(__file__).resolve().parent
MODES = audit.MODES
PRIMARY = ROOT / "continuation_trace.jsonl"
SINGLES = ROOT / "continuation_one_trace.jsonl"
PINS = {
    audit.SRC: "380bad7c88f5b02ad91b06fbaa4c47a1ea6fe02d6c7841c5bc41f5623a680bab",
    audit.TRACE: "1974471205f36e5a378c7664f2dca8d4b822579b12903b3c8d2e22dcc1d93aab",
    audit.MORE: "a11534c629f0407c61093730f2bc5896b1437b3de7707cc40ca0928b0a28c0dc",
    v.DATA: "c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842",
    PRIMARY: "d5c9d2ebe0c1195e80d7a49a3bd04ff987b9be1aeca67be768d7dd9c40ba8cb1",
    SINGLES: "a41a99e464ea3fa064cf5e5174bd862269163203d851b29e327893458e397f3c",
    ROOT/"future_verify.py": "fe5c74603b2544a4ec3353e8bd6280037e51640578b47641bd668f278fd703d4",
    ROOT/"future_interval_audit.py": "da917e22f436908482631e1eaf4b8ec869a10d66273c42930e876e3510f12cb7",
}
GROUPS = {"D1_delete":1171, "D1_all":2564, "D1_rescue_all":25, "D5_delete":421, "D5_all":948}


def configure():
    if not __debug__:
        raise SystemExit("Run without -O.")
    p = psutil.Process()
    if hasattr(p, "cpu_affinity"):
        cpus = p.cpu_affinity()
        p.cpu_affinity([2 if 2 in cpus else cpus[0]])
    p.nice(getattr(psutil,"BELOW_NORMAL_PRIORITY_CLASS",10))
    for path, pin in PINS.items():
        assert v.digest(path) == pin, path
    return p


def guard(p):
    mem = p.memory_info()
    assert getattr(mem, "peak_wset", mem.rss) < 60 * 2**20
    return round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2)


def compact_document(raw):
    # Ignore potentially huge official proof arrays. Only the texts, original
    # answers and signed representations enter the independent checker.
    start = raw.index(b',"questions":')
    doc = json.loads(raw[:start] + b"}")
    questions = {}
    for match in re.finditer(rb'"(Q\d+)":\{"question":', raw):
        key = match[1].decode()
        pos = match.start() + len(key) + 3
        a = raw.index(b',"proofs":', pos)
        b = raw.index(b',"representation":', a)
        c = raw.index(b')"', b) + 2
        questions[key] = json.loads(raw[pos:a] + raw[b:c] + b"}")
    assert len(questions) == raw.count(b'"question":') > 0
    doc["questions"] = questions
    return doc


def dossiers():
    extra = {(r["line"], r["split"]):r for r in v.records(audit.MORE)}
    assert len(extra) == GROUPS["D1_rescue_all"]
    for i,(doc,t) in enumerate(zip(v.records(audit.SRC),v.records(audit.TRACE),strict=True)):
        assert doc["id"] == t["id"] and t["line"] == i
        for split, row in t["scopes"].items():
            group = "D1_" + split
            if "error" in row:
                fix = extra.pop((i,split))
                assert row["error"][:2] == fix["first_error"] and split == "all"
                row = fix
                group = "D1_rescue_all"
            assert (row["id"],row["split"]) == (doc["id"],split)
            assert t["hash"] == sha256(doc["theory"].encode()).hexdigest()
            yield group, doc, row
    assert not extra
    # D5 records are in two contiguous sections (delete, then all), each
    # in source order. Skip proof metadata even for very large lines.
    pair = iter(zip(v.records(PRIMARY),v.records(SINGLES),strict=True))
    current = next(pair)
    for split in ("delete","all"):
        with v.DATA.open("rb") as source:
            for raw in source:
                if current is None or current[0]["split"] != split:
                    break
                row, addition = current
                if not raw.startswith(b'{"id":"' + row["id"].encode() + b'"'):
                    assert split == "delete"
                    continue
                doc = compact_document(raw)
                assert doc["id"] == row["id"] == addition["id"] and addition["split"] == split
                assert len(doc["questions"]) == row["questions"]
                row["rows"]["one"] = addition["one"]
                yield "D5_" + split, doc, row
                current = next(pair, None)
    assert current is None


def order(mask):
    return mask.bit_count(), mask


def antichain(masks):
    """Return all inclusion-minimal masks, ordered by size then integer."""
    selected = []
    for x in sorted(set(masks), key=order):
        if not any((y & x) == y for y in selected):
            selected.append(x)
    return selected


def transversal(edges):
    """Berge's incremental transversal construction for a finite hypergraph."""
    fronts = [0]
    for edge in antichain(edges):
        generated = set()
        for old in fronts:
            if old & edge:
                generated.add(old)
            else:
                generated.update(old | b for b in audit.read_bits(edge))
        fronts = antichain(generated)
    return fronts


def check_old(o, obs, mode, row):
    """Replay each old lower witness, including its exact supplemental facts."""
    cuts = row["cuts"]
    assert len(cuts) == len(set(cuts)) and set(row.get("inputs",{})) <= set(map(str,cuts))
    assert v.minimum_hitting(cuts) == row["keep"]
    for m in cuts:
        assert 0 < m < 1 << o.n and m & row["keep"]
        seed = row.get("inputs",{}).get(str(m),[])
        if mode == "given":
            assert not seed
            assert (v.close(v.instantiate(o.program,m)) ^ o.original[0]) & obs
        else:
            if mode == "one":
                assert len(seed) <= 1
            o.replay("compatible" if mode == "one" else mode,m,seed)


def separator(o, obs, mode, m):
    """Find an explicit separating input for a single exact edited mask."""
    assert m > 0
    q = v.instantiate(o.program,m)
    if mode in ("given","atoms"):
        seeds = [0]
    elif mode == "one":
        seeds = [0] + [1 << j for j in range(2 * len(o.ids))]
    else:
        seeds = sorted({0} | {b for b,_ in q+o.p}, key=order)
    observe = obs if mode == "given" else -1
    for seed in seeds:
        before = o.reference(seed)
        if mode in ("one","compatible") and not v.consistent(before,o.positive):
            continue
        if (before ^ v.close(q,seed)) & observe:
            return seed
    return None


def finding(o, obs, mode, mask):
    """A failed interval check is accepted only after independent exact replay."""
    try:
        audit.certify(o,mode,mask,obs)
        return None
    except AssertionError as failure:
        msg = failure.args[0] if failure.args else None
        if not isinstance(msg,tuple) or len(msg) != 6 or msg[-1] != "certain violation":
            raise
        assert msg[0] == mode and msg[1] == mask
        bad = msg[3]
        assert bad and not bad & mask
        seed = separator(o,obs,mode,bad)
        assert seed is not None
        # Each retained lower witness is real even if minimization by greedy
        # deletion does not discover the globally smallest separating set.
        for bit in audit.read_bits(bad):
            if bit == bad:
                break
            alt = separator(o,obs,mode,bad ^ bit)
            if alt is not None:
                bad ^= bit
                seed = alt
        return bad, seed


def families(doc, record, stats):
    """All minimal feasible masks by level, plus any missing lower witnesses."""
    oracle = v.Oracle(doc,record["edits"],record["split"])
    assert oracle.valid
    obs = audit.question_bits(doc,oracle)
    edges = set()
    families = []
    extra = []
    for mode in MODES:
        row = record["rows"][mode]
        check_old(oracle,obs,mode,row)
        stats["old_witnesses"] += len(row["cuts"])
        edges.update(row["cuts"])
        certified = set()
        while True:
            candidates = transversal(edges)
            assert candidates[0] == row["keep"]
            changed = False
            for keep in candidates:
                if keep in certified:
                    continue
                stats["interval_checks"] += 1
                failure = finding(oracle,obs,mode,keep)
                if failure is None:
                    certified.add(keep)
                    continue
                bad, seed = failure
                assert not bad & keep and bad not in edges
                edges.add(bad)
                extra.append([mode, bad, seed])
                stats["added_witnesses"] += 1
                changed = True
                break
            if not changed:
                assert set(candidates) == certified
                break
        # The entire up-set is represented, including size-suboptimal minimal
        # solutions. The stronger objective must refine the previous up-set.
        if families:
            assert all(any(s & ~t == 0 for s in families[-1]) for t in candidates)
        families.append(candidates)
        stats["certified_minimal_masks"] += len(candidates)
    return families, extra
