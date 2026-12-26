"""Second implementation for netfuture_data.json.

No production parser or export routines. Scalar closures use ProofWriter's
official formulae. English proofs are independently grounded as strings.
--embedded uses the English case alone. --native audits the pinned BPE.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import netcase_verify as check

HERE = Path(__file__).resolve().parent
SOURCE = Path(tempfile.gettempdir()) / "openo1-proofext-181233-ba19" / "OWA-depth-5-meta-test.jsonl"
HASH = "c7839127c1b6aefaecd5206117784a8541fec8dbba85512cf12139fd808d92b9"
VOCAB = Path.home()/".cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots"
MODES = ("given", "atoms", "one", "compatible", "any")


def altered(case, mask):
    actual = {}
    for i, row in enumerate(case["sentences"], 1):
        assert row["order"] == i
        value = row["text"]
        assert value == case["theory"][row["lo"]:row["hi"]]
        for j, token in reversed(list(enumerate(case["tokens"]))):
            if row["id"] == token["source"] and mask & (1 << j):
                off = token["at"] - row["lo"]
                assert 0 <= off < len(value) and value[off:off+4] == " not"
                value = value[:off] + value[off+4:]
        actual[row["id"]] = value
    return actual


def native(case, meta, counts):
    """Stream the pinned tokenizer and keep all reachable BPE merges.

    This grammar consists only of ASCII words, dots and commas. For every
    possible pretoken, intermediate merge strings are contiguous substrings.
    """
    from hashlib import file_digest
    import tokenizers
    path = VOCAB / meta["revision"] / "tokenizer.json"
    with path.open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == meta["tokenizerSha256"]
    texts = [" ".join(altered(case,m).values()) for m in range(16)]
    def words(s):
        result = re.findall(r" ?[A-Za-z]+|[.,]", s)
        assert "".join(result) == s
        return [word.replace(" ", "Ġ") for word in result]
    terms = {w for s in texts for w in words(s)}
    reachable = {w[i:j] for w in terms for i in range(len(w)) for j in range(i+1, len(w)+1)}
    vocab = {}
    merges = {}
    with path.open(encoding="utf8") as f:
        header = f.read(20000).split('"vocab": {')[0]
        spec = json.loads(header + '"vocab":{},"merges":[]}}')
        assert all(t["content"].startswith("<") for t in spec["added_tokens"])
        spec["added_tokens"] = []
        f.seek(0)
        for line in f:
            if '"vocab": {' in line:
                break
        for line in f:
            if '"merges": [' in line:
                break
            m = re.fullmatch(r' +"([A-Za-zĠ.,]+)": ([0-9]+),?\n',line)
            if m and m[1] in reachable:
                vocab[m[1]] = int(m[2])
        for rank, line in enumerate(f):
            if line.strip() != "[":
                break
            left, right = next(f).strip()[1:-2], next(f).strip()[1:-1]
            assert next(f).strip() in ("]", "],")
            if left+right in reachable:
                merges[left,right] = rank
    def split(w):
        parts = list(w)
        while True:
            matches = [(merges[pair],j) for j,pair in enumerate(zip(parts,parts[1:])) if pair in merges]
            if not matches:
                return parts
            _, j = min(matches)
            parts[j:j+2] = ["".join(parts[j:j+2])]
    spec["model"].update(vocab=vocab, merges=list(merges))
    rust = tokenizers.Tokenizer.from_str(json.dumps(spec))
    assert tokenizers.__version__ == "0.23.2"
    for m, s in enumerate(texts):
        encoded = rust.encode(s,add_special_tokens=False)
        pieces = [p for w in words(s) for p in split(w)]
        assert [vocab[p] for p in pieces] == encoded.ids
        offsets = []
        cursor = 0
        for part in pieces:
            offsets.append((cursor,cursor+len(part)))
            cursor += len(part)
        assert cursor == len(s) and offsets == encoded.offsets
        if not m:
            original = encoded.ids
            for t in case["tokens"]:
                assert (t["at"], t["end"]) == offsets[t["pos"]]
                assert original[t["pos"]] == t["id"] == vocab["Ġnot"] == 524
        deleted = {t["pos"] for i,t in enumerate(case["tokens"]) if m >> i & 1}
        assert encoded.ids == [x for i,x in enumerate(original) if i not in deleted]
        counts["native_edits_checked"] += 1
    counts.update(native_vocab_entries=len(vocab), native_merge_entries=len(merges),
                  native_original_tokens=len(original))


def direct(case, counts):
    """Independently read the displayed English text and all its proof steps."""
    assert case["doc"] == "AttNeg-OWA-D5-1206"
    assert " ".join(altered(case,0).values()) == case["theory"]
    pos = [t["pos"] for t in case["tokens"]]
    assert pos == case["switches"] == [2,7,87,92]
    assert [t["at"] for t in case["tokens"]] == [m.start() for m in re.finditer(r" not\b",case["theory"])]
    for t in case["tokens"]:
        assert t["id"] == 524 and case["theory"][t["at"]:t["end"]] == " not"
    assert len(case["questions"]) == case["questionCount"] == 22
    assert {k:v["facts"] for k,v in case["contexts"].items()} == {
        "none":[], "erin":["Erin is young."], "anne":["Anne is young."]}
    assert len(case["targets"]) == 4
    for t in case["targets"].values():
        assert t["goal"] == t["question"] == check.opposite(t["opposite"])
        assert t["qid"] == next((k for k,a in case["questions"].items() if a == t["goal"]),None)
    stats = case["stats"]
    atoms = [f"{s} is {neg}{a}." for s in stats["entities"] for a in stats["attributes"]
             for neg in ("","not ")]
    assert len(set(atoms)) == stats["signedAtoms"] == 56
    for name, ctx in case["contexts"].items():
        assert len(ctx["worlds"]) == 16
        for mask, w in enumerate(ctx["worlds"]):
            assert w["mask"] == mask and w["deleted"] == [p for j,p in enumerate(pos) if mask>>j & 1]
            clauses = altered(case,mask)
            clauses.update({f"extra{i}":x for i,x in enumerate(ctx["facts"],1)})
            depths = check.closure(clauses)
            assert set(w["known"]) == set(depths) <= set(atoms)
            assert len(w["known"]) == len(depths)
            def state(a):
                return "UTFC"[(a in depths) + 2*(check.opposite(a) in depths)]
            assert w["conflicts"] == [a for a in atoms[::2] if state(a) == "C"]
            assert w["consistent"] == (not w["conflicts"])
            assert w["states"] == {k:state(a) for k,a in case["questions"].items()}
            if not mask:
                ref = set(depths)
                original = w["states"]
                assert ctx["compatible"] == w["consistent"]
            assert w["changed"] == [k for k in original if original[k] != w["states"][k]]
            assert w["changedAtoms"] == [a for a in atoms if a in ref ^ set(depths)]
            assert w["targets"].keys() == case["targets"].keys()
            for key,obj in w["targets"].items():
                target = case["targets"][key]
                assert obj["state"] == state(target["goal"])
                for side in ("goal","opposite"):
                    check.check_proof(obj["proofs"][side],target[side],depths,clauses,counts)
                counts["target_states"] += 1
            counts.update(worlds=1, question_states=len(w["states"]),signed_states=len(atoms))
    return atoms


def check_witness(case, mode, witness, mask, counts):
    ctx = case["contexts"][witness["context"]]
    name = witness["target"]
    target = case["targets"][name]
    assert witness["mask"] == mask
    assert mode not in ("given","atoms") or not ctx["facts"]
    assert mode not in ("one","compatible") or ctx["compatible"]
    assert mode != "one" or len(ctx["facts"]) <= 1
    assert mode != "given" or target["qid"] is not None
    assert ctx["worlds"][0]["targets"][name]["state"] != ctx["worlds"][mask]["targets"][name]["state"]
    counts["witnesses"] += 1


def check_plans(case, counts):
    assert tuple(case["scope"]) == MODES
    positions = case["switches"]
    rows = case["contexts"]["none"]["worlds"]
    for mode, obj in case["scope"].items():
        flags = [int(v)>0 for v in obj["failureCounts"]]
        assert len(flags) == len(obj["plans"]) == len(obj["witnesses"]) == 16 and not flags[0]
        assert all(0 <= int(n) <= int(obj["totalInputs"]) for n in obj["failureCounts"])
        check.inspect_scope(obj,rows,flags,positions)
        assert len(obj["focus"]) == 1 and obj["focus"][0] in obj["must"]
        focus = 1 << positions.index(obj["focus"][0])
        check_witness(case,mode,dict(mask=focus,context=obj["context"],target=obj["target"]),focus,counts)
        for m, witness in enumerate(obj["witnesses"]):
            if flags[m]:
                check_witness(case,mode,witness,m,counts)
            else:
                assert witness is None
        for keep, plan in enumerate(obj["plans"]):
            assert keep == plan["mask"] and plan["kept"] == rows[keep]["deleted"]
            allowed = [w["mask"] for w in rows if set(plan["kept"]).isdisjoint(w["deleted"])]
            bad = [m for m in allowed if flags[m]]
            assert allowed == plan["allowed"] and plan["failures"] == bad
            if bad:
                mask = plan["witness"]["mask"]
                assert mask in bad and mask.bit_count() == min(m.bit_count() for m in bad)
                check_witness(case,mode,plan["witness"],mask,counts)
            else:
                assert plan["witness"] is None
            counts.update(plans=1, allowed_edits=len(allowed))


def official(case, meta, source, atoms, counts):
    """Scalar scans over individual subsets, with no truth-table packing."""
    import future_verify as ref
    index = HERE / "flipworld_index.jsonl"
    assert ref.digest(index) == meta["files"][index.name]
    assert ref.digest(source) == meta["datasetSha256"]
    def find(path):
        with path.open("rb") as f:
            for line in f:
                if case["doc"].encode() in line:
                    row = json.loads(line)
                    if row["id"] == case["doc"]:
                        return row
        raise AssertionError(path)
    doc = find(source)
    assert case["theory"] == doc["theory"]
    assert altered(case,0) == {k:v["text"] for k,v in (doc["triples"] | doc["rules"]).items()}
    actions = [e for e in find(index)["edits"] if e[-1] == "-"]
    assert actions == [[t["source"],t["slot"],t["role"],t["at"],t["pos"],"-"] for t in case["tokens"]]
    oracle = ref.Oracle(doc,actions,"delete")
    rules = [ref.instantiate(oracle.program,m) for m in range(16)]
    assert len(rules[0]) == case["stats"]["groundClauses"] == 40
    lit = {}
    for (who,verb,attr), idx in oracle.ids.items():
        assert verb == "is"
        for sign,neg in enumerate(("","not ")):
            lit[f"{who} is {neg}{attr}."] = 1 << (2*idx+sign)
    assert set(lit) == set(atoms)
    for k,row in doc["questions"].items():
        assert row["question"] == case["questions"][k]
        the_state = case["contexts"]["none"]["worlds"][0]["states"][k]
        assert dict(T=True,F=False,U="Unknown")[the_state] == row["answer"]
    for ctx in case["contexts"].values():
        seed = sum(lit[s] for s in ctx["facts"])
        for m,row in enumerate(ctx["worlds"]):
            assert ref.close(rules[m],seed) == sum(lit[s] for s in row["known"])
    def values(mode):
        return list(map(int, case["scope"][mode]["failureCounts"]))
    def total(mode):
        return int(case["scope"][mode]["totalInputs"])
    assert total("given") == total("atoms") == 1
    assert values("given") == [int(bool(w["changed"])) for w in case["contexts"]["none"]["worlds"]]
    assert values("atoms") == [int(bool(w["changedAtoms"])) for w in case["contexts"]["none"]["worlds"]]
    # Independently certify arbitrary-input equivalence by the changed-rule test.
    for m in range(16):
        assert oracle.evaluate(m) == tuple(bool(values(mode)[m]) for mode in ref.MODES)
    single = [0] + list(lit.values())
    valid = [e for e in single if ref.consistent(oracle.reference(e),oracle.positive)]
    assert total("one") == len(valid)
    failures = [{e for e in single if ref.close(r,e)!=oracle.reference(e)} for r in rules]
    assert values("one") == [len(set(valid) & bad) for bad in failures]
    counts["empty_or_singleton_pairs"] = len(single)*len(rules)
    for token in ("87","92"):
        m = 1 << case["switches"].index(int(token))
        assert not values("atoms")[m]
        for mode, choices in (("one",valid),("any",single)):
            observed = sorted(s for s,bit in lit.items() if bit in choices and bit in failures[m])
            assert observed == case["stats"]["separatingSingletons"][token][mode]
    all_allowed = [1]*16
    valid_allowed = [1]*16
    compatible_total = any_total = 1
    coverage = 0
    for who in case["stats"]["entities"]:
        bits = [lit[a] for a in atoms if a.startswith(who+" ")]
        full = sum(bits)
        assert not coverage & full and len(bits) == 14
        coverage |= full
        groups = []
        for row in rules:
            local = [(b,h) for b,h in row if h & full]
            assert all(not b & ~full for b,h in local)
            groups.append(local)
        size = 1 << len(bits)
        assert size == case["stats"]["localInputs"]
        ok = [0]*16
        good = [0]*16
        admissible = 0
        for seed in range(size):
            e = sum(bit for i,bit in enumerate(bits) if seed >> i & 1)
            base = ref.close(groups[0],e)
            allowed = ref.consistent(base, oracle.positive)
            admissible += allowed
            for m,r in enumerate(groups):
                if ref.close(r,e) == base:
                    ok[m] += 1
                    good[m] += allowed
        assert admissible == case["stats"]["localCompatible"][who]
        for m in range(16):
            all_allowed[m] *= ok[m]
            valid_allowed[m] *= good[m]
        compatible_total *= admissible
        any_total *= size
        counts["scalar_local_inputs"] += size
        counts["scalar_local_comparisons"] += size*16
    assert coverage == sum(lit.values())
    assert compatible_total == total("compatible") and any_total == total("any") == 1 << len(lit)
    assert values("compatible") == [compatible_total-x for x in valid_allowed]
    assert values("any") == [any_total-x for x in all_allowed]


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--embedded", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    payload = (HERE / "netfuture_data.json").read_bytes()
    data = json.loads(payload)
    assert data["version"] == 1
    counts = Counter()
    case = data["case"]
    atoms = direct(case,counts)
    check_plans(case,counts)
    if not args.embedded:
        official(case,data["meta"],args.source,atoms,counts)
    if args.native:
        native(case,data["meta"],counts)
    assert sha256(payload).hexdigest() == HASH
    print("PASS", "embedded" if args.embedded else "official", dict(counts))


if __name__ == "__main__":
    main()
