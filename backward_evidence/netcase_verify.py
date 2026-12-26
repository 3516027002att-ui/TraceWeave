"""Offline, stdlib-only second check for the five named attribute examples.

The casebook hash pins the English source and token coordinates. If present, the
frozen original index is checked separately. No model or tokenizer is needed.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
DATA_SHA = "e740c5f7ac5387439690d06f28113b4b2b5165d14800bdd23b27ba64e34931be"


def opposite(s):
    return s.replace(" is not ", " is ") if " is not " in s else s.replace(" is ", " is not ")


def ground(text, who):
    """Ground this casebook's attribute-only controlled English as English strings."""
    assert text.endswith(".")
    line = text[:-1]
    if not line.startswith("If "):
        if " are " not in line:
            assert who is None and " is " in line
            return [], text
        subjects, result = line.split(" are ")
        assert who and subjects.endswith((" people", " things"))
        attrs = subjects.lower().removeprefix("all ").rsplit(" ", 1)[0].split(", ")
        return [who + " is " + a + "." for a in attrs], who + " is " + result + "."
    left, right = line[3:].split(" then ")
    if left.startswith(("someone ", "something ")):
        assert who
        left = left.replace("someone ", who + " ").replace("something ", who + " ")
        right = right.replace("they are ", who + " is ").replace("it is ", who + " is ")
    else:
        assert who is None
    clauses = [piece if " is " in piece else left.split()[0] + " is " + piece
               for piece in left.split(" and ")]
    return [p + "." for p in clauses], right + "."


def closure(sentences):
    domain = sorted(set(re.findall(r"\b([A-Z][a-z]+) is ", " ".join(sentences.values()))))
    depths, rules = {}, []
    for key, value in sentences.items():
        if value.startswith(("If someone ", "If something ")) or not value.startswith("If ") and " are " in value:
            choices = domain
        else:
            choices = [None]
        for who in choices:
            inputs, out = ground(value, who)
            if not inputs:
                depths[out] = 0
            else:
                rules.append((inputs, out))
    layer = 0
    while True:
        later = {out for inputs, out in rules if all(a in depths for a in inputs) and out not in depths}
        if not later:
            return depths
        layer += 1
        depths.update(dict.fromkeys(later, layer))


def check_proof(dag, target, depths, sentences, count):
    if target not in depths:
        assert dag is None
        return
    assert dag["root"] == target and dag["depth"] == depths[target]
    count["proofs"] += 1
    seen = {}
    for node in dag["nodes"]:
        conclusion = node["id"]
        assert conclusion == node["text"] and conclusion not in seen
        assert node["sentence"] == sentences[node["source"]]
        assert ground(node["sentence"], node["binding"]) == (node["premises"], conclusion)
        assert node["depth"] == depths[conclusion]
        assert all(p in seen and depths[p] < node["depth"] for p in node["premises"])
        seen[conclusion] = node
        count["nodes"] += 1
        count["edges"] += len(node["premises"])
    assert target in seen
    for key, node in seen.items():
        nxt = {k for k, obj in seen.items() if key in obj["premises"]}
        assert len(nxt) == len(node["successors"]) and nxt == set(node["successors"])
        assert (not nxt) == (key == target)


def inspect_scope(scope, rows, flags, pos):
    wrong = [frozenset(r["deleted"]) for r, flag in zip(rows, flags, strict=True) if flag]
    bad = [s for s in wrong if not any(w < s for w in wrong)]
    assert scope["minimalBad"] == [sorted(s) for s in bad]
    assert scope["must"] == [i for i in pos if {i} in bad]
    for key in ("once", "robust"):
        plan = scope[key]
        solutions = []
        for k in range(len(pos) + 1):
            for kept in combinations(pos, k):
                deleted = set(pos).difference(kept)
                if (deleted not in wrong if key == "once" else not any(w <= deleted for w in wrong)):
                    solutions.append(list(kept))
            if solutions:
                break
        solutions.sort(key=lambda v: sum(2 ** pos.index(i) for i in v))
        assert plan["ties"] == solutions and plan["kept"] == solutions[0]
        assert plan["deleted"] == sorted(set(pos).difference(solutions[0]))
        assert plan["failures"] == [sorted(w) for w in wrong if w <= set(plan["deleted"])]


def case_check(c, ix, count):
    text, tokens = c["theory"], c["tokens"]
    pos = [t["pos"] for t in tokens]
    assert " ".join(row["text"] for row in c["sentences"]) == text
    assert [t["at"] for t in tokens] == [m.start() for m in re.finditer(r" not\b", text)]
    assert c["questionCount"] == len(c["questions"])
    assert c["question"] == c["goal"] == c["questions"][c["qid"]]
    assert c["opposite"] == opposite(c["goal"])
    if ix is not None:
        expected = [e for e in ix["edits"] if e[-1] == "-"]
        assert [[t["source"], t["slot"], t["role"], t["at"], t["pos"], "-"] for t in tokens] == expected
    for t in tokens:
        assert t["id"] == 524 and text[t["at"]:t["end"]] == " not"
    assert len(c["worlds"]) == 2 ** len(tokens)
    for i, row in enumerate(c["worlds"]):
        assert row["mask"] == i and row["deleted"] == [p for j, p in enumerate(pos) if i >> j & 1]
        sentences = {}
        for s in c["sentences"]:
            assert text[s["lo"]:s["hi"]] == s["text"]
            line = s["text"]
            for tok in reversed(tokens):
                if tok["source"] == s["id"] and tok["pos"] in row["deleted"]:
                    at = tok["at"] - s["lo"]
                    assert line[at:at+4] == " not"
                    line = line[:at] + line[at+4:]
            sentences[s["id"]] = line
        depths = closure(sentences)
        states = {k: "UTFC"[(v in depths)+2*(opposite(v) in depths)] for k, v in c["questions"].items()}
        if not i:
            original = states
        assert states[c["qid"]] == row["state"]
        assert row["changed"] == [k for k in states if original[k] != states[k]]
        count["case_worlds"] += 1
        count["question_states"] += len(states)
        for side in ("goal", "opposite"):
            check_proof(row["proofs"][side], c[side], depths, sentences, count)
    assert len(c["local"]) == 2 ** len(c["switches"])
    for i, row in enumerate(c["local"]):
        assert row == c["worlds"][row["mask"]]
        assert row["deleted"] == [p for j, p in enumerate(c["switches"]) if i >> j & 1]
        count["local_worlds"] += 1
    for key in ("single", "all"):
        flags = [bool(row["changed"]) if key == "all" else c["qid"] in row["changed"] for row in c["worlds"]]
        inspect_scope(c["scope"][key], c["worlds"], flags, pos)


def main():
    if not __debug__:
        raise SystemExit("Use Python without -O to run this check.")
    payload = (HERE / "netcase_data.json").read_bytes()
    data = json.loads(payload)
    counts = Counter()
    rows = {}
    index = HERE / "flipworld_index.jsonl"
    if index.exists():
        assert sha256(index.read_bytes()).hexdigest() == data["meta"]["files"][index.name]
        with index.open(encoding="utf8") as f:
            for line in f:
                item = json.loads(line)
                if any(case["doc"] == item["id"] for case in data["cases"]):
                    rows[item["id"]] = item
    docs = {}
    for case in data["cases"]:
        case_check(case, rows[case["doc"]] if index.exists() else None, counts)
        key = case["doc"]
        value = (case["theory"], case["tokens"], case["questions"], case["scope"]["all"])
        assert value == docs.setdefault(key, value)
    assert sha256(payload).hexdigest() == DATA_SHA
    print("OK", len(docs), "documents", len(data["cases"]), "cases", dict(counts),
          "index" if index.exists() else "embedded data only")


if __name__ == "__main__":
    main()
