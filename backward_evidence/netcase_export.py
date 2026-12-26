"""Reproduce a small ProofWriter casebook from frozen, audited local sources.

No network access, GPU, model, or tokenizer. Run with Python 3.11+ and -B.
Default: rebuild in memory and compare with the checked-in JSON.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import flipworld_logic as fw
import proofext_logic as logic
from proofext_fetch import CACHE, URL
from proofext_measure import replay

BASE = Path(__file__).resolve().parent
DEST = BASE / "netcase_data.json"
SOURCE = "OWA-depth-5-meta-test.jsonl"
REVISION = "1ea54127d3bd52f6d753d9257b32a6380b873907"
SPLIT_HASH = "c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842"
INDEX_HASH = "15450d558ee01b3f5c8b178c687da246a170fe0dec69e14ac78dc231da0036cd"
PREFIX = "AttNeg-OWA-D5-"
# Only titles, short glosses, and the choice of demo switches are editorial.
# Proofs, answers, source strings and keep sets are always derived from input.
CASES = [
    ("1021", "Q9", [141, 146], [141],
     "两次删词抵消了错误", "Bob 是蓝色的吗？",
     "只删 141，规则会推出 Bob 不是蓝色，原来的蓝色证据仍在。再删 146，规则改为推出蓝色。补回 146 就会再次出现冲突。"),
    ("1195", "Q14", [43, 57], [43, 57],
     "两个位置一起删才改变答案", "Fiona 安静吗？",
     "删 43 让 Fiona 从不冷变成冷，由冷推出圆。再删 57，圆且冷就能推出不安静。单删其中任一处，问题都仍然未知。"),
    ("1195", "Q17", [43, 57, 62], [43, 57, 62],
     "第三处决定最后一步", "Fiona 不粗糙吗？",
     "删 43 和 57 可推出不安静。再删 62，结论改为安静。圆和安静共同推出粗糙，恰好反驳题目。三个位置少删任何一处都无法反驳。"),
    ("748", "Q1", [19, 32, 66, 89], [32, 66, 89],
     "原证据和新反证同时成立", "Erin 没有毛吗？",
     "保留 19，原文仍直接说 Erin 没有毛。同时删掉 32、66、89 后，白色和绿色推出粗糙，再推出友善和大，最终推出有毛。两条证据同时成立。"),
    ("729", "Q13", [27, 109], [27, 109],
     "两个保留位置可以互换", "Dave 不友善吗？",
     "Dave 是圆的，所以有毛。只删 27 或 109 都不够。同时删去两处，聪明和有毛就能推出友善。要保护整篇的所有问题，留下这两处中的任何一处都够。"),
]
LABELS = {
    "1021": ["前提中的不聪明", "结论中的不是蓝色"],
    "1195": ["Dave 不是白色", "Fiona 不冷", "前提中的不冷", "结论中的不安静"],
    "748": ["Anne 没有毛", "Erin 没有毛", "Erin 不是白色", "结论中的不友善", "前提中的不友善"],
    "729": ["Charlie 不是白色", "Dave 不聪明", "结论中的不圆", "前提中的没有毛"],
}
STATE_NAMES = {"U": "未知", "T": "成立", "F": "不成立", "C": "冲突"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf8"))


def records(path, ids, split=None):
    result = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            if item["id"] in ids and (split is None or item["split"] == split):
                assert item["id"] not in result
                result[item["id"]] = item
    assert result.keys() == ids
    return result


def inputs(source):
    ids = {PREFIX + case[0] for case in CASES}
    files = ["flipworld_audit_lock.json", "flipworld_audit_results.json",
             "flipworld_index.jsonl", "flipworld_higher_lock.json",
             "flipworld_higher_results.json", "flipworld_cover_results.json",
             "robust_lock.json", "robust_results.json", "robust_trace.jsonl",
             "robust_finish_lock.json", "robust_finish_results.json",
             "robust_finish_trace.jsonl", "proofext_logic.py", "proofext_measure.py",
             "flipworld_logic.py", "proofext_fetch.py"]
    digests = {name: sha(BASE / name) for name in files}
    audit = load("flipworld_audit_lock.json")
    assert sha(source) == audit["data"] == SPLIT_HASH
    assert all(digests[key] == value for key, value in audit["code"].items() if key in digests)
    results = load("flipworld_audit_results.json")
    assert results["lock"] == digests["flipworld_audit_lock.json"]
    assert results["index"] == digests["flipworld_index.jsonl"] == INDEX_HASH
    high_lock = load("flipworld_higher_lock.json")
    assert high_lock["audit"] == results["lock"] and high_lock["index"] == INDEX_HASH
    high, cover = load("flipworld_higher_results.json"), load("flipworld_cover_results.json")
    assert high["lock"] == digests["flipworld_higher_lock.json"]
    assert cover["index"] == INDEX_HASH and cover["high"] == digests["flipworld_higher_results.json"]
    assert load("robust_lock.json")["inputs"] == {"audit": results["lock"], "coordinates": INDEX_HASH}
    for prefix in ("robust", "robust_finish"):
        previous = load(prefix + "_results.json")
        for key, suffix in [("lock", "_lock.json"), ("trace", "_trace.jsonl")]:
            assert previous[key] == digests[prefix + suffix]
    original = records(source, ids)
    ix = records(BASE / "flipworld_index.jsonl", ids)
    robust = records(BASE / "robust_trace.jsonl", ids)
    certificates = records(BASE / "robust_finish_trace.jsonl", ids, "delete")
    table = {r[0]: r[1:] for r in high["trace"] if r[0] in ids}
    covers = {r[0]: r[1:] for r in cover["trace"] if r[0] in ids}
    meta = dict(dataset="ProofWriter OWA depth-5 meta-test", archive=URL,
                member="proofwriter-dataset-V2020.12.3/OWA/depth-5/meta-test.jsonl",
                datasetSha256=SPLIT_HASH, tokenizer="Mapika/decider-0.8b",
                revision=REVISION, tokenizerSha256=audit["tokenizer"],
                tokenId=fw.NOT, tokenText=" not", states=STATE_NAMES,
                coordinates="原文整篇零起算。字符区间左闭右开，含 not 前的空格。位置在删词后不重排。",
                scope="每次只删除已有的 not。问题中的正反两侧按题目方向判定。证明取前向队列首次到达的推导。",
                files=digests)
    return meta, {k: (original[k], ix[k], table[k], covers[k], robust[k], certificates[k]) for k in ids}


def bits(mask, positions):
    return [p for i, p in enumerate(positions) if mask & (1 << i)]


def subset_masks(universe):
    w = universe
    while True:
        yield w
        if not w:
            return
        w = (w - 1) & universe


def label(atom):
    # This casebook uses named individuals and attributive predicates only.
    subject, verb, prop, sign = atom
    assert subject not in logic.VARS and verb == "is" and sign in ("+", "-")
    text = f"{subject} is {'not ' if sign == '-' else ''}{prop}."
    assert logic.parse_sentence(text) == ((), atom)
    return text


def proof(goal, clauses, sentences, depths, reasons):
    if goal not in depths:
        return None
    nodes = {}
    domain = logic.domain_of(clauses)

    def visit(a):
        if a in nodes:
            return
        edge = reasons[a]
        assert a == edge.head and edge.key in clauses
        assert edge in logic.instances(edge.key, *clauses[edge.key], domain)
        assert depths[a] == 1 + max((depths[b] for b in edge.body), default=-1)
        for b in edge.body:
            assert depths[b] < depths[a]
            visit(b)
        nodes[a] = dict(id=label(a), text=label(a), source=edge.key, depth=depths[a],
                        sentence=sentences[edge.key], binding=edge.binding,
                        premises=[label(b) for b in edge.body], successors=[])
        for b in edge.body:
            if label(a) not in nodes[b]["successors"]:
                nodes[b]["successors"].append(label(a))

    visit(goal)
    assert set(x["source"] for x in nodes.values()) == logic.reconstruct(reasons, goal)[0]
    return dict(root=label(goal), depth=depths[goal], nodes=list(nodes.values()))


def scope(flags, positions):
    full = (1 << len(positions)) - 1
    assert not flags[0] and len(flags) == full + 1
    wrong = [w for w in range(full + 1) if flags[w]]
    minimal = [w for w in wrong if all(not flags[s] for s in subset_masks(w) if s != w)]
    must = [w for w in minimal if w.bit_count() == 1]
    failures = {k: [s for s in wrong if not s & k] for k in range(full + 1)}
    assert all(bool(failures[k]) == any(not s & k for s in minimal) for k in failures)

    def best(safe):
        candidates = [k for k in range(full + 1) if safe(k)]
        size = min(k.bit_count() for k in candidates)
        tie = [k for k in candidates if k.bit_count() == size]
        k = tie[0]
        return dict(kept=bits(k, positions), deleted=bits(full ^ k, positions),
                    failures=[bits(s, positions) for s in failures[k]],
                    ties=[bits(j, positions) for j in tie])

    once = best(lambda k: not flags[full ^ k])
    robust = best(lambda k: not failures[k])
    assert len(once["kept"]) <= len(robust["kept"]) and not robust["failures"]
    return dict(must=bits(sum(must), positions), minimalBad=[bits(w, positions) for w in minimal],
                once=once, robust=robust)


def build(case, data):
    num, qid, switches, focus, title, question_zh, summary = case
    doc, index, prior, cover, results, cert = data
    text = doc["theory"]
    original, spans, questions = fw.prepare(doc)
    target = questions[qid]
    assert label(target) == doc["questions"][qid]["question"]
    assert list(index["q"]) == list(questions)
    sentences = [dict(id=key, order=i, lo=lo, hi=hi, text=text[lo:hi])
                 for i, (key, (lo, hi)) in enumerate(spans.items(), 1)]
    assert " ".join(row["text"] for row in sentences) == text
    edit_indices = [i for i, row in enumerate(index["edits"]) if row[-1] == "-"]
    changes = [fw.Change(*index["edits"][i][:-1], True) for i in edit_indices]
    positions = [c.pos for c in changes]
    assert positions == sorted(set(positions)) == prior[0] == cover[0] == results["ids"] == cert["positions"]
    assert [c.at for c in changes] == [m.start() for m in re.finditer(r" not\b", text)]
    assert set(focus) <= set(switches) <= set(positions)
    assert switches == sorted(set(switches)) and len(switches) <= 4
    tokens = []
    for ch, title_zh in zip(changes, LABELS[num], strict=True):
        lo, hi = spans[ch.source]
        assert lo <= ch.at < ch.at + 4 <= hi and text[ch.at:ch.at+4] == " not"
        body, head = original[ch.source]
        assert (body + (head,))[ch.slot][-1] == "-"
        assert ch.role == ("fact" if not body else "premise" if ch.slot < len(body) else "head")
        tokens.append(dict(pos=ch.pos, id=fw.NOT, at=ch.at, end=ch.at+4, source=ch.source,
                           slot=ch.slot, role=ch.role, label=title_zh))
    indexed = {key: [int(x, 16) for x in pair] for key, pair in index["q"].items()}
    low_order = {w: i for i, w in enumerate(fw.worlds(len(index["edits"])))}
    worlds = []
    baseline = {}
    for mask in range(1 << len(positions)):
        edits = tuple(i for i in range(len(changes)) if mask & (1 << i))
        edited = text
        for i in reversed(edits):
            at = changes[i].at
            edited = edited[:at] + edited[at+4:]
        clauses, ranges = logic.parse_theory(edited)
        assert clauses == fw.revised(original, changes, edits)
        actual = {k: edited[lo:hi] for k, (lo, hi) in ranges.items()}
        depths, reasons, _ = logic.close_full(logic.compile_full(clauses))
        # Re-ground independently and scan until saturation, including unproved targets.
        known = replay(clauses, clauses)
        assert set(depths) == known
        states = {k: fw.STATE[int(a in known) + 2*int(logic.dual(a) in known)]
                  for k, a in questions.items()}
        if not mask:
            baseline = states
            for k, value in states.items():
                assert dict(T=True, F=False, U="Unknown")[value] == doc["questions"][k]["answer"]
        if len(edits) <= 2:
            j = low_order[tuple(edit_indices[i] for i in edits)]
            for k, value in states.items():
                x, y = indexed[k]
                assert value == fw.STATE[((x >> j) & 1) + 2*((y >> j) & 1)]
        changed = [k for k in questions if baseline[k] != states[k]]
        paths = {key: proof(a, clauses, actual, depths, reasons)
                 for key, a in (("goal", target), ("opposite", logic.dual(target)))}
        assert states[qid] == fw.STATE[int(bool(paths["goal"])) + 2*int(bool(paths["opposite"]))]
        worlds.append(dict(mask=mask, deleted=bits(mask, positions), state=states[qid],
                           changed=changed, proofs=paths))
    single = scope([qid in w["changed"] for w in worlds], positions)
    all_q = scope([bool(w["changed"]) for w in worlds], positions)
    # Tie-break is the lowest unsigned keep mask after minimizing cardinality.
    assert all_q["must"] == bits(prior[1], positions) == bits(cover[1], positions)
    assert all_q["minimalBad"] == [bits(w, positions) for w in prior[5]]
    assert all_q["once"]["kept"] == bits(prior[3], positions)
    assert all_q["robust"]["kept"] == bits(prior[4], positions)
    assert bits(cover[3], positions) in all_q["robust"]["ties"]
    assert prior[4] == results["rows"]["all"]["optimum"] == cert["rows"]["all"]["keep"]
    assert results["rows"]["all"]["measured"]["direct"][1] == prior[4]
    assert all(worlds[w]["changed"] for w in cert["rows"]["all"]["cuts"])
    if qid == next(iter(questions)):
        assert single["robust"]["kept"] == bits(results["rows"]["1"]["optimum"], positions)
    local = [worlds[sum(1 << positions.index(pos) for pos in bits(w, switches))]
             for w in range(1 << len(switches))]
    assert [w["deleted"] for w in local] == [bits(w, switches) for w in range(len(local))]
    assert any(w["deleted"] == focus and qid in w["changed"] for w in local)
    return dict(id=f"{num}-{qid}", doc=doc["id"], qid=qid, title=title, summary=summary,
                question=doc["questions"][qid]["question"], questionZh=question_zh,
                questions={k: v["question"] for k, v in doc["questions"].items()},
                goal=label(target), opposite=label(logic.dual(target)), questionCount=len(questions),
                theory=text, sentences=sentences, tokens=tokens, switches=switches, focus=focus,
                local=local, worlds=worlds, scope=dict(single=single, all=all_q))


def produce(path):
    meta, rows = inputs(path)
    cases = [build(case, rows[PREFIX + case[0]]) for case in CASES]
    outcomes = {x["id"]: "".join(w["state"] for w in x["local"]) for x in cases}
    # These assertions test the independently computed cases against their Chinese glosses.
    assert outcomes == {"1021-Q9": "TCTT", "1195-Q14": "UUUF", "1195-Q17": "UUUUUUUF",
                        "748-Q1": "TFTFTFTFTFTFTFCF", "729-Q13": "UUUF"}, outcomes
    assert cases[0]["scope"]["all"]["once"]["failures"] == [[141]]
    assert cases[-1]["scope"]["all"]["robust"]["ties"] == [[27], [109]]
    assert cases[3]["scope"]["single"]["minimalBad"] == [[19], [32, 66, 89]]
    return dict(version=1, meta=meta, cases=cases)


def main():
    if not __debug__:
        raise SystemExit("Assertions are required. Use Python without -O.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="regenerate the casebook")
    ap.add_argument("--source", type=Path, default=CACHE / SOURCE)
    args = ap.parse_args()
    result = produce(args.source)
    data = (json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if args.write:
        DEST.write_bytes(data)
    assert DEST.read_bytes() == data, "Casebook differs from verified inputs"
    print("netcase_data.json", len(data), "bytes sha256", hashlib.sha256(data).hexdigest())
    for c in result["cases"]:
        print(c["id"], len(c["worlds"]), "worlds", "".join(w["state"] for w in c["local"]),
              "single", c["scope"]["single"]["robust"]["kept"], "all", c["scope"]["all"]["robust"]["kept"])


if __name__ == "__main__":
    main()
