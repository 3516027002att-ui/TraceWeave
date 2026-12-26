"""Offline case study for four editable negations and five retention objectives.

Use Python 3.11+ without -O. Default rebuilds in memory and compares bytes.
The exporter reads English only. netfuture_verify.py checks official logic.
"""
from __future__ import annotations

import argparse
from functools import reduce
import hashlib
import json
from math import prod
from operator import or_
from pathlib import Path
import re

import flipworld_logic as fw
import proofext_logic as logic
import netcase_export as nc

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "netfuture_data.json"
DOC = "AttNeg-OWA-D5-1206"
PINS = {
    "flipworld_index.jsonl": nc.INDEX_HASH,
    "continuation_trace.jsonl": "d5c9d2ebe0c1195e80d7a49a3bd04ff987b9be1aeca67be768d7dd9c40ba8cb1",
    "continuation_one_trace.jsonl": "a41a99e464ea3fa064cf5e5174bd862269163203d851b29e327893458e397f3c",
    "flipworld_audit_lock.json": "64966e1da30973406b2f42699570e0cfb7cfb87a3af52badddaef91da3cc9890",
    "proofext_logic.py": "87bf5923791367467b3561c85352afe2fd5aba62c82f0a48af6933a70ac3f862",
    "flipworld_logic.py": "34b75e1d502de23ef6487610d85af0451b990b313484e5ac5ef1cd47bf428588",
    "netcase_export.py": "542328c5fc35af2be4891d05551de3ab1189f1fb21a2865c191d94d51d63a01a",
}
MODES = {
    "given": ("原有 22 道题", "第 1 题要求判断「Anne 不是蓝色」是否成立。删掉位置 2 的 not，原文的直接证据就反了。"),
    "atoms": ("当前全部事实与推论", "原题没有直接问 Dave 是否友善。删掉位置 7 的 not，Dave 变得友善，还能推出他是蓝色的。"),
    "one": ("至多补 1 条相容事实", "补入 Erin 很年轻。位置 87 决定规则 8 需要蓝色还是非蓝色，删掉它会让粗糙和不粗糙同时成立。"),
    "compatible": ("任意相容补充", "年轻能推出友善，友善又能推出蓝色。保留位置 87 后，规则 8 在相容的原文里永远无法触发，位置 92 可以省掉。"),
    "any": ("任意补充，允许冲突", "补入 Anne 很年轻。原文能同时推出她是蓝色和不是蓝色。规则 8 被触发后，位置 92 决定她是否粗糙。"),
}
GLOSSES = {
    "Anne is not blue.": ("anneBlue", "Anne 不是蓝色的吗？"),
    "Dave is not kind.": ("daveKind", "Dave 不友善吗？"),
    "Erin is rough.": ("erinRough", "Erin 粗糙吗？"),
    "Anne is rough.": ("anneRough", "Anne 粗糙吗？"),
}
TOKEN_LABELS = ("Anne 不是蓝色", "Dave 不友善", "规则 8 的前提要求不是蓝色", "规则 8 的结论是不粗糙")


def load(source):
    assert nc.sha(source) == nc.SPLIT_HASH
    assert all(nc.sha(ROOT / key) == digest for key, digest in PINS.items())
    def single(path, split=None):
        with path.open("rb") as stream:
            values = []
            for line in stream:
                if DOC.encode() in line:
                    row = json.loads(line)
                    if row["id"] == DOC and (split is None or row["split"] == split):
                        values.append(row)
            assert len(values) == 1
            return values[0]
    return (single(source), single(ROOT / "flipworld_index.jsonl"),
            single(ROOT / "continuation_trace.jsonl", "delete"),
            single(ROOT / "continuation_one_trace.jsonl", "delete"))


def instances(clauses):
    domain = logic.domain_of(clauses)
    return [e for key, (body, head) in clauses.items()
            for e in logic.instances(key, body, head, domain)]


def local_table(ground, who, symbols):
    """One bit per subset, including the empty subset as bit 0."""
    width = 1 << len(symbols)
    full = (1 << width) - 1
    # For bit i the pattern alternates runs of 2**i zeros and ones.
    seen = {a: (full // ((1 << (1 << i)) + 1)) << (1 << i)
            for i, a in enumerate(symbols)}
    selected = [e for e in ground if e.head[0] == who]
    assert all(a[0] == who for e in selected for a in e.body)
    while True:
        touched = False
        for e in selected:
            rows = full
            for a in e.body:
                rows &= seen[a]
            if rows & ~seen[e.head]:
                seen[e.head] |= rows
                touched = True
        if not touched:
            return seen


def exhaustive(grounded, questions):
    """All input counts by exact factorization across independent individuals."""
    original = grounded[0]
    assert all(a[0] == e.head[0] and a[1] == e.head[1] == "is"
               for row in grounded for e in row for a in (*e.body, e.head))
    entities = sorted({e.head[0] for e in original})
    attributes = sorted({a[2] for e in original for a in (*e.body, e.head)})
    assert (len(entities), len(attributes)) == (4, 7)
    tables = []
    universe = []
    width = 1 << (2 * len(attributes))
    full = (1 << width) - 1
    for who in entities:
        symbols = [(who, "is", prop, sign) for prop in attributes for sign in "+-"]
        universe.extend(symbols)
        base = local_table(original, who, symbols)
        valid = full ^ reduce(or_, (base[a] & base[logic.dual(a)] for a in symbols[::2]), 0)
        assert valid & 1
        ask = {a for q in questions.values() if q[0] == who for a in (q, logic.dual(q))}
        assert ask <= base.keys()
        rows = []
        for ground in grounded:
            got = local_table(ground, who, symbols)
            diff = reduce(or_, (base[a] ^ got[a] for a in symbols), 0)
            query = any((got[q] ^ base[q]) & 1 for q in ask)
            rows.append((diff, query))
        tables.append((symbols, valid, rows))
    total = dict(given=1, atoms=1,
                 one=1 + sum(sum((valid >> (1 << j)) & 1 for j in range(len(sym)))
                             for sym, valid, _ in tables),
                 compatible=prod(v.bit_count() for _, v, _ in tables),
                 any=width ** len(entities))
    counts = {k: [] for k in MODES}
    shortest = []
    for m in range(len(grounded)):
        atom_fail = any(rows[m][0] & 1 for _, _, rows in tables)
        counts["given"].append(int(any(rows[m][1] for _, _, rows in tables)))
        counts["atoms"].append(int(atom_fail))
        agree = [full ^ rows[m][0] for _, _, rows in tables]
        counts["compatible"].append(total["compatible"] - prod(
            (a & v).bit_count() for a, (_, v, _) in zip(agree, tables, strict=True)))
        counts["any"].append(total["any"] - prod(a.bit_count() for a in agree))
        # A global singleton can affect its own component only. All other
        # components remain at their empty-input closures.
        compatible = []
        unrestricted = []
        for idx, (symbols, valid, rows) in enumerate(tables):
            other = any((r[m][0] & 1) for j, (_, _, r) in enumerate(tables) if j != idx)
            for j, a in enumerate(symbols):
                bit = 1 << (1 << j)
                if other or rows[m][0] & bit:
                    unrestricted.append(a)
                    if valid & bit:
                        compatible.append(a)
        counts["one"].append(int(atom_fail) + len(compatible))
        shortest.append({"any": unrestricted, "one": compatible})
    stats = dict(entities=entities, attributes=attributes, signedAtoms=len(universe),
                 localInputs=width, localCompatible={s[0][0]: v.bit_count() for s,v,_ in tables},
                 groundClauses=len(original))
    return universe, total, counts, shortest, stats


def state(known, a):
    return fw.STATE[int(a in known) + 2 * int(logic.dual(a) in known)]


def run(pair, extra):
    clauses, actual = pair
    clauses = dict(clauses)
    actual = dict(actual)
    for j, atom in enumerate(extra, 1):
        key = f"extra{j}"
        actual[key] = nc.label(atom)
        clauses[key] = logic.parse_sentence(actual[key])
    depth, reason, _ = logic.close_full(logic.compile_full(clauses))
    return clauses, actual, depth, reason


def select_targets(versions, questions, erin, anne):
    """First affected given question, falling back to a lost direct fact."""
    targets = {}
    for i, extra in enumerate(([], [], [erin], [anne])):
        original = run(versions[0], extra)[2]
        edited = run(versions[1 << i], extra)[2]
        changed = [(qid, a) for qid, a in questions.items() if state(original, a) != state(edited, a)]
        if changed:
            qid, goal = changed[0]
        else:
            qid = None
            goal = min(original.keys() - edited.keys(), key=lambda a: (original[a], nc.label(a)))
        sent = nc.label(goal)
        name, zh = GLOSSES[sent]
        targets[name] = dict(qid=qid, question=sent, goal=sent, questionZh=zh,
                             opposite=nc.label(logic.dual(goal)))
    assert len(targets) == 4
    return targets


def context(label, summary, extra, versions, positions, questions, universe):
    worlds = []
    for m, pair in enumerate(versions):
        clauses, actual, depth, reason = run(pair, extra)
        if not m:
            original = depth
        states = {k: state(depth, a) for k, a in questions.items()}
        changed = [k for k, a in questions.items() if states[k] != state(original, a)]
        diff = [nc.label(a) for a in universe if (a in depth) != (a in original)]
        known = [nc.label(a) for a in universe if a in depth]
        conflicts = [nc.label(a) for a in universe[::2] if state(depth, a) == "C"]
        targets = {}
        for text, (name, _) in GLOSSES.items():
            a = logic.parse_sentence(text)[1]
            proofs = {side: nc.proof(goal, clauses, actual, depth, reason)
                      for side, goal in (("goal", a), ("opposite", logic.dual(a)))}
            targets[name] = dict(state=state(depth, a), proofs=proofs)
        worlds.append(dict(mask=m, deleted=nc.bits(m, positions), changed=changed,
                           changedAtoms=diff, known=known, states=states,
                           consistent=not conflicts, conflicts=conflicts, targets=targets))
    return dict(label=label, summary=summary, facts=[nc.label(a) for a in extra],
                compatible=worlds[0]["consistent"], worlds=worlds)


def choose(mode, contexts, targets, mask):
    candidates = []
    for cid, ctx in contexts.items():
        if mode in ("given", "atoms") and ctx["facts"]:
            continue
        if mode in ("one", "compatible") and not ctx["compatible"]:
            continue
        if mode == "one" and len(ctx["facts"]) > 1:
            continue
        before, after = ctx["worlds"][0], ctx["worlds"][mask]
        for name, t in targets.items():
            if mode == "given" and t["qid"] is None:
                continue
            if before["targets"][name]["state"] != after["targets"][name]["state"]:
                candidates.append((len(ctx["facts"]), not ctx["compatible"],
                                   t["qid"] is None, list(targets).index(name), cid, name))
    _, _, _, _, cid, name = min(candidates)
    return dict(mask=mask, context=cid, target=name)


def objective(mode, positions, total, counts, contexts, targets):
    flags = [bool(v) for v in counts]
    result = nc.scope(flags, positions)
    witnesses = [choose(mode, contexts, targets, m) if bad else None for m, bad in enumerate(flags)]
    plans = []
    for keep in range(len(flags)):
        allowed = [m for m in range(len(flags)) if not (m & keep)]
        failures = [m for m in allowed if flags[m]]
        bad = min(failures, key=lambda m: (m.bit_count(), m), default=None)
        witness = witnesses[bad] if bad is not None else None
        plans.append(dict(mask=keep, kept=nc.bits(keep, positions), allowed=allowed,
                          failures=failures, witness=witness))
    # Pick the newly mandatory coordinate, or the latest mandatory one at a tie.
    pos = max(result["must"])
    show = choose(mode, contexts, targets, 1 << positions.index(pos))
    title, summary = MODES[mode]
    result.update(title=title, summary=summary, focus=[pos], context=show["context"],
                  target=show["target"], plans=plans, witnesses=witnesses, totalInputs=str(total),
                  failureCounts=list(map(str, counts)))
    return result


def build(source):
    doc, index, previous, one = load(source)
    text = doc["theory"]
    clauses, spans, questions = fw.prepare(doc)
    sentences = [dict(id=k, order=i, lo=lo, hi=hi, text=text[lo:hi])
                 for i, (k, (lo, hi)) in enumerate(spans.items(), 1)]
    edits = [e for e in index["edits"] if e[-1] == "-"]
    changes = [fw.Change(*row[:-1], True) for row in edits]
    positions = [c.pos for c in changes]
    assert positions == [2, 7, 87, 92] and previous["edits"] == edits
    assert [c.at for c in changes] == [m.start() for m in re.finditer(r" not\b", text)]
    tokens = []
    for c, description in zip(changes, TOKEN_LABELS, strict=True):
        lo, hi = spans[c.source]
        assert lo <= c.at < c.at+4 <= hi and text[c.at:c.at+4] == " not"
        tokens.append(dict(pos=c.pos, id=fw.NOT, at=c.at, end=c.at+4, source=c.source,
                           slot=c.slot, role=c.role, label=description))
    versions = []
    for m in range(1 << len(changes)):
        indices = [i for i in range(len(changes)) if m >> i & 1]
        edited = text
        for i in reversed(indices):
            at = changes[i].at
            edited = edited[:at] + edited[at+4:]
        updated, ranges = logic.parse_theory(edited)
        assert updated == fw.revised(clauses, changes, indices)
        versions.append((updated, {k: edited[lo:hi] for k, (lo, hi) in ranges.items()}))
    universe, totals, counts, shortest, stats = exhaustive(
        [instances(c) for c, _ in versions], questions)
    assert totals["one"] == one["proof"]["admissible"] == 35
    assert totals["any"] == 1 << 56
    assert not counts["atoms"][8] and not counts["compatible"][8]
    assert len(shortest[8]["any"]) == 1
    anne = shortest[8]["any"][0]
    erin = min(shortest[4]["one"], key=nc.label)
    assert nc.label(anne) == "Anne is young." and nc.label(erin) == "Erin is young."
    stats["separatingSingletons"] = {
        str(positions[i]): {k: [nc.label(x) for x in row] for k, row in shortest[1 << i].items()}
        for i in (2, 3)}
    targets = select_targets(versions, questions, erin, anne)
    contexts = {}
    for key, label, summary, extra in (
         ("none", "无补充", "只使用原文中的事实和规则。", []),
         ("erin", "Erin 很年轻", "补入后原文仍相容。Erin 已经是蓝色，规则 8 原本无法用于她。", [erin]),
         ("anne", "Anne 很年轻", "年轻推出友善，再推出蓝色。原文开头又明确说 Anne 不是蓝色，因此出现冲突。", [anne])):
        contexts[key] = context(label, summary, extra, versions, positions, questions, universe)
    scopes = {mode: objective(mode, positions, totals[mode], counts[mode], contexts, targets)
              for mode in MODES}
    for mode, row in (previous["rows"] | {"one": one["one"]}).items():
        assert scopes[mode]["robust"]["kept"] == nc.bits(row["keep"], positions)
    original = contexts["none"]["worlds"][0]
    assert all(dict(T=True, F=False, U="Unknown")[s] == doc["questions"][k]["answer"]
               for k, s in original["states"].items())
    meta = dict(dataset="ProofWriter OWA depth-5 meta-test", archive=nc.URL,
                member="proofwriter-dataset-V2020.12.3/OWA/depth-5/meta-test.jsonl",
                datasetSha256=nc.SPLIT_HASH, tokenizer="Mapika/decider-0.8b",
                tokenizerSha256=nc.load("flipworld_audit_lock.json")["tokenizer"],
                revision=nc.REVISION, tokenId=fw.NOT, tokenText=" not", states=nc.STATE_NAMES,
                coordinates="整篇原文零起算，字符区间左闭右开，含 not 前的空格。删词不重排坐标。",
                scope="只删除原有的 not。相容性以补充后的原文为准。证明取前向队列首次到达的推导。",
                files=PINS)
    case = dict(doc=DOC, theory=text, sentences=sentences, tokens=tokens, switches=positions,
                questions={k: nc.label(a) for k, a in questions.items()}, questionCount=len(questions),
                targets=targets, contexts=contexts, scope=scopes, stats=stats)
    return dict(version=1, meta=meta, case=case)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=nc.CACHE / nc.SOURCE)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = build(args.source)
    raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if args.write:
        DEST.write_bytes(raw)
    assert DEST.read_bytes() == raw
    print(DEST.name, len(raw), "bytes sha256", hashlib.sha256(raw).hexdigest())
    print(data["case"]["stats"])
    for name, row in data["case"]["scope"].items():
        print(name, row["totalInputs"], row["robust"]["kept"], row["context"], row["target"],
              row["failureCounts"])


if __name__ == "__main__":
    main()
