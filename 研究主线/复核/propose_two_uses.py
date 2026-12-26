"""只读普通段落。冻结两处后用及早先候选。首次版本不用外部词典或答案。
python -B -X utf8 propose_two_uses.py text.json english.udpipe --save new.json
"""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DOC = "09415be2a12b05ff4e293db1dc7e78044d0b1f9b3404b4c7f7650bf94a67a060"
PLAN = "51d009760335943e32be93223263afb851e0e0ec0697681f8da04edbde768e15"
UD = "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"
CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "ADV"}
GENERIC = set(
    "we i can will use be these those this that have do there may might would many much some one it all other".split()
)
OPERATIONS = {
    "group": "group split separate stratify break subset among divide subgroup each distinct restrict include exclude select filter classify category",
    "compare": "compare comparison relative between versus difference differ greater less more higher lower likely ratio versus twice large small than",
    "aggregate": "count rate percentage percent average total number sum proportion share fraction probability mean frequency per",
    "fit": "fit model regression control adjust conditional estimate predict coefficient association correlate odds",
    "report": "show see indicate find observe table chart graph figure test compute calculate result",
}
TERMS = {word: cat for cat, forms in OPERATIONS.items() for word in forms.split()}
NUM = re.compile(r"^[+-]?\d+(?:[.,]\d+)*%?$")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def parse(texts, model):
    from ufal.udpipe import Model, ProcessingError, Sentence

    assert digest(model) == UD
    net = Model.load(str(model))
    if net is None:
        raise ValueError("UDPipe")
    parts = []
    for p, paragraph in enumerate(texts):
        tokenizer = net.newTokenizer("ranges")
        tokenizer.setText(paragraph)
        sent = Sentence()
        error = ProcessingError()
        while tokenizer.nextSentence(sent, error):
            if not net.tag(sent, net.DEFAULT) or not net.parse(sent, net.DEFAULT):
                raise ValueError("句法")
            words = []
            for w in list(sent.words)[1:]:
                m = re.search(r"TokenRange=(\d+):(\d+)", w.misc)
                if m is None:
                    raise ValueError("缺少位置")
                a, b = map(int, m.groups())
                assert 0 <= a < b <= len(paragraph)
                words.append([a, b, w.lemma.lower(), w.upostag, w.head, w.deprel])
            if words:
                parts.append(dict(p=p, words=words))
        if error.occurred():
            raise ValueError(error.message)
    return parts


def fields(part):
    w = part["words"]
    lem = [v[2] for v in w]
    active = {
        k
        for k, t in enumerate(w)
        if t[3] in CONTENT
        and t[2] not in GENERIC
        and (re.search("[a-z]", t[2]) or NUM.fullmatch(t[2]))
    }
    items = [lem[k] for k in sorted(active)]
    ops = [(k, TERMS[x]) for k, x in enumerate(lem) if x in TERMS]
    return lem, active, items, ops


def propose(parts):
    info = [fields(x) for x in parts]
    history = defaultdict(list)
    for i, (_, _, items, _) in enumerate(info):
        for item in set(items):
            history[item].append(i)

    def span(s, a, b):
        words = parts[s]["words"]
        return [parts[s]["p"], words[a][0], words[b - 1][1]]

    def anchors(s, changed, common, cutoff):
        words = parts[s]["words"]
        changed_words = {words[k][2] for k in changed}
        # 先查区分两侧的字，再查被这些字修饰的名词。
        dependent = {words[words[k][4] - 1][2] for k in changed if words[k][4]}
        candidates = set()
        for w in changed_words:
            candidates.update(u for u in history[w] if u < cutoff)
        if not candidates:
            return None, None

        def val(t):
            kept = set(info[t][2])
            return (
                len(changed_words & kept),
                len(kept & dependent),
                len(common & kept),
                bool(info[t][3]),
                t,
            )

        def evidence(t):
            return dict(
                sent=t,
                rank=list(val(t)),
                words=[
                    span(t, k, k + 1)
                    for k in sorted(info[t][1])
                    if info[t][0][k] in changed_words
                ],
            )

        return evidence(max(candidates, key=val)), evidence(max(candidates))

    candidates = []
    possible = set()
    for word, positions in history.items():
        if word not in GENERIC:
            possible.update(combinations(positions, 2))
    for i, j in sorted(possible):
        a, ai, left, opa = info[i]
        b, bi, right, opb = info[j]
        common = set(left) & set(right)
        if not (opa or opb) or not common:
            continue
        only_a = [k for k in sorted(ai) if a[k] not in common]
        only_b = [k for k in sorted(bi) if b[k] not in common]
        if not only_a or not only_b:
            continue
        # 顺序对齐，保留两侧都写出的不同项。上游必须早于两句话。
        diffs = []
        aligned = 0
        for op, begin, end, x, y in SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes():
            if op == "equal":
                aligned += sum(k in ai for k in range(begin, end))
                continue
            first = [k for k in only_a if begin <= k < end]
            second = [k for k in only_b if x <= k < y]
            if first and second:
                diffs.append((first, second))
        if not diffs:
            continue
        ops = sorted({t for _, t in opa} & {t for _, t in opb})
        for first, second in diffs:
            rank, nearest = zip(
                anchors(i, first, common, i), anchors(j, second, common, i), strict=True
            )
            known = [w["sent"] for w in rank if w]
            matching_types = {parts[i]["words"][k][3] for k in first} & {
                parts[j]["words"][k][3] for k in second
            }
            score = [
                len(set(known)),
                int(bool(ops)),
                int(bool(matching_types)),
                2 * aligned / max(1, len(left) + len(right)),
                len(common),
                -(len(first) + len(second)),
            ]
            marks = []
            for s, ks, action in ((i, first, opa), (j, second, opb)):
                words = parts[s]["words"]
                marks.append(
                    dict(
                        sent=s,
                        slot=span(s, ks[0], ks[-1] + 1),
                        terms=[span(s, k, k + 1) for k in ks],
                        roles=[
                            [
                                words[k][5],
                                span(s, words[k][4] - 1, words[k][4])
                                if words[k][4]
                                else None,
                            ]
                            for k in ks
                        ],
                        operation=[[label, span(s, k, k + 1)] for k, label in action],
                    )
                )
            candidates.append(
                dict(
                    score=score,
                    uses=marks,
                    operations=ops,
                    shared=sorted(common),
                    sources=rank,
                    nearest=nearest,
                )
            )
    candidates.sort(key=lambda x: x["score"], reverse=True)
    chosen = []
    used = set()
    for k, c in enumerate(candidates):
        both = {u["sent"] for u in c["uses"]}
        if not both & used:
            chosen.append(k)
            used.update(both)
        if len(chosen) == 3:
            break
    return candidates, chosen


def main():
    if not __debug__:
        raise SystemExit("请保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("text", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--save", type=Path, required=True)
    a = ap.parse_args()
    texts = json.loads(a.text.read_bytes())
    assert sha256(compact(texts)).hexdigest() == DOC
    assert digest(HERE / "两处后用-看正文前.md") == PLAN
    parts = parse(texts, a.model)
    candidates, chosen = propose(parts)
    data = dict(
        doc=DOC,
        plan=PLAN,
        program=digest(Path(__file__)),
        model=UD,
        test="先假设各侧只采用同侧较早的来源。交换两个来源作为对照。只动一侧取值，该侧接收的输入随动，另一侧输入应保持。最终结论是否随动、是否存在重算或共同依据均未决。",
        parts=parts,
        candidates=candidates,
        chosen=chosen,
    )
    with a.save.open("xb") as f:
        f.write(compact(data))
    print(
        len(parts), len(candidates), len(chosen), digest(a.save), a.save.stat().st_size
    )


if __name__ == "__main__":
    main()
