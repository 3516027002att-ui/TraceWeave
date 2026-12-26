"""连续正文中提议生产、接收和竞争关系。只读正文与本地句法及分词，不能读取核验材料。"""

from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import re
import sys
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prepare_pair_article import TOK, write_json  # noqa: E402
from propose_two_uses import CONTENT, GENERIC, parse  # noqa: E402
from pair_roles import CANON, frame, clause_spans  # noqa: E402
from check_result_slots import Shortlist  # noqa: E402

EXTRA = {
    "combine": "combine product multiply divide sum pool average integrate difference subtract contrast ratio compare",
    "condition": "condition restrict include exclude stratify hold limit specify subset group split match",
    "estimate": "estimate predict fit compute calculate obtain generate derive construct form create assign adjust transform measure produce yield return record collect recover calculate derive build",
    "use": "use take apply enter supply include feed pass input plug read rely depend incorporate account substitute",
    "infer": "infer indicate imply suggest show demonstrate conclude explain follow mean justify determine test assess check examine evaluate",
    "report": "report claim argue say propose recommend observe find notice illustrate provide",
    "change": "change increase decrease affect cause reduce modify influence alter",
    "sign": "positive negative negligible strong weak pronounced different larger greater smaller significant higher lower",
}
KIND = {v: k for k, vs in EXTRA.items() for v in vs.split()}
NOM = set(
    "ratio comparison estimate proportion frequency difference contrast effect score result sum product probability mean distribution coefficient model finding assumption estimate prediction conclusion".split()
)
BRIDGE = re.compile(
    r"\b(?:because|since|thus|therefore|hence|consequently|accordingly|using|used|given|from|based on|with|via|resulting|then|subsequently|thereby|so that|in order to|as a result)\b",
    re.I,
)
REF = set(
    "this these those it its them their above previous former latter same such resulting corresponding which that".split()
)
BLOCK = re.compile(
    r"\b(?:rather than|instead of|reject(?:ed)?|deny|denied|refute|disagree|fail(?:s|ed)? to|cannot|not|never|without)\b",
    re.I,
)
WHY = re.compile(
    r"\b(?:because|since|due to|based on|given that|as a result of)\b", re.I
)
THUS = re.compile(
    r"\b(?:thus|therefore|hence|consequently|accordingly|then|thereby|as a result)\b",
    re.I,
)
GENERIC_N = GENERIC | set(
    "example method result case thing way kind value section approach function type one order".split()
)
TOL = 1e-4
LIGHT = set(
    "do make be have go seem want try hope consider help let need think believe".split()
)
PRED = {
    "estimate",
    "combine",
    "infer",
    "change",
    "sign",
    "difference",
    "high",
    "low",
    "equal",
    "association",
    "fit",
    "mean",
    "fraction",
    "quotient",
    "count",
    "test",
}


def kind_of(w):
    form = w[2]
    return KIND.get(form, CANON.get(form, "other"))


def extract(doc, ud, offsets):
    parts = parse(doc["text"], ud)
    starts = [0]
    for t in doc["text"][:-1]:
        starts.append(starts[-1] + len(t) + 1)
    end = [b for a, b in offsets]
    start = [a for a, b in offsets]

    def tok(sp):
        return [bisect_right(end, sp[0]), bisect_right(start, sp[1] - 1)]

    def ref(sp):
        return dict(c=sp, t=tok(sp))

    acts = []
    unresolved = []
    for sid, part in enumerate(parts):
        p = part["p"]
        text = doc["text"][p]
        zero = starts[p]
        head = p in doc["headings"]
        if head:
            continue
        words = part["words"]
        parents = [w[4] - 1 for w in words]
        # 只把能定位的动作、带判断的系词结构和名词性计算并列列出。
        for a, b in clause_spans(text, words):
            loc = [j for j, w in enumerate(words) if a <= w[0] < w[1] <= b]
            pred = [
                j
                for j in loc
                if (
                    words[j][3] == "VERB"
                    and (
                        kind_of(words[j]) != "other"
                        or (
                            words[j][5] in {"root", "conj", "ccomp", "advcl", "xcomp"}
                            and words[j][2] not in LIGHT
                        )
                    )
                )
                or (
                    words[j][3] in {"ADJ", "NOUN", "NUM", "ADV"}
                    and (kind_of(words[j]) != "other" or words[j][3] in {"ADJ", "NUM"})
                    and any(parents[i] == j and words[i][5] == "cop" for i in loc)
                )
                or (
                    words[j][3] == "NOUN"
                    and words[j][2] in NOM
                    and words[j][5] in {"root", "conj", "appos"}
                )
            ]
            if not pred:
                unresolved.append([p, sid, ref([zero + a, zero + b])])
                continue
            f = frame(
                text, part, zero, a, b, sid, bisect_right(doc["headings"], p), False
            )

            def span(j):
                return [zero + words[j][0], zero + words[j][1]]

            def owner(j):
                seen = set()
                while j in loc and j not in seen:
                    if j in pred:
                        return j
                    seen.add(j)
                    j = parents[j]
                return None

            own = {j: owner(j) for j in loc}
            for k in pred:
                slots = [j for j in loc if own[j] == k]
                assert k in slots
                lemma = words[k][2]
                kind = kind_of(words[k])
                ct = [
                    j
                    for j in slots
                    if words[j][3] in CONTENT
                    and words[j][2] not in GENERIC
                    and any(c.isalnum() for c in text[slice(*words[j][:2])])
                ]

                def terms(js):
                    return sorted(
                        {words[j][2] for j in js if words[j][2] not in GENERIC_N}
                    )

                nouns = [j for j in slots if words[j][3] in {"NOUN", "PROPN", "NUM"}]
                subject = [
                    j for j in slots if words[j][5].startswith(("nsubj", "csubj"))
                ]
                objs = [
                    j
                    for j in slots
                    if words[j][5] in {"obj", "iobj", "obl", "nmod", "nsubj:pass"}
                ]
                dr = [j for j in slots if words[j][2] in REF]
                br = [j for j in slots if BRIDGE.fullmatch(text[slice(*words[j][:2])])]
                clause = text[a:b]
                out = [
                    j
                    for j in slots
                    if (
                        kind in PRED
                        and j in nouns
                        and (
                            words[j][5] in {"obj", "nsubj:pass", "attr"}
                            or (
                                kind
                                in {
                                    "sign",
                                    "high",
                                    "low",
                                    "change",
                                    "equal",
                                    "difference",
                                }
                                and j in subject
                            )
                            or (words[j][2] in NOM and j == k)
                        )
                    )
                ]
                # 角色只记录证据和待检读法，读者补推不写成已证。
                if kind in PRED and k not in out:
                    out = [k, *out]
                role = {
                    z: [ref(span(j)) for j in items]
                    for z, items in (
                        ("subject", subject),
                        ("object", objs),
                        ("pointer", dr),
                        ("link", br),
                        ("output", out),
                    )
                }
                for key in ("scope", "direction", "metric", "when", "group"):
                    role[key] = [ref(v) for v in f["fields"][key]]
                role["stance"] = [[tag, ref(pair)] for tag, pair in f["stance"]]
                role["neg"] = [ref(v) for v in f["negations"]]
                acts.append(
                    dict(
                        id=len(acts),
                        p=p,
                        s=sid,
                        section=f["section"],
                        clause=ref([zero + a, zero + b]),
                        predicate=ref(span(k)),
                        lemma=lemma,
                        kind=kind,
                        role=role,
                        terms=terms(nouns),
                        objects=terms(objs),
                        produced=terms([j for j in out if j in nouns]),
                        subject=terms(subject),
                        point=bool(dr),
                        link=bool(br),
                        blocked=bool(BLOCK.search(clause)),
                        content=[[tok(span(j))[1] - 1, words[j][2]] for j in ct],
                        dependency=[k, parents[k], words[k][5]],
                        refs=[ref(r) for r in f["refs"]],
                    )
                )
    assert all(x["id"] == i for i, x in enumerate(acts))
    return acts, unresolved, parts


def overlap(a, b):
    return sorted(set(a) & set(b))


def key_at(a):
    return a["predicate"]["t"][1] - 1


def generate(acts, text):
    named = defaultdict(list)
    kind = defaultdict(list)
    cited = defaultdict(list)
    hist = []
    rows = []

    def refnames(x):
        return sorted({text[slice(*ref["c"])].lower() for ref in x["refs"]})

    # 每类最多两条倒排表，沿时间从近至远，访问数包括重复命中。
    for x in acts:
        earlier = x["id"]
        streams = [
            [hist],
            [cited[v] for v in refnames(x)[:2]]
            or ([hist] if x["point"] or x["link"] else []),
            [
                named[t]
                for t in sorted(
                    x["terms"],
                    key=lambda w: (-int(w in x["objects"]), len(named[w]), w),
                )[:2]
            ],
            [kind[x["kind"]]] if x["kind"] != "other" else [],
        ]
        picked = {}
        scan = []
        for label, lists in zip(
            ("local", "ref", "term", "class"), streams, strict=True
        ):
            count = 0
            chosen = []
            # 两条表轮流各取一个，禁止预读无用的第九个地址。
            candidates = (
                seq[-step - 1] for step in range(8) for seq in lists if len(seq) > step
            )
            while count < 8 and len(chosen) < 2:
                j = next(candidates, None)
                if j is None:
                    break
                count += 1
                y = acts[j]
                if label == "local" and x["s"] - y["s"] > 1:
                    break
                if label == "class" and x["lemma"] == y["lemma"]:
                    continue
                if j in picked:
                    continue
                chosen.append(j)
                picked[j] = label
            scan.append([label, count, sum(len(seq) for seq in lists) - count, chosen])
        assert len(picked) <= 8
        rows.append(
            dict(row=earlier, pool=list(picked), why=sorted(picked.items()), scan=scan)
        )
        hist.append(earlier)
        for v in refnames(x):
            cited[v].append(earlier)
        for t in x["terms"]:
            named[t].append(earlier)
        kind[x["kind"]].append(earlier)
    return rows


def line(text, x):
    return text[slice(*x["clause"]["c"])]


def pair(x, y, text):
    common = overlap(x["terms"], y["terms"])
    cited = overlap(
        [text[slice(*f["c"])].lower() for f in x["refs"]],
        [text[slice(*f["c"])].lower() for f in y["refs"]],
    )

    def info(a, b):
        deliver = overlap(a["produced"], b["terms"])
        arg = overlap(a["produced"], b["objects"] + b["subject"])
        nearby = abs(a["s"] - b["s"]) <= 1
        child = (
            a["s"] == b["s"]
            and a["dependency"][1] == b["dependency"][0]
            and a["dependency"][2] in {"advcl", "ccomp", "xcomp", "acl", "acl:relcl"}
        )
        why = (
            bool(WHY.search(line(text, a)))
            and (a["clause"] != b["clause"] or child)
            and nearby
        )
        thus = bool(THUS.search(line(text, b))) and b["id"] > a["id"] and nearby
        ref = b["point"] and a["id"] < b["id"] and nearby
        strong = bool(
            (arg or deliver)
            and (nearby or b["point"] or b["link"] or cited or len(common) > 1)
            and (
                b["kind"] in {"use", "combine", "estimate", "infer", "condition"}
                or ref
                or b["link"]
            )
        )
        return dict(
            result=deliver,
            arg=arg,
            child=child,
            why=why,
            thus=thus,
            ref=ref,
            strong=strong,
            key=[
                int(strong),
                int(bool(arg)),
                int(why) + int(thus),
                int(child and b["kind"] != "report"),
                int(ref),
                len(deliver),
                int(b["link"]),
            ],
        )

    ab = info(x, y)
    ba = info(y, x)
    src, rec, cue = (x, y, ab) if ab["key"] >= ba["key"] else (y, x, ba)
    direct = bool(
        cue["strong"]
        or cue["why"]
        or cue["thus"]
        or cue["ref"]
        or cue["child"]
        and rec["kind"] != "report"
    )
    unique = ab["key"] != ba["key"]
    negative = src["blocked"] or rec["blocked"]
    status = "unsure"
    if unique and direct and not negative:
        status = "use?" if cue["strong"] or cue["ref"] else "reason?"
        if rec["kind"] == "report":
            status = "report?"
    common_scope = overlap(
        [text[slice(*v["c"])].lower() for v in x["role"]["scope"]],
        [text[slice(*v["c"])].lower() for v in y["role"]["scope"]],
    )
    support = (
        int(bool(cited))
        + int(cue["ref"])
        + int(cue["child"])
        + int(cue["why"] or cue["thus"])
        + int(cue["strong"])
    )
    has_output = bool(src["role"]["output"])
    concrete = bool(cue["result"] or common)
    roles = [
        has_output,
        bool(rec["role"]["object"] or rec["role"]["subject"]),
        bool(cue["result"]),
        bool(cue["arg"]),
        bool(common_scope),
        bool(common),
        bool(rec["role"]["scope"]),
        bool(src["role"]["scope"]),
    ]
    trial = bool(status in {"use?", "reason?"} and concrete and has_output)
    # 两种排序分开。检索决定哪一项先查，提交排序固定且不读白盒。
    rank = [
        int(bool(cited) or cue["ref"] or cue["why"] or cue["thus"]),
        int(bool(cue["arg"])),
        len(common),
        int(cue["strong"]),
        int(bool(common_scope)),
        -abs(key_at(x) - key_at(y)),
        -x["id"],
    ]
    priority = [
        int(trial),
        sum(roles),
        support,
        int(unique),
        int(not negative),
        -x["id"],
        -y["id"],
    ]
    return dict(
        early=x["id"],
        late=y["id"],
        source=src["id"] if unique else None,
        use=rec["id"] if unique else None,
        common=common,
        scope=common_scope,
        cites=cited,
        xy=ab,
        yx=ba,
        status=status,
        rank=rank,
        priority=priority,
        output=cue["result"] if unique else [],
        operand=cue["arg"] if unique else [],
        test=dict(
            change=src["role"]["output"],
            inspect=rec["predicate"],
            hold_terms=sorted(set(rec["objects"]) - set(cue["result"])),
            check_scope=rec["role"]["scope"],
            identity=cue["arg"] or cue["result"],
            alternative="same inputs, recompute without reading this result",
            prediction="replacement reaches operand only on the proposed path",
        )
        if trial
        else None,
    )


def base_score(name, x, y, s, r, i):
    if name == "sentence":
        return 0.0  # 两个读点属于同一个较晚动作的同一句
    if name == "overlap":

        def j(t):
            left = {word for a, word in x["content"]}
            right = {word for a, word in y["content"] if a <= t}
            return len(left & right) / max(1, len(left | right))

        return j(r) - j(s)
    if name == "log":
        return math.log1p(s - i) - math.log1p(r - i)
    if name == "square":
        return (s - i) ** 2 - (r - i) ** 2
    raise ValueError(name)


def evaluate(doc, ud, tok):
    from tokenizers import Tokenizer

    assert sha256(tok.read_bytes()).hexdigest() == TOK
    text = "\n".join(doc["text"])
    bundle = Tokenizer.from_file(str(tok)).encode(text, add_special_tokens=False)
    assert len(bundle.ids) <= 1536 and len(doc["text"]) <= 32
    acts, unresolved, parts = extract(doc, ud, bundle.offsets)
    rows = generate(acts[:96], text)
    groups = []
    counts = defaultdict(int)
    for x in acts[:96]:
        for t in {pos for pos, _ in x["content"]}:
            counts[t] += 1
    for row in rows:
        y = acts[row["row"]]
        pool = [pair(acts[j], y, text) for j in row["pool"]]
        pool.sort(key=lambda a: a["rank"], reverse=True)
        for record in pool:
            groups.append(record)
        row["pool"] = [z["early"] for z in pool]
        row["points"] = [pos for pos, w in y["content"] if counts[pos] == 1]
        row["readable"] = []
        if len(row["points"]) >= 2:
            s, r = row["points"][0], row["points"][-1]
            if s < r:
                row["readable"] = [j for j in row["pool"][1:] if key_at(acts[j]) < s]
        row["swap"] = len(row["readable"]) >= 2 and row["pool"][1] in row["readable"]
    # 激进的文本对照将整个池都用于排序，因而本实现要为全部组合都付费。
    groups.sort(key=lambda a: a["priority"], reverse=True)
    lookup = {(g["late"], g["early"]): n for n, g in enumerate(groups)}
    fixed = []
    variable = []
    indices = []
    for row in rows:
        j = row["row"]
        if row["pool"]:
            fixed.append(lookup[j, row["pool"][0]])
        if row["swap"]:
            variable.append([lookup[j, k] for k in row["readable"]])
            indices.append(j)
        elif len(row["pool"]) > 1:
            fixed.append(lookup[j, row["pool"][1]])
    shortlist = Shortlist(fixed, variable, 3)
    active = sorted(indices[k] for k in shortlist.relevant_rows())
    request = dict(
        ids=bundle.ids,
        rows=[
            dict(
                row=j,
                s=rows[j]["points"][0],
                r=rows[j]["points"][-1],
                keys=[[k, key_at(acts[k])] for k in rows[j]["readable"]],
            )
            for j in active
        ],
    )
    return dict(
        actions=acts,
        unresolved=unresolved,
        parts=parts,
        rows=rows,
        groups=groups,
        active=active,
        possible=sorted(shortlist.possible()),
        overflow=max(0, len(acts) - 96),
    ), request


def choose(entry, method, read=None):
    acts = entry["actions"]
    lookup = {(g["late"], g["early"]): n for n, g in enumerate(entry["groups"])}
    finals = []
    second = {}
    for row in entry["rows"]:
        j = row["row"]
        y = acts[j]
        pool = row["pool"]
        if not pool:
            continue
        if method == "entity":
            # 不用产出或角色的独立候选顺序，最后仍交给同一个关系分析器。
            pool = sorted(
                pool,
                key=lambda x: (
                    -len(overlap(acts[x]["terms"], y["terms"])),
                    abs(key_at(acts[x]) - key_at(y)),
                    x,
                ),
            )
        if method == "all":
            finals.extend(lookup[j, k] for k in pool)
            continue
        finals.append(lookup[j, pool[0]])
        if len(pool) == 1:
            continue
        candidate = pool[1]
        if method == "different":
            candidate = next(
                (
                    x
                    for x in pool[1:]
                    if acts[x]["lemma"] != y["lemma"]
                    and not overlap(acts[x]["terms"], y["terms"])
                ),
                candidate,
            )
        if row["swap"] and method in {"white", "sentence", "overlap", "log", "square"}:
            if method != "white" or j in entry["active"]:
                s, r = row["points"][0], row["points"][-1]
                scores = {
                    i: read[j, i]
                    if method == "white"
                    else base_score(method, acts[i], y, s, r, key_at(acts[i]))
                    for i in row["readable"]
                }
                top = max(scores, key=scores.get)
                if scores[top] - scores[candidate] > TOL:
                    candidate = next(
                        i for i in scores if scores[top] - scores[i] <= TOL
                    )
        second[j] = candidate
        finals.append(lookup[j, candidate])
    assert len(finals) == len(set(finals))
    return dict(first3=sorted(finals)[:3], checked=len(finals), second=second)


def add_sides(entry):
    # 只附可明指的输入或从句。共同决定一个接收动作时保留相同编号。
    for g in entry["groups"]:
        r = g["use"]
        side = []
        if r is not None:
            for row in [entry["rows"][g["late"]]]:
                for v in row["pool"]:
                    if v in [g["early"], g["late"]]:
                        continue
                    a, b = entry["actions"][v], entry["actions"][r]
                    if (
                        a["s"] == b["s"]
                        and a["dependency"][1] == b["dependency"][0]
                        and a["dependency"][2] in {"ccomp", "advcl", "xcomp"}
                    ):
                        side.append(v)
                    elif overlap(a["produced"], b["objects"]) and b["kind"] in {
                        "use",
                        "combine",
                    }:
                        side.append(v)
        g["sides"] = side[:2]
        g["extra"] = len(side[2:])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("text", type=Path)
    cli.add_argument("ud", type=Path)
    cli.add_argument("tok", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    assert __debug__
    t = time.perf_counter()
    a.out.mkdir(exist_ok=False)
    result, req = evaluate(json.loads(a.text.read_bytes()), a.ud, a.tok)
    add_sides(result)
    result["methods"] = {
        m: choose(result, m)
        for m in (
            "entity",
            "text",
            "different",
            "log",
            "square",
            "overlap",
            "sentence",
            "all",
        )
    }
    write_json(a.out / "request.json", req)
    write_json(a.out / "result.json", result)
    import psutil

    info = psutil.Process().memory_info()
    wall = time.perf_counter() - t
    write_json(
        a.out / "stats.json",
        dict(
            seconds=wall,
            peak=getattr(info, "peak_wset", info.rss),
            nodes=len(result["actions"]),
            pairs=len(result["groups"]),
            rows=len(result["active"]),
            overflow=result["overflow"],
        ),
    )
    print(
        "OK",
        len(result["actions"]),
        len(result["groups"]),
        len(req["rows"]),
        round(wall, 3),
    )


if __name__ == "__main__":
    main()
