"""从正文和匿名操作分别提交。仅给期刊 PDF。--save 首次写出只读快照。
python -B -X utf8 propose_caret.py paper.pdf --save offers.json
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import propose_matchit as old
import propose_revision_inputs as read

PDF = "0156043124d38c4a91e3b68f0c8fe4ddd08e62b76bbcf65f6ec18f6ed11411d6"
LOCK = "ec5056b6db5c8abec3ec610108426ff89f3c8e3ed9c401a265ab7400ae3cffef"
SELECT = re.compile(
    r"\b(?:selec\w+|optima\w*|best|choos\w+|chosen|screen\w*|subset\w*|filter\w*|lowest|highest|minim\w*|maxim\w*)\b",
    re.I,
)
DO = re.compile(
    r"\b(?:appl\w+|predict\w*|evaluat\w*|compar\w*|test\w*|assess\w*|estimat\w*|transform\w*|calculat\w*|classif\w*|us(?:e[ds]?|ing))\b",
    re.I,
)
SOURCE = re.compile(
    r"\b(?:based on|according to|as (?:an? )?(?:input|criterion)|given|with|from|using|on|against|by)\b",
    re.I,
)
RULE = re.compile(
    r"\b(?:model\w*|fit(?:ted|s)?|methods?|rules?|criterion|criteria|estimates?|predictions?|parameters?|cut[- ]?offs?|results?|weights?|algorithm\w*|indices)\b",
    re.I,
)
DATA = re.compile(
    r"\b(?:data(?: ?sets?)?|samples?|cases?|observations?|test\w*|train\w*|outcomes?|predictors?|variables?|class(?:es)?|values?|subsets?|subjects?|measurements?|features?)\b",
    re.I,
)
BACK = read.BACK
SIDE = re.compile(
    r"\b(?:also|both|plus|additional\w*|together|along with|in addition|as well as|and)\b",
    re.I,
)


def marks(expr, s):
    return [[m.start(), m.end(), m[0]] for m in expr.finditer(s)]


def group(candidates, key):
    out = []
    for x in sorted(candidates, key=lambda t: (-t["score"], t["pos"])):
        if x[key] not in [r[key] for r in out]:
            out.append(x)
        if len(out) == 3:
            break
    for x in sorted(candidates, key=lambda t: (-t["score"], t["pos"])):
        if len(out) == 3:
            break
        if x not in out:
            out.append(x)
    return [x["pos"] for x in out]


def propose_text(parts):
    offers = []
    for i, (p, s) in enumerate(parts):
        sel, act, rel, r, d, back, side = (
            marks(expr, s) for expr in [SELECT, DO, SOURCE, RULE, DATA, BACK, SIDE]
        )
        if not ((sel or act) and (rel or back) and (r or d)):
            continue

        def nearby(regex):
            for k in [i - 1, i + 1, i - 2, i + 2]:
                if 0 <= k < len(parts):
                    match = marks(regex, parts[k][1])
                    if match:
                        return [k, match[0]]
            return None

        score = (
            4 * int(bool(sel))
            + 3 * int(bool(act))
            + 3 * int(bool(r and d))
            + 2 * int(bool(back))
            + int(bool(rel))
            + int("□" in s)
        )
        offers.append(
            dict(
                pos=i,
                page=p,
                score=score,
                kind="选择" if sel else "处理",
                events=sel + act,
                rule=r or None,
                data=d or None,
                rel=rel,
                side_signal=side or None,
                extra=None,
                rule_neighbor=nearby(RULE),
                data_neighbor=nearby(DATA),
            )
        )
    return dict(parts=parts, offers=offers, selected=group(offers, "page"))


# 预置通用 R 名称类别。判断由函数而非实参，未覆盖应如实保留。
def tag(op):
    name = op.lower().split(".")[0]
    for role, expr in [
        (
            "score",
            r"^(?:confusion|roc|auc|postresample|accuracy|performance|eval|assess|metric|table|cor$|resid)",
        ),
        (
            "apply",
            r"^(?:predict|forecast|fitted|transform|classify|project|bake|scale)",
        ),
        (
            "select",
            r"^(?:subset|which|select|sample|extract|filter|find|order|rank|sort|best|coef|varimp|importance|optim)",
        ),
        (
            "fit",
            r"^(?:train|fit|model|lm$|glm|lda$|qda$|svm$|rpart|nnet|randomforest|gbm|preprocess|prcomp|pca|pls|tune|knn|tree|gam$|rf$|multinom|kmeans)",
        ),
        (
            "data",
            r"^(?:read|load|data|matrix|cbind|rbind|as$|create|split|factor|sample|rep$|c$)",
        ),
    ]:
        if re.search(expr, name):
            return role
    return "other"


def propose_ops(rows):
    bags = [set(read.WORDS.findall(x["prior"].lower())) - read.STOP for x in rows]
    df = Counter(w for a in bags for w in a)
    kinds = [tag(x["op"]) for x in rows]
    offers = []
    for i, x in enumerate(rows):
        typ = kinds[i]
        if typ not in {"apply", "score", "select"}:
            continue
        prev = [j for j in range(i) if rows[j]["write"]]

        def sim(j):
            return round(
                sum(
                    math.log((len(rows) + 1) / df[w]) for w in sorted(bags[j] & bags[i])
                ),
                6,
            )

        near = prev[::-1][:2]
        lex = sorted(prev, key=lambda j: (-sim(j), -j))[:2]
        ruletypes = {
            "apply": ["fit", "select"],
            "score": ["apply", "fit"],
            "select": ["score", "fit", "apply"],
        }[typ]
        datatypes = {
            "apply": ["data", "select", "apply"],
            "score": ["data", "select"],
            "select": ["data", "fit"],
        }[typ]

        def choose(types, exclude=()):
            a = [j for j in prev if kinds[j] in types and j not in exclude]
            return sorted(a, key=lambda j: (types.index(kinds[j]), -sim(j), -j))

        rr = choose(ruletypes)
        rule = rr[0] if rr else None
        dd = choose(datatypes, [rule])
        data = dd[0] if dd else None
        side = [
            j
            for j in prev[::-1]
            if j not in (rule, data) and kinds[j] in ("data", "select", "score")
        ]
        extra = side[0] if side and SIDE.search(x["prior"]) else None
        pair = [rule, data]
        test = {
            "apply": "固定数据，只换该项拟合，查调用实际传入的对象或其字段",
            "score": "固定参照，只换预测，查比较的另一端是否跟着变",
            "select": "固定候选，只换选择依据，查实际选取的对象或索引",
        }[typ]
        rival = next((j for j in rr[1:] if j != data), None)
        score = (
            4 * sum(j is not None for j in pair)
            + 2 * int(rival is not None)
            + int(bool(SELECT.search(x["prior"])))
            + int(bool(BACK.search(x["prior"])))
            + int(bool(DO.search(x["prior"])))
            + int(near != pair)
            + int(lex != pair)
        )
        offers.append(
            dict(
                pos=i,
                page=x["page"],
                op=x["op"],
                kind=typ,
                score=score,
                pair=pair,
                extra=extra,
                rival=rival,
                near=near,
                lex=lex,
                reverse=pair[::-1],
                test=test,
            )
        )
    return dict(rows=rows, kinds=kinds, offers=offers, selected=group(offers, "kind"))


def make(pdf):
    assert __debug__
    assert sha256(Path(old.__file__).read_bytes()).hexdigest() == LOCK
    assert sha256(Path(read.__file__).read_bytes()).hexdigest() == old.LOCK
    assert sha256(pdf.read_bytes()).hexdigest() == PDF
    op, book = old.PDF, read.PAPER
    try:
        old.PDF = read.PAPER = PDF
        a = propose_text(read.view(pdf))
        b = propose_ops(old.view(pdf))
        assert len(b["rows"]) == 50
        return dict(prose=a, ops=b)
    finally:
        old.PDF, read.PAPER = op, book


def encode(d):
    return (
        json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("需要启用断言")
    d = make(args.pdf)
    buf = encode(d)
    if args.save:
        with args.save.open("xb") as f:
            f.write(buf)
    print(
        "程序",
        sha256(Path(__file__).read_bytes()).hexdigest(),
        "快照",
        sha256(buf).hexdigest(),
        len(buf),
    )
    for name in ["prose", "ops"]:
        r = d[name]
        print(
            name,
            len(r.get("rows", r.get("parts"))),
            len(r["offers"]),
            len(r["selected"]),
        )
        if args.show:
            for i in r["selected"]:
                print(next(x for x in r["offers"] if x["pos"] == i))
                print(r.get("rows", r.get("parts"))[i])
