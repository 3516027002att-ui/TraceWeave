"""从 JSS 59(5) 的正文提出复用候选。只给 PDF 与分词器，不给附件或执行结果。
python -B -X utf8 propose_revision_inputs.py paper.pdf tokenizer.json [--save 结果.json] [--head]
显式开启 --head 时，只读一个局部的第 0 层第 0 头。未训练，不执行论文代码。
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize
import json
import math
import re

import fitz
from tokenizers import Tokenizer

PAPER = "73855032ec6fbb3ecab1375e906acc1b889578ed5ccad4db60b01f7ab7bddaac"
TOKEN = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
# 只设英文回指、取用动词与可能的产物类型。特意不列论文主题和包名。
BACK = re.compile(
    r"\b(?:the (?:same|above|previous|original|preceding|resulting|two|fitted)|previously|above|earlier|both|these|those|obtained|returned|output|resulting|objects?|as (?:before|in|an? input)|again)\b",
    re.I,
)
ACT = re.compile(
    r"\b(?:us(?:e[ds]?|ing)|pass(?:es|ed|ing)?|tak(?:e[ns]?|ing)|supply|supplied|feed|fed|specif(?:y|ies|ied|ying)|call(?:ed|s|ing)?|appl(?:y|ied|ies|ying)|provid(?:e[sd]?|ing)|plug|enter|input[s]?|re[- ]?(?:fit|estimate|run)\w*)\b",
    re.I,
)
ITEM = re.compile(
    r"\b(?:estimat\w*|result[s]?|model[s]?|predic\w+|data(?: ?sets?)?|variable[s]?|output[s]?|analysis|function[s]?|fit(?:ted)?|simulation[s]?|objects?|argument[s]?|value[s]?)\b",
    re.I,
)
WORDS = re.compile("[a-zA-Z]{3,}")
STOP = set(
    "that with this for are and from the these those have such may when will can has not then also there any using used use was which how one each all some our shown they other more their what must into about two its should following".split()
)


def view(pdf):
    def prose(s):
        return s["font"] in {"CMR10", "CMTI10", "CMBX10", "CMB10"} and s["size"] > 10.5

    assert sha256(pdf.read_bytes()).hexdigest() == PAPER
    parts = []
    with fitz.open(pdf) as doc:
        for p in doc:
            for b in p.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )["blocks"]:
                lines = []
                for line in b.get("lines", []):
                    ss = line["spans"]
                    # 有普通正文单词才收这一行。代码字体连续段合为同一个占位符。
                    if not any(prose(s) and WORDS.search(s["text"]) for s in ss):
                        continue
                    text = "".join(
                        " □ " if "TT" in s["font"] or s["flags"] & 8 else s["text"]
                        for s in ss
                    )
                    lines.append(text)
                if lines:
                    text = normalize("NFKC", " ".join(lines))
                    text = re.sub(r"([a-z])- +([a-z])", r"\1\2", text)
                    text = " ".join(re.sub(r"(?:□\s*)+", "□ ", text).split())
                    for s in re.split(r"(?<=[.?!]) +(?=[A-Z□])", text):
                        if len(WORDS.findall(s)) >= 4:
                            parts.append([p.number + 1, s])
    return parts


def candidates(parts):
    # 前 6 个可见句段。相同线索多次出现只记一次，每类 1 分。
    bags = [set(WORDS.findall(s.lower())) - STOP for p, s in parts]
    df = Counter(w for b in bags for w in b)
    picks = []
    for i, (_, s) in enumerate(parts):
        hits = [bool(p.search(s)) for p in (BACK, ACT, ITEM)]
        if not all(hits) or i < 6:
            continue
        features = []
        for j in range(i - 6, i):
            overlap = sorted(bags[j] & bags[i])
            score = sum(math.log((len(bags) + 1) / df[w]) for w in overlap)
            features.append([j, round(score, 6), overlap])
        features.sort(key=lambda t: (-t[1], -t[0]))
        picks.append(
            dict(
                index=i,
                markers=[p.search(s)[0] for p in (BACK, ACT, ITEM)],
                rank=features,
            )
        )

    # 当且仅当能给一处紧邻、一处异于紧邻的词面预测时选它。偏好明说接收来源的句子。
    def priority(q):
        s = parts[q["index"]][1]
        return (
            int(
                bool(
                    re.search(
                        r"\b(?:objects?|outputs?|inputs?|returned|previously|obtained|fitted)\b",
                        s,
                        re.I,
                    )
                )
            ),
            int("□" in s),
            int(q["rank"][0][0] != q["index"] - 1),
            q["rank"][0][1],
            -q["index"],
        )

    picks.sort(key=priority, reverse=True)
    return picks


def make(pdf, token):
    assert sha256(token.read_bytes()).hexdigest() == TOKEN
    tk = Tokenizer.from_file(str(token))
    parts = view(pdf)
    c = candidates(parts)
    # 便于移植，只选 7 段合计不超过 448 个 token 的首个冲突。
    for q in c:
        i = q["index"]
        if q["rank"][0][0] == i - 1 or not q["rank"][0][1]:
            continue
        strings = [s for p, s in parts[i - 6 : i + 1]]
        t = "\n".join(strings)
        batch = tk.encode(t, add_special_tokens=False)
        if len(batch.ids) <= 448:
            break
    else:
        raise ValueError("没有满足条件的局部")
    spans = []
    for j, s in enumerate(strings):
        a = sum(len(v) + 1 for v in strings[:j])
        k = [r for r, (x, y) in enumerate(batch.offsets) if x < a + len(s) and a < y]
        spans.append([min(k), max(k) + 1])
    assert all(pair[1] <= other[0] for pair, other in zip(spans, spans[1:]))
    report = dict(parts=parts, offers=c, pivot=i, spans=spans, ids=batch.ids)
    return report


def read_strength(report):
    """一份原文，只用滞后至少四步的写入。把给定一组写操作的项拿去解释后文输出。
    固定门、键和查询，只去掉该组的 beta*k*v，保留对旧记忆的更新。按目标位置累加平方范数。
    """
    from check_xiao_head import first_head_slice, MODEL, prepare, windows, direct, np

    ids = np.array(report["ids"])
    spans = report["spans"]
    lo, hi = spans[-1]
    w, size, digest = first_head_slice(MODEL, ids)
    step = prepare(w)
    seq = [step(t) for t in windows(ids)]
    out = direct(ids, w)
    # 每一步倒推读数，只对尾句涉及的标量系数做乘加。矩阵按输出时刻存放。
    scores = []
    tag = np.full(hi, -1)
    for k, (a, b) in enumerate(spans[:-1]):
        tag[a : min(b, lo - 3)] = k
    if any(k not in tag for k in range(6)):
        raise ValueError("某来源没有与读点相隔四步的写入")
    contributions = np.zeros((7, hi - lo, 128))
    for t in range(lo, hi):
        u = seq[t][2].copy()
        for j in range(t, -1, -1):
            alpha, beta, _, k, v = seq[j]
            gain = beta * (u @ k)
            contributions[tag[j], t - lo] += gain * v
            u = alpha * (u - gain * k)
    sums = contributions.sum(axis=0)
    error = float(abs(sums - out[lo:hi]).max())
    assert error < 1e-13
    for k in range(6):
        energy = float(np.sum(contributions[k] ** 2))
        scores.append((report["pivot"] - 6 + k, energy, energy / int((tag == k).sum())))
    print("七段写入加总与独立实现最大差", error, "每段编号、总能量与每枚能量", scores)
    print("按每枚能量排序", [i for i, v, n in sorted(scores, key=lambda t: -t[2])])
    print("按总能量排序", [i for i, v, n in sorted(scores, key=lambda t: -t[1])])


def dump(result):
    return (
        json.dumps(result, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
    ).encode()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需保留断言")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("token", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--head", action="store_true")
    args = parser.parse_args()
    res = make(args.pdf, args.token)
    content = dump(res)
    if args.save:
        with args.save.open("xb") as f:
            f.write(content)
    print(
        "视图句段、候选数、首个冲突及原生词数",
        len(res["parts"]),
        len(res["offers"]),
        res["pivot"],
        len(res["ids"]),
    )
    print(
        "程序与结果摘要",
        sha256(Path(__file__).read_bytes()).hexdigest(),
        sha256(content).hexdigest(),
    )
    i = res["pivot"]
    print(next(q for q in res["offers"] if q["index"] == i))
    for j in range(i - 6, i + 1):
        print(j, res["spans"][j - i + 6], *res["parts"][j])
    if args.head:
        read_strength(res)
