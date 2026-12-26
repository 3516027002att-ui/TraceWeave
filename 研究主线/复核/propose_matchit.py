"""MatchIt 的两个提议轨道。只交匿名操作与普通正文。无需示例文件和模型。
python -B -X utf8 propose_matchit.py 文件.pdf tokenizer.json [--save 结果.json]
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import math
import re
from unicodedata import normalize
import fitz
import propose_revision_inputs as reader

PDF = "403aedd7a374813eafae531ba0e139f521b6d385b06ee0f9ba0b5f904e70128e"
IDENT = r"[A-Za-z.][a-zA-Z0-9._]*"
COMMAND = re.compile(r"^\s*R\s*>\s*")
OP = re.compile(rf"(?:(?:{IDENT})\s*(<-|=)\s*)?({IDENT})\s*\(")
LOCK = "bd7522657c715fd4c9cc30454608da8819e0af6beef10f472df4ae1183956431"


def view(path):
    """输入行只保留是否赋值和最外层函数名。附件未打开。"""
    assert sha256(path.read_bytes()).hexdigest() == PDF
    out = []
    body = []
    with fitz.open(path) as doc:
        for page in doc:
            blocks = page.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )["blocks"]
            for block in blocks:
                for line in block.get("lines", []):
                    ss = line["spans"]
                    raw = normalize("NFKC", "".join(s["text"] for s in ss))
                    m = COMMAND.match(raw)
                    if m and "TT" in ss[0]["font"]:
                        u = OP.match(raw, m.end())
                        out.append(
                            dict(
                                pos=len(out),
                                page=page.number + 1,
                                op=u[2] if u else "?",
                                write=bool(u and u[1]),
                                prior=" ".join(body),
                            )
                        )
                        body = []
                    elif any(
                        s["font"] in {"CMR10", "CMTI10", "CMBX10", "CMB10"}
                        and s["size"] > 10.5
                        and reader.WORDS.search(s["text"])
                        for s in ss
                    ):
                        body.append(
                            " ".join(
                                normalize(
                                    "NFKC",
                                    re.sub(
                                        r"(□\s*)+",
                                        "□ ",
                                        "".join(
                                            " □ " if "TT" in s["font"] else s["text"]
                                            for s in ss
                                        ),
                                    ),
                                ).split()
                            )
                        )
    return out


def windows(rows):
    """后操作只按最外层函数分组。中间出现同名操作即截断。仅试连续两次和三次。"""
    positions = defaultdict(list)
    for x in rows:
        if x["op"] != "?":
            positions[x["op"]].append(x["pos"])
    df = Counter()
    bags = []
    for x in rows:
        a = set(reader.WORDS.findall(x["prior"].lower())) - reader.STOP
        bags.append(a)
        df.update(a)

    def similarity(i, j):
        return round(
            sum(math.log((len(rows) + 1) / df[w]) for w in sorted(bags[i] & bags[j])), 6
        )

    for later, loc in sorted(positions.items()):
        for k in [2, 3]:
            for start in range(len(loc) - k + 1):
                use = loc[start : start + k]
                if use[-1] - use[0] > 4:
                    continue
                # 同一块内每项是否赋值应相同，避免把不同类型的调用硬并。
                if len({rows[t]["write"] for t in use}) != 1:
                    continue
                for earlier, src in sorted(positions.items()):
                    if earlier == later:
                        continue
                    pre = [
                        t
                        for t in src
                        if (use[0] - 12 <= t < use[0]) and rows[t]["write"]
                    ]
                    if len(pre) < k or any(use[0] < t < use[-1] for t in src):
                        continue
                    prev = pre[-k:]
                    lex = [max(prev, key=lambda j: (similarity(t, j), j)) for t in use]
                    lexmax = [similarity(t, j) for t, j in zip(use, lex, strict=True)]
                    yield dict(
                        use=use,
                        src=prev,
                        types=[earlier, later],
                        lex=lex,
                        lexmax=lexmax,
                        recent=[prev[-1]] * k,
                        order=prev,
                        reverse=prev[::-1],
                        gap=use[0] - prev[-1],
                        width=use[-1] - prev[0],
                    )


def propose(pdf, tk):
    assert sha256(Path(reader.__file__).read_bytes()).hexdigest() == LOCK
    # 只换已校验的 PDF 摘要，不改旧程序文件与检索规则。
    old = reader.PAPER
    try:
        reader.PAPER = PDF
        try:
            prose = reader.make(pdf, tk)
        except ValueError as ex:
            if "没有满足条件的局部" not in str(ex):
                raise
            parts = reader.view(pdf)
            prose = dict(parts=parts, offers=reader.candidates(parts), pivot=None)
    finally:
        reader.PAPER = old
    rows = view(pdf)
    offers = sorted(
        windows(rows),
        key=lambda t: (-len(t["use"]), t["gap"], t["width"], t["use"], t["src"]),
    )
    selected = []
    used = set()
    for x in offers:
        if used.intersection(x["use"]):
            continue
        used.update(x["use"])
        selected.append(x)
        if len(selected) == 3:
            break
    return dict(prose=prose, rows=rows, offers=offers, selected=selected)


def review(r):
    pp = r["prose"]
    i = pp["pivot"]
    print("正文段数、候选和冲突", len(pp["parts"]), len(pp["offers"]), i)
    if i is not None:
        q = next(t for t in pp["offers"] if t["index"] == i)
        print("词面顺序", [k[0] for k in q["rank"]], len(pp["ids"]))
        for j in range(i - 6, i + 1):
            print(j, *pp["parts"][j])
    print(
        "匿名操作、未解析、候选和提交",
        len(r["rows"]),
        sum(x["op"] == "?" for x in r["rows"]),
        len(r["offers"]),
        len(r["selected"]),
    )
    used = set()
    for x in r["selected"]:
        print("封存配对", x)
        used.update(x["src"] + x["use"])
    for i in sorted(used):
        rr = r["rows"][i]
        print(i, rr["page"], rr["op"], rr["prior"][-360:])


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("token", type=Path)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("保留断言")
    r = propose(args.pdf, args.token)
    content = reader.dump(r)
    if args.save:
        with args.save.open("xb") as f:
            f.write(content)
    print(
        "程序及提议摘要",
        sha256(Path(__file__).read_bytes()).hexdigest(),
        sha256(content).hexdigest(),
    )
    review(r)
