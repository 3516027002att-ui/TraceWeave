"""原文无指定页的候选，已有的六句语法读数，十三处以上回查和共现规则的反例。
python -B -X utf8 check_fine_roles.py fine.pdf [六句.conllu] [tokenizer.json]
不传解析时只查原文，可以传 - 跳过。可选用同一 UDPipe 模型文件代替缓存。
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from sys import argv

import fitz

from check_bmj_mentions import child, verified
from check_fine import records
from check_hu import checked
from trace_address import read

CUT = re.compile(r"[^.?!]+[.?!]|[^.?!]+$")
UNIT = re.compile(r"\b\d+(?:\s+(?:or|to|and)\s+\d+)*\s+([A-Za-z]+)\b")
CACHE = "4e2db84117241f8638f8c4f0dc576a816ac4c8224d0a55d2dc51986cc478bcbd"
MODEL = "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"


def scan(pages, radius=1):
    size, result = 0, []
    for p, page in enumerate(pages, 1):
        chunks = list(CUT.finditer(page))
        size += len(chunks)
        sets = [{m[1] for m in UNIT.finditer(c[0])} for c in chunks]
        for j, a in enumerate(chunks):
            for k in range(j+1, min(len(chunks), j+1+radius)):
                if common := sets[j] & sets[k]:
                    b = chunks[k]
                    text = re.sub(r"(?<=[a-z])- (?=[a-z])", "", page[a.start():b.end()].strip())
                    result.append((p, j, k, sorted(common), text))
    return size, result


def parse(path, pairs):
    if path.suffix == ".udpipe":
        # 仅供执行者缺少静态缓存且希望重建时使用。
        from ufal.udpipe import Model, Pipeline, ProcessingError
        verified(path, MODEL)
        model = Model.load(str(path))
        pipe = Pipeline(model, "tokenize", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
        blocks = []
        for _, _, _, _, text in pairs:
            err = ProcessingError()
            blocks.append(pipe.process(text, err))
            if err.occurred():
                raise RuntimeError(err.message)
        raw = "".join(blocks).encode()
    else:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != CACHE:
        raise ValueError("句法缓存版本不同。请核对库版本、输入文本、句末换行。")
    sents = []
    for b in raw.decode("utf8").strip().split("\n\n"):
        display, = [r[9:] for r in b.splitlines() if r.startswith("# text = ")]
        rows = [r.split("\t") for r in b.splitlines() if r and r[0].isdigit()]
        assert [int(r[0]) for r in rows] == list(range(1, len(rows)+1))
        sents.append((display, rows))
    assert len(sents) == 2*len(pairs)
    for i, (_, _, _, _, text) in enumerate(pairs):
        original = sents[2*i][0] + " " + sents[2*i+1][0]
        assert original == text
    return [rows for _, rows in sents]


def frames(sents):
    for j, sent in enumerate(sents):
        for r in sent:
            if r[3] != "ADJ" or r[7] != "ccomp":
                continue
            kids = child(sent, r[0])
            if {"nsubj", "cop", "advcl"} <= {s[7] for s in kids}:
                parent = sent[int(r[6])-1]
                by_role = [(s[7], s[1]) for s in kids]
                yield (j, r[1], parent[1], parent[7], by_role)


def notes(path):
    """仅由版面提议。返回页内对应、上标前一项和页下注文字，不预给题号和单位。"""
    pairs = []
    with fitz.open(path) as pdf:
        for n, page in enumerate(pdf, 1):
            spans = [s for block in page.get_text("dict", flags=0)["blocks"]
                     for line in block.get("lines", []) for s in line["spans"] if s["text"].strip()]
            marks = [(i, s) for i, s in enumerate(spans)
                     if s["text"].strip().isdigit() and s["flags"] & 1]
            if not marks:
                continue
            limit = min(s["size"] for _, s in marks)
            foot = [(i, s) for i, s in enumerate(spans)
                    if not s["flags"] & 1 and s["text"].strip().isdigit()
                    and s["size"] < limit and s["origin"][1] > page.rect.height / 2]
            for rank, (i, mark) in enumerate(marks):
                label = mark["text"].strip()
                group = [j for j, (_, t) in enumerate(foot) if label == t["text"].strip()]
                if len(group) != 1:
                    raise ValueError("脚注无法唯一匹配")
                j, = group
                begin = foot[j][0]+1
                end = foot[j+1][0] if j+1 < len(foot) else len(spans)
                body = " ".join(" ".join(s["text"] for s in spans[begin:end]).split())
                pairs.append((n, label, rank, j, spans[i-1]["text"].strip(), body))
    return pairs


def check_layout(path):
    pairs = notes(path)
    assert [int(row[1]) for row in pairs] == list(range(1, 14))
    assert all(r[2] == r[3] for r in pairs)
    repeated = [r for r in pairs if r[4].strip(".,") in {m[1] for m in UNIT.finditer(r[5])}]
    print("版面回指与同单位", len(pairs), [(n, k, t) for n, k, _, _, t, _ in repeated])
    row, = [r for r in repeated if "weeks" in r[4]]
    assert row[0:2] == (4, "6")
    assert "21 weeks" in row[-1] and "break of 1 week" in row[-1] and "week 14" in row[-1]
    assert "week 11" in row[-1] and "5/4" in row[-1]
    ns = [int(t) for t in re.findall(r"\b(\d+) weeks?\b", row[-1])]
    assert ns[:2] == [21, 1]
    _, weekly = records(path)
    assert {len(x) for x in weekly} == {ns[0]-ns[1]}


def mutations(text):
    # 仅检验文字检索。改文一律不沿用旧解析。
    a, b = CUT.findall(text)
    out = {
        "原句": text, "倒序": b.strip() + " " + a,
        "改否定": text.replace("not sufficient", "fully sufficient"),
        "改归属": "Critics wrote that " + text[0].lower() + text[1:],
        "去转折": text.replace("But considering", "Considering"),
        "写成英文数词": text.replace("4 weeks", "four weeks"),
        "合句": text.replace(". But considering", ", but considering"),
        "异段": a + " Additional details are in the appendix." + b,
    }
    # 不预设引文、否定或次序语义。只看共同英文单位是否仍命中。
    return {key: len(scan([value])[1]) for key, value in out.items()}


def local(page, offset, phrase, ids):
    pos = page.index(phrase, offset)
    end = pos + len(phrase)
    token = [i for i, (a, b) in enumerate(ids) if pos < b and a < end] if ids else []
    span = (token[0], token[-1]+1) if token else None
    print(phrase, (pos, end), span)
    return span


def locate(pages, token_file):
    tok = None
    if token_file:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(checked(token_file, 2)))
    for n, tag, names in [
        (3, "At the end of an adjustment", ["2–3 weeks", "following 4 weeks", "initial 4 weeks"]),
        (4, "The overall period", ["20 weeks.6", "first 4 weeks", "21 weeks", "1 week because"]),
        (14, "Now the first social", ["would predict", "may", "4 weeks", "not sufficient",
            "bring", "But considering", "2 or 3 weeks", "enough", "double", "after the introduction",
            "should", "esti- mate", "learning rate", "too fast", "justify", "in- ertia",
            "Perhaps", "This norm", "second clause", "first norm", "explain the behavior",
            "independent verification"])
    ]:
        text = pages[n-1]
        start = text.index(tag)
        ids = tok.encode(text, add_special_tokens=False).offsets if tok else []
        print("页", n)
        refs = [local(text, start, x, ids) for x in names]
        if n == 14 and tok:
            assert refs[:9] == [(337, 339), (346, 347), (353, 355), (356, 358),
                                (359, 360), (368, 370), (372, 377), (379, 380), (381, 382)]
            assert refs[10:17] == [(394, 395), (395, 398), (400, 402), (406, 408),
                                   (409, 410), (412, 416), (417, 418)]


def run(path, dep=None, token_file=None):
    pages = read(path)
    check_layout(path)
    count, pairs = scan(pages)
    assert len(pages) == 18 and count == 526
    assert [(p, i, j) for p, i, j, _, _ in pairs] == [(3, 5, 6), (4, 26, 27), (14, 16, 17)]
    assert all(unit == ["weeks"] for _, _, _, unit, _ in pairs)
    for radius in [1, 2, 3]:
        hits = scan(pages, radius)[1]
        print("距离上限", radius, len(hits), Counter(u for h in hits for u in h[3]))
    if dep and str(dep) != "-":
        sents = parse(dep, pairs)
        print("已有语法词数", list(map(len, sents)))
        assert sum(map(len, sents)) == 125
        fs = list(frames(sents))
        print("形容词补语候选", fs)
        assert [r[:4] for r in fs] == [
            (4, "sufficient", "think", "root"),
            (5, "enough", "considering", "root"),
            (5, "fast", "estimate", "parataxis")]
    m = mutations(pairs[-1][-1])
    print("局部短段", m)
    assert list(m.values()) == [1, 1, 1, 1, 1, 0, 0, 0]
    locate(pages, token_file)


if __name__ == "__main__":
    if not __debug__ or not 2 <= len(argv) <= 4:
        raise SystemExit("请保留断言，传入论文和可选的解析及分词器")
    run(*map(Path, argv[1:]))
