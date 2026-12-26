"""仅从《孟子·万章上》定版的连续正文提出引文及近旁换字，不访问原诗。
python -B -X utf8 propose_wanzhang.py 万章上.html [tokenizer.json]
"""

import re
from hashlib import sha256
from pathlib import Path
import sys
from bs4 import BeautifulSoup

HAN = re.compile("[一-鿿]+")
TITLE = re.compile("《([^《》]+)》(之[一-鿿])?[云曰]：$")
QUOTE = re.compile("『([^『』]*)』")
BODY = "667fc0731023838b4674bde472dc9fa2aa38e2ce9dcc4fb16eae7ecceac1c847"
TOKEN = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"


def text(file):
    e = BeautifulSoup(file.read_text(encoding="utf-8"), "html.parser").select_one(
        ".mw-parser-output"
    )
    for t in e.select("sup,.reference,.mw-editsection,.licenseContainer"):
        t.decompose()
    ps = [q.get_text().strip() for q in e.select("p") if q.get_text().strip()]
    ps = [q for q in ps if q != "上一篇　回目录　下一篇"]
    assert sha256("\n".join(ps).encode()).hexdigest() == BODY
    return ps


def quotes(ps):
    for i, p in enumerate(ps):
        for m in QUOTE.finditer(p):
            a, b = m.span(1)
            name = TITLE.search(p[: m.start()])
            yield (i, a, b, name[0][:-2] if name else "", m[1])


def words(x, k):
    return {
        m.start() + j: m[0][j : j + k]
        for m in HAN.finditer(x)
        for j in range(len(m[0]) - k + 1)
    }


def propose(ps, k=3):
    # 具名内引和后一段内引。先查共同连续汉字，再提议左右邻可能同形或相异。
    qs = list(quotes(ps))
    hits = []
    for i, a, b, title, x in qs:
        if not title:
            continue
        for j, c, d, t, y in qs:
            if j != i + 1:
                continue
            for u, h in words(x, k).items():
                for v, g in words(y, k).items():
                    if h == g:
                        hits.append(
                            (
                                i,
                                a + u,
                                j,
                                c + v,
                                h,
                                x[u + k : u + k + 1],
                                y[v + k : v + k + 1],
                            )
                        )
    return hits


def positions(tk, p, a, b):
    z = tk.encode(p, add_special_tokens=False)
    ix = [i for i, (s, t) in enumerate(z.offsets) if a < t and b > s]
    return min(ix), max(ix) + 1


def tokenizer(path):
    from tokenizers import Tokenizer

    assert sha256(path.read_bytes()).hexdigest() == TOKEN
    return Tokenizer.from_file(str(path))


def run(path, tok=None):
    ps = text(path)
    tk = tokenizer(tok) if tok else None
    qs = list(quotes(ps))
    print("段数、内引数、具名数", len(ps), len(qs), sum(bool(q[3]) for q in qs))
    for i, a, b, t, x in qs:
        if t:
            print("具名", i, a, b, t, x, positions(tk, ps[i], a, b) if tk else "")
    for k in (2, 3, 4):
        print("共用", k, propose(ps, k))
    for i, a, j, b, w, x, y in propose(ps):
        if tk:
            print(
                "右邻",
                i,
                a + len(w),
                x,
                positions(tk, ps[i], a + len(w), a + len(w) + 1),
                j,
                b + len(w),
                y,
                positions(tk, ps[j], b + len(w), b + len(w) + 1),
            )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
