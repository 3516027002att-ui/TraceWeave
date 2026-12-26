"""从同一篇公开的 HTML 方法短文分离连续正文和核验用记录，不执行文章中的代码。
python -B prepare_pair_article.py article.html tokenizer.json empty_directory
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

TOK = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"


def label(raw):
    return sha256(raw).hexdigest()


def write_json(path, data):
    with path.open("xb") as f:
        f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


def read_blocks(raw):
    """保留标题和行文。代码块、表和图分开。行内只留标识符，排除调用表达式。"""
    from bs4 import BeautifulSoup, Comment

    soup = BeautifulSoup(raw.decode("utf-8-sig"), "html.parser")
    root = soup.find("main") or soup.body
    if root is None:
        raise ValueError("no article body")
    for node in root.select(
        "script, style, nav, header.navbar, footer, #TOC, .toc, .navbar, .footnotes, .author, .date, .affiliation, .abstract, .sourceLine .line-number"
    ):
        node.decompose()
    for comment in root.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    rows = []
    for n in root.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table", "figure"]
    ):
        if n.find_parent(["pre", "table", "figure"]) or (
            n.name == "li" and n.find(["p", "li"])
        ):
            continue
        if n.name in {"pre", "table", "figure"}:
            rows.append(
                (
                    "record",
                    n.get_text("\n" if n.name == "table" else "", strip=False).strip(),
                )
            )
            continue
        if n.name == "p" and n.find("img") and not n.get_text(strip=True):
            rows.append(("image", None))
            continue
        for node in n.find_all("code"):
            val = node.get_text(strip=True)
            if re.fullmatch(r"[\w.-]+(?:\(\))?", val):
                node.replace_with(val.removesuffix("()"))
            else:
                rows.append(("inline", val))
                node.replace_with(" […] ")
        t = " ".join(n.get_text().split())
        if t:
            rows.append(("heading" if n.name.startswith("h") else "p", t))
    return rows


def prefix(rows, tok):
    parts = []
    indices = []
    heads = []
    ids = []
    offsets = []
    for ix, (kind, value) in enumerate(rows):
        if kind not in {"heading", "p"}:
            continue
        enc = tok.encode("\n".join(parts + [value]), add_special_tokens=False)
        if len(enc.ids) > 1536:
            break
        if kind == "heading":
            heads.append(len(parts))
        parts.append(value)
        indices.append(ix)
        ids, offsets = enc.ids, enc.offsets
        if len(parts) == 32:
            break
    if not parts:
        raise ValueError("empty input")
    return parts, indices, heads, ids, offsets


def prepare(article, tokenizer, out):
    from tokenizers import Tokenizer

    assert label(tokenizer.read_bytes()) == TOK
    raw = article.read_bytes()
    rows = read_blocks(raw)
    parts, idx, heads, ids, offsets = prefix(rows, Tokenizer.from_file(str(tokenizer)))
    # 允许紧随最后一段的记录，截止下一自然段之前。
    end = next(
        (i for i in range(idx[-1] + 1, len(rows)) if rows[i][0] in {"p", "heading"}),
        len(rows),
    )
    ps = [0]
    for p in parts[:-1]:
        ps.append(ps[-1] + len(p) + 1)
    out.mkdir(parents=True, exist_ok=True)
    if list(out.iterdir()):
        raise ValueError("refuse to overwrite")
    blind = out / "blind"
    blind.mkdir()
    doc = dict(text=parts, headings=heads)
    write_json(blind / "text.json", doc)
    write_json(
        out / "tokens.json", dict(starts=ps, model=TOK, ids=ids, offsets=offsets)
    )
    write_json(out / "verify.json", dict(indices=idx, rows=rows[:end]))
    info = dict(
        article=label(raw),
        text=label((blind / "text.json").read_bytes()),
        tokens=label((out / "tokens.json").read_bytes()),
        records=label((out / "verify.json").read_bytes()),
        paragraphs=len(parts),
        chars=len("\n".join(parts)),
        pieces=len(ids),
    )
    write_json(out / "input.json", info)
    print(info)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ["article", "tokenizer", "out"]:
        ap.add_argument(arg, type=Path)
    prepare(**vars(ap.parse_args()))
