"""从未给出位置的定版 Attention 论文提议范围与合用，另核早期 T2T 的实际操作。开发检查。
python -B -X utf8 check_decoder_scope.py paper.pdf [--src 文件夹] [--tok tokenizer.json]
只把源文件当文本与语法树，不导入、不运行外部实现。
"""

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
from unicodedata import normalize

import fitz


PAPER = "d87d482d5ae7960e2e43d7dd6d21377e60e73e8fce1bf2a01aff7aca8a08c537"
REVISION = "a8463f53b76847f5692d9acf64914d5285b7214d"
SOURCES = {
    "transformer": "d47e9bb26145ce2492fe260a0fd58847dd33c34ce68c66307cf2e4a903b63d80",
    "common_layers": "40d41dbe3ee833794b5f382952475ca3f8ad86d9ff8016b89faacb874cceea83",
    "common_attention": "d79f78225aa0d28b57635c52eaa5415095869d17ce8b02c8157166177984f1c0",
}
JOIN = re.compile(
    r"\b(?:combined? with|together with|in (?:conjunction|combination) with|along with)\b",
    re.I,
)
RESULT = re.compile(
    r"\b(?:ensures?|allows?|prevents?|requires?|implies|imply|yields?|results? in)\b",
    re.I,
)
LIMIT = re.compile(
    r"\b(?:only|less than|more than|excluding|including|at most|up to|at least|strictly)\b",
    re.I,
)
WORD = re.compile(r"[a-z]+", re.I)
CHUNK = re.compile(r"[^.?!]+[.?!]?")
SKIP = set(
    "all each every any with without both which that these those former latter they their this then from more less other same than order have also what when over well very only such into allow allows should before after between using".split()
)


def pages(path):
    assert sha256(path.read_bytes()).hexdigest() == PAPER
    with fitz.open(path) as doc:
        return [" ".join(normalize("NFKC", p.get_text()).split()) for p in doc]


def propose(ps):
    # 先取通用合用、作用和限制，再按相同内容词检回其他含限制或合用的句子。
    records = {}
    index = defaultdict(set)
    for page, t in enumerate(ps, 1):
        for m in CHUNK.finditer(t):
            s = m[0].strip()
            start = m.start() + len(m[0]) - len(m[0].lstrip())
            assert t[start : start + len(s)] == s
            marks = tuple(
                tuple((start + a.start(), a.group()) for a in r.finditer(s))
                for r in (JOIN, RESULT, LIMIT)
            )
            if not any(marks):
                continue
            words = {
                w.lower().removesuffix("s")
                for w in WORD.findall(s)
                if len(w) >= 4 and w.lower() not in SKIP
            }
            rec = (page, start)
            records[rec] = (s, marks, words)
            for w in words:
                index[w].add(rec)
    roots = []
    for key, (s, marks, words) in records.items():
        if not all(marks):
            continue
        shared = defaultdict(set)
        for w in words:
            for other in index[w]:
                if key != other:
                    shared[other].add(w)
        roots.append((key, s, marks, sorted((z, sorted(v)) for z, v in shared.items())))
    return records, roots


def edits(ps):
    """看过原文后，手动指定修改位置。提议器仍从全文开始。"""
    old = ps[2]
    s = old[978 : old.index(".", 978) + 1]
    start = "This masking, combined with fact that the output embeddings are offset by one position, ensures"
    assert s.startswith(start)
    for title, frm, to in (
        (
            "并列",
            start,
            "This masking and a one-position offset of the output embeddings ensure",
        ),
        (
            "分句",
            start,
            "The output embeddings are offset by one position. Together these two changes ensure",
        ),
        ("移位数", "one position", "two positions"),
        ("含当前", "less than i", "up to and including i"),
        ("不保证", "ensures that", "does not ensure that"),
    ):
        copy = ps.copy()
        assert s.count(frm) == 1 and old.count(s) == 1
        copy[2] = old.replace(s, s.replace(frm, to))
        rec, roots = propose(copy)
        print(
            title,
            len(rec),
            [
                (k, [(p, w) for p, w in others if len(w) > 1])
                for k, _, _, others in roots
            ],
        )


def source(folder):
    print("同版定址", REVISION)
    docs = {}
    for name, digest in SOURCES.items():
        raw = (folder / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(raw).hexdigest() == digest
        docs[name] = ast.parse(raw.decode("utf8"))

    def fn(name):
        owner = {
            "model_fn_body": "transformer",
            "transformer_prepare_decoder": "transformer",
            "residual_fn": "transformer",
            "transformer_decoder": "transformer",
            "shift_left_3d": "common_layers",
            "attention_bias_lower_triangle": "common_attention",
            "multihead_attention": "common_attention",
            "dot_product_attention": "common_attention",
        }[name]
        scope = fn("model_fn_body") if name == "residual_fn" else docs[owner]
        matches = [
            n
            for n in ast.walk(scope)
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        assert len(matches) == 1
        return matches[0]

    def calls(function, name):
        return sorted(
            (
                n
                for n in ast.walk(fn(function))
                if isinstance(n, ast.Call)
                and ast.unparse(n.func).split(".")[-1] == name
            ),
            key=lambda x: x.lineno,
        )

    def args(n):
        return [ast.unparse(a) for a in n.args]

    def only(f, k):
        (x,) = calls(f, k)
        return x

    prep = "transformer_prepare_decoder"
    decoder = only("model_fn_body", "transformer_decoder")
    assert args(decoder)[:4] == [
        "decoder_input",
        "encoder_output",
        "residual_fn",
        "decoder_self_attention_bias",
    ]
    assert fn("residual_fn").lineno < decoder.lineno
    assert args(only("model_fn_body", prep)) == ["targets", "hparams"]
    shift = only(prep, "shift_left_3d")
    assert args(shift) == ["targets"] and not shift.keywords
    body = fn("shift_left_3d")
    assert ast.unparse(body.args.defaults[-1]) == "None"
    (branch,) = [n for n in body.body if isinstance(n, ast.If)]
    assert ast.unparse(branch.test) == "pad_value is None"
    expr = branch.body[0].value
    reference = ast.parse("x[:, :-1, :]", mode="eval").body.slice
    assert isinstance(expr, ast.Subscript) and ast.dump(expr.slice) == ast.dump(
        reference
    )
    assert ast.unparse(expr.value.func) == "tf.pad"
    pads = ast.literal_eval(expr.value.args[1])
    assert pads == [[0, 0], [1, 0], [0, 0]]
    assert ast.unparse(expr.value.args[0]) == "x"
    print("偏移", shift.lineno, expr.lineno, pads, ast.unparse(expr))

    mask = only(prep, "attention_bias_lower_triangle")
    band = only("attention_bias_lower_triangle", "matrix_band_part")
    assert args(band)[1:] == ["-1", "0"]
    (bias,) = [
        n
        for n in ast.walk(fn("attention_bias_lower_triangle"))
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "ret"
    ]
    assert ast.literal_eval(bias.value.left) == -1e9
    assert ast.unparse(bias.value.right) == "1.0 - lower_triangle"
    print("掩码", mask.lineno, band.lineno, bias.lineno, ast.unparse(bias))

    first, second, ffn = calls("transformer_decoder", "residual_fn")
    assert args(first)[0] == "x"
    att = first.args[1]
    assert ast.unparse(att.func) == "common_attention.multihead_attention"
    assert args(att)[:3] == ["x", "None", "decoder_self_attention_bias"]
    assert args(second.args[1])[:3] == [
        "x",
        "encoder_output",
        "encoder_decoder_attention_bias",
    ]
    assert args(ffn.args[1])[0] == "x"
    norm = only("residual_fn", "layer_norm")
    assert ast.unparse(norm.args[0]).startswith("x + tf.nn.dropout(y,")
    print("残差", norm.lineno, first.lineno, second.lineno, ffn.lineno)
    (self_branch,) = [
        n
        for n in ast.walk(fn("multihead_attention"))
        if isinstance(n, ast.If) and ast.unparse(n.test) == "memory_antecedent is None"
    ]
    conv = self_branch.body[0].value
    assert ast.unparse(conv.func) == "common_layers.conv1d"
    assert args(conv)[0] == "query_antecedent" and args(conv)[2] == "1"
    split = self_branch.body[1]
    assert [a.id for a in split.targets[0].elts] == ["q", "k", "v"] and args(
        split.value
    )[0] == "combined"
    dot = only("multihead_attention", "dot_product_attention")
    assert args(dot)[:4] == ["q", "k", "v", "bias"]
    score, weighted = calls("dot_product_attention", "matmul")
    assert args(score) == ["q", "k"] and args(weighted) == ["weights", "v"]
    norm_weights = only("dot_product_attention", "softmax")
    assert args(norm_weights) == ["logits"]
    (add,) = [
        n for n in ast.walk(fn("dot_product_attention")) if isinstance(n, ast.AugAssign)
    ]
    assert (
        ast.unparse(add) == "logits += bias"
        and score.lineno < add.lineno < norm_weights.lineno < weighted.lineno
    )
    print(
        "自注意力",
        conv.lineno,
        split.lineno,
        dot.lineno,
        score.lineno,
        add.lineno,
        norm_weights.lineno,
        weighted.lineno,
    )
    return pads[1][0]


def visible(i, shift, diagonal, query, skip):
    """比较合法目标编号。始位零表示前缀填充。只取一层，不把可达认作数值依赖。"""
    values = {j - shift for j in range(1, i + int(diagonal)) if j > shift}
    current = {i - shift} if i > shift else set()
    return values, current if query else set(), current if skip else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paper", type=Path)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--tok", type=Path)
    arg = ap.parse_args()
    ps = pages(arg.paper)
    rec, roots = propose(ps)
    print(
        "全文页数、字符数、含任一种提示的句数、三种齐全",
        len(ps),
        sum(map(len, ps)),
        len(rec),
        len(roots),
    )
    for key, s, matches, others in roots:
        print(key, s, matches)
        for other, words in others:
            print(other, words, rec[other][1])
    edits(ps)
    if arg.tok:
        from tokenizers import Tokenizer

        assert (
            sha256(arg.tok.read_bytes()).hexdigest()
            == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        )
        tk = Tokenizer.from_file(str(arg.tok))
        for pg in (3, 5):
            e = tk.encode(ps[pg - 1], add_special_tokens=False)
            for m in re.finditer(
                r"\b(?:residual connections|combined with|offset by one position|can depend only on|less than i|including that position|masking out)\b",
                ps[pg - 1],
                re.I,
            ):
                ix = [
                    i
                    for i, (a, b) in enumerate(e.offsets)
                    if a < m.end() and b > m.start()
                ]
                print(pg, m.group(), m.span(), ix[0], ix[-1] + 1)
    if arg.src:
        shift = source(arg.src)
        for i in range(1, 6):
            actual = visible(i, shift, True, True, True)
            alt = visible(i, 0, False, True, True)
            assert actual[0] == alt[0] == set(range(1, i))
            assert set.union(*actual) == set(range(1, i))
            assert set.union(*alt) == set(range(1, i + 1))
            print(i, actual, alt)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    main()
