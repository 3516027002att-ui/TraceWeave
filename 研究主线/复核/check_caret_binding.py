"""静态核第 5、7、10 页的共用与局部赋值，不执行期刊 R 代码。
python -B -X utf8 check_caret_binding.py paper.pdf 1824 1823 [--repeat sites.json] [--tok tokenizer.json]
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

from check_caret_alignment import PKG, TOKEN, pages
from check_caret_sources import trace, verify, prompts


LOOKUP = {
    "example.R": ("xTrans", "bootControl", "set.seed(2)", "train( "),
    "trainControl.R": ("index", '"boot"'),
    "train.default.R": (
        "trControl$index",
        "createResample",
        "sample(",
        "control = trControl",
    ),
    "createResample.R": ("sample(", "replace = TRUE"),
    "misc.R": (
        "modelLookup <-",
        "byResampleBasic <-",
        "byResampleSeq <-",
        "lapply(ind, ",
    ),
    "preProcess.R": ("object$mean", "object$std", "centerValue", "scaleValue"),
}


def read_programs(ex, pkg):
    verify(pkg, PKG)
    result = {"example.R": ex.read_bytes().decode("latin1")}
    with tarfile.open(pkg, "r:gz") as z:
        for f in LOOKUP:
            if f not in result:
                result[f] = z.extractfile("caret/R/" + f).read().decode("latin1")
    return {f: x.splitlines() for f, x in result.items()}


def search(lines, pattern):
    return [
        i for i, x in enumerate(lines, 1) if re.search(pattern, re.sub("#.*", "", x))
    ]


def check(library, repeat):
    raw = {
        k: {v: search(library[k], re.escape(v)) for v in needles}
        for k, needles in LOOKUP.items()
    }
    if repeat is not None:
        other = json.loads(repeat.read_bytes())
        assert raw == other
        print("复算的字面索引相同", sha256(repeat.read_bytes()).hexdigest())
    print(
        "字面检索的词条、行命中数",
        sum(map(len, raw.values())),
        sum(len(v) for f in raw.values() for v in f.values()),
    )
    assert raw["example.R"]["train( "] == []
    assert raw["train.default.R"]["sample("] == [48, 98, 99, 173]
    for f, func, rows in [
        ("example.R", "train", [40, 54]),
        ("example.R", "set.seed", [4, 39, 53, 120]),
        ("train.default.R", "sample", [98, 99]),
        ("train.default.R", "createResample", [48]),
        ("createResample.R", "sample", [8]),
    ]:
        places = search(library[f], r"(?<![\w.])" + re.escape(func) + r"\s*\(")
        print("要求调用名的边界", f, func, places)
        assert places == rows
    witnesses = {
        "example.R": {
            30: "xTrans <- preProcess(trainDescr)",
            31: "predict(xTrans, trainDescr)",
            32: "predict(xTrans,  testDescr)",
            38: "trainControl(number = 200)",
            39: "set.seed(2)",
            40: "svmFit <- train(",
            44: "trControl = bootControl",
            53: "set.seed(2)",
            54: "gbmFit <- train(",
            57: "trControl = bootControl",
        },
        "trainControl.R": {
            2: 'method = "boot"',
            10: "index = NULL",
            14: "list(",
            23: "index = index",
        },
        "train.default.R": {
            19: "modelLookup(method)",
            43: "if(is.null(trControl$index)) trControl$index <-",
            48: "boot = createResample(y, trControl$number)",
            69: "createGrid(",
            119: "for(j in",
            140: "byResampleBasic(",
            141: "trControl$index,",
            148: "byResampleSeq(",
            149: "trControl$index,",
            300: "control = trControl",
        },
        "misc.R": {
            66: "modelLookup <-",
            491: "paramKey$model == model",
            810: "lapply(ind, modelWrapperBasic",
            838: "x$data[ind,]",
            841: "trainData[-ind,",
            859: "lapply(ind, modelWrapperSeq",
            914: "x$data[ind,]",
            917: "trainData[-ind,",
        },
        "createResample.R": {
            3: "ncol = times, nrow = length(y)",
            4: "apply(trainIndex, 2",
            8: "sort(sample(index, size = length(index), replace = TRUE))",
        },
        "preProcess.R": {
            7: "mean, na.rm",
            8: "sd, na.rm",
            34: "mean = centerValue",
            35: "std = scaleValue",
            84: "object$mean",
            85: "object$std",
        },
    }
    for f, sites in witnesses.items():
        for line, needle in sites.items():
            assert needle in library[f][line - 1], (f, line, needle)
    print("指定行片段", sum(map(len, witnesses.values())))
    # 核到的只是可见调用。不能由未看到 sample 推出没有任何隐式随机副作用。
    for f, lines in (
        ("train.default.R", library["train.default.R"][:42]),
        ("misc.R", library["misc.R"][65:496]),
    ):
        assert not search(lines, r"(?<![\w.])(?:sample|rnorm|runif|set\.seed)\s*\("), f


def scope(pdf, ex, tokenizer):
    commands, calls = trace(ex)
    deflines = {i: (a, r) for i, j, a, r in commands}
    # 比较任意曾被至少两个不同调用共同引用的赋值。名字相同但重赋值的分开。
    graph = {}
    for i, end, name, refs in commands:
        for prior in set(refs):
            graph.setdefault(prior, []).append(i)
    shared = {k: graph[k] for k in sorted(graph) if len(graph[k]) > 1}
    print("至少进入两条指令的旧赋值", shared)
    assert shared[30] == [31, 32] and shared[38] == [40, 54]
    assert 40 not in deflines[54][1] and 31 not in deflines[32][1]
    print("两次模型输入", deflines[40], deflines[54])
    words = pages(pdf)
    sent = prompts(pdf)
    for i in (30, 31, 32, 38, 39, 40, 53, 54, 120):
        indexes = [p for p, ts in sent.items() if calls[i] == ts]
        assert indexes, (i, calls[i])
        print("物理行与全部同词 PDF 提示", i, indexes)
    if not tokenizer:
        return
    verify(tokenizer, TOKEN)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    pattern = r"\b(?:set\.seed\(2\)|bootControl|xTrans|trainNWS\(|train\()"
    found = []
    for page in (5, 7, 10, 21):
        text = words[page - 1]
        enc = tok.encode(text, add_special_tokens=False)
        for m in re.finditer(pattern, text):
            hit = [
                i
                for i, (x, y) in enumerate(enc.offsets)
                if y > m.start() and x < m.end()
            ]
            found.append((page, m[0], hit[0], hit[-1] + 1))
    for p in found:
        print("同页全部词位", *p)
    assert [(n, a, b) for n, t, a, b in found if t == "bootControl"] == [
        (7, 337, 339),
        (7, 387, 389),
        (7, 557, 559),
        (10, 354, 356),
    ]
    assert [(n, a, b) for n, t, a, b in found if t == "set.seed(2)"] == [
        (7, 351, 356),
        (10, 325, 330),
        (21, 479, 484),
    ]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保持断言开启")
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pdf", "ex", "pkg"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--repeat", type=Path)
    ap.add_argument("--tok", type=Path)
    a = ap.parse_args()
    scope(a.pdf, a.ex, a.tok)
    check(read_programs(a.ex, a.pkg), a.repeat)
