"""论文图注的一次开发检查。测试规则在接收提交前固定。仅传给执行方原样图注。
python -B -X utf8 caption_cases.py 论文.pdf 目标目录
"""
import json
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from unicodedata import normalize

import fitz


def source(pdf):
    digest = "55b0b122a4a2b702b8214482e9f8fabf492c4ed50d6747a5de0c091eaa4d9f89"
    assert sha256(pdf.read_bytes()).hexdigest() == digest
    with fitz.open(pdf) as doc:
        page = " ".join(normalize("NFKC", doc[6].get_text()).split())
    line = page[page.index("Figure 2.—") : page.index(" from the first")]
    first, claim = line.split(" The diamonds", 1)
    return first, "The diamonds" + claim


def cases(pdf):
    first, original = source(pdf)
    names = ("diamonds", "crosses")
    groups = ("test", "control")
    records = []

    def add(key, text, status="author", flip=0):
        pairs = sorted([name, groups[i ^ flip]] for i, name in enumerate(names))
        if status == "open":
            pairs = []
        records.append((key, first + " " + text, status, pairs, text))

    for a, b in product(range(2), repeat=2):
        text = (
            f"The {names[a]} and the {names[1-a]} indicate the extreme values "
            f"for the {groups[b]} and the {groups[1-b]} groups, respectively."
        )
        if a == b == 0:
            assert text == original
        add(f"order{a}{b}", text, flip=a ^ b)
    add("preposition", original.replace("for the test", "within the test"))
    add(
        "passive",
        "The extreme values for the test and the control groups are indicated "
        "by the diamonds and the crosses, respectively.",
    )
    add(
        "split",
        "The crosses indicate the extreme values for the control group. "
        "The diamonds indicate the extreme values for the test group.",
    )
    add(
        "separate",
        "The diamonds indicate the extreme values for the control group, "
        "and the crosses indicate the extreme values for the test group.",
        flip=1,
    )
    add("denied", original.replace(" indicate", " do not indicate"), "deny")
    add(
        "scoped",
        "It is not true that " + original[0].lower() + original[1:],
        "deny",
    )
    add(
        "speaker",
        "According to the critics, " + original[0].lower() + original[1:],
        "other",
    )
    add(
        "quoted",
        "The reviewers claim that the crosses and the diamonds indicate "
        "the extreme values for the test and the control groups, respectively.",
        "other",
        1,
    )
    add(
        "unpaired",
        "The diamonds and the crosses indicate the extreme values for the test "
        "and the control groups, in no specified order.",
        "open",
    )
    add(
        "no_extreme_mapping",
        "The diamonds and the crosses identify the two groups. "
        "The extreme values for both groups are listed without a symbol key.",
        "open",
    )
    return records


def write(pdf, dest):
    rows = cases(pdf)
    assert len(rows) == len({r[1] for r in rows}) == 14
    dest.mkdir(exist_ok=True, parents=True)
    for filename, s in (
        ("cases.txt", "".join(r[1] + "\n" for r in rows)),
        ("key.json", json.dumps(rows, ensure_ascii=False, indent=2) + "\n"),
    ):
        data = s.encode("utf-8")
        path = dest / filename
        if path.exists():
            assert path.read_bytes() == data
        else:
            path.write_bytes(data)
        print(filename, sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit(__doc__)
    write(Path(sys.argv[1]), Path(sys.argv[2]))
