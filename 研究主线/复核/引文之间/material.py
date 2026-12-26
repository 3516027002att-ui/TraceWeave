"""四因素配对。执行者只收问题 JSON，不含作答标签。"""

from itertools import product
from pathlib import Path
import json
from hashlib import sha256
from argparse import ArgumentParser

HERE = Path(__file__).resolve().parent


def questions():
    p = HERE.parent / "未见方法/c/text.json"
    assert (
        sha256(p.read_bytes()).hexdigest()
        == "5b0482bdb2ea242f52582f676f33081ec8e3a5342d92f398153037da7b6579ae"
    )
    s = json.loads(p.read_bytes())["text"][20]
    intro = s[: s.index(", and that,")] + "."
    targets = ["ethnicity", "the quadratic component of experience"]
    cues = [("partly", "solely"), ("partially", "exclusively")]
    patterns = [
        "Evidence for the effect of {} is now weak {} because of these larger standard errors.",
        "The report says that, {1} as a consequence of these larger standard errors, evidence for the effect of {0} is now weak.",
    ]
    questions = [
        "Does the report say that larger standard errors are the only reason for the weak evidence about {}?",
        "For {}, does the report attribute the weakness of the evidence entirely to the larger standard errors?",
    ]
    for a, b, c, d, e in product(range(2), repeat=5):
        row = f"{a}{b}{c}{d}{e}"
        body = (
            intro
            + " "
            + " ".join(
                patterns[a].format(targets[c ^ i], cues[b][v])
                for i, v in enumerate([d, e])
            )
        )
        prompts = [
            body + "\n" + q.format(obj) + " Answer (yes or no):"
            for q in questions
            for obj in targets
        ]
        yield dict(id=row, body=body, prompts=prompts)


if __name__ == "__main__":
    assert __debug__
    ap = ArgumentParser()
    ap.add_argument("out", type=Path)
    p = ap.parse_args()
    items = list(questions())
    assert len({s["body"] for s in items}) == 32
    assert len({prompt for s in items for prompt in s["prompts"]}) == 128
    with p.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
