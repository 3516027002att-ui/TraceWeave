"""只检查旧 COMPAS 文本上的局部主语、否定、等义、口径组合及候选职责。"""

import json
import sys
from hashlib import sha256
from pathlib import Path

from pair_roles import make_frames, compatible_rates, denominators
from propose_two_uses import DOC, compact
from propose_pair_readings import plan_pair


def run(path, model):
    raw = json.loads(path.read_bytes())
    assert sha256(compact(raw)).hexdigest() == DOC
    txt = raw[21:25]
    x = txt[-1]
    txt += [
        x.replace("black defendants", "white defendants"),
        x.replace("Which means", "It is false that"),
        x.replace(
            "not go on to commit more crimes", "subsequently commit no further crimes"
        ),
        x.replace("not go on", "then go on"),
        x.replace("91% more", "91% less"),
    ]
    _, fs = make_frames(dict(text=txt, headings=[]), model)
    assert len(fs) == len(txt)
    assert fs[0]["rate"] == [0, 1]
    assert [f["p"] for f in fs if f["flag_same_name"]] == [4]
    assert [f["p"] for f in fs if f["stance"][0][0] == "deny"] == [5]
    assert [(f["event"]["actual"], f["event"]["predicted"]) for f in fs[3:]] == [
        (0, 1)
    ] * 4 + [(1, 1), (0, 1)]
    assert not any(f["unresolved"] for f in fs[3:])
    matches = compatible_rates(fs)
    assert set(matches) == {3, 4, 5, 6, 7}
    assert all(
        len(rows) == 1 and (rows[0]["lhs"][0], rows[0]["rhs"][0]) == (1, 2)
        for rows in matches.values()
    )
    ds = denominators()
    assert len(ds) == len(set(map(tuple, ds))) == 9 and ["actual", "predicted"] in ds
    # 两侧首选相同，但仍有两个互换的候选。
    sites = [dict(names=[], nums=[]) for _ in range(4)]
    pool = [dict(at=[i, 0], key=[0, 0]) for i in range(2)]
    first, swap, _, _ = plan_pair(sites, [[], [], pool, pool], 2, 3)
    assert first == [[0, 0], [0, 0]] and swap == [[0, 0], [1, 0]]
    print("development only: roles/negation/synonym/ratio/domain OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    run(*map(Path, sys.argv[1:]))
