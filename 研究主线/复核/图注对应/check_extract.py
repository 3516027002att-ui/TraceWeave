"""按封存的逐项规则运行截取的提取程序。只在临时目录执行，不修改提交。"""

import json
import re
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTRACT = ROOT / "文字提取"


def checked(path, h):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == h
    return data


def test():
    src = checked(
        EXTRACT / "extract.py",
        "2d0e80feca011c2254d77a739925e42b68898e877d6e8be1406011514ac6b55c",
    )
    cases = checked(
        ROOT / "cases.txt",
        "4546bc20222e10a49bef1ba47b690c0e7ec6f9950534040a762aca0d8f510934",
    )
    key = json.loads(
        checked(
            ROOT / "key.json",
            "353d8fcc0f75f6c67546116fd14391dd8c872798e9f7e883e1f33dcd4d661b7f",
        )
    )
    assert [q[1] for q in key] == cases.decode().splitlines()
    assert (EXTRACT / "example.txt").read_text("utf8") == key[0][1]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "extract.py").write_bytes(src)
        (p / "cases.txt").write_bytes(cases)
        subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "extract.py", "cases.txt"],
            cwd=p,
            check=True,
            timeout=8,
        )
        got = (p / "result.json").read_bytes()
    result = json.loads(got)
    assert len(result) == len(key)
    for (k, text, status, pairs, ev), item in zip(key, result, strict=True):
        assert set(item) == {"status", "pairs", "evidence"}
        assert item["evidence"] in text
        bits = (
            item["status"] == status,
            item["pairs"] == pairs,
            item["evidence"] == ev,
        )
        print(k, "".join(str(int(v)) for v in bits), "" if all(bits) else item)
    return got, key


def audit(tmp, key):
    # 只记录执行者自测材料的摘要与重合，不把它们当作核验样本。
    files = sorted(tmp.glob("selftest*.txt"))

    def strip(s):
        return " ".join(re.findall("[a-z]+", s.lower()))

    docs = [
        s
        for path in files
        for s in path.read_text("utf-8-sig").splitlines()
        if s.strip()
    ]
    counts = {
        p.name: [
            sha256(p.read_bytes()).hexdigest(),
            len(p.read_text("utf-8-sig").splitlines()),
        ]
        for p in files
    }
    return dict(
        files=counts,
        count=len(docs),
        unique=len(set(docs)),
        full=[k for k, doc, *_ in key if doc in docs],
        clauses=[
            k for k, *_, ev in key if any(strip(ev) in strip(text) for text in docs)
        ],
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    data, key = test()
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        raw = audit(Path(sys.argv[2]), key)
        with (EXTRACT / "overlap.json").open("xb") as f:
            f.write((json.dumps(raw, indent=2) + "\n").encode())
        with (EXTRACT / "held.json").open("xb") as f:
            f.write(data)
    else:
        assert data == (EXTRACT / "held.json").read_bytes()
    print("输出摘要", sha256(data).hexdigest())
