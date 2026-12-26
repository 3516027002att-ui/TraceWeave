"""复算 A Fine Is a Price 的周表，输入为论文作者托管的原版 PDF。
运行 python check_fine.py 论文.pdf 。Python 3.12 和 PyMuPDF。
第 4、5 页明确处理时间及计数单位。输出按园等权，仅做描述性对比。
"""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from sys import argv
from unicodedata import normalize
import fitz

HASH = "55b0b122a4a2b702b8214482e9f8fabf492c4ed50d6747a5de0c091eaa4d9f89"
WEEKS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (5, 16)]


def mean(xs):
    return sum(xs, F()) / len(xs)


def records(path):
    if sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("PDF 版本与复核记录不同")
    with fitz.open(path) as doc:
        pages = [" ".join(normalize("NFKC", p.get_text()).split()) for p in doc]
    assert "each occurrence of a delay is a separate item" in pages[4]
    assert "2 or 3 weeks had been enough to double" in pages[13]
    table = pages[5].split("Test group:")[1].split("Note.")[0]
    test, control = table.split("Control group:")
    assert (len(test.split()), len(control.split())) == (6*22, 4*22)
    raw = list(map(int, test.split() + control.split()))
    other = [F(x) for x in pages[7].split("17–20 ")[1].split(" Note.")[0].split()]
    assert len(other) == 10*6
    data = []
    weekly = []
    for i in range(10):
        row, ref = raw[22*i:22*(i+1)], other[6*i:6*(i+1)]
        assert row[:2] == ref[:2] and row[0] == i+1
        blocks = [mean(row[1+a:2+b]) for a, b in WEEKS]
        assert [blocks[j] for j in (0, 1, 4)] == [ref[j] for j in (2, 3, 5)]
        # 检查相容性，不据此断言作者使用了特定的舍入算法。
        assert F(int(blocks[5]*10), 10) == ref[4]
        data.append(blocks)
        weekly.append(row[2:])
    return data, weekly


def check(path):
    data, weekly = records(path)
    print("周段", WEEKS)
    treated, control = ([mean(block) for block in zip(*g)] for g in (data[:6], data[6:]))
    diff = [a-b for a, b in zip(treated, control)]
    for name, record in [("处理组", treated), ("对照组", control), ("两组之差", diff)]:
        print(name, [round(float(v), 4) for v in record])
        print("撤销后四周减罚款前四周", record[4]-record[0],
              "撤销后四周减撤销前四周", record[4]-record[3])
    assert diff[4]-diff[0] == F(299, 24)
    assert diff[4]-diff[3] == F(1, 2)
    # 均值、首周与阶段平均不能替换。两组口径不混用。
    weeks = [mean(values) for values in zip(*weekly[:6], strict=True)]
    initial = mean(weeks[:4])
    assert initial == 8 and weeks[4:8] == [F(13,2), F(34,3), F(85,6), F(103,6)]
    for ref_name, ref_value, expected_week in (
        ("罚前四周均值", initial, 8), ("罚款首周", weeks[4], 7)
    ):
        first = next(idx for idx, val in enumerate(weeks[4:16], 5) if val >= 2*ref_value)
        assert first == expected_week
        print("相对", ref_name, "第一次达到两倍的周次", first)
    assert mean(weeks[4:7])/initial == F(4, 3)
    assert mean(weeks[4:16])/initial == F(37, 18)
    by_daycare = [[j+1 for j, row in enumerate(weekly[:6]) if row[w-1] >= 2*mean(row[:4])]
                  for w in (5, 6, 7, 8)]
    print("达到各园罚前四周均值两倍的园号（第5至8周）", by_daycare)
    print("罚前均值与第5至8周的等权均值", initial, weeks[4:8])
    assert by_daycare[2] == [2, 5]


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("用法  python check_fine.py 论文.pdf")
    check(Path(argv[1]))
