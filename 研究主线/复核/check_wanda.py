"""万达例的局部原文、原生词位及反例。事后诊断，不查模型权重。
python -B -X utf8 check_wanda.py tokenizer.json [网页缓存目录]
无目录时只读八个公开页面，不写文件。给目录时只读取其中的短名.html。
"""

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from sys import argv
import re

from bs4 import BeautifulSoup
from tokenizers import Tokenizer

TOKEN = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
# 只锁定能复核的正文区段。网页导航、评论数和推荐栏可能随时间变化。
SOURCES = {
    "s0": (
        "https://news.sohu.com/20120420/n341114810.shtml",
        "生于红色家庭、当过18年兵",
        47,
        "2bc28848ef0509f05502139b19463de71b73378caf1a354b3c5917989eda7d04",
    ),
    "s1": (
        "https://www.chinanews.com.cn/gj/2013/12-29/5674974.shtml",
        "导语：当人们被一个又一个",
        37,
        "6955df3c8d2f8d979d0c5b958d0bd4019d2aeefd06c40a99e5efda35cfa4faf0",
    ),
    "a0": (
        "https://www.rmlt.com.cn/2016/0428/424542_3.shtml",
        "当富士康在郑州落户",
        16,
        "49cc112984059830a128d85bfbaf0fc65fddc8f59c2b2de71a6f1e16198b8ca4",
    ),
    "a1": (
        "https://www.jjckb.cn/2012-11/15/content_412353.htm",
        "常年在北京工作的黄倩倩",
        31,
        "4c77150938de91a566969dd10584ba00c7228ffecdf07c288fa643e25997604e",
    ),
    "c2": (
        "https://www.wanda.cn/magazine/pc/44/1158_info.html",
        "今天我怀着前所未有",
        8,
        "9b992e5f0f76c440ab727081e15f6fa909ebdd46b10b0d2c9573951c63015ce6",
    ),
    "f3": (
        "https://cq.cnr.cn/xwsd/20221110/t20221110_526057230.shtml",
        "11月9日，奉节县万达广场项目正式开工建设并举行开工仪式。该",
        5,
        "5efc0ccdc2fd1364574bf963a588e323ff2b9f6f2d5598ecd7bc13e975d1d1ac",
    ),
    "f1": (
        "https://www.cqfj.gov.cn/sy_168/qxdt/202512/t20251222_15260400.html",
        "12月19日，万众瞩目的奉节万达广场",
        7,
        "0891aa9439ed0eceb41d7f2edebed0763c18dd73f383fb4d0ec6d7330806dd48",
    ),
    "f2": (
        "https://www.cqfj.gov.cn/index/zjfj/fjfz/zysq/202605/t20260506_15652446.html",
        "奉节万达广场是位于奉节县的",
        2,
        "d2774cfae86ff80c320a93b5fec00351354a31698fb3c06036a7f7a60760004b",
    ),
}


def body(name, folder):
    url, start, n, digest = SOURCES[name]
    if folder is None:
        import requests

        req = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        req.raise_for_status()
        raw = req.content
    else:
        raw = (folder / f"{name}.html").read_bytes()
    try:
        html = raw.decode("utf8")
    except UnicodeDecodeError:
        html = raw.decode("gb18030", errors="replace")
    text = BeautifulSoup(html, "html.parser").get_text("\n")
    lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
    matches = [
        lines[i : i + n] for i, line in enumerate(lines) if line.startswith(start)
    ]
    frozen = [s for s in matches if sha256("\n".join(s).encode()).hexdigest() == digest]
    if len(frozen) != 1:
        raise ValueError(f"{name} 正文版本不能唯一复核，保留未决")
    if name == "f3":
        assert "2022-11-10 19:44:09" in lines
    return frozen[0]


def footprint(openings):
    """截止时点在营项目的地区归属。重复地区只计一次。"""
    return set(openings.values())


def target_check():
    # 同样多开一家，分别落在已经覆盖和未覆盖的地区。
    base = {"原店": "甲", "乙首店": "乙"}
    alternatives = [
        {"原店": "甲", "乙首店": "乙", "甲二店": "甲"},
        {"原店": "甲", "乙首店": "乙", "丙首店": "丙"},
    ]
    assert [len(t) for t in alternatives] == [3, 3]
    assert [len(footprint(t)) - len(footprint(base)) for t in alternatives] == [0, 1]
    # 诊断中甲、丙已有店。首轮两份邀请，次轮多两份，排序未观察。
    old = {"甲", "丙"}
    sites = {"乙一": "乙", "丙二": "丙", "甲二": "甲", "丁一": "丁"}
    original = {"乙一", "丙二"}
    before = old | {sites[j] for j in original}
    outcomes = []
    for order in [
        ("甲二", "丙二", "乙一", "丁一"),
        ("甲二", "乙一", "丙二", "丁一"),
        ("丁一", "乙一", "丙二", "甲二"),
    ]:
        # 每行内两次使用同一优先顺序，各取可选的前两项。每个入选项目都开业。
        assert set(order) == sites.keys()
        assert {j for j in order if j in original} == original
        after = old | {sites[j] for j in order[:2]}
        delta = len(after - before) - len(before - after)
        assert delta == len(after) - len(before)
        outcomes.append(delta)
    assert outcomes == [-1, 0, 1]
    print("两份记录均新增一座，覆盖量分别多 0、1。固定两名额后三种县数差", outcomes)


def coverage_range(empty, occupied, early):
    """每地恰有一项新项目，旧店持续在营。只知有几项在截止日前开业。"""
    assert min(empty, occupied, early) >= 0 and early <= empty + occupied
    return max(0, early - occupied), min(empty, early)


def paired_text(tk):
    # 构造的对照。先由地区和开业记录算结果，再核表述，不用程序臆测自然语言。
    def ids(s):
        return tk.encode(s, add_special_tokens=False).ids

    def changed(u, v):
        return {i for i, (a, b) in enumerate(zip(u, v, strict=True)) if a != b}

    base = "年初，甲县有一家在营，乙县没有。年内无闭店。两县各新开一家，"
    by_order = {}
    back_reference = {}
    for first in ("甲", "乙"):
        month = {k: ("五月" if k == first else "八月") for k in "甲乙"}
        observed = {"旧店": "甲", "五月新店": first}
        june = len(footprint(observed))
        end = len(footprint({**observed, "八月新店": "乙" if first == "甲" else "甲"}))
        assert (june, end) == ((1, 2) if first == "甲" else (2, 2))
        for order in ("甲乙", "乙甲"):
            s = base + "，".join(f"{k}县{month[k]}开业" for k in order) + "。"
            by_order[order, first] = ids(s)
        s = base + f"一家五月开业，另一家八月开业。先开的是{first}县那家。"
        back_reference[first] = ids(s)
    ref = by_order["甲乙", "甲"]
    assert len(ref) == 32 and all(Counter(z) == Counter(ref) for z in by_order.values())
    assert changed(ref, by_order["甲乙", "乙"]) == {24, 29}
    assert changed(ref, by_order["乙甲", "乙"]) == {22, 27}
    assert changed(ref, by_order["乙甲", "甲"]) == {22, 24, 27, 29}
    assert len(back_reference["甲"]) == 39
    assert changed(back_reference["甲"], back_reference["乙"]) == {34}
    # 两种等价顺序及两类真实换接下，保住六月覆盖数的按包含极小位置组。
    positions = range(len(ref))
    differs = [changed(ref, z) for (_, f), z in by_order.items() if f != "甲"]
    minimal = []
    for n in (0, 1, 2):
        for selected in combinations(positions, n):
            if all(set(selected) & diff for diff in differs):
                if not any(set(ex).issubset(selected) for ex in minimal):
                    minimal.append(selected)
    assert minimal == [(22, 24), (22, 29), (24, 27), (27, 29)]
    print("两次调序的四版。六月极小辨认组", minimal, "后置说明单改 34")
    # 极少量边界检查。空地和已有店的地各至多三处。真实项目不由此估计。
    for empty, occupied in product(range(4), repeat=2):
        for early in range(empty + occupied + 1):
            counts = {
                sum(i < empty for i in a)
                for a in combinations(range(empty + occupied), early)
            }
            lo, hi = coverage_range(empty, occupied, early)
            assert counts == set(range(lo, hi + 1))
            assert hi - lo == min(empty, occupied, early, empty + occupied - early)


def propose(parts, width=20):
    """只给一篇分段原文。先找重复片段，再查其附近的比例、时长和序数。"""
    hits = defaultdict(set)
    for row, text in enumerate(parts):
        for i in range(len(text) - width + 1):
            hits[text[i : i + width]].add(row)
    pairs = sorted({(i, j) for ids in hits.values() for i in ids for j in ids if i < j})
    mark = re.compile(
        r"百分[之]?[零〇一二两三四五六七八九十百\d]+|\d+(?:\.\d+)?[%％]"
        r"|[零〇一二两三四五六七八九十百千万亿\d]+个月(?:内)?"
        r"|第[零〇一二两三四五六七八九十百千万亿\d]+[座个]"
    )
    rows = {
        j
        for pair in pairs
        for i in pair
        for j in (i - 1, i, i + 1)
        if 0 <= j < len(parts)
    }
    return pairs, [(i, m[0]) for i in sorted(rows) for m in mark.finditer(parts[i])]


def retrieval(s):
    pair, marks = propose(s)
    assert pair == [(1, 36), (2, 38)]
    assert marks == [
        (1, "十八个月内"),
        (35, "百分百"),
        (35, "30%"),
        (36, "十八个月内"),
        (37, "第二个"),
    ]
    assert [len(propose(s, w)[0]) for w in (8, 12, 16, 20, 57, 58, 60)] == [
        12,
        4,
        3,
        2,
        2,
        1,
        0,
    ]
    # 分开提议失败和正文中原有工作缺失。去导语，正文证据仍在。
    body_only = s[:1] + s[3:]
    assert propose(body_only) == ([], [])
    assert body_only[33:36] == s[35:38]
    for u in ("百分之百", "大多"):
        changed = list(s)
        changed[35] = s[35].replace("百分百", u)
        pairs2, marks2 = propose(changed)
        assert pairs2 == pair and (35, "30%") in marks2
        assert ((35, u) in marks2) == (u == "百分之百")
    for a, b in [("最多", "至少"), ("的项目进行", "的城市进行"), ("可能", "一定")]:
        changed = list(s)
        assert s[35].count(a) == 1
        changed[35] = s[35].replace(a, b)
        assert propose(changed) == (pair, marks)
    print("正文重复段号对和邻域读数", pair, marks)


def words(tk, text, n, trials):
    raw = tk.encode(text, add_special_tokens=False)
    assert len(raw.ids) == n
    for i, original, edits in trials:
        a, b = raw.offsets[i]
        assert text[a:b] == original
        for word in edits:
            altered = text[:a] + word + text[b:]
            new = tk.encode(altered, add_special_tokens=False)
            shift = {
                j
                for j, (x, y) in enumerate(zip(raw.ids, new.ids, strict=True))
                if x != y
            }
            assert shift == {i}, (i, original, word, shift)
    return sum(len(t[2]) for t in trials)


def cross_document(s, r, tk):
    """同一段转引、异义同形以及正文是否留下了原来那组限定。"""
    assert len(s[1] + s[2]) == 117 and r[22].endswith(s[1] + s[2])
    assert propose(r) == ([], [])
    assert "控股30%" in s[28] and "最多30%的项目" in s[35]
    assert "第二个应用" in r[4] and "邀请我们做第二个" in s[37]

    def occurrences(doc, term):
        out = []
        for i, line in enumerate(doc):
            if term not in line:
                continue
            v = tk.encode(line, add_special_tokens=False)
            for match in re.finditer(re.escape(term), line):
                indices = [
                    j
                    for j, (a, b) in enumerate(v.offsets)
                    if b > match.start() and a < match.end()
                ]
                ids = [v.ids[j] for j in indices]
                out.append((i, indices[0], ids))
        return out

    for term, x, y in [
        ("30%", [(28, 64, [18, 15, 67611]), (35, 68, [18, 15, 4])], []),
        ("第二个", [(37, 65, [109878])], [(4, 13, [109878])]),
        (
            "十八个月内",
            [(1, 8, [99243, 116286]), (36, 47, [99243, 116286])],
            [(22, 52, [99243, 116286])],
        ),
    ]:
        assert occurrences(s, term) == x and occurrences(r, term) == y
        print(term, "段号、起点、与字串相交的原生编号", x, y)
    for key in ("只能筛选", "银川", "开两个", "最多30%"):
        assert any(key in t for t in s) and not any(key in t for t in r)
    assert tk.decode([67611]) == "%，" and tk.decode([4]) == "%"


def spans(docs, tk):
    s, r, a, b, c = [docs[k] for k in ("s0", "s1", "a0", "a1", "c2")]
    retrieval(s)
    cross_document(s, r, tk)
    assert len(s[1][1:-1]) == 58 and s[1][1:-1] in s[36] and s[1] in r[22]
    assert s[2] in s[38] and s[2] in r[22] and "《南方周末》" in r[22]
    assert "王健林称" in s[35] and "百分百来自政府" in s[35]
    assert "王健林也称" in s[36] and "五年一届" in s[36]
    assert "银川市的领导又来邀请我们做第二个" in s[37]
    # 单独检查不靠序数标记的版本。只确认其余局部证据仍在。
    assert words(tk, s[37], 100, [(65, "第二个", ["另一个"])]) == 1
    changed = s.copy()
    changed[37] = s[37].replace("第二个", "另一个")
    assert propose(changed) == (propose(s)[0], propose(s)[1][:-1])
    for text in (s[37], changed[37]):
        entry = tk.encode(text, add_special_tokens=False)
        for i, word in [(53, "开业"), (61, "又来"), (77, "两个"), (95, "就又")]:
            left, right = entry.offsets[i]
            assert text[left:right] == word
        assert text.count("开业") == 1
    print("第 37 段，另一个只改变 65。末项漏检，53、61、77、95 的原词仍在")
    assert "坊间消息称" in a[2] and "GDP的考核直接影响到干部的选拔提升" in a[11]
    assert b[22].startswith("一位业内人士告诉记者")
    assert "在27个月的时间内建成" in c[6]
    user = (
        "万达广场从开工就保证 18 个月内开业，而这其中带来的政绩就是官员晋升的重要指标"
    )
    tests = [
        (
            s[35],
            102,
            [
                (20, "百分百", ["百分之百", "大多"]),
                (67, "最多", ["至少", "大约"]),
                (71, "的项目", ["的城市"]),
                (92, "可能", ["一定"]),
            ],
        ),
        (s[36], 71, [(41, "拿地", ["开工", "签约"]), (47, "十八", ["十六"])]),
        (s[37], 100, [(65, "第二个", ["第一个", "第三个"])]),
        (
            a[1].split("。")[1] + "。",
            25,
            [
                (7, "拿地", ["开工", "签约"]),
                (9, "开业", ["竣工", "完工"]),
                (10, "只用", ["预计", "至少"]),
                (15, "满足了", ["无法满足"]),
            ],
        ),
        (
            b[22].split("；")[-1],
            17,
            [
                (3, "最重要的", ["最常见的"]),
                (9, "符合", ["违背"]),
                (13, "短期", ["长期"]),
            ],
        ),
        (
            user,
            21,
            [
                (2, "开工", ["拿地", "签约", "立项"]),
                (4, "保证", ["预计", "计划", "承诺"]),
                (9, "个月内", ["个月后"]),
                (10, "开业", ["竣工", "完工"]),
                (16, "就是", ["并非"]),
                (18, "晋升", ["考核"]),
                (19, "的重要", ["的唯一"]),
            ],
        ),
    ]
    print(
        "六处原生 token 数与单枚替换数", [(n, words(tk, t, n, e)) for t, n, e in tests]
    )


def dates(docs):
    p, q, r = [docs[k] for k in ("f3", "f1", "f2")]
    assert "计划2025年开业" in p[0] and "计划2025年国庆开业运营" in p[4]
    assert "如期开业" in p[2] and "确保万达广场在2025年精彩开业" in p[3]
    assert "正式开业" in q[2] and "奉节县犇扬房地产开发有限公司建设" in r[0]
    # 开工报道同年11月10日，叙述前一日。开业年月日来自另一份回顾。
    launch = re.match(r"(\d+)月(\d+)日，奉节县万达广场项目正式开工", p[0])
    opened = re.search(r"于(\d+)年(\d+)月(\d+)日开业", r[0])
    assert launch and opened
    a = date(2022, *map(int, launch.groups()))
    b = date(*map(int, opened.groups()))
    assert q[0].startswith(f"{b.month}月{b.day}日")
    assert (b - a).days == 1136 and b.year == 2025 and b.month == 12
    print("奉节两项报道日期与自然日之差", a, b, (b - a).days)


def run(token, folder=None):
    assert sha256(token.read_bytes()).hexdigest() == TOKEN
    target_check()
    docs = {k: body(k, folder) for k in SOURCES}
    print("定版正文分段数", {k: len(v) for k, v in docs.items()})
    dates(docs)
    tk = Tokenizer.from_file(str(token))
    spans(docs, tk)
    paired_text(tk)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
