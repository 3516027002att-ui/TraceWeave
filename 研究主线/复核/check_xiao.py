"""《墨子·小取》已见文本的静态复核，读者规则与原文提议分开。
python -B -X utf8 check_xiao.py xiao.html [tokenizer.json]
输入 https://zh.wikisource.org/w/index.php?oldid=2637047 的页面。
只有最后一步使用分词器。不加载生成模型，不改原件。段号、块号、字位均从零计。
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
import re
from sys import argv

from bs4 import BeautifulSoup

HAN = re.compile("[一-鿿]+")
DIGEST = "b667e0f2d4ee29762165f168cdbebf438f9166d64b8c29884f860c2fa6677b51"


def read(file):
    doc = BeautifulSoup(file.read_bytes().decode("utf-8"), "html.parser")
    ps = [p.get_text().strip() for p in doc.select("#mw-content-text .mw-parser-output > p")]
    full = "\n".join(ps)
    if sha256(full.encode()).hexdigest() != DIGEST:
        raise ValueError("段落版本不符")
    return ps


def adjacent(ps, min_size=2):
    hit = defaultdict(list)
    for i, p in enumerate(ps):
        seq = HAN.findall(p)
        for j, (s, t) in enumerate(zip(seq, seq[1:])):
            for n in range(min_size, min(len(s), len(t)-1)+1):
                if t.endswith(s[-n:]):
                    hit[i, t[:-n]].append((s[-n:], j, j+1))
    return hit


def first(hit):
    """不要求两组等大，不要求分组符合任何特定方向。"""
    for (i, h), left in hit.items():
        for (k, b), right in hit.items():
            if i != k or h == b or not b.endswith(h):
                continue
            z = b[:-len(h)]
            keys = {s for s, *_ in left+right}
            roots = sorted(s for s in keys if z+s in keys)
            if len(roots) >= 2:
                yield i, h, b, z, roots, left, right


def remaining(ps, erase):
    """只把剩余块清单交给另一路。没有来自前一路的段号、空槽长度或词典。"""
    return [[w for j, w in enumerate(HAN.findall(p)) if (i, j) not in erase]
            for i, p in enumerate(ps)]


def frames(chunks, limit=1):
    out = defaultdict(list)
    for i, part in enumerate(chunks):
        for j, w in enumerate(part):
            for b in range(limit+1):
                end = len(w)-b
                for a in range(1, end-1):
                    out[i, w[:a], w[end:]].append((w[a:end], j))
    return {key: items for key, items in out.items()
            if len(items) == len({v for v, j in items}) == 2}


def covers(f):
    # 四个填词必须出自不同块。仅要求词表成对，不规定哪两个必须同组。
    for l, r in combinations(f, 2):
        if l[0] != r[0]:
            continue
        rows = f[l]+f[r]
        names = {u for u, j in rows}
        if len(names) != 4 or len({j for u, j in rows}) != 4:
            continue
        for z in sorted({v[:-len(u)] for u in names for v in names if v != u and v.endswith(u)}):
            roots = sorted(u for u in names if z + u in names)
            if len(roots) == 2 and set(roots) | {z+u for u in roots} == names:
                yield l[0], l[1:], r[1:], z, roots, f[l], f[r]


def partition(rows):
    return frozenset(frozenset(x[0] for x in seq) for seq in rows)


def edit(ps, i, changes):
    seq = list(HAN.finditer(ps[i]))
    # 原件坐标不跟随替换长度漂移。
    p = ps[i]
    for j in sorted(changes, reverse=True):
        x, y = seq[j].span()
        p = p[:x]+changes[j]+p[y:]
    return ps[:i]+[p]+ps[i+1:]


def outer(ps, record, values):
    i, h, b, _, _, left, right = record
    order = sorted((j, u) for u, _, j in left+right)
    return edit(ps, i, {j: (h, b)[flag]+u for (j, u), flag in zip(order, values, strict=True)})


def totals(s, k):
    return Counter(tuple(s[j:j+k]) for j in range(len(s)+1-k))


def gram_changes(s, t):
    return [sum((totals(s, k)-totals(t, k)).values()) for k in range(1, 6)]


def ending(ps, min_match=4):
    out = defaultdict(list)
    for i, p in enumerate(ps):
        last = HAN.findall(p)[-1]
        for j in range(i):
            matches = [last[a:b] for a in range(len(last)) for b in range(a+min_match, len(last)+1)
                       if last[a:b] in ps[j]]
            if matches:
                size = max(map(len, matches))
                out[j].append((i, [w for w in matches if len(w) == size]))
    return out


def parallels(ps):
    # 以高频末字提出省去尾字的读法。保留省掉的前后内容，并不先给动词。
    tail = Counter(w[-1] for p in ps for w in HAN.findall(p)).most_common(1)[0][0]
    for i, p in enumerate(ps):
        seq = HAN.findall(p)
        for j in range(len(seq)-3):
            a, b, c, d = seq[j:j+4]
            if not b.endswith(tail) or len(b) < 2 or not d.endswith(b):
                continue
            for n in range(1, min(len(a), len(c)-1)+1):
                v = c[:-n]
                if c.endswith(a[-n:]) and d[:-len(b)].endswith(v):
                    yield i, j, a[:-n], a[-n:], v, b[:-1], d[:-(len(b)+len(v))]


def incomplete(ps):
    # 从三对不重合的邻块提出第四项。没有使用四处正确地址或编辑清单。
    hit = adjacent(ps)
    for (i, h), left in hit.items():
        for (k, b), right in hit.items():
            if i != k or h == b or not b.endswith(h):
                continue
            z = b[:-len(h)]
            keys = {s for s, *_ in left+right}
            roots = {s for s in keys if z+s in keys}
            used = {(i, j) for row in left+right for j in row[1:]}
            if len(roots) != 1 or len(keys) != 3 or len(left+right) != 3 or len(used) != 6:
                continue
            spare, = keys-(roots | {z+s for s in roots})
            options = {z+spare}
            if spare.startswith(z) and len(spare)-len(z) >= 2:
                options.add(spare[len(z):])
            for missing in sorted(options):
                for (p, head), rows in hit.items():
                    if p != i:
                        continue
                    for s, pre, j in rows:
                        loc = {(i,pre), (i,j)}
                        if s != missing or used & loc:
                            continue
                        other = list(covers(frames(remaining(ps, used | loc))))
                        # 只核同一词表，不拿分组本身作筛选。
                        matches = [r for r in other if r[0] == i and r[3] == z
                                   and {u for side in r[-2:] for u, t in side} == keys | {s}]
                        yield i, j, head, s, len(matches)


def check_incomplete(ps, rec):
    i, h, b, z, roots, left, right = rec
    assert not list(incomplete(ps))
    for s, pre, j in sorted(left+right, key=lambda row:row[2]):
        seq = HAN.findall(ps[i])
        for replacement in (seq[j].replace("周", "遍"), "未論"+s, "無此文"):
            altered = edit(ps, i, {j:replacement})
            options = list(incomplete(altered))
            match = [index for n, index, a, x, ok in options if ok]
            assert match == ([j] if replacement != "無此文" else [])
            print("改动", j, replacement, "不重叠候选", len(options), "另一处可配", match)


def separate(ps):
    a = adjacent(ps)
    records = list(first(a))
    print("相邻词组", len(a), sum(map(len, a.values())), "提议", records)
    assert (len(a), sum(map(len, a.values()))) == (17, 20)
    rec, = records
    i, h, b, z, roots, left, right = rec
    assert rec[:5] == (16, "待周", "不待周", "不", ["乘馬", "愛人"])
    used = {(i, j) for row in left+right for j in row[1:]}
    assert len(used) == 8
    c = remaining(ps, used)
    result = [list(covers(frames(c, n))) for n in range(4)]
    print("去掉题头和搭配后", len(frames(c)), "组，尾长上限 0 至 3", list(map(len, result)))
    later, = result[1]
    assert len(frames(c)) == 46 and list(map(len, result)) == [0, 1, 1, 1]
    assert later[:5] == (i, ("而後爲", ""), ("因爲", "矣"), z, roots)
    assert partition(later[-2:]) == partition(rec[-2:])
    print("第二次提议（按剩余块编号）", later)
    print("不删除时提议数", len(list(covers(frames(remaining(ps, set()))))))
    assert len(list(covers(frames(remaining(ps, set()))))) == 9
    # 末尾与前文目录分别检查，均未传给首次定位。
    ends = ending(ps)
    print("段尾与前文最长重合", dict(ends))
    assert [j for j, words in ends[12]] == [13, 14, 15, 16, 19]
    assert list(covers(frames(remaining(ps, used | {(i, 15)})))) == [later]
    earlier = list(parallels(ps))
    print("四块平行形式", earlier)
    attached = [(k, j, v+t) for k, j, _, s, v, t, extra in earlier if v+t in roots]
    assert len(earlier) == 7 and attached == [(13, 0, "乘馬"), (13, 4, "乘馬"),
                                            (13, 8, "愛人"), (13, 12, "愛人")]
    # 提议必须完整才能发生的脆弱性。近义意图不作等义保证。
    assert not list(first(adjacent(ps[:i]+["".join(HAN.findall(ps[i]))]
                                   +ps[i+1:])))
    for _, _, j in left+right:
        p = edit(ps, i, {j: HAN.findall(ps[i])[j].replace("周", "遍")})
        assert not list(first(adjacent(p)))
    print("改一处周为遍后，各次完整首次提议均消失")
    return rec, used, later


def check_changes(ps, rec, used, later):
    i, h, b, z, roots, left, right = rec
    seq = HAN.findall(ps[i])
    names = [u for u, _, k in sorted(left+right, key=lambda t:t[2])]
    words = [seq[j] for _, _, j in sorted(left+right, key=lambda t:t[2])]
    flags = tuple(int(w == b+u) for w, u in zip(words, names, strict=True))
    assert flags == (0, 1, 1, 0)
    inputs = [(u.removeprefix(z), int(u.startswith(z))) for u in names]
    def margins(bits):
        rows = [(a, d, e) for (a, d), e in zip(inputs, bits, strict=True)]
        return [Counter(tuple(row[k] for k in js) for row in rows)
                for size in (1, 2) for js in combinations(range(3), size)]
    all_patterns = list(product(range(2), repeat=4))
    accepted = [v for v in all_patterns if list(first(adjacent(outer(ps, rec, v))))]
    selected = [v for v in all_patterns if margins(v) == margins(flags)]
    assert len(accepted) == 14 and selected == [flags, (1, 0, 0, 1)]
    flipped = outer(ps, rec, selected[1])
    assert remaining(ps, used) == remaining(flipped, used)
    assert len(ps[i]) == len(flipped[i])
    print("全部外层写法", len(all_patterns), "可被发起", len(accepted), "一二维完全相同", selected)
    print("段内字串一至五元单侧损失", gram_changes(ps[i], flipped[i]))
    assert gram_changes(ps[i], flipped[i])[:4] == [0, 0, 0, 2]
    # 完整重跑两个筛选器。再次入选不等于通过核验。只取唯一的做法另计。
    slots = [j for j in range(len(seq)) if (i, j) not in used]
    sites = sorted((slots[j], start, end)
                   for (start, end), cells in zip(later[1:3], later[-2:], strict=True)
                   for val, j in cells)
    counts, answers = Counter(), Counter()
    for order in permutations(names):
        changed = edit(ps, i, {j:a+u+t for (j,a,t),u in zip(sites, order, strict=True)})
        r, = first(adjacent(changed))
        assert r == rec
        found = list(covers(frames(remaining(changed, used))))
        target, = [u for u in found if u[:5] == later[:5]]
        same = partition(target[-2:]) == partition(r[-2:])
        anchor = set(x[0] for x in target[-2]) == set(x[0] for x in r[-2])
        counts[len(found), same, anchor] += 1
        answers[tuple(sorted(x[0] for x in target[-2]))] += 1
    print("换位后的候选数、同组、指定方向", counts)
    assert counts == {(1, True, True):4, (1, True, False):4,
                      (2, False, False):8, (4, False, False):8}
    assert len(answers) == 6 and set(answers.values()) == {4}
    # 保持提议完整，打破按次序暴露的混淆。只描述文字层检测。
    diag = {}
    for j in (2, 6, 11, 14):
        p = edit(ps, i, {j:"故"+seq[j]})
        diag[j] = len(list(covers(frames(remaining(p, used)))))
    print("第二组四处各前添一字后", diag)
    assert set(diag.values()) == {0}
    # 在所选全称/存在读法下，两个同类对象已经足以分开。
    worlds = list(product((False, True), repeat=2))
    total = [v for v in worlds if all(v)]
    any_one = [v for v in worlds if any(v)]
    assert set(any_one)-set(total) == {(True, False), (False, True)}
    assert [v for v in worlds if v[0] and not all(v)] == [(True, False)]
    return flipped


def token_check(ps, flipped, path=None):
    from tokenizers import Tokenizer
    from check_hu import checked
    from check_records import TOK
    tk = Tokenizer.from_file(str(checked(Path(path) if path else TOK, 2)))
    s = "\n".join(ps)
    enc = tk.encode(s, add_special_tokens=False)
    alt = tk.encode("\n".join(flipped), add_special_tokens=False)
    assert len(enc.ids) == len(alt.ids) == 1084
    def positions(lo, hi):
        ks = [k for k,(a,b) in enumerate(enc.offsets) if b > lo and a < hi]
        return min(ks), max(ks)+1
    t = len("\n".join(ps[:16]))+1
    assert positions(t, t+len(ps[16])) == (799, 886)
    loc = {j:positions(t+w.start(),t+w.end()) for j,w in enumerate(HAN.finditer(ps[16]))}
    print("段首字符", t, "块与原生 token", loc)
    assert [loc[j] for j in (1, 4, 8, 13)] == [(802,806), (817,823), (837,842), (865,870)]
    assert positions(t+85,t+86) == (879,880) and tk.decode([enc.ids[879]]) == "一周"
    diff = gram_changes(enc.ids, alt.ids)
    assert diff == [0, 0, 0, 2, 11]
    print("全文 token 一至五元单侧损失", diff)
    before, after = [totals(e.ids,4) for e in (enc, alt)]
    for what in (before-after, after-before):
        print([tk.decode(list(key)) for key in what.elements()])


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2,3):
        raise SystemExit(__doc__)
    ps = read(Path(argv[1]))
    rec, used, later = separate(ps)
    check_incomplete(ps, rec)
    flip = check_changes(ps, rec, used, later)
    token_check(ps, flip, *argv[2:])
    print("OK")
