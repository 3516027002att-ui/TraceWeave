"""核对成稿两种去向，以及不可重复交付对两提议比较的影响。
python -B -X utf8 check_joint_credit.py paper.pdf paper.rmd
只查同版静态原件和少量人工规定的可行性假设。没有模型输出或实验数据分析。
"""
from itertools import combinations
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz

from check_hu import checked, contrasts


def subsets(domain):
    order = sorted(domain)
    for n in range(len(order)+1):
        yield from map(frozenset, combinations(order, n))


def packing(domain, bad):
    return max(len(a) for a in subsets(domain) if all(not b <= a for b in bad))


def contrast(domain, left, right, bad):
    return {z: packing(z & left, bad)-packing(z & right, bad) for z in subsets(domain)}


def affected(diffs):
    active = set()
    coeff = {}
    for z, diff in diffs.items():
        coeff[z] = diff - sum(coeff[s] for s in subsets(z) if s != z)
        if coeff[z]:
            active.update(z)
    ground = max(diffs, key=len)
    direct = {i for i in ground if any(d != diffs[z-{i}] for z, d in diffs.items() if i in z)}
    assert active == direct
    return active


def real(pdf, rmd):
    src = [""] + checked(rmd, 0).read_text(encoding="utf-8").splitlines()
    ops, chosen = contrasts(src, 1519, 1530, 1613)
    # 只复核已指定语法。保留同一次布局中选中的对象及直接去向。
    a, b, c = chosen
    assert [src[i].split("=")[0].strip() for i in [1519, 1522, 1528]] == chosen
    assert ops[c] == (a, b)
    assert all(ops[z] == (f"M_{w}_Good", f"M_{w}_Neutral")
               for z, w in [(a, "Self"), (b, "Other")])
    assert src[1535].strip() == "df_exp4a_m1_plot_rt_diff<- df_exp4a_m1_plot_rt_diff_wide %>%"
    assert "pivot_longer(cols = diff_GN_S_RT_M:diff_diff_BN_SO" in src[1536]
    assert src[1541].strip() == "p_exp4a_rt_diff_val <- df_exp4a_m1_plot_rt_diff %>%"
    patterns = [re.search(r"str_detect\(term_diff, '([^']+)'\)", src[i])[1] for i in (1542, 1546)]
    assert "!str_detect" not in src[1542] and "!str_detect" in src[1546]
    keep = [col for col in ops if re.search(patterns[0], col) and not re.search(patterns[1], col)]
    assert keep == [a, b]
    assert 'grepl("_S", term_diff) ~ "Self"' in src[1543]
    assert 'grepl("_O", term_diff) ~"Other"' in src[1544]
    assert 'levels = c("Self", "Other")' in src[1545] and "~ Identity, nrow = 1" in src[1569]
    assert src[1927].split("+")[4].strip() == "p_exp4a_rt_diff_val"
    assert src[1923:1926] == ['design <- "', '  1234', '  5678']
    with fitz.open(checked(pdf, 1)) as doc:
        p, r = [" ".join(normalize("NFKC", doc[n-1].get_text()).split()) for n in (22, 24)]
    assert "The difference between these 436 effects" in p
    assert "Self Other" in r and "Valence effect (RTs) Good vs. Neutral E" in r
    assert "when self (left) and other (right)" in r
    print("差式输入、分图候选、汇总列", ops[c], keep, chosen)
    # 下面是人为规定的复核任务，不给文章计三项工作。
    # x 是自己分栏，y 是他人分栏，z 是两列直接作差。只禁止重用中间量。
    used = {'x': {a}, 'y': {b}, 'z': set(ops[c])}
    bad = [set(s) for s in combinations(used, 2) if set.intersection(*(used[i] for i in s))]
    domain = frozenset(used)
    diff = contrast(domain, domain, domain-{'x'}, bad)
    assert affected(diff) == domain
    assert [diff[frozenset(v)] for v in ('x', 'xz', 'xzy')] == [1, 0, 1]
    print("只开 x、再开 z、又开 y，条数净差", [diff[frozenset(v)] for v in ('x', 'xz', 'xzy')])
    # 两侧只报不同材料，均能按同一个证据清单合成。y 是共同备件。
    need = {'x': {'u', 'l'}, 'y': {'v', 'r'}, 'z': {'u', 'v', 'j'}}
    base = {'u', 'v', 'j'}
    a1, b1 = base | {'l', 'r'}, base | {'r'}

    def score(package, usable):
        return packing({key for key, req in need.items() if req <= package & usable}, bad)

    all_fields = frozenset(a1 | b1)
    ds = {z: score(a1, z)-score(b1, z) for z in subsets(all_fields)}
    assert affected(ds) == all_fields
    assert ds[all_fields] == 1 and ds[all_fields-{'r'}] == 0
    # 仅在字段可以独立通过时，只看一边能拿出的组。
    for x, y in ((a1, b1), (b1, a1)):
        plans = [(s, frozenset().union(*(need[i] for i in s))) for s in subsets(domain)
                 if packing(s, bad) == len(s)]
        mx = max(len(s)-score(y, req) for s, req in plans if req <= x)
        assert mx == max(score(x, z)-score(y, z) for z in subsets(all_fields))
    print("五个材料字段，全部有效和缺共同右栏时的净差", ds[all_fields], ds[all_fields-{'r'}])


def conditions():
    # 两两冲突的任意长路径可把最后一项的影响传回起点。只核至五项。
    for n in range(1, 6):
        a = frozenset(range(n))
        edges = [{i, i+1} for i in range(n-1)]
        diff = contrast(a, a, a-{0}, edges)
        assert affected(diff) == a and diff[a] == n % 2
    # 只有 x 独有。两端通过相交三元冲突连通，末项 y 却无影响。
    a = frozenset("xabcy")
    edges = list(map(set, ("xab", "bcy", "abc")))
    diff = contrast(a, a, a-{"x"}, edges)
    assert affected(diff) == a-{"y"}
    assert all(d == int('x' in s and not (set('ab') <= s and 'c' not in s)) for s, d in diff.items())
    assert affected(contrast(a, a, a-{"x"}, edges[:2])) == a
    print("三项冲突反例，32 种资格下影响净差的项", sorted(affected(diff)))
    # 不相容的可选证明。两读法至少能交一件，交集却没有任何一件。
    worlds = [frozenset('ja'), frozenset('jb')]
    ways = [frozenset('a'), frozenset('b')]
    assert all(any(t <= s for t in ways) for s in worlds)
    assert not any(t <= set.intersection(*map(set, worlds)) for t in ways)


if __name__ == "__main__":
    if len(argv) != 3 or not __debug__:
        raise SystemExit(__doc__)
    real(*map(Path, argv[1:]))
    conditions()
    print("OK")
