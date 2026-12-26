"""从 d05 原文表 8–11 的分维度均值、样本 SD 与 t 值反推题分总和的必要条件。

运行 python -B edu_moments.py --make 首次生成题分约束.json。
运行 python -B edu_moments.py --check 只读复核。仅用标准库，不读取补件。
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import ceil, floor
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / '材料' / 'd05' / 'full.txt'
OUT = ROOT / '题分约束.json'
SHA = '51af6092354052d63d53987b270bd8d8e24c0296b28c6413302cfe7aac78633a'
N = 35
GROUPS = ['实验前', '实验后', '对照前', '对照后']
# 每个表号配一对组索引。前两表按实验减对照，后两表按前测减后测。
EDGES = {8: (0, 2), 9: (1, 3), 10: (2, 3), 11: (0, 1)}
LABELS = ['Integrative', 'Instrumental', 'Autonomous learning', 'Intrinsic']


def source():
    data = SOURCE.read_bytes()
    assert sha256(data).hexdigest() == SHA
    rows = dict(line.split('\t', 1) for line in data.decode().splitlines() if '\t' in line)
    assert 'each consisting of 35 students' in rows['P35']
    assert '16 items in the form of a 5-point Likert scale' in rows['P38']
    assert all(k in rows['P77'] for k in ['independent sample', 'paired sample'])
    # P43 按自主、工具、融合、内在列题。表 8–11 用另一行序。
    paragraphs = rows['P43'].split('. ')
    items = {}
    for name, sentence in zip([LABELS[i] for i in (2, 1, 0, 3)], paragraphs[1:]):
        assert name.lower() in sentence
        items[name] = sorted(map(int, re.findall(r'Q(\d+)', sentence)))
    assert sorted(sum(items.values(), [])) == list(range(1, 17))
    return rows, items


def read_dimension(rows, name):
    r = 2 + 2 * LABELS.index(name)
    printed, tests = [None] * 4, {}
    for table, ids in EDGES.items():
        def cells(i):
            return dict(c.split('=', 1) for c in rows[f'T{table}R{i}'].split(' | '))
        h, a, b = cells(1), cells(r), cells(r + 1)
        assert [h[str(j)] for j in range(3, 7)] == ['Sample size', 'Mean', 'SD', 't']
        labels = ['Experimental', 'Control'] if table < 10 else ['Pre-test', 'Post-test']
        assert a['1x2'] == name and [a['2'], b['2']] == labels
        for g, c in zip(ids, (a, b)):
            pair = (c['4'], c['5'])
            assert int(c['3']) == N and all(re.fullmatch(r'\d+\.\d{2}', z) for z in pair)
            assert printed[g] in (None, pair)  # 配对表重复的均值和 SD 不重复计证据
            printed[g] = pair
        tests[table] = a['6x2']
        assert re.fullmatch(r'-?\d+\.\d{3}', tests[table])
    return r, printed, tests


def band(s):
    half = F(1, 2 * 10**len(s.split('.')[1]))
    return F(s) - half, F(s) + half


def states(pair, m, closed):
    """个人该维 m 题的整数和为 z。返回 (Σz, Σz²) 候选，不生成个人作答。"""
    lo, hi = band(pair[0])
    a, b = band(pair[1])
    assert a > 0
    ans = []
    for s in range(max(N*m, ceil(lo*N*m)), min(N*5*m, floor(hi*N*m)) + 1):
        if not closed and s == hi*N*m:
            continue
        # 样本方差 = (Q - S²/N) / ((N-1)m²)，均值与 SD 为正。
        qlo, qhi = (F(s*s, N) + (N-1)*m*m*v*v for v in (a, b))
        # 固定总和时，整数值尽量接近使平方和最小，尽量移到两端使之最大。
        u, v = divmod(s, N)
        qmin = (N-v)*u*u + v*(u+1)**2
        k, rem = divmod(s-N*m, 4*m)
        qmax = N*m*m + 24*m*m*k + (m+rem)**2 - m*m
        for q in range(max(qmin, ceil(qlo)), min(qmax, floor(qhi)) + 1):
            if (q-s) % 2 == 0 and (closed or q < qhi):
                ans.append((s, q))
    return ans


def allowed_t(diff, denom, printed, closed):
    """只比较带符号的 t 和印数的符号，再比较有理数平方。"""
    if denom <= 0:
        return False
    if diff == 0:
        return F(printed) == 0
    if diff * F(printed) < 0:
        return False
    lo, hi = band(printed.lstrip('-'))
    t2 = F((N-1)*diff*diff, denom)
    return max(0, lo)**2 <= t2 and (t2 < hi*hi or closed and t2 == hi*hi)


def paired_options(s, u, m, printed, closed):
    """配对差平方和 D。配对 t 均非零，反解 t² 的区间后再精确检查端点。"""
    lo, hi = band(printed.lstrip('-'))
    assert lo > 0
    diff = s - u
    low, high = ((diff*diff + (N-1)*diff*diff / v**2) / N for v in (hi, lo))
    return [d for d in range(ceil(low), min(floor(high), N*(4*m)**2) + 1)
            if (d-diff) % 2 == 0 and allowed_t(diff, N*d-diff**2, printed, closed)]


def relations(domain, m, tests, closed):
    """记录每张表允许的两组矩。配对时另查由 D 反解的协方差是否越界。"""
    edges = {}
    for table, (i, j) in EDGES.items():
        ok = set()
        ds = {}
        for left, right in product(domain[i], domain[j]):
            (s, q), (u, v) = left, right
            if table < 10:
                if allowed_t(s-u, N*(q+v)-s*s-u*u, tests[table], closed):
                    ok.add((left, right))
            else:
                if (s, u) not in ds:
                    ds[s, u] = paired_options(s, u, m, tests[table], closed)
                for d in ds[s, u]:
                    if (q+v-d) % 2:
                        continue
                    cross = (q+v-d)//2
                    if (N*cross-s*u)**2 <= (N*q-s*s)*(N*v-u*u):
                        ok.add((left, right))
                        break
        edges[table] = ok
    return edges


def survivors(domain, edges, omit=None):
    """四张表共用每组同一 (S,Q)，投影前先联查，不能各自挑不同 Q。"""
    pairs = {t: ok if t != omit else set(product(*(domain[g] for g in EDGES[t])))
             for t, ok in edges.items()}
    hits = set()
    for (a, c), (b, d) in product(pairs[8], pairs[9]):
        if (a, b) in pairs[11] and (c, d) in pairs[10]:
            hits.add((a[0], b[0], c[0], d[0]))
    return sorted(hits)


def proof(domain, printed):
    """仅用 T9R6–7。给出每对后测总和下的 Q 和所需区间与交集。"""
    lo, hi = band(printed)
    assert lo > 0
    out = []
    for s, u in sorted({(a[0], b[0]) for a, b in product(domain[1], domain[3])}):
        assert s > u
        bounds = [(s*s + u*u + (N-1)*(s-u)**2 / v**2) / N for v in (hi, lo)]
        integers = list(range(floor(bounds[0])+1, floor(bounds[1])+1))
        parity = [h for h in integers if (h-s-u) % 2 == 0]
        sums = {q+v for (a, q), (b, v) in product(domain[1], domain[3]) if (a, b) == (s, u)}
        keep = sorted(sums.intersection(parity))
        assert keep == sorted(h for h in sums
                              if allowed_t(s-u, N*h-s*s-u*u, printed, False))
        out.append({'后测总和_实验对照': [s, u], 'SD和整数条件允许的H': sorted(sums),
                    't要求的左开右闭区间': list(map(str, bounds)), '区间内整数': integers,
                    '与两组总和之和同奇偶的区间内整数': parity, '交集': keep})
    return out


def analyze(rows, items, closed):
    detail = {}
    for name in LABELS:
        m = len(items[name])
        r, printed, tests = read_dimension(rows, name)
        domain = [states(pair, m, closed) for pair in printed]
        edges = relations(domain, m, tests, closed)
        kept = survivors(domain, edges)
        entry = {
            '题号': items[name], '各表行号': [r, r+1], '均值和SD': printed,
            '均值和SD允许的S': [sorted({s for s, q in d}) for d in domain],
            '单表过滤': {
                f'T{t}R{r}': {'t': tests[t],
                             '保留的两组S': sorted({(a[0], b[0]) for a, b in ok})}
                for t, ok in edges.items()},
            '联查保留的四组S': kept,
        }
        if not closed:
            entry['各去一个t后联查保留的四组S'] = {
                f'T{t}R{r}': survivors(domain, edges, omit=t) for t in EDGES}
            if name == 'Autonomous learning':
                entry['表9自主学习排除过程'] = proof(domain, tests[9])
        detail[name] = entry
    return detail


def summarize(detail):
    four = [detail[k]['联查保留的四组S'] for k in LABELS]
    if not all(len(v) == 1 for v in four):
        return {'每维都只剩一个候选': False}
    sums = list(zip(*(v[0] for v in four)))
    sizes = [len(detail[k]['题号']) for k in LABELS]
    # 先前手算仅作事后比对，不用于生成候选或筛选。
    prior = [(300, 368, 594, 289), (371, 468, 807, 376),
             (307, 368, 571, 308), (312, 381, 587, 310)]
    return {
        '每维都只剩一个候选': True,
        '逐组四维题分总和': sums,
        '与手算相同': sums == prior,
        '按维度等权时的总均值': [str(sum(F(s, m*N) for s, m in zip(row, sizes))/4)
                                 for row in sums],
        '按题等权时的总均值': [str(F(sum(row), N*sum(sizes))) for row in sums],
        '内在动机均值': [str(F(row[3], N*sizes[3])) for row in sums],
    }


def calculate():
    rows, items = source()
    default = analyze(rows, items, False)
    relaxed = analyze(rows, items, True)
    assert all(set(default[k]['联查保留的四组S']) <= set(relaxed[k]['联查保留的四组S'])
               for k in LABELS)
    return {
        '原文': '材料/d05/full.txt', 'SHA256': SHA,
        '对象': '翻转课堂研究。只用 P35、P38、P43、P77 与表 8–11 的四个动机维度。'
                '不使用总分行、显著性、效应量或补充数据。',
        '每组人数n': N, '四组顺序': GROUPS, '四维顺序': LABELS,
        '表内两组顺序': {f'T{t}': [GROUPS[i], GROUPS[j]] for t, (i,j) in EDGES.items()},
        '口径': [
            '每人完整作答。每题整数 1 到 5，维内 m 题等权，以题分和 z 除以 m 计个人分。'
            '本程序反推每组每维全部题分的总和 S，不反推个人答卷。',
            '主算按最近值舍入，正负中点均远离零。均值与样本 SD 保留两位，'
            '如 2.86 对应 [2.855,2.865)。t 保留三位，如 −0.386 对应 (−0.3865,−0.3855]。'
            '宽松复算允许两端中点，所有判定使用有理数。',
            '令 Q=Σz²。均值为 S/(nm)，样本方差为 (nQ−S²)/(n(n−1)m²)。'
            'Q 是整数，与 S 同奇偶。固定 S 时尽量均分给出最小 Q，尽量移到两端给出最大 Q。',
            '表 8、9 比较同一时点实验减对照。t²=(n−1)(S₁−S₂)²/[n(Q₁+Q₂)−S₁²−S₂²]。'
            '两组等人数时合并方差法与 Welch 的 t 点值相同。',
            '表 10、11 比较同一班前测减后测。D 为个人前后题分和之差的平方和，'
            '须为整数且与 S₁−S₂ 同奇偶。t²=(n−1)(S₁−S₂)²/[nD−(S₁−S₂)²]。'
            '交叉乘积和 (Q₁+Q₂−D)/2 须为整数，中心化后满足柯西不等式。'
            '两种检验均先查符号、排除零分母，再比较平方。',
            '每次去掉一个 t 只去该检验约束，保留其余印数和同组共用的 S、Q。'
            '表 9 自主学习示例令 H=Q实验+Q对照。由正 t 的印数区间反解 H，'
            '与样本 SD 和整数奇偶约束允许的 H 相交。空交集排除该对 S。',
        ],
        '边界': '只查必要条件，不声称保留的矩都有整数作答实现。若假设成立且原表可实现，'
                '只剩一项时该项为必需值。两种总均值各自依赖所列的加权假设，无法由此认定实际算法。',
        '主算摘要': summarize(default), '双端中点摘要': summarize(relaxed),
        '主算': default, '双端中点复算': relaxed,
    }


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['--make'], ['--check']):
        raise SystemExit('python -B edu_moments.py --make | --check')
    result = calculate()
    data = (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode()
    if sys.argv[1] == '--make':
        with OUT.open('xb') as f:
            f.write(data)
    assert OUT.read_bytes().replace(b'\r\n', b'\n') == data
    print(sys.argv[1], result['主算摘要'])
