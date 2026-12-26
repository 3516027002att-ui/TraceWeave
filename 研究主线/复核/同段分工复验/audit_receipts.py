"""从匿名提交和三张主评分表复算。只用标准库，无模型、无网络、不写文件。"""
from ast import literal_eval
from collections import Counter
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from struct import iter_unpack
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
METHODS = ('b_T', 'b_Tqwen0', 'b_Tqwen12')
EPS = 1e-8


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8-sig'))


def check_digest(path, expected):
    digest = sha256()
    with (ROOT / path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            digest.update(block)
    assert digest.hexdigest() == expected, path


def receipts():
    # 明列核对的目录。核到缓存清单本身不等于重算缓存。
    times = {}
    for n in ('读数登记', '材料封存', '输入封存', '阅读登记', '盲读齐备', '全体提议封存',
              '同文修订齐备', '提议齐备', '核验前总封存', '指派核算前', '指派核算封存'):
        manifest = read(n + '.json')
        for file, expected in manifest['files'].items():
            check_digest(file, expected)
        times[n] = datetime.fromisoformat(manifest['when'])
    assert list(times.values()) == sorted(times.values())
    assert {'地址.json', 'answers.json'} <= read('材料封存.json')['files'].keys()
    assert '全体提议/combined.npz' in read('全体提议封存.json')['files']
    assert {'全体提议封存.json', '盲读齐备.json', '输入封存.json'} <= read('提议齐备.json')['files'].keys()
    assert '提议齐备.json' in read('核验前总封存.json')['files']
    assert {'提议齐备.json', '原件逐处.json'} <= read('指派核算前.json')['files'].keys()
    totals = []
    for stem, start in (('原位', '词片前向'), ('移位', '移位前向')):
        runs = [read(x + '/guard.json') for x in (start, stem + '续算', stem + '续接')]
        assert [x['exit'] for x in runs] == [1, 1, 0]
        assert all(x['reason'] == 'reserve' and x['min_mib'] < 2700 for x in runs[:2])
        assert runs[-1]['min_mib'] >= 2700
        total = math.fsum(x['seconds'] for x in runs)
        assert abs(total - read(stem + '续接检验.json')['total_guard_seconds']) < 1e-6
        totals.append(round(total, 3))
    print('核过的清单', len(times), '两组看守累计秒', totals)


def matrix(z, name, rows, cols):
    # 只支持本次封存的 C 顺序、双精度、小端 NPY 1.0。
    with z.open(name + '.npy') as stream:
        assert stream.read(8) == b'\x93NUMPY\x01\x00'
        meta = literal_eval(stream.read(int.from_bytes(stream.read(2), 'little')).decode('ascii'))
        assert meta == dict(descr='<f8', fortran_order=False, shape=(rows, cols))
        values = [v for v, in iter_unpack('<d', stream.read())]
    assert len(values) == rows * cols and all(map(math.isfinite, values))
    return [values[i:i+cols] for i in range(0, len(values), cols)]


def article(archive, code, record, doc, outputs, errors, wrong, group):
    slots, m = record['slots'], record['m']
    choices = read(f'逐处阅读/{code}/result.json')
    receipt = read(f'逐处阅读/{code}/run.json')
    assert (receipt['provider'], receipt['endpoint'], receipt['model'], receipt['exit']) == (
        'opencode-free', 'https://opencode.ai/inference/go/v1', 'deepseek-v4.1-flash', 0)
    assert len(choices) == len(slots)
    assert [q['f'] for q in choices] == [t['choice'] for t in outputs[code]]
    true = [x['j'] for x in slots]
    chosen = [x['f'] for x in choices]
    assert all(0 <= x < m for x in true + chosen)
    seen = Counter()
    for i, (x, y) in enumerate(zip(slots, choices, strict=True)):
        p = x['p']
        assert (p, seen[p]) == (y['p'], y['i'])
        assert doc['paragraphs'][p]['targets'][seen[p]] == doc['objects'][true[i]]['id']
        seen[p] += 1
        if true[i] != chosen[i]:
            wrong.add((code, i))
    pairs = []
    for i, j in combinations(range(len(slots)), 2):
        a, b = slots[i], slots[j]
        if a['p'] != b['p']:
            continue
        same = true[i] == true[j]
        predicted_same = chosen[i] == chosen[j]
        eligible = b['at'] - a['at'] >= 8 and not a['risk'] and not b['risk']
        label = ('same_' if same else 'different_') + ('eligible' if eligible else 'rest')
        group[label, 'pairs'] += 1
        group[label, 'reader_same'] += int(predicted_same)
        group[label, 'reader_both'] += int(chosen[i] == true[i] and chosen[j] == true[j])
        if same != predicted_same:
            errors.append((code, a['p'], i, j, same, tuple(h for h in (i, j) if true[h] != chosen[h])))
        if eligible and not same:
            pairs.append((i, j))
    assert pairs
    stats = {}
    for method in METHODS:
        table = matrix(archive, f'{code}_{method}', len(slots), m)
        ranks = [sorted(range(m), key=lambda c: -row[c]) for row in table]
        correct = [order[0] == v for order, v in zip(ranks, true, strict=True)]
        counts = Counter(top=sum(correct), three=sum(v in row[:3] for row, v in zip(ranks, true, strict=True)))
        for i, j in pairs:
            a, b = true[i], true[j]
            diff = math.fsum((table[i][a], table[j][b], -table[i][b], -table[j][a]))
            counts['win' if diff > EPS else 'loss' if diff < -EPS else 'tie'] += 1
            counts['both'] += int(correct[i] and correct[j])
        stats[method] = (counts, Fraction(2*counts['win']+counts['tie'], 2*len(pairs)))
    return stats, receipt['seconds']


def main():
    receipts()
    ans, inputs = read('answers.json'), read('原件逐处.json')
    ranks = read('盲读位置.json')
    assert list(ans) == list(inputs) == list(ranks) == read('阅读安排.json')['codes']
    errors, wrong, group, reports, seconds = [], set(), Counter(), {}, []
    with ZipFile(ROOT / '全体提议/combined.npz') as archive:
        for code, record in ans.items():
            reports[code], duration = article(archive, code, record, inputs[code], ranks, errors, wrong, group)
            seconds.append(duration)
    recorded = read('同段全部配对.json')['groups']
    for label, info in recorded.items():
        for key in ('pairs', 'reader_same', 'reader_both'):
            assert info[key] == group[label, key]
    n = sum(len(d['slots']) for d in ans.values())
    print('篇、标记、按地址答对、累计会话秒', len(ans), n, n-len(wrong), round(math.fsum(seconds), 3))
    print('四组', {k: [group[k, a] for a in ('pairs','reader_same','reader_both')] for k in recorded})
    scores = read('分组结果.json')
    assert (len(ans), n, n-len(wrong), group['different_eligible','reader_both']) == (
        scores['n'], scores['reader']['n'], scores['reader']['top'], scores['reader']['both'])
    for name in METHODS:
        ref = scores['methods'][name]
        counts = sum((x[name][0] for x in reports.values()), Counter())
        per = {k: result[name][1] for k, result in reports.items()}
        assert all(per[k] == Fraction(ref['pairs']['per'][k]) for k in per)
        assert [counts['win'], counts['tie'], counts['loss']] == ref['pairs']['order']
        assert counts['both'] == ref['pairs']['both']
        assert [counts['top'], counts['three']] == [ref['single']['top'], ref['single']['three']]
        avg = float(sum(per.values()) / len(per))
        assert abs(avg-ref['pairs']['macro']) < 1e-12
        print(name, dict(counts), f'{avg:.4%}')
    discrepancies = {(k, i) for k, _, _, _, _, indices in errors for i in indices}
    assert discrepancies <= wrong
    print('同源拆开、异源合并、篇数、段数、涉及的不同错误位置',
          sum(x[4] for x in errors), sum(not x[4] for x in errors),
          len({x[0] for x in errors}), len({x[:2] for x in errors}), len(discrepancies))
    for row in errors:
        print(*row)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['--check']
    main()
