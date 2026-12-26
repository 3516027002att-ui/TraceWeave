"""外刊 B 评分。研究端在盲提议封存后调用 score(p, blind, m, write)。

复用同目录上一级旧评分程序的建组、交叉投影及配对重采样。旧程序在独立的
模块实例执行，其他任务的导入、主法、对照和输出均不改动。
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import hashlib
import json
import math
import re
from types import ModuleType


SOURCE = Path(__file__).resolve()
OLD = SOURCE.parent.parent/'score_b.py'
B = ModuleType('_external_b_rules')
B.__file__ = str(OLD)
old_source = OLD.read_bytes()
exec(compile(old_source, str(OLD), 'exec'), B.__dict__)
OLD_HASH = hashlib.sha256(old_source).hexdigest()
SOFT = ('softtext', 'softnative', 'softhidden', 'soft12', 'softend')
ORIGINAL = B.METHODS
METHODS = B.METHODS = ORIGINAL+SOFT
TEXT = B.TEXT = B.TEXT+SOFT[:2]
MAIN = B.MAIN = 'softhidden'
MIN_PAPERS = B.MIN_PAPERS = 20
EPS = 1e-8
require = B.require
OPTIONS = ('all', 'grade', 'link12', 'linkend')
DIMENSIONS = ('item', 'group', 'paper')
OUTCOMES = ('zero', 'unchanged', 'changed_neutral', 'gain', 'loss', 'abstain')


def valid_score(x):
    return type(x) in (int, float) and math.isfinite(x)


def decide(scores, ids, mentions):
    """同一编号多次提及只按最高分。编号间并列即放弃，判定由 linked 提供。"""
    require(isinstance(scores, list), '分数必须是列表')
    seen, maxima = set(), {}
    for entry in scores:
        require(isinstance(entry, list) and len(entry) == 2, '每条应为提及下标和分数')
        i, value = entry
        require(type(i) is int and i in ids and i not in seen, '提及下标越界、跨行或重复')
        require(valid_score(value), '需要有限分数')
        seen.add(i)
        code = mentions[i]['h']
        maxima[code] = max(value, maxima.get(code, -math.inf))
    require(seen == ids, '未覆盖同一行所有编号提及')
    if not maxima:
        return [None, None], []
    top = max(maxima.values())
    winners = sorted(k for k, v in maxima.items() if top-v <= EPS)
    if len(winners) != 1:
        return [None, None], winners
    code = winners[0]
    ys = {mentions[i]['decisions']['linked'][0] for i in ids if mentions[i]['h'] == code}
    require(len(ys) == 1, '同一行同一编号的 linked 决定不一致')
    return [code, next(iter(ys))], winners


def mention_map(text, mentions):
    by_line, expected, labels = defaultdict(set), {}, {}
    for line in re.finditer(r'[^\n]+', text):
        a, b = line.span()
        for m in B.H.finditer(text, a, b):
            if not B.SUB.match(text[m.end():b]):
                expected[m.span()] = (m[1], [a, b])
    for i, m in enumerate(mentions):
        s = B.span(m['span'], text)
        require(expected.pop(s, None) == (m['h'], m['line']), '提及地址、编号或行界不一致')
        y = m['decisions']['linked'][0]
        require(y is None or type(y) is int and y in (-1, 1), '无效的 linked 符号')
        start = m['line'][0]
        require(labels.setdefault((start, m['h']), y) == y, '同行同号的 linked 判断不一致')
        by_line[start].add(i)
    require(not expected, '原文明写编号未纳入候选')
    return by_line


def old_pool(candidates, layer):
    """按原法先去掉整包缺读，再比较词法等级。"""
    ids = [i for i, row in candidates.items() if layer is None or row[layer] is not None]
    if not ids:
        return []
    grade = min(candidates[i]['grade'] for i in ids)
    return sorted(i for i in ids if candidates[i]['grade'] == grade)


def check_old(row, cluster, mentions, ids):
    raw = cluster['candidates']
    candidates = {int(i): v for i, v in raw.items()}
    require(len(candidates) == len(raw) and set(candidates) == ids, '旧排序候选覆盖不一致')
    for entry in candidates.values():
        require(isinstance(entry['grade'], list) and all(valid_score(x) for x in entry['grade']),
                '原排序等级不合法')
        require(valid_score(entry['distance']) and all(
            entry[k] is None or valid_score(entry[k]) for k in ('12', 'end')), '原距离或层分数不合法')
    pools = {'all': sorted(ids)}
    for method, layer, name in (('linked', None, 'grade'), ('link12', '12', 'link12'),
                                ('linkend', 'end', 'linkend')):
        pool = pools[name] = old_pool(candidates, layer)
        # 用原计分规则独立重放旧法，验证上限所用候选与实际选择一致。
        scores = [[i, -candidates[i]['distance'] if layer is None else candidates[i][layer]]
                  for i in pool]
        expected, _ = decide(scores, set(pool), mentions)
        require(expected == row['picks'][method], f'{method} 未按旧规则选择')
    return pools


def audit(data, text):
    """不读私图。按自然行核对同段提及全集与五法分数。"""
    mentions, rows, clusters = data['mentions'], data['rows'], data['clusters']
    lines = mention_map(text, mentions)
    seen = set()
    for cluster_id, cluster in enumerate(clusters):
        for j in cluster['members']:
            require(type(j) is int and 0 <= j < len(rows) and j not in seen
                    and rows[j]['cluster'] == cluster_id, '数值包下标重复或不一致')
            seen.add(j)
    require(seen == set(range(len(rows))), '数值包有遗漏')
    result = []
    number_spans = {m.span() for m in B.NUM.finditer(text)}
    for j, row in enumerate(rows):
        pos = B.span(row['span'], text)
        require(pos in number_spans, '提议未对齐原文小数')
        number_spans.remove(pos)
        start = text.rfind('\n', 0, pos[0])+1
        ids = lines[start]
        c = row['cluster']
        require(type(c) is int and 0 <= c < len(clusters), '包下标无效')
        pools = check_old(row, clusters[c], mentions, ids)
        labels = {mentions[i]['h']: mentions[i]['decisions']['linked'][0] for i in sorted(ids)}
        require(set(row['scores']) == set(SOFT), '新增方法的分数字段不全')
        ties = {}
        for method in SOFT:
            expected, winners = decide(row['scores'][method], ids, mentions)
            require(expected == row['picks'][method], f'{method} 选择与最高分或 linked 判断不一致')
            if len(winners) > 1:
                ties[method] = winners
        codes = {name: sorted({mentions[i]['h'] for i in pool}) for name, pool in pools.items()}
        result.append(dict(pack=c, addresses=pools, codes=codes, linked=labels, ties=ties))
    return result, sorted(number_spans)


def attach(doc, checked):
    for paragraph in doc['paragraphs']:
        for x in paragraph['items']:
            x['options'] = (checked[x['row']] if x['row'] is not None else
                            dict(pack=None, addresses={k: [] for k in OPTIONS},
                                 codes={k: [] for k in OPTIONS}, linked={}, ties={}))
    for x in doc['extra']:
        x['options'] = checked[x['row']]


def package(doi, group, x, rule):
    if rule == 'all' or x['options']['pack'] is None:
        return ('single', x['key'])
    # 包号只在本窗口内有意义。相同 DOI 下不同窗口不能共享包号。
    return ('pack', doi, group.rsplit(':', 1)[0], x['options']['pack'])


def hierarchy(groups, good_items, blocked=()):
    """正确项集合 → 全中段集合 → 所有纳入段全中的 DOI 集合。"""
    per_paper = defaultdict(list)
    full, blocked = set(), set(blocked)
    for doi, key, rows in groups:
        per_paper[doi].append(key)
        if key not in blocked and all(x['key'] in good_items for x in rows):
            full.add(key)
    papers = {doi for doi, keys in per_paper.items() if all(k in full for k in keys)}
    return dict(item=sorted(good_items), group=sorted(full), paper=sorted(papers),
                counts=dict(item=len(good_items), group=len(full), paper=len(papers)),
                macro=mean(sum(k in full for k in keys)/len(keys) for keys in per_paper.values())
                if per_paper else None)


def ceiling(groups, rule, triple):
    reachable, packs = set(), defaultdict(list)
    for doi, key, rows in groups:
        for x in rows:
            opts = x['options']
            ok = x['visible'] and x['h'] in opts['codes'][rule]
            if ok and (not triple or opts['linked'][x['h']] == x['y']):
                reachable.add(x['key'])
            packs[package(doi, key, x, rule)].append((key, x))
    clashes, blocked = [], set()
    max_hits = 0
    for members in packs.values():
        group_keys = {k for k, _ in members}
        require(len(group_keys) == 1, '同一原文行的数值包跨越正文段')
        names = Counter(x['h'] for _, x in members if x['key'] in reachable)
        max_hits += max(names.values(), default=0)
        if len({x['h'] for _, x in members}) > 1:
            blocked.update(group_keys)
            clashes.append([x['key'] for _, x in members])
    a = hierarchy(groups, reachable, blocked)
    a.update(pack_conflicts=clashes, max_joint_hits=max_hits,
             independent_groups=hierarchy(groups, reachable)['group'])
    return a


def outcome(rows, main, ref, rule, metric):
    idx = 0 if metric == 'id' else 2
    n = 1 if idx == 0 else 2
    before = [x['picks'][ref][:n] for x in rows]
    after = [x['picks'][main][:n] for x in rows]
    from_ok = all(x['correct'][ref][idx] for x in rows)
    to_ok = all(x['correct'][main][idx] for x in rows)
    space = any(len(x['options']['codes'][rule]) > 1 for x in rows)
    incomplete = any(None in pair for pair in after)
    changed = before != after
    if incomplete:
        category = 'abstain'
    elif not space:
        category = 'zero'
    elif not changed:
        category = 'unchanged'
    elif to_ok == from_ok:
        category = 'changed_neutral'
    else:
        category = 'gain' if to_ok else 'loss'
    return category, space, changed, from_ok, to_ok


def transitions(groups, main, ref, rule, metric):
    units = {level: [] for level in DIMENSIONS}
    by_paper = defaultdict(list)
    for doi, group, rows in groups:
        units['item'].extend((x['key'], [x]) for x in rows)
        units['group'].append((group, rows))
        by_paper[doi].extend(rows)
    units['paper'] = sorted(by_paper.items())
    report = {}
    for level, objects in units.items():
        sets = {k: [] for k in OUTCOMES+('no_space', 'changed', 'plus', 'minus')}
        for key, rows in objects:
            cat, space, changed, before, after = outcome(rows, main, ref, rule, metric)
            sets[cat].append(key)
            if not space:
                sets['no_space'].append(key)
            if changed:
                sets['changed'].append(key)
            if before != after:
                sets['plus' if after else 'minus'].append(key)
        require(sum(len(sets[k]) for k in OUTCOMES) == len(objects), '状态分解未覆盖全部对象')
        report[level] = dict(counts={k: len(v) for k, v in sets.items()},
                             keys={k: sorted(v) for k, v in sets.items()})
    return report


def diagnose(groups, report):
    actual, upper, changes = {}, {}, {}
    for metric, index in (('id', 0), ('triple', 2)):
        actual[metric] = {}
        upper[metric] = {rule: ceiling(groups, rule, metric == 'triple') for rule in OPTIONS}
        for m in METHODS:
            correct = {x['key'] for _, _, rows in groups for x in rows if x['correct'][m][index]}
            a = actual[metric][m] = hierarchy(groups, correct)
            scores = report['projections']['id'] if metric == 'id' else report
            require(a['counts']['item'] == scores['hits'][m] and a['counts']['group'] == scores['full'][m]
                    and a['macro'] == scores['macro'][m], '正确集合与旧计分器不一致')
            rule = ('all' if m in SOFT else 'grade' if m == 'linked'
                    else m if m in ('link12', 'linkend') else None)
            if rule:
                ceiling_ = upper[metric][rule]
                require(all(set(a[k]) <= set(ceiling_[k]) for k in DIMENSIONS)
                        and len(correct) <= ceiling_['max_joint_hits'], '实际集合超过可选上限')
        pairs = [(MAIN, m, 'all') for m in ('linked', 'softtext', 'softnative')]
        if report['best'] and report['best'] not in ('linked', 'softtext', 'softnative'):
            pairs.append((MAIN, report['best'], 'all'))
        pairs += [('link12', 'linked', 'link12'), ('linkend', 'linked', 'linkend')]
        changes[metric] = {f'{a}_vs_{b}': transitions(groups, a, b, rule, metric)
                           for a, b, rule in pairs}
    return dict(ceilings=upper, correct=actual, transitions=changes)


NOTES = dict(B.NOTES,
    test='仅主组整段三元全对率按 DOI 配对有放回重采样 20000 次，种子 241224。'
         '每次以当次七种无内部态对照中的最高篇均率为对手，取差的 2.5% 与 97.5% 分位。'
         'meets 仅判本模型达到 20 篇且下界严格大于零。总体主张还要求 qwen 和 dec 同时满足。',
    windows='每一文档键是一个连续窗口。同 DOI 各窗按原段号去重校验，合并所有纳入段后按篇等权。'
            'paper 集合要求同篇所有纳入段均对，区别于主指标先算篇内全对段比例。original 只指 uses 是否列出该段。',
    ranks='同一原文行的全部编号提及逐数评分。按编号取提及最高分，与最高分差不超过 1e-8 视为并列。'
          '不同编号并列则编号和判断均弃权。编号确定后沿用 linked。核对全候选覆盖、有限分数、首选和符号，未重训或重跑前向。',
    ceilings='all 是所有提及可选且各数字独立。grade 是旧法最佳文字等级，link12 与 linkend 先按层读数可见性筛选再取最佳等级。'
             '三元上限固定 linked 判定。item 是各数独立可达集合，independent_groups 暂不限制共用编号。'
             '旧法 group 与 paper 保留同包同选限制，pack_conflicts 列同包不同参考编号，max_joint_hits 为遵守此限制可同时命中的最大项数。'
             '上限按参考答案事后计算，不能作为可实现模型成绩。',
    transitions='变化方向为前法相对后法。id 仅比较编号，triple 比较编号与判断。按优先次序分新法未完整给出、'
                '无两个可选编号、不改选、改选但正确性不变、增、损。no_space、changed、plus、minus 另作重叠计数，'
                '包括弃权造成的增损。组与篇的改选以任一成员变化为准，正确要求全部命中。'
                '旧层相对 linked 的可选范围为该层最低文字等级，新增方法为全候选。',
    limits='仅检验同文两个报告位置的一致性。不给提议补写缺失符号。原方法中的判断范围、跨段省略和排版差异均可能造成失败。'
           '号的提及地址可回查原盲文件，评分不据表行确定同号提及中哪一个才是真实来源。')


def evaluate(graph, plan, get_window):
    """get_window(h) 返回正文和原提议的字节串。调用接口另核验外层封印。"""
    hashes = [doc['hash'] for doc in graph.values()]
    require(plan['order'] == sorted(set(hashes)) or plan['order'] == sorted(hashes), '正文清单不符')
    groups, counts = defaultdict(list), Counter({k: 0 for k in B.STATUS+(
        'blind_rows', 'items', 'paragraphs', 'paragraphs_no_codes', 'items_no_codes',
        'extra_rows', 'missing_row', 'primary_missing_row', 'eligible_nonprimary',
        'primary_items', 'primary_groups', 'linkable', 'missing_id', 'other_paragraph',
        'absent_window', 'no_codes_linkable', 'items_with_outside_id', 'unlisted_items',
        'unlisted_groups', 'missing_decimals', 'soft_scores', 'soft_ties', 'no_candidate')})
    docs, files, index = {}, {}, defaultdict(list)
    seen = set()
    for key, original in graph.items():
        doc = dict(original)
        if doc.get('uses') is None:
            doc.pop('uses', None)
        doi = doc['doi'].strip().casefold()
        index[doi].append(key)
        require(len(index[doi]) <= 4, '同篇超过四窗')
        for paragraph in doc['alignment']['paragraphs']:
            identity = doi, paragraph['p']
            require(identity not in seen, '同篇正文段重复入窗')
            seen.add(identity)
        h = doc['hash']
        require(re.fullmatch(r'[a-f0-9]{64}', h), '正文哈希无效')
        text_raw, raw = get_window(h)
        require(hashlib.sha256(text_raw).hexdigest() == h, '正文封印不一致')
        pin = hashlib.sha256(raw).hexdigest()
        require(files.setdefault(h, pin) == pin, '复用窗口提议不同')
        text = text_raw.decode('utf8')
        data = json.loads(raw)
        predicted = B.proposals(data, text, h)
        options, missing = audit(data, text)
        counts['missing_decimals'] += len(missing)
        counts['soft_scores'] += len(SOFT)*sum(len(x['addresses']['all']) for x in options)
        counts['soft_ties'] += sum(len(x['ties']) for x in options)
        counts['no_candidate'] += sum(not x['codes']['all'] for x in options)
        result = docs[key] = B.document(key, doc, text, predicted, groups, counts)
        result['missing_decimals'] = [list(pos) for pos in missing]
        attach(result, options)
    counts.update(selected=len(graph), papers=len(index), unique_inputs=len(files),
                  multi_window=sum(len(v) > 1 for v in index.values()))
    require(counts['items'] == sum(counts[t] for t in B.STATUS)
            and counts['items']+counts['extra_rows'] == counts['blind_rows']+counts['missing_row']
            and counts['eligible'] == counts['primary_items']+counts['eligible_nonprimary'],
            '数字未全部入账')
    reports = {tag: B.summarize(groups[tag], tag == 'primary') for tag in B.TAGS}
    a = reports['primary']
    for key in ('groups', 'items'):
        require(a[key] == counts['primary_'+key], '主检分母不一致')
        for left, right in (('mixed', 'same'), ('single_value', 'reuse'),
                            ('single_mention', 'repeat_mention')):
            require(a[key] == reports[left][key]+reports[right][key], '分组未穷尽或重复')
    # 主检和全部可见数字分报，后者包含不足两个匹配编号的段落。
    diagnostics = {tag: diagnose(groups[tag], reports[tag]) for tag in ('primary', 'eligible')}
    meets = bool(a['articles'] >= MIN_PAPERS and a[MAIN]['ci'][0] > 0)
    return dict(proposals=files, methods=list(METHODS), text=list(TEXT), main=MAIN, seed=B.SEED,
                draws=B.DRAWS, min_papers=MIN_PAPERS, notes=NOTES, counts=dict(counts),
                windows={d: sorted(keys) for d, keys in index.items()}, docs=docs,
                reports=reports, diagnostics=diagnostics, meets=meets)


def score(p, blind, m, write):
    """只允许独占写入，或独立重算并逐字节核对。"""
    require(isinstance(m, str) and re.fullmatch(r'[A-Za-z0-9_-]+', m), '模型名称不合法')
    require(type(write) is bool, 'write 必须为布尔值')
    p, blind = Path(p), Path(blind)
    target = p/(m+'_b.json')
    if write and target.exists():
        raise FileExistsError(target)
    plan_raw = (p/'plan.json').read_bytes()
    plan = json.loads(plan_raw)
    graph_raw = (p/'private.json').read_bytes()
    graph_pin = hashlib.sha256(graph_raw).hexdigest()
    require(plan['graph'] == graph_pin, '私图封印不符')
    def window(h):
        return (p/'text'/(h+'.txt')).read_bytes(), (blind/(h+'.json')).read_bytes()
    result = evaluate(json.loads(graph_raw), plan, window)
    plan_pin = hashlib.sha256(plan_raw).hexdigest()
    require(B.sha(p/'plan.json') == plan_pin and B.sha(p/'private.json') == graph_pin
            and B.sha(OLD) == OLD_HASH, '评分期间输入或旧程序变化')
    result.update(model=m, scorer=B.sha(SOURCE), previous=OLD_HASH, plan=plan_pin, graph=graph_pin)
    raw = (json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':'))+'\n').encode()
    if write:
        with target.open('xb') as stream:
            stream.write(raw)
    require(target.read_bytes() == raw, '原结果和重算不一致')
    keys = ('articles', 'groups', 'items', 'macro', 'individual', 'full', 'hits', 'best', MAIN)
    return dict(score=hashlib.sha256(raw).hexdigest(), meets=result['meets'], counts=result['counts'],
                primary={k: result['reports']['primary'][k] for k in keys})
