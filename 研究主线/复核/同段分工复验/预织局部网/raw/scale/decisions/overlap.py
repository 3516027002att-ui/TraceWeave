"""Independent XML and sealed-window review. Standard library only, no model access."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import xml.etree.ElementTree as ET

G = Path(__file__).resolve().parent
S = G.parent
D = S.parents[3]
NUM = re.compile(r'(?<![\w.−+\-])[+−-]?[0-9]+\.[0-9]{2,}(?!\w|\.[0-9])')
REF = re.compile(r'(?i)\b(?:Fig(?:ure)?|Table)[.]?[ \t\u00a0\u2009]+[0-9]+(?![0-9A-Za-z])')
WAYS = ('base_prose_first', 'base_table_first')
PINS = {}


def sha(path):
    with path.open('rb') as f:
        return __import__('hashlib').file_digest(f, 'sha256').hexdigest()


def load(name):
    f = S/name
    data = f.read_bytes()
    PINS[name] = sha256(data).hexdigest()
    return json.loads(data)


def identity(q):
    return q['doi'].strip().casefold(), q['path'], q.get('source', q.get('xml'))


def flatten(body, alternatives=True):
    """Independent XML event walk retaining provenance for every table and figure."""
    parts, paras, spans, cells = [], {}, [], defaultdict(list)
    pi = {p: i for i, p in enumerate(body.iter('p'))}
    pos = 0
    counts = Counter(raw=len(list(body.iter('table'))),
                     direct=len(body.findall('.//table-wrap/table')),
                     alt=len(body.findall('.//table-wrap/alternatives/table')))

    def emit(elem, sep='\n'):
        nonlocal pos
        if parts:
            parts.append(sep)
            pos += 1
        s = ''.join(elem.itertext())
        parts.append(s)
        pos += len(s)
        return pos - len(s), pos

    def visit(node):
        tag = node.tag
        if tag == 'p':
            a, b = emit(node)
            paras[pi[node]] = (a, b, {x.get('rid') for x in node.iter('xref') if x.get('ref-type') == 'table'})
            return
        if tag in ('fig', 'table-wrap'):
            label = node.get('id')
            if not label:
                return
            start = pos + int(bool(parts))
            for item in node:
                if item.tag in ('caption', 'label', 'table-wrap-foot'):
                    emit(item)
                table = item.find('table') if item.tag == 'alternatives' and alternatives else item
                if table is None or table.tag != 'table':
                    continue
                rows = {r for block in table.findall('tbody') for r in block.iter('tr')}
                assert label not in cells
                cells[label] = []
                for i, tr in enumerate(table.iter('tr')):
                    for j, cell in enumerate(tr):
                        if cell.tag not in ('td', 'th'):
                            continue
                        lo, hi = emit(cell, '\t' if j else '\n')
                        if cell.tag == 'td':
                            if tr in rows:
                                counts['tbody'] += 1
                                cells[label].append((lo, hi, i, j))
                            else:
                                counts['outside_tbody'] += 1
            if pos > start:
                spans.append((tag, label, start, pos))
            return
        if tag in ('title', 'disp-formula', 'label'):
            emit(node)
        elif tag not in ('graphic', 'inline-graphic', 'alternatives', 'media'):
            for child in node:
                visit(child)
    visit(body)
    return ''.join(parts), paras, spans, cells, counts


def full_edges(text, paras, cells):
    """Rebuild single-paragraph, single-table, one-number-per-cell matches."""
    def decimals(a, b):
        for v in NUM.finditer(text[a:b]):
            yield v[0].replace('−', '-'), (v.start()+a, v.end()+a)
    tables = {}
    for tid, grid in cells.items():
        vals = tables[tid] = defaultdict(list)
        for a, b, r, c in grid:
            q = list(decimals(a, b))
            for k, span in q:
                vals[k].append((span, (r, c), len(q), text[a:b]))
    edges, drops = [], Counter()
    for p, (lo, hi, ids) in paras.items():
        if len(ids) != 1 or next(iter(ids)) not in tables:
            if ids:
                drops['unresolved_or_multiple_table_paragraphs'] += 1
            continue
        tid, = ids
        txt = defaultdict(list)
        for key, span in decimals(lo, hi):
            txt[key].append(span)
        for key, mentions in txt.items():
            choices = tables[tid].get(key)
            if not choices:
                drops['not_in_table'] += len(mentions)
            elif len(choices) != 1 or len(mentions) != 1:
                drops['not_unique'] += len(mentions)
            elif choices[0][2] != 1:
                drops['multi_value_cell'] += 1
            else:
                cp, rc, _, shown = choices[0]
                pp, = mentions
                src, dst = sorted((cp, pp))
                assert src[1] <= dst[0]
                way = 'base_prose_first' if pp == src else 'base_table_first'
                edges.append((way, p, tid, src, dst, rc, key, shown))
    return edges, drops


def locate(rec):
    way, p, tid, src, dst, cell, _, _ = rec
    return dict(group=way, paragraph=p, table=tid, cell=list(cell), src=list(src), dst=list(dst))


def overlap(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return [lo, hi] if lo < hi else None


def inspect_prose(name, paper, body, flat, report):
    s, paras, regions, _, _ = flat
    a, b = paper['bounds']
    raw = s[a:b]
    assert not body.findall('.//p//table-wrap') and not body.findall('.//p//fig')
    assert not body.findall('.//p//table')
    excluded = {p for elem in body.iter() if elem.tag in ('table-wrap', 'table', 'fig', 'caption', 'table-wrap-foot')
                for p in elem.iter('p')}
    paragraphs = list(body.iter('p'))
    for typ, rid, lo, hi in regions:
        cut = overlap((a, b), (lo, hi))
        report['counts'][typ+'_checked'] += 1
        if cut:
            report['leaks'].append([name, paper['doi'], paper['hash'], typ, rid, cut])
    # Check all paragraphs, including intervening ones absent from the marked uses.
    for i, (lo, hi, _) in paras.items():
        if overlap((a, b), (lo, hi)):
            report['counts']['p_checked'] += 1
            if paragraphs[i] in excluded:
                report['leaks'].append([name, paper['doi'], paper['hash'], 'p', i, [lo, hi]])
    for use in paper['uses']:
        i = use['p']
        lo, hi, _ = paras[i]
        paragraph = s[lo:hi]
        assert paragraph == ''.join(paragraphs[i].itertext())
        assert [a+x for x in use['b']] == [lo+len(paragraph)-len(paragraph.lstrip()), lo+len(paragraph.rstrip())]
        token = raw[slice(*use['span'])]
        assert re.fullmatch(r'H[ \t]*'+re.escape(use['h']), token)
        report['counts']['mentions'] += 1
        report['counts']['covered'] += int(use['y'] is not None)
    report['counts']['windows'] += 1


def scores():
    source = load('decisions/numeric/summary.json')
    index = defaultdict(dict)
    for model in ('qwen', 'dec'):
        name = 'decisions/numeric/'+model+'.json'
        result = load(name)
        assert PINS[name] == source['results'][model]['score']
        assert result['graph'] == PINS['decisions/numeric/private.json']
        for row in result['rows'] + result['miss']:
            key = row['doc'], row['group'], row['h'], row['i'], row['j']
            k = model+'_'+row['stage']
            assert k not in index[key]
            index[key][k] = (row['first'], row.get('why', 'valid'), row.get('competitive', False))
    return index


def inspect_numbers(name, doc, flat, results, report):
    s, paras, _, cells, counts = flat
    assert counts == Counter(doc['tables'])
    edges, drops = full_edges(s, paras, cells)
    report['drops'].update(drops)
    for group in WAYS:
        scope = [e for e in edges if e[0] == group]
        tally = report['by_group'][group]
        tally['full'] += len(scope)
        para_groups = defaultdict(list)
        for edge in scope:
            para_groups[edge[1:3]].append(edge)
        if group not in doc['picks']:
            reason = ('no_match' if not scope else 'no_same_paragraph_pair'
                      if max(map(len, para_groups.values())) < 2 else 'no_selected_window')
            report['no_window'][group].append([name, doc['doi'], reason, len(scope)])
            tally[reason] += 1
            continue
        pick = doc['picks'][group]
        a, b = pick['bounds']
        h = pick['hash']
        raw = s[a:b]
        tally['windows'] += 1
        nums = {(m.start()+a, m.end()+a) for m in NUM.finditer(raw)}
        refs = {(m.start()+a, m.end()+a) for m in REF.finditer(raw)}
        labels = {span: i for i, span in enumerate(sorted(nums | refs))}
        def omitted(e):
            if e[3][0] < a:
                return 'source_left'
            if e[4][1] > b:
                return 'target_right'
            if e[3] not in nums or e[4] not in nums:
                return 'regex_boundary'
        visible = set()
        for e in scope:
            why = omitted(e)
            if why:
                tally[why] += 1
            else:
                visible.add(e)
        assert len(visible) == len(pick['edges'])
        shown = defaultdict(list)
        for e in visible:
            shown[e[1:3]].append(e)
        assert max(map(len, shown.values())) >= 2
        for v in pick['edges']:
            assert v['kind'] == 'num' and 'base_'+v['orientation'] == group
            src, dst = (tuple(a+x for x in v[k]) for k in ('src', 'dst'))
            e = (group, *v['group'], src, dst, tuple(v['cell']), v['key'], v['display'])
            visible.remove(e)
            assert src[1] <= dst[0] and all(s[slice(*x)].replace('−', '-') == e[6] for x in (src, dst))
            tally['n'] += 1
            if s[slice(*src)] != s[slice(*dst)]:
                report['literal_differences'].append(dict(doc=name, hash=h, **locate(e)))
            true = min(para_groups[e[1:3]], key=lambda w: w[4])
            local = min(shown[e[1:3]], key=lambda w: w[4])
            is_local, is_true = e == local, e == true
            tally['local_first'] += is_local
            tally['true_first_visible'] += is_true
            key = (name, group, h, labels[src], labels[dst])
            packed = results.pop(key)
            assert len(packed) == 4
            reasons = {}
            for key, (first, why, competitive) in packed.items():
                assert first == is_local
                stats = report['score_counts'][group].setdefault(key, Counter())
                stats[why] += 1
                if why != 'valid':
                    reasons[key] = why
                else:
                    stats['local_first_valid'] += is_local
                    stats['true_first_valid'] += is_true
                    stats['competitive'] += competitive
                    stats['competitive_local_first'] += competitive and is_local
                    stats['competitive_true_first'] += competitive and is_true
                    if competitive and key.endswith('_pre'):
                        report['primary_dois'][group][key].add(doc['doi'])
            if reasons:
                report['score_excluded'].append(dict(doc=name, doi=doc['doi'], hash=h, reasons=reasons, **locate(e)))
            if is_local and not is_true:
                prior = sorted((z for z in para_groups[e[1:3]] if z[4] < dst), key=lambda w:w[4])
                assert prior and all(omitted(z) for z in prior)
                tally['shifted_first'] += 1
                report['early_missing'].append(dict(doc=name, doi=doc['doi'], hash=h, bounds=[a,b],
                    local=locate(e), earlier=[dict(reason=omitted(z), **locate(z)) for z in prior], exclusions=reasons))
        assert not visible
        tally['full_groups'] += len(para_groups)
        tally['visible_groups'] += len(shown)
        for pair in sorted(para_groups.keys() - shown.keys()):
            e = min(para_groups[pair], key=lambda w:w[4])
            report['absent_groups'].append(dict(doc=name, doi=doc['doi'], hash=h, reason=omitted(e),
                                                group_size=len(para_groups[pair]), **locate(e)))


def windows(path, index, target, records):
    """Resolve input hashes to article keys, including windows reused by two groups."""
    meta = load(path+index+'.json')
    key = path+target+'.json'
    docs = load(key)
    assert PINS[key] == meta['graph']
    hashes = set()
    for code, doc in docs.items():
        if 'picks' in doc:
            picks = doc['picks']
        elif 'selection' in doc:
            picks = {'selection': doc['selection']}
        else:
            picks = {'window': doc} if 'hash' in doc else {}
        for group, item in picks.items():
            h = item['hash']
            hashes.add(h)
            records[identity(doc)].append((path.rstrip('/') or 'base', code, group, item['bounds'], h))
    assert sorted(hashes) == meta['order']
    return docs, meta


def line_keys(s, offset):
    pos = offset
    for i, chunk in enumerate(s.splitlines(keepends=True)):
        text = ' '.join(chunk.casefold().split())
        if len(text) >= 120:
            yield sha256(text.encode()).digest(), [i, pos, pos+len(chunk.splitlines()[0]), len(text)]
        pos += len(chunk)


class Cross:
    """Keep all new line addresses. Retain old addresses only for matching hashes."""
    def __init__(self):
        self.lines = defaultdict(set)
        self.hashes = defaultdict(set)
        self.dois = defaultdict(set)
        self.new_lines = defaultdict(list)
        self.matches = defaultdict(list)
        self.places = defaultdict(list)
        self.count = Counter()

    def visit(self, names, doi, code, text, bounds, h, new, path, group):
        where = [doi, path, code, group, h, bounds]
        if h:
            self.places[h].append(where)
        for name in names:
            self.count[name] += 1
            self.dois[name].add(doi)
            if h:
                self.hashes[name].add(h)
        for key, point in line_keys(text, bounds[0]):
            for name in names:
                self.lines[name].add(key)
            if new:
                self.new_lines[key].append([where, point])
            elif key in self.new_lines:
                self.matches[key].append([where, point])

    def conclude(self):
        stats = {}
        shared = set()
        selected = {}
        for path in sorted(self.count):
            stats[path] = dict(doi=len(self.dois[path]), records=self.count[path],
                               unique_windows=len(self.hashes[path]), long_lines=len(self.lines[path]))
        pairs = [(x, y) for x in sorted(stats) if not x.startswith('third/')
                 for y in ('third/whole', 'third/windows', 'third/test', 'third/numeric')]
        pairs += [('third/test', 'third/numeric')]
        for x, y in pairs:
            found = sorted(self.lines[x] & self.lines[y])
            shared.update(found)
            selected[x+' vs '+y] = dict(dois=sorted(self.dois[x] & self.dois[y]),
                                         hashes=sorted(self.hashes[x] & self.hashes[y]),
                                         lines=[k.hex() for k in found])
        hashes = sorted({h for v in selected.values() for h in v['hashes']})
        return dict(coverage=stats, pairs=selected,
                    line_locations={k.hex(): self.new_lines[k]+self.matches[k] for k in sorted(shared)},
                    hash_locations={h: self.places[h] for h in hashes})


def shared_tasks(test, numeric, primary):
    joint = []
    for name, article in test.items():
        if not article.get('hash') or not numeric.get(name, {}).get('picks'):
            continue
        doi = article['doi']
        groups = {}
        for group, p in numeric[name]['picks'].items():
            cut = overlap(article['bounds'], p['bounds'])
            groups[group] = dict(hash=p['hash'], bounds=p['bounds'], intersection=cut,
                                 primary_pre=[k for k, v in sorted(primary[group].items()) if doi in v])
        joint.append(dict(doc=name, doi=doi, hash=article['hash'], bounds=article['bounds'],
                          covered=sum(v['y'] is not None for v in article['uses']), groups=groups))
    cnt = Counter(doi=len(joint))
    for v in joint:
        cnt['intersect_doi'] += any(t['intersection'] for t in v['groups'].values())
        for g, t in v['groups'].items():
            cnt[g] += 1
            cnt[g+'_intersections'] += int(bool(t['intersection']))
            for m in t['primary_pre']:
                cnt[g+'_'+m+'_competitive'] += 1
    return dict(counts=cnt, items=joint)


def inspect():
    tracked = defaultdict(list)
    first, _ = windows('long/dev/', 'input', 'private', tracked)
    second, _ = windows('long/test/', 'input', 'private', tracked)
    previous, _ = windows('decisions/dev/', 'plan', 'private', tracked)
    test, test_meta = windows('decisions/test/', 'plan', 'private', tracked)
    numeric, meta = windows('decisions/numeric/', 'input', 'private', tracked)
    hold, _ = windows('hold/numeric/', 'input', 'private', tracked)
    new_ids = set()
    for path in ('', 'extra/', 'correct/', 'correct_long/', 'new/'):
        rows, _ = windows(path, 'inventory', 'researcher', tracked)
        if path == 'new/':
            new_ids = set(map(identity, rows.values()))
    for path in ('hold/', 'decisions/'):
        lock = load(path+'source_lock.json')
        source = load(path+'sources.json')
        assert PINS[path+'sources.json'] == lock['source']
        assert len(source) == lock['accepted']
        if path == 'hold/':
            assert set(map(identity, source.values())) == set(map(identity, second.values())) == set(map(identity, hold.values()))
        else:
            third = source
            catalog = dict(total=lock['catalog'], received=lock['received'], reasons=lock['reasons'], excluded=lock['dropped'])
    assert set(map(identity, first.values())) | set(map(identity, second.values())) == set(map(identity, previous.values()))
    assert new_ids <= set(map(identity, first.values()))
    assert len(third) == 254 and set(third) == set(test) == set(numeric) | set(meta['excluded'])
    assert not set(numeric) & set(meta['excluded'])
    for k, q in third.items():
        assert identity(q) == identity(test[k])
        if k in numeric:
            assert identity(q) == identity(numeric[k])
    report = dict(drops=Counter(), by_group={g: Counter() for g in WAYS}, early_missing=[],
                  score_counts={g: {} for g in WAYS}, score_excluded=[], literal_differences=[],
                  excluded=meta['excluded'], absent_groups=[], no_window={g: [] for g in WAYS},
                  primary_dois={g: defaultdict(set) for g in WAYS})
    prose = dict(counts=Counter(), leaks=[], excluded={k: [v['doi'], v['reason']] for k, v in test.items() if 'reason' in v})
    cross = Cross()
    results = scores()
    seen = set()
    for batch, docs in [('third', third), ('first', first), ('second', second)]:
        print('Checking', batch, len(docs), flush=True)
        for name, q in docs.items():
            doi, path, fingerprint = ident = identity(q)
            assert (batch, doi) not in seen
            seen.add((batch, doi))
            f = D/path
            assert sha(f) == fingerprint
            root = ET.parse(f).getroot()
            assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold() == doi
            body = root.find('body')
            flat = flatten(body)
            text = flat[0]
            current = batch == 'third'
            batches = [batch]
            if not current:
                batches.append('previous')
            if ident in new_ids:
                batches.append('new')
            cross.visit([b+'/whole' for b in batches], doi, name, text, [0, len(text)], None, current, batch, 'whole')
            legacy = None
            for category, code, group, (a,b), h in tracked.pop(ident, []):
                if category in ('base', 'extra'):
                    if legacy is None:
                        legacy = flatten(body, False)[0]
                    raw = legacy[a:b]
                else:
                    raw = text[a:b]
                assert len(raw) == b-a and sha256(raw.encode()).hexdigest() == h, (name, category)
                folder = S if category == 'base' else S/category
                assert (folder/'text'/(h+'.txt')).read_bytes() == raw.encode()
                names = [batch+'/windows']
                if current:
                    names.append('third/'+category.split('/')[-1])
                else:
                    names.extend(('previous/windows', 'prior_windows/'+category))
                cross.visit(names, doi, code, raw, [a,b], h, current, category, group)
            if current:
                if name in numeric:
                    inspect_numbers(name, numeric[name], flat, results, report)
                else:
                    assert meta['excluded'][name] == 'nested_table' and body.findall('.//p//table-wrap')
                if 'hash' in test[name]:
                    inspect_prose(name, test[name], body, flat, prose)
    assert not tracked and not results
    assert prose['counts']['windows'] == test_meta['counts']['selected']
    for key in ('mentions', 'covered'):
        assert prose['counts'][key] == test_meta['counts'][key]
    for group in WAYS:
        t = report['by_group'][group]
        assert t['windows'] == meta['counts'][group] and t['n'] == meta['counts'][group+'_n']
        assert t['true_first_visible'] + t['shifted_first'] == t['local_first'] == t['visible_groups']
    joint = shared_tasks(test, numeric, report['primary_dois'])
    report['primary_dois'] = {g: {k: sorted(v) for k, v in ks.items()} for g, ks in report['primary_dois'].items()}
    return dict(program=sha(Path(__file__)), files=PINS, catalog=catalog, cross=cross.conclude(),
                shared_tasks=joint, numeric=report, prose=prose, notes=[
                    '三批分别取 long/dev、long/test 与 decisions/sources 全目录。new 是首批子集。完整正文按 XML 正文段、标题、图表及脚注顺序展开，不包含前后置元数据。目录筛除的文件不在全文分母。',
                    '旧窗含初始、extra、correct、correct_long、new、hold/numeric、long 两组及 decisions/dev。重复使用的窗按记录列出，另列唯一哈希数。base 和 extra 采用旧版展开方式。',
                    '逐行 casefold 后折叠空白，保留至少 120 字符的精确重复。行定位为 [[DOI, 目录, 文号, 组, 窗哈希或空, 全文区间], [行号, 全文起, 全文止, 规范化长度]]。字符坐标、段、行、列从 0 开始，区间右端不含。区间按各自展开版本计。',
                    '第一次指同段、同表、同方向、按复算规则取得的最早目标，独立于模型排除。早项漏记按实际窗逐项列出。absent_groups 只统计有该方向窗的文章中整组均未入窗的情况。无窗文章另列。',
                    '正文核对图表整块、表题、表注和段落的 XML 来源区间。正文内引用表号、转述或复述表格内容不属于结构混入。',
                    '边界等评分排除项取封存记录并复核地址及首次标志。未重跑模型、分词或最优选窗。精确重行不能排除短句、改写或预训练见过原文。'
                ])


def run(write):
    target = G/'overlap.json'
    if write and target.exists():
        raise FileExistsError(target)
    data = inspect()
    if write:
        with target.open('x', encoding='utf8', newline='\n') as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
    assert json.loads(target.read_bytes()) == data
    print('report', sha(target), target.stat().st_size)
    print('overlap', data['shared_tasks']['counts'], 'leaks', len(data['prose']['leaks']))
    print('first', data['numeric']['by_group'], 'excluded', len(data['numeric']['score_excluded']))
    print('cross', {k: [len(v[x]) for x in ('dois','hashes','lines')] for k,v in data['cross']['pairs'].items()
                    if k.startswith(('previous/', 'third/'))})


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['write'], ['check'])
    run(sys.argv[1] == 'write')
