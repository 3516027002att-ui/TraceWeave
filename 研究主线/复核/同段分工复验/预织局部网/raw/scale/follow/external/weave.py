"""External journal reference construction. Selection never uses model predictions."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import FunctionType, SimpleNamespace
import sys
import traceback
import xml.etree.ElementTree as ET

import tokenizers

P = Path(__file__).resolve().parent
X = P.parent
S = X.parent
sys.path.insert(0, str(X))
import graphs as g

read, sha, put, digest = g.read, g.sha, g.put, g.sha_text
MODE = 'base_table_first'
TOKENS = 2048
MAX_WINDOWS = 4
MAX_A = 150
TABLE = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'td', 'th', 'col', 'colgroup'}
STRUCTURE = {'table-wrap', 'table-wrap-foot', 'table', 'fig', 'fig-group', 'caption',
             'fn', 'fn-group', 'notes', 'note', 'endnotes', 'endnote'}
HTML = 'http://www.w3.org/1999/xhtml'


def pins():
    paths = [P/name for name in ('sample.md', 'design.md', 'catalog.py', 'weave.py', 'weave.md',
                                  'lock.json')]
    paths += [X/name for name in ('graphs.py', 'design.md', 'reference_plan.md')]
    paths += [S/name for name in ('corpus.py', 'corrected.py', 'extra/select_long.py',
                                   'source_audit.py', 'decisions/reference.py')]
    return dict(files={p.relative_to(S).as_posix(): sha(p) for p in paths},
                tokenizers={m: g.MODELS[m]['tokenizer'] for m in g.K},
                version=tokenizers.__version__, max_windows=MAX_WINDOWS, cap_a=MAX_A,
                tokens=TOKENS)


def check():
    assert read(P/'pre.json')['pins'] == pins()
    catalog = read(P/'lock.json')['pins']
    assert catalog['program'] == sha(P/'catalog.py')
    assert catalog['sample'] == sha(P/'sample.md') and catalog['design'] == sha(P/'design.md')


def sources():
    check()
    lock = read(P/'source_lock.json')
    assert lock['lock'] == sha(P/'lock.json') and lock['source'] == sha(P/'sources.json')
    docs = read(P/'sources.json')
    dois = {d['doi'].strip().casefold() for d in docs.values()}
    assert len(dois) == len(docs) == lock['counts']['accepted'] <= 320
    assert not dois.intersection(read(P/'lock.json')['pins']['prior'])
    return docs


def local(tag):
    return tag.rsplit('}', 1)[-1]


def xml_view(root):
    """Map XHTML table element names only. Never edit source bytes or table contents."""
    body = root.find('body')
    assert body is not None
    log, layout = [], []
    wraps = list(body.iter('table-wrap'))
    for i, wrap in enumerate(wraps):
        for pos, elem in enumerate(wrap.iter()):
            if elem.tag.startswith('{'+HTML+'}') and local(elem.tag) in TABLE:
                log.append([i, pos, elem.tag])
                elem.tag = local(elem.tag)
    parents = {child: parent for parent in body.iter() for child in parent}
    seen = set()
    for pos, elem in enumerate(body.iter()):
        if elem.tag in ('table-wrap','fig') and elem.get('id'):
            if elem.get('id') in seen:
                layout.append(dict(reason='duplicate_id', element=pos, tag=elem.tag, id=elem.get('id')))
            seen.add(elem.get('id'))
        if elem.tag == 'table-wrap' and not elem.get('id'):
            layout.append(dict(reason='missing_id', element=pos, tag=elem.tag))
        if local(elem.tag) == 'table':
            parent = parents.get(elem)
            if parent is not None and parent.tag == 'alternatives':
                parent = parents.get(parent)
            if elem.tag != 'table' or parent is None or parent.tag != 'table-wrap':
                layout.append(dict(reason='unsupported_table', element=pos, tag=elem.tag))
            elif any(local(v.tag) in TABLE and v.tag != local(v.tag) for v in elem.iter()):
                layout.append(dict(reason='unknown_cell_namespace', element=pos, tag=elem.tag))
            elif not elem.findall('tbody'):
                layout.append(dict(reason='no_direct_tbody', element=pos, tag=elem.tag))
    for warning in layout:
        warning['exception'] = None
    return dict(xhtml=log, layout=layout, alternatives=len(body.findall('.//table-wrap/alternatives/table')))


def bind(fn, **overrides):
    """Use unchanged upstream routines with a private parser view, no module mutation."""
    return FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def reader(root, path):
    def parse(actual):
        assert actual == path
        return ET.ElementTree(deepcopy(root))
    return SimpleNamespace(parse=parse)


def inspect_source(r):
    path = g.D/r['path']
    assert sha(path) == r['source']
    root = ET.parse(path).getroot()
    assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold() == r['doi']
    assert root.get('article-type') == 'research-article'
    info = xml_view(root)
    return root, info


def error_info(err, phase, info):
    stack = traceback.extract_tb(err.__traceback__)
    final = stack[-1]
    return dict(reason='unsupported_layout', phase=phase, exception=type(err).__name__,
                location=[Path(final.filename).name, final.lineno, final.name],
                expression=final.line, message=str(err)[:250], layout=info['layout'])


def choose_a(r, root, tk):
    parser = reader(root, g.D/r['path'])
    parse = bind(g.parse, ET=parser)
    return bind(g.choose_a, ET=parser, parse=parse)(r, tk)


def codes(text):
    return [v for v in g.old.idrx.finditer(text) if not g.old.sub.match(text[v.end():])]


def paragraphs(body):
    """Return continuous upstream rendering and a ledger for every paragraph in XML order."""
    originals = list(body.iter('p'))
    original_id = {node: i for i, node in enumerate(originals)}
    # Upstream ranges promotes alternatives/table in memory. Keep both ordinal systems.
    raw, positions = g.old.ranges(body)
    ps = list(body.iter('p'))
    index = {p: i for i,p in enumerate(ps)}
    ledger, candidates = [], []
    segment = 0

    def walk(node, block=None):
        nonlocal segment
        tag = local(node.tag)
        barrier = tag in STRUCTURE or tag == 'disp-formula'
        if barrier:
            segment += 1
            block = block or tag
        if node.tag == 'p':
            pid = index[node]
            original = original_id[node]
            group = dict(p=pid, xml_p=original, segment=segment)
            ledger.append(group)
            nested = any(v is not node and v.tag == 'p' for v in node.iter())
            inside = next((local(v.tag) for v in node.iter() if local(v.tag) in STRUCTURE), None)
            if block:
                group['status'] = 'inside_'+block
            elif nested or inside:
                group['status'] = 'contains_'+(inside or 'paragraph')
            elif pid not in positions:
                group['status'] = 'empty' if not g.text(node).strip() else 'not_rendered'
            else:
                a, b = positions[pid]
                text = raw[a:b]
                assert text == g.text(node).strip()
                labels = sorted({m[1] for m in codes(text)})
                numbers = len(g.decimals(text))
                group.update(bounds=[a,b], codes=labels, numbers=numbers)
                group['status'] = ('no_decimal' if not numbers else 'no_code' if not labels else
                                   'one_code' if len(labels) == 1 else 'pending')
                if group['status'] == 'pending':
                    candidates.append(group)
            if nested or inside:
                segment += 1
            block = block or 'paragraph'
        for child in node:
            walk(child, block)
        if barrier:
            segment += 1
    walk(body)
    present = {p['xml_p'] for p in ledger}
    ledger.extend(dict(xml_p=i, status='alternative_not_rendered') for i in range(len(originals))
                  if i not in present)
    ledger.sort(key=lambda q:q['xml_p'])
    assert len(ledger) == len(originals)
    assert all(x['bounds'][1] <= y['bounds'][0] for x,y in zip(candidates,candidates[1:]))
    return raw, ledger, candidates


def pack(raw, candidates, tk):
    """Greedy forward cover over same-segment candidate endpoints. Labels are not available."""
    lengths = {}
    def size(a, b):
        if (a,b) not in lengths:
            lengths[a,b] = {m:len(t.encode(raw[a:b], add_special_tokens=False).ids) for m,t in tk.items()}
        return lengths[a,b]
    windows = []
    for row in candidates:
        row['n'] = size(*row['bounds'])
        if max(row['n'].values()) > TOKENS:
            row['status'] = 'too_long'
    i = 0
    while i < len(candidates):
        first = candidates[i]
        if first['status'] == 'too_long':
            i += 1
            continue
        if len(windows) == MAX_WINDOWS:
            first['status'] = 'window_cap'
            i += 1
            continue
        a, b = first['bounds']
        last = i
        for j in range(i+1, len(candidates)):
            end = candidates[j]
            if end['segment'] != first['segment'] or end['status'] == 'too_long':
                break
            right = end['bounds'][1]
            if max(size(a, right).values()) <= TOKENS:
                b, last = right, j
        members = candidates[i:last+1]
        ix = len(windows)+1
        for r in members:
            assert r['status'] == 'pending'
            r.update(status='included', window=ix)
        windows.append(dict(bounds=[a,b], n=size(a,b), paragraphs=[r['p'] for r in members]))
        i = last+1
    assert all(r['status'] != 'pending' for r in candidates)
    assert all(x['bounds'][1] <= y['bounds'][0] for x,y in zip(windows,windows[1:]))
    return windows


def choose_b(name, r, root, tk):
    body = deepcopy(root.find('body'))
    raw, ledger, candidates = paragraphs(body)
    windows = pack(raw, candidates, tk)
    # All boundaries are now fixed. Table labels are deliberately not part of pack().
    table = g.old.table(body)
    alignment = bind(g.alignment, ET=reader(root, g.D/r['path']))
    selected = {}
    covered = set()
    by_p = {v['p']:v for v in candidates}
    active = [v for v in ledger if 'bounds' in v]
    for number, spec in enumerate(windows, 1):
        a, b = spec['bounds']
        sub = raw[a:b]
        uses = []
        for pid in spec['paragraphs']:
            l, h = by_p[pid]['bounds']
            for m in codes(raw[l:h]):
                uses.append(dict(p=pid, b=[l-a,h-a], span=[l-a+m.start(),l-a+m.end()],
                                 h=m[1], y=table['gold'].get(m[1])))
        q = dict(doi=r['doi'], path=r['path'], source=r['source'], hash=digest(sub),
                 uses=uses, n=spec['n'], bounds=[a,b], table=table, selected=spec['paragraphs'])
        q['alignment'] = alignment(q, sub)
        expected = set()
        for v in active:
            l, h = v['bounds']
            if a <= l < h <= b:
                assert 'covered' not in v
                v['covered'] = number
                if v['numbers']:
                    expected.add(v['p'])
        actual = {z['p'] for z in q['alignment']['paragraphs']}
        assert expected == actual and actual.isdisjoint(covered)
        assert set(spec['paragraphs']) <= actual
        covered.update(actual)
        selected[f'{name}_{number:02d}'] = (q,sub)
    assert sum(len(w['paragraphs']) for w in windows) == sum(v['status']=='included' for v in ledger)
    return selected, dict(ledger=ledger, candidates=len(candidates), windows=windows,
                          reason=None if windows else 'all_too_long' if candidates else 'no_candidate')


def classify_layout(err, info, phase):
    # Report only failures from XML rendering, never swallow hash/selection failures.
    frame = traceback.extract_tb(err.__traceback__)[-1]
    source = Path(frame.filename).name
    if source not in ('corrected.py','corpus.py','source_audit.py'):
        raise err
    line = frame.line or ''
    if 'sha(' in line or source == 'corpus.py' and frame.name not in ('extract','flow','marked','walk'):
        raise err
    return error_info(err, phase, info)


def collect(mode, docs, tk):
    assert mode in ('a','b') and set(tk) == set(g.K)
    private, catalog, texts, lengths = {}, {}, {}, {}
    counts = Counter()
    status = Counter()
    def register(h, s, n):
        assert h == digest(s) and s and 1 <= min(n.values()) and max(n.values()) <= TOKENS
        assert texts.setdefault(h, s) == s and lengths.setdefault(h, n) == n
    for name, r in sorted(docs.items(), key=lambda kv: digest(kv[1]['doi'].lower())):
        root, info = inspect_source(r)
        row = catalog[name] = dict(doi=r['doi'], source=r['source'], format=info)
        counts['papers'] += 1
        counts['namespace_papers'] += int(bool(info['xhtml']))
        counts['layout_warnings'] += int(bool(info['layout']))
        if mode == 'a':
            try:
                q, raw = choose_a(r, root, tk)
            except (AssertionError, KeyError, IndexError, AttributeError) as err:
                row['error'] = classify_layout(err, info, 'choose_a')
                q = dict(doi=r['doi'], xml=r['source'], path=r['path'], picks={}, reason='unsupported_layout')
                raw = None
            private[name] = q
            if raw is not None and counts[MODE] >= MAX_A:
                row['omitted_bounds'] = q['picks'][MODE]['bounds']
                q.update(reason='cap', picks={})
                raw = None
            if raw is None:
                counts['skip_'+q['reason']] += 1
                row['reason'] = q['reason']
                if q['reason'] == 'nested':
                    row['nested'] = [i for i,p in enumerate(root.find('body').iter('p'))
                                     if p.find('.//table-wrap') is not None]
                continue
            pick = q['picks'][MODE]
            assert pick['hash'] not in texts, 'duplicate A window requires independent DOI review'
            register(pick['hash'], raw, pick['tokens'])
            row.update(bounds=pick['bounds'], hash=pick['hash'])
            counts[MODE] += 1
            counts[MODE+'_n'] += len(pick['edges'])
        else:
            try:
                picked, detail = choose_b(name, r, root, tk)
            except (AssertionError, KeyError, IndexError, AttributeError) as err:
                row['error'] = classify_layout(err, info, 'choose_b')
                counts['skip_unsupported_layout'] += 1
                row.update(reason='unsupported_layout', unresolved_paragraphs=len(list(root.find('body').iter('p'))))
                counts['unresolved_paragraphs'] += row['unresolved_paragraphs']
                continue
            row.update(detail)
            status.update(v['status'] for v in detail['ledger'])
            counts['paragraphs'] += len(detail['ledger'])
            counts['eligible_paragraphs'] += detail['candidates']
            counts['covered_paragraphs'] += sum('covered' in v for v in detail['ledger'])
            if not picked:
                counts['skip_'+row['reason']] += 1
                continue
            counts['selected_papers'] += 1
            for key,(q,raw) in picked.items():
                assert key not in private
                private[key] = q
                register(q['hash'], raw, q['n'])
                counts['selected'] += 1
                counts['mentions'] += len(q['uses'])
                counts['covered'] += sum(v['y'] is not None for v in q['uses'])
                counts['primary_paragraphs'] += sum(v['primary'] for v in q['alignment']['paragraphs'])
    if mode == 'a':
        assert len(private) == len(docs)
        assert counts[MODE] == len(texts)
    else:
        assert counts['selected'] == len(private)
        assert counts['eligible_paragraphs'] == sum(status[k] for k in ('included','too_long','window_cap'))
        assert sum(status.values()) == counts['paragraphs']
        assert status['included'] == sum(len(v['selected']) for v in private.values())
        counts['unique_windows'] = len(texts)
    chosen = counts[MODE if mode == 'a' else 'selected_papers']
    assert chosen + sum(v for k,v in counts.items() if k.startswith('skip_')) == len(docs)
    totals = {m:sum(n[m] for n in lengths.values()) for m in g.K}
    return (private, dict(papers=catalog, counts=dict(counts), status=dict(status)), texts, totals)


def publish(mode, data, write):
    private, coverage, texts, totals = data
    work = P/('numeric' if mode == 'a' else 'joint')
    plan = work/('input.json' if mode == 'a' else 'plan.json')
    # No partial files are produced while computing the graph. Each output is exclusive.
    if write:
        (work/'text').mkdir(parents=True)
    for name, obj in [('private.json',private), ('coverage.json',coverage)]:
        path = work/name
        if write:
            put(path, obj)
        assert read(path) == obj
    for h,s in texts.items():
        path = work/'text'/(h+'.txt')
        if write:
            with path.open('xb') as f:
                f.write(s.encode())
        assert path.read_bytes() == s.encode() and sha(path) == h
    assert {p.name for p in (work/'text').iterdir()} == {h+'.txt' for h in texts}
    payload = dict(graph=sha(work/'private.json'), coverage=sha(work/'coverage.json'),
                   order=sorted(texts), counts=coverage['counts'], tokens=totals, total=totals,
                   included=len(texts), source=sha(P/'source_lock.json'), pre=sha(P/'pre.json'), files={})
    if write:
        put(plan, payload)
    assert read(plan) == payload
    return payload


def run(mode, write):
    if not __debug__:
        raise RuntimeError('assertions required')
    docs = sources()
    pins_before = {k:sha(P/k) for k in ('pre.json','sources.json','source_lock.json')}
    work = P/('numeric' if mode == 'a' else 'joint')
    if write and any((work/k).exists() for k in ('private.json','coverage.json','text','input.json','plan.json')):
        raise FileExistsError(work)
    data = collect(mode, docs, g.tokenizers())
    assert sources() == docs and all(sha(P/k) == h for k,h in pins_before.items())
    out = publish(mode, data, write)
    print(mode, out['graph'], out['coverage'], out['counts'], data[1]['status'], out['tokens'], flush=True)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    if sys.argv[1:] == ['pin']:
        put(P/'pre.json', dict(utc=g.now(), pins=pins()))
        check()
        print(sha(P/'pre.json'))
    elif len(sys.argv) == 3 and sys.argv[1] in ('write','check') and sys.argv[2] in ('a','b'):
        run(sys.argv[2], sys.argv[1] == 'write')
    else:
        raise SystemExit('weave.py pin | write a | write b | check a | check b')
