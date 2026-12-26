"""Independent audit, input text and token offsets only. No inference or scores."""
from collections import Counter, defaultdict
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import xml.etree.ElementTree as ET

import tokenizers

HERE = Path(__file__).resolve().parent
S = HERE.parent
sys.path.insert(0, str(S/'decisions'))
import overlap as xmlwalk

CACHE = Path('D:/OpenO1-research/20261224/follow')
MODE = 'base_table_first'
WORD = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
SUB = re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
OTHER = re.compile(r'\d')
NUM = xmlwalk.NUM
sha = xmlwalk.sha


def load(path):
    return json.loads(path.read_bytes())


def models():
    pins = load(S.parent.parent/'seal.json')['pins']['models']
    tools = {}
    for m in ('qwen', 'dec', 'bloom', 'smol'):
        home = Path.home()/'.cache/huggingface/hub' if m == 'dec' else Path('D:/model/OpenO1')
        f = home/pins[m]['snapshot']/'tokenizer.json'
        assert sha(f) == pins[m]['tokenizer']
        tk = tokenizers.Tokenizer.from_file(str(f))
        tk.no_padding()
        tk.no_truncation()
        tools[m] = tk
    return tools, {m: pins[m]['tokenizer'] for m in tools}


def values(s, lo, hi):
    for m in NUM.finditer(s[lo:hi]):
        yield m[0].replace('−', '-'), (m.start()+lo, m.end()+lo)


def classify(flat):
    s, paras, _, cells, _ = flat
    table, locations, reasons, detail = {}, [], Counter(), Counter()
    for name, grid in cells.items():
        index = table[name] = defaultdict(list)
        for a, b, r, c in grid:
            found = list(values(s, a, b))
            detail['body_cells'] += 1
            detail['cells_multi'] += int(len(found) > 1)
            for k, span in found:
                index[k].append((span, (r, c), len(found), s[a:b]))
    for p, (a, b, ids) in paras.items():
        reason = ('no_table_reference' if not ids else 'multiple_tables' if len(ids) > 1
                  else 'unresolved_table' if not ids <= table.keys() else 'single_table')
        detail['paragraph_'+reason] += 1
        items = list(values(s, a, b))
        detail['body_numbers'] += len(items)
        if reason != 'single_table':
            reasons[reason] += len(items)
            continue
        tid, = ids
        counts = Counter(k for k, _ in items)
        for k, target in items:
            candidates = table[tid].get(k, [])
            if not candidates:
                reasons['absent_from_table'] += 1
            elif len(candidates) > 1 or counts[k] > 1:
                why = 'both' if len(candidates) > 1 and counts[k] > 1 else (
                    'table' if len(candidates) > 1 else 'paragraph')
                reasons['nonunique_'+why] += 1
            elif candidates[0][2] > 1:
                reasons['multiple_in_cell'] += 1
            else:
                source, rc, _, shown = candidates[0]
                if source < target:
                    reasons['table_first'] += 1
                    locations.append((MODE, p, tid, source, target, rc, k, shown))
                else:
                    reasons['prose_first'] += 1
    assert sum(reasons.values()) == detail['body_numbers']
    return locations, reasons, detail


def nested_scan(body):
    """Counterfactual for nested documents. Only unambiguous XML-order matches are counted."""
    order = {node: i for i, node in enumerate(body.iter())}
    blocked = {p for x in body.iter() if x.tag in ('table-wrap', 'fig', 'table', 'caption', 'table-wrap-foot')
               for p in x.iter('p')}
    nested_ids = [u.get('id') for u in body.findall('.//p//table-wrap')]
    tables = {}
    for w in body.iter('table-wrap'):
        grid = tables[w.get('id')] = defaultdict(list)
        for i, row in enumerate(w.iter('tr')):
            if not any(row in set(tb.iter('tr')) for tb in w.iter('tbody')):
                continue
            for j, td in enumerate(row):
                if td.tag != 'td':
                    continue
                s = ''.join(td.itertext())
                nums = list(values(s, 0, len(s)))
                for k, _ in nums:
                    grid[k].append((i, j, len(nums), order[td]))
    out = []
    skipped = []
    for p, node in enumerate(body.iter('p')):
        if node in blocked or any(z is not node for z in node.iter('p')) or node.find('.//table-wrap') is not None:
            if node.find('.//table-wrap') is not None:
                skipped.append(p)
            continue
        ts = {x.get('rid') for x in node.iter('xref') if x.get('ref-type') == 'table'}
        if len(ts) != 1 or not ts <= tables.keys():
            continue
        t, = ts
        s = ''.join(node.itertext())
        nums = list(values(s, 0, len(s)))
        seen = Counter(k for k, _ in nums)
        for k, span in nums:
            matches = tables[t].get(k, [])
            if len(matches) != 1 or seen[k] > 1:
                continue
            i, j, n, at = matches[0]
            if n == 1 and at < order[node]:
                out.append(dict(p=p, tid=t, cell=[i, j], value=k, paragraph_span=list(span)))
    return dict(nested=nested_ids, skipped_paragraphs=skipped, partial_matches=out)


def window(folder, raw, pick, tools, lengths):
    a, b = pick['bounds']
    assert 0 <= a < b <= len(raw)
    sub = raw[a:b]
    h = pick['hash']
    assert sha256(sub.encode()).hexdigest() == h
    assert (folder/'text'/(h+'.txt')).read_bytes() == sub.encode()
    enc = {m: t.encode(sub, add_special_tokens=False) for m, t in tools.items()}
    assert lengths == {m: len(q.ids) for m, q in enc.items()} and max(lengths.values()) <= 2048
    return sub, enc


def token_check(cache, h, sub, enc, tools, edges, a, name, report):
    """Check every scheduled pair, not just the successfully aligned ones."""
    for m in ('qwen', 'dec'):
        f = cache/'tables'/'runs_hold'/m/h
        receipt = load(f/'receipt.json')
        assert receipt['sha'] == h and receipt['model'] == m
        assert sha(f/'output.json') == receipt['files']['output.json']
        o = load(f/'output.json')
        off, ids = o['offsets'], o['ids']
        assert ids == enc[m].ids and off == [list(v) for v in enc[m].offsets]
        hist = report['tokens'][m]
        hist['windows'] += 1

        def check(span):
            l, r = (x-a for x in span)
            pieces = [i for i, (x, y) in enumerate(off) if x < r and l < y and x < y]
            if not pieces:
                return dict(exact=False, dot=None, prefix=False, end=False, overhang=None)
            u, z = pieces[0], pieces[-1]
            assert pieces == list(range(u, z+1))
            dot = sub.index('.', l, r)+1
            t = next((i for i in pieces if off[i][0] == dot and off[i][1] <= r
                      and re.fullmatch(r'[0-9]+', sub[slice(*off[i])])), None)
            before = t is not None and tools[m].encode(sub[:dot], add_special_tokens=False).ids == ids[:t]
            end = tools[m].encode(sub[:r], add_special_tokens=False).ids == ids[:z+1]
            return dict(exact=off[u][0] == l and off[z][1] == r, dot=t, prefix=before, end=end,
                        overhang=[l-off[u][0], off[z][1]-r], piece=ids[t] if t is not None else None)

        aligned = []
        for edge in edges:
            src, dst = edge[3:5]
            x, y = check(src), check(dst)
            flags = dict(src_boundary=not x['exact'], dst_boundary=not y['exact'],
                         literal=sub[src[0]-a:src[1]-a] != sub[dst[0]-a:dst[1]-a],
                         missing_piece=x['dot'] is None or y['dot'] is None,
                         different_piece=x.get('piece') != y.get('piece'),
                         prefix=not y['prefix'], end=not y['end'])
            hist['pairs'] += 1
            hist['aligned_pre'] += int(not any(v for k, v in flags.items() if k != 'end'))
            hist['aligned_end'] += int(not any(flags[k] for k in ('src_boundary','dst_boundary','literal','end')))
            for k, v in flags.items():
                hist[k] += int(v)
            if not any(v for k, v in flags.items() if k != 'end'):
                aligned.append(edge)
            if any(flags.values()):
                for span, check0 in ((src, x), (dst, y)):
                    if check0['overhang'] is not None:
                        l, r = span[0]-a, span[1]-a
                        left, right = check0['overhang']
                        check0['adjacent'] = [sub[l-left:l], sub[r:r+right]]
                report['boundary'].append(dict(doc=name, model=m, **xmlwalk.locate(edge),
                                               failed=[k for k, v in flags.items() if v], x=x, y=y))
        count_groups(hist, 'aligned', aligned)


def count_groups(hist, prefix, edges):
    groups = Counter(x[1:3] for x in edges)
    sizes = list(groups.values())
    hist[prefix+'_items'] += len(edges)
    hist[prefix+'_groups'] += len(groups)
    hist[prefix+'_multi_groups'] += sum(n >= 2 for n in sizes)
    hist[prefix+'_multi_items'] += sum(n for n in sizes if n >= 2)
    hist[prefix+'_pairs'] += sum(n*(n-1)//2 for n in sizes)
    hist[prefix+'_papers'] += int(bool(groups))
    hist[prefix+'_multi_papers'] += int(any(n >= 2 for n in sizes))


def reselect(s, by, tools):
    """Independent literal replay of documented candidate starts, cap and ordering."""
    offsets = {max(0, rec[3][0]-lead) for block in by.values() if len(block) > 1
               for rec in block for lead in (0,64,256)}
    edges = [r for block in by.values() for r in block]
    counts = Counter(starts=len(offsets))
    best, bounds = None, None
    for start in sorted(offsets):
        stop = min(len(s), start+9000)
        possible = [e for e in edges if e[3][0] >= start and e[4][1] <= stop]
        if max(Counter(e[1:3] for e in possible).values(), default=0) < 2:
            counts['no_char_pair'] += 1
            continue
        while True:
            cuts = [stop]
            for t in tools.values():
                z = t.encode(s[start:stop], add_special_tokens=False)
                if len(z.ids) > 2048:
                    cuts.append(start+z.offsets[2047][0])
            if min(cuts) == stop:
                break
            stop = min(cuts)
        spans = {(m.start()+start, m.end()+start) for m in NUM.finditer(s[start:stop])}
        inside = [v for v in possible if v[3] in spans and v[4] in spans]
        longest = max(Counter(v[1:3] for v in inside).values(), default=0)
        if longest < 2:
            counts['token_or_boundary'] += 1
            continue
        counts['admissible'] += 1
        freq = Counter((v[1], v[2], v[6].partition('.')[0]) for v in inside)
        score = (longest, sum(n*(n-1)//2 for n in freq.values()), len(inside),
                 min(256, min(v[3][0] for v in inside)-start), -start)
        if best is None or best < score:
            bounds, best = [start, stop], score
    out = dict(bounds=bounds, counts=dict(counts), best=list(best) if best else None)
    if offsets and not best:
        spans = []
        for members in by.values():
            for u,v in combinations(members,2):
                lo, hi = min(u[3][0],v[3][0]), max(u[4][1],v[4][1])
                lengths = {m:len(t.encode(s[lo:hi], add_special_tokens=False).ids)
                           for m,t in tools.items()}
                spans.append((max(lengths.values()), hi-lo, lo, hi, lengths))
        mx, n, a, b, lens = min(spans, key=lambda x:x[:4])
        out.update(pairs=len(spans), shortest=dict(tokens=mx, chars=n, span=[a,b], models=lens))
    return out


def review_a(name, doc, body, flat, folder, cache, tools, result):
    hist = result['counts']
    hist['docs'] += 1
    row = result['docs'][name] = dict(doi=doc['doi'])
    if body.findall('.//p//table-wrap'):
        assert doc['reason'] == 'nested' and not doc['picks']
        hist['nested'] += 1
        row.update(reason='nested', nested=nested_scan(body))
        hist['nested_partial_matches'] += len(row['nested']['partial_matches'])
        return
    s, paras, _, cells, counts = flat
    assert counts == Counter(doc['tables']), name
    edges, reasons, detail = classify(flat)
    result['reasons'].update(reasons)
    result['detail'].update(detail)
    row.update(reasons=dict(reasons))
    expected = Counter(unresolved_or_multiple_table_paragraphs=detail['paragraph_multiple_tables']+
                       detail['paragraph_unresolved_table'], not_in_table=reasons['absent_from_table'],
                       not_unique=sum(v for k, v in reasons.items() if k.startswith('nonunique_')),
                       multi_value_cell=reasons['multiple_in_cell'])
    assert expected == Counter({k: v for k,v in doc['drops'].items()
                                if k not in ('noncanonical_ref', 'duplicate_ref')}), name
    by = defaultdict(list)
    for e in sorted(edges, key=lambda x: x[4]):
        by[e[1:3]].append(e)
    assert (len(edges), len(by)) == (doc['whole_edges'], doc['whole_groups']), name
    count_groups(hist, 'full', edges)
    row.update(n=len(edges), groups=len(by), multi=sum(len(g) >= 2 for g in by.values()))
    if row['multi']:
        row['choice'] = reselect(s, by, tools)
        result['choice'].update(row['choice']['counts'])
        if doc.get('reason') != 'cap':
            assert row['choice']['bounds'] == doc['picks'].get(MODE, {}).get('bounds'), name
    if MODE not in doc['picks']:
        why = ('no_match' if not edges else 'only_one' if len(edges) < 2 else
               'no_group_pair' if not row['multi'] else 'no_window')
        if doc['reason'] == 'cap':
            why = 'cap'
        assert doc['reason'] == ('few' if len(edges) < 2 else 'no_window' if why != 'cap' else 'cap')
        row.update(reason=why, omitted=[xmlwalk.locate(e) for e in edges])
        hist[why] += 1
        count_groups(hist, 'not_selected', edges)
        return
    hist['selected'] += 1
    count_groups(hist, 'selected_full', edges)
    pick = doc['picks'][MODE]
    a, b = pick['bounds']
    raw, enc = window(folder, s, pick, tools, pick['tokens'])
    row.update(bounds=[a, b], hash=pick['hash'], omitted=[], shown=[])
    nums = {(i.start()+a, i.end()+a) for i in NUM.finditer(raw)}
    full_nums = {m.span() for m in NUM.finditer(s)}
    hist['all_window_numbers'] += len(nums)
    # Also check non-target decimals. New window-edge matches are not reference hits.
    for span in sorted(nums-full_nums):
        result['new_decimals'].append(dict(doc=name, span=list(span), value=s[slice(*span)],
            original=[s[l:r] for l,r in full_nums if l <= span[0] and r >= span[1]],
            later_targets=sum(a+w['dst'][0] > span[0] for w in pick['edges']),
            edge='left' if span[0] == a else 'right' if span[1] == b else 'other'))
    for span in sorted(full_nums):
        if span[0] < a < span[1] or span[0] < b < span[1]:
            result['cut_decimals'].append(dict(doc=name, span=list(span), bounds=[a,b],
                                               value=s[slice(*span)]))
    visible = []
    for e in edges:
        u, v = e[3:5]
        reason = ('source_left' if u[0] < a else 'target_right' if v[1] > b else
                  'regex_boundary' if u not in nums or v not in nums else None)
        if reason:
            hist[reason] += 1
            row['omitted'].append(dict(why=reason, also_right=v[1] > b, **xmlwalk.locate(e)))
        else:
            visible.append(e)
    count_groups(hist, 'visible', visible)
    counts = Counter(e[1:3] for e in visible)
    assert max(counts.values()) >= 2 and len(visible) == len(pick['edges'])
    row['visible_groups'] = len(counts)
    hist['group_lost'] += len(set(by)-set(counts))
    hist['multi_to_single'] += sum(len(v) >= 2 and counts[k] == 1 for k, v in by.items())
    saved = {(tuple(x['group']), tuple(a+v for v in x['dst'])): x for x in pick['edges']}
    assert len(saved) == len(pick['edges'])
    seen = set()
    for e in sorted(visible, key=lambda x: x[4]):
        src, dst = e[3:5]
        g = e[1:3]
        original = saved.pop((g, dst))
        assert original['kind'] == 'num' and original['orientation'] == 'table_first'
        assert [v-a for v in src] == original['src'] and list(e[5]) == original['cell']
        assert (original['key'], original['display']) == e[6:]
        order = by[g].index(e)
        assert original['earlier_whole'] == order
        assert src[1] <= dst[0] and all(s[slice(*span)].replace('−','-') == e[6] for span in (src,dst))
        flags = []
        if s[slice(*src)] != s[slice(*dst)]:
            flags.append('literal_difference')
        if src not in full_nums or dst not in full_nums:
            flags.append('not_full_decimal')
        if OTHER.search(NUM.sub('', e[7])):
            flags.append('extra_digit_cell')
        if g not in seen and order:
            flags.append('false_first')
        if NUM.sub('', e[7]).strip():
            flags.append('decorated_cell')
            result['decorations'][NUM.sub('', e[7]).strip()] += 1
        seen.add(g)
        hist.update(flags)
        row['shown'].append(dict(**xmlwalk.locate(e), earlier_whole=order, flags=flags,
                                 display=e[7] if flags else None))
    assert not saved
    token_check(cache, pick['hash'], raw, enc, tools, visible, a, name, result)


def review_b(name, doc, body, flat, folder, tools, result):
    hist = result['counts']
    hist['docs'] += 1
    if 'hash' not in doc:
        hist['skip_'+doc['reason']] += 1
        if doc['reason'] == 'in_p':
            assert body.findall('.//p//table-wrap') or body.findall('.//p//fig')
        return
    s, paras, regions, _, _ = flat
    raw, enc = window(folder, s, doc, tools, doc['n'])
    a, b = doc['bounds']
    hist['selected'] += 1
    bad = result['issues']
    for tag, tid, l, h in regions:
        hist[tag+'_checked'] += 1
        cut = xmlwalk.overlap((l,h), (a,b))
        if cut:
            bad.append([name, 'overlap', tag, tid, cut])
    ps = list(body.iter('p'))
    skip = {p for x in body.iter() if x.tag in ('fig', 'table-wrap', 'table', 'caption',
            'table-wrap-foot', 'disp-formula') for p in x.iter('p')}
    covered = {}
    for i, (l, h, _) in paras.items():
        if not xmlwalk.overlap((l,h), (a,b)):
            continue
        t = ''.join(ps[i].itertext())
        assert t == s[l:h]
        if not t.strip():
            continue
        p0 = l+len(t)-len(t.lstrip())
        p1 = l+len(t.rstrip())
        if not (a <= p0 < p1 <= b):
            bad.append([name, 'partial', i, [l,h], [a,b]])
            continue
        if ps[i] in skip or any(v.tag in ('fig','table-wrap','table') for v in ps[i].iter()):
            bad.append([name, 'foreign_xml', i])
        hist['body_paragraphs'] += 1
        covered[i] = [p0-a, p1-a]
    if min(v[0] for v in covered.values()) != 0 or max(v[1] for v in covered.values()) != len(raw):
        bad.append([name, 'endpoint'])
    for u in doc['uses']:
        assert u['b'] == covered[u['p']]
        x, y = u['span']
        assert u['b'][0] <= x < y <= u['b'][1] and re.fullmatch(r'H[ \t]*'+re.escape(u['h']), raw[x:y])
        hist['uses'] += 1
    graph = doc['alignment']['paragraphs']
    saved = {v['p']: v for v in graph}
    assert len(saved) == len(graph)
    for i, (l, h) in covered.items():
        t = raw[l:h]
        expected = [(k, [x+l,y+l]) for k,(x,y) in values(t,0,len(t))]
        if not expected:
            continue
        hist['numeric_paragraphs'] += 1
        hist['numeric_items'] += len(expected)
        rec = saved.pop(i)
        assert rec['span'] == [l,h] and expected == [(v['value'],v['pos']) for v in rec['items']]
        codes = [[m[1], [m.start()+l,m.end()+l]] for m in WORD.finditer(t) if not SUB.match(t[m.end():])]
        assert codes == rec['codes']
    assert not saved
    result['docs'][name] = dict(doi=doc['doi'], bounds=[a,b], hash=doc['hash'],
                                paragraphs=[[i, *v] for i,v in covered.items()])


def inspect():
    tools, pinned = models()
    outputs = {}
    dois = set()
    for batch, base, cache in [('main', HERE, CACHE), ('extra', HERE/'extra', CACHE/'extra')]:
        a = dict(counts=Counter(), reasons=Counter(), detail=Counter(), docs={},
                 choice=Counter(), decorations=Counter(),
                 boundary=[], new_decimals=[], cut_decimals=[], tokens={m: Counter() for m in ('qwen','dec')})
        b = dict(counts=Counter(), docs={}, issues=[])
        src = load(base/'sources.json')
        lock = load(base/'source_lock.json')
        assert sha(base/'sources.json') == lock['source']
        n, j = base/'numeric', base/'joint'
        numbers = load(n/'private.json')
        prose = load(j/'private.json')
        assert set(src) == set(numbers) == set(prose)
        outputs[batch] = dict(a=a,b=b,source=lock['source'],graphs={})
        for folder, plan, docs in ((n,'input.json',numbers),(j,'plan.json',prose)):
            meta = load(folder/plan)
            assert meta['graph'] == sha(folder/'private.json')
            outputs[batch]['graphs'][folder.name] = meta['graph']
            h = [v['hash'] if folder == j else v['picks'][MODE]['hash']
                 for v in docs.values() if v.get('hash') or v.get('picks')]
            assert sorted(h) == meta['order']
        for name, ref in sorted(src.items()):
            path = xmlwalk.D/ref['path']
            assert sha(path) == ref['source']
            assert xmlwalk.identity(ref) == xmlwalk.identity(numbers[name]) == xmlwalk.identity(prose[name])
            root = ET.parse(path).getroot()
            doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()
            assert doi == ref['doi'].strip().casefold() and doi not in dois
            dois.add(doi)
            body = root.find('body')
            flat = xmlwalk.flatten(body)
            review_a(name,numbers[name],body,flat,n,cache,tools,a)
            review_b(name,prose[name],body,flat,j,tools,b)
        t = a['counts']
        assert t['visible_items'] == load(n/'input.json')['counts']['base_table_first_n']
        assert t['full_items'] == t['not_selected_items']+t['selected_full_items']
        assert t['selected_full_items'] == sum(t[k] for k in (
            'visible_items','source_left','target_right','regex_boundary'))
        assert all(h['pairs'] == t['visible_items'] for h in a['tokens'].values())
        print(batch,dict(t),dict(a['reasons']),dict(a['detail']),a['tokens'],dict(b['counts']),
              'anomalies',len(a['new_decimals']),len(a['cut_decimals']),len(b['issues']),flush=True)
    assert len(dois) == 524 and sum(x['a']['counts']['selected'] for x in outputs.values()) == 74
    return dict(source=sha(Path(__file__)), helper=sha(Path(xmlwalk.__file__)), tokenizers=pinned,
                version=tokenizers.__version__, batches=outputs)


def main(action):
    dest = HERE/'denominator.json'
    if action == 'write' and dest.exists():
        raise FileExistsError(dest)
    result = inspect()
    if action == 'audit':
        return
    if action == 'write':
        data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        with dest.open('xb') as f:
            f.write(data)
    assert load(dest) == result
    print(action,sha(dest))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['audit'], ['write'], ['check'])
    main(sys.argv[1])
