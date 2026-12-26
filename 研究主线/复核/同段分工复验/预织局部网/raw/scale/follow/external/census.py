"""Independent source-side census of B. No model states, proposals, scores or weave imports."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import tokenizers

P = Path(__file__).resolve().parent
S = P.parent.parent
D = S.parents[3]
sys.path.insert(0, str(P.parent/'audit1'))
import cue

M = ('qwen', 'dec', 'bloom', 'smol')
HTML = '{http://www.w3.org/1999/xhtml}'
TABLE_TAGS = set('table tr th td tbody thead tfoot col colgroup'.split())
BLOCKED = set('table-wrap table-wrap-foot table fig fig-group caption fn fn-group notes note endnotes endnote'.split())
CUT = BLOCKED | {'disp-formula'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(text):
    return sha256(text.encode()).hexdigest()


def local(e):
    return e.tag.rsplit('}', 1)[-1]


def content(e):
    return ''.join(e.itertext())


def codecs():
    pins = read(S.parents[1]/'seal.json')['pins']['models']
    tk, files = {}, {}
    for m in M:
        home = Path.home()/'.cache/huggingface/hub' if m == 'dec' else Path('D:/model/OpenO1')
        f = home/pins[m]['snapshot']/'tokenizer.json'
        files[m] = sha(f)
        assert files[m] == pins[m]['tokenizer']
        tk[m] = tokenizers.Tokenizer.from_file(str(f))
        tk[m].no_truncation()
        tk[m].no_padding()
    return tk, files


def compare(issues, address, field, expected, saved):
    if expected != saved:
        issues.append(dict(at=address, field=field, expected=expected, saved=saved))


def compare_series(issues, address, field, expected, saved, key):
    """Compare the union, retaining duplicate, missing and excess addresses."""
    index = defaultdict(list)
    for value in saved:
        index[key(value)].append(value)
    for item in expected:
        k = key(item)
        previous = index[k].pop(0) if index[k] else None
        compare(issues,address,field,item,previous)
    for residual in index.values():
        for item in residual:
            compare(issues,address,field,None,item)


def standardize(body):
    """Only working XML trees are mutated. Capture ordinals before alternatives promotion."""
    original = {p:i for i,p in enumerate(body.iter('p'))}
    info = dict(xhtml=0, promoted=0, unknown=[], detached=[])
    for w,wrap in enumerate(body.iter('table-wrap')):
        for i,e in enumerate(wrap.iter()):
            if e.tag.startswith(HTML) and local(e) in TABLE_TAGS:
                e.tag = local(e)
                info['xhtml'] += 1
            elif local(e) in TABLE_TAGS and local(e) != e.tag:
                info['unknown'].append([w,i,e.tag])
        for j,c in enumerate(list(wrap)):
            if c.tag == 'alternatives' and c.find('table') is not None:
                wrap[j] = c.find('table')
                info['promoted'] += 1
    ids = [original[p] for p in body.iter('p')]
    info['detached'] = sorted(set(original.values())-set(ids))
    return ids, info


def rendering(body):
    """Emit body blocks in XML order without calling extract(), ranges() or graphs."""
    parts, intervals, paras = [], [], {}
    cursor = 0
    pindex = {p:i for i,p in enumerate(body.iter('p'))}

    def emit(e, sep='\n'):
        nonlocal cursor
        if parts:
            parts.append(sep)
            cursor += 1
        text = content(e)
        parts.append(text)
        start = cursor
        cursor += len(text)
        if e in pindex and text.strip():
            paras[pindex[e]] = [start+len(text)-len(text.lstrip()), start+len(text.rstrip())]
        return start, cursor

    def visit(e):
        start = cursor+bool(parts)
        if e.tag in ('title','label','disp-formula','p'):
            emit(e)
        elif e.tag in ('table-wrap','fig'):
            if not e.get('id'):
                return
            for c in e:
                if c.tag in ('label','caption','table-wrap-foot'):
                    emit(c)
                if c.tag == 'table':
                    for row in c.iter('tr'):
                        for i,cell in enumerate(row):
                            if cell.tag in ('td','th'):
                                emit(cell, '\t' if i else '\n')
        elif e.tag not in ('graphic','alternatives','inline-graphic','media'):
            for child in e:
                visit(child)
        if local(e) in CUT and start < cursor:
            intervals.append([start,cursor,local(e),e.get('id')])
    visit(body)
    text = ''.join(parts)
    assert len(text) == cursor
    return text, paras, intervals


def inspect_rows(body, secondary, issues):
    """Raw cell offsets are not the stripped-cell offsets returned by cue."""
    signs, locations = defaultdict(set), defaultdict(list)
    accepted, discarded, hints = [], [], []
    for w,wrap in enumerate(body.iter('table-wrap')):
        tmp = []
        for j,row in enumerate(wrap.iter('tr')):
            h, verdicts, cells = [], [], []
            for c,cell in enumerate(row):
                raw = content(cell)
                stripped = raw.strip()
                cells.append(stripped)
                for m in cue.D_RE.finditer(raw):
                    locations[m[0].replace('−','-')].append([w,j,c,m.start(),m.end()])
                for match in cue.H_RE.finditer(stripped):
                    h.append((c,match[1],bool(cue.SUB_RE.match(stripped[match.end():]))))
                if cue.DEC_RE.fullmatch(stripped):
                    verdicts.append((c,cue.decision_sign(stripped)))
            if not h:
                continue
            if len(h) != 1 or h[0][2]:
                reason = 'label'
            elif len(verdicts) != 1 or verdicts[0][1] is None:
                reason = 'decision'
            elif verdicts[0][0] == h[0][0]:
                reason = 'joint'
            else:
                hc,code,_ = h[0]
                dc,y = verdicts[0]
                tmp.append(dict(w=w,tid=wrap.get('id'),row=j,hcell=hc,cell=dc,h=code,
                                marker=cells[hc],decision=cells[dc],y=y))
                continue
            discarded.append([w,j,reason])
            hints.append([w,j,reason,[list(x) for x in h],[list(x) for x in verdicts]])
        if len({z['h'] for z in tmp}) < 2:
            discarded.extend([w,z['row'],'few'] for z in tmp)
        else:
            accepted.extend(tmp)
            for z in tmp:
                signs[z['h']].add(z['y'])
    flat = [[r[k] for k in ('w','row','hcell','cell','h','y')] for r in accepted]
    compare_series(issues,'tables','cue_rows',flat,secondary['kept'],lambda x:tuple(x[:2]))
    table = dict(rows=accepted,discarded=discarded, gold={h:next(iter(v)) for h,v in signs.items() if len(v)==1},
                 conflicts=sorted(h for h,v in signs.items() if len(v)>1))
    return table,dict(locations),hints


def classify_p(text, table, index, locations, secondary, pid, issues):
    mentions = [[m[1],[m.start(),m.end()]] for m in cue.H_RE.finditer(text)
                if not cue.SUB_RE.match(text[m.end():])]
    visible = {z[0] for z in mentions}
    items = [dict(value=m[0].replace('−','-'),pos=[m.start(),m.end()]) for m in cue.D_RE.finditer(text)]
    counts = Counter(z['value'] for z in items)
    compare(issues,pid,'cue_item_count',len(items),len(secondary))
    for number, rec in enumerate(items):
        value = rec['value']
        candidates = locations.get(value,[])
        rec['n_table'],rec['n_paragraph'] = len(candidates),counts[value]
        if not candidates:
            status = 'no_table'
        elif len(candidates)>1:
            status = 'repeat_table'
        elif counts[value]>1:
            status = 'repeat_paragraph'
        elif tuple(candidates[0][:2]) not in index:
            status = 'no_decision'
        else:
            row = index[tuple(candidates[0][:2])]
            h = row['h']
            y = table['gold'].get(h)
            status = ('conflict' if y is None else 'few_mentioned' if len(visible)<2
                      else 'not_visible' if h not in visible else 'eligible')
            rec.update(h=h,y=y,tid=row['tid'],cell=candidates[0],decision=row['cell'],idcol=row['hcell'])
        rec['status'] = status
        # cue counts on stripped cells. Its cell prefix is verified separately below.
        if number < len(secondary):
            a,b,z,reason,addr,h,y = secondary[number]
            expected = [*rec['pos'], value, status,rec.get('cell'),rec.get('h'),rec.get('y')]
            compare(issues,[pid,*rec['pos']],'cue_item',expected,[a,b,z,reason,addr,h,y])
    good = [q for q in items if q['status']=='eligible']
    return dict(codes=mentions,items=items,primary=len({x['h'] for x in good}) >= 2,
                mixed=len({x['y'] for x in good}) >= 2)


def census_paragraphs(body, ordinal, positions, table, locations, cue_rows, issues):
    """Use ancestor paths, not the saved paragraph ledger, for structure exclusions."""
    parent = {child:e for e in body.iter() for child in e}
    index = {(r['w'],r['row']):r for r in table['rows']}
    paragraphs = []
    # xml event numbers count structure entrances, exits and unfit paragraph hosts.
    cuts = {}
    events = [(body,False)]
    step = 0
    while events:
        current, exit_event = events.pop()
        if local(current) in CUT:
            step += 1
        if exit_event:
            continue
        events.append((current,True))
        events.extend((c,False) for c in reversed(list(current)))
        if current.tag == 'p':
            cuts[current] = step
            if any(c is not current and (local(c) in BLOCKED or c.tag=='p') for c in current.iter()):
                step += 1
    for pid,node in enumerate(body.iter('p')):
        before, host = parent[node], None
        while before is not body:
            if local(before) in CUT or before.tag == 'p':
                host = 'paragraph' if before.tag=='p' else local(before)
            before = parent[before]
        internal = next((local(x) for x in node.iter() if local(x) in BLOCKED),None)
        inner = any(c is not node for c in node.iter('p'))
        text = content(node).strip()
        row = dict(xml_p=ordinal[pid],p=pid,segment=cuts[node])
        if host:
            row['status'] = 'inside_'+host
        elif internal or inner:
            row['status'] = 'contains_'+(internal or 'paragraph')
        elif pid not in positions:
            row['status'] = 'not_rendered' if text else 'empty'
        else:
            matches, broad = cue_rows.get(pid,([],[]))
            row['bounds'] = positions[pid]
            evidence = classify_p(text,table,index,locations,matches,pid,issues)
            row['evidence'] = evidence
            row['broader'] = broad
            row['codes'] = sorted({h for h,_ in evidence['codes']})
            row['numbers'] = len(evidence['items'])
            row['status'] = ('no_decimal' if not row['numbers'] else 'no_code' if not row['codes']
                             else 'one_code' if len(row['codes']) == 1 else 'candidate')
        paragraphs.append(row)
    return paragraphs


def cover(text, rows, tools):
    def counts(a,b):
        return {k:len(t.encode(text[a:b],add_special_tokens=False).ids) for k,t in tools.items()}
    runs = []
    run = []
    for row in rows:
        if row['status'] != 'candidate':
            continue
        row['n'] = counts(*row['bounds'])
        if max(row['n'].values()) > 2048:
            row['status'] = 'too_long'
            run = []
            continue
        if not run or run[0]['segment'] != row['segment']:
            run = []
            runs.append(run)
        run.append(row)
    expected = []
    for run in runs:
        queue = run[:]
        while queue:
            if len(expected) >= 4:
                for x in queue:
                    x['status'] = 'window_cap'
                break
            start = queue[0]['bounds'][0]
            # Search from the right; no monotonicity assumption on re-tokenization.
            for limit in range(len(queue),0,-1):
                end = queue[limit-1]['bounds'][1]
                lengths = counts(start,end)
                if max(lengths.values()) <= 2048:
                    break
            members,queue = queue[:limit],queue[limit:]
            expected.append(dict(bounds=[start,end],n=lengths,paragraphs=[x['p'] for x in members]))
            for x in members:
                x.update(status='included',window=len(expected))
    for x in rows:
        if 'bounds' in x:
            lo,hi = x['bounds']
            for n,spec in enumerate(expected,1):
                a,b = spec['bounds']
                if a<=lo and hi<=b:
                    x['covered'] = n
                    break
    return expected


def offset(addr,n):
    return [addr[0]+n,addr[1]+n]


def expected_alignment(rows, table, spec):
    a,b = spec['bounds']
    groups, uses, hist = [], [], Counter()
    for r in rows:
        if not r.get('numbers'):
            continue
        lo,hi = r['bounds']
        if not (a <= lo < hi <= b):
            continue
        data = r['evidence']
        codes = [[h,offset(span,lo-a)] for h,span in data['codes']]
        if r['p'] in spec['paragraphs']:
            uses.extend(dict(p=r['p'],b=[lo-a,hi-a],span=span,h=h,y=table['gold'].get(h)) for h,span in codes)
        items = []
        for item in data['items']:
            rec = {k:v for k,v in item.items() if k not in ('n_table','n_paragraph')}
            rec['pos'] = offset(rec['pos'],lo-a)
            hist[rec['status']] += 1
            items.append(rec)
        groups.append(dict(p=r['p'],span=[lo-a,hi-a],codes=codes,items=items,
                           primary=data['primary'],mixed=data['mixed']))
    return groups,dict(hist),uses


def compare_window(address, doc, raw, intervals, all_rows, table, spec, get_text, issues):
    a,b = spec['bounds']
    expected = raw[a:b]
    for k,value in [('bounds',[a,b]),('n',spec['n']),('selected',spec['paragraphs']),
                    ('hash',digest(expected))]:
        compare(issues,address,k,value,doc.get(k))
    left,right = doc['bounds']
    supplied = get_text(doc['hash'])
    compare(issues,address,'text',digest(raw[left:right]),digest(supplied))
    compare(issues,address,'file_hash',doc['hash'],digest(supplied))
    for u,v,tag,tid in intervals:
        if left < v and u < right:
            compare(issues,address,'foreign_block',None,[tag,tid,u,v])
    for row in all_rows:
        if 'bounds' in row:
            l,r = row['bounds']
            if l < right and left < r and not (left<=l<r<=right):
                compare(issues,[address,row['xml_p']],'partial_paragraph',None,[l,r])
    for f in ('gold','conflicts'):
        compare(issues,address,'table_'+f,table[f],doc['table'][f])
    compare_series(issues,address,'discarded',table['discarded'],doc['table']['discarded'],lambda x:tuple(x[:2]))
    compare_series(issues,address,'table_row',table['rows'],doc['table']['rows'],lambda x:(x['w'],x['row']))
    groups,hist,uses = expected_alignment(all_rows,table,spec)
    compare_series(issues,address,'use',uses,doc['uses'],lambda x:tuple(x['span']))
    compare(issues,address,'item_counts',hist,doc['alignment']['counts'])
    saved = doc['alignment']['paragraphs']
    compare(issues,address,'paragraph_order',[r['p'] for r in groups],[r['p'] for r in saved])
    pending = {r['p']:r for r in saved}
    for r in groups:
        z = pending.pop(r['p'],None)
        loc = [address,r['p']]
        if z is None:
            compare(issues,loc,'paragraph',r,None)
            continue
        for k in ('span','codes','primary','mixed'):
            compare(issues,loc,k,r[k],z[k])
        compare_series(issues,loc,'number',r['items'],z['items'],lambda x:tuple(x['pos']))
    for p,r in pending.items():
        compare(issues,[address,p],'paragraph',None,r)


def paper(name, root, coverage, saved, tools, get_text):
    issues = []
    body = root.find('body')
    original_ps = list(body.iter('p'))
    ordinal, info = standardize(body)
    raw, positions, intervals = rendering(body)
    cue_result = cue.process_document(body)
    table,locations,hints = inspect_rows(body,cue_result,issues)
    cells = {(w,r,c):content(cell) for w,t in enumerate(body.iter('table-wrap'))
             for r,row in enumerate(t.iter('tr')) for c,cell in enumerate(row)}
    cue_rows = {}
    shifts = 0
    for pid,strict,misses in cue_result['ps']:
        cue_rows[pid] = strict,misses
        for item in strict:
            pos = item[4]
            if pos is not None:
                val = cells[tuple(pos[:3])]
                n = len(val)-len(val.lstrip())
                # cue reuses the same cell-address list across mentions.
                item[4] = pos[:3]+offset(pos[3:],n)
                shifts += int(n>0)
    rows = census_paragraphs(body,ordinal,positions,table,locations,cue_rows,issues)
    specs = cover(raw,rows,tools)
    blocked_candidates = []
    # Count apparent candidates in blocked structures separately, without granting
    # them body status or assigning table roles to a caption or a cell.
    statuses_by_xml = {r['xml_p']:r['status'] for r in rows if 'bounds' not in r}
    statuses_by_xml.update({i:'alternative_not_rendered' for i in info['detached']})
    for i,status0 in sorted(statuses_by_xml.items()):
        original = content(original_ps[i]).strip()
        labels = [[m[1],list(m.span())] for m in cue.H_RE.finditer(original)
                  if not cue.SUB_RE.match(original[m.end():])]
        numbers = [[m[0],list(m.span())] for m in cue.D_RE.finditer(original)]
        if len({v[0] for v in labels}) >= 2 and numbers:
            blocked_candidates.append(dict(xml_p=i,status=status0,codes=labels,numbers=numbers))
    ledger = [{k:v for k,v in r.items() if k not in ('evidence','broader')} for r in rows]
    ledger.extend(dict(xml_p=i,status='alternative_not_rendered') for i in info['detached'])
    ledger.sort(key=lambda r:r['xml_p'])
    if 'error' in coverage:
        compare(issues,name,'unsupported_layout',dict(whole_candidates=sum(
                r['status'] in ('included','too_long','window_cap') for r in rows),
                                                      windows=specs),coverage['error'])
    else:
        compare_series(issues,name,'ledger',ledger,coverage['ledger'],lambda r:r['xml_p'])
        compare(issues,name,'window_specs',specs,coverage['windows'])
        count = sum(r['status'] in ('included','too_long','window_cap') for r in rows)
        compare(issues,name,'candidate_count',count,coverage['candidates'])
        reason = None if specs else 'all_too_long' if count else 'no_candidate'
        compare(issues,name,'reason',reason,coverage.get('reason'))
    keys = [f'{name}_{n:02d}' for n in range(1,len(specs)+1)]
    compare(issues,name,'window_keys',keys,sorted(saved))
    if len(saved)>4:
        compare(issues,name,'too_many',4,len(saved))
    claimed = {}
    for k,q in sorted(saved.items()):
        for r in q['alignment']['paragraphs']:
            if r['p'] in claimed:
                compare(issues,[k,r['p']],'repeated_paragraph',None,claimed[r['p']])
            claimed[r['p']] = k
        if k not in keys:
            compare(issues,k,'extra_window',None,dict(hash=q['hash'],bounds=q['bounds']))
    for key,spec in zip(keys,specs,strict=True):
        if key not in saved:
            compare(issues,key,'missing_window',spec,None)
            continue
        compare_window(key,saved[key],raw,intervals,rows,table,spec,get_text,issues)
    statuses = Counter(r['status'] for r in ledger)
    entities = Counter()
    numbers = defaultdict(Counter)
    for r in rows:
        if 'evidence' not in r:
            continue
        stage = r['status']
        d = r['evidence']
        is_target = stage in ('included','window_cap','too_long')
        sets = ['all_body',stage]
        if is_target:
            sets.append('candidates')
        if 'covered' in r:
            sets.append('in_windows')
        for k in sets:
            entities[k+'_paragraphs'] += 1
            entities[k+'_codes'] += len(d['codes'])
            entities[k+'_numbers'] += len(d['items'])
            entities[k+'_primary'] += int(d['primary'])
            entities[k+'_mixed'] += int(d['mixed'])
            entities[k+'_broader'] += len(r['broader'])
            entities[k+'_linked'] += sum(x.get('y') in (1,-1) for x in d['items'])
            numbers[k].update(x['status'] for x in d['items'])
    entities['raw_paragraphs'] = len(ledger)
    entities['windows'] = len(specs)
    entities['cell_whitespace_adjustments'] = shifts
    entities['wrapped_tables'] = len(list(body.iter('table-wrap')))
    entities['alternate_tables'] = info['promoted']
    entities['xhtml_elements'] = info['xhtml']
    entities['unknown_elements'] = len(info['unknown'])
    entities['conflicts'] = len(table['conflicts'])
    entities['checked_blocks'] = len(intervals)
    entities['unrendered_paragraphs'] = statuses['not_rendered']
    entities['blocked_apparent_candidates'] = len(blocked_candidates)
    return dict(issues=issues, counts=dict(entities), statuses=dict(statuses),
                number_status={k:dict(c) for k,c in numbers.items()},
                rows=rows, windows=specs, layout=info, table=table, row_hints=hints, locations=locations,
                blocked_apparent_candidates=blocked_candidates)


def overlap(a,b):
    start,stop = max(a[0],b[0]),min(a[1],b[1])
    return [start,stop] if start<stop else None


def shared(numeric, windows):
    a = {v['doi']:v['picks']['base_table_first'] for v in numeric.values() if v.get('picks')}
    b = defaultdict(list)
    for key,doc in sorted(windows.items()):
        b[doc['doi']].append((key,doc))
    common = sorted(a.keys() & b.keys())
    pairs = []
    for doi in common:
        left = a[doi]
        for key,right in b[doi]:
            span = overlap(left['bounds'],right['bounds'])
            pairs.append(dict(doi=doi,a=left['bounds'],b=right['bounds'],window=key,
                              same_hash=left['hash']==right['hash'],span=span))
    return dict(a=len(a), b=len(b), common=len(common), union=len(a.keys() | b.keys()),
                only_a=sorted(a.keys()-b.keys()), only_b=sorted(b.keys()-a.keys()),
                doi=common, pairs=pairs, overlap_doi=len({r['doi'] for r in pairs if r['span']}),
                overlap_windows=sum(bool(r['span']) for r in pairs))


def inspect():
    tools, pins = codecs()
    paths = ('source_lock.json','sources.json','pre.json','numeric/input.json','numeric/private.json',
             'joint/plan.json','joint/private.json','joint/coverage.json')
    files = {f:sha(P/f) for f in paths}
    source = read(P/'sources.json')
    assert read(P/'source_lock.json')['source'] == files['sources.json']
    for folder,plan in [('numeric','input.json'),('joint','plan.json')]:
        manifest = read(P/folder/plan)
        assert manifest['graph'] == files[folder+'/private.json'] and manifest['source'] == files['source_lock.json']
        assert manifest['pre'] == files['pre.json']
    q = read(P/'joint/plan.json')
    assert q['coverage'] == files['joint/coverage.json']
    numeric,windows = read(P/'numeric/private.json'),read(P/'joint/private.json')
    coverage = read(P/'joint/coverage.json')
    problems, docs, totals, status, causes = [], {}, Counter(), Counter(), defaultdict(Counter)
    owners = defaultdict(dict)
    compare(problems,'all','A_source_keys',sorted(source),sorted(numeric))
    compare(problems,'all','B_source_keys',sorted(source),sorted(coverage['papers']))
    compare(problems,'all','B_hashes',sorted({v['hash'] for v in windows.values()}),q['order'])
    compare(problems,'all','B_files',q['order'],sorted(f.stem for f in (P/'joint/text').glob('*.txt')))
    raw_texts = {}
    for h in q['order']:
        f = P/'joint/text'/(h+'.txt')
        assert sha(f) == h
        raw_texts[h] = f.read_bytes().decode()
    actual_tokens = {m:sum(len(t.encode(s,add_special_tokens=False).ids) for s in raw_texts.values())
                     for m,t in tools.items()}
    compare(problems,'all','unique_window_tokens',actual_tokens,q['tokens'])
    compare(problems,'all','unique_window_count',len(raw_texts),q['included'])
    for key,r in windows.items():
        owner = key.rsplit('_',1)[0]
        owners[owner][key] = r
        if owner not in source:
            compare(problems,key,'unknown_owner',None,owner)
    seen = {}
    for name,r in sorted(source.items()):
        path = D/r['path']
        assert r['source'] == sha(path)
        root = ET.parse(path).getroot()
        doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()
        compare(problems,name,'source_doi',doi,r['doi'])
        if doi in seen:
            compare(problems,name,'duplicate_source_doi',None,seen[doi])
        seen[doi] = name
        if name in numeric:
            compare(problems,name,'numeric_doi',doi,numeric[name]['doi'])
            compare(problems,name,'numeric_source',r['source'],numeric[name]['xml'])
        for key,v in owners[name].items():
            for field in ('doi','path','source'):
                compare(problems,key,field,r[field],v[field])
        ledger = coverage['papers'].get(name,dict(ledger=[],windows=[],candidates=0))
        record = paper(name,root,ledger,owners[name],tools,lambda h:raw_texts.get(h,''))
        record['doi'] = doi
        docs[name] = record
        totals.update(record['counts'])
        status.update(record['statuses'])
        totals['papers'] += 1
        for k in ('candidates_paragraphs','candidates_primary','included_paragraphs',
                  'included_primary','included_mixed','too_long_paragraphs','window_cap_paragraphs'):
            totals[k+'_papers'] += int(bool(record['counts'].get(k)))
        for k,counts in record['number_status'].items():
            causes[k].update(counts)
        problems.extend(dict(doc=name, **v) for v in record.pop('issues'))
    if not coverage['counts'].get('unresolved_paragraphs'):
        compare(problems,'all','ledger_status',dict(status),coverage['status'])
    compare(problems,'all','actual_window_count',totals['windows'],len(windows))
    compare(problems,'all','eligible_paragraphs',totals['candidates_paragraphs'],
            coverage['counts'].get('eligible_paragraphs',0))
    compare(problems,'all','primary_paragraphs',totals['included_primary'],
            coverage['counts'].get('primary_paragraphs',0))
    assert files == {f:sha(P/f) for f in paths}
    return dict(source=sha(Path(__file__)),helper=sha(Path(cue.__file__)),files=files,
                version=tokenizers.__version__,tokenizers=pins,counts=dict(totals),
                statuses=dict(status),number_status=dict(causes),issues=problems,
                discrepancy_counts=dict(Counter(v['field'] for v in problems)),
                shared=shared(numeric,windows),docs=docs)


def run(write):
    if not __debug__:
        raise RuntimeError('assertions required')
    dest = P/'census.json'
    if write and dest.exists():
        raise FileExistsError(dest)
    result = inspect()
    if write:
        data = json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        with dest.open('xb') as f:
            f.write(data)
    assert read(dest) == result
    print(sha(dest),result['counts'],result['statuses'],flush=True)
    print('issues',len(result['issues']),result['discrepancy_counts'],flush=True)
    print('shared',{k:v for k,v in result['shared'].items() if type(v) is int},flush=True)
    return result


if __name__ == '__main__':
    if sys.argv[1:] not in (['write'],['check']):
        raise SystemExit('census.py write | check')
    run(sys.argv[1] == 'write')
