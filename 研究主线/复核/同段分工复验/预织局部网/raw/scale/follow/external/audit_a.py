"""A-only XML and address audit, run after unblinding. Standard library only.
python -B -X utf8 audit_a.py selftest | write | check
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zlib


P = Path(__file__).resolve().parent
D = P.parents[5]
MODE = 'base_table_first'
NUM = re.compile(r'(?<![\w.−+\-])[+−-]?[0-9]+\.[0-9]{2,}(?!\w|\.[0-9])')
BROAD = re.compile(r'(?<![\w.−+\-])(?:[+−-][ \t\u00a0]*)?[0-9]*\.[0-9]{2,}(?!\w|\.[0-9])')
HTML = '{http://www.w3.org/1999/xhtml}'
TABLE = {'table','tr','th','td','thead','tbody','tfoot','col','colgroup'}
NOTES = {
    'scope':'独立展开原 XML，重枚举 A 的严格数字及同段所引表。只复核已定窗口和参考地址，不另择文、择窗、判断作者语义或读取模型结果。嵌套段及不支持版式不进全文分母。',
    'coordinates':'正文、表格行列、段及字符均从 0 起。区间右端不含，按 Unicode 字符计。src、dst、refs.span 是展开全文坐标，in_cell 相对单元原印字。issues 中参考项的 src、dst 相对窗口，外层 dst 相对全文。cells、possible 依次记表 ID、行、行内子元素序号、单元内起止，宽式另附是否在 tbody 内的 td。',
    'counts':'full 统计全文表先项，visible 统计固定窗可见的表先项。items 为项，groups 为文内段号与表 ID 组合数，multi 为至少两项的组数，multi_items 为这些组的项数，pairs 为各组 k*(k-1)/2 之和。例如同组 3 项计 1 组、3 项、3 对。items_papers 与 multi_papers 分别计有项及有多项组的论文数。earlier_whole 按全文同组更早的表先项计，截窗不重排。',
    'strict':'逐个展开段落中严格小数的排他去向。依次检查无表引、多表引、表未解析、所引表无值、段与表均重复、表重复、段重复、多数字单元，余下分文先和表先。只统一 Unicode 负号。同表重复引用按同一个表 ID 计。只取所引表的直接 tbody 下行内 td。未出现的类别为零。',
    'coverage':'对全文表先项依次检查无窗口 no_window、源起点在窗左 source_left、目标终点在窗右 target_right、两端未完整匹配窗内正则 window_regex、余下 visible。cut_numbers 记录因窗口边界新增的匹配，不自动判错。',
    'flags':'flags 与 visible_flags 可重叠。前者包括全文表先项的提示及规则外诊断，后者只覆盖可见表先项并检查窗内以及目标前有无完整可读表引。跨表同值、后置引用、单元修饰、宽式小数等提示均不自动判错。',
    'outside':'outside 列出宽式同表匹配、严格值仅在其他表、仅在表体外或仅宽式可匹配的地址。宽式额外接受缺整数位和符号后空白。无表引却全篇表体唯一只记次数。exclusions 另列严格数涉及重复、多数字单元、多表或未解析时的排除明细。文先只入 strict。',
    'layout':'layout 记录独立展开遇到的异常。unsupported_layout 只核查是否存在可解释的结构困难，不强行恢复被排除的篇目。',
    'check':'check 仅检验同样输入下报告逐字节一致。参考异常须另看 issues 和 issue_counts。'
}


def sha(f):
    with f.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def digest(s):
    return sha256(s.encode()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def txt(e):
    return ''.join(e.itertext())


def norm(v):
    return v.replace('−','-')


def broad_norm(v):
    v = re.sub(r'[ \t\u00a0]+','',norm(v))
    return re.sub(r'^([+-]?)\.',r'\g<1>0.',v)


def table_tag(e):
    name = e.tag.removeprefix(HTML)
    return name if name in TABLE else e.tag


def compare(out, what, expected, saved, **where):
    if expected != saved:
        out.append(dict(issue=what,expected=expected,saved=saved,**where))


def xrefs(node, start):
    """Track exact character offsets through XML text, subelements and tails."""
    refs = []
    def walk(e, x):
        a = x
        x += len(e.text or '')
        for child in e:
            x = walk(child,x)+len(child.tail or '')
        if e.tag == 'xref' and e.get('ref-type') == 'table':
            refs.append(dict(rid=e.get('rid'),label=txt(e),span=[a,x]))
        return x
    assert walk(node,start) == start+len(txt(node))
    return sorted(refs,key=lambda x:x['span'])


def inventory(body):
    """A fresh XML walk, with original p, tr and child-cell ordinals."""
    pids = {node:i for i,node in enumerate(body.iter('p'))}
    wraps = {w:i for i,w in enumerate(body.iter('table-wrap'))}
    parts, paras, cells, special = [], [], [], []
    grids, ids = set(), set()
    pos = 0
    counts = Counter()
    def emit(e,sep='\n'):
        nonlocal pos
        if parts:
            parts.append(sep)
            pos += 1
        a = pos
        s = txt(e)
        parts.append(s)
        pos += len(s)
        return a,pos
    def grid(w,t,tid):
        grids.add(tid)
        rows = [z for z in t.iter() if table_tag(z)=='tr']
        valid = {r for q in t if table_tag(q)=='tbody' for r in q.iter() if table_tag(r)=='tr'}
        for i,tr in enumerate(rows):
            for j,td in enumerate(tr):
                if table_tag(td) not in ('td','th'):
                    continue
                a,b = emit(td,'\t' if j else '\n')
                ok = table_tag(td)=='td' and tr in valid
                counts['tbody' if ok else 'outside'] += 1
                if table_tag(td)=='td' and not ok:
                    counts['outside_tbody'] += 1
                cells.append(dict(w=wraps.get(w),table=tid,cell=[i,j],span=[a,b],
                                  in_scope=ok,display=txt(td)))
    def visit(e):
        if e.tag == 'p':
            a,b = emit(e)
            paras.append(dict(p=pids[e],span=[a,b],refs=xrefs(e,a)))
        elif e.tag in ('table-wrap','fig'):
            tid = e.get('id')
            if not tid:
                if e.tag == 'table-wrap':
                    special.append(['missing_id',wraps[e]])
                return
            if tid in ids:
                special.append(['duplicate_id',tid])
            ids.add(tid)
            for z in e:
                if z.tag in ('label','caption','table-wrap-foot'):
                    emit(z)
                elif table_tag(z)=='table':
                    grid(e,z,tid)
                elif z.tag=='alternatives' and e.tag=='table-wrap':
                    actual = [u for u in z if table_tag(u)=='table']
                    if len(actual) > 1:
                        special.append(['multiple_alternatives',tid])
                    if actual:
                        counts['alternatives'] += 1
                        if any(u is not actual[0] and u.find('.//p') is not None for u in z):
                            special.append(['changed_p_ordinals',tid])
                        grid(e,actual[0],tid)
        elif e.tag in ('title','disp-formula','label'):
            emit(e)
        elif e.tag not in ('graphic','inline-graphic','media','alternatives'):
            for z in e:
                visit(z)
    for wrap,wid in wraps.items():
        for no,e in enumerate(wrap.iter()):
            if e.tag.rsplit('}',1)[-1] in TABLE and table_tag(e) not in TABLE:
                special.append(['unhandled_namespace',wid,no,e.tag])
        direct = sum(table_tag(z)=='table' for z in wrap)
        alt = sum(table_tag(z)=='table' for alt in wrap.findall('alternatives') for z in alt)
        if direct+alt>1:
            special.append(['multiple_tables',wid,direct,alt])
        counts['direct'] += direct
        counts['alt'] += alt
    counts['raw'] = sum(table_tag(z)=='table' for z in body.iter())
    if counts['raw'] != counts['direct'] + counts['alt']:
        special.append(['unmapped_table',counts['raw'],counts['direct'],counts['alt']])
    visit(body)
    if len(grids) != counts['raw']:
        special.append(['grid_count',counts['raw'],len(grids)])
    s = ''.join(parts)
    assert len(s) == pos
    for p in paras:
        for ref in p['refs']:
            assert s[slice(*ref['span'])] == ref['label']
    return s,paras,cells,grids,special,counts


def pairs(s, paras, cells, grids):
    by = defaultdict(list)
    across, outside, broad = defaultdict(list),defaultdict(list),defaultdict(list)
    hist, hints, exclusions = Counter(),Counter(),[]
    edges, watch = [], []
    for cell in cells:
        text = cell['display']
        a,b = cell['span']
        assert text == s[a:b]
        loc = [cell['table'],*cell['cell']]
        for m in BROAD.finditer(text):
            broad[broad_norm(m[0])].append([*loc,m.start(),m.end(),cell['in_scope']])
        found = list(NUM.finditer(text))
        for m in found:
            value = norm(m[0])
            point = [*loc,m.start(),m.end()]
            if not cell['in_scope']:
                outside[value].append(point)
                continue
            across[value].append(point)
            by[cell['table'],value].append((cell,[a+m.start(),a+m.end()],len(found)))
    for p in paras:
        l,r = p['span']
        tidset = {q['rid'] for q in p['refs']}
        tid = next(iter(tidset)) if len(tidset)==1 else None
        text = s[l:r]
        positions = list(NUM.finditer(text))
        strict = {m.span() for m in positions}
        values = Counter(norm(m[0]) for m in positions)
        for m in BROAD.finditer(text):
            if m.span() in strict:
                continue
            v = broad_norm(m[0])
            matches = [addr for addr in broad.get(v,[]) if addr[0] in tidset]
            hints['loose_decimal'] += 1
            if matches:
                hints['loose_same_table'] += 1
                watch.append(dict(kind='loose_same_table',p=p['p'],dst=[l+m.start(),l+m.end()],
                                  literal=m[0],refs=p['refs'],possible=matches))
        for m in positions:
            key = norm(m[0])
            dst = [l+m.start(),l+m.end()]
            options = by.get((tid,key),[])
            count = len(options)
            where = dict(p=p['p'],dst=dst,key=key)
            if not tidset:
                why = 'no_xref'
            elif len(tidset)>1:
                why = 'multiple_refs'
            elif tid not in grids:
                why = 'unresolved'
            elif not count:
                why = 'no_value'
            elif count>1 and values[key]>1:
                why = 'repeat_both'
            elif count>1:
                why = 'repeat_table'
            elif values[key]>1:
                why = 'repeat_prose'
            elif options[0][2] != 1:
                why = 'multi_cell'
            elif options[0][1][1] > dst[0]:
                why = 'prose_first'
            else:
                why = 'table_first'
            hist[why] += 1
            other = [a for a in across.get(key,[]) if a[0] != tid]
            alternatives = [a for a in outside.get(key,[]) if a[0] in tidset]
            if why != 'table_first':
                if why in ('repeat_both','repeat_table','repeat_prose','multi_cell','multiple_refs','unresolved'):
                    exclusions.append(dict(**where,reason=why,refs=p['refs'],in_paragraph=values[key],
                            cells=[a for a in across.get(key,[]) if a[0] in tidset]))
                if why=='no_xref' and len(across.get(key,[]))==1:
                    hints['unique_elsewhere_no_xref'] += 1
                if why=='no_value':
                    loose_cells = [a for a in broad.get(key,[]) if a[0]==tid and a[-1]]
                    if loose_cells:
                        hints['loose_table_only'] += 1
                        watch.append(dict(**where,kind='loose_table_only',refs=p['refs'],possible=loose_cells))
                    if other:
                        hints['only_other_table'] += 1
                        watch.append(dict(**where,kind='only_other_table',refs=p['refs'],
                                          possible=other,n=len(other)))
                    if alternatives:
                        hints['outside_body_only'] += 1
                        watch.append(dict(**where,kind='outside_body_only',possible=alternatives,refs=p['refs']))
                continue
            cell,src,_ = options[0]
            raw = s[slice(*src)]
            assert norm(raw)==key and src[1] <= dst[0]
            signs = []
            if other:
                signs.append('also_other_table')
            if alternatives:
                signs.append('also_header')
            if raw != m[0]:
                signs.append('sign_variant')
            if len(p['refs'])>1:
                signs.append('repeated_same_ref')
            if not any(x['span'][1]<=dst[0] for x in p['refs']):
                signs.append('reference_after_target')
            if re.search(r'\d',NUM.sub('',cell['display'])):
                signs.append('extra_digits_cell')
            if NUM.sub('',cell['display']).strip():
                signs.append('decorated')
            hints.update(signs)
            edges.append(dict(src=src,dst=dst,group=[p['p'],tid],key=key,cell=cell['cell'],
                              display=cell['display'],w=cell['w'],refs=p['refs'],
                              in_cell=[x-cell['span'][0] for x in src],
                              other_table_count=len(other),other_tables=sorted({a[0] for a in other}),
                              flags=signs))
    prev = Counter()
    edges.sort(key=lambda e:e['dst'])
    for x in edges:
        k = tuple(x['group'])
        x['earlier_whole'] = prev[k]
        prev[k] += 1
    assert hist['table_first']==len(edges)
    assert sum(hist.values())==sum(sum(1 for _ in NUM.finditer(s[l:r]))
                                    for p in paras for l,r in [p['span']])
    return edges,dict(hist),dict(hints),watch,exclusions


def dimensions(items):
    groups = Counter(tuple(x['group']) for x in items)
    return dict(items=len(items),groups=len(groups),multi=sum(k>=2 for k in groups.values()),
                multi_items=sum(k for k in groups.values() if k>=2),
                pairs=sum(k*(k-1)//2 for k in groups.values()))


def project(e,start):
    return dict(kind='num',orientation='table_first',src=[k-start for k in e['src']],
                dst=[k-start for k in e['dst']],group=e['group'],key=e['key'],cell=e['cell'],
                display=e['display'],earlier_whole=e['earlier_whole'])


def inspect(body,record,get_text):
    diff = []
    reason = record.get('reason')
    overview = dict(reason=reason,issues=diff)
    hosts = [i for i,p in enumerate(body.iter('p')) if p.find('.//table-wrap') is not None]
    compare(diff,'nested',bool(hosts),reason=='nested')
    if hosts:
        overview.update(excluded='nested',hosts=hosts)
        compare(diff,'nested_has_window',False,bool(record.get('picks')))
        return overview
    s,paras,cells,grids,exceptions,counts = inventory(body)
    overview.update(layout=exceptions,structure=dict(counts))
    if reason=='unsupported_layout':
        overview['excluded'] = reason
        compare(diff,'unsupported_has_window',False,bool(record.get('picks')))
        if not exceptions:
            compare(diff,'unexplained_layout_exclusion',True,False)
        return overview
    full,hist,flags,watch,exclusions = pairs(s,paras,cells,grids)
    meta = dimensions(full)
    overview.update(full=meta,strict=hist,flags=flags,outside=watch,exclusions=exclusions,edges=full)
    for field,k in [('whole_edges','items'),('whole_groups','groups')]:
        compare(diff,field,meta[k],record.get(field))
    if 'tables' in record:
        for k in ('raw','direct','alt','tbody','outside_tbody'):
            compare(diff,k+'_count',counts[k],record['tables'].get(k,0))
    if 'drops' in record:
        for k,sub in [('not_in_table',['no_value']),('not_unique',['repeat_both','repeat_table','repeat_prose']),
                      ('multi_value_cell',['multi_cell'])]:
            compare(diff,k,sum(hist.get(v,0) for v in sub),record['drops'].get(k,0))
    picked = record.get('picks',{}).get(MODE)
    if not picked:
        for e in full:
            e['coverage'] = 'no_window'
        expected = ['few'] if len(full)<2 else ['no_window','cap'] if meta['multi'] else ['no_window']
        if reason not in expected:
            compare(diff,'excluded_reason',expected,reason)
        return overview
    compare(diff,'window_reason',None,reason)
    a,b = picked['bounds']
    h = picked['hash']
    raw = get_text(h)
    compare(diff,'window_hash',h,digest(raw))
    compare(diff,'window_slice',digest(s[a:b]),digest(raw))
    if not 0 <= a < b <= len(s):
        compare(diff,'window_bounds',[0,len(s)],[a,b])
    visible = []
    matches = {(m.start()+a,m.end()+a) for m in NUM.finditer(raw)}
    original = {m.span() for m in NUM.finditer(s)}
    overview.update(hash=h,bounds=[a,b],cut_numbers=[])
    for x,y in sorted(matches-original):
        overview['cut_numbers'].append(dict(span=[x,y],literal=s[x:y],
            enclosing=[list(pt) for pt in sorted(original) if pt[0]<=x and pt[1]>=y],
            later_targets=sum(v['dst'][0] >= y for v in full if v['dst'][1]<=b and v['src'][0]>=a)))
    for e in full:
        src,dst = tuple(e['src']),tuple(e['dst'])
        why = ('source_left' if src[0]<a else 'target_right' if dst[1]>b else
               'window_regex' if src not in matches or dst not in matches else 'visible')
        e['coverage'] = why
        if why != 'visible':
            continue
        visible.append(e)
        e['xref_in_window'] = any(a<=v['span'][0]<v['span'][1]<=b for v in e['refs'])
        e['xref_at_pre'] = any(a<=v['span'][0]<v['span'][1]<=dst[0] for v in e['refs'])
        src_raw,dst_raw = (raw[l-a:r-a] for l,r in (src,dst))
        compare(diff,'normalized_cell',e['key'],norm(src_raw),dst=e['dst'])
        compare(diff,'normalized_target',e['key'],norm(dst_raw),dst=e['dst'])
        compare(diff,'raw_cell',e['display'][slice(*e['in_cell'])],src_raw,dst=e['dst'])
    overview['visible'] = dimensions(visible)
    if not overview['visible']['multi']:
        compare(diff,'no_eligible_group',True,False)
    overview['visible_flags'] = dict(Counter(x for e in visible for x in e['flags']))
    overview['visible_flags']['xref_missing_from_window'] = sum(not e['xref_in_window'] for e in visible)
    overview['visible_flags']['xref_missing_before_target'] = sum(not e['xref_at_pre'] for e in visible)
    index = defaultdict(list)
    for saved in picked['edges']:
        index[tuple(saved['dst'])].append(saved)
    for e in visible:
        expected = project(e,a)
        candidates = index[tuple(expected['dst'])]
        if not candidates:
            compare(diff,'omitted_reference',expected,None,dst=e['dst'])
            continue
        saved = candidates.pop(0)
        for k,val in expected.items():
            compare(diff,'wrong_'+k,val,saved.get(k),dst=e['dst'])
    for remaining in index.values():
        for spurious in remaining:
            where = [x+a for x in spurious['dst']]
            detail = [v for v in exclusions if v['dst']==where]
            compare(diff,'unexpected_reference',None,spurious,dst=where,excluded=detail)
    return overview


def pack_record(record):
    return zlib.compress(json.dumps(record,ensure_ascii=False,allow_nan=False,
                                    separators=(',',':')).encode(),1)


def chunks(head,record_lines):
    yield (json.dumps(head,ensure_ascii=False,allow_nan=False,separators=(',',':'))[:-1]+',"papers":{').encode()
    for i,(k,entry) in enumerate(record_lines.items()):
        yield ((',' if i else '')+json.dumps(k)+':').encode()
        yield zlib.decompress(entry)
    yield b'}}'


def run(write):
    if not __debug__:
        raise RuntimeError('assertions required')
    dest = P/'audit_a.json'
    if write and dest.exists():
        raise FileExistsError(dest)
    folder = P/'numeric'
    pins = {f:sha(f) for f in (Path(__file__),P/'source_lock.json',P/'sources.json',
                                folder/'input.json',folder/'private.json')}
    lock = read(P/'source_lock.json')
    plan = read(folder/'input.json')
    assert lock['source'] == pins[P/'sources.json'] and plan['source'] == pins[P/'source_lock.json']
    assert plan['graph'] == pins[folder/'private.json']
    docs = read(folder/'private.json')
    inputs = read(P/'sources.json')
    totals = defaultdict(Counter)
    issues = []
    def text(h):
        if not re.fullmatch(r'[0-9a-f]{64}',h):
            raise ValueError('invalid window identifier')
        return (folder/'text'/(h+'.txt')).read_bytes().decode()
    compare(issues,'document_index',sorted(inputs),sorted(docs))
    compare(issues,'source_count',len(inputs),lock['counts']['accepted'])
    compare(issues,'paper_count',len(inputs),plan['counts']['papers'])
    hashes = []
    record_lines = {}
    for name,ref in sorted(inputs.items()):
        path = D/ref['path']
        assert sha(path) == ref['source']
        root = ET.parse(path).getroot()
        doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()
        actual = docs.get(name,{})
        result = inspect(root.find('body'),actual,text)
        compare(issues,'doi',doi,ref['doi'],doc=name)
        for k,v in [('doi',doi),('path',ref['path']),('xml',ref['source'])]:
            compare(issues,k,v,actual.get(k),doc=name)
        if 'hash' in result:
            hashes.append(result['hash'])
        issues.extend(dict(doc=name,**x) for x in result.pop('issues'))
        totals['papers'][result['reason'] or 'selected'] += 1
        for k in ('full','visible','strict','flags','visible_flags','structure'):
            totals[k].update(result.get(k,{}))
        for k in ('full','visible'):
            for unit in ('items','multi'):
                totals[k][unit+'_papers'] += int(bool(result.get(k,{}).get(unit)))
        totals['coverage'].update(v.get('coverage','no_window') for v in result.get('edges',[]))
        totals['boundaries']['new_decimals'] += len(result.get('cut_numbers',[]))
        result.update(doi=doi)
        record_lines[name] = pack_record(result)
    compare(issues,'window_index',sorted(hashes),plan['order'])
    compare(issues,'window_count',len(hashes),plan['included'])
    compare(issues,'scheduled_windows',len(hashes),plan['counts'].get(MODE,0))
    compare(issues,'scheduled_edges',totals['visible']['items'],plan['counts'].get(MODE+'_n',0))
    assert sum(totals['papers'].values())==len(inputs)
    assert totals['full']['items']==totals['strict']['table_first']==sum(totals['coverage'].values())
    assert totals['visible']['items']==totals['coverage']['visible']
    assert all(sha(f)==h for f,h in pins.items())
    head = dict(source=pins[Path(__file__)],manifest=pins[folder/'input.json'],graph=plan['graph'],
                source_lock=plan['source'],counts=dict(totals),issues=issues,
                issue_counts=dict(Counter(v['issue'] for v in issues)),notes=NOTES)
    # Keep only compressed per-paper records and check the exact byte stream.
    if write:
        with dest.open('xb') as f:
            for part in chunks(head,record_lines):
                f.write(part)
    with dest.open('rb') as f:
        for part in chunks(head,record_lines):
            assert f.read(len(part)) == part
        assert not f.read(1)
    print(sha(dest),dict(totals),head['issue_counts'],flush=True)
    return head


def selftest():
    """No real inputs, files, tokenizers or model imports."""
    body = ET.fromstring('''<body xmlns:h="http://www.w3.org/1999/xhtml">
      <table-wrap id="T1"><caption><p>Cap</p></caption><table>
      <thead><tr><th>Col</th><td>6.66</td></tr></thead>
      <tbody><tr><td>11.11</td><td> −<i>2.22</i>* </td><td>3.33</td></tr></tbody>
      </table></table-wrap>
      <table-wrap id="T2"><alternatives><graphic/><h:table><h:tbody><h:tr>
      <h:td>3.33</h:td></h:tr></h:tbody></h:table></alternatives></table-wrap>
      <p>11.11 -2.22 3.33 <xref ref-type="table" rid="T1"><b>T</b>1</xref> and <xref ref-type="table" rid="T1">T1</xref></p>
    </body>''')
    raw = 'Cap\nCol\t6.66\n11.11\t −2.22* \t3.33\n3.33\n11.11 -2.22 3.33 T1 and T1'
    assert inventory(body)[0] == raw
    # Both manual reference positions are relative to a slice starting inside 11.11.
    edge1 = dict(kind='num',orientation='table_first',src=[6,11],dst=[30,35],
                 group=[1,'T1'],key='-2.22',cell=[1,1],display=' −2.22* ',earlier_whole=1)
    edge2 = dict(kind='num',orientation='table_first',src=[14,18],dst=[36,40],
                 group=[1,'T1'],key='3.33',cell=[1,2],display='3.33',earlier_whole=2)
    base = dict(whole_edges=3,whole_groups=1,tables=dict(raw=2,direct=1,alt=1,tbody=4,
                outside_tbody=1),drops={})
    def review(edges, stop=64):
        window = raw[14:stop]
        pick = dict(bounds=[14,stop],hash=digest(window),edges=edges)
        return inspect(body,dict(**base,picks={MODE:pick}),{digest(window):window}.__getitem__)
    ok = review([edge2,edge1])
    assert not ok['issues'] and not ok['layout'], ok
    assert ok['full']==dict(items=3,groups=1,multi=1,multi_items=3,pairs=3)
    assert ok['visible']==dict(items=2,groups=1,multi=1,multi_items=2,pairs=1)
    assert [q['coverage'] for q in ok['edges']]==['source_left','visible','visible']
    assert [r['span'] for r in ok['edges'][1]['refs']]==[[55,57],[62,64]]
    assert ok['cut_numbers']==[dict(span=[14,18],literal='1.11',enclosing=[[13,18]],later_targets=2)]
    assert ok['visible_flags']==dict(repeated_same_ref=2,reference_after_target=2,
               also_other_table=1,decorated=1,sign_variant=1,xref_missing_from_window=0,
               xref_missing_before_target=2)
    end = review([edge1,edge2],54)
    assert not end['issues'] and end['visible_flags']['xref_missing_from_window']==2
    bad = review([dict(edge1,cell=[0,1],src=[6,10],key='2.22',earlier_whole=0,
                  display='2.22',orientation='prose_first'),dict(edge2,dst=[36,39])])
    assert {x['issue'] for x in bad['issues']}=={'wrong_cell','wrong_src','wrong_key',
            'wrong_earlier_whole','wrong_display','wrong_orientation','omitted_reference',
            'unexpected_reference'}
    assert [x['issue'] for x in review([edge1,edge2,edge2])['issues']]==['unexpected_reference']
    assert [x['issue'] for x in review([edge1])['issues']]==['omitted_reference']
    def no_read(h):
        raise AssertionError(h)
    omitted = inspect(body,dict(**base,reason='cap',picks={}),no_read)
    assert not omitted['issues'] and all(v['coverage']=='no_window' for v in omitted['edges'])
    assert inspect(body,dict(reason='unsupported_layout'),no_read)['issues'][0]['issue']=='unexplained_layout_exclusion'
    nested = ET.fromstring('<body><p><table-wrap/></p></body>')
    assert inspect(nested,dict(reason='nested'),no_read)['hosts']==[0]
    missing = ET.fromstring('<body><table-wrap><table/></table-wrap></body>')
    explained = inspect(missing,dict(reason='unsupported_layout'),no_read)
    assert explained['layout'] and not explained['issues']
    mixed = ET.fromstring('''<body>
      <p><xref ref-type="table" rid="a">A</xref> 0.11</p>
      <table-wrap id="a"><table><thead><tr><td>0.88</td></tr></thead>
       <tbody><tr><td>0.11</td><td>0.22</td><td>0.22</td><td>0.33</td>
       <td>0.44, 0.45</td><td>.55</td><td>0.66</td><td>0.77</td><td>0.77</td></tr></tbody>
      </table></table-wrap>
      <table-wrap id="b"><table><tbody><tr><td>0.99</td></tr></tbody></table></table-wrap>
      <p><xref ref-type="table" rid="a">A</xref> 0.22 0.33 0.33 0.44 0.55 .66 0.77 0.77 0.88 0.99</p>
      <p><xref ref-type="table" rid="a">A</xref><xref ref-type="table" rid="b">B</xref> 0.11</p>
      <p><xref ref-type="table" rid="c">C</xref> 0.11</p><p>0.11</p>
    </body>''')
    rec = dict(reason='few',whole_edges=0,whole_groups=0,
               drops=dict(not_in_table=3,not_unique=5,multi_value_cell=1))
    audit = inspect(mixed,rec,no_read)
    assert not audit['issues'], audit
    assert audit['strict']==dict(prose_first=1,repeat_table=1,repeat_prose=2,multi_cell=1,
          no_value=3,repeat_both=2,multiple_refs=1,unresolved=1,no_xref=1)
    assert len(audit['exclusions'])==8 and len(audit['outside'])==4
    assert audit['flags']==dict(loose_decimal=1,loose_same_table=1,loose_table_only=1,
                              outside_body_only=1,only_other_table=1,unique_elsewhere_no_xref=1)
    header = dict(notes=NOTES,issues=bad['issues'])
    papers = {'一':ok,'二':audit}
    encoded = {k:pack_record(v) for k,v in papers.items()}
    assert json.loads(b''.join(chunks(header,encoded)))==dict(**header,papers=papers)
    assert json.loads(b''.join(chunks(header,{})))==dict(**header,papers={})
    print('audit_a selftest OK')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    if sys.argv[1:] == ['selftest']:
        selftest()
    elif sys.argv[1:] in (['write'],['check']):
        run(sys.argv[1]=='write')
    else:
        raise SystemExit('audit_a.py selftest | write | check')
