"""Independent source audit for already aligned occurrences. Standard library, one XML at a time.
python -B -X utf8 column_audit.py selftest | (preview|write|check) (old|ext)
No model files, readers, source download or project imports. write uses exclusive creation.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import re
import sys

HERE = Path(__file__).resolve().parent
SCALE = HERE.parents[2]
D = re.compile(r'(?<![\w.+−-])(?:[+−-][ \t\u00a0\u2009\u202f]*)?(?:[0-9]+)?\.[0-9]{2,}(?!\w|\.[0-9])')
ARROW = re.compile(r'(?:[-=]+>|[→⇒⟶➜➔➝⟹➞⟾➙➛⟼⟿⇢⭢⮕➟➠➤])')
DASH = '–—‑‒﹣－'
NUM = r'[+−-]?\s*(?:[0-9]+)?\.[0-9]+'
RANGE = re.compile(r'(?P<x>'+NUM+r')\s*(?P<op>[,;~–—−-]|\bto\b|\band\b)\s*(?P<y>'+NUM+r')', re.I)
HYP = re.compile(r'\bH[M]?\d+[a-z]?\b', re.I)


def digest(s):
    return sha256(s).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def plain(node):
    return ''.join(node.itertext()).strip() if node is not None else ''


def norm(s):
    return ' '.join(s.lower().split())


def compact(s):
    return re.sub(r'[^a-z0-9βß]+', '', s.lower())


def canonical(s):
    s = ''.join(s.split()).replace('−', '-').lstrip('+')
    return ('-' if s.startswith('-') else '') + ('0' if s.lstrip('-').startswith('.') else '') + s.lstrip('-')


def numbers(s):
    return [(canonical(m[0]), m.start(), m.end()) for m in D.finditer(s)]


def de_xhtml(root):
    for node in root.iter():
        if node.tag.startswith('{http://www.w3.org/1999/xhtml}'):
            node.tag = node.tag.rsplit('}', 1)[1]


def source_path(key, batch, sources):
    if batch == 'old':
        wave, code = key.split('/')
        directory = {'hold': 'decisions/raw', 'main': 'follow/raw', 'extra': 'follow/extra/raw',
                     'long': 'new/plos' if code.startswith('dev_') else 'hold/raw'}[wave]
        return SCALE / directory / (code.removesuffix('_prose_first').split('_')[-1]+'.xml')
    # Only reached on separate, explicit ext invocation. Require the locked XML digest below.
    p = Path(sources[key]['path'])
    candidates = [p] if p.is_absolute() else [d / p for d in HERE.parents]
    files = {q.resolve() for q in candidates if q.is_file()}
    require(len(files) == 1, f'non-unique or missing XML for {key}: {p}')
    return files.pop()


def make_grid(table):
    """Use actual tr child offsets, including blank stubs, and one origin per merged cell."""
    rows = list(table.iter('tr'))
    parents = {v: u for u in table.iter() for v in u}
    grid = [dict() for _ in rows]
    anchors = {}
    heads = []
    issues = []
    for r, row in enumerate(rows):
        p = parents[row]
        if p.tag == 'thead' or (len(row) and all(c.tag == 'th' for c in row) and
                                (not r or r-1 in heads)):
            heads.append(r)
        col = 0
        for j, c in enumerate(row):
            if c.tag not in ('th', 'td'):
                issues.append(['non_cell_child', r, j, c.tag])
                continue
            while col in grid[r]:
                col += 1
            w = int(c.get('colspan', '1'))
            h = int(c.get('rowspan', '1'))
            if h == 0:
                h = 1
                while r+h < len(rows) and parents[rows[r+h]] is p:
                    h += 1
            require(0 < w <= 1000 and 0 < h <= 10000, f'invalid span {r},{j}')
            if r+h > len(rows) or parents[rows[min(r+h, len(rows))-1]] is not p:
                issues.append(['rowspan_crosses_group', r, j, h])
            z = dict(rc=[r, j], cols=[col, col+w], rows=[r, r+h], text=plain(c))
            markers = [[e.tag, plain(e), e.get('rid')] for e in c.iter() if e.tag in ('sup','xref','sub')]
            if markers:
                z['marks'] = markers
            anchors[r, j] = z
            for rr in range(r, min(r+h, len(rows))):
                for cc in range(col, col+w):
                    if cc in grid[rr]:
                        issues.append(['overlap', r, j, rr, cc])
                    grid[rr][cc] = z
            col += w
    width = max((max(g, default=-1) + 1 for g in grid), default=0)
    for r, g in enumerate(grid):
        if len(g) != width:
            issues.append(['ragged', r, len(g), width])
    return grid, anchors, heads, issues


def unique(cells):
    return list({tuple(c['rc']): c for c in cells if c is not None}.values())


def effect(s):
    """Only explicit effect words count. Mixed labels are not assigned to either column."""
    s = norm(s)
    tags = set(re.findall(r'(?<![a-z])(indirect|direct|total)(?=[^a-z]|effects?|$)', s))
    if len(tags) == 1:
        return tags.pop()
    if tags:
        return 'mixed'
    return 'unspecified'


def contexts(grid, heads):
    """Record active subheadings, panel dividers and rowspans separately."""
    active = list(heads)
    section = []
    out = []
    for r, line in enumerate(grid):
        arrived = [c for c in unique(line.values()) if c['rc'][0] == r and c['text']]
        inherited = [c for c in unique(line.values()) if c['rc'][0] < r and c['text']]
        flat = ' '.join(c['text'] for c in arrived)
        if r not in heads and not ARROW.search(flat) and not numbers(flat):
            headers = [c for c in arrived if re.search(
                r'^(?:β|b|s[. ]?e|[tpz]|effect|lower|upper|estimate|coefficient|.*(?:llci|ulci))\b',
                norm(c['text']))]
            if len(arrived) >= 3 and len(headers) >= 2:
                active = [r]
                if effect(arrived[0]['text']) in ('indirect', 'direct', 'total'):
                    section = [arrived[0]]
            elif arrived:
                section = arrived
        out.append((active[:], section[:], inherited))
    return out


def header_for(grid, head, cell):
    return unique(grid[r].get(c) for r in head for c in range(*cell['cols']))


def brief(c):
    return [*c['rc'], c['text']]


def family(cell, head, path_head, row, section, inherited, caption):
    def pick(cells):
        return [brief(c) for c in cells if effect(c['text']) in ('direct','indirect','total')]
    levels = [('column', pick(head)), ('row', pick([c for c in row if c is not cell and not ARROW.search(c['text'])])),
              ('rowspan', pick(inherited)), ('section', pick(section)), ('path_header', pick(path_head))]
    # Body panels can replace a spanning top title (e.g. Direct Relationship).
    if levels[3][1]:
        levels[0] = ('column', pick([c for c in head if c['cols'][1]-c['cols'][0] == 1]))
    levels = [(src, ev) for src, ev in levels if ev]
    title = effect(caption)
    if levels:
        src, ev = levels[0]
        tags = {effect(e[-1]) for e in ev}
        kind = next(iter(tags)) if len(tags) == 1 else 'mixed'
    else:
        src, kind = 'none', 'unspecified'
    return dict(explicit=kind, basis=src, evidence=levels, title_only=title,
                conjecture='possible_indirect_by_path_only' if kind == 'unspecified' else None)


def endpoint(head):
    h = compact(head)
    if re.search(r'llci|llcl|^lower|^cimin|^cilower|lowerlimit', h):
        return 'lower'
    if re.search(r'ulci|ulcl|^upper|^cimax|^ciupper|upperlimit', h):
        return 'upper'
    return None


def table_role(head, s, a, b, rank, count, subcol):
    """Read the leaf first, then marked positions inside one cell. Never use paragraph text."""
    full = ' '.join(h['text'] for h in head)
    leaf = head[-1]['text'] if head else ''
    h = compact(leaf)
    ci = re.search(r'\bci\b|confidence interval|bcci|llci|ulci|\d%ci', full, re.I)
    if s[b:].lstrip().startswith('%'):
        return 'percentage', 'percent_sign'
    if re.match(r'^t\s*\(\s*p\s*\)', norm(leaf)):
        if '(' in s[:a] and ')' in s[b:]:
            return 'p', 't(p)_inside'
        return 't', 't(p)_outside'
    if h in ('bse', 'βse', 'estimatese', 'coefficientse'):
        if '(' in s[:a] and ')' in s[b:]:
            return 'se', 'B(SE)_inside'
        return 'estimate', 'B(SE)_outside'
    if re.search(r'^(?:male|female)?(?:β|b)|effects?', h) and ci and count >= 3 and rank == 0 and '[' in s[b:]:
        return 'estimate', 'before_bracket'
    if h in ('p','pvalue','pvalues','probability','sig','significance'):
        return 'p', 'header'
    if re.fullmatch(r'[tz](?:values?|statistics?|stats?|score)?(?:ostdev)?', h):
        return h[0], 'header'
    if h in ('se','bootse','standarderror','standarderrors','stderr','stddeverror','standarderrorse'):
        return 'se', 'header'
    if h in ('sd','stdev','standarddeviation','standarddeviationstdev'):
        return 'sd', 'header'
    if ci and count in (2, 3) and rank >= count-2:
        return ['lower','upper'][rank-count+2], 'interval_order_in_cell'
    bound = endpoint(leaf)
    if bound:
        return bound, 'header'
    if ci and subcol in (0,1):
        return ['lower','upper'][subcol], 'interval_order_under_span'
    if h in ('originalsampleo', 'originalsample'):
        return 'original_sample', 'header'
    if ('estimate' in h or 'estimation' in h or 'coefficient' in h or
            h in ('b','β','ß','beta','stdbeta','standardizedbeta','βvalue','effect','effectsize','effectvalue',
                  'directeffect','indirecteffect','totaleffect','indirecteffects','totaleffects','directeffects')):
        if '=' in s and '=' not in s[:a]:
            return 'other', 'operand'
        return 'estimate', 'header'
    if 'proportion' in h or 'percentage' in h:
        return 'other', 'relative_measure_no_percent_sign'
    return 'unknown', 'unknown'


# Same-print candidate analysis is deliberately downstream of prose-only classification.
PROSE_LABELS = (
    ('se', r'\bS\.?\s*E\.?|\bstandard error|\bBootSE'),
    ('sd', r'\bS\.?\s*D\.?|\bstandard deviation'),
    ('p', r'\bp(?:[-\s]?values?)?'),
    ('t', r'\bt(?:[-\s]?(?:values?|statistics?))?(?:\s*\(\d+\))?'),
    ('z', r'\bz(?:[-\s]?value)?'),
    ('lower', r'\bLLCI|\bCI\s*[-–]?\s*Min|\blower (?:limit|bound)'),
    ('upper', r'\bULCI|\bCI\s*[-–]?\s*Max|\bupper (?:limit|bound)'),
    ('estimate', r'β(?:[-\s]?value)?|\bb|\b(?:bootstrap )?estimate|\beffect(?: value)?|\bcoefficient(?: value)?'),
)
LABELS = [(role, re.compile(r'(?:'+pattern+r')\s*(?:=|<|>|≤|≥|≈|:|of|is|was|being)\s*$', re.I))
          for role, pattern in PROSE_LABELS]
CI_WORD = re.compile(r'confidence intervals?|\b(?:boot)?cis?\b|%cis?\b', re.I)
EFFECT_WORD = re.compile(r'\b(?:indirect|direct|total|mediating|mediation|moderated mediation)\b', re.I)


def syntax(s, a, b):
    pre = s[max(0, a-180):a]
    post = s[b:b+80]
    def answer(role, evidence, cue):
        return dict(role=role, basis=evidence, cue=cue)
    if post.lstrip().startswith('%'):
        return answer('percentage', 'percent_sign', s[a:b]+'%')
    for role, rx in LABELS:
        m = rx.search(pre)
        if m:
            return answer(role, 'local_label', m[0]+s[a:b])
    # A p-values lead-in can govern several explicit arrow clauses in one list.
    lead = re.search(r'\bp[- ]values?\b[^.;]{0,100}\bas follows\s*:\s*', s[max(0,a-480):a], re.I)
    if lead:
        tail = s[max(0,a-480)+lead.end():a]
        if (not re.search(r'\.(?:\s|$)|[;!?]',tail) and re.search(r'\bis\s*$',tail,re.I)
                and len(ARROW.findall(tail.rsplit(',',1)[-1]))==2):
            return answer('p','governing_list', lead[0]+tail+s[a:b])
    for m in RANGE.finditer(s, max(0,a-45), b+45):
        positions = [(m.start(x)+len(m[x])-len(m[x].lstrip()), m.end(x)) for x in ('x','y')]
        if (a,b) not in positions:
            continue
        lo, hi = m.span()
        before, after = s[max(0,lo-175):lo], s[hi:hi+8]
        square = before.rstrip().endswith('[') and after.lstrip().startswith(']')
        cue = CI_WORD.search(before[-65:])
        dash = m['op'] in '~–—-−'
        if (square or (cue and m['op'].lower() in ('to','and')) or
                (dash and CI_WORD.search(before)) or (dash and re.search(r'intervals?\s*=\s*$', before, re.I))):
            return answer(('lower','upper')[positions.index((a,b))],
                          'pair_with_CI' if cue or (dash and CI_WORD.search(before)) else 'pair_layout',
                          before[-28:]+m[0]+after)
    # A coordinated list inherits a marker only over a single conjunction.
    joined = re.search(r'(?:'+NUM+r'|\b0)\s+and\s*$', pre, re.I)
    if joined:
        for role, rx in LABELS:
            m = rx.search(pre[:joined.start()].rstrip())
            if m:
                return answer(role, 'coordination', pre[m.start():]+s[a:b])
    for role, rx in (
        ('p', r'\bp-values?\s+for\b[^.;]{1,165}\bis\s*$'),
        ('estimate', r'\b(?:mediation estimate|(?:in)?direct effect|pathway via)\b[^.;]{0,96}\b(?:was|is)\s*$'),
        ('estimate', r'\b(?:through|via)\s+[\w-]+\s+was\s*$'),
        ('estimate', r'\b(?:total effect values?|indirect effect coefficients?) of [^;()]{0,84}\band\s*$'),
        ('estimate', r'\b(?:total effect values?|indirect effect coefficients?) of\s*$')):
        m = re.search(rx, pre, re.I)
        if m:
            return answer(role, 'phrase', m[0]+s[a:b])
    if re.search(r'[(;]\s*$', pre) and re.match(r'\s*,\s*\[', post):
        return answer('estimate', 'point_before_pair_layout', pre[-20:]+s[a:b]+post[:20])
    return answer('unknown', 'no_safe_label', pre[-45:]+s[a:b]+post[:15])


def parenthetical(s, a, b):
    """Smallest local statistical parenthesis. Do not cross a semicolon or a separate hypothesis."""
    start = s.rfind('(', 0, a)
    end = s.find(')', b)
    if start < 0 or end < 0 or end-start > 260 or ')' in s[start:a] or '(' in s[b:end]:
        return None
    group = s[start+1:end]
    if ';' in group:
        start = max(start, s.rfind(';', start+1, a))
        end = s.find(';', b, end) if ';' in s[b:end] else end
    hints = list(HYP.finditer(s, start+1, end))
    for m in hints:
        if m.start() < a:
            start = m.start()-1
        elif m.start() > b:
            end = m.start()
            break
    return start+1, end


def prose_context(s, a, b):
    out = syntax(s, a, b)
    bounds = parenthetical(s, a, b)
    left = max(0, a-140)
    right = min(len(s), b+66)
    out.update(excerpt=s[left:right], excerpt_span=[left,right],
               effect_words=[m[0] for m in EFFECT_WORD.finditer(s[left:a])])
    if bounds:
        x,y = bounds
        out['block'] = [x,y,s[x:y]]
        out['hypotheses'] = HYP.findall(s[x:y])
    return out


def numerical_risks(s, a, b):
    pre, post = s[:a], s[b:]
    flags = []
    if pre.rstrip().endswith(tuple(DASH)) and not re.search(r'\d\s*['+DASH+r']\s*$', pre):
        flags.append('possible_unparsed_sign')
    if s[a] in '-−' and re.search(r'[\d.]\s*$', pre):
        flags.append('possible_dash_separator')
    if re.search(r'\d[.]\s+$',pre) or re.match(r'^\s+\d(?:\b|$)',post):
        flags.append('possible_split_digit')
    return flags


def compare_local(s, item, prose, row_data, row_hyp, all_nums):
    """Test only uniquely labelled companions in one local block, retaining even failed matches."""
    flags, evidence = [], []
    if 'block' not in prose:
        return flags, evidence
    ids = prose['hypotheses']
    if len(ids) == 1 and len(row_hyp) == 1 and ids[0].lower() != row_hyp[0].lower():
        flags.append('hypothesis_mismatch')
        evidence.append(dict(prose_id=ids[0], row_id=row_hyp[0]))
    start, end, _ = prose['block']
    parsed = defaultdict(list)
    for val, a, b in numbers(s):
        if start <= a and b <= end:
            z = syntax(s, a, b)
            if not re.search(r'[<>≤≥≈]\s*$',s[start:a]) and z['role'] in ('estimate','p','t','z','se','lower','upper'):
                parsed[z['role']].append((val,a,b))
    if any(len(vals)>1 for vals in parsed.values()) or re.search(r'\brespectively\b',prose['block'][2],re.I):
        flags.append('coordinated_block')
        evidence.append(dict(unpaired=dict(parsed)))
        return flags, evidence
    for role, vals in parsed.items():
        cohort = [e for e in row_data if e['role'] == role or (role == 'estimate' and e['role']=='original_sample')]
        if len(vals) != 1 or len(cohort) != 1:
            continue
        val, a, b = vals[0]
        if [a,b] == item['span']:
            continue
        u,v = Decimal(val), Decimal(cohort[0]['n'])
        if u == v:
            continue
        if u * v < 0 and abs(u) == abs(v):
            flags.append('companion_sign_difference')
        else:
            flags.append('companion_print_difference')
        alt = all_nums.get(val, [])
        if alt:
            flags.append('companion_seen_elsewhere')
        evidence.append(dict(role=role, prose=[a,b,s[a:b]], row=cohort[0], cited_exact=alt))
    return flags, evidence


def interval_checks(row_data):
    """Avoid pairing two estimates with one interval. Report arithmetic observations, never corrections."""
    flags = []
    triples = {k:[v for v in row_data if v['role']==k] for k in ('lower','upper','estimate','original_sample')}
    for lo,hi in zip(triples['lower'], triples['upper']):
        if Decimal(lo['n']) > Decimal(hi['n']):
            flags.append(['reversed_endpoints',lo,hi])
        same_cell = [e for e in triples['estimate']+triples['original_sample'] if e['rc']==lo['rc']==hi['rc']]
        same_group = [e for e in triples['estimate']+triples['original_sample']
                      if e.get('heading_effect')==lo.get('heading_effect')==hi.get('heading_effect')
                      and e.get('heading_effect') in ('direct','indirect','total')]
        point = same_cell or same_group or triples['estimate']+triples['original_sample']
        if len(point)==1 and not Decimal(lo['n']) <= Decimal(point[0]['n']) <= Decimal(hi['n']):
            flags.append(['point_outside_printed_pair',point[0],lo,hi])
        if len(point)>1:
            flags.append(['multiple_points_for_pair',point,lo,hi])
            outside = [e for e in point if not Decimal(lo['n']) <= Decimal(e['n']) <= Decimal(hi['n'])]
            if outside:
                flags.append(['ambiguous_point_outside_pair',outside,lo,hi])
    return flags


def ratio_check(vals, grid, active):
    """Literal T(O/STDEV) only, allowing half a last printed unit on all three quantities."""
    def magnitude(s):
        n = abs(Decimal(s))
        half = Decimal('0.5').scaleb(n.as_tuple().exponent)
        return max(Decimal(0), n-half), n+half
    groups = {role:[v for v in vals if v['role']==role] for role in ('original_sample','sd','t')}
    if any(len(g)!=1 for g in groups.values()):
        return None
    o,sd,t = [v[0] for v in groups.values()]
    tc = next(c for c in grid[t['rc'][0]].values() if c['rc']==t['rc'])
    heads = header_for(grid,active,tc)
    if not heads or compact(heads[-1]['text']) not in ('tstatisticsostdev','tstatisticostdev','tostdev'):
        return None
    olo,ohi = magnitude(o['n'])
    slo,shi = magnitude(sd['n'])
    tlo,thi = magnitude(t['n'])
    if slo<=0:
        return None
    return dict(heading=brief(heads[-1]), printed=[o['n'],sd['n'],t['n']],
                ratio_bounds=[str(olo/shi),str(ohi/slo)], t_bounds=[str(tlo),str(thi)],
                disjoint=olo>thi*shi or ohi<tlo*slo)


def inspect_table(wrap, idx):
    grid, cells, heads, issues = make_grid(wrap)
    backdrop = contexts(grid, heads)
    title = plain(wrap.find('caption'))
    notes = [plain(v) for v in wrap.iter('table-wrap-foot')]
    head_rows = sorted({r for ctx in backdrop for r in ctx[0]})
    related = dict(index=idx, label=plain(wrap.find('label')), title=title, notes=notes,
                   grid_alerts=issues, header_rows={r:[c for c in unique(grid[r].values())] for r in head_rows},
                   rows={})
    positions = defaultdict(list)
    values = defaultdict(list)
    paths = defaultdict(list)
    for (r,j), c in cells.items():
        text = c['text']
        if ARROW.search(text):
            paths[tuple(map(norm, ARROW.split(text)))].append([r,j])
        nums = numbers(text)
        head = header_for(grid, backdrop[r][0], c)
        subcol = None
        if head and head[-1]['cols'][1]-head[-1]['cols'][0]==2 and c['cols'][1]-c['cols'][0]==1:
            subcol = c['cols'][0]-head[-1]['cols'][0]
        for rank, (val,a,b) in enumerate(nums):
            positions[val].append([wrap.get('id'),idx,r,j,a,b])
            role, why = table_role(head,text,a,b,rank,len(nums),subcol)
            values[r].append(dict(rc=[r,j], span=[a,b], n=val, role=role, basis=why,
                                  heading_effect=effect(' '.join(h['text'] for h in head))))
    return dict(grid=grid, cells=cells, backdrop=backdrop, meta=related, positions=positions,
                values=values, paths=paths)


def aliases(tables):
    exact, aux, equivalent = defaultdict(list), defaultdict(list), defaultdict(list)
    for tid, t in tables.items():
        for val, locs in t['positions'].items():
            exact[val].extend(locs)
            equivalent[Decimal(val)].extend([[val,loc]for loc in locs])
        for i, txt in enumerate([t['meta']['title']]+t['meta']['notes']):
            for val,a,b in numbers(txt):
                aux[val].append([tid, 'caption' if not i else 'foot', i-1, a,b, txt[max(0,a-22):b+22]])
    return exact, aux, equivalent


def row_snapshot(t, r):
    grid = t['grid']
    active, section, inherited = t['backdrop'][r]
    row = unique(grid[r].values())
    labels = [v['text']for v in row if HYP.fullmatch(v['text'])]
    ar = [v for v in row if ARROW.search(v['text'])]
    own = [v for v in ar if v['rc'][0]==r]
    path = tuple(map(norm, ARROW.split(own[0]['text']))) if len(own)==1 else ()
    path_head = header_for(grid,active,own[0]) if len(own)==1 else []
    vals = t['values'][r]
    local = dict(cells=row, active_headers=active, panel=list(map(brief,section)),
                 carry=list(map(brief,inherited)), hypotheses=labels,
                 arrow_cells=list(map(brief, ar)), path_header=list(map(brief,path_head)),
                 same_path_rows=t['paths'][path], values=vals, interval_checks=interval_checks(vals),
                 ratio_check=ratio_check(vals,grid,active))
    t['meta']['rows'][r] = local
    return local, path, path_head


def audit_item(item, s, p, tables, hist, matching):
    val, (a,b) = item['n'], item['span']
    exact, aux, equivalent = matching
    source = item['source']
    require(len(source)==1, f'aligned source cardinality {source}')
    tid,ti,r,j,x,y = source[0]
    t = tables[tid]
    local, path, path_head = row_snapshot(t,r)
    c = t['cells'][r,j]
    target = [v for v in local['values'] if v['rc']==[r,j] and v['span']==[x,y]]
    require(len(target)==1, f'print missing at {source}')
    v = target[0]
    active, section, inherited = t['backdrop'][r]
    head = header_for(t['grid'],active,c)
    family_ev = family(c, head, path_head, local['cells'], section, inherited, t['meta']['title'])
    prose = prose_context(s,a,b)
    name_hits = [[list(m.span()) for m in re.finditer(
        r'(?<!\w)'+r'\s+'.join(re.escape(w) for w in part.split())+r'(?!\w)', s, re.I)] for part in item['path']]
    checks = dict(index=t['meta']['index']==ti, paragraph_token=(val,a,b) in numbers(s),
                  paragraph_once=hist[val]==1, cited_once=exact[val]==source, cell_token=v['n']==val,
                  grid_origin=all(t['grid'][r].get(n) is c for n in range(*c['cols'])),
                  path_three=len(path)==3 and len(set(path))==3 and all(path),
                  path_matches=list(path)==item['path'],
                  names=all(name_hits) and name_hits==[p['where'][part]for part in item['path']])
    flags = [k+'_failed' for k,ok in checks.items() if not ok]
    if any(e[0]=='overlap' or e[0]=='rowspan_crosses_group' for e in t['meta']['grid_alerts']):
        flags.append('grid_irregular')
    if len(local['arrow_cells'])!=1:
        flags.append('multiple_visible_paths')
    if len(local['same_path_rows'])>1:
        flags.append('path_repeated_rows')
    if any(z['rows'][1]-z['rows'][0]>1 and ARROW.search(z['text']) for z in local['cells']):
        flags.append('merged_path')
    if local['carry']:
        flags.append('rowspan_context')
    if c['rows'][1]-c['rows'][0]>1 or c['cols'][1]-c['cols'][0]>1:
        flags.append('merged_number_cell')
    if c['cols'][0]!=j:
        flags.append('physical_logical_offset')
    if len([z for z in local['values'] if z['rc']==[r,j]])>1:
        flags.append('multiple_values_in_cell')
    if any(z[0] in ('sup','xref') for z in c.get('marks',[])):
        flags.append('marked_number_cell')
    if any(re.search(r'\d',z[1]) for z in c.get('marks',[])):
        flags.append('digit_annotation')
    if aux[val]:
        flags.append('also_in_caption_or_note')
    alt = [z for z in equivalent[Decimal(val)] if z[0]!=val]
    if alt:
        flags.append('other_precision_in_cited_table')
    if local['interval_checks']:
        flags.extend(z[0] for z in local['interval_checks'])
    if local['ratio_check'] and local['ratio_check']['disjoint']:
        flags.append('row_ratio_outside_rounding')
    if v['role']=='unknown' or prose['role']=='unknown':
        flags.append('role_unresolved')
    elif v['role']=='original_sample' and prose['role']=='estimate':
        flags.append('original_sample_vs_estimate')
    elif v['role'] != prose['role']:
        flags.append('role_mismatch')
    if not head:
        flags.append('no_column_header')
    if not (family_ev['explicit'] in ('indirect','direct','total')):
        flags.append('effect_not_explicit_in_headers_or_row')
    if family_ev['explicit'] in ('direct','total'):
        flags.append('direct_or_total_row_or_column')
    for place, raw, start, end in [('cell',c['text'],x,y),('prose',s,a,b)]:
        flags.extend(place+'_'+k for k in numerical_risks(raw,start,end))
    rel, evidence = compare_local(s,item,prose,local['values'],local['hypotheses'],exact)
    flags.extend(rel)
    return dict(n=val, span=[a,b], prose_print=s[a:b], source=source[0], cell_print=c['text'][x:y],
                logical_cols=c['cols'], header=list(map(brief,head)), role=v['role'], role_basis=v['basis'],
                effect=family_ev, path=item['path'], names=name_hits,
                title_or_foot_also=aux[val], other_precision=alt, prose=prose, companions=evidence,
                checks=checks, flags=sorted(set(flags)))


def audit_paper(key, doc, batch, sources, keep):
    f = source_path(key,batch,sources)
    xml = f.read_bytes()
    require(digest(xml)==doc['digest'], f'XML drift {key}')
    root = ET.fromstring(xml)
    del xml
    de_xhtml(root)
    doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]','').strip()
    require(doi.casefold()==doc['doi'].casefold(), f'DOI drift {key}')
    body = root.find('body')
    pars = list(body.iter('p'))
    wraps = list(body.iter('table-wrap'))
    ids = Counter(w.get('id') for w in wraps)
    requested = {tid for p in keep for tid in p['keys']}
    require(all(ids[tid]==1 for tid in requested), f'non-unique rid {key}')
    by_table = {w.get('id'):inspect_table(w,i) for i,w in enumerate(wraps) if w.get('id') in requested}
    sub = []
    for p in keep:
        node = pars[p['p']]
        s = plain(node)
        refs = [ref.get('rid') for ref in node.iter('xref') if ref.get('ref-type')=='table']
        require(digest(s.encode())==p['hash'] and refs==p['keys'], f'paragraph drift {key} {p["p"]}')
        tables = {tid:by_table[tid] for tid in sorted(set(refs))}
        matching = aliases(tables)
        hist = Counter(v for v,_,_ in numbers(s))
        hits = [audit_item(it,s,p,tables,hist,matching) for it in p['items'] if it['status']=='aligned']
        mids = sorted({v['path'][1]for v in hits})
        require((len(mids)>=2)==p['primary'], f'primary flag {key} {p["p"]}')
        sub.append(dict(p=p['p'], hash=p['hash'], refs=refs, primary=p['primary'], middles=mids,
                        roles=dict(Counter(v['role']for v in hits)),
                        visible_effects=dict(Counter(v['effect']['explicit'] for v in hits)),
                        number_status=dict(Counter(i['status']for i in p['items'])), hits=hits))
    path = f.relative_to(SCALE).as_posix() if f.is_relative_to(SCALE) else f.as_posix()
    return dict(doi=doi, url='https://doi.org/'+doi, xml=path, sha256=doc['digest'],
                tables={tid:t['meta'] for tid,t in by_table.items()}, paragraphs=sub)


def report(papers, primary=False):
    rows = [(k,p,v) for k,doc in papers.items() for p in doc['paragraphs']
            if p['primary'] or not primary for v in p['hits']]
    def count(field):
        return dict(sorted(Counter(field(v) for _,_,v in rows).items()))
    def addresses(choose):
        return len({(k,p['p'])for k,p,v in rows if choose(v)})
    return dict(papers=len({k for k,p,v in rows}), paragraphs=addresses(lambda v:True),
                positions=len(rows), source_positions=len({(k,tuple(v['source']))for k,p,v in rows}),
                source_rows=len({(k,*v['source'][:3])for k,p,v in rows}),
                xml_all_checks=sum(all(v['checks'].values())for _,_,v in rows),
                roles=count(lambda v:v['role']), prose=count(lambda v:v['prose']['role']),
                prose_basis=count(lambda v:v['prose']['basis']),
                effect_explicit=count(lambda v:v['effect']['explicit']),
                effect_by_role=count(lambda v:v['effect']['explicit']+'/'+v['role']),
                role_by_prose=count(lambda v:v['role']+'/'+v['prose']['role']),
                effect_basis=count(lambda v:v['effect']['basis']),
                flags=dict(sorted(Counter(f for k,p,v in rows for f in v['flags']).items())),
                rows_with_flag=dict(sorted(Counter(f for k,tid,r,f in
                    {(k,v['source'][0],v['source'][2],f)for k,p,v in rows for f in v['flags']}).items())),
                paper_ids={k: [p['p'] for p in d['paragraphs'] if p['primary'] or not primary]
                           for k,d in papers.items() if any(p['primary'] or not primary for p in d['paragraphs'])})


def run(batch):
    folder = HERE / batch
    plan = (folder/'plan.json').read_bytes()
    lock = json.loads(plan)
    graph = (folder/'private.json').read_bytes()
    require(lock['batch']==batch and digest(graph)==lock['graph'], 'private or plan drift')
    for name in ('protocol.md','build.py'):
        require(digest((HERE/name).read_bytes())==lock['pins'][name], f'{name} drift')
    sources = {}
    if batch=='ext':
        # Never touched by "old" or selftest.
        path = SCALE/'follow'/'external'
        source_lock = (path/'source_lock.json').read_bytes()
        listed = (path/'sources.json').read_bytes()
        require(digest(source_lock)==lock['source'] and digest(listed)==json.loads(source_lock)['source'],
                'XML index drift')
        sources = json.loads(listed)
    docs = json.loads(graph)
    status = Counter(i['status']for d in docs.values() for p in d['paragraphs'] for i in p.get('items',[]))
    require(all(lock['ledger'].get(k,0)==n for k,n in status.items()), 'item ledger drift')
    papers = {}
    for k,d in docs.items():
        keep = [p for p in d['paragraphs'] if any(i['status']=='aligned' for i in p.get('items',[]))]
        if keep:
            papers[k] = audit_paper(k,d,batch,sources,keep)
    summary = dict(all=report(papers),primary=report(papers,True))
    require(summary['all']['positions']==lock['ledger'].get('aligned',0), 'lost occurrence')
    require(summary['primary']['paragraphs']==lock['counts'].get('primary',0), 'lost primary paragraph')
    require(summary['primary']['papers']==lock['counts'].get('primary_docs',0), 'lost primary DOI')
    repeated = defaultdict(list)
    for k,d in papers.items():
        for p in d['paragraphs']:
            for v in p['hits']:
                repeated[k,tuple(v['source'])].append([p['p'],*v['span']])
    return dict(batch=batch, program=digest(Path(__file__).read_bytes()), plan=digest(plan),
                graph=digest(graph), notes=NOTES, input_status=dict(status), summary=summary,
                repeated_sources=[[k,loc,hits]for (k,loc),hits in repeated.items() if len(hits)>1],
                papers=papers)


NOTES = {
    'scope':'只核 private 已筛为 aligned 的段内每一印次。按段号和正文半开字符区间区分。同一表格地址跨段保留并另列。未重新评价未入选项或论文因果结论。',
    'address':'xml 相对 raw/scale。XML body 内 p、table-wrap、其下 tr、tr 直接子单元和去首尾空白 itertext 字符均从 0 开始。source=[表id,表序,原行,原单元,始,止]。cols 和 rows 是展开合并单元后的半开区间。header、panel、carry 为[原行,原单元,印字]。',
    'example':'示例，列头 Direct effect 下有 Effect、LLCI、ULCI，列头下的第二个数字若位于 LLCI 记 direct/lower，不能记间接点估计。若正文 p=.013 而表列 SE=.013，保留两边并报 role_mismatch。',
    'roles':'estimate 为表头效应量或系数等点值，original_sample 为原样本列。lower、upper 指端点，成对单元按先后暂记，逆序另报。p 为概率，t/z 为检验量，se/sd 为标准误/标准差。percentage 要求紧邻 %。other 为其他量，unknown 为未判。',
    'effect':'表明示列、同一行、合并行、分区、路径列表头依次取证。direct/indirect/total 指所在统计组，不改变 role。mixed/unspecified 不唯一或未指明。title_only 另列题名线索，conjecture 是路径猜测，不作事实或评价。箭头本身不保证间接效应。分组随表内小标题变化。',
    'prose':'先只用正文原印、相邻标签、同一对范围数字、并列及短语句法。pair_layout、point_before_pair_layout 和 coordination 为位置推断。governing_list 表示同句有明确 p 值列举词和箭头项。effect_words 只记邻文，不认定归属。companion 是同一短括号或其中同号小段中可单配的异印量，显式不等式不按等值比。coordinated_block 多值并列不强配。多个估计值共享一对区间时只列可疑配对，ambiguous 不认定归属。',
    'flags':'列出需复查的现象，不作主观评分。点在所印区间外、配套异印、跨行、表注重印等不自行认定论文或读者错误。不纠正原号、符号、精度或路径。表注和题名同印不计入原表行唯一性。other_precision 只比较 Decimal 数值相同但印字精度不同。',
    'ratio':'仅对明印 T Statistics (O/STDEV) 且三量各一的表行，按绝对值并放宽各自末位半单位，比较商与所印 t 的区间。互不相交只记该行算术警示。flags 按涉及印次，rows_with_flag 按不重复原表行计。标题、列或行未说明的统计关系不试算。',
    'limits':'报告只覆盖原筛入段及其所引表。兼容 JATS 的 XHTML 表，不按视觉图像、脚注语义或未引表推断。地理位置只按 XML，正文附近的语法及表内分区使用固定规则，可能遗漏长距离、省略、非典型符号及标题切换。正文和表印字相同不足以确认论证关系。'
}


def test():
    xml = '''<table-wrap><table xmlns="http://www.w3.org/1999/xhtml"><thead>
      <tr><th rowspan="2">Path</th><th colspan="2">Direct effect</th><th colspan="2">Indirect effect</th></tr>
      <tr><th>LLCI</th><th>ULCI</th><th>LLCI</th><th>ULCI</th></tr></thead><tbody>
      <tr><td rowspan="2">A → M → Y</td><td>−.10</td><td>.24</td><td>.11</td><td>.20</td></tr>
      <tr><td>.09</td><td colspan="2">.15</td><td>.40</td></tr></tbody></table></table-wrap>'''
    z = ET.fromstring(xml)
    de_xhtml(z)
    t = inspect_table(z, 0)
    require(not t['meta']['grid_alerts'], 'grid test')
    g = t['grid']
    require(g[3][0] is g[2][0] and g[3][2] is g[3][3] and g[3][1]['rc']==[3,0], 'spans')
    require([c['text']for c in header_for(g,[0,1],g[2][3])]==['Indirect effect','LLCI'], 'nested headings')
    require(numbers('a: − .25, +.30 [0.30–0.90]')==[('-0.25',3,8),('0.30',10,14),('0.30',16,20),('0.90',21,25)],'signed')
    for s, roles in [('p = .013',['p']), ('CI [−.20, −.10]',['lower','upper']),
                     ('β = .31, t = 2.58, S.E. = .10',['estimate','t','se']),
                     ('40.20%',['percentage']), ('unknown .37',['unknown'])]:
        require([syntax(s,a,b)['role'] for n,a,b in numbers(s)]==roles, s)
    for label, s, roles in [('t (p)','1.25 (.003)',['t','p']), ('B (SE)','−.12 (.03)',['estimate','se']),
                            ('Male β [95% CI]','0.12[0.06–0.14]',['estimate','lower','upper']),
                            ('Direct effects95% CI','−.12 [−.17, −.05]',['estimate','lower','upper'])]:
        found = numbers(s)
        require([table_role([{'text':label}],s,a,b,k,len(found),None)[0] for k,(_,a,b) in enumerate(found)]==roles, s)
    require([effect(s)for s in ('Direct effect','Indirecteffect','Direct/ Indirect Effect','Total','β')]==
            ['direct','indirect','mixed','total','unspecified'], 'effect groups')
    require('possible_unparsed_sign' in numerical_risks('β = –.42',5,8), 'dash')
    listed = 'The p-values are as follows: X -> M -> Y is 0.004, A -> B -> C is 0.03.'
    require([syntax(listed,a,b)['role']for _,a,b in numbers(listed)]==['p','p'], 'p list')
    joined = '(β = .12 and .17, p≈0 and .03, respectively)'
    _,a,b = numbers(joined)[0]
    flags,_ = compare_local(joined,dict(span=[a,b]),prose_context(joined,a,b),[],[],{})
    require(flags==['coordinated_block'], 'parallel block')
    raw = '''<table><thead><tr><th>Original Sample (O)</th><th>Standard Deviation (STDEV)</th>
      <th>T Statistics (O/STDEV)</th></tr></thead><tbody><tr><td>0.200</td><td>0.100</td><td>2.001</td></tr>
      <tr><td>0.200</td><td>0.100</td><td>4.200</td></tr></tbody></table>'''
    q = inspect_table(ET.fromstring(raw), 0)
    require([ratio_check(q['values'][i],q['grid'],[0])['disjoint'] for i in (1,2)]==[False,True], 't ratio')
    return True


def main():
    test()
    if sys.argv[1:]==['selftest']:
        print('selftest passed')
        return
    if len(sys.argv)!=3 or sys.argv[1] not in ('preview','write','check') or sys.argv[2] not in ('old','ext'):
        raise SystemExit(__doc__)
    action,batch = sys.argv[1:]
    obj = run(batch)
    data = (json.dumps(obj, ensure_ascii=False, separators=(',',':'))+'\n').encode()
    output = HERE/f'column_{batch}.json'
    for name,summary in obj['summary'].items():
        print(name,{k:v for k,v in summary.items() if k!='paper_ids'})
    if action=='write':
        with output.open('xb') as fp:
            fp.write(data)
    if action!='preview':
        require(output.read_bytes()==data,'output drift')
    print(action,batch,digest(data),len(data))


if __name__=='__main__':
    main()

