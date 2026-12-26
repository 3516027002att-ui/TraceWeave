"""Check two printed columns of PLOS ONE Fig 3. Never inspect any reader submissions."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
import hashlib, io, json, sys
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = 'https://journals.plos.org/plosone/article/figure/image?size=large&id=10.1371/journal.pone.0308503.g003'
FIG_HASH = 'de88a356585146f65a32bca7fbc3f718b21170e68d9525f4f383cba8ab11d1c9'
YEARS = list(range(2008, 2021))
LIMITS = [(30, 60, 90, 120), (40, 50, 60, 70)]
DIGEST = 'bd682721c2ec23ee09a8f0bc4fbfb5c30e34e54c3989387ad31458eefecbb14c'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def words(e):
    return ' '.join(''.join(e.itertext()).split())

def source():
    data = (HERE/'昆明同值来源.json').read_bytes()
    ar = json.loads(data)
    assert ar['annual']['digest'] == DIGEST
    assert ar['source']['sha'] == '1448eced76047f9a8e1c6ceaba70a13d477c3b5485b7a31de2610f8876c3a734'
    xml = (HERE/ar['source']['path']).read_bytes()
    assert sha(xml) == ar['source']['sha']
    body = ET.fromstring(xml).find('body')
    title = words(body.find('.//fig[@id="pone.0308503.g003"]'))
    assert 'Evaluation of single indicators for Kunming, 2008–2020' in title
    rows = body.find('.//table-wrap[@id="pone.0308503.t002"]').findall('.//tr')
    for j, (a,b,c,d) in enumerate(LIMITS):
        assert [words(cell) for cell in rows[2+j]] == [
            'X'+str(j+2), f'0~{a}', f'{a}~{b}', f'{b}~{c}', f'{c}~{d}', f'>{d}']
    m = body.find('.//disp-formula[@id="pone.0308503.e008"]').findall('.//{*}mtr')
    assert len(m)==6 and 'x1' in words(m[1])
    assert [words(z) for z in m[2].findall('.//{*}msub')][-4:] == ['s1','s2','s2','s3']
    assert 's3−s1s2+0i3' in words(m[2])
    assert all('xl' in words(m[i]) for i in (0,5))
    par = list(map(words, body.findall('.//p')))
    assert 'when hk-1 < λ and hk > λ' in par[23]
    assert 'taking λ = 0.5' in par[25]
    raw = [tuple(map(F, ar['years'][str(y)]['values'][:2])) for y in YEARS]
    return raw, dict(title=title, xml_sha=sha(xml), annual_sha=DIGEST, role_record_sha=sha(data),
                     equation_8_flattened=[words(x) for x in m])

def figure():
    request = Request(FIG, headers={'User-Agent':'ResearchEvidence/1.0 (published table cross-check)'})
    with urlopen(request, timeout=24) as r:
        b = r.read(400000)
    assert len(b)==302632 and sha(b)==FIG_HASH
    img = Image.open(io.BytesIO(b))
    assert img.size==(2150,973) and img.mode=='RGB' and img.format=='PNG'
    def mode(x, y, radius):
        rgb, n = Counter(img.getpixel((i,j)) for i in range(x-radius,x+radius+1)
                         for j in range(y-radius,y+radius+1)).most_common(1)[0]
        return list(rgb), n
    lx = [315,720,1250,1550,1950]
    legend = [list(mode(x,905,6)) for x in lx]
    colors = [c for c,n in legend if n>169//2]
    assert len(set(map(tuple, colors))) == 5
    xs = [306,432]
    ys = [round(130+(i+.5)*760/13) for i in range(13)]
    rows = []
    for y in ys:
        patches = [mode(x,y,10) for x in xs]
        assert all(n==441 and rgb in colors for rgb,n in patches)
        rows.append(tuple(colors.index(rgb)+1 for rgb,n in patches))
    return rows, dict(url=FIG, size=len(b), sha=sha(b), legend_x=lx, legend_y=905, legend_rgb_count=legend,
                      centers_x=xs, centers_y=ys, per_cell=441)

def direct(x, lim):
    lo = 1+sum(c<x for c in lim)
    return [lo,lo+1] if x in lim else [lo]

def mass(x, lim):
    # Conditional alternative, not asserted to be the literal equation (8).
    knots = [lim[0]]+[F(a+b,2) for a,b in zip(lim,lim[1:])]+[lim[3]]
    if x<=knots[0]:
        return 1, F(1)
    if x>=knots[-1]:
        return 5, F(1)
    for k,(a,b) in enumerate(zip(knots,knots[1:]),1):
        if a<=x<b:
            return k,(b-x)/(b-a)
    raise AssertionError

def atoms(values):
    lo, hi = F(1,2), F(7,10)
    edges = sorted({lo,hi}|{a for a in values if lo<a<hi})
    for i,v in enumerate(edges):
        yield '['+str(v)+']', v
        if i+1<len(edges):
            w = edges[i+1]
            yield '('+str(v)+','+str(w)+')', (v+w)/2

def state(pair, compared, t):
    out = []
    for (k,w), g in zip(pair,compared):
        assert g in range(1,6)
        if w==t:
            out.append('?' if g in (k,k+1) else 'x')
        else:
            out.append('+' if g==k+int(w<t) else 'x')
    return ''.join(out)

def by_rule(raw, observed):
    entries = []
    for y, v, g in zip(YEARS,raw,observed):
        for swap in (0,1):
            x = v[::-1] if swap else v
            d = [direct(a,s) for a,s in zip(x,LIMITS)]
            m = [mass(a,s) for a,s in zip(x,LIMITS)]
            entries.append((dict(year=y, swapped=swap, values=list(map(str,x)), fig=list(g),
                             table=d, table_match=all(z in a for z,a in zip(g,d)),
                             interpolation=[[k,str(w)] for k,w in m]),m))
    ts = dict(atoms(w for e,m in entries for k,w in m))
    for e,m in entries:
        e['threshold'] = {a:state(m,e['fig'],t) for a,t in ts.items()}
    summary = {}
    for swap in (0,1):
        filtered = [e for e,m in entries if e['swapped']==swap]
        at = {a:[e['year'] for e in filtered if e['threshold'][a]=='++'] for a in ts}
        separate = [[a for a in ts if all(e['threshold'][a][j]=='+' for e in filtered)] for j in (0,1)]
        summary[str(swap)] = dict(table_mismatches=[e['year'] for e in filtered if not e['table_match']],
            matches_by_atom=at, best=max(map(len,at.values())), per_column_all=separate,
            robust_pass=[e['year'] for e in filtered if e['table_match'] and set(e['threshold'].values())=={'++'}],
            robust_fail=[e['year'] for e in filtered if not e['table_match'] and all('x' in s for s in e['threshold'].values())])
    conflicts = []
    for i,j in combinations(range(26),2):
        e,h = entries[2*(i//2)][0], entries[2*(j//2)][0]
        if not any(e['threshold'][a][i%2]==h['threshold'][a][j%2]=='+' for a in ts):
            conflicts.append([[e['year'],2+i%2],[h['year'],2+j%2]])
    return dict(threshold_atoms={a:str(t) for a,t in ts.items()}, column_conflicts_original=conflicts,
                summary=summary, entries=[e for e,_ in entries])

def monotone(raw, observed):
    # A pairwise violation is sufficient and necessary for failure to extend the observed points
    # to two deterministic nondecreasing functions. Endpoint constraints are checked separately.
    def ok(i,a,j,b):
        for c in (0,1):
            u,v = raw[i][a^c],raw[j][b^c]
            g,h = observed[i][c],observed[j][c]
            if (u<=v and g>h) or (u>=v and g<h):
                return False
        return True
    def end(i,a):
        for c,(lo,_,_,hi) in enumerate(LIMITS):
            v,g = raw[i][a^c], observed[i][c]
            if (v<lo and g!=1) or (v>hi and g!=5):
                return False
        return True
    n = len(raw)
    banned = [(i,a,j,b) for i,j in combinations(range(n),2) for a,b in product((0,1),repeat=2) if not ok(i,a,j,b)]
    single = [(i,a) for i,a in product(range(n),(0,1)) if not end(i,a)]
    def allowed(p, use_ends):
        return not any(p[i]==a and p[j]==b for i,a,j,b in banned) and (
            not use_ends or not any(p[i]==a for i,a in single))
    def direct_check(p,use_ends):
        for c in (0,1):
            pts = sorted((raw[i][p[i]^c],observed[i][c]) for i in range(n))
            if len(set(pts))>len(set(k for k,v in pts)):
                return False
            if [g for _,g in pts]!=sorted(g for _,g in pts):
                return False
            if use_ends:
                lo,_,_,hi = LIMITS[c]
                if any((v<lo and g!=1) or (v>hi and g!=5) for v,g in pts):
                    return False
        return True
    def record(ends):
        kept=[]
        for p in product((0,1),repeat=n):
            ans=allowed(p,ends)
            assert ans==direct_check(p,ends)
            if ans:
                kept.append(p)
        assert (0,)*n in kept
        possible = [i for i in range(n) if any(p[i] for p in kept)]
        return dict(original=True, globally_swapped=(1,)*n in kept, n_wirings=len(kept),
                    n_value_maps=len({tuple(raw[i][p[i]] for i in range(n)) for p in kept}),
                    forced_original=[YEARS[i] for i in range(n) if i not in possible],
                    single_swap=[YEARS[i] for i in range(n) if tuple(int(i==j) for j in range(n)) in kept],
                    witnesses={str(YEARS[i]):[YEARS[j] for j,a in enumerate(min(
                        (p for p in kept if p[i]),key=lambda p:(sum(p),p))) if a] for i in possible})
    return dict(order=record(False), order_and_strict_ends=record(True),
                forbidden_pairs=[[YEARS[i],a,YEARS[j],b] for i,a,j,b in banned],
                forbidden_endpoint=[[YEARS[i],a] for i,a in single])

def run():
    raw, src = source()
    observed,img = figure()
    return dict(source=src, image=img, assumptions=by_rule(raw,observed), monotone=monotone(raw,observed))

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    obj=run()
    path=HERE/'昆明图表分级.json'
    if sys.argv[1]=='--make':
        with path.open('x',encoding='utf8') as f:
            json.dump(obj,f,ensure_ascii=False,indent=1)
    assert obj==json.loads(path.read_bytes())
    for k,q in obj['assumptions']['summary'].items():
        print('swap',k,{a:b for a,b in q.items() if a!='matches_by_atom'})
    print('conflict',obj['assumptions']['column_conflicts_original'])
    print(obj['monotone'])
