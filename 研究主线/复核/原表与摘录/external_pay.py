"""Read two supplementary tables by page coordinates. No reader submissions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled import pay,src,fmt,dump,ROOT,hull,span,intersect
from fractions import Fraction as F
from itertools import product
import hashlib,json,re,fitz
D = ROOT/'补表时薪'


def read_pdf(i):
    name = f's00{i}'
    raw = (D/(name+'.pdf')).read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    meta = json.loads((D/(name+'.json')).read_bytes())
    assert h==meta['sha256'] and meta['url'].endswith('10.1371/journal.pone.0229383.'+name)
    with fitz.open(stream=raw,filetype='pdf') as doc:
        assert len(doc)==1
        words = doc[0].get_text('words')
    titles = sorted((x,s) for x,y,_,_,s,*a in words if 143<y<149 and s in ['Male','Female'])
    assert [s for x,s in titles]==['Male','Female']*3
    assert all(any(s==w for x,y,_,_,s,*a in words if 116<y<124) for w in ['Total','HITs','Hourly','Pay'])
    ticks = [str(h)+':00' for h in range(24)] if i==1 else 'Sunday Monday Tuesday Wednesday Thursday Friday Saturday'.split()
    marks = sorted((y,s) for x,y,_,_,s,*a in words if x<130 and s in ticks)
    assert [k for y,k in marks]==ticks
    out = []
    for y,label in marks:
        counts = sorted((x,s) for x,v,_,_,s,*a in words if abs(y-v)<3 and re.fullmatch(r'\d{2,3},\d{3}',s))
        assert len(counts)==2 and all(abs(a-c)<6 for (a,s),(c,t) in zip(counts,titles))
        amounts = sorted((x,s) for x,v,_,_,s,*a in words if 3<y-v<10 and re.fullmatch(r'-?\$\d[.]\d\d',s))
        assert len(amounts)==3 and all(abs(a-c)<30 for (a,s),(c,t) in zip(amounts,titles[-2:]))
        assert amounts[-1][1].startswith('-')
        out.append((label,[int(s.replace(',','')) for _,s in counts],[F(s.replace('$','')) for _,s in amounts]))
    return out


def evaluate():
    f,table,meta = src('c06')
    assert 'hour of the day and day of the week' in f['P36']
    assert 'advertised' in f['T6']
    z,(m,n,base,one,agg,rows,_) = pay()
    sets = {'S1':read_pdf(1),'S2':read_pdf(2)}
    t6 = table(6,range(3,8))
    sets['T6'] = [(r[1],[int(r[i].replace(',',''))for i in (4,5)],
          [F(re.match(r'-?\$\d\.\d\d',r[i])[0].replace('$','')) for i in (8,9,10)]) for r in t6.values()]
    res = {}
    for key,items in sets.items():
        counts = [sum(c[j] for _,c,v in items) for j in (0,1)]
        centers = [sum(c[j]*v[j] for _,c,v in items)/counts[j] for j in (0,1)]
        bad = [s for s,c,v in items if not one(v)]
        matches = tuple(counts)==n[3]
        z0 = [(0,0)]
        for _,c,v in items:
            z0 = hull((a+x*F(c[0],counts[0]),b+y*F(c[1],counts[1]))
                      for (a,b),(x,y) in product(z0,one(v)))
        joint = intersect([base,z0]) if matches else []
        res[key] = dict(counts=counts,centers=list(map(fmt,centers)),exact=dump(centers),
                         matched=matches,impossible_rows=bad,own=span(z0),
                         common_without_age=span(joint) if matches else 'excluded',
                         raw=[[s,c,dump(v)] for s,c,v in items])
        if key=='S1':
            age_m = F(z['groups']['Age']['exact'][0])
            assert centers[0]-age_m>F(1,100)
            x,y,g = m[9]
            res[key]['after_swap']=span(intersect([joint,agg(rows['Age'],{9:(y,x,g)})]))
            assert res[key]['after_swap']
    assert res['S1']['matched'] and not res['S2']['matched'] and res['T6']['matched']
    assert res['T6']['common_without_age'] is None
    return res


if __name__=='__main__':
    assert __debug__
    res = evaluate()
    for k,t in res.items():
        print(k,t['counts'],t['centers'],t['impossible_rows'],bool(t['common_without_age']) if t['matched'] else 'excluded',bool(t.get('after_swap')))
    f = D/'补表复核.json'
    if sys.argv[1:]==['--make']:
        with f.open('x',encoding='utf8',newline='\n') as h:
            json.dump(res,h,ensure_ascii=False,indent=1)
    if sys.argv[1:] in (['--make'],['--check']):
        assert json.loads(f.read_bytes())==res
    else:
        assert sys.argv[1:]==['--dry']
