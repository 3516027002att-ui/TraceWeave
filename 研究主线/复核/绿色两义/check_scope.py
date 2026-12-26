"""Check each independent contribution, including when the query has no match in the excerpt."""
import math,json,itertools,hashlib,argparse
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
Q=[0,1,2,4,5,6]
E=1e-4


def read(p):
    return json.loads((HERE/p).read_bytes())


def check(own):
    for name in (['再查前'] if own else ['再查前','复算封存']):
        for k,h in read(name+'.json')['files'].items():
            assert hashlib.sha256((HERE/k).read_bytes()).hexdigest()==h
    if not own:
        batch=read('复算/singles.json')
        index={(r['model'],r['g'],r['q'],r['i']):r for r in batch}
        assert len(batch)==len(index)==768
    summary={}
    for model,r in read('核对.json').items():
        d=defaultdict(Counter);examples=[]
        for item in r['details']:
            g=item['g'];T=item['truth'];s=item['scores'];P=item['sens']['s']
            roles=item['t'][:3]
            assert sorted(roles)==[0,1,2] and item['t'][3:]==roles
            for j in range(8):
                vals=[]
                for i in range(3):
                    pairs=[(a,b) for a,b in itertools.permutations(range(8),2)
                           if all(T[b][k]-T[a][k]==int(k==i) for k in range(3))]
                    assert len(pairs)==4
                    du=[(s[a][j],s[b][j]) for a,b in pairs]
                    mag=math.fsum((b-a)**2 for a,b in du)/4
                    up=sum(b-a>E for a,b in du)
                    cross=sum(a<-E and b>E for a,b in du)
                    assert (cross==4)==all((2*T[a][i]-1)*s[a][j]>E for a in range(8))
                    if not own:
                        w=index[model,g,j,i]
                        assert math.isclose(mag,w['squares'],abs_tol=1e-14,rel_tol=1e-10)
                        assert [up,cross]==[w['up'],w['cross']]
                    vals.append((mag,up,cross))
                tot=sum(t[0] for t in vals)
                for i,(mag,up,cross) in enumerate(vals):
                    x=roles[i]
                    assert abs((mag/tot if tot>1e-12 else 0)-P[j][x])<1e-9
                    winner=P[j][x]>max(t for h,t in enumerate(P[j]) if h!=x)+E
                    src='absent' if j%4==3 else ('right' if i==j%4 else 'extra')
                    for rule,passed in [('nonzero',mag>1e-12),('up',up==4),('cross',cross==4),('topCross',winner and cross==4),('top',winner),('textCross',cross==4 and j%4==i)]:
                        d[rule][src]+=int(passed)
                    if cross==4 and src=='absent':
                        examples.append(dict(g=g,j=j,i=i,source=item['roles'][x],slot=item['loc'][x],prob=P[j][x],best=winner,scores=[a[j] for a in s]))
        print(model,{k:tuple(v[t] for t in ['right','extra','absent']) for k,v in d.items()},Counter(e['i'] for e in examples))
        summary[model]=dict(proposals=d,examples=examples)
    return summary


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    a.add_argument('--own',action='store_true')
    g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();obj=check(args.own)
    if args.out:
        assert not args.own
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
