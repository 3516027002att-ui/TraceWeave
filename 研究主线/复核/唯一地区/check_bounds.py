"""Sharp marginal bounds by explicit coupling, independent of the MILP.
Read transcribed cells and verify bounds as well as every solver witness."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product,combinations
import hashlib,math,json,argparse
BASE=Path(__file__).resolve().parent
PAIRS=[(0,1),(0,2),(1,2)]


def read(k):
    return json.loads((BASE/k).read_bytes())


def digest(p):
    return hashlib.sha256((BASE/p).read_bytes()).hexdigest()


def bit(t):
    return int(t in ['+','-','1'])


def encode(v,s):
    return tuple(t if s[i*2+bit(t)]=='1' else str(bit(t)) for i,t in enumerate(v))


def marginal(hist,cols):
    c=Counter()
    for key,n in hist.items():
        c[tuple(key[i] for i in cols)]+=n
    return +c


def count(hist):
    return sum(n for v,n in hist.items() if not any(map(bit,v)))


def admissible(hist,ref,p):
    assert sum(hist.values())==45 and all(type(n)==int and n>0 for n in hist.values())
    for s in [(0,),(1,),(2,)]+[t for t,k in zip(PAIRS,p) if k=='1']:
        assert marginal(hist,s)==marginal(ref,s)


def analytic(hist,p):
    # No edge, one edge: Frechet bounds on the intersection of independent blocks.
    edges=[a for a,b in zip(PAIRS,p) if b=='1']
    if len(edges)<2:
        groups=edges+[(j,) for j in range(3) if not any(j in a for a in edges)]
        sizes=[sum(n for k,n in hist.items() if not any(bit(k[i]) for i in g)) for g in groups]
        return max(0,sum(sizes)-45*(len(sizes)-1)),min(sizes)
    if len(edges)==2:
        [center]=set(edges[0])&set(edges[1])
        leaves=[j for j in range(3) if j!=center]
        a=b=0
        for t in {k[center] for k in hist if not bit(k[center])}:
            part={k:n for k,n in hist.items() if k[center]==t}
            u,v=[sum(n for k,n in part.items() if not bit(k[i])) for i in leaves]
            a+=max(0,u+v-sum(part.values()))
            b+=min(u,v)
        return a,b
    # At three edges: the binary table forces 1..2 by nonnegativity.
    # If any star is tighter it also applies. Sharpness is checked constructively below.
    bounds=[(1,2)]+[analytic(hist,e) for e in ('011','101','110')]
    return max(a for a,b in bounds),min(b for a,b in bounds)


def cube(bits):
    cells=[''.join(i) for i in product('01',repeat=3)]
    actual=Counter(bits.values())
    # The three sets of parallel one-dimensional line sums leave one alternating difference.
    fits=[]
    for change in range(-45,46):
        vals=[actual[x]+change*(-1)**x.count('1') for x in cells]
        if min(vals)>=0:
            admissible(+Counter(dict(zip(cells,vals))),actual,'111')
            fits.append(vals)
    return fits


def solve(verify):
    for p,h in read('分级前.json')['files'].items():assert digest(p)==h
    full=read('rows.json'); bits=read('bits.json')
    src=read('../气候图例/核对.json')['WGI']['cells']
    assert sorted(full)==sorted(bits)==sorted({k[2:] for k in src})
    for key,v in full.items():
        assert v==[[src[p+'/'+key][j] for j in ('color','mark')] for p in 'abc']
        assert bits[key]==''.join(str(bit(t[0])) for t in v)
    fits=cube(bits)
    assert fits==[[1,1,2,0,19,5,10,7],[2,0,1,1,18,6,11,6]]
    shifts={'CAF':'CAU','CAU':'CAF','ENA':'EAS','EAS':'ENA'}
    changed={k:v[:2]+full[shifts.get(k,k)][2:] for k,v in full.items()}
    for j in range(3):
        assert Counter(tuple(v[j]) for v in full.values())==Counter(tuple(v[j]) for v in changed.values())
    # A stronger counterexample: after merging the heat no-direction markers,
    # the other two panels keep their COMPLETE colour/mark pairs, even by pairs with the heat positive mark.
    def strong(table):
        return Counter(tuple([(tuple(a) if bit(a[0]) else ('0','?')),tuple(b),tuple(c)]) for a,b,c in table.values())
    admissible(strong(changed),strong(full),'111')
    # All district names are preserved. The only changes in the figure mapping are in the C column.
    def codes(table,s):
        return Counter(encode([a for a,b in v],s) for v in table.values())
    assert count(codes(full,'000000'))==1 and count(codes(changed,'000000'))==2
    who={k:bits[k][:2]+bits[v][-1] for k,v in shifts.items()}
    assert who=={'CAF':'000','CAU':'101','ENA':'011','EAS':'110'}
    seen=set();allbounds={};unique=Counter()
    if verify:
        for p,h in read('分级封存.json')['files'].items():assert digest(p)==h
        solved=read('分级/split.json')
        lookup={(r['s'],r['p']):r for r in solved}
        assert len(solved)==len(lookup)==512
    for j in range(64):
        s=f'{j:06b}'
        hist=codes(full,s)
        for h in range(8):
            p=f'{h:03b}'
            low,high=analytic(hist,p)
            if p=='111' and low!=high:
                admissible(codes(changed,s),hist,p)
            if low==high:seen.add(s+p)
            unique[p+':'+str(low)+'-'+str(high)]+=1
            if verify:
                record=lookup[s,p]
                assert (record['low'],record['high'])==(low,high),(s,p,low,high,record)
                for field,value in [('lo',low),('hi',high)]:
                    witness={tuple(row[:3]):row[3] for row in record[field]}
                    assert len(witness)==len(record[field])
                    admissible(witness,hist,p)
                    assert count(witness)==value
            if s[1]==s[3]=='0':allbounds[s+'/'+p]=[low,high]
    minimal=sorted(k for k in seen if not any(all(i<=j for i,j in zip(u,k)) and k!=u for u in seen))
    print('ranges',unique,'minimal',minimal,'checked',len(seen))
    return dict(fits=fits,exchange_c=shifts,after=who,identified=len(seen),minimal=minimal,counts=dict(unique),effective=allbounds,solver_checked=verify)


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    a.add_argument('--analytic',action='store_true')
    g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args()
    obj=solve(not args.analytic)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert json.loads(args.check.read_bytes())==obj
