"""Check labelled binary tables by counting ordered cuts, without enumerating 2^(r*c)."""
from pathlib import Path
from math import comb
from functools import cache
from itertools import product,combinations
import hashlib,json,argparse
HERE=Path(__file__).resolve().parent
def read(p):return json.loads((HERE/p).read_bytes())
def check(file):
    for n,h in read(file)['files'].items():assert hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h

@cache
def mixed(r,c):
    # Inclusion-exclusion on monochrome rows. Columns already have both values.
    n=(2**r-2)**c
    for h in range(1,r+1):
        same=2*(2**(r-h)-1)**c
        diff=(2**h-2)*2**((r-h)*c)
        n+=(-1)**h*comb(r,h)*(same+diff)
    return n

@cache
def stacks(r,c,k,total):
    if k==1:return mixed(r,c)
    return sum(comb(r,a)*comb(c,b)*mixed(a,b)*stacks(r-a,c-b,k-1,total)
               for a in range(2,r-2*(k-1)+1) for b in range(2,c-2*(k-1)+1)
               if not total or a*c==r*b)

def hist(r,c,total):
    h={}
    for i in range(min(r,c)//2,0,-1):
        count=stacks(r,c,i,total)-sum(m*comb(m-1,i-1)*n for m,n in h.items())
        assert count%i==0 and count>=0
        if count:h[i]=count//i
    assert sum(i*n for i,n in h.items())==mixed(r,c)
    return {str(i):v for i,v in sorted(h.items())}

def table(s,r,c):
    assert len(s)==r*c and set(s)=={'0','1'}
    x=tuple(tuple(map(int,s[i:i+c])) for i in range(0,len(s),c))
    assert all(len(set(v))==2 for v in [*x,*zip(*x)])
    return x

def contrast(x):
    return tuple(tuple(a-row[0]-b+x[0][0] for a,b in zip(row,x[0])) for row in x)

def rebuild(d,t):
    c=len(d[0])
    e=[]
    for row in d:
        k,a=divmod(t+sum(row),c)
        if not a:return None
        e.append(tuple(v-k for v in row))
    mins=tuple(map(min,zip(*e)))
    x=tuple(tuple(a-b for a,b in zip(v,mins)) for v in e)
    if any(set(v)!={0,1} for v in [*x,*zip(*x)]) or sum(x[0])!=t:return None
    assert contrast(x)==d
    return x

def asstr(x):return ''.join(''.join(map(str,v)) for v in x)
def cuts(x):
    r=len(x);c=len(x[0])
    # Start with X and list all cuts by a nonempty proper group of rows.
    ss={asstr(x)}
    for k in range(2,r-1):
        for u in combinations(range(r),k):
            # A column after the cut has all ones at rows u. A column
            # before it has a zero there, since that block is mixed.
            v={j for j in range(c) if not all(x[i][j] for i in u)}
            if not 2<=len(v)<=c-2:continue
            if any(x[i][j] for i in range(r) if i not in u for j in v):continue
            if any(len(set(x[i][j] for j in range(c) if (j in v)==(i in u)))<2 for i in range(r)):continue
            if any(len(set(x[i][j] for i in range(r) if (j in v)==(i in u)))<2 for j in range(c)):continue
            y=tuple(tuple(a^((i in u)!=(j in v)) for j,a in enumerate(row)) for i,row in enumerate(x))
            assert contrast(x)==contrast(y)
            ss.add(asstr(y))
    return ss

def examine(s,r,c,kind='D'):
    x=table(s,r,c);d=contrast(x)
    candidates={asstr(w) for t in range(1,c) if (w:=rebuild(d,t)) is not None}
    assert s in candidates and cuts(x)==candidates
    if kind=='total':return {v for v in candidates if v.count('1')==s.count('1')}
    if kind=='row0':return {v for v in candidates if v[:c].count('1')==s[:c].count('1')}
    return candidates

def inspect(large):
    check('范围初试封存.json');check('联合封存.json')
    first=read('范围/result.json');next_=read('联合/joint.json')
    assert first.keys()==next_.keys()=={f'{r}x{c}' for r,c in product((2,3,4),repeat=2)}
    for k,v in next_.items():
        r,c=map(int,k.split('x'));n=mixed(r,c)
        h=hist(r,c,False);ht=hist(r,c,True)
        a=first[k]['contrast']
        assert a['hist']==h and n==v['n']==a['n'] and not v['errors']
        assert a['groups']==sum(h.values()) and a['ambiguous']==n-h.get('1',0)
        assert set(a['witness'])==examine(a['witness'][0],r,c)
        tags=['D','total',*(f'row{i}' for i in range(r)),*(f'col{j}' for j in range(c))]
        assert list(v['groups'])==tags
        for tag,g in v['groups'].items():
            target=h if tag=='D' else ht if tag=='total' else {'1':n}
            assert g==dict(hist=target,count=sum(target.values()),max=max(map(int,target)))
        assert len(v['ties'])==sum(h.values())-h.get('1',0)
        assert len(set(s for pair in v['ties'] for s in pair))==a['ambiguous']
        for pair in v['ties']:
            for s in pair:assert set(pair)==examine(s,r,c)
    if large:
        check('扩表封存.json')
        check('错误扩表封存.json');check('初查封存.json')
        old=read('扩表初查/counts.json')['4x4']['examples']['D']['4']
        assert len({contrast(table(s,4,4)) for s in old})>1
        exp=read('订正/counts.json')
        assert set(exp)=={'4x4','4x5','4x6','4x7','4x8','5x5'}
        for k,v in exp.items():
            r,c=map(int,k.split('x'));n=mixed(r,c)
            assert n==v['n']
            for label,expect in [('D',hist(r,c,False)),('total',hist(r,c,True)),('row0',{'1':n})]:
                assert v[label]==expect,(k,label,v[label],expect)
                ex=v['examples'][label]
                assert set(ex)==set(expect)-{'1'}
                for mult,ss in ex.items():
                    assert len(set(ss))==int(mult) and set(ss)==examine(ss[0],r,c,label)
    ans={}
    for r,c in [(2,3),(3,3),(4,4),(4,5),(4,6),(4,7),(4,8),(5,5),(6,6),(8,8)]:
        k=f'{r}x{c}'
        v=ans[k]=dict(n=mixed(r,c),D=hist(r,c,False),total=hist(r,c,True))
        print(k,v)
    for m in [2,3,4]:
        x=tuple(tuple(int(i//2<j//2 or i//2==j//2 and i%2==j%2) for j in range(2*m)) for i in range(2*m))
        ss=sorted(examine(asstr(x),2*m,2*m,'total'))
        assert len(ss)==m
        ans[f'{2*m}x{2*m}']['example']=ss
    return ans

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument('--small',action='store_true')
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=inspect(not a.small)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,indent=1,allow_nan=False)
    if a.check:assert out==read(a.check)
