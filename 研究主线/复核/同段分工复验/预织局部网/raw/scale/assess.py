"""Reference-side only. Do not import before the proposals are frozen."""
from batch import *
from functools import lru_cache
import numpy as np
EPS=1e-8
methods=['a12','aend','h12','hend','f32','word','near','literal']
def arr(x):return [float(t)for t in x]
def rank(scores,correct):
    a=scores[correct]
    return 1+sum(value>=a-EPS for i,value in scores.items()if i!=correct)
def tied(scores,correct):
    return any(abs(value-scores[correct])<=EPS for i,value in scores.items()if i!=correct)
class Paper:
    def __init__(self,g,m,h,tk):
        o=origin(g,h)
        self.s=textfile(g,h).read_bytes().decode('utf8')
        self.tk=tk
        q=self.o=read(obs(o,m)/h/'output.json')
        assert sha(textfile(g,h))==h
        x=tk.encode(self.s,add_special_tokens=False)
        self.ids=q['ids'];self.off=q['offsets']
        assert x.ids==q['ids'] and x.offsets==list(map(tuple,q['offsets']))
        d=dest(o,m)/h
        info=read(d/'read.json')
        self.L=info['spans']
        self.loc={tuple(v[:2]):i for i,v in enumerate(self.L)}
        with np.load(d/'read.npz',allow_pickle=False)as v:self.v={k:v[k]for k in v.files}
        self.time={int(t):i for i,t in enumerate(self.v['T'])}
        self.vocab={int(t):i for i,t in enumerate(self.v['vocab'])}
        self.cache={}
    def cut(self,c,t):
        if (c,t)not in self.cache:
            self.cache[c,t]=self.tk.encode(self.s[:c],add_special_tokens=False).ids==self.ids[:t]
        return self.cache[c,t]
    def border(self,i):
        a,b,_,l,r,_=self.L[i]
        return self.off[l][0]==a and self.off[r][1]==b
    def links(self,t):
        a,b,k,l,r,_=self.L[t]
        return [j for j in range(t)if self.L[j][2]==k and self.L[j][4]<l]
    def scores(self,t,step):
        assert step>=0
        f=self.time[step];c=self.links(t)
        y={k:{i:float(self.v[k][f,i])for i in c}for k in methods[:5]}
        y['word']={i:float(self.v['word'][t,i])for i in c}
        y['near']={i:i for i in c}
        y['literal']={i:i+(len(self.L)if self.L[i][-1]==self.L[t][-1]else 0)for i in c}
        return y
    def single(self,e):
        a,b=[self.loc.get(tuple(e[k]))for k in ('src','dst')]
        r=dict(edge=e,indices=[a,b])
        if a is None or b is None:return dict(r,skip='surface')
        if a not in self.links(b):return dict(r,skip='overlap')
        l,u,k,t,w,v=self.L[b]
        assert self.L[a][2]==k
        r.update(n=len(self.links(b)),border=[self.border(a),self.border(b)],visible=[self.cut(l,t),self.cut(u,w+1)])
        for key,step in [('before',t-1),('after',w)]:
            r[key]={name:[rank(y,a),tied(y,a)]for name,y in self.scores(b,step).items()if key!='before'or name!='literal'}
        return r
    def positions(self,left,right):
        i,j=left,right
        a,b,_,l,r,_=self.L[i];c,d,_,ll,rr,_=self.L[j]
        x=self.s[a:b];y=self.s[c:d]
        if x.split('.')[0]!=y.split('.')[0]:return 'integer',None
        u=next((k for k,(aa,bb)in enumerate(zip(x,y))if aa!=bb),None)
        if u is None or not x[u].isdigit() or not y[u].isdigit():return 'contained',None
        first=next((h for h in range(l,r+1)if self.off[h][0]<=a+u<self.off[h][1]),None)
        second=next((h for h in range(ll,rr+1)if self.off[h][0]<=c+u<self.off[h][1]),None)
        if first is None or second is None:return 'offset',None
        if self.off[first][0]!=a+u or self.off[second][0]!=c+u:return 'merged',None
        if self.ids[l:first]!=self.ids[ll:second]:return 'prefix',None
        if self.ids[first]==self.ids[second]:return 'same_token',None
        for idx in (first,second):
            if not re.fullmatch('[0-9]+',self.s[slice(*self.off[idx])]):return 'non_digit',None
        for (sa,sb,v,sub,other)in [(a,b,first,y,second),(c,d,second,x,first)]:
            if not self.cut(sa+u,v):return 'cut',None
            ids=self.tk.encode(self.s[:sa]+sub+self.s[sb:],add_special_tokens=False).ids
            if len(ids)<=v or self.ids[:v]!=ids[:v]or ids[v]!=self.ids[other]:return 'swap',None
        return 'strict',[first,second]
    def predict(self,t,opp):
        x=self.v['z'][self.time[t-1]]
        actual=self.ids[t];alt=self.ids[opp]
        z=[float(x[self.vocab[k]])for k in (actual,alt)]
        return dict(t=t,ids=[actual,alt],delta=z[0]-z[1],z=z,best=self.o['best'][t-1],rank=self.o['rank'][t-1],logp=self.o['logp'][t-1])
    def pair(self,a,b):
        if a['edge']['dst']>b['edge']['dst']:a,b=b,a
        s,t=a['indices'];u,v=b['indices']
        e=a['edge'];p=dict(edges=[a['edge'],b['edge']],indices=[s,t,u,v],group=e['group'],way=e['orientation'],same_order=e['src']<b['edge']['src'])
        if any('skip'in j for j in (a,b)):return dict(p,reason='surface')
        assert len({s,t,u,v})==4 and t<v
        if not(s in self.links(v)and u in self.links(t)):return dict(p,reason='causal')
        p['n']=[a['n'],b['n']]
        aligned=all(a['border']+b['border'])
        visible=all(a['visible']+b['visible'])
        reason,pts=self.positions(t,v)
        p.update(border=aligned,visible=visible,digit_test=reason)
        p['reason']='boundary' if not aligned else 'visibility' if not visible else reason
        stages={'prior':[self.L[j][3]-1 for j in (t,v)],'end':[self.L[j][4] for j in (t,v)]}
        if p['reason']=='strict':
            stages['split']=[i-1 for i in pts]
            p['pred']=[self.predict(*pts),self.predict(*pts[::-1])]
        for name,idx in stages.items():
            values=[self.scores(i,w)for i,w in zip([t,v],idx)]
            p[name]={}
            for met in methods:
                if met=='literal'and name!='end':continue
                M=[z[met]for z in values]
                vals=[M[0][s]-M[0][u],M[1][u]-M[1][s]]
                p[name][met]=dict(diff=vals,hit=bool(min(vals)>EPS),tie=bool(min(map(abs,vals))<=EPS),ranks=[rank(M[0],s),rank(M[1],u)])
        return p
def doc(g,m,doc,tk):
    e=doc['selection'];h=e['hash'];r=Paper(g,m,h,tk)
    assert len(r.ids)==e['tokens'][m]
    singles=[];pairs=[];by=collections.defaultdict(list)
    for item in e['edges']:
        if g in ('extra','correct_long') and item['orientation']!='table_first':continue
        if g=='new'and item['orientation']not in doc['directions']:continue
        row=r.single(item);singles.append(row)
        if item['kind']=='num':by[tuple(item['group'])].append(row)
    for pool in by.values():
        for a,b in itertools.combinations(pool,2):pairs.append(r.pair(a,b))
    return dict(doi=doc['doi'],hash=h,totals=dict(token=len(r.ids),proposed=len(r.L),candidates=sum(len(r.links(i))for i in range(len(r.L)))),singles=singles,pairs=pairs)
def assess(g,m,tk):
    docs=read(meta(g)/'researcher.json')
    return {k:doc(g,m,v,tk)for k,v in docs.items()if 'selection'in v}
def result(g,m):return meta(g)/'results'/(m+'.json')
def run(g,action):
    finish(g,False)
    out=meta(g)/'results'
    if action=='write':out.mkdir()
    tk=tokenizers()
    for m in K:
        p=result(g,m)
        r=assess(g,m,tk[m])
        if action=='write':put(p,r)
        assert read(p)==r
        print(g,m,len(r),sha(p)[:12],round(free()),flush=True)
    pins=dict(source=sha(B/'assess.py'),read=sha(meta(g)/'complete.json'),results={m:sha(result(g,m))for m in K})
    lock=out/'manifest.json'
    if action=='write':put(lock,pins)
    assert read(lock)==pins
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')
    for g in sys.argv[2:]:run(g,sys.argv[1])
