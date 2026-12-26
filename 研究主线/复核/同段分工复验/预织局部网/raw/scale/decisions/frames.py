"""Stronger post-hoc text baseline. Reads raw proposals in isolation, never XML or table answers."""
from pathlib import Path
import json,sys,re,hashlib,collections
def offline(event,args):
    if event.startswith("socket."):raise RuntimeError("offline")
sys.addaudithook(offline)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    with p.open('x',encoding='utf8')as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
subject=re.compile(r"(?i)\s*(?:[):,]\s*)?(?:(?:research\s+)?hypothes[ie]s\s+)?(?:(?:which|that)\s+)?(?:(?:therefore|thus|also|both|all)\s+)?(?:(?:is|are|be|had|has|have|was|were|did|does|do|could|can|cannot|must|will|would|should|didn't|don't|wasn't|weren't|couldn't)\s+)?(?:(?:therefore|thus|both|fully|also|not|been|be|empirically|statistically|significantly|received|receive|found|to|full|strong|well|indeed|further|positively|successfully|being|clearly|all|partially|failed|fail|fails|obtained)\s+)*")
object_=re.compile(r"(?i)\s*(?:[:(]\s*)?(?:(?:for|of|to|that|both|all|the|a|following|this|our|these|their|research|proposed|hypothes[ie]s)\s+)*(?:[:(]\s*)?")
exclude=re.compile(r'(?i)\b(?:except(?:ion)?(?:\s+(?:for|of))?|excluding|apart from|excepting|other than)\s+(?:(?:the|research|hypothes[ie]s)\s+)*$')
def features(s,M,C,p):
    m=M[p['i']];c=C[p['j']];u,v=m['chain'];a,b=c['span'];f=p['meta']
    if a>=v:
        gap=s[v:a]
        good=subject.fullmatch(gap)is not None
    else:
        assert b<=u
        gap=s[b:u]
        good=object_.fullmatch(gap)is not None
    exc=bool(exclude.search(s[max(0,u-72):u]))
    direct=(not exc and good and not f[4]and not f[5]and not f[6]and not f[7])
    return [int(not direct),int(exc),*f[3:]],direct
def run(s,r):
    M,C,P=[r[k]for k in ('mentions','cues','pairs')]
    index=collections.defaultdict(list)
    for j,row in enumerate(P):
        m=M[row['i']]
        row['frame'],row['direct']=features(s,M,C,row)
        index[m['line'][0],m['h']].append(j)
    out=[]
    for i,m in enumerate(M):
        ids=index[m['line'][0],m['h']]
        result={}
        for mode in ['framed','frame12','frameend']:
            scores={}
            for j in ids:
                v=P[j];f=v['meta']
                if mode=='framed':z=[f[2],f[0]]
                else:
                    if not v['visible']:continue
                    z=[-v['a'+mode[5:]]]
                scores[j]=v['frame']+z
            if not scores:result[mode]=None;continue
            best=min(scores.values())
            wins=[j for j,t in scores.items()if t[:-1]==best[:-1]and t[-1]-best[-1]<=1e-8]
            result[mode]=wins[0]if len({P[j]['j']for j in wins})==1 else None
        result['explicit']=[j for j in ids if P[j]['direct']and P[j]['i']==i]
        out.append(result)
    return dict(rows=out,hash=r['sha'])
if __name__=='__main__':
    for d in sorted(Path('data').iterdir()):
        v=read(d/'trace.json');s=(d/'input.txt').read_bytes().decode()
        assert v['sha']==d.name==sha(d/'input.txt')
        put(Path('out')/(d.name+'.json'),run(s,v))
