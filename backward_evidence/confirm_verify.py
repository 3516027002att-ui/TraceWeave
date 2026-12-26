"""Recheck every distinct incoming prefix offline. Re-execute actual witness texts.
The upper checker uses independent repeated scans and ternary branch-and-bound.
Neither timing results nor official proof labels are used to certify robustness.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import sys,json,datetime
import confirm_online as online
m=online.m
a=m.a
x=m.x
r=m.r
f=m.f
transfer=online.transfer
LOCK=a.BASE/'confirm_verify_lock.json'
OUT=a.BASE/'confirm_verify_results.json'
TRACE=a.BASE/'confirm_verify_trace.jsonl'
def config():
    assert online.config()==json.loads(online.LOCK.read_text(encoding='utf8'))['protocol']
    return dict(code=a.digest(Path(__file__)),online_results=a.digest(online.OUT),online_lock=a.digest(online.LOCK),
        online_trace=a.digest(online.TRACE),goal='All distinct positive/negative-pair prefixes. Compare each solution to prior saved mask; all lower-bound witnesses reconstructed from the actual text and checked by repeated fresh rule scans. Independent minimum-cardinality and ternary upper proof per prefix. Report smallest-space raw counterexample and enumerate every combination of the listed three positions in D2-541.')
def case(doc,tok,scope,z):
    cls,questions,cs,ids,_=m.read_input(doc,tok)
    if scope=='delete':cs=[c for c in cs if c.delete]
    p=f.Program(cls,cs,questions)
    g=list(dict.fromkeys(a&~1 for a in p.goals))
    seq=range(1,len(g)+1)
    masks,_,proofs=x.lazy(p,g,seq,trace=True,bounds=True)
    assert [masks[i] for i in seq]==z['each_kept']
    rev={i:q for q,i in p.names.items()}
    def states(reach):
        return tuple((rev[a] in reach,rev[a^1] in reach) for a in g)
    actual=states(a.replay(cls,cls))
    checked={}
    report=Counter(queries=len(questions),distinct=len(g),documents=1)
    checks=[]
    for i in seq:
        keep=masks[i]
        cuts=proofs[i]
        for s in cuts:
            if s not in checked:
                new=m.audit_text(doc['theory'],tok,ids,cls,cs,s)
                changed=states(a.replay(new,new))
                checked[s]=next(j for j,(u,v) in enumerate(zip(actual,changed),1) if u!=v)
            assert checked[s]<=i and s&keep and s<(1<<p.n)
        branches=m.cert.min_cardinality(cuts,keep.bit_count())
        nodes,steps=m.cert.independent_upper(p,g[:i],keep,actual[:i])
        report.update(cuts=len(cuts),order_three_plus=sum(v.bit_count()>=3 for v in cuts),
                      lower_visits=branches,upper_nodes=nodes,upper_steps=steps,
                      splits=int(nodes>1),empty=int(keep==0))
        checks.append([keep,cuts,branches,nodes])
    report.update(unique_actual_texts=len(checked))
    ex=None
    if doc['id']=='AttNeg-OWA-D2-541' and scope=='delete':
        pos=[2,75,87]
        indices=[next(i for i,c in enumerate(cs) if c.pos==k) for k in pos]
        ex=dict(id=doc['id'],positions=pos,indices=indices,
            text=doc['theory'],original_questions=[t['question'] for t in doc['questions'].values()],rows=[])
        for xs in product([0,1],repeat=3):
            s=sum(x<<k for x,k in zip(xs,indices))
            cls2=m.audit_text(doc['theory'],tok,ids,cls,cs,s)
            reach=a.replay(cls2,cls2)
            actual2=states(reach)
            changed=[j for j,(v,w) in enumerate(zip(actual,actual2),1) if v!=w]
            assert bool(changed)==all(xs)
            ex['rows'].append(dict(x=xs,changes=changed,
                blue=('Bob','is','blue','+') in reach,
                rough=('Bob','is','rough','+') in reach,
                not_rough=('Bob','is','rough','-') in reach))
        assert checks[-1][0]==1
    return report,checks,ex
def main():
    assert json.loads(LOCK.read_text(encoding='utf8'))['protocol']==config()
    m.guard()
    tok=m.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    t=m.now()
    out=dict(lock=a.digest(LOCK),domains={})
    with TRACE.open('w',encoding='utf8',newline='\n') as trace, online.TRACE.open(encoding='utf8') as observed:
        for kind,path,ref in [('depth-2',m.TRACE,m.OUT),('birds-electricity',transfer.TRACE,transfer.OUT)]:
            info,payload=m.data.load(kind)
            if kind=='birds-electricity':
                transfer.adapt()
                assert info==json.loads(ref.read_text())['dataset']['source']
            else:assert info==json.loads(ref.read_text())['datasets'][kind]['source']
            with path.open(encoding='utf8') as previous:
                for j,doc in enumerate(m.data.docs(payload)):
                    if j%300==0:print(kind,j,m.guard(),flush=True)
                    old=json.loads(next(previous))
                    assert old['hash']==m.data.key(doc) and old['id']==doc['id']
                    for scope,z in old['scopes'].items():
                        online_row=json.loads(next(observed))
                        assert online_row['id']==doc['id'] and online_row['scope']==scope and not online_row['caps']
                        stats,checks,ex=case(doc,tok,scope,z)
                        assert stats['distinct']==online_row['distinct']
                        if ex:out['example']=ex
                        trace.write(json.dumps(dict(id=doc['id'],dataset=kind,scope=scope,rows=checks),separators=(',',':'))+'\n')
                        out['domains'].setdefault(kind+'_'+scope,Counter()).update(stats)
                assert next(previous,None) is None
        assert next(observed,None) is None
    out.update(trace=a.digest(TRACE),seconds=(m.now()-t)/1e9,end=m.guard())
    a.write(OUT,out)
    print(out['domains'],out['seconds'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        a.write(LOCK,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=config()))
        print(a.digest(LOCK))
    elif sys.argv[1]=='run':main()
    else:raise ValueError()
