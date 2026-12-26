"""Check exact occurrences and audit gaps without repairing the submitted passages."""
from extract import *
from collections import Counter
def audit(doc,prop):
    ids=[a['id'] for a in prop['steps']]
    assert len(ids)==len(set(ids))<=24
    edges=[]; spans={}; count=Counter(); masks={k:bytearray(len(t)) for k,t in doc.items()}
    step_locs={}
    for a in prop['steps']:
        k=a['id']; assert a['evidence'] and a['claim']
        step_locs[k]=sorted({p for p,q in a['evidence']},key=int)
        cuts=spans[k]=[]
        for p,q in a['evidence']:
            addr=[i for i in range(len(doc[p])) if doc[p].startswith(q,i)]
            assert 0<len(q)<=160 and addr
            count['quotes']+=1
            count['unique']+=int(len(addr)==1)
            cuts.append([p,len(q),addr])
            for i in addr:masks[p][i:i+len(q)]=b'\x01'*len(q)
        for u,r,z in a['uses']:
            assert u in ids and k!=u and r and z
            edges.append([u,k])
    return dict(counts=dict(steps=len(ids),**count,uses=len(edges),paths=len(prop['paths']),
        open=len(prop['open']),coverage=sum(map(sum,masks.values())),chars=sum(map(len,doc.values()))),
        unquoted=[p for p in doc if not any(masks[p])],edges=edges,spans=spans,quoted_by_step=step_locs),masks
def main():
    verify('切分封存')
    result={}
    for name,kind in [('第一','first'),('第二','second')]:
        verify(name+'首读前');verify(name+'首读封存')
        doc=load(kind+'.json')
        x=load(name+'首读/proposal.json')
        r,m=audit(doc,x);result[kind]=r
        print(kind,r['counts'],'paragraphs without quotes',r['unquoted'])
        assert load(name+'首读/run.json')['spec_sha256']==hashlib.sha256((P/'../断点两边/自由提议.txt').read_bytes()).hexdigest()
        if kind=='second':
            # These edits target the local scope or force of the text. No claim of global coherence.
            candidates=[
                ('12','having such coexistent passion or interest','lacking a coexistent passion or interest'),
                ('20','less probable that a majority','more probable that a majority'),
                ('20','it will be more difficult','it will be no more difficult'),
                ('20','or if such a common motive exists','or even before such a common motive exists'),
            ]
        else:
            candidates=[
                ('21','let us assume them to be true','let us assume them to be false'),
                ('21','received opinions','suppressed opinions'),
                ('34','the received opinion may be false','the received opinion may be true'),
            ]
        tests=[]
        for p,before,after in candidates:
            assert doc[p].count(before)==1
            a=doc[p].index(before);b=a+len(before)
            new=doc[p].replace(before,after)
            missing=[[s['id'],q] for s in x['steps'] for z,q in s['evidence'] if p==z and q not in new]
            same=[[s['id'],q] for s in x['steps'] for z,q in s['evidence'] if p==z and new[doc[z].index(q):doc[z].index(q)+len(q)]!=q]
            tests.append(dict(p=p,start=a,old=before,new=after,any_coverage=sum(m[p][a:b]),missing=missing,
                              shifted_or_changed=len(same)))
            print(p,before,'covered',sum(m[p][a:b]),'missing',len(missing),'moved',len(same))
        r['challenges']=tests
    return {'首读核对.json':result}
if __name__=='__main__':handle(main)
