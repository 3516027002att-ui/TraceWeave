"""Quantify known-column assistance by testing actual distractors. No new model forward."""
from pathlib import Path
import json, sys, math, itertools, re, hashlib
from xml.etree import ElementTree as ET
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import kunming_bounds as kb
from kunming_terms import J, TOL, read, checkfile
M=range(11)
def labels(doc):
    inp=read('原件范围.json')['u18']
    b=(ROOT/inp['path']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==inp['sha']
    root=ET.fromstring(b).find('body')
    elements=[e for e in root.iter() if e.tag in ('fig','table-wrap')]
    def caption(e):
        s=' '.join(' '.join(''.join(x.itertext()).split()) for x in e.find('caption'))
        return s.replace(' (http://www.resdc.cn/)','')
    caps={caption(e):e.get('id') for e in elements}
    targets=[caps[f]for f in doc['f']]
    assert len(caps)==len(set(targets))==11
    assert [targets[i] for i in J]==[e.get('rid') for e in root.findall('.//p')[25].findall('.//xref[@ref-type="table"]')]
    checkfile('材料封存.json','answers.json')
    rows=read('answers.json')['u18']['slots']
    assert set(r['j']for r in rows)==set(M)
    for r in rows:
        assert targets[r['j']].split('.')[-1][0]==('g' if r['kind']=='fig' else 't')
    return [s.split('.')[-1]for s in targets]

def trial(rows,base,ids):
    n=len(base)
    assert len(set(base))==len(rows)==n
    # Sum exact binary64 data in common integer units, to avoid order/tie ambiguity.
    nums=[v.as_integer_ratio() for row in rows for v in row]
    den=max(t for s,t in nums)
    ints=[[int(F(x)*den)for x in row] for row in rows]
    assert all(F(y,den)==F(x) for g,r in zip(ints,rows) for y,x in zip(g,r))
    def value(seq):
        return sum(w[j] for w,j in zip(ints,seq))
    ref=value(base)
    other=[i for i in M if i not in base]
    def lab(seq):return [ids[i] for i in seq]
    def compare(cands,repeat):
        possible=(itertools.product(cands,repeat=n)if repeat else itertools.permutations(cands,n))
        it=((value(s),s) for s in possible if tuple(s)!=tuple(base))
        val,seq=max(it)
        return dict(best_other=lab(seq),margin=(ref-val)/den,
                    unique=ref>val,tolerant=(ref-val)/den>TOL)
    plans={'given':base,'given_four':J,'all_tables':[i for i in M if ids[i][0]=='t'],'all':list(M)}
    plans.update({'plus_'+ids[i]:base+[i] for i in other})
    t={k:{'distinct':compare(xs,False),'repeat':compare(xs,True)}for k,xs in plans.items()}
    local=[dict(correct=ids[b],strictly_better=lab([j for j in M if a[j]>a[b]]),
                equal=lab([j for j in M if a[j]==a[b]]),all_scores=row) for a,b,row in zip(ints,base,rows)]
    # record the best competing assignment by exact set of outside columns, for each mode
    audit={}
    for repeat in (False,True):
        key='repeat' if repeat else 'distinct'
        best={}
        it=itertools.product(M,repeat=n) if repeat else itertools.permutations(M,n)
        for seq in it:
            if tuple(seq)==tuple(base):continue
            mask=sum(1<<i for i,col in enumerate(other) if col in seq)
            score=value(seq)
            best[mask]=max(score,best.get(mask,score))
        full=(1<<len(other))-1
        # The no-extra-column competitor is available in every pool, even when the
        # positions are too few to use every extra column simultaneously.
        best={m:max(best[0],best.get(m,best[0])) for m in range(full+1)}
        for i in range(len(other)):
            for m in range(full+1):
                if m>>i&1:
                    best[m]=max(best[m],best[m^(1<<i)])
        bad=[i for i,j in enumerate(other) if not t['plus_'+ids[j]][key]['unique']]
        robust_bad=[i for i,j in enumerate(other) if not t['plus_'+ids[j]][key]['tolerant']]
        start=t['given'][key]['unique']
        assert all((best[m]<ref)==(start and not any(m>>i&1 for i in bad)) for m in range(full+1))
        for tag,candidates in plans.items():
            mask=sum(1<<i for i,col in enumerate(other) if col in candidates)
            assert (ref-best[mask])/den==t[tag][key]['margin']
        assert all(((ref-best[m])/den>TOL)==(t['given'][key]['tolerant'] and not any(m>>i&1 for i in robust_bad))
                   for m in range(full+1))
        assert (ref-best[full])/den==t['all'][key]['margin']
        audit[key]=dict(total_subsets=full+1,passes=sum(z<ref for z in best.values()),
                        remove=lab([other[i] for i in bad]) if start else None,
                        remove_tol=lab([other[i] for i in robust_bad]) if t['given'][key]['tolerant'] else None)
    return dict(base=lab(base),local=local,results=t,subsets=audit)

def run():
    row,specs,doc,H,data=kb.run(artifacts=True)
    ids=labels(doc)
    out=dict(ids=ids,legend={'t':'Table','g':'Figure'},captions=doc['f'],parts={},runs={})
    assert [q[-1]['text']for q in data]==['indicators','2020','2020','year']
    for layer,h in H.items():
        a,b=[data[t][-1]['positions']for t in [1,2]]
        assert len(a)==len(b)==4
        x,y=J[1:3]
        parts=[]
        for i,j in zip(a,b):
            s=h[i][x]-h[i][y];t=h[j][x]-h[j][y]
            parts.append(dict(indices=[i,j],first=s,second=t,gap=s-t))
        out['parts'][layer]=parts
    bounded=read('昆明同词边界.json')['results']
    for name,method in itertools.product(('width1','guided','punctuation'),('0','12','word','tri')):
        scores=[row(i,n,'w',method)for i,n in enumerate(specs[name])]
        key=name+'_'+method
        u=trial(scores[1:3],J[1:3],ids)
        v=trial(scores,J,ids)
        assert abs(v['results']['given']['distinct']['margin']-bounded['w_'+method][name]['to_best'])<1e-10
        if name=='width1' and method in H:
            assert abs(math.fsum(a['gap']for a in out['parts'][method])/4-u['results']['given']['distinct']['margin'])<1e-12
        out['runs'][key]=dict(two=u,four=v)
    return out

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    res=run()
    f=ROOT/'昆明两处年份.json'
    if sys.argv[1]=='--make':
        with f.open('x',encoding='utf8')as h:json.dump(res,h,ensure_ascii=False,indent=1,allow_nan=False)
    assert res==read(f.name)
    print(res['ids'],res['parts'])
    for k,x in res['runs'].items():
        for unit,t in x.items():
            print(k,unit,[(name,round(t['results'][name]['distinct']['margin'],5)) for name in ('given','given_four','all_tables','all')],
                  'allow reuse',round(t['results']['given']['repeat']['margin'],5),t['subsets']['distinct'])
