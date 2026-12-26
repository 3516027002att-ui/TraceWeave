"""Read the published paragraph using predetermined word ranges. No model inference."""
import sys, re, math, json, zipfile, itertools, hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from kunming_terms import read, checkfile, read_focus, MARK, ROLES, ORDER, A, B, TOL, J, take

def tokens(s,tri):
    out=Counter()
    for t in re.findall('[a-z]+|[0-9]+',s.lower()):
        if not tri or len(t)<3:
            out[t]+=1
        else:
            out.update(t[j:j+3] for j in range(len(t)-2))
    return out

def norm(s):
    n=math.sqrt(math.fsum(x*x for x in s.values()))
    return {k:v/n for k,v in s.items()} if n else {}

def compare(rows):
    assert all(len(row)==11 for row in rows)
    scores={k:math.fsum(row[j]for row,j in zip(rows,cols))for k,cols in ORDER.items()}
    top=max(scores.values());best=[k for k,v in scores.items() if abs(v-top)<=TOL]
    rest=max(s for k,s in scores.items() if k!=A)
    hits=[[j for j,s in enumerate(row) if max(row)-s<=TOL] for row in rows]
    own=[row[j]-max(x for k,x in enumerate(row)if k!=j) for row,j in zip(rows,J)]
    return dict(best=best,better=sum(s>scores[A]+TOL for s in scores.values()),
                tied=sum(abs(s-scores[A])<=TOL for s in scores.values()),to_cycle=scores[A]-scores[B],
                to_best=scores[A]-rest,hits=hits,local_gaps=own,
                firm=[i for i,h in enumerate(hits)if h==[J[i]]])

def run(artifacts=False):
    for seal,f in [('材料封存','pack.json'),('距离分数封存','距离分数/weights.json'),('距离分数封存','距离分数/distance.npz')]:
        checkfile(seal+'.json',f)
    x=read('昆明同词读数.json')
    doc=read('pack.json')['u18']
    z=read('距离分数/weights.json')['u18']
    p=doc['p'][3];ws=p.split();unit=take(p,z[3])
    assert unit==x['units']
    end=[i-2 for i in MARK]
    fixed=tuple(b-a for a,b in ROLES)
    data=[[a for a in unit if a['slot']==s and a['word_index']<lim] for s,lim in enumerate(end)]
    assert all(len(v)==22 for v in data)
    with zipfile.ZipFile(ROOT/'距离分数/distance.npz') as dist:
        H={k:read_focus(dist,'u18_H_'+k,sum(t['n']for t in z),sum(t['n']for t in z[:3]),z[3]['n']) for k in ('0','12')}
    specs={'guided':fixed}
    for k in range(1,23):
        specs['width'+str(k)]=(k,)*4
    def start(i):
        return max([i-22]+[j+1 for j in range(i-22,i) if re.search('[.,;:?!]$',ws[j]) or ws[j]=='[REF]'])
    specs['punctuation']=tuple(i-start(i) for i in end)
    assert all(d>0 for d in specs['punctuation'])
    for i,b in enumerate(itertools.permutations(fixed)):
        specs['perm'+str(i)]=b
    for i in range(4):
        for s in (-1,1):
            specs['step%d%+d'%(i,s)]=tuple(v+s*(i==j) for j,v in enumerate(fixed))
    @lru_cache(maxsize=None)
    def row(i,n,w,method):
        group=data[i][-n:]
        assert len(group)==n
        total=math.fsum(r[w] for r in group)
        if method in H:
            return [math.fsum(H[method][t][j]*r[w]/len(r['positions']) for r in group for t in r['positions'])/total for j in range(11)]
        v=Counter()
        tri=method!='word'
        for r in group:
            for k,a in tokens(r['text'],tri).items():
                v[k]+=a*r[w]/total
        v=norm(v) if method!='tri_dot' else v
        return [math.fsum(a*v.get(k,0.) for k,a in norm(tokens(t,tri)).items()) for t in doc['f']]
    if artifacts:
        return row,specs,doc,H,data
    results={};summaries={}
    for w,method in itertools.product('uw',['0','12','word','tri','tri_dot']):
        tables={}
        for name,ns in specs.items():
            rows=[row(i,n,w,method) for i,n in enumerate(ns)]
            tables[name]=compare(rows)
        if method in H:
            ref=x['scores'][w+'_qwen'+method]['groups']['role']['solo_equal']
            assert tables['guided']['best']==ref['best'] and tables['guided']['better']==ref['better']
            assert abs(tables['guided']['to_cycle']-ref['gap'])<1e-10
        lab=w+'_'+method
        results[lab]=tables
        def summary(tag):
            group={k:h for k,h in tables.items()if k.startswith(tag)}
            return dict(n=len(group),wins=[k for k,h in group.items()if h['best']==[A]],
                        cycle=sum(t['to_cycle']>TOL for t in group.values()),
                        local=max(len(t['firm']) for t in group.values()),
                        all_local=[k for k,t in group.items() if len(t['firm'])==4])
        summaries[lab]={t:summary(t) for t in ('width','perm','step')}
    report=dict(scoring_input_sha=hashlib.sha256((ROOT/'昆明同词读数.json').read_bytes()).hexdigest(),
                article='u18',paragraph=3,correct=A,cycle=B,columns=J,
                specs={k:list(v) for k,v in specs.items()},guided=x['roles'],
                punctuation=[' '.join(w['text']for w in rows[-n:]) for rows,n in zip(data,specs['punctuation'])],
                moved={f'step{i}{s:+d}':ws[end[i]-fixed[i]-int(s>0)] for i in range(4) for s in (-1,1)},
                summary=summaries,results=results)
    return report

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    res=run()
    f=ROOT/'昆明同词边界.json'
    if sys.argv[1]=='--make':
        with f.open('x',encoding='utf8') as h:
            json.dump(res,h,ensure_ascii=False,indent=1,allow_nan=False)
    assert res==read(f.name)
    print(res['specs']['punctuation'],res['punctuation'],res['moved'])
    for name,summary in res['summary'].items():
        print(name,[res['results'][name][k]['best']for k in ['guided','punctuation']],
              res['results'][name]['guided']['firm'],summary['width']['wins'],summary['width']['local'],
              summary['width']['cycle'],len(summary['perm']['wins']),len(summary['step']['wins']))
    for k in ['guided','punctuation',*[k for k in res['specs']if k.startswith('step')]]:
        print(k,res['results']['w_12'][k])
