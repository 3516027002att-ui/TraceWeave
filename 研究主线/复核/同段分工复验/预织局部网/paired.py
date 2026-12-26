"""Recombine frozen single-read margins using a legal transformation of the input.
All transformed partners are found by their actual text. No label in the transformations.
"""
from pathlib import Path
import json,re,hashlib,math,sys
B=Path(__file__).resolve().parent
models=['qwen','dec','bloom','smol']
def get(n):return json.loads((B/n).read_bytes())
def sha(n):return hashlib.sha256((B/n).read_bytes()).hexdigest()
def put(n,val):
    with (B/n).open('x',encoding='utf8',newline='\n')as f:json.dump(val,f,indent=1,ensure_ascii=False,allow_nan=False)
def decide(x,eps):
    assert all(math.isfinite(v)for v in x)
    wins=[i for i,v in enumerate(x) if v>=max(x)-eps]
    return wins[0] if len(wins)==1 else None
def local():
    src=get('../符号分工/cases.json')
    texts=[src['texts'][i]for t,x,y,z,i in src['design']if t=='D']
    assert len(texts)==len(set(texts))==4
    def flip(q):
        assert q.count('α4')==q.count('α5')==1 and q.count('α')==2
        return re.sub('α[45]',lambda m:'α4'if m[0]=='α5'else 'α5',q)
    def reverse(q):
        stem='In Eq 1, '
        assert q.startswith(stem) and q.endswith('.')
        a,b=q[len(stem):-1].split(', while ')
        return stem+b+', while '+a+'.'
    def explicit(q):
        a,=re.findall(r'coefficient α([45]) captures the effect of higher caste',q)
        b,=re.findall(r'coefficient α([45]) measures the differential',q)
        assert a!=b
        return int(a)-4
    partner=[texts.index(flip(q))for q in texts]
    order=[texts.index(reverse(q))for q in texts]
    methods={}
    for k,row in zip(models,get('replay1/output/cues.json'),strict=True):
        by_layer={}
        for layer,block in zip(('h0','h12'),row,strict=True):
            trials={}
            for m in range(5):
                scores=[record[m][0] for record in block]
                trials[m]=dict(one=scores,
                      rename=[(x-scores[j])/2 for x,j in zip(scores,partner,strict=True)],
                      reverse=[(x+scores[j])/2 for x,j in zip(scores,order,strict=True)])
            by_layer[layer]=trials
        methods[k]=by_layer
    expected=[x for t,x,y,z,i in src['design']if t=='D']
    assert [explicit(q)for q in texts]==expected
    for i in range(4):
        assert partner[partner[i]]==order[order[i]]==i
        assert expected[partner[i]]!=expected[i]and expected[order[i]]==expected[i]
    out={}
    for k,records in methods.items():
        out[k]={}
        for layer,trials in records.items():
            stats={}
            for meth,rows in trials.items():
                detail={}
                for label,gaps in rows.items():
                    picked=[None if abs(v)<=4e-6 else int(v<0) for v in gaps]
                    good=[i for i in range(4)if picked[i]==expected[i]]
                    detail[label]=dict(gap=gaps,got=picked,correct=good)
                    if label=='rename':assert all(gaps[partner[i]]==-gaps[i]for i in range(4))
                stats[str(meth)]=detail
            out[k][layer]=stats
    return dict(order=order,partner=partner,explicit=expected,results=out)
def role(q):
    grp,=re.findall('practice|confidence',q.lower())[:1]
    assert len(set(re.findall('practice|confidence',q.lower())))==1
    groups=set(re.findall('(higher|lower) caste',q.lower()))
    return ('P'if grp=='practice'else'C')+({frozenset(['higher']):'b',frozenset(['lower']):'s',frozenset(['higher','lower']):'d'}[frozenset(groups)])
def flip(q):
    assert q.count('higher')==q.count('lower')==1
    return re.sub(r'\b(?:higher|lower)\b',lambda z:'lower' if z[0]=='higher'else'higher',q)
def query_models(qs,block):
    cases=[]
    for i,q in enumerate(qs):
        prefix,question=q.rsplit('\n',1)
        if not (question.startswith('For ') and 'report the slope for 'in question):continue
        cand=list(map(role,prefix.splitlines()))
        assert len(set(cand))==6
        j=qs.index(prefix+'\n'+flip(question))
        swap=[cand.index(c[0]+{'s':'b','b':'s','d':'d'}[c[1]])for c in cand]
        a,b=block[i],block[j]
        assert len(a)==len(b)==6
        paired=[(v+b[t])/2 for v,t in zip(a,swap,strict=True)]
        cases.append(dict(i=i,other=j,ids=cand,one=a,paired=paired))
    assert len(cases)==16
    return cases
def evaluate(proposals):
    labels=get('judge.lock.json')['labels']
    res={}
    for methods in ('one','paired'):
        side={}
        for mode in ('six','two','wrong_topic'):
            result={}
            for entry in proposals:
                i=entry['i']
                r=labels[i]
                assert r['label'][0]=='F'and r['order']==entry['ids']
                topic=r['target'][0]
                if mode=='wrong_topic':topic='P'if topic=='C'else'C'
                ids=entry['ids'] if mode=='six'else [topic+'b',topic+'s']
                points=[entry[methods][entry['ids'].index(c)]for c in ids]
                sel=decide(points,1e-8)
                pred=ids[sel]if sel is not None else None
                target=topic+r['target'][1]
                result.setdefault(r['label'],[]).append([pred,target])
            assert len(result)==8 and all(len(v)==2 for v in result.values())
            both=sorted([k for k,v in result.items()if all(a==b for a,b in v)])
            pairs=sum(all('F'+t+r+sty in both for r in 'bs')for t in 'PC'for sty in '12')
            side[mode]=dict(both=both,pairs=pairs,raw=result)
            if methods=='paired':assert len(both)==2*pairs
        res[methods]=side
    return res
def run():
    pins={'paired.md':'cfad8c3f5d70db22f6fa93e7d0716a9531d6acdcde45016bee55fca32d1a9aab',
          '../符号分工/cases.json':'6ad6d448a212fb52298200f592b18791660f8d290004e60dfd2e40513c6b15d8',
          'replay1/output/cues.json':'481a5ef0aa702ca643a707149b50d2e4a4effb68c3313485f27fa09be12b85f8',
          'cross1/output/cues.json':'9d285f3241f1466af744143199ee5e994135cdc922cdfedae911514f49477878',
          'passages.json':'5138b4fabe1528108c0e09c5afc9d3b4d9054a92d256f5c61d8fa0fb9eb26ffe',
          'predictions.json':'b04dd45c160628195bc267885e1d07f23c7dfc68c33c5b2188fe8e61736d63db'}
    assert all(sha(q)==v for q,v in pins.items())
    qs=[q['text']for q in get('passages.json')]
    assert len(qs)==len(set(qs))==56
    independent=dict(zip(models,get('cross1/output/cues.json'),strict=True))
    scores=get('predictions.json')
    ans={model:{name:query_models(qs,sc) for name,sc in methods.items()}for model,methods in scores.items()}
    again={model:{name:query_models(qs,sc) for name,sc in methods.items()}for model,methods in independent.items()}
    assert sha('judge.lock.json')==get('results.lock.json')['judge']
    for k in ['paired.py','judge.lock.json','results.lock.json']:pins[k]=sha(k)
    data={model:{name:evaluate(v)for name,v in methods.items()}for model,methods in ans.items()}
    assert {k:v for k,v in data.items()if k!='text'}=={k:{n:evaluate(v)for n,v in m.items()}for k,m in again.items()}
    return dict(pins=pins,D=local(),F=data)
def show(rec):
    for k,v in rec['D']['results'].items():
        for layer,tests in v.items():
            print(k,layer,'local full 4/4',[sum(len(row[m]['correct'])==4 for row in tests.values())for m in ('one','reverse','rename')])
    for k,v in rec['F'].items():
        def info(t):return [t[mode][kind]['pairs']for mode in ('one','paired')for kind in ('six','two','wrong_topic')]
        print(k,'paired maximum',*[max(z[c]for z in map(info,v.values()))for c in range(3,6)])
        for name,t in v.items():
            if k=='text'or name in ('mean12','max4')or t['paired']['six']['pairs']>=2:
                print(' ',name,info(t))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    data=run()
    if sys.argv[1:] == ['write']:put('paired.json',data)
    assert get('paired.json')==data
    show(data)
