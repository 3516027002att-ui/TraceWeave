"""Projection of the locked independent reference. Keep the prediction stage separate."""
from pathlib import Path
import sys,json,hashlib,math,re
from collections import Counter,defaultdict
from datetime import datetime,timezone
B=Path(__file__).resolve().parent
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):
    with p.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=1)
def get(p):return json.loads(p.read_bytes())
def labels():
    assert sha(B/'graph.json')=='d2d4b8201d3be0ee25d20945f86918733b5ec9a3cb4fc75d2a4bc0a453fb935f'
    graph=get(B/'graph.json')
    source={}
    req={}
    # Anchor the role to the printed edge in the graph, independently of the case generator.
    incoming={r['output']:r for r in graph['edges']}
    for k,v in graph['nodes'].items():
        q=v['anchors'][0]['quote']
        if v['kind']=='definition':source[q]=k
        if v['kind'] in ('report','later_comparison'):
            link=incoming[k]
            via=link['inputs'][0].rstrip('#')
            assert via==v['target'] and via==k[:2]
            if via.endswith('s'):
                assert link['kind']=='numeric_sum' and link['inputs'][1:]==[k[0]+'b#',k[0]+'d#']
            # Removing reference to column numbers affects scope. Only the role is projected here.
            req[q]=['R'+k,via]
            req[re.sub(r'α\d+|\d+\.\d+|\d+','_',q)]=['M'+k,via]
    # Explicit key, no role() or generation code. Last char distinguishes the question wording.
    for tag,field in [('C','self-confidence'),('P','practice performance')]:
        for name,tail in [
            ('b1','report the slope for higher caste workers, not the slope for lower caste workers.'),
            ('b2','ignore the slope for lower caste workers, report the slope for higher caste workers.'),
            ('s1','report the slope for lower caste workers, not the slope for higher caste workers.'),
            ('s2','ignore the slope for higher caste workers, report the slope for lower caste workers.'),
            ('d1','subtract the higher caste slope from the lower caste slope.'),
            ('d2','report the lower caste slope minus the higher caste slope.')]:
            req['For '+field+', '+tail]=['F'+tag+name,tag+name[0]]
    assert len(source)==6 and len(req)==28
    rows=[]
    for r in get(B/'passages.json'):
        *cs,q=r['text'].splitlines()
        assert len(cs)==6 and set(cs)==set(source)
        slots=[source[c]for c in cs]
        code,gold=req[q]
        rows.append(dict(label=code,target=gold,order=slots,query=q))
    assert Counter(x['label']for x in rows)=={label:2 for label,k in req.values()}
    for a,b in zip(rows[:28],rows[28:],strict=True):
        assert a['label']==b['label'] and a['order']==b['order'][::-1]
    return rows
def decide(scores,ids,eps):
    assert len(scores)==6 and all(math.isfinite(x) for x in scores)
    ix=sorted(range(6),key=lambda j:-scores[j])
    return ids[ix[0]] if scores[ix[0]]-scores[ix[1]]>eps else '-'
def metrics(rows,values,eps):
    book={}
    for r,vals in zip(rows,values,strict=True):
        label,target,order=r['label'],r['target'],r['order']
        z=book.setdefault(label,dict(target=target,got=[],in_topic=[]))
        z['got'].append(decide(vals,order,eps))
        z['in_topic'].append(decide([a if v[0]==target[0] else -5 for a,v in zip(vals,order)],order,eps))
    result={}
    for group in ('R','M','F'):
        c={label:z for label,z in book.items()if label.startswith(group)}
        n=len(c)
        both=[label for label,v in c.items()if v['got']==[v['target']]*2]
        good=lambda idx:sum(z['got'][idx]==z['target'] for z in c.values())
        r=dict(n=n,forward=good(0),reverse=good(1),both=len(both),flip=sum(len(set(v['got']))>1 for v in c.values()),
             theme=sum(all(a[0]==v['target'][0]for a in v['got']) for v in c.values()),
             constrained=sum(v['in_topic']==[v['target']]*2 for v in c.values()),
             reject=sum(v['got'].count('-') for v in c.values()))
        if group in ('R','M'):
            r['p50']=sum(label.endswith('*')for label in both)
        else:
            r['paired']=sum(all('F'+topic+t+style in both for t in 'bs')for topic in 'PC'for style in '12')
            r['differences']=sum(label[2]=='d'for label in both)
        assert r['both']<=min(r['theme'],r['constrained'],r['forward'],r['reverse'])
        result[group]=r
    return dict(stats=result,cases=book)
def score():
    assert sha(B/'predictions.json')==get(B/'predictions.lock.json')['output']
    assert sha(B/'seal.json')==get(B/'predictions.lock.json')['seal']
    rows=labels()
    result={}
    for k,layers in get(B/'predictions.json').items():
        assert len(layers)==(4 if k=='text'else 21)
        block={}
        for method,values in layers.items():
            r=metrics(rows,values,1e-8)
            t=metrics(rows,values,1e-6)
            r['wider_tolerance']=t['stats']
            r['changes']=[key for key in r['cases']if t['cases'][key]['got']!=r['cases'][key]['got']]
            block[method]=r
        result[k]=block
    return result
def pins():
    return {f:sha(B/f)for f in ['before.md','graph.json','reference.py','design.md','build.py','passages.json','seal.json','judge.py','methods.py']}
def show(out):
    for k,methods in out.items():
        print(k,'R M F | p50R p50M | paired | changes')
        for name,data in methods.items():
            r=data['stats']
            print(name,*[r[group]['both']for group in 'RMF'],'|',r['R']['p50'],r['M']['p50'],'|',r['F']['paired'],'|',len(data['changes']))
def main(mode):
    lock=B/'judge.lock.json'
    if mode=='seal':
        put(lock,dict(utc=utc(),files=pins(),labels=labels()))
        print(sha(lock));return
    assert get(lock)['files']==pins() and get(lock)['labels']==labels()
    out=score()
    path=B/'results.json'
    if mode=='score':
        assert get(lock)['utc'][:19]<=get(B/'predictions.lock.json')['utc'][:19]
        put(path,out)
        put(B/'results.lock.json',dict(utc=utc(),judge=sha(lock),predictions=sha(B/'predictions.lock.json'),results=sha(path)))
    else:assert mode in ('check','show')
    fixed=get(B/'results.lock.json')
    assert fixed['judge']==sha(lock) and fixed['predictions']==sha(B/'predictions.lock.json') and fixed['results']==sha(path)
    assert get(path)==out
    if mode!='check':show(out)
    print(sha(path))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    main(sys.argv[1])
