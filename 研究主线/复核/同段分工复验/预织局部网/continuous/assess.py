"""Link previously sealed proposals to the external graph. One evaluation item per original report."""
import sys,hashlib,json,math,time
from pathlib import Path
from xml.etree import ElementTree as ET
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent))
from judge import get,put,sha,labels,metrics,utc
assert __debug__
def address():
    g=get(B.parent/'graph.json')
    assert sha(B.parent/'graph.json')=='d2d4b8201d3be0ee25d20945f86918733b5ec9a3cb4fc75d2a4bc0a453fb935f'
    xml=B.parent.parent/'后三类补取/w01.xml'
    assert g['sha256']==sha(xml)
    p=[''.join(a.itertext())for a in ET.parse(xml).getroot().find('body').iter('p')]
    data=get(B/'stream.json')
    assert data['text']=='\n'.join(p[34:52])
    def loc(node):
        a=node['anchors'][0]
        n=a['container']
        l,r=a['span']
        start=sum(len(s)+1 for s in p[34:n])
        assert a['quote']==data['text'][start+l:start+r]
        indices=[i for i,(x,y) in enumerate(data['spans']) if x<=start+l and start+r<=y]
        return indices[0]if len(indices)==1 else None
    definitions={k:loc(v) for k,v in g['nodes'].items()if v['kind']=='definition'}
    dst={k:loc(v)for k,v in g['nodes'].items()if v['kind'] in ['report','later_comparison']}
    def unique(items):
        return {k:v if list(items.values()).count(v)==1 else None for k,v in items.items()}
    src=unique(definitions)
    dest=unique(dst)
    gold={k:[dest[k],src[g['nodes'][k]['target']]] for k in dest}
    assert len(gold)==8 and len(src)==6
    return dict(definitions=src,edges=gold)
def summary(candidates,base,scores):
    n=len(base['text'])
    out={}
    for method,allrows in scores.items():
        assert len(allrows)==n and all(len(row)==i and all(math.isfinite(v)for v in row)for i,row in enumerate(allrows))
        pools={}
        for pool in ['any','filtered']:
            table={}
            for task,(i,j) in candidates['edges'].items():
                if i is None or j is None:
                    table[task]=dict(ok=False)
                    continue
                assert i>j
                ids=range(i)if pool=='any'else [t for t in base['definition'] if t<i]
                arr=allrows[i]
                r=sum(arr[t]>=arr[j]-1e-8 for t in ids)if j in ids else None
                best=max((arr[t]for t in ids),default=-math.inf)
                table[task]=dict(ok=i in base['target'],rank=r,count=len(ids),before=i-j,
                                 top=[t for t in ids if arr[t]>=best-1e-8])
            cuts={}
            for k in [1,2]:
                good=[task for task,rec in table.items()if rec.get('rank')and rec['rank']<=k]
                chosen=[task for task in good if table[task]['ok']]
                cuts[str(k)]=dict(correct=good,with_detection=chosen,both_later=all(x in chosen for x in ('Pd*','Cd*')),
                    branches=[v for v in 'PC'if all(v+t+'!' in chosen for t in 'bds')],low_confidence='Cs!'in chosen)
            pools[pool]=dict(rows=table,cut=cuts)
        out[method]=pools
    return out
def seal():
    names=['assess.py','build.py','engine.py','guard.py','design.md','stream.json','propose.py','../judge.py','../methods.py','../graph.json','../predictions.lock.json']
    return {name:sha(B/name)for name in names}
def calc(kind):
    pre=get(B/'text.plan.json')
    assert pre['files']==seal()and pre['addresses']==address()
    a=pre['addresses']
    assert get(B/'text.lock.json')['score']==sha(B/'text.json') and get(B/'text.lock.json')['seal']==sha(B/'text.plan.json')
    b=get(B/'text.json')
    meta=b['candidates']
    assert meta['spans']==get(B/'stream.json')['spans']
    sources=set(a['definitions'].values())-{None}
    targets={q[0]for q in a['edges'].values()}-{None}
    q=set(meta['definition'])
    f=set(meta['target'])
    report=dict(pins={'plan':sha(B/'text.plan.json'),'text':sha(B/'text.lock.json')},count=len(meta['text']),
        identified=dict(sources=sorted(q&sources),other_sources=sorted(q-sources),missing_sources=sorted(sources-q),
                        targets=sorted(f&targets),other_targets=sorted(f-targets),missing_targets=sorted(targets-f)),
        methods={'text':dict(stream=summary(a,meta,b['scores']))})
    if kind=='text':return report
    for model in ('qwen','dec','bloom','smol'):
        out=B/(model+'.proposals.json')
        rec=B/(model+'.proposals.lock.json')
        assert get(rec)['score']==sha(out)and get(rec)['seal']==sha(B/'seal.json')
        report['pins'][model]=sha(rec)
        d=get(out)
        full=summary(a,meta,d['stream'])
        short={name:metrics(labels(),scores,1e-8) for name,scores in d['short'].items()}
        assert len(full)==13 and len(short)==6
        def compare(tag):
            if tag=='stream':
                getset=lambda v:set(full[v]['filtered']['cut']['1']['with_detection'])
            else:
                getset=lambda v:{k[1:]for k,c in short[v]['cases'].items() if k.startswith('R')and c['got']==[c['target']]*2}
            l,r=getset('raw12'),getset('subtract12')
            return dict(old=sorted(l),new=sorted(r),gain=sorted(r-l),loss=sorted(l-r),passes=l<r)
        result={tag:compare(tag)for tag in ['stream','fixed']}
        report['methods'][model]=dict(stream=full,short=short,compare=result,both=all(q['passes']for q in result.values()))
    return report
def show(o):
    print(o['identified'])
    for k,data in o['methods'].items():
        print(k,'all 1,2 | restricted 1,2 | both p50 at 2 | fixed R')
        for method,s in data['stream'].items():
            print(method,*[len(s[pool]['cut'][m]['with_detection'])for pool in ['any','filtered']for m in '12'],
                  int(s['filtered']['cut']['2']['both_later']),data.get('short',{}).get(method,{}).get('stats',{}).get('R',{}).get('both','-'))
        if 'compare'in data:print(data['compare'])
if __name__=='__main__':
    if sys.argv[1:]==['seal']:
        put(B/'text.plan.json',dict(utc=utc(),files=seal(),addresses=address()))
        print(sha(B/'text.plan.json'))
    else:
        mode,kind=sys.argv[1:]
        assert kind in ('text','all')and mode in ('write','check')
        report=calc(kind)
        name=B/(kind+'.checked.json')
        if mode=='write':put(name,report)
        assert get(name)==report
        show(report)
