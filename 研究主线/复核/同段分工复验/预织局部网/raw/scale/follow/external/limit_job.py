"""Cold replay of old scoring envelopes; send only the specification, keep data local."""
import sys,json
from pathlib import Path
E=Path(__file__).resolve().parent
X=E.parent
sys.path.insert(0,str(X.parents[3]))
import cue_job as j
j.SPEC=E/'limit.txt';j.PLAN=E/'limit.md'
j.inputs=lambda:{'data.json':E/'limit_data.json'}
def read(p):return json.loads(p.read_bytes())
def get(root,m):
    p=root/'joint';base=p/'blind'/m;s=read(base/'seal.json');src=base/s['tag']
    assert j.digest(src/'done.json')==s['receipt']
    a=read(p/(m+'_b.json'))
    assert j.digest(p/(m+'_b.json'))==read(p/'summary_b.json')['results'][m]['score']
    names=sorted({q['doi'] for q in a['docs'].values()if any(d['primary'] for d in q['paragraphs'])})
    assert len(names)==a['reports']['primary']['articles'] and len(a['text'])==5
    groups=[]
    for key,q in sorted(a['docs'].items()):
        f=src/(q['hash']+'.json');assert j.digest(f)==a['proposals'][q['hash']]
        data=read(f)
        for g in q['paragraphs']:
            if not g['primary']:continue
            items=[]
            for k in g['items']:
                if k['status']!='eligible':continue
                n=data['rows'][k['row']]
                assert n['span']==k['pos'] and n['picks']==k['picks']
                c=data['clusters'][n['cluster']]['candidates']
                threshold=min([u['grade'] for u in c.values() if u['12']is not None],default=None)
                choices={}
                for i,u in c.items():
                    v=data['mentions'][int(i)];code=v['h'];decision=v['decisions']['linked'][0]
                    t=choices.setdefault(code,[code,decision,False,False])
                    assert t[1]==decision
                    if u['12']is not None:
                        t[2]=True;t[3]|=u['grade']==threshold
                items.append([n['cluster'],[k['h'],k['y']],list(choices.values()),[n['picks'][i]for i in a['text']],n['picks']['link12']])
            groups.append([names.index(q['doi']),len(groups),items])
    assert len(groups)==a['reports']['primary']['groups']
    return groups
def data():
    return [get(root,m) for root in (X,X/'extra') for m in ('qwen','dec','bloom','smol')]
if __name__=='__main__':
    assert __debug__
    out=E/'limit1'
    if sys.argv[1]=='prep':
        with (E/'limit_data.json').open('x',encoding='utf8') as u:json.dump(data(),u,ensure_ascii=False)
    else:
        assert read(E/'limit_data.json')==data()
        if sys.argv[1]=='ask':j.ask(out)
        elif sys.argv[1]=='run':j.run(out,sys.argv[2])
        else:raise ValueError()
