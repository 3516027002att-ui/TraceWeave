"""Re-use the sealed hold workers and the same unsupervised training text, on new DOIs only."""
from pathlib import Path
import sys
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parent/'hold'))
import run_hold as rh, rank_job as job, test_scores as score, sensitivity as sens, ranker
from addresses import parse,opts,tokenizers
from corpus import B,D,sha,read,put,sha_text,collections,K
A=B/'hold';P=G/'numeric'
ROOT=Path('D:/OpenO1-research/20261224/promote')
def pins():
    job.checkpins()
    return {str(p.relative_to(B)):sha(p)for p in [G/'transfer.md',G/'transfer.py',G/'source_lock.json',A/'features.json',A/'sensitivity.py',A/'numeric/summary.json',B/'frozen.json',B/'new/complete.json']}
def project():
    p=read(P/'input.json')
    assert p['graph']==sha(P/'private.json')and p['pins']==pins()
    return p
def build(write):
    if write:(P/'text').mkdir(parents=True)
    tk=tokenizers();texts={};docs={};cnt=collections.Counter()
    for way in score.WAYS:cnt['repeat_'+way+'_n']=0
    assert read(G/'source_lock.json')['source']==sha(G/'sources.json')
    previous={q['doi']for kind in ('dev','test')for q in read(B/'long'/kind/'private.json').values()}
    excluded={}
    for k,v in read(G/'sources.json').items():
        path=D/v['path'];assert v['doi']not in previous and v['source']==sha(path)
        from xml.etree import ElementTree as ET
        body=ET.parse(path).getroot().find('body')
        if body.findall('.//p//table-wrap'):excluded[k]='nested_table';continue
        raw,edges,st,dr=parse(path)
        q=docs[k]=dict(doi=v['doi'],xml=v['source'],path=v['path'],tables=dict(st),picks={})
        for way in score.WAYS:
            x=opts(raw,edges,tk,way)
            if not x:continue
            group='base_'+way
            x['edges']=[v for v in x['edges']if v['orientation']==way]
            u=raw[slice(*x['bounds'])];h=x['hash'];assert h==sha_text(u)
            assert h not in texts or texts[h]==(q['doi'],u,x['tokens'])
            texts[h]=(q['doi'],u,x['tokens']);q['picks'][group]=x;cnt[group]+=1;cnt[group+'_n']+=len(x['edges'])
    assert not set(texts)&(set(read(A/'numeric/input.json')['order'])|set(read(B/'new/inventory.json')['order']))
    for h,(_,u,_)in texts.items():
        p=P/'text'/(h+'.txt')
        if write:
            with p.open('xb')as f:f.write(u.encode())
        assert sha(p)==h
    if write:put(P/'private.json',docs)
    assert read(P/'private.json')==docs
    item=dict(graph=sha(P/'private.json'),pins=pins(),order=sorted(texts),counts=dict(cnt),included=sum(bool(q['picks'])for q in docs.values()),excluded=excluded,total={m:sum(u[2][m]for u in texts.values())for m in K})
    if write:put(P/'input.json',item)
    assert project()==item
    print(item['graph'],len(texts),item['included'],cnt,item['total'],excluded,flush=True)
def setup():
    for module in [rh,job,score]:
        module.P=P;module.ROOT=ROOT;module.project=project
    project()
def validate(write):
    info=read(P/'summary.json')
    results={};strict={}
    ids={w['doi']:k for k,w in enumerate(read(P/'private.json').values())}
    for m in rh.Q:
        r=job.verify(m)
        old=A/'numeric/blind'/m
        assert read(r/'train.json')==read(old/read(old/'seal.json')['tag']/'train.json')
        x=info['results'][m];unit=x['summary']['base_table_first_pre']['competitive'];z=unit.get('treeend',{}).get('vs_max')
        results[m]=dict(n=unit['n'],doi=unit['papers'],ci=z,passed=bool(unit['papers']>=15 and z and z[0]>0))
        strict[m]=sens.audit(score,ranker,m,read(P/'private.json'),ids,x)
        print(m,results[m],flush=True)
    out=dict(source=sha(P/'summary.json'),pins=pins(),primary=results,passes=all(x['passed']for x in results.values()),sensitivity=strict)
    f=P/'transfer.json'
    if write:put(f,out)
    assert read(f)==out
    print('transfer',sha(f),out['passes'])
if __name__=='__main__':
    assert __debug__
    task=sys.argv[1]
    if task in ('build','rebuild'):build(task=='build')
    else:
        setup()
        if task in ('gpu','cpu','full','check'):
            rh.setup()
            if task=='gpu':
                for m in rh.Q:rh.pool.run('hold',m,sys.argv[2])
            elif task=='cpu':
                for m in rh.Q:rh.batch.launch('hold',m,sys.argv[2])
                rh.seal(True)
            else:rh.seal(False,task=='full')
        elif task=='rank':
            for m in rh.Q:job.launch(m,sys.argv[2])
        elif task in ('score','verify'):
            score.main(task=='score')
            validate(task=='score')
        elif task in ('result','check_result'):validate(task=='result')
        else:raise ValueError()
