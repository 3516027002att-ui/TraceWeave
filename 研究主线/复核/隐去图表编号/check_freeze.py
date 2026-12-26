"""Check inputs, program manifests, returns, and logged numeric sensitivity. No cross-reference IDs loaded."""
from check_readers import *
def review(which):
    seen=set()
    def visit(path):
        path=path.resolve()
        if path in seen:return
        seen.add(path)
        if path.suffix=='.json' and (path.stat().st_size<100000):
            v=read(path)
            if isinstance(v,dict)and 'when'in v and isinstance(v.get('files'),dict):
                for key,digest in v['files'].items():
                    p=HERE/key  # manifests were written from the experiment root, including those under 独立阅读/
                    assert sha(p)==digest,(path.name,key)
                    if '封存' in key or '读数' in key or '前.json' in key or '登记' in key or '交回.json' in key:visit(p)
    files=['用途核查登记.json','独立阅读封存.json','共引排序实现封存.json','文字排序封存.json','运行版计分封存.json','匿名整包.json']
    report={'readers':{},'compact':{},'costs':{}}
    pack=material()
    for k in which:
        d=group(k)
        path=ranking(k)
        files.extend([k+'-读数.json',str(path)+'封存.json'])
        log=read(k+'-分段核对.json')
        summary=Counter()
        for key,label,n,old,new in log['rank_changes']:
            p,f=pack[key].values()
            row=lambda ids:sorted((p[i//len(f)],f[i%len(f)])for i in ids)
            summary['same_text' if row(old)==row(new)else 'changed_text']+=1
            summary[key]+=1
        stats=dict(n=log['tokens'],seconds=log['seconds'],low=log['low'],peak=log['peak'],batches=log['batches'],
                   duplicates=len(log['duplicates']),maxrel=max(a['max'] for a in log['layers'].values()),
                   maxerr=log['maxerr'],changes=dict(summary),nchanges=len(log['rank_changes']))
        report['readers'][k]=stats
        report['costs'][k]=read(path/(k+'.json'))
    for g in ('分段甲','分段乙'):
        if (Path(g+'封存.json')).exists():
            files.append(g+'封存.json')
            s=read(Path(g)/'report.json')
            assert all(r['exit']==0 for r in s['events'])and [r['key']for r in s['events']]==s['models']
    for doc in files:visit(Path(doc))
    specs={'英文向量':'英文向量运行.txt'}
    for name in ('文字排序','英文向量','共引排序实现','盲读计分实现','全文结构实现','分段甲','分段乙')+tuple(str(ranking(k))for k in which):
        rec=read(Path(name)/'run.json')
        assert rec['provider']=='opencode-free' and rec['endpoint']=='https://opencode.ai/inference/go/v1' and rec['model']=='deepseek-v4.1-flash'
        assert rec['exit']==0 and rec['spec_sha256']==sha(specs.get(name,name+'.txt')),name
    report['manifest_count']=len(seen)
    report['total']=sum(e['n']for e in report['readers'].values())
    report['compact']=read('检索核验.json')
    return report
if __name__=='__main__':
    assert __debug__
    full='--full' in sys.argv
    out=review(['qwen','dec','bloom']+(['smol']if full else []))
    print(out['total'],out['manifest_count'])
    for k,a in out['readers'].items():print(k,a['changes'])
    if full:
        if Path('盲读复核.json').exists():assert out==read('盲读复核.json')
        else:
            with open('盲读复核.json','x',encoding='utf8')as f:json.dump(out,f,ensure_ascii=False,indent=1)
