"""After both seals, original scoring, independent replay, quote and visibility checks only."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,hashlib

D=Path(__file__).resolve().parent
def load(name):
    return json.loads((D/(name+'.json')).read_bytes())
def h(p):
    return hashlib.sha256((D/p).read_bytes()).hexdigest()

def question_checks(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['phase'],r['code'],r['id'])].append(r)
    assert len(rows)==14 and len({(a,b)for _,a,b in groups})==10 and len(groups)==11
    out=[]
    for (phase,article,q),cases in groups.items():
        assert len({z['recovered']for z in cases})==1
        assert len({str(z['cited'])for z in cases})==1
        ok=cases[0]['recovered']
        states=[r['status']for r in cases]
        assert all((s!='unscored')==ok for s in states)
        out.append(dict(phase=phase,code=article,id=q,indices=[r['index'] for r in cases],
                        original_score=ok,status=states,
                        all_blocked=all(s=='blocked' for s in states) if ok else None,
                        row_reopen=all(r['can_reopen_changed_row'] for r in cases) if ok else None))
    return out

def calc():
    required=['阅读前','free收件','located收件','开答前','原计分','独立复算','开答后短引复查','缺交诊断']
    assert all((D/(k+'.json')).is_file() for k in required)
    from dispatch import verify
    for k in required[:4]: verify(k+'.json')
    rec=load('独立复算')
    src=load('原计分')
    paired=load('缺交诊断')
    assert not rec['differences'] and len(rec['rows'])==280
    assert all(h(k)==v for k,v in paired['hashes'].items())
    assert all(h(k)==v for k,v in rec['digests'].items())
    agg={}
    by_paper={}
    for phase,kind in [('free','H'),('located','H'),('located','D'),('located','R'),('located','all')]:
        name=phase+'_'+kind
        details=paired['results'][name]
        by_paper[name]={a:[d['fixed']['total']['n'],*[d['fixed']['total'][m]['V']for m in ('full','short')]]
                     for a,d in details.items() if a!='all'}
        sub=details['all']['fixed']
        table=sub['total']
        agg[name]={'delta':table['delta'],'bounds':table['relaxed'],'paired':table['paired']}
        for mode in ('full','short'):
            rows=[r for r in rec['rows']if (r['phase'],r['which'])==(phase,mode) and kind in ('all',r['kind'])]
            assert len(rows)==table['n']
            masks={k:sum(r[k] for r in rows)for k in
                   ('original','recovered','visible','supported','reported','overclaim','abstained')}
            assert all(masks[k]==table[mode][{'recovered':'V'}.get(k,k)]for k in masks)
            counts=Counter()
            nonrecovery=[]
            for r in rows:
                if r['expected']=='U':
                    k='u_ack' if r['choice']=='U' else 'u_assert' if r['decided'] else 'u_other'
                elif not r['reported']:k=r['choice']
                elif r['choice']=='U':k='abstain'
                elif not r['original']:k='wrong_dir'
                elif not r['valid']:k='format'
                elif not r['locations']:k='address'
                elif not r['fields']:k='field'
                else:k='verified'
                counts[k]+=1
                if r['expected']!='U' and not r['recovered']:
                    nonrecovery.append([r['code'],r['id'],k])
            assert counts['verified']==masks['recovered']
            assert counts['u_assert']==masks['overclaim'] and counts['abstain']==masks['abstained']
            assert sum(counts.values())==len(rows)
            agg[name][mode]=dict(n=len(rows),**masks,categories=dict(counts),
                   errors=table[mode]['errors'],eligible=table[mode]['C'],
                   by_tier={k:[v['n'],v[mode]['V']] for k,v in sub['by_tier'].items()},lost=nonrecovery)
    traces=[]
    for summary in rec['runs']:
        item=summary['code']+'_'+summary['which']+'_'+str(summary['attempt'])
        path='提交/'+summary['phase']+'/'+item+'/run.json'
        assert h(path)==load(summary['phase']+'收件')['files'][path]
        r=json.loads((D/path).read_bytes())
        assert (r['provider'],r['model'],r['endpoint'])==('opencode-free','deepseek-v4.1-flash','https://opencode.ai/inference/go/v1')
        assert r['outputs']=={} or r['input_unchanged']
        traces.append([summary['phase'],item,r['minimum'],r['maximum'],r.get('aborted'),summary['received']])
    return dict(hashes={k:h(k+'.json')for k in required}|{'program':h(Path(__file__).name)},
          paired=agg,papers=by_paper,quotes=question_checks(load('开答后短引复查')),
          costs=rec['cost'],runs=traces,meta=src['meta'])

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    dest=D/'收件与分题复核.json'
    if sys.argv[1]=='make':assert not dest.exists()
    result=calc()
    raw=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    if sys.argv[1]=='make':
        with dest.open('x',encoding='utf8',newline='\n')as f:f.write(raw)
    assert dest.read_bytes()==raw.encode()
    for key,data in result['paired'].items():
        print(key,data['delta'],data['bounds'],data['paired'])
        for mode in ('full','short'):
            a=data[mode]
            print(mode,a['n'],a['eligible'],a['original'],a['recovered'],a['visible'],a['categories'],a['errors'])
    print('questions',len(result['quotes']))
    print('OK')
