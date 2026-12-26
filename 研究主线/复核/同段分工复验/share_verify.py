"""Audit from independent paragraph grouping; compare all text, static and contextual choices."""
from pathlib import Path
from statistics import fmean
from collections import defaultdict,Counter
from itertools import product
import csv,sys,json,psutil
import share_job as j
from cue_verify import digest,parse
D=j.D
def load(k):
    base=D/('同段共享程序'+k)
    seal=D/'同段共享读前.json'
    pins=j.verify()
    assert pins==parse(seal)['hash']
    run=parse(base/'run.json')
    out=parse(base/'output/receipt.json')
    for info in (run,out):assert not info['exit']and not info.get('issue')and not info['extra']and not info.get('aborted')
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert all(pins[k]==v for k,v in run['files'].items())
    assert run['inputs']==out['inputs']=={'plan.json':digest(j.inputs()['plan.json'])}
    assert run['outputs']['cue.py']==out['source']==digest(base/'cue.py')
    assert out['run']==digest(base/'run.json') and out['unchanged']
    assert digest(base/'output/cues.json')==out['output']
    return parse(base/'output/cues.json'),{p.name:digest(p)for p in (
        Path(__file__),base/'run.json',base/'output/receipt.json',base/'output/cues.json',base/'cue.py',seal)}
def main(k):
    got,h=load(k)
    plan=parse(j.inputs()['plan.json'])
    schedules=plan['sites']
    frozen=parse(D/'按需后读复核.json')
    prior=parse(D/'后读地址复核.json')['timeline']
    raw=parse(D/'后读地址程序1/output/cues.json')
    with (D/'三套段号.tsv').open(encoding='utf8')as f:marks=list(csv.DictReader(f,delimiter='\t'))
    assert len(marks)==len(schedules)==len(raw)==637
    para=defaultdict(list)
    for i,(d,p,m,b,e,cuts,actions)in enumerate(schedules):
        v=marks[i]
        assert [d,p,m]==[v['doc'],int(v['p']),int(v['m'])]
        assert [d,p,m,b,e]==raw[i][:5] and cuts==[u[0]for u in raw[i][5]]
        assert int(v['col'])==prior[str(i)]['gold']==frozen['targets'][i]
        para[d,p].append(i)
    last={max(idx)for idx in para.values()}
    main_ids=set(range(637));nonfinal=main_ids-last
    assert len(last)==408 and len(nonfinal)==229
    clear={i for i,v in enumerate(marks)if v['risk']=='0'}
    assert len(clear)==635
    for i in nonfinal:
        assert schedules[i][:2]==schedules[i+1][:2]
        assert schedules[i][4]<=schedules[i+1][3]
    assert sum(schedules[i][4]for i in last)==frozen['full'][0]
    results=[]
    methods=['h0','h12','words']
    for (base,change),incoming in zip(product(range(4),[None,3,5]),got,strict=True):
        expected=defaultdict(lambda:[0]*5)
        chosen=[]
        for i,(d,p,m,b,e,cuts,actions)in enumerate(schedules):
            pos=actions[base]if change is None or i in last else change
            chosen.append(pos)
            old=cuts[actions[base]]
            end=cuts[pos]
            assert end>=old
            v=expected[d]
            v[0]+=int(i in nonfinal)
            v[1]+=end
            v[2]+=end if i in last else 0
            v[3]+=int(end>old)
            v[4]+=end-old
        assert json.dumps([base,change,chosen,expected],sort_keys=True)==json.dumps(incoming,sort_keys=True)
        total=list(map(sum,zip(*expected.values())))
        old_name=['zero','all16','dup16','until'][base]
        ref=frozen['policies'][old_name]
        assert total[0]==229 and total[1]-total[4]==ref['cost'][0] and total[2]==ref['cost'][1]
        choices=[]
        for i,q in enumerate(chosen):
            a=[[l for l,f in enumerate(y)if max(y)-f<=1e-8]for y in raw[i][5][q][3:]]
            assert a==prior[str(i)]['picks'][q]
            choices.append(a)
        scopes={}
        for name,subset in [('all',main_ids),('clear',clear),('nonfinal',nonfinal)]:
            detail={}
            for m,method in enumerate(methods):
                by=defaultdict(list)
                win=[];lost=[];diff=[]
                for i in sorted(subset):
                    goal=[int(marks[i]['col'])]
                    prev=frozen['picks'][i][base][m]
                    now=choices[i][m]
                    if prev!=now:diff.append(i)
                    if prev!=goal==now:win.append(i)
                    if prev==goal!=now:lost.append(i)
                    by[marks[i]['doc']].append(int(now==goal))
                ok=sum(map(sum,by.values()))
                if name!='nonfinal':assert ok==ref['by_scope'][name][method]['tp']+len(win)-len(lost)
                assert set(diff)<=nonfinal
                detail[method]=dict(tp=ok,macro=fmean(fmean(x)for x in by.values()),win=win,lost=lost,diff=diff)
            scopes[name]=detail
        results.append(dict(base=old_name,variant=change,total=total,scopes=scopes))
    return dict(hashes=h,nonfinal=sorted(nonfinal),articles=len({marks[i]['doc']for i in nonfinal}),results=results)
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2] in ('1','2')
    x=main(sys.argv[2])
    blob=(json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    out=D/'同段共享复核.json'
    if sys.argv[1]=='make':
        with out.open('xb')as f:f.write(blob)
    assert out.read_bytes()==blob
    print('articles',x['articles'])
    for r in x['results']:
        print(r['base'],r['variant'],r['total'],[(v['tp'],round(v['macro']*100,2),len(v['win']),len(v['lost']))for v in r['scopes']['all'].values()],[v['tp']for v in r['scopes']['nonfinal'].values()])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB',digest(out))
