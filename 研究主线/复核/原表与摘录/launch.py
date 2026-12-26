"""One finite local experiment. Separate, supervised dsh processes, no daemon."""
from dispatch import R,verify,read,write,run,seal,sha,utc,free
import concurrent.futures as cf
import sys,time,os,psutil,shutil
from pathlib import Path
os.chdir(R)
PHASES={'free':('自由提议.txt',1320),'located':('定位题.txt',1080)}
def allitems():
    order=read('名单.json')['actual']['chosen']
    return [code+'_'+('short' if (i+offset)%2 else 'full') for offset in range(2) for i,code in enumerate(order)]
def stat(log,kind,**kw):
    with log.open('a',encoding='utf8') as f:
        import json
        f.write(json.dumps({'utc':utc(),'event':kind,'free_MiB':free(),**kw},ensure_ascii=False)+'\n')
    print(kind,kw,free(),flush=True)
def args(phase,item,n):
    code,mode=item.split('_')
    inputs={'article.txt':R/'材料'/code/(mode+'.txt')}
    if phase=='located':inputs.update({'tasks.json':R/'材料'/code/'tasks.json'})
    return R/'提交'/phase/(item+'_'+str(n)),R/PHASES[phase][0],inputs,['result.json']
def receipt(phase,item):
    attempts=[]
    for n in [1,2]:
        out,spec,inputs,outputs=args(phase,item,n)
        if not out.exists():return None
        if not (out/'run.json').exists():
            raise RuntimeError('incomplete process or preflight; inspect without opening answers: '+out.name)
        r=read(out/'run.json')
        assert r['model']=='deepseek-v4.1-flash' and r['provider']=='opencode-free' and r['endpoint']=='https://opencode.ai/inference/go/v1'
        assert r['inputs']=={i:sha(p) for i,p in inputs.items()} and r['spec_sha256']==sha(spec)
        assert r['overlay_sha256']==sha('opencode-go.yml')
        attempts.append(out.name)
        result=out/'result.json'
        if result.is_file():
            assert sha(result)==r['outputs'][result.name]
            if not r['input_unchanged']:raise RuntimeError('inputs changed: '+item)
            return dict(attempts=attempts,result=result.relative_to(R).as_posix(),digest=sha(result),exit=r['exit'],aborted=r.get('aborted'))
        technical=r.get('aborted') in ('memory','working_set') or any(m in r['diagnostics'] for m in ['connection error','rate limit','overloaded','429'])
        if not technical or n==2:return dict(attempts=attempts,result=None,exit=r['exit'],aborted=r.get('aborted'),diagnostics=r['diagnostics'])
    raise AssertionError()
def check_stage(phase):
    if Path(phase+'收件.json').is_file():
        verify(phase+'收件.json')
        assert read(phase+'批次.json')=={item:receipt(phase,item) for item in allitems()}
        return True
    return False
def stage(phase,cap):
    verify('阅读前.json')
    if check_stage(phase):return
    log=R/(phase+'运行.jsonl')
    items=allitems()
    if phase=='located':assert check_stage('free')
    stat(log,'begin',stage=phase,items=len(items),cpu=psutil.cpu_percent(interval=0.4))
    pending=[x for x in items if receipt(phase,x) is None]
    since=0;minimum=free();lastlaunch=0
    running={}
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        while pending or running:
            minimum=min(minimum,free())
            for future in list(running):
                if not future.done():continue
                item=running.pop(future)
                r=future.result()
                recv=receipt(phase,item)
                stat(log,'collected',item=item,exit=r['exit'],aborted=r.get('aborted'),files=len(r['outputs']),minimum=r['minimum'],maximum=r['maximum'])
                if recv is None:
                    stat(log,'technical_repeat_at_end',item=item)
                    pending.append(item)
                if not r['outputs'] and (any(i in r['diagnostics'] for i in ['403','forbidden','billing','unauthorized','insufficient','quota','invalid api','model not found']) or sum(1 for s in items if s not in pending and s not in running.values() and (receipt(phase,s) or {}).get('result') is None)>=2):
                    raise RuntimeError('technical issues; inspect aggregate diagnostics')
            if time.monotonic()>cap:raise RuntimeError('time cap; resume pending only')
            reserve=4800 if running else 3300
            if pending and len(running)<2 and free()>=reserve and time.monotonic()-lastlaunch>8:
                verify('阅读前.json')
                if free()<reserve:continue
                item=pending.pop(0)
                n=2 if args(phase,item,1)[0].exists() else 1
                out,spec,inputs,outputs=args(phase,item,n)
                stat(log,'start',item=item,attempt=n)
                running[pool.submit(run,out,spec,inputs,outputs,seconds=PHASES[phase][1])]=item
                lastlaunch=time.monotonic()
            elif time.monotonic()-since>120:
                stat(log,'watch',pending=len(pending),running=list(running.values()),minimum=minimum)
                since=time.monotonic()
            if pending or running:time.sleep(4 if running else 12)
    completed={x:receipt(phase,x) for x in items}
    assert all(completed.values())
    stat(log,'close',n=len(completed),returned=sum(bool(z['result'])for z in completed.values()))
    write(phase+'批次.json',completed)
    seal(phase+'收件.json',['阅读前.json',phase+'批次.json',log,*sorted((R/'提交'/phase).glob('*/*.json'))])
    check_stage(phase)
def main(seconds):
    cap=time.monotonic()+seconds
    verify('原件后.json')
    verify('取件前.json')
    for phase in PHASES:stage(phase,cap)
    if not Path('开答前.json').exists():
        seal('开答前.json',['阅读前.json','free收件.json','located收件.json','free批次.json','located批次.json'])
    verify('开答前.json')
    print('both rounds closed',utc())
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1]=='--run'
    main(18*3600)
