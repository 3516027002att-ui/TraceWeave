"""Ask the designated dsh for code only. No execution of answers, no article data."""
from pathlib import Path
import ast, json, os, re, subprocess, sys, tempfile, time
import psutil
from dispatch_fifty import JOBS, READER, HERE, budget, d, digest, files

def spec(key):
    name, _, _, outputs=JOBS[key]
    text=(HERE/(name+'.txt')).read_text(encoding='utf-8-sig')
    text=text.split('\n\n',1)[1]
    pre=f"""Return ONLY Python source code for {outputs[0]}. Do not call tools. No local file reads, tests, execution, subprocess, internet, subagents or commentary in this turn. Inputs aren't accessible to you. No markdown fences. First line: # {outputs[0]}
This is code delivery. Your program will be reviewed, then run separately on the real files with Python 3.12 in a fresh cwd. Use Python stdlib only (no numpy, no subprocess, network or other paths). Single thread, <120s, <250 MiB. Write only {', '.join(outputs[1:])} in cwd, UTF-8 valid JSON. All indices start at 0. Validate input shape, lengths and finite values. If invalid, raise a clear exception. Never fabricate input or adjust criteria. Return the complete runnable program then stop.
"""
    if key=='split':
        post="""
test.json must be {"sha256":{filename:lowercase_hex for all 4 inputs},"cells":int,"max_diff":float,"groups":{group:{"pairs":int,"neg3":int,"neg5":int,"neg6":int,"neg4mid":int,"blocks":{status:count}}}}. cells counts all 3 fusions per cell. Omit neg4mid for new. Compare pair gaps to exact Fraction(1,100000000), store float(gap). For each feasible block, t is a string of an exact Fraction. For skipped blocks omit alt, otherwise alt must include every distinct alternative once. Generate unique multiset permutations by reducing counts, not factorial duplicates.
"""
    else:
        post="""
summary.json must be {"sha256":{filename:lowercase_hex for all 4 inputs},"totals":{group:{method:{"all":SUB,"safe":SUB,"paragraphs":int,"partition":int,"exact":int,"papers_renamable":int}}}}. SUB = {"counts":array as specified,"expected_same":{"paper":[str, str],"paragraph":[str,str]}}. Each two strings are sums of Fraction expectations for true-different then true-same pairs, per given subset. papers_renamable counts papers preserving equality globally. zip arrays always v1 C order, f8. Groups records must include doc,group,method,p. Use bool for safe, same and partition flags, integer for hits.
"""
    return pre+text.strip()+'\n'+post

def save(out,b,name):
    content=b.decode('utf-8-sig','strict').strip()
    fence=re.fullmatch(r'\x60{3}(?:python|py)?\s*\n([\s\S]*?)\n\x60{3}',content)
    if fence:
        content=fence[1].strip()
    if not 240<=len(content)<60000:
        return 'length'
    if not content.startswith(('# '+name,'import ','from ','"""')):
        return 'no source header'
    if re.search(r'(?i)(?:api[-_]?key|bearer|authorization|password|//opencode|[a-z]:\\users\\)',content):
        return 'unexpected sensitive metadata'
    try:
        tree=ast.parse(content)
    except SyntaxError:
        return 'syntax'
    if not tree.body:
        return 'empty'
    with (out/name).open('x',encoding='utf8',newline='\n') as f:
        f.write(content+'\n')
    return None

def launch(key,trial,limits):
    name,note,seconds,outputs=JOBS[key]
    out=HERE/(name+'程序'+str(trial))
    assert not out.exists()
    d.verify(READER/'阅读前.json')
    inputs=files()
    prompt=spec(key)
    need,stop,peak=limits
    if budget()!=limits or d.free()<need:
        return False
    with tempfile.TemporaryDirectory(prefix='o1_code_') as cwd:
        args,route=d.route(cwd)
        assert route['overlay_sha256']==digest(READER/'opencode-go.yml')
        assert route['provider']=='opencode-free' and route['endpoint']=='https://opencode.ai/inference/go/v1'
        assert route['model']=='deepseek-v4.1-flash'
        if budget()!=limits or d.free()<need:
            return False
        out.mkdir(exist_ok=False)
        (out/'task.txt').write_text(prompt,encoding='utf8')
        rec=dict(start=d.utc(),**route,run_type='code only',files={p.name:digest(p) for p in
                [Path(__file__), HERE/'按程序续接.md',HERE/note,HERE/(name+'.txt'),HERE/'dispatch_fifty.py',
                 READER/'dispatch.py',out/'task.txt',HERE/('audit_'+key+'50.py')]},
                verify_inputs={n:digest(p) for n,p in inputs.items()},minimum=d.free(),maximum=0,
                time_limit=seconds,reserve=stop,limit=peak,outputs={})
        d.write(out/'start.json',rec)
        tic=time.monotonic()
        print('start',key,trial,d.utc(),rec['minimum'],flush=True)
        with tempfile.TemporaryFile() as answer,tempfile.TemporaryFile() as diagnostics:
            proc=subprocess.Popen(args+['--permission-mode','read-only','--approval-policy','never','-'],
                stdin=subprocess.PIPE,stdout=answer,stderr=diagnostics,cwd=cwd,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                proc.stdin.write(prompt.encode('utf8'))
                proc.stdin.close()
                child=psutil.Process(proc.pid)
                while proc.poll() is None:
                    rec['minimum']=min(d.free(),rec['minimum'])
                    try:
                        rss=sum(c.memory_info().rss for c in [child]+child.children(recursive=True))
                        rec['maximum']=max(rec['maximum'],round(rss/d.M,2))
                    except psutil.NoSuchProcess:pass
                    reason=('memory' if rec['minimum']<stop else 'timeout' if time.monotonic()-tic>seconds
                            else 'working_set' if rec['maximum']>peak else None)
                    if reason:
                        rec['aborted']=reason
                        break
                    time.sleep(.8)
            except Exception as err:
                rec['aborted']=type(err).__name__
            finally:
                if proc.poll() is None:
                    d.release(proc)
                rec.update(exit=proc.wait(timeout=20),duration=round(time.monotonic()-tic,2),end=d.utc())
            answer.seek(0);diagnostics.seek(0)
            b=answer.read();log=diagnostics.read().decode('utf8','ignore').lower()
            rec.update(stdout_size=len(b),stderr_size=diagnostics.tell(),
                diagnostics=[w for w in ('permission denied','rate limit','billing','network error','unknown preset','quota','timeout','429','403','overloaded','unauthorized','error:') if w in log])
            if b and not rec['exit']:
                rec['issue']=save(out,b,outputs[0])
                if not rec['issue']:
                    rec['outputs'][outputs[0]]=digest(out/outputs[0])
            rec['other_files']=len(list(Path(cwd).iterdir()))
            d.write(out/'run.json',rec)
            print('return',key,rec['exit'],rec.get('aborted'),rec.get('issue'),rec['duration'],
                  rec['minimum'],rec['maximum'],len(rec['outputs']),rec['diagnostics'],flush=True)
            if not rec['outputs']: raise SystemExit(1)
    return True

def main(key,trial,minutes):
    out=HERE/(JOBS[key][0]+'程序'+str(trial))
    assert not out.exists() and trial in (1,2,3)
    if trial>1:
        last=d.read(out.with_name(out.name[:-1]+str(trial-1))/'run.json')
        assert last['exit'] or last.get('issue') or last.get('aborted')
    end=time.monotonic()+60*minutes
    limit=None
    while time.monotonic()<end:
        new=budget()
        if new!=limit:
            limit=new
            start=time.monotonic()
        if new and time.monotonic()-start>=90:
            if launch(key,trial,new):
                return
            limit=None
        time.sleep(6)
    raise SystemExit('No safe slot. No call.')

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in JOBS and 1<=int(sys.argv[3])<=360
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
