"""Label-free diagnostics from frozen predictions. Only the separate evaluation function reads references."""
from transfer import *
import tempfile,shutil,subprocess,os
def dirs(kind):
    if kind=='hold':return A/'numeric',Path('D:/OpenO1-research/20261224/hold')
    assert kind=='test'
    return P,ROOT
def work(kind,m,write):
    p,cache=dirs(kind)
    folder=p/'blind'/m
    r=folder/read(folder/'seal.json')['tag']
    assert sha(r/'done.json')==read(folder/'seal.json')['receipt']
    run=read(r/'done.json');assert run['start']==sha(r/'start.json')and not run['exit']
    inputs=read(r/'start.json')['inputs']['test']
    f=p/(m+'_gates.json')
    with tempfile.TemporaryDirectory(dir=cache,prefix='gates_')as wd:
        t=Path(wd);(t/'data').mkdir()
        shutil.copyfile(G/'gates.py',t/'gates.py')
        assert sha(t/'gates.py')==sha(G/'gates.py')
        for h,l in inputs.items():
            q=t/'data'/h;q.mkdir()
            for name,src,z in [('input.txt',p/'text'/(h+'.txt'),h),('read.json',cache/'reads_hold'/m/h/'read.json',l['read.json']),('picks.json',r/(h+'.json'),run['outputs'][h+'.json'])]:
                shutil.copyfile(src,q/name)
                assert sha(q/name)==z
        ans=subprocess.run([sys.executable,'-I','-B','-X','utf8','gates.py'],cwd=t,capture_output=True,timeout=100,creationflags=subprocess.CREATE_NO_WINDOW)
        if ans.returncode:raise RuntimeError(ans.stderr.decode(errors='replace')[-1200:])
        payload=read(t/'out.json')
        assert set(payload['windows'])==set(inputs)
        result=dict(code=sha(G/'gates.py'),job=sha(Path(__file__)),rank=sha(r/'done.json'),spec=sha(G/'transfer.md'),**payload)
        if write:put(f,result)
        assert read(f)==result
        print(kind,m,sha(f)[:10],result['totals'])
def evaluate(kind,m,write):
    p,cache=dirs(kind)
    f=p/(m+'_gates.json')
    data=read(f);assert data['job']==sha(Path(__file__))and data['code']==sha(G/'gates.py')
    split=read(p/(m+'.json'));assert sha(p/(m+'.json'))==read(p/'summary.json')['results'][m]['score']
    assert split['blind']==data['rank']
    mask={(h,j):[r,b,n,c]for h,L in data['windows'].items()for j,r,b,n,c in L}
    assert len(mask)==data['totals']['compete']
    out={};receipts={}
    for way in score.WAYS:
        v=[z for z in split['rows']if z['stage']=='pre'and z['group']=='base_'+way]
        all_=[z for z in v if z['competitive']]
        assert all((z['h'],z['j']) in mask for z in all_)
        def flag(z):return mask.get((z['h'],z['j']),[False,0,0,0])
        gated=[z for z in all_ if flag(z)[0]]
        hard=[z for z in all_ if z['opposite']and z['overlap']>=2 and not z['copy']]
        joined=[z for z in hard if flag(z)[0]]
        mixed=[dict(z,treeend=z['treeend']if flag(z)[0]else z['tree'])for z in all_]
        mixed_layout=[dict(z,treeend=z['treeend']if flag(z)[1]else z['tree'])for z in all_]
        for k,z in [('covered',gated),('hard',hard),('gated_hard',joined),('switch',mixed),('prose_target',mixed_layout),('not_gated',[z for z in all_ if not flag(z)[0]])]:
            q=out[way+'_'+k]=score.stats(z)
            if z and k in ('covered','switch','prose_target'):print(way,k,q['papers'],q['n'],round(q['macro']['tree'],4),round(q['macro']['treeend'],4),q['treeend'].get('vs_max'))
        if kind=='hold':
            removals=set()
            for g,name,h,grp,span,real,local in read(B/'source_audit.json')['early_missing']:
                if g!='base_'+way:continue
                spans=read(cache/'reads_hold'/m/h/'read.json')['spans']
                j=next(j for j,r in enumerate(spans)if r[:2]==span)
                removals.add((h,j))
            first=[z for z in v if z['first']and (z['h'],z['j'])not in removals]
            out[way+'_article_first']=score.stats(first)
            out[way+'_article_first_competitive']=score.stats([z for z in first if z['competitive']])
            receipts[way]=[len(removals),len(first)]
    result=dict(job=sha(Path(__file__)),gate=sha(f),scores=sha(p/(m+'.json')),stats=out,corrected_first=receipts)
    target=p/(m+'_gated_scores.json')
    if write:put(target,result)
    assert read(target)==result
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('freeze','score','check')
    for m in rh.Q:
        if sys.argv[1]!='score':work(sys.argv[2],m,sys.argv[1]=='freeze')
        if sys.argv[1]!='freeze':evaluate(sys.argv[2],m,sys.argv[1]=='score')
