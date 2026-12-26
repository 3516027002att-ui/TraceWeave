"""Prior fixed caches. Send only a mathematical specification to dsh, no article text."""
from pathlib import Path
import re,sys
N=Path(__file__).resolve().parent
P=N.parent
V=P/'符号分工'
sys.path.insert(0,str(P))
import cue_job as j
d,sha=j.d,j.digest
j.SPEC,j.PLAN=N/'local.txt',N/'local.md'
keys=('qwen','dec','bloom','smol')
def pack():
    assert sha(V/'seal.json')=='4dbdb060b8b42251f4b93fb5d9072ad8a7e024045a0ad36331331603ab55b49c'
    assert sha(N/'graph.json')=='d2d4b8201d3be0ee25d20945f86918733b5ec9a3cb4fc75d2a4bc0a453fb935f'
    assert sha(V/'cases.json')==d.read(V/'seal.json')['pins']['files']['同段分工复验/符号分工/cases.json']
    c=d.read(V/'cases.json')
    texts=c['texts']+c['queries']
    rows=[i for tag,x,y,z,i in c['design'] if tag=='D']
    assert len(rows)==4
    result=[]
    for key in keys:
        rec=d.read(V/(key+'.guard.json'))
        assert rec['status']=='ok' and rec['seal']==sha(V/'seal.json')
        for f,h in rec['files'].items():assert sha(V/f)==h
        inputs=d.read(V/(key+'.input.json'))
        paths,offsets=inputs['paths'],inputs['offsets']
        def slices(i):
            spans=[];names=[]
            for m in re.finditer(r'coefficient α([45]) ([^.,]+)',texts[i]):
                names.append(int(m[1])-4)
                a,b=m.span(2)
                idx=[v for v,(u,w)in zip(paths[i],offsets[i],strict=True) if u<b and w>a]
                assert len(idx)>=3
                spans.append(idx)
            return spans,names
        a,n=zip(*(slices(i)for i in rows))
        assert all(sorted(q)==[0,1]for q in n)
        b=[slices(i)[0][0]for i in range(len(c['texts']),len(texts))]
        assert len(b)==4
        for tag,x,y,z,i in c['design']:
            if tag=='S':assert slices(i)[0]==a[2*x+y]
        result.append(dict(a=a,b=b,n=n))
    return result
def inputs():
    return {'in.json':N/'local_in.json',**{'v%d.npz'%i:V/(k+'.states.npz')for i,k in enumerate(keys)}}
j.inputs=inputs
def pins():
    paths=[N/p for p in ['local.md','local_job.py','local.txt','reference.py','before.md','graph.json']]+list(inputs().values())+[
        V/'cases.json',V/'seal.json',V/'scores.json',P/'cue_job.py',P/'dispatch_fifty.py',P/'return_code.py',j.B/'dispatch.py']
    paths.extend(V/(k+'.'+s) for k in keys for s in ['input.json','guard.json'])
    return {p.relative_to(P.parent).as_posix():sha(p)for p in paths}
if __name__=='__main__':
    assert __debug__
    mode=sys.argv[1]
    lock=N/'local.lock.json'
    if mode=='seal':
        d.write(N/'local_in.json',pack())
        d.write(lock,dict(utc=d.utc(),pins=pins()))
        print(sha(lock))
    else:
        assert pins()==d.read(lock)['pins']
        num=sys.argv[2]
        assert num in ['1','2']
        path=N/('replay'+num)
        if mode=='ask' and len(sys.argv)==3:
            if num=='2':
                rec=d.read(N/'replay1/run.json')
                assert not rec['outputs'] and not rec['stdout_bytes'] and rec['exit']
            j.ask(path)
        elif mode=='run' and len(sys.argv)==4:j.run(path,sys.argv[3])
        else:raise ValueError(mode)
