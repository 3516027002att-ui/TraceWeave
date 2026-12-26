"""Additional isolated reranker with predeclared text and state variants."""
import metrics as sc
from read_job import *
def pins():
    return dict(base=sha(G/'freeze.json'),methods={f:sha(G/f)for f in ('amend.md','frames.py','frame_job.py')})
def ensure():
    lock()
    assert read(G/'frame_lock.json')['files']==pins()
def launch(kind,m):
    ensure();orig=verify(kind,m);dest=G/kind/'frame'/m
    if (dest/'seal.json').exists():
        check(kind,m);return
    dest.mkdir(exist_ok=False,parents=True)
    assert free()>2400
    with tempfile.TemporaryDirectory(prefix='frames_',dir=ROOT)as wd:
        t=Path(wd);(t/'data').mkdir();(t/'out').mkdir()
        shutil.copyfile(G/'frames.py',t/'frames.py')
        inputs=read(orig/'done.json')['outputs']
        for h,y in inputs.items():
            a=t/'data'/h;a.mkdir()
            shutil.copyfile(G/kind/'text'/(h+'.txt'),a/'input.txt');shutil.copyfile(orig/(h+'.json'),a/'trace.json')
            assert sha(a/'input.txt')==h and sha(a/'trace.json')==y
        assert sorted(p.name for p in t.iterdir())==['data','frames.py','out']
        assert sha(t/'frames.py')==sha(G/'frames.py')
        put(dest/'start.json',dict(pins=pins(),model=m,kind=kind,inputs=inputs,start=utc()))
        tic=time.monotonic()
        ret=subprocess.run([sys.executable,'-I','-B','-X','utf8','frames.py'],cwd=wd,stdin=subprocess.DEVNULL,capture_output=True,timeout=100,creationflags=subprocess.CREATE_NO_WINDOW)
        if ret.returncode:raise RuntimeError(ret.stderr.decode(errors='replace')[-1000:])
        assert not ret.stdout and not ret.stderr
        output={}
        for f in (t/'out').iterdir():
            assert f.stem in inputs and not f.is_symlink()
            shutil.copyfile(f,dest/f.name);output[f.stem]=sha(dest/f.name)
        assert set(output)==set(inputs)
        put(dest/'seal.json',dict(outputs=output,start=sha(dest/'start.json'),elapsed=time.monotonic()-tic,utc=utc()))
    check(kind,m)
def check(kind,m):
    ensure();orig=verify(kind,m);d=G/kind/'frame'/m
    s=read(d/'seal.json');r=read(d/'start.json')
    assert sha(d/'start.json')==s['start']and r['inputs']==read(orig/'done.json')['outputs']
    assert r['pins']==pins()and (r['kind'],r['model'])==(kind,m)
    assert set(s['outputs'])==set(r['inputs'])
    for h,y in s['outputs'].items():assert sha(d/(h+'.json'))==y
    return d,orig
def score(kind,write):
    ensure()
    paths={m:check(kind,m)for m in K}
    p=G/kind;overall=read(p/'summary.json')
    sc.TEXT=['near','sentence','list','syntax','later','framed']
    sc.ALL=['positive','negative']+sc.TEXT+sc.STATE+['frame12','frameend']
    for m,(dst,orig)in paths.items():
        assert sha(p/(m+'.json'))==overall['results'][m]['record']
        data=read(p/(m+'.json'));docs=data['docs'];explicit=[];tot=collections.Counter()
        for k,v in docs.items():
            h=v['h'];f=read(dst/(h+'.json'));trace=read(orig/(h+'.json'))
            assert f['hash']==h
            P,C,M0=trace['pairs'],trace['cues'],trace['mentions']
            for c in v['cases']:
                i=c['index']
                r=f['rows'][i]if i is not None else {}
                for t in ('framed','frame12','frameend'):
                    pos=r.get(t);c['pred'][t]=None
                    if pos is not None:
                        pair=P[pos]
                        assert M0[pair['i']]['h']==c['h']and M0[pair['i']]['line']==M0[i]['line']
                        c['pred'][t]=C[pair['j']]['y']
                signs={C[P[j]['j']]['y']for j in r.get('explicit',[])}
                tot['available']+=int(c['y']is not None)
                if c['y']is not None and len(signs)==1:
                    y=next(iter(signs));tot['explicit']+=1;tot['agree']+=int(y==c['y'])
                    explicit.append([k,c['p'],i,c['h'],c['pos'],y,c['y'],r['explicit']])
                if len(signs)>1:tot['inconsistent']+=1
            for u in v['units']:
                rows=[c for c in v['cases']if c['p']==u['p']and c['index']in u['indices']and c['y']is not None]
                assert len(rows)==u['n']
                for t in ('framed','frame12','frameend'):
                    u['hits'][t]=sum(x['pred'][t]==x['y']for x in rows)
                    u['abstain'][t]=sum(x['pred'][t]is None for x in rows)
        rep={k:sc.summary(docs,k)for k in ('primary','any','sentence','unique','all_mixed','many')}
        for group,r in rep.items():
            if not r['groups']:continue
            base=data['reports'][group]
            for name in base['macro']:assert r['macro'][name]==base['macro'][name]
            for name in ['frame12','frameend']:
                copy={}
                for k,v in docs.items():
                    q=copy[k]={'doi':v['doi'],'units':[]}
                    for z in v['units']:
                        if z['tag']==group:q['units'].append(dict(z,hits=dict(z['hits'],joint12=z['hits'][name])))
                r[name]=sc.summary(copy,group)['joint12']
        row=dict(pins=pins(),prior=sha(p/(m+'.json')),seal=sha(dst/'seal.json'),reports=rep,explicit=explicit,counts=dict(tot))
        target=p/(m+'_frame.json')
        if write:put(target,row)
        assert read(target)==row
        r=rep['primary']
        print(kind,m,sha(target)[:10],dict(tot),r.get('best'),[round(100*r['macro'][key],1)for key in ('later','framed','joint12','frame12','frameend')]if r['groups']else [],r.get('frame12'),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['lock']:lock();put(G/'frame_lock.json',dict(utc=utc(),files=pins()))
    elif sys.argv[1]=='run':
        for m in K:launch(sys.argv[2],m)
    elif sys.argv[1]in ('score','check'):score(sys.argv[2],sys.argv[1]=='score')
    else:raise ValueError()
