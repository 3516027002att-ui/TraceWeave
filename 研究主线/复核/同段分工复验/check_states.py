"""Verify the frozen inputs and the mapping from visible characters to each of the two saved layers."""
from pathlib import Path
import sys,os,psutil
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from tokenizers import Tokenizer
from cohort import HERE,sha,read,dump,verify,MARK
from verify_pool import bychar,base
M=2**20
def guard():
    mem=psutil.virtual_memory().available/M
    peak=psutil.Process().memory_info().rss/M
    assert mem>2650 and peak<445,(mem,peak)
def verify_states(folder):
    verify(HERE/'输入封存.json')
    moved=folder=='移位续接'
    if moved:verify(HERE/'移位登记.json')
    verify(HERE/(folder+'封存.json'))
    src=HERE/folder
    def j(p):return read(src/(p+'.json'))
    meta,layout,tap=j('qwen'),j('qwen-pool'),j('tap')
    assert tap['dim']==1024 and tap['dtype']=='float32'
    assert layout['module']==sha(HERE.parent/'一段里的不同用处/pool.py')
    assert layout['output']==sha(src/'qwen-pool.npz')and meta['arrays']==sha(src/'qwen.npz')
    root=Path('D:/model/OpenO1')/base.FOLDERS['qwen']
    for name,path in [('runner.py',HERE/('runner12.py'if moved else 'runner.py')),('four_readers.py',HERE.parent/'four_readers.py'),('pack.json',HERE/'qwenpack.json'),('tokenizer.json',root/'tokenizer.json'),('config.json',root/'config.json')]:
        assert meta['hashes'][name]==sha(path),name
    assert base.HASH['qwen']in meta['hashes'].values()
    for file,h in tap['sha256'].items():assert h==sha(HERE/'词片读出实现'/file if file=='emit.py'else src/file)
    tk=Tokenizer.from_file(str(root/'tokenizer.json'));tk.no_padding();tk.no_truncation()
    pack=read(HERE/'qwenpack.json');plan=[];args=[];starts=[0];offsets=[0];nrefs=0;prefix=0
    orig=j('move')if moved else None
    for k,d in pack.items():
        for role in ('p','f'):
            for s in d[role]:
                guard()
                e=tk.encode(s,add_special_tokens=False)
                assert tk.decode(e.ids,skip_special_tokens=False)==s
                n=len(e.ids)
                if role=='p':
                    wanted=bychar(s,e);nrefs+=s.count(MARK)
                    for i in range(0,len(wanted),4):
                        b,l,r,a=wanted[i:i+4]
                        assert b==l+r and set(b)<=set(a)
                    # Verify removal by boundaries of whole matched tokens and by re-tokenizing the decoded subsequence.
                    ms=[];i=0
                    while True:
                        i=s.find(MARK,i)
                        if i<0:break
                        ms.append(set(range(i,i+len(MARK))));i+=len(MARK)
                    mask=set.union(*ms)
                    taken=[t for t,(a,b)in enumerate(e.offsets)if mask.intersection(range(a,b))]
                    assert len(taken)==3*len(ms)
                else:wanted=[list(range(n))];taken=[]
                keep=[i for i in range(n)if i not in taken]
                order=keep+taken
                pre=taken[0]if taken else len(keep)
                if role=='p':prefix+=pre
                if moved:
                    assert orig[len(plan)]==dict(order=order,keep=len(keep),first=pre)
                    rest=[e.ids[i]for i in keep]
                    z=tk.decode(rest,skip_special_tokens=False)
                    assert z.split()==s.replace(MARK,' ').split() and tk.encode(z,add_special_tokens=False).ids==rest
                    ix={i:j for j,i in enumerate(keep)}
                    wanted=[[ix[a]for a in row]for row in wanted]
                plan.append(wanted);starts.append(starts[-1]+len(wanted));offsets.append(offsets[-1]+n)
                args.append((k,role,n,keep,pre))
    assert len(plan)==793 and nrefs==637 and len(args)==len(plan)
    assert (not moved or len(orig)==len(plan))
    assert offsets==tap['offsets'] and starts==layout['starts']and plan==layout['plan']
    assert np.diff(offsets).tolist()==meta['lengths']==layout['lengths']
    counts=[];z=0
    for n in meta['lengths']:
        if not counts or z+n>1536:z=0;counts.append(0)
        z+=n;counts[-1]+=1
    assert counts==meta['batches']and len(counts)==61
    res=dict(n=offsets[-1],inputs=len(args),rows=starts[-1],empty=sum(not row for g in plan for row in g),
        prefix=prefix,nmarkers=nrefs,batches=len(counts),guard=j('guard'),seconds=meta['seconds'],weight_bytes=meta['weight_bytes'])
    if moved:
        pri=HERE/'原位续接'
        verify(HERE/'原位续接封存.json')
        assert read(pri/'tap.json')['offsets']==offsets
    for depth in (0,12):
        guard()
        name='qwen-h'+str(depth)+'.bin'
        err=0.;same=total=0;early=cap=0.;post=0;changed=0
        with np.load(src/'qwen.npz')as whole,np.load(src/'qwen-pool.npz')as pool:
            layer='m'+str(depth)
            a=whole[layer];b=pool[layer];last=whole['l'+str(depth)]
            assert a.shape==last.shape==(len(args),1024) and b.shape==(starts[-1],1024)
            assert a.dtype==b.dtype==np.float64
            def load(h,n):
                x=np.fromfile(h,dtype='<f4',count=n*1024).reshape(n,1024)
                assert np.isfinite(x).all()
                return x
            with (src/name).open('rb')as f:
                before=(pri/name).open('rb')if moved else None
                try:
                    for ii,((k,role,n,keep,pre),groups)in enumerate(zip(args,plan,strict=True)):
                        guard()
                        m=load(f,n);h=m.astype(float)
                        assert np.array_equal(h.mean(0),a[ii])and np.array_equal(m[-1],last[ii])
                        for j,g in enumerate(groups):
                            pred=h[g].mean(0)if g else np.zeros(1024)
                            err=max(err,float(abs(b[starts[ii]+j]-pred).max()))
                        if moved:
                            base_x=load(before,n)[keep];new=m[:len(keep)]
                            d=abs(base_x-new).max(1)
                            if role=='f':cap=max(cap,float(d.max()))
                            else:
                                early=max(early,float(d[:pre].max(initial=0)))
                                post+=len(keep)-pre
                                changed+=int((d[pre:]>0).sum())
                            total+=len(keep);same+=int((d==0).sum())
                    assert not f.read(1)
                    if moved:assert not before.read(1)
                finally:
                    if before:before.close()
            del a,b,last
        assert err<1e-12
        res[layer]=dict(err=err,same=same,n=total,max_prefix_error=early,max_cap_error=cap,after=post,changed=changed)
    if moved:res['controls_pass']=res['m0']['same']==res['m0']['n']and res['m12']['max_cap_error']==res['m12']['max_prefix_error']==0
    print(folder,res)
    dump(folder+'核对.json',res,(HERE/(folder+'核对.json')).exists())
    if moved:assert res['controls_pass'],res
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['原位续接'],['移位续接'])
    verify_states(sys.argv[1])
