"""Independent recheck. The answer key and the mapping from labels to objects are never opened here."""
from verify_pool import *
def literal(s,t):
    return [m.start() for m in re.finditer('(?='+re.escape(t)+')',s)] if t else []
def evidence(pack):
    full=read('短引对照/proof.json');hist={}
    for k,v in pack.items():
        marks=[(p,i,m.start())for p,s in enumerate(v['p'])for i,m in enumerate(re.finditer(re.escape(MARK),s))]
        proposals=read(f'逐处阅读/{k}/result.json')
        ok=unique=single=0;multi=[]
        for choice,expect,(p,i,start)in zip(proposals,full[k],marks,strict=True):
            j,q,c=map(choice.get,('f','quote','caption'))
            assert (choice['p'],choice['i'])==(p,i)and 0<=j<len(v['f'])
            para=v['p'][p];f=v['f'][j]
            qa=literal(para,q);ca=literal(f,c)
            spans=[a for a in qa if a<=start and start+len(MARK)<=a+len(q)]
            passes=bool(spans and ca and 0<len(q)<=180 and 0<len(c)<=180)
            got=dict(p=p,i=i,f=j,pos=start,q_all=qa,q_hit=spans,c_all=ca,strict=passes,
                     n_p=para.count(MARK),n_q=q.count(MARK),qlen=len(q),clen=len(c))
            assert got==expect,(k,p,i,got,expect)
            ok+=passes
            marks_shown={z for pp,z,t in marks if pp==p and any(a<=t and t+len(MARK)<=a+len(q)for a in qa)}
            unique+=int(passes and len(marks_shown)==1)
            single+=int(passes and len(marks_shown)==1 and len(ca)==1)
            if not passes or len(marks_shown)>1:multi.append([p,i,sorted(marks_shown)])
        hist[k]=dict(total=len(marks),ok=ok,unique=unique,single=single,other=multi)
    assert len(hist)==17 and sum(o['total']for o in hist.values())==287
    save('短引逐项核对.json',hist)
    print('anchors',*[sum(h[t]for h in hist.values())for t in ('total','ok','unique','single')])
def cos(a,b):
    m=np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    return np.divide(a@b.T,m,out=np.zeros_like(m),where=m!=0)
def vote(x):
    return 1/(12+(x.ravel()[:,None]>=x.ravel()[None,:]-1e-8).sum(axis=0).reshape(x.shape))
def text_mats(p,f):
    def matrix(seq):
        words=sorted(set().union(*(w.keys()for w in seq)))
        return np.array([[q[w]for w in words]for q in seq],dtype=float)
    n=len(p)
    strings=[t.lower()for t in p+f]
    x=matrix([Counter(re.findall('[a-z0-9]+',t))for t in strings])
    z=matrix([Counter(zip(s,s[1:],s[2:]))for s in strings])
    def bow(lib):
        y=x[:lib];length=y.sum(1,keepdims=True)
        w=2.2*y/(y+.3+.9*length/length.mean())
        return (w[:n]*np.log((lib+1)/((y>0).sum(0)+.5)))@(x[n:] if n==lib else w[n:]).T
    return bow(len(x)),bow(n),cos(z[:n],z[n:])
def group(arr,labels):
    x=arr.copy()
    for s in set(labels):
        I=np.flatnonzero(np.array(labels)==s)
        if len(I)>1:x[I]=arr[I].mean(axis=0)
    return x
def cent(arr):
    if len(arr)<2 or (arr==arr[:1]).all():return np.zeros_like(arr)
    return arr-arr.mean(0)
def check_all():
    assert __debug__
    for m in ('窗口集','短引对照','逐处排序续','分组甲','分组乙','逐处阅读逐件','词句向量'):verify(HERE/(m+'封存.json'))
    verify(HERE/'逐处排序续前.json')
    pack,local=doc_input();evidence(pack)
    meta=read('逐处排序续/stats.json')
    paths={'local.json':Path('局部.json'),'mini.npz':Path('余弦原值.npz'),'retrieval.py':PRE/'retrieval.py','slot_score.py':Path('逐处排序实现/slot_score.py'),'scores.npz':Path('逐处排序续/scores.npz')}
    keys=['qwen','dec','bloom','smol']
    for k in keys:paths[k+'-pool.npz']=raw(k)/(k+'-pool.npz')
    for attr in ['input_sha256','output_sha256','program_sha256']:
        for k,h in meta[attr].items():assert sha(paths[k])==h,k
    visited=set();counts=Counter();error=defaultdict(float);T={}
    def test(k,v,method,got):
        label=k+'_'+v+'_'+method
        assert label not in visited
        visited.add(label)
        ref=out[label];assert ref.shape==got.shape and ref.dtype==np.float64
        err=float(np.max(np.abs(got-ref)));assert err<1e-10,(label,err)
        tag='votes' if method[0]=='T'else 'base'
        error[tag]=max(error[tag],err);counts[tag]+=ref.size
        if v=='a':
            i=0
            for para in pack[k]['p']:
                n=para.count(MARK);assert abs(ref[i:i+n]-ref[i]).max()<1e-12
                i+=n
            assert i==len(ref)
        for j,s in enumerate(local[k]['f']):assert abs(ref[:,j]-ref[:,local[k]['f'].index(s)]).max()<1e-12
    with np.load(paths['scores.npz'])as out,np.load('词句向量/result.npz')as mini:
        for k,d in local.items():
            u=group(group(cos(mini[k+'_p'],mini[k+'_f']),d['p']).T,d['f']).T
            for offset,v in enumerate('blra'):
                p=d['p'][offset::4];empty=np.array(p)=='missing'
                t=0
                for method,m in zip(('Sym','BM','Chr','Mini'),[*text_mats(p,d['f']),u[offset::4].copy()],strict=True):
                    m[empty]=0;test(k,v,method,m);t=t+vote(m)
                t[empty]=0;test(k,v,'T',t);T[k,v]=t
        for model in keys:
            with np.load(paths[model+'-pool.npz'])as store:
                for layer in store.files:
                    label=model+layer[1:];a=store[layer];base=0
                    for k,d in local.items():
                        end=base+len(d['p']);stop=end+len(d['f'])
                        y=cent(group(a[end:stop],d['f']))
                        for j,v in enumerate('blra'):
                            x=a[base+j:end:4].copy()
                            missing=np.array(d['p'][j::4])=='missing'
                            x[~missing]=cent(x[~missing]);x[missing]=0
                            z=cos(x,y);test(k,v,label,z)
                            plus=T[k,v]+vote(z);plus[missing]=0
                            test(k,v,'T'+label,plus)
                        base=stop
                    assert base==len(a)
        assert visited==set(out.files) and len(visited)==meta['matrix_count']==17*37*4
        assert sum(counts.values())==meta['total_cells']
    report=dict(matrices=len(visited),cells=counts,max_error=error)
    print(report);save('排序逐项核对.json',report)
if __name__=='__main__':check_all()
