"""Independent check of anonymous scores, ranks, token weights and all submitted distinct-column pairs."""
from pathlib import Path
from itertools import combinations,permutations
from collections import Counter,defaultdict
from contextlib import ExitStack
import re,sys,math,os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import psutil,numpy as np
from tokenizers import Tokenizer
from cohort import HERE as H,read,dump,verify,sha,MARK
from check_proposals import text_mats,cos,cent,group,base
M=2**20
def reserve():
    assert psutil.virtual_memory().available>=2700*M
    assert psutil.Process().memory_info().rss<490*M
def save(name,data):
    dump(name+'.json',data,(H/(name+'.json')).exists())
def vote(x):
    # Independent comparison on small blocks, without assuming any row ordering.
    y=x.flatten()
    z=np.empty_like(y)
    for j in range(0,len(y),64):
        z[j:j+64]=1/(12+(y[None,:]>=y[j:j+64,None]-1e-8).sum(axis=1))
    return z.reshape(x.shape)
class Compare:
    def __init__(self):
        self.amount=Counter();self.err=defaultdict(float);self.seen=set()
    def compare(self,key,got,expected,tag,tol=1e-10):
        assert key not in self.seen,key
        assert got.dtype==np.float64 and expected.shape==got.shape,key
        self.seen.add(key)
        err=float(np.abs(got-expected).max(initial=0))
        assert err<tol,(key,err,tol)
        self.err[tag]=max(self.err[tag],err);self.amount[tag]+=got.size
    def result(self):return dict(cells=dict(self.amount),max_error=dict(self.err),items=len(self.seen))
def check_score(moved):
    folder='移位分数'if moved else '原位分数'
    raw=H/('移位续接'if moved else '原位续接')
    for path in ['输入封存','四窗文字封存','分句文字封存',raw.name+'封存',folder+'封存','分数实现封存','分数实现前']:verify(H/(path+'.json'))
    meta=read(H/folder/'stats.json')
    L=read(H/'local33.json');C=read(H/'clause33.json')
    files={'local.json':H/'local33.json','clause.json':H/'clause33.json','mini.npz':H/'四窗文字/result.npz','clause.npz':H/'分句文字/result.npz',
           'qwen-pool.npz':raw/'qwen-pool.npz','retrieval.py':H.parent/'隐去图表编号/retrieval.py',
           'slot_score.py':H.parent/'一段里的不同用处/逐处排序实现/slot_score.py','score.py':H/folder/'score.py','scores.npz':H/folder/'scores.npz'}
    for key in ('program_sha256','input_sha256','output_sha256'):
        for name,d in meta[key].items():assert sha(files[name])==d,name
    source=(H/'分数实现/score.py').read_text(encoding='utf8')
    if moved:source=source.replace('qwen24','qwen6').replace('m24','m6')
    assert source==files['score.py'].read_text(encoding='utf8')
    c=Compare();T={}
    with ExitStack()as stack:
        z,mini,clause,pool=[stack.enter_context(np.load(files[f]))for f in ['scores.npz','mini.npz','clause.npz','qwen-pool.npz']]
        def test(k,w,n,v):
            key=k+'_'+w+'_'+n
            ref=z[key]
            c.compare(key,ref,v,'fused'if n.startswith('T')else 'raw')
            for j,s in enumerate(L[k]['f']):
                assert np.array_equal(ref[:,j],ref[:,L[k]['f'].index(s)])
            if w=='a':
                labels=L[k]['p'][3::4]
                for i,t in enumerate(labels):assert np.array_equal(ref[i],ref[labels.index(t)])
        for k,d in L.items():
            reserve()
            for src,enc,windows in ((d,mini,'blra'),(C[k],clause,'c')):
                u=group(cos(enc[k+'_p'],enc[k+'_f']).T,src['f']).T
                for j,w in enumerate(windows):
                    p=src['p'][j::len(windows)]
                    empty=np.array(p)=='missing'
                    t=0
                    for n,v in zip(('Sym','BM','Chr','Mini'),[*text_mats(p,d['f']),u[j::len(windows)].copy()],strict=True):
                        v[empty]=0;test(k,w,n,v);t=t+vote(v)
                    t[empty]=0;test(k,w,'T',t);T[k,w]=t
        assert set(pool.files)==({'m0','m1','m6','m12'}if moved else {'m0','m1','m12','m24'})
        for layer in pool.files:
            arr=pool[layer];off=0;label='qwen'+layer[1:]
            for k,d in L.items():
                reserve()
                end=off+len(d['p']);until=end+len(d['f'])
                y=cent(group(arr[end:until],d['f']))
                for j,w in enumerate('blra'):
                    empty=np.array(d['p'][j::4])=='missing'
                    x=arr[off+j:end:4].copy();x[empty]=0;x[~empty]=cent(x[~empty])
                    v=cos(x,y);test(k,w,label,v)
                    v=T[k,w]+vote(v);v[empty]=0;test(k,w,'T'+label,v)
                off=until
            assert off==len(arr)
            del arr
        for key in z.files:
            k,w,n=key.split('_')
            if w=='s':test(k,w,n,(z[k+'_l_'+n]+z[k+'_r_'+n])/2)
        assert len(c.seen)==len(z.files)==33*70==meta['matrix_count'] and set(z.files)==c.seen
        assert sum(c.amount.values())==meta['total_cells']
        if moved:
            with np.load(H/'原位分数/scores.npz')as first:
                same=0
                for key in z.files:
                    if 'qwen'not in key or key.endswith('qwen0'):
                        assert np.array_equal(first[key],z[key]),key
                        same+=1
                assert same==33*(7*5+5)
    print(folder,c.result())
    save(folder+'核对',c.result())
def weights(text,encoding):
    # Rebuild token intersection through individual character indexes, not range bisection.
    owners=defaultdict(set)
    for i,(l,r)in enumerate(encoding.offsets):
        for p in range(l,r):owners[p].add(i)
    units=[];omit=set();marks=[]
    for m in re.finditer(r'\S+',text):
        tokens=set.union(*(owners[p]for p in range(*m.span())))
        if m.group()==MARK:omit.update(tokens);marks.append(len(units))
        else:units.append(tokens)
    assert len(marks)==text.count(MARK)
    rows=[]
    for pivot in marks:
        u=Counter();w=Counter()
        for idx,pieces in enumerate(units):
            distance=pivot-idx-1 if idx<pivot else idx-pivot
            if distance>=24:continue
            keep=pieces-omit;assert keep
            for t in keep:u[t]+=1/len(keep);w[t]+=1/((1+distance)*len(keep))
        rows.append({name:[[i,r[i]/math.fsum(r.values())]for i in sorted(r)]for name,r in [('u',u),('w',w)]})
    return rows
def check_dist():
    src=H/'原位续接';folder=H/'同文距离'
    for name in ['输入封存','原位续接封存','同文距离封存','距离实现封存']:verify(H/(name+'.json'))
    assert sha(folder/'distance.py')==sha(H/'同文距离程序.py')
    pack=read(H/'qwenpack.json');off=read(src/'tap.json')['offsets'];wt=read(folder/'weights.json')
    root=Path('D:/model/OpenO1')/base.FOLDERS['qwen']
    tok=Tokenizer.from_file(str(root/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    c=Compare();n=0;total_rows=total_w=0
    with ExitStack()as stack:
        d=stack.enter_context(np.load(folder/'distance.npz'))
        f={l:stack.enter_context((src/('qwen-h%d.bin'%l)).open('rb')) for l in [0,12]}
        assert list(pack)==list(wt)
        for k,doc in pack.items():
            p=doc['p'];caps=doc['f']
            rows=[]
            for i,(s,sent)in enumerate(zip(p,wt[k],strict=True)):
                reserve()
                enc=tok.encode(s,add_special_tokens=False)
                assert len(enc.ids)==sent['n']==off[n+i+1]-off[n+i]
                pred=weights(s,enc)
                for got,expect in zip(sent['rows'],pred,strict=True):
                    assert set(got)==set(expect)
                    for typ in got:
                        for (a,b),(r,v)in zip(got[typ],expect[typ],strict=True):
                            assert a==r and abs(b-v)<1e-14
                            total_w+=1
                    total_rows+=1
                rows.append(pred)
            for layer,h in f.items():
                def vectors(i):
                    h.seek(off[i]*4096)
                    return np.fromfile(h,dtype='<f4',count=(off[i+1]-off[i])*1024).reshape(-1,1024).astype(float)
                means=np.array([vectors(n+len(p)+j).mean(axis=0)for j in range(len(caps))])
                means=group(means,caps)
                v=means-means.mean(0);norm=np.linalg.norm(v,axis=1)[:,None]
                v=np.divide(v,norm,out=np.zeros_like(v),where=norm!=0)
                hkey=k+'_H_'+str(layer)
                dot=d[hkey];a=0;scores={'u':[],'w':[]}
                for i,g in enumerate(rows):
                    reserve()
                    x=vectors(n+i);end=a+len(x);pred=x@v.T
                    c.compare(hkey+'#'+str(i),dot[a:end],pred,'all_token_dots',1e-9)
                    for row in g:
                        for typ,r in row.items():
                            coeff=np.zeros(len(x))
                            for idx,value in r:coeff[idx]=value
                            scores[typ].append(coeff@pred)
                    a=end
                assert a==len(dot)
                for typ,z in scores.items():
                    key=k+'_'+typ+'_'+str(layer)
                    c.compare(key,d[key],np.array(z),'weighted',1e-9)
            n+=len(p)+len(caps)
        assert len(d.files)==33*6 and n+1==len(off) and total_rows==637
    data=dict(c.result(),weights=total_w,rows=total_rows)
    print('distance',data);save('同文距离核对',data)
def check_ranks():
    for name in ['输入封存','原位分数封存','同文距离封存','全体提议封存','提议合并实现封存']:verify(H/(name+'.json'))
    p=H/'全体提议'
    assert sha(p/'predict.py')==sha(H/'提议合并实现/predict.py')
    pack=read(H/'qwenpack.json');orders=read(p/'ranks.json');offers=read(p/'offers.json')
    assert set(offers)==set(pack)
    visited=set();ranked=0;offered=Counter()
    with np.load(H/'原位分数/scores.npz')as orig,np.load(H/'同文距离/distance.npz')as dist,np.load(p/'combined.npz')as z:
        def verify_one(key,expected):
            nonlocal ranked
            assert key not in visited
            visited.add(key);x=z[key]
            assert x.dtype==np.float64 and np.isfinite(x).all()
            assert np.max(abs(x-expected))<1e-11,key
            for r,order in zip(x,orders[key],strict=True):
                assert sorted(range(len(r)),key=lambda j:(-r[j],j))==order
                ranked+=len(r)
            return x
        for key in orig.files:verify_one(key,orig[key])
        for k,doc in pack.items():
            reserve()
            for window in 'uw':
                for l in ['0','12']:
                    method=window+'_qwen'+l;key=k+'_'+method
                    x=verify_one(key,dist[k+'_'+window+'_'+l])
                    verify_one(k+'_'+window+'_Tqwen'+l,orig[k+'_b_T']+vote(x))
                    pairs=[];a=0
                    options=list(permutations(range(len(doc['f'])),2))
                    for g,s in enumerate(doc['p']):
                        n=s.count(MARK)
                        for i,j in combinations(range(a,a+n),2):
                            b,r=orders[key][i][0],orders[key][j][0]
                            if b==r:b,r=min(options,key=lambda t:(-(x[i,t[0]]+x[j,t[1]]),t))
                            pairs.append([g,i,j,b,r])
                        a+=n
                    assert len(x)==a and offers[k][method]==pairs,(k,method)
                    offered[method]+=len(pairs)
        assert len(visited)==len(z.files)==33*78 and set(z.files)==visited==set(orders)
    data=dict(matrices=len(visited),ranks=ranked,offers=dict(offered))
    print(data);save('全体提议核对',data)
if __name__=='__main__':
    assert __debug__
    name,=sys.argv[1:]
    reserve()
    {'原位':lambda:check_score(False),'移位':lambda:check_score(True),'距离':check_dist,'提议':check_ranks}[name]()
