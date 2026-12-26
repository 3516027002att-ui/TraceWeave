"""Small post-opening check for one disclosed PLOS paragraph. Python stdlib only."""
from pathlib import Path
import hashlib, json, sys, struct, ast, zipfile, math
from bisect import bisect_left
from itertools import permutations, combinations
from fractions import Fraction as F
ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name).read_bytes())
def checkfile(seal,name):
    hasher=hashlib.sha256()
    with (ROOT/name).open('rb') as fd:
        for buf in iter(lambda:fd.read(65536),b''):hasher.update(buf)
    assert hasher.hexdigest()==read(seal)['files'][name],name
def matrix(archive,name,n,m):
    with archive.open(name+'.npy') as f:
        assert f.read(6)==b'\x93NUMPY' and f.read(2)==b'\x01\x00'
        h=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode('ascii'))
        assert h==dict(descr='<f8',fortran_order=False,shape=(n,m)),h
        v=struct.unpack('<%dd'%(n*m),f.read())
        assert all(map(math.isfinite,v))
        return v
def vote(raw):
    s=sorted(raw)
    return [F(1,12+len(s)-bisect_left(s,x-1e-8)) for x in raw]
def selected(x,assignment):
    return tuple(x[11*(3+i)+j] for i,j in enumerate(assignment))
def fsum(v):
    return sum(v) if isinstance(v[0],F) else math.fsum(v)
def compare(v,base,wrong,orders):
    totals={k:fsum(selected(v,a)) for k,a in orders.items()}
    trace=totals[base]
    best=max(totals.values())
    other=max(z for k,z in totals.items() if k!=base)
    comp=totals[wrong]
    gain=trace-comp
    return dict(original=float(trace),cycle=float(comp),gap=float(gain),exact=str(gain) if isinstance(gain,F) else None,
                by_slot=[float(i-j) for i,j in zip(selected(v,orders[base]),selected(v,orders[wrong]))],
                better=sum(z>trace+1e-8 for z in totals.values()),gap_best_other=float(trace-other),
                best=[k for k,z in totals.items() if abs(z-best)<=1e-8],
                totals={k:float(z) for k,z in totals.items()})
def run():
    checkfile('材料封存.json','answers.json')
    checkfile('材料封存.json','pack.json')
    p='全体提议/combined.npz'
    checkfile('全体提议封存.json',p)
    info=read('answers.json')['u18']
    sites=[i for i,s in enumerate(info['slots']) if s['p']==3]
    ids=[info['slots'][i]['j'] for i in sites]
    assert info['m']==11 and len(info['slots'])==15 and sites==[3,4,5,6] and ids==[6,5,1,9]
    doc=read('pack.json')['u18']
    assert doc['p'][3].count('[REF]')==4
    pub=read('原段重查.json')['u18_3']
    ts=[str(int(x.rsplit('.t',1)[1])) for x in pub['direct_targets']]
    assert ts==list('1345')
    mapping=dict(zip(ts,ids))
    orders={''.join(k):[mapping[x]for x in k] for k in permutations(ts)}
    base='1345'; wrong='3415'
    scores={}
    def record(k,v): scores[k]=compare(v,base,wrong,orders)
    arr={}
    with zipfile.ZipFile(ROOT/p) as archive:
        def load(k):return matrix(archive,'u18_'+k,15,11)
        n=0
        for w in 'blrcuw':
            def name(l):return w+'_'+l
            if w in 'blrc':
                vals=[]
                for lab in ['Sym','BM','Chr','Mini']:
                    raw=load(name(lab))
                    v=vote(raw)
                    record(name(lab)+'.raw',raw)
                    record(name(lab),v)
                    vals.append(v)
                    if w=='b':arr[lab]=v
                t=[sum(a) for a in zip(*vals)]
                stored=load(name('T'))
                assert all(abs(a-b)<1e-12 for a,b in zip(selected(t,ids),selected(stored,ids)))
                assert all(abs(float(t[j])-stored[j])<1e-12 for j in range(33,77)),w
                if w=='b':base_t=t
                record(name('T'),t)
                if w=='c':continue
            else:t=base_t
            for l in ([0,1,12,24] if w in 'blr' else [0,12]):
                lab='qwen'+str(l)
                raw=load(name(lab))
                rec=vote(raw)
                fused=[a+b for a,b in zip(t,rec)]
                stored=load(name('T'+lab))
                assert all(abs(float(fused[j])-stored[j])<1e-12 for j in range(33,77)),(w,l)
                n+=44
                record(name(lab)+'.raw',raw)
                record(name(lab),rec)
                record(name('T'+lab),fused)
                if w=='b':arr[lab]=rec
    for k,t in pub['kunming']['proposals'].items():
        st=scores[k]
        assert abs(st['original']-t['original'])<1e-12 and abs(st['cycle']-t['top'])<1e-12
        assert st['best']==[wrong]
        for (i,j) in combinations(range(4),2):
            x=list(base);x[i],x[j]=x[j],x[i]
            assert abs(st['original']-st['totals'][''.join(x)]-t['swap_margin'][str(i)+str(j)])<1e-12
    component={k:{q:str(fsum(selected(a,ids))-fsum(selected(a,cols))) for q,cols in orders.items()}for k,a in arr.items()}
    return dict(article=pub['doi'],section='u18 paragraph 3',rows=sites,columns=mapping,correct=base,cycle=wrong,
        original_captions={k:doc['f'][j]for k,j in mapping.items()},fused_cells_checked=n,exact_gaps=component,score=scores)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    res=run();file=ROOT/'昆明拆票.json'
    if sys.argv[1]=='--make':
        with file.open('x',encoding='utf8') as f:json.dump(res,f,ensure_ascii=False,allow_nan=False,indent=1)
    assert res==read(file.name)
    for k,v in res['score'].items():
        if k.startswith('b_') or k in ['c_T','r_T','l_T','w_Tqwen12','w_qwen12','w_qwen12.raw','u_qwen12','u_Tqwen12']:
            print(k,'cycle %+.7f'%v['gap'],'to best other %+.7f'%v['gap_best_other'],v['best'],v['better'])
