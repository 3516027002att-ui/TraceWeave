"""Two fixed readouts from block 0, all heads before output projection. No generation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import psutil,sys,math,json,hashlib
P=psutil.Process()
def safe():
    if psutil.virtual_memory().available<2760*2**20:raise SystemExit('low memory')
safe()
import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import four_readers as orig
from check_cell_tokens import local
TARGET=D/'两列首层.json'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load():
    raw=D/'两列分词-bloom.json'
    assert digest(raw)=='91c8c427e1dd219a0bf86a0aa59afdddaa2a39f1cde8d8fdc8b785429b5da6cb'
    cases=json.loads(raw.read_bytes())['cases']
    table={}
    lex={}
    for label,c in cases.items():
        for t in c['variants']:
            for k,v in zip(t['ids'],t['pieces'],strict=True):
                assert lex.setdefault(k,v)==v
        table[label]=np.array([x['ids'] for x in c['variants']])
    forced=table['joined'].copy()
    assert list(forced[1,9:11])==[107775,4963]
    forced[1,9:11]=[3960,65470]
    table['aligned']=forced
    for key,t in table.items():
        rows=cases['tabs' if key=='tabs' else 'joined']['variants']
        for seq,record in zip(t,rows,strict=True):
            assert ''.join(lex[i]for i in seq)==record['line']
            assert [lex[i] for i in seq[-2:]]==['.','85']
    return table,sorted(lex)

def weights(ix):
    folder=local("bloom")[0].parent
    cfg=json.loads((folder/'config.json').read_bytes())
    file=folder/'model.safetensors'
    assert digest(file)==orig.HASH['bloom']
    assert cfg['num_attention_heads']==16 and cfg['n_embed']==1024
    eps=cfg['layer_norm_epsilon']
    with file.open("rb") as f:
        w=orig.Weights(f,'bloom')
        def ln(x,key):
            s=x-x.mean(-1,keepdims=True)
            return s/np.sqrt(eps+np.mean(s*s,axis=-1,keepdims=True))*w(key+'.weight')+w(key+'.bias')
        emb=np.concatenate([w(w.embed,i,1) for i in ix],axis=0).astype('f8')
        x=ln(emb,'word_embeddings_layernorm')
        y=ln(x,'h.0.input_layernorm')
        key='h.0.self_attention.query_key_value.'
        # Reduce memory: full matrix in float32, widen slices only.
        bias=w(key+'bias')
        qkv=np.empty((len(ix),3072),dtype='f8')
        for start in range(0,3072,192):
            part=w(key+'weight',start,192)
            qkv[:,start:start+192]=y@part.astype('f8').T+bias[start:start+192]
            safe()
        return dict(zip(ix,qkv.reshape(len(ix),16,3,64),strict=True)), w.count


def diff(v):
    return (v[0]-v[1])-(v[2]-v[3])


def brief(v):
    return [float(np.linalg.norm(h)) for h in v]


def measure(ids,pos,store):
    a=ids[:,:pos+1]
    mix=np.array([[store[key]for key in r]for r in a])
    q=mix[:,-1,:,0]
    assert np.array_equal(q,np.broadcast_to(q[0],q.shape))
    k=mix[:,:,:,1].transpose(0,2,1,3)
    v=mix[:,:,:,2].transpose(0,2,1,3)
    score=(k*q[:,:,None,:]).sum(-1)/8+np.arange(pos+1)*2.**(-np.arange(1,17)[:,None]/2)
    # Same score origin across all variants for each head.
    mass=np.exp(score-score.max(axis=(0,2),keepdims=True))
    n=mass[:,:,:,None]*v
    Z=mass.sum(-1)
    N=n.sum(-2)
    y=N/Z[:,:,None]
    # Cross-check with project's causal row-wise implementation.
    ref=[]
    from types import SimpleNamespace
    Tree=SimpleNamespace(forbidden=np.triu(np.ones((pos+1,pos+1),dtype=bool),1),pos=np.arange(pos+1))
    for seq in mix:
        yref=orig.attention(Tree,seq[:,:,0],seq[:,:,1],seq[:,:,2],True)[-1].reshape(16,64)
        ref.append(yref)
    referr=float(np.max(np.abs(ref-y)))
    assert referr<1e-9
    predN=N[0]-N[2]+N[3]
    predZ=Z[0]-Z[2]+Z[3]
    fail=np.flatnonzero(predZ<=0).tolist()
    mask=predZ>0
    gap=predN[mask]/predZ[mask,None]-y[1,mask]
    # Find interaction sites from ID tables alone. No hidden state threshold.
    joint=[int(i) for i,(aa,bb,cc,dd) in enumerate(a.T) if sorted([aa,dd])!=sorted([bb,cc])]
    ix=np.array(joint,dtype=int)
    corN=diff(n[:,:,ix,:]).sum(axis=1)
    corZ=diff(mass[:,:,ix]).sum(axis=1)
    adjustedZ=predZ-corZ
    assert min(adjustedZ)>0
    adjusted=(predN-corN)/adjustedZ[:,None]
    corrected=brief(adjusted-y[1])
    direct=brief(diff(y))
    assert max(corrected)<1e-9
    assert np.max(abs(diff(N)-corN))<1e-9 and np.max(abs(diff(Z)-corZ))<1e-9
    if not joint:assert not fail and np.max(abs(gap))<1e-9
    return dict(query0=pos,sites0=joint,failed0=fail,reference_max=referr,
        N_error=brief(diff(N)),Z_error=diff(Z).tolist(),raw=direct,
        valid0=np.flatnonzero(mask).tolist(),predicted=brief(gap),corrected=corrected)

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']):raise SystemExit('make | check')
    table,ix=load()
    store,nbytes=weights(ix)
    tests={}
    for form,t in table.items():
        for name,pos in [('dot',t.shape[1]-2),('end',t.shape[1]-1)]:
            y=measure(t,pos,store)
            assert y['sites0']==([9,10] if form=='joined' else [])
            tests[form+'/'+name]=y
            print(form,name,'nonpositive',y['failed0'],'max_ref',y['reference_max'])
            for key in ['raw','predicted','corrected']:
                z=y[key]
                print(key,'norm',math.hypot(*z),'min-max',(min(z),max(z))if z else None)
    result=dict(weights=orig.HASH['bloom'],bytes_read=nbytes,token_rows=len(ix),
        hashes={p.name:digest(p) for p in [D/'分词和首层预测前.md',D/'两列分词-bloom.json',Path(orig.__file__),Path(__file__)]},
        tests=tests)
    raw=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if sys.argv[1]=='make':
        with TARGET.open('x',encoding='utf8',newline='\n') as f:f.write(raw)
    if TARGET.read_text(encoding='utf8')!=raw:raise SystemExit('changed')
    print('OK',nbytes,len(ix),'peak MiB',P.memory_info().peak_wset//2**20,'free MiB',psutil.virtual_memory().available//2**20)
