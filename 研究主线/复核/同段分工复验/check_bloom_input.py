"""Small local input diagnostic. Extract six rows. No contextual layers, no training."""
from check_cell_tokens import HERE, local, file_digest
from hashlib import sha256
import json, math, struct, sys


def norm2(x):
    return math.fsum(t*t for t in x)


def read_weights(indices):
    m=json.loads((HERE.parent/'同组子项/执行/bloom/009.json').read_bytes())
    root=local("bloom")[0].parent
    cfg=(root/"config.json").read_bytes()
    assert sha256(cfg).hexdigest()==m['config']
    eps=json.loads(cfg)["layer_norm_epsilon"]
    with (root/'model.safetensors').open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==m['weight']=='a8702498162c95d68d2724e7f333c83d7be08de81cfc091455c38730682116d3'
        f.seek(0)
        n=struct.unpack('<Q',f.read(8))[0]
        assert n==30333
        info=json.loads(f.read(n))
        parts=sha256()
        def row(key,i=0):
            t=info[key]
            a,b=t['data_offsets']
            assert t['dtype']=='F16' and t['shape'][-1]==1024 and a<=a+2048*i<=b-2048
            f.seek(8+n+a+2048*i)
            raw=f.read(2048)
            parts.update(raw)
            return struct.unpack('<1024e',raw)
        raw={ix:row("word_embeddings.weight",ix) for ix in sorted(indices)}
        scale=row("word_embeddings_layernorm.weight")
        bias=row("word_embeddings_layernorm.bias")
    after={}
    for ix,vec in raw.items():
        mean=math.fsum(vec)/len(vec)
        sd=math.sqrt(norm2(v-mean for v in vec)/len(vec)+eps)
        after[ix]=[(v-mean)/sd*w+b for v,w,b in zip(vec,scale,bias,strict=True)]
    return {'embed':raw,'layernorm':after},dict(epsilon=eps,weight=m['weight'],slices=parts.hexdigest())


def analyze():
    raw=(HERE/'两列分词-bloom.json').read_bytes()
    assert sha256(raw).hexdigest()=='91c8c427e1dd219a0bf86a0aa59afdddaa2a39f1cde8d8fdc8b785429b5da6cb'
    data=json.loads(raw)['cases']
    indices=set()
    for case in data.values():
        for i in set(case['cost0']+case['time0']):
            indices.update(x['ids'][i] for x in case['variants'])
    assert len(indices)==6
    code,out=read_weights(indices)
    out['token_ids']=sorted(indices)
    for tag,case in data.items():
        out[tag]={}
        for name,v in code.items():
            rows=case['variants']
            positions=sorted(set(case['cost0']+case['time0']))
            norms=[]
            # Fixed positions. All other coordinates cancel exactly.
            assert all(i in positions or len(set(t))==1 for i,t in enumerate(zip(*(r['ids'] for r in rows),strict=True)))
            for i in positions:
                a,b,c,d=[v[r['ids'][i]] for r in rows]
                ns=norm2(math.fsum([w,-x,-y,z]) for w,x,y,z in zip(a,b,c,d,strict=True))
                if tag=='tabs':assert ns==0
                else:
                    j,k=[(3960,107775),(65470,4963)][i-9]
                    assert ns>0 and ns==norm2(x-y for x,y in zip(v[j],v[k],strict=True))
                norms.append(ns)
            out[tag][name]=dict(at0=positions,norm2=norms,norm=math.sqrt(math.fsum(norms)))
    return out

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']):raise SystemExit("make | check")
    out=analyze()
    path=HERE/'两列词向量.json'
    raw=json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if sys.argv[1]=='make':
        with path.open('x',encoding='utf8',newline='\n')as f:f.write(raw)
    if path.read_text(encoding='utf8')!=raw:raise SystemExit("changed")
    print(out['tabs'], out['joined'])
