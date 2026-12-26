"""Build the registered 55-row design and read only the requested embedding rows and final affine maps."""
from check_pairs import *
import json,argparse,hashlib
def setup():
    z,u,_=rows()
    observed=defaultdict(list)
    orig=read(ROOT/'base.json')[0][4]
    idx=[m.start()+3 for m in re.finditer(r'\b0\.08\b',orig)]
    assert len(idx)==9
    for f,prefix in ((prior/'cases.json','old'),(DATA,'new')):
        for key,batch in read(f).items():
            if prefix=='old' and int(key)<19:continue
            body=batch[0][4]
            assert len(body)==len(orig)
            x=tuple(int(body[t])-8 for t in idx)
            assert x in set(map(tuple,z))
            observed[x].append(prefix+'/'+key)
    files=[observed[tuple(r)]for r in z]
    assert len(observed)==55 and Counter(map(len,files))=={1:43,2:12}
    assert files[0]==['old/019']
    assert [int(a[0].split('/')[1]) for a in files[1:19]]==list(range(21,38,2))+list(range(20,38,2))
    return dict(z=z.tolist(),files=files)
def maps():
    values={};audit={}
    for k in MODELS:
        root=folder(k)
        cfg=read(root/'config.json')
        cfg=cfg.get('text_config',cfg)
        orig=read(prior/'执行'/k/'019.json')
        assert orig['weight']==base.HASH[k] and orig['config']==sha(root/'config.json')
        pair=[orig['ids'][orig['refs'][9+i][-1]-1]for i in (1,3)]
        assert pair[0]!=pair[1]
        [name]=root.glob('*.safetensors')
        with name.open('rb')as f:
            w=base.Weights(f,k)
            a,b=[w(w.embed,i,1)[0].astype(float) for i in pair]
            if k=='bloom':
                weight=w('ln_f.weight').astype(float)
                bias=w('ln_f.bias').astype(float)
                eps=cfg['layer_norm_epsilon']
            else:
                weight=w('norm.weight').astype(float)+int(k in ('dec','qwen'))
                bias=np.zeros_like(weight)
                eps=cfg['rms_norm_eps']
            assert a.shape==b.shape==weight.shape==bias.shape
            audit[k]=dict(sha_recorded=orig['weight'],bytes_read=w.count,config=orig['config'],pair=pair,eps=eps,layers=orig['layers'],dim=len(a),
                          key_names=sorted(w.read))
            values.update({k+'_'+name:np.asarray(arr) for name,arr in dict(delta=b-a,weight=weight,bias=bias,eps=eps,pair=pair).items()})
    return values,audit
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    verify(ROOT/'登记.json');verify(ROOT/'前两款封存.json')
    m=setup();params,audit=maps()
    if args.write:
        with open('params.npz','xb')as f:np.savez(f,**params)
        for file,item in [('meta.json',m),('params.json',audit)]:
            with open(file,'x',encoding='utf8')as f:json.dump(item,f,allow_nan=False,indent=1)
    else:
        assert read(ROOT/'meta.json')==m and read(ROOT/'params.json')==audit
        with np.load(ROOT/'params.npz')as arr:
            assert set(arr.files)==set(params)
            for key,item in params.items():assert np.array_equal(item,arr[key])
    print('versions',len(m['files']),'files',sum(map(len,m['files'])),'read',sum(t['bytes_read'] for t in audit.values()))
