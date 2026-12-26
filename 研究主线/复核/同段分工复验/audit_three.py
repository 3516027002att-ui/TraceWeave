"""Open the known 01 rows only after both forecasts exist. Not a blind experiment."""
from three_only import HERE,FORECAST,TOKENS,META,PLAN,sha,np,psutil,sys,Path
from plus_ids import PATCHED,IDS
from types import SimpleNamespace
import json,math
import check_first_row as old

RESULT=HERE/'三格复核.json'
def audit():
    assert sha(FORECAST)=='2a099f0ca3a3af9b2acf84b50188fb2a9b0d206aff818f85ae1bc9f04d22ccca'
    assert sha(PATCHED)=='ab062273e42f7fa445d8e4feb7285598295956a36615ff5f38f36fb7e2af9439'
    with np.load(FORECAST,allow_pickle=False) as f,np.load(PATCHED,allow_pickle=False) as g:
        assert f['code']==sha(HERE/'three_only.py') and f['plan']==sha(PLAN)
        assert g['code']==sha(HERE/'plus_ids.py') and g['base']==sha(FORECAST)
        assert sha(old.TARGET)=='c6db2dbc2425cbfd6e8e69d517972c5fc6b466530047b613776f79a8da4564d7'
        previous=json.loads(old.TARGET.read_bytes())
        assert sha(Path(old.__file__))==previous['hashes']['check_first_row.py']
        assert sha(Path(old.orig.__file__))==previous['hashes']['four_readers.py']
        table,ix=old.load()
        for label,rows in table.items():
            use='tabs' if label=='tabs' else 'joined'
            assert np.array_equal(rows[[0,2,3]],TOKENS[use])
        assert set(ix)-set(f['rows'])==set(IDS.values())
        changes={j:int(t) for j,t in enumerate(table['joined'][1]) if table['aligned'][1,j]!=t}
        assert changes==IDS and np.array_equal(g['targets'],list(changes.items()))
        m=json.loads(META.read_bytes())
        root=old.local('bloom')[0].parent
        assert sha(root/'config.json')==m['config']==g['config']==f['config']
        assert old.orig.HASH['bloom']==previous['weights']==m['weight']
        store,nbytes=old.weights(ix)  # full file hash before independent QKV
        cases={}
        fails=[]
        def l2(x):
            return float(np.linalg.norm(x))
        for label,rows in table.items():
            for name,cut in [('dot',-2),('end',-1)]:
                count=rows.shape[1]+cut+1
                ref=label+'/'+name
                key=('tabs' if label=='tabs' else 'joined')+'_'+name+'_'
                assert int(f[key+'pos'])==count-1
                y=np.stack([store[i] for i in rows[1,:count]])
                tree=SimpleNamespace(pos=np.arange(count),forbidden=np.tri(count,k=0,dtype=bool).T & ~np.eye(count,dtype=bool))
                z=old.orig.attention(tree,y[:,:,0],y[:,:,1],y[:,:,2],True)[-1].reshape(16,64)
                a=f[key+'anchor']
                b=f[key+'ratio']
                w=f[key+'weights']
                direct=f[key+'direct']
                last=g[name] if label=='joined' else a
                o=previous['tests'][ref]
                raw=abs(np.linalg.norm(direct-z,axis=1)-o['raw'])
                est=abs(np.linalg.norm(b-z,axis=1)-o['predicted'])
                assert not o['failed0']
                r=dict(position=count-1,direct=l2(direct-z),ratio=l2(b-z),anchor=l2(a-z),
                       anchor_vs_ratio=l2(a-b),with_ids=l2(last-z) if label=='joined' else None,
                       first_pass_max_head_change=float(max(max(raw),max(est))),
                       self_range=[float(w.min()),float(w.max())],min_common_z=float(min(f[key+'common_z'])),
                       min_relative_z=float(min(f[key+'az'])),head_errors=np.linalg.norm(last-z,axis=1).tolist())
                if max(r['anchor_vs_ratio'],r['first_pass_max_head_change'],l2(last-z),
                       r['ratio'] if label!='joined' else 0)>=1e-9:fails.append(ref)
                cases[ref]=r
                print(ref,*(f'{k}={r[k]:.6g}' for k in ['direct','ratio','anchor','anchor_vs_ratio','first_pass_max_head_change']),
                      'with IDs',r['with_ids'])
        files=[Path(__file__),PLAN,FORECAST,PATCHED,old.TARGET,HERE/'three_only.py',HERE/'plus_ids.py',META]
        return dict(hash={p.name:sha(p) for p in files},weights=m['weight'],config=m['config'],
                    tensor_bytes=[int(f['tensor_bytes']),int(g['tensor_bytes']),nbytes],
                    weight_hash_bytes=(root/'model.safetensors').stat().st_size,cases=cases,failed=fails)

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']): raise SystemExit('make | check')
    out=audit()
    raw=json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if sys.argv[1]=='make':
        with RESULT.open('x',encoding='utf8',newline='\n') as f:f.write(raw)
    assert RESULT.read_bytes()==raw.encode() and not out['failed']
    print('OK',out['tensor_bytes'],out['weight_hash_bytes'],'hash B',psutil.Process().memory_info().peak_wset//2**20,'MiB')
