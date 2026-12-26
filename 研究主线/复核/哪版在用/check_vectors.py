"""Recreate the prefix index and validate causal readouts, without loading model weights."""
from check_inputs import (ROOT, OLDER, SRC, MODELS, Tokenizer, cli, base, fresh,
                          folder, read, sha, verify, np, encode)
from collections import defaultdict, Counter
from itertools import product
import hashlib
import sys

RAW = ROOT / '执行'
HALVES = {'前两款': MODELS[:2], '后两款': MODELS[2:]}
BIT = (0, 1)


def half(k):
    return next(s for s,pair in HALVES.items() if k in pair)


def check_prefixes(k, batch, old):
    model = folder(k)
    tk = Tokenizer.from_file(str(model/'tokenizer.json'))
    layers = [0,1,16,32] if k=='smol' else [0,1,12,24]
    expected = dict(key=k,script=sha(ROOT/'runner.py'),input=sha(SRC),
                    core=sha(ROOT.parent/'four_readers.py'),weight=base.HASH[k],
                    revision=base.FOLDERS[k],tokenizer=sha(model/'tokenizer.json'),
                    config=sha(model/'config.json'),layers=layers)
    stats=Counter()
    costs=[]
    lookup={}
    flags=[]
    assert len(list((RAW/k).glob('*.npz')))==len(list((RAW/k).glob('*.json')))==38
    for g,rows in batch.items():
        src=RAW/k/g
        info=read(src.with_suffix('.json'))
        assert all(info[p]==q for p,q in expected.items())
        assert info['g']==g and info['arrays']==sha(src.with_suffix('.npz'))
        assert info['min_free']>=1750 and info['peak']<=800
        assert len(rows)==len(info['refs'])==160
        obs,ids,lp=info['obs'],info['ids'],info['lp']
        n=len(obs)
        assert n==len(ids)==len(lp) and np.isfinite(lp).all() and max(lp)<1e-6
        hashes={}
        seen={}
        cur=0
        lengths={}
        sig=Counter()
        for row,ref in zip(rows,info['refs'],strict=True):
            seq,l,w=encode(tk,row)
            a,b=cur,cur+w-l
            assert ref==[l,w,a,b]
            digest=hashlib.sha256()
            for pos,tok in enumerate(seq):
                digest.update(tok.to_bytes(4,'little'))
                z=hashes.setdefault(digest.digest(),len(hashes))
                if pos>=l:
                    ix=cur+pos-l
                    assert ids[ix]==tok and obs[ix]==z
                    assert seen.setdefault(z,lp[ix])==lp[ix]
            sig[digest.digest()]+=1
            o,i,j,t,s,u=map(int,row[2])
            if s<4:
                key=o,i,j,t,s//2,u
                if key in lengths:
                    stats['same_location_checks']+=1
                    if lengths[key]!=(l,w):
                        flags.append([g,row[2],list(lengths[key]),[l,w]])
                else:
                    lengths[key]=(l,w)
            stats['paths']+=1
            stats['naive_tokens']+=w
            cur=b
        assert cur==n
        assert Counter(sig.values())=={1:120,5:8}
        assert info['count']==len(hashes)==old[int(g)]['nodes']
        assert old[int(g)]['batch']==g and old[int(g)]['unique']==len(sig)
        stats['nodes']+=len(hashes)
        stats['unique']+=len(sig)
        stats['prefix_repeat_checks']+=sum(c-1 for c in sig.values())
        bynode={}
        with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
            assert list(z.files)==list(map(str,layers))
            for h in z.files:
                arr=z[h]
                assert arr.dtype==np.float32 and arr.shape==(n,960 if k=='smol' else 1024)
                assert np.isfinite(arr).all()
                for p,v in enumerate(obs):
                    if h=='0':
                        assert np.array_equal(arr[p],lookup.setdefault(ids[p],arr[p].copy()))
                    if (h,v) not in bynode:
                        bynode[h,v]=p
                    else:
                        assert np.array_equal(arr[p],arr[bynode[h,v]])
                        stats['layer_token_repeat_checks']+=1
        costs.append([g,info['seconds'],info['min_free'],info['peak'],info['weight_bytes']])
    assert stats['paths']==6080 and stats['prefix_repeat_checks']==38*8*4
    assert stats['naive_tokens']==sum(t['naive'] for t in old)
    print(k,dict(stats),'unequal positions',len(flags))
    return dict(stats=dict(stats),unequal=flags,peak=max(e[3] for e in costs),
                minfree=min(e[2] for e in costs),costs=costs)


def main(which=None):
    for z in ['执行前','判读前','判读实现封存','两种说法前']:
        verify(ROOT/(z+'.json'))
    check=read(ROOT/'输入核对.json')
    done={}
    data=fresh()
    for group,pair in HALVES.items():
        if which is not None and which!=group:
            continue
        verify(ROOT/(group+'前.json'))
        verify(ROOT/(group+'封存.json'))
        for k in pair:
            done[k]=check_prefixes(k,data,check[k])
    if which is None:
        verify(ROOT/'执行封存.json')
        [sched]=RAW.glob('batch-*.json')
        s=read(sched)
        assert not s['stopped'] and not s['waiting'] and s['concurrency']==2
        assert sorted(t[0] for t in s['events'] if t[1]=='finish' and t[2]==0)==sorted(MODELS)
        done['batch']=s
    return done


if __name__=='__main__':
    cli(main)
