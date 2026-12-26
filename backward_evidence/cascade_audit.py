"""Independently count per-position work and check the frozen primary policy.
Run python -B -u resource_run.py resource_cascade_audit.json cascade_audit.py
Reuses only the readout fits and stored hidden states, never a backbone.
"""
import os
for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[x]='1'
from collections import defaultdict
from functools import lru_cache
import json
import numpy as np
from tokenizers import Tokenizer
import cascade_replay as cr
from scope import encode,OUT
from scope_readout import Data

@lru_cache(None)
def count(tokens,depth):
    # Loop over actual token positions. Full attention includes all earlier visible keys.
    mac=0
    for pos in range(1,tokens+1):
        for layer in range(1,depth+1):
            mac+=3*3584*1024
            if layer%4:
                mac+=1024*(16*128*(3+1+1)+16+16)
                mac+=3*16*128*4
                mac+=3*16*128*128
            else:
                mac+=1024*(8*256*(2+1)+2*256*2)
                mac+=2*pos*8*256
    # Two anchors per segment; one norm and one dot product per anchor.
    return mac

def audit(ds,scores,report,name):
    out=report['splits'][name]
    primary=out['routes'][report['primary']]
    ix=ds.ix[name]
    groups=defaultdict(list)
    tok=Tokenizer.from_file(str(cr.DEFAULT/'tokenizer.json'))
    enc=encode(tok,'dec',[ds.rows[i] for i in ix])
    ids={}
    for i,(tokens,marks) in zip(ix,enc):
        n=marks[1]+1
        ids[i]=(n,len(tokens))
        groups[(i//16,tuple(tokens[:n]))].append(i)
    assert set(map(len,groups.values()))=={4}
    def valid(pair):
        return bool((pair[0]>1e-9)!=(pair[1]>1e-9))
    def single(i,anchor):
        v=scores[4][anchor,:2]
        r=scores[4][i,2:]
        tail=not valid(r)
        root=tail or not valid(v)
        if root:v=scores[16][anchor,:2]
        if tail:r=scores[16][i,2:]
        accept=bool(valid(v) and valid(r) and min(map(abs,(*v,*r)))>=.025)
        item=ds.rows[i]
        chosen=1 if r[1]-r[0]>1.e-9 else 0
        key=item.keys[chosen+2]
        answer=int(v[item.keys[:2].index(key)]>1e-9)
        chain=bool(key==item.source and answer==item.y)
        graph=bool((v>1e-9).tolist()==ds.vote[i].tolist() and (r>1e-9).tolist()==ds.ruling[i].tolist())
        return root,tail,accept,chosen,answer,chain,graph
    decisions={i:single(i,i) for i in ix}
    choices=[]
    for idx in range(4):
        changed=[(decisions[i],single(i,g[idx])) for g in groups.values() for i in g]
        choices.append(dict(changed=int(sum(a!=b for a,b in changed)),
                             changed_accept=int(sum(a[2]!=b[2] for a,b in changed)),
                             changed_chain=int(sum(a[-2]!=b[-2] for a,b in changed))))
    anchor_rows=[single(i,g[0]) for g in groups.values() for i in g]
    assert sum(v[-2] for v in anchor_rows)==primary['stats']['hits']['chain']
    assert sum(v[-1] for v in anchor_rows)==primary['stats']['hits']['graph']
    assert sum(v[2] for v in anchor_rows)==primary['selective']['accepted']
    assert sum(v[2] and v[-2] for v in anchor_rows)==primary['selective']['hits']['chain']
    for l in (4,8,12,16,24):
        fixed=out['fixed'][str(l)]['mac']
        independent=sum(count(ids[i][1],l)+8192 for i in ix)
        shared=independent-sum(3*(count(ids[g[0]][0],l)+4096) for g in groups.values())
        assert independent==fixed['independent'] and shared==fixed['share4']
    records={}
    for k in (1,2,4):
        mac=redo=ref=0
        for family in groups.values():
            for j in range(0,4,k):
                g=family[j:j+k]
                root=ids[g[0]][0]
                records0=[single(i,g[0]) for i in g]
                expand=any(z[0] for z in records0)
                mac+=count(root,16 if expand else 4)+4096*(1+int(expand))
                redo+=count(root,4)+4096+int(expand)*(count(root,16)+4096)
                ref+=count(root,16)+4096
                for i,z in zip(g,records0):
                    n,m=ids[i]
                    assert n==root
                    low=count(m,4)-count(n,4)+4096
                    high=count(m,16)-count(n,16)+4096
                    mac+=high+4096 if z[1] else low
                    redo+=low+int(z[1])*high
                    ref+=high
        if k in (1,4):
            label='independent' if k==1 else 'share4'
            assert mac==primary['mac'][label] and redo==primary['mac_recompute'][label]
            assert ref==out['fixed']['16']['mac'][label]
        records[k]={'mac':mac,'mac_recompute':redo,'ref16':ref,'saved':1-mac/ref,
                    'saved_recompute':1-redo/ref}
    return dict(family_size_counts=records,anchor_representative_sensitivity=choices,
                row4_to_relation4_saving=1-primary['mac']['share4']/out['routes']['row4']['mac']['share4'],
                fixed8_to_relation4_saving=1-primary['mac']['share4']/out['fixed']['8']['mac']['share4'],
                fixed12_to_relation4_saving=1-primary['mac']['share4']/out['fixed']['12']['mac']['share4'])

def run():
    f=json.loads(cr.FROZEN.read_text(encoding='utf8'))
    d=json.loads(cr.REPORT.read_text(encoding='utf8'))
    assert d['frozen_sha256']==cr.sha(cr.FROZEN) and cr.files()==f['hashes']
    p=f['routes'][f['primary']]
    assert f['primary']=='relation4' and p['reject']==.025
    assert p['gate']['vote_threshold']==p['gate']['ruling_threshold']==0.
    ds=Data()
    scores=cr.get_scores(ds,False)
    ans={'frozen_sha256':cr.sha(cr.FROZEN),'report_sha256':cr.sha(cr.REPORT),
         'note':'K=2 pairs adjacent completions within each exact-token family. K=1/4 bills checked against original. Checks every representative for numerical sensitivity. Same semantics, no retuning.',
         'splits':{}}
    for name in ('dev','names','paraphrase','scope'):
        res=audit(ds,scores,d,name)
        print(name,res,flush=True)
        ans['splits'][name]=res
    cr.write(OUT/'cascade_audit.json',ans)

if __name__=='__main__':
    with cr.threadpool_limits(limits=1):run()
