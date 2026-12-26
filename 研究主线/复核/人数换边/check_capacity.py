"""Rebuild responses from the stored activations; audit order restrictions independently."""
from check_text import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import index,validate_scores,check_val
from itertools import combinations

VERTS=range(8)
E=[(i,j) for i,j in combinations(VERTS,2) if (i^j) in (1,2,4)]
u,v=np.array(E).T
Y=(np.arange(256)[:,None]>>np.arange(8))&1
# Oriented cuts. A positive entry from i to j requires s_i > s_j.
L=Y[:,u]-Y[:,v]
J=np.array([[b,c,c-b] for b in range(1,255) for c in range(1,255) if b&c==b and c!=b])
assert len(J)==3**8-3*2**8+3
ALL=np.arange(36)
GROUPS={'all':ALL,'train':ALL[ALL%18<12],'w0':ALL[:18],'w1':ALL[18:]}
for h in range(3):GROUPS['s'+str(h)]=ALL[(ALL%18)//6==h]
def collected(k,layer):
    data=index(k,layer)
    d=data.shape[2:]
    # [b,r,c,m,w,t,fragment,(d)] to [w,b,t,c,m,r,fragment,(d)].
    return data.reshape(18,2,2,2,2,3,3,*d).transpose(4,0,5,2,3,1,6,*range(7,7+len(d))).reshape(36,3,8,3,*d)
def cuts(rows):
    pos=(rows>0).sum(0);neg=(rows<0).sum(0)
    return (len(rows)-pos)@(L==1).T+(len(rows)-neg)@(L==-1).T
def component(D):
    res=[]
    for S in D.transpose(1,0,2):
        g=np.eye(8,dtype=bool)
        g[u,v]=(S<=0).any(0)
        g[v,u]=(S>=0).any(0)
        for i in VERTS:g|=g[:,i,None]&g[None,i,:]
        res.append((g&g.T).astype(int)@(2**np.arange(8)))
    return np.asarray(res,dtype=int).tolist()
def matches(target,score,ref):
    y=Y[target]
    signs=2*y-1
    diff=score[:,:,u]-score[:,:,v]
    outcomes={}
    for name,ix in GROUPS.items():
        d=diff[ix];z=score[ix];r=ref['groups'][name]
        cost=cuts(d)
        assert cost.tolist()==r['errors']
        allowed=[np.where(row==0)[0].tolist() for row in cost]
        best=[(np.where(row[1:-1]==row[1:-1].min())[0]+1).tolist() for row in cost]
        assert allowed==r['allowed'] and best==r['best']
        tests=[]
        for t,key in enumerate(target):
            changed=L[key]!=0
            margins=d[:,t,changed]*L[key,changed]
            correct=z[:,t,:]*signs[t]
            gap=z[:,t,y[t]==1].min(1)-z[:,t,y[t]==0].max(1)
            assert ((margins<=0).sum()==cost[t,key])
            mismatch=np.argwhere(margins<=0)
            def dist(a):return int(bin(a^int(key)).count('1'))
            by_axis=[]
            for bit in (4,2,1):
                mask=((u^v)==bit)&changed
                m=d[:,t,mask]*L[key,mask]
                by_axis.append([int((m>0).sum()),m.size])
            tests.append(dict(truth=int(key),allowed=allowed[t],best=best[t],best_cost=int(cost[t, best[t][0]]),
                nearest=min(map(dist,best[t])),allowed_distance=list(map(dist,allowed[t])),
                wrong=int(cost[t,key]),as_good=int((cost[t,1:-1]<=cost[t,key]).sum()),total=margins.size,
                direction=int((margins>0).sum()),by_axis=by_axis,tied=int((margins==0).sum()),
                good_groups=int((margins>0).all(1).sum()),ok=int((correct>0).sum()),eight=int((correct>0).all(1).sum()),
                separate=int((gap>0).sum()),margin=float(margins.min()),first_bad=None if not len(mismatch) else
                [int(ix[mismatch[0,0]]),*E[np.where(changed)[0][mismatch[0,1]]],float(margins[tuple(mismatch[0])])]))
        a=outcomes[name]=dict(tests=tests,scc=component(d))
        if name not in ('all','train','s2'):continue
        values=sum(cost[t,J[:,t]] for t in range(3))
        opt=J[values==values.min()].tolist()
        joint=dict(minimum=int(values.min()),count=len(opt),first=opt[0],optimal=opt)
        assert joint==ref['joint'][name]
        # Without requiring the three groups to exist. Includes constant assignments.
        unconstrained=[[b,c,c-b] for b in allowed[0] for c in allowed[1] if b&c==b and c-b in allowed[2]]
        a.update(joint=joint,truthcost=int(sum(cost[t,key] for t,key in enumerate(target))),
            zero_weak=unconstrained,weak_meaningful=[q for q in unconstrained if any(t not in [0,255] for t in q)])
    return outcomes
def length_summary(target,h):
    out=[]
    for t,key in enumerate(target):
        changed=L[key]!=0
        # Compare to the strongest unchanged edge of that same variable.
        item={}
        for bit in (4,2,1):
            axis=(u^v)==bit
            if not (changed&axis).any() or not (~changed&axis).any():continue
            margin=h[:,t,changed&axis].min(1)-h[:,t,~changed&axis].max(1)
            item[str(bit)]={'wins':int((margin>0).sum()),'robust':int((margin>1e-8).sum()),
                        'near':int((abs(margin)<=1e-8).sum()),'gap':margin.tolist()}
        gap=h[:,t,changed].min(1)-h[:,t,~changed].max(1)
        rule=(u^v)==1
        a=h[:,t].max(1)
        ties=h[:,t]+1.e-8>=a[:,None]
        item['overall']=dict(min_gap=float(gap.min()),strict=int((gap>0).sum()),
                robust=int((gap>1.e-8).sum()),near=int((abs(gap)<=1e-8).sum()),
                highest_each_axis=[int((ties[:,(u^v)==bit]).any(1).sum()) for bit in (4,2,1)],
                top_only_changed=int((~ties[:,~changed].any(1)).sum()),
                top_only_rule=int((~ties[:,~rule].any(1)).sum()),
                first=[np.where(a)[0].tolist() for a in ties])
        out.append(item)
    return out
def check_all():
    validate_scores()
    _,g=validate()
    y=np.array([g['profiles'][format(i,'03b')] for i in VERTS],dtype=int).T
    target=y@(2**np.arange(8))
    assert list(target)==[3,171,168]
    for w,(low,counts) in enumerate([((10,18),(14,8)),((52,84),(73,41)),((10,18),(18,10))]):
        for c,m,r in product(range(2),repeat=3):
            needed=counts[m]>low[c]
            assert y[:,4*c+2*m+r].tolist()==[needed,needed or r,r and not needed]
    out={'edges':[list(a) for a in E],'same_change':[[i for i in range(256) if np.array_equal(abs(L[i]),abs(L[key]))] for key in target]}
    raw=read(ROOT/'算分/result.json')
    for k in MODELS:
        ref=raw[k]
        assert ref['edges']==out['edges']
        z=collected(k,'lp')
        score=z[:,:,:,1]-z[:,:,:,2]
        check_val(score,ref['scores'])
        measures={'p':abs(score[:,:,u]-score[:,:,v])}
        for layer in (0,1,16,32) if k=='smol' else (0,1,12,24):
            a=collected(k,layer)[:,:,:,0,:]
            x=a[:,:,u,:]-a[:,:,v,:]
            measures[str(layer)]=np.sqrt(np.einsum('ijkl,ijkl->ijk',x,x))
            if not layer:assert not measures['0'].any()
            del a,x
        for name,dist in measures.items():check_val(dist,ref['distance'][name])
        answers=matches(target,score,ref)
        out[k]={'groups':answers,'distance':{key:length_summary(target,h) for key,h in measures.items()}}
        t=answers['all']['tests'][0]
        print(k,t['direction'],t['total'],t['eight'],t['separate'],t['allowed'],t['best'],t['best_cost'],answers['all']['joint']['minimum'])
    return out
if __name__=='__main__':cli(check_all)
