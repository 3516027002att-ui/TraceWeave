"""Post-hoc paired vs single-example readout. No new forward."""
import sys,os
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[s]='1'
import numpy as np
from local_job import d,sha,N,V,keys,pins
def normalized(h,slot):
    v=h[slot[:3]].astype(np.float64)
    return ((v/np.linalg.norm(v,axis=1,keepdims=True))/np.sqrt(3)).flatten()
def solve(k,row):
    old=np.array(d.read(N/'local_checked.json')['scores'][k]['gaps'])
    eps=4e-6
    results={}
    with np.load(V/(k+'.states.npz'),allow_pickle=False)as f:
        for level,s in enumerate(['h0','h12']):
            h=f[s]
            z=old[level,:,:,0]
            # z already includes the sign of the gold assignment.
            contrast=z[:2]+z[2:]
            bias=(z[:2]-z[2:])/2
            paired=(contrast>2*eps).sum(axis=0)
            T=np.stack([normalized(h,q)for q in row['b']])
            U=(T[::2]+T[1::2])/2
            D=T[::2]-T[1::2]
            X=np.stack([[normalized(h,idx)for idx in passage]for passage in row['a']])
            assert X.shape==(4,2,T.shape[1])
            # No gold used to select a role or name in the individual readout.
            individual=[]
            for seq in X:
                margin=float((seq[0]-seq[1])@(U[0]-U[1]))
                role_order=[0,1]if margin>=0 else[1,0]
                vals=[]
                for direction in [D,np.tile(D.mean(0),(2,1))]:
                    delta=float(np.sum((seq[role_order][0]*direction[0])-seq[role_order][1]*direction[1]))
                    assignment=int(delta<0) if min(abs(delta),abs(margin))>eps else None
                    vals.append([delta,assignment])
                individual.append([margin,vals])
            # Independently audit x/y ordering, used only for paired diagnosis.
            assert row['n']==[[x^y,1^(x^y)]for x in (0,1)for y in (0,1)]
            tests=[]
            for y in (0,1):
                for pos in (0,1):
                    role=pos^y
                    change=(X[y,pos]-X[y+2,pos])*(1-2*role)
                    a,b=map(float,D[[role,1-role]]@change)
                    tests.append(dict(y=y,pos=pos,role=role,aligned=a,wrong=b))
            diagnostic=[sum(t['aligned']>eps for t in tests),sum(t['wrong']>eps for t in tests),
                        sum(t['aligned']>t['wrong']+2*eps for t in tests)]
            roles=sum((1-2*(i%2))*v[0]>eps for i,v in enumerate(individual))
            single=[sum(v[1][j][1]==i//2 for i,v in enumerate(individual))for j in (0,1)]
            print(k,s,'pair per method',paired.tolist(),'diag',diagnostic,'first',[['%.3g'%t[w]for w in ['aligned','wrong']]for t in tests if not t['pos']],'roles',roles,'single',single)
            results[s]=dict(paired=paired.tolist(),contrast=contrast.tolist(),bias=bias.tolist(),tests=tests,
                diagnostic=diagnostic,roles=roles,single=single,individual=individual)
    return results
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    assert d.read(N/'local.lock.json')['pins']==pins()
    plan=sha(N/'swap.md')
    assert plan=='d4054313d242733a7c555b9dfe01228a967a36a0d16716ec6729b07c74a28704'
    out=dict(plan=plan,script=sha(N/'swap.py'),original=sha(N/'local_checked.json'),
             results={k:solve(k,row)for k,row in zip(keys,d.read(N/'local_in.json'),strict=True)})
    p=N/'swap.json'
    if sys.argv[1:] == ['write']:d.write(p,out)
    assert d.read(p)==out
