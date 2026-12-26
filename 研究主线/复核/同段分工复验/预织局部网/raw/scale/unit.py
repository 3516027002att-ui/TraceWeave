"""Numerical plumbing only. No experimental observations or scoring keys."""
import sys
sys.argv=['blind','x','x']
from blind import *
def test_attention():
    rng=np.random.default_rng(815)
    for h,g,bloom in ((8,2,False),(16,16,True),(15,5,False)):
        n,d=19,7;q=rng.normal(size=(n,h,d));k=rng.normal(size=(n,g,d))
        T=np.asarray([0,1,8,10,17,18]);ranges=[(0,2),(1,3),(12,15),(15,18),(16,19)]
        M=np.array(ranges).reshape(-1,1)
        b=np.zeros((len(T),len(ranges)))
        for j,t in enumerate(T):
            for x in range(h):
                z=np.array([np.dot(q[t,x],k[i,x//(h//g)])/math.sqrt(d)+(i*2**(-(x+1)/2) if bloom else 0.)for i in range(t+1)])
                a=np.exp(z-z.max());a/=a.sum()
                for w,(l,r)in enumerate(ranges):b[j,w]+=a[l:r].sum()/h
        for dt,lim in (('f4',1e-6),('f8',1e-14)):
            pred=attention(np.pad(q,((0,1),(0,0),(0,0))),np.pad(k,((0,1),(0,0),(0,0))),bloom,T,M,dt)
            assert abs(pred-b).max()<lim
    v='X 0.12 A 0.15 0.123 −0.15 Fig. 2.\nTable 4.'
    l=spans(v,[(i,i+1)for i in range(len(v))])
    assert [x[-1]for x in l]==['0.12','0.15','0.123','-0.15','2','4']
    t=text_baselines(v,l)
    assert math.isclose(t[1,0],2/math.sqrt(2*4))and np.allclose(t,text_baselines(v+' A 0.12',l))
    print('OK synthetic attention, causal context and spans')
if __name__=='__main__':test_attention()
