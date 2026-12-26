"""Independent re-indexing, retrieval and optimal assignment checks."""
from check_text import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import index,validate_scores,check_val
from check_words import summarize,run

def get_values(k,layer):
    a=index(k,layer)[:,9:]
    # 2 source lengths, 19 changes, wording, question, answer, hidden coordinates.
    return a.reshape(2,19,2,9,4,*a.shape[2:]).swapaxes(1,2)
def recompute(k):
    lps=get_values(k,'lp')[:,:,:,:,1:]
    z=lps[:,:,1:].reshape(2,2,9,2,9,3).transpose(0,1,4,2,3,5)
    diff=z[...,1,:]-z[...,0,:]
    D=diff[...,2]-diff[...,0]
    results={'lo':z[...,0,0]-z[...,0,1], 'hi':z[...,1,2]-z[...,1,1],
             'D':D,'Dc':D-D.mean(2,keepdims=True)}
    for layer in ((0,1,16,32) if k=='smol' else (0,1,12,24)):
        h=get_values(k,layer)[:,:,:,:,0,:]
        u=(h[:,:,2::2]-h[:,:,1::2]).swapaxes(2,3)
        for tag,x in [('',u),('c',u-u.mean(2,keepdims=True))]:
            results['h'+str(layer)+tag]=np.einsum('...i,...i->...',x,x)
        del x,h,u
    return lps,results
def compare(r,t):
    a,b=map(lambda z:set(z['wins']),[r,t])
    return {'both':sorted(a&b),'first':sorted(a-b),'second':sorted(b-a)}
def check_questions():
    validate_scores()
    words=read(ROOT/'文字核对.json')
    raw=read(ROOT/'算分/result.json')
    labels=np.ones((19,9),int)
    labels[1::2]-=np.eye(9,dtype=int)
    labels[2::2]+=np.eye(9,dtype=int)
    out={}
    for k in MODELS:
        out[k]={}
        lp,H=recompute(k)
        mid='h16' if k=='smol' else 'h12'
        for j,w in product(range(2),repeat=2):
            ref=raw[k][str(j)][str(w)]
            code=str(2*j+w)
            a=lp[j,w]
            check_val(a,ref['lp'])
            selected=np.eye(3,dtype=bool)[labels]
            gap=a[selected].reshape(19,9)-np.where(selected,-np.inf,a).max(2)
            ok=gap>1e-8
            assert ok.astype(int).tolist()==ref['ok']
            m={}
            for key,z in H.items():
                value=z[j,w]
                check_val(value,ref['matrices'][key])
                m[key]=summarize(value,ref['metrics'][key])
                if key in ('h0','h0c'):
                    assert not value.any() and m[key]['ranks']==[9]*9
            np.testing.assert_allclose(m['Dc']['margin'],m['D']['margin'],atol=1.e-10)
            chosen=labels!=1
            both=sorted(set(m['lo']['wins'])&set(m['hi']['wins']))
            d=H['D'][j,w]
            obj=dict(metrics=m,top=dict(base=int(ok[0].sum()),changed=int(ok[chosen].sum()),
                    unrelated=int(ok[1:][~chosen[1:]].sum()),passed=np.where(ok.all(0))[0].tolist(),
                    answers=np.argmax(a,axis=-1).tolist(),errors=np.argwhere(~ok).tolist(),min_gap=float(gap.min())),
                    sign=np.where(d.diagonal()>1e-8)[0].tolist(),both=both,
                    cross={tag:{r:compare(m[tag],t) for r,t in [('D',m['D']),('Dc',m['Dc']),('text',words[code]['wb'])]}
                           for tag in (mid,mid+'c')})
            out[k][code]=obj
            print(k,j,w, 'correct',obj['top']['base'],obj['top']['changed'],obj['top']['unrelated'],
                  'sign',len(obj['sign']),'both',len(both),[(s,len(m[s]['wins']),m[s]['pair']) for s in ['D','Dc',mid,mid+'c']])
    return out
if __name__=='__main__':run(check_questions)
