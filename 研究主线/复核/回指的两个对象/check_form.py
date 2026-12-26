"""Local answers, joint reading and the two-factor interaction. No inference is run."""
from check_text import *
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import check_val,validate_scores
EPS=1e-8

def paired(S,Y):
    y=np.asarray(Y,dtype=bool)
    diag=(2*y.astype(int)-1)*S
    crossed=0;good=0;ties=0;sep=[]
    for axis in [2,1]:
        edges=[(i,i^axis) for i in range(4) if (i&axis)==0 and y[i]!=y[i^axis]]
        gaps=[float(S[i]-S[j] if y[i] else S[j]-S[i]) for i,j in edges]
        good+=sum(u>EPS for u in gaps)
        crossed+=len(edges)
        ties+=sum(abs(u)<=EPS for u in gaps)
        sep.append(gaps)
    gap=float(S[y].min()-S[~y].max())
    return dict(correct=int((diag>EPS).sum()),unresolved=int((abs(S)<=EPS).sum()),
                switch=[good,crossed,ties],by_axis=sep,threshold=bool(gap>EPS),gap=gap)

def clarity(Z):
    # The comparison concerns energy shares, not a length scale shared by different readouts.
    Z=np.asarray(Z)
    assert np.isfinite(Z).all() and (Z>=0).all()
    v=Z.sum(-1)
    h=Z/np.where(v==0,1,v)[...,None]
    ord=np.sort(h,axis=-1)
    win=h.argmax(-1)
    gap=ord[...,-1]-ord[...,-2]
    return dict(share=h.tolist(),gap=gap.tolist(),exact=np.where(gap>0,win,-1).tolist(),
                by_share=np.where(gap>EPS,win,-1).tolist())

def alternates(data,summary):
    out={}
    for key,rows in data.items():
        g=int(key)//4
        words=summary[key]['words']
        text=rows[0][4].split('\n\nRead the excerpt')[0]
        options=['more','less'] if g==2 else ['true','false']
        terms=re.findall(r'\b(?:'+'|'.join(options)+r')\b',text)
        last=terms[-1]
        assert last==summary[key]['last']
        # Look up the specified noun, then the nearest occurrence of either full word.
        if g==2:
            anchors=['probable','difficult']
        else:
            anchors=['the second division','two possibilities']
        points=[m for m in re.finditer(r'\b(?:'+'|'.join(options)+r')\b',text)]
        closest=[]
        for label in anchors:
            left=text.index(label)
            right=left+len(label)
            rank=[max(left-m.end(),m.start()-right,0) for m in points]
            xs={m.group() for r,m in zip(rank,points) if r==min(rank)}
            closest.append(next(iter(xs)) if len(xs)==1 else None)
        def comp(z):
            joint=None if None in z else ('yes' if z[0]==z[1] else 'no')
            return z+[joint]
        # Fixed ordinal positions, specified once per source order, taken from the original.
        # This oracle has source-template information. It is a deliberate attack.
        orig=data['%03d'%(4*g)][0][4].split('\n\nRead the excerpt')[0]
        targets=['make it less probable','it will be more difficult'] if g==2 else [
            'let us assume them to be true','that the received opinion may be false']
        original=[m for m in re.finditer(r'\b(?:'+'|'.join(options)+r')\b',orig)]
        assert len(original)==len(terms)
        slots=[]
        for label in targets:
            [ix]=[i for i,m in enumerate(original) if orig.index(label)<=m.start()<orig.index(label)+len(label)]
            slots.append(ix)
        vals=dict(nearest=comp(closest),last=comp([last,last]),fixed=comp([terms[i] for i in slots]),given=literal(text,g))
        assert vals['given']==vals['fixed']==words
        out[key]=dict(ordinals=slots,pred=vals,correct={t:[a==b for a,b in zip(v,words)] for t,v in vals.items()})
    return out

def inspect_form():
    validate_scores()
    data,labels=validate()
    verify(ROOT/'算分首次封存.json')
    verify(ROOT/'算分重试前.json')
    raw=read(ROOT/'算分重试/result.json')
    assert set(raw)==set(MODELS)
    result={'controls':alternates(data,labels)}
    C=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],dtype=float)/4
    Y=np.array([x['labels'] for x in labels.values()]).reshape(3,4,3).transpose(0,2,1)
    y=Y.astype(bool)
    for k in MODELS:
        ref=raw[k]
        assert np.array_equal(ref['Y'],Y)
        ss=[];vv=[]
        for name in data:
            p=ROOT/'执行'/k/name
            a=read(p.with_suffix('.json'))
            slices=[slice(l,h) for _,_,l,h in a['refs']]
            scores=[sum(a['lp'][t]) for t in slices]
            ss.append(np.array(scores).reshape(2,3,3))
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
                vv.append(z['16' if k=='smol' else '12'][[t.stop-1 for t in slices]].astype(float).reshape(2,3,3,-1))
        s=np.array(ss).reshape(3,4,2,3,3).transpose(0,2,3,1,4)
        S=s[...,1]-s[...,2]
        check_val(S,ref['S'])
        H=np.array(vv).reshape(3,4,2,3,3,-1).transpose(0,2,3,4,1,5)
        # Use the three orthogonal contrasts, and independently the pairwise dispersion identity.
        E=np.concatenate([((C@H)**2).sum(-1),((S@C.T)**2)[...,None,:]],axis=-2)
        V=sum(np.concatenate([((H[...,i,:]-H[...,h,:])**2).sum(-1),
                ((S[...,i]-S[...,h])**2)[...,None]],axis=-1)
                for i in range(4) for h in range(i))/16.
        check_val(E,ref['E']);check_val(V,ref['V']);check_val(E.sum(-1),V)
        res={}
        for g,w in product(range(3),range(2)):
            A=S[g,w];usable=abs(A)>EPS;ok=usable&((A>0)==y[g])
            assert np.array_equal(ok.sum(1),ref['hit'][g][w])
            group=int(ok.all(0).sum());assert group==ref['joint'][g][w]
            compose=usable[:2].all(0)&(((A[0]>0)==(A[1]>0))==y[g,2])
            assert compose.sum()==ref['compose'][g][w]
            # If both local answers are inverted they still imply the correct equality answer.
            twowrong=(~ok[:2]).all(0)&usable[:2].all(0)
            assert np.array_equal(compose,ok[:2].all(0)|twowrong)
            edges=[paired(A[q],y[g,q]) for q in range(3)]
            l=clarity(E[g,w]);main=np.array(l['by_share'])[:,0]
            res[str(g)+str(w)]=dict(pairs=edges,correct=ok.astype(int).tolist(),
                joint=group,composed=int(compose.sum()),both_local=int(ok[:2].all(0).sum()),
                double_error=int(twowrong.sum()),energy=l)
            print(k,g,w,[p['correct'] for p in edges],[p['switch'][0] for p in edges],
                  [int(p['threshold']) for p in edges],group,int(compose.sum()),main.tolist())
        result[k]=res
    return result

if __name__=='__main__':cli(inspect_form)
