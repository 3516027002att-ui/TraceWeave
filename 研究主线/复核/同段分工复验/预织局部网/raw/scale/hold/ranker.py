"""Blind early decimal and full value tiebreakers. No labelled inputs. Learn from raw repetition only."""
from pathlib import Path
import sys,re,json,hashlib,collections,math,time,gzip
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn,psutil
EPS=1e-8
PAT=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
def offline(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(offline)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,r):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(r,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))
def words(s):return re.findall(r'\w+',s)
def name_words(ws):
    return set(w.lower()for w in ws if any(k.isalpha()for k in w)and(len(w)>=4 or (len(w)>=2 and w.isupper())))
def grams(s):
    q=' '.join(words(s.lower()));return set(q[k:k+3]for k in range(len(q)-2))
def overlap(x,y):
    shared=len(x&y)
    return [shared,shared/max(1,len(x|y)),shared/math.sqrt(max(1,len(x)*len(y)))]
def name(s):
    w=words(s)
    return {t.lower()for t in w if any(k.isalpha()for k in t)}
def tokens(s):
    return set(words(s.lower()))
def brief(s):return re.sub(r'[^\w]+','',s.lower())[-12:]
def ident(s):
    x=words(s)
    return {t.lower()for t in x if len(t)>=2 and t.isupper()}|{''.join(w[0].lower()for w in x[k:k+r])for r in (2,3,4) for k in range(len(x)-r+1) if len(x[k:k+r])==r}
def line(s,p):
    a=s.rfind('\n',0,p)+1
    row=s[a:p];prev=s[:max(a-1,0)].rsplit('\n',1)[-1]
    return (row,prev,row.split('\t')[0],int('\t'in row or '\t'in prev),row.count('\t'),prev.count('\t'))
def before(s,p):return words(s[:p])[-12:]
def after(s,p,stop):return words(s[p:stop])[:12]
def seqmatch(a,b):
    n=0
    for x,y in zip(reversed(a[-8:]),reversed(b[-8:])):
        if x!=y:break
        n+=1
    return n
def pick(ids,scores):
    mx=max(scores)
    v=[j for j,y in zip(ids,scores)if mx-y<=EPS]
    return v[0]if len(v)==1 else None
def rank(z):
    return [1+sum(s>=a-EPS for s in z)-1 for a in z]
def unique(k,x):
    return [v for v in x if abs(v[k]-max(t[k]for t in x))<=EPS]
def dat(x):
    h=x.name
    s=(x/'input.txt').read_bytes().decode()
    assert sha(x/'input.txt')==h
    o=read(x/'output.json');u=read(x/'read.json')
    assert sha(x/'read.npz')==u['sha']
    with np.load(x/'read.npz',allow_pickle=False)as f:
        T,z,vc,W,a,e=[f[k]for k in ('T','z','vocab','word','a12','aend')]
    V=u['spans'];J=[j for j,v in enumerate(V)if v[2]=='num']
    idx={int(t):i for i,t in enumerate(T)};voc={int(t):i for i,t in enumerate(vc)}
    off=o['offsets'];ids=o['ids']
    dots={};vals={};prefixes={}
    for j in J:
        l,r,_,c,d,_=V[j]
        q=s.index('.',l,r)+1
        vals[j]=s[l:r];prefixes[j]=s[l:q]
        t=next((t for t in range(c,d+1) if off[t][0]==q and off[t][1]<=r and re.fullmatch('[0-9]+',s[slice(*off[t])])),None)
        if t:dots[j]=t
    assert [list(v.span())for v in PAT.finditer(s)]==[V[j][:2]for j in J]
    return s,o,V,J,idx,voc,W,a,e,z,dots,vals,prefixes
def examples(x,training):
    s,o,V,J,idx,voc,W,A,E,Z,dots,values,pre=dat(x)
    off=o['offsets'];ids=o['ids']
    seen=[]
    for j in J:
        l,r,_,c,d,_=V[j];t=dots.get(j)
        earlier=[i for i in seen if V[i][4]<c];seen.append(j)
        if not earlier:continue
        history=[values[i]for i in earlier]
        row,prev,label,tab,col,pc=line(s,l)
        near=before(s,l);nearset=set(z.lower()for z in near);named=name_words(near)
        tl=name(label);rr=name(row);g0=grams(row[-128:]);ctx=s[max(0,l-192):l];ac=ident(ctx)
        rc0=len(PAT.findall(row));bb=brief(ctx)
        for mode in (['pre']if training else ['pre','end']):
            if mode=='pre'and t is None:continue
            f=idx[t-1 if mode=='pre'else d]
            if mode=='pre':
                pool=[i for i in earlier if i in dots and pre[j]==pre[i]]
                if not pool:continue
                z={i:float(Z[f,voc[ids[dots[i]]]])for i in pool}
                maximum=max(z.values())
                top=[i for i in pool if (ids[dots[i]]==ids[t]if training else maximum-z[i]<=EPS)]
                nids=len({ids[dots[i]]for i in pool})
            else:
                pool=top=[i for i in earlier if values[j]==values[i]]
                nids=int(bool(top))
            if not top:continue
            if training:
                correct=[i for i in top if values[i]==values[j]]
                if len(correct)!=1 or len(top)<2:continue
                answer=correct[0]
            else:answer=None
            aa=A[f,top];ee=E[f,top];ww=W[j,top]
            main={k:pick(top,y)for k,y in [('a12',aa),('endatt',ee),('word',ww)]}
            main.update(near=top[-1],early=top[0])
            base=dict(j=j,mode=mode,t=t if mode=='pre'else d,top=top,nids=nids,n=len(pool),picks=main,prior=earlier[-1])
            if len(top)==1:
                main.update({k:top[0]for k in ['strong','match','cross','row','tree','tree12','treeend']})
                yield base,None,None
                continue
            scores={'strong':[],'match':[],'row':[],'cross':[]}
            feats=[];decoy=[];copied=[];tabs=[];ns=len(top)
            ar=rank(aa);er=rank(ee)
            for k,i in enumerate(top):
                a,b,_,c0,d0,_=V[i]
                h=earlier.index(i);token=s[a:b]
                left=s[max(0,a-192):a]
                local=before(s,a)+after(s,b,l)
                sl,spl,head,st,sc,spc=line(s,a)
                suffix=s[b:l].split('\n',1)[0][:115]
                h0=name(head);length=len(near)
                sub=set(q.lower()for q in local);long=name_words(local)
                st0=name(sl);window=name(left[-110:]+' '+suffix[:70]);g=grams(sl[-128:])
                seq=seqmatch(history[:h],history)
                sh1=overlap(named,long);sh2=overlap(nearset,sub);sh3=overlap(tl,window)
                sh4=overlap(rr,window);sh5=overlap(h0,name(ctx));sh6=overlap(g0,g);sh7=overlap(ac,ident(left))
                scores['strong'].append((sh1[0],sh2[0],float(ww[k]),i))
                scores['match'].append((seq,sh1[0],float(ww[k]),i))
                scores['cross'].append((int(st!=tab),seq,sh1[0],float(ww[k]),i))
                scores['row'].append((int(st!=tab),sh3[0]+sh5[0],sh4[0],seq,float(ww[k]),i))
                copied.append(seq);tabs.append(int(st!=tab))
                dist=l-b;wordlen=len(token);nlen=len(history)
                eqback=len(set(history[max(0,h-5):h])&set(history[max(h+1,nlen-5):]))
                usedafter=history[h+1:].count(token)
                cmp0=brief(left)
                ctxlast=next((n for n in range(min(len(bb),len(cmp0)),0,-1)if bb[-n:]==cmp0[-n:]),0)
                v=[dist,math.log1p(dist),c-d0,s[a:l].count('\n'),j-i,h,nlen-h,h/max(1,nlen),k,ns-k,k/ns,ns,
                   int(i==top[0]),int(i==top[-1]),len(sl),len(row),len(head),len(label),sc,col,spc,pc,int(sc==col),int(sc==0),int(col==0),
                   st,tab,int(st!=tab),int('\t'in suffix),int('\t'in sl),int('\t'in row),sl.count(' '),row.count(' '),
                   len(st0),len(rr),len(window),len(name(ctx)),len(named),len(long),wordlen,len(token.split('.')[1]),float(ww[k]),
                   seq,eqback,history[:h].count(token),usedafter,history.count(token),history[h+1:].count(history[-1]),
                   int('('in left[-3:]),int('('in ctx[-3:]),int('='in left[-4:]),int('='in ctx[-4:]),ctxlast,
                   len(PAT.findall(sl)),rc0,len(PAT.findall(spl)),len(PAT.findall(prev)),len(PAT.findall(suffix)),
                   *sh1,*sh2,*sh3,*sh4,*sh5,*sh6,*sh7,*overlap(tl,h0),*overlap(rr,st0),*overlap(grams(ctx),grams(left)),
                   *overlap(tokens(ctx),tokens(left)),*overlap(name(ctx),name(left)),*overlap(grams(label),grams(head)),
                   int('CI' in left[-26:]),int('CI'in ctx[-26:]),int(r'%' in suffix[:3]),int('p' in left[-7:].lower()),int('p'in ctx[-7:].lower())]
                feats.append(v+[float(aa[k]),ar[k],float(aa[k]/max(aa.max(),1e-30)),float(ee[k]),er[k],float(ee[k]/max(ee.max(),1e-30))])
            for rule,scores0 in scores.items():main[rule]=top[max(range(ns),key=scores0.__getitem__)]
            base.update(copied=copied,cross=tabs)
            yield base,feats,([int(i==answer)for i in top]if training else None)
def fit():
    x=[];y=[];w=[];dig={}
    for p in sorted(Path('train').iterdir()):
        a=[]
        for row,F,labs in examples(p,True):
            x.extend(F);y.extend(labs);a.append([row['j'],row['top'],labs]);n=len(labs)
            w.extend([.5 if u else .5/(n-1)for u in labs])
        dig[p.name]=[len(a),hashlib.sha256(json.dumps(a).encode()).hexdigest()]
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=int);w=np.asarray(w)*len(w)/sum(w)
    assert len(x)>100 and np.isfinite(x).all()
    models={}
    for label,subset in [('tree',x[:,:-6]),('tree12',x[:,:-3]),('treeend',np.c_[x[:,:-6],x[:,-3:]])]:
        clf=HistGradientBoostingClassifier(max_iter=96,max_leaf_nodes=9,learning_rate=.075,min_samples_leaf=32,l2_regularization=1,random_state=241224,early_stopping=False)
        clf.fit(subset,y,sample_weight=w)
        models[label]=clf
    rec=dict(version=sklearn.__version__,windows=dig,groups=int(y.sum()),rows=len(x),text_dim=x.shape[1]-6,
             inputs=[hashlib.sha256(a.tobytes()).hexdigest()for a in (x,y,w)])
    print('training',len(dig),x.shape,int(y.sum()),flush=True)
    return models,rec
def predict(models,root):
    out=[];features=[];changes=[]
    for row,F,_ in examples(root,False):
        out.append(row)
        if F is not None:changes.append((row,len(features),len(features)+len(F)));features.extend(F)
    if changes:
        x=np.array(features,dtype='f8')
        for key,subset in [('tree',x[:,:-6]),('tree12',x[:,:-3]),('treeend',np.c_[x[:,:-6],x[:,-3:]])]:
            p=models[key].predict_proba(subset)[:,1]
            assert np.isfinite(p).all()
            for row,l,r in changes:
                row['picks'][key]=pick(row['top'],p[l:r])
    return out
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    models,rec=fit()
    put(Path('out/train.json'),rec)
    for p in sorted(Path('test').iterdir()):
        assert p.name not in rec['windows']and psutil.virtual_memory().available>1850*2**20
        v=predict(models,p)
        put(Path('out')/(p.name+'.json'),v)
        print(p.name[:10],len(v),flush=True)
