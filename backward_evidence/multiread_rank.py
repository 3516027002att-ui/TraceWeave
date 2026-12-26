"""Only source strings, question strings and unlabelled answer strings enter inference."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import math,re
PAT=re.compile(r'<b>Sent (\d+): </b>(.*?)<br>',re.S)
WORD=re.compile(r"[^\W_]+(?:'[^\W_]+)?")
STOP=frozenset("a an the is are was were be being been this that those these there they them he she it their his her its himself herself has have had do does did to of or in at as from by for with on and but if would could can shall should will may when where which who what how why whom whose whether i me we us our you your then so into than also like about".split())
def words(s):
    return [w for w in WORD.findall(s.casefold()) if w not in STOP]
def split(text):
    rows=[]
    prev=0
    for i,m in enumerate(PAT.finditer(text),1):
        assert not text[prev:m.start()].strip() and int(m[1])==i
        rows.append((m.start(2),m.end(2),m[2]))
        prev=m.end()
    assert not text[prev:].strip() and rows
    return rows
def raw_query(q):
    return str(q['idx']),q['question'],tuple(a['text'] for a in q['answers'])
def dot(w,v):
    return sum(i*j for i,j in zip(w,v,strict=True))
def overlap(a,b):
    return len(a&b)/max(1,len(a))
class Index:
    """BM25 with paragraph-local statistics. Index contains no question tokens."""
    def __init__(self,rows,method='ridge'):
        self.rows=rows
        self.n=len(rows)
        self.lex=[words(s) for _,_,s in rows]
        if method!='bm25':self.vocab=[set(ws) for ws in self.lex]
        if method=='jaccard':return
        if method=='ridge':self.bigrams=[set(zip(ws,ws[1:])) for ws in self.lex]
        postings=defaultdict(list)
        avg=max(1,sum(map(len,self.lex))/self.n)
        for j,ws in enumerate(self.lex):
            adj=1.2*(.25+.75*len(ws)/avg)
            for term,n in Counter(ws).items():
                postings[term].append((j,2.2*n/(n+adj)))
        self.post={t:[(j,w*math.log((self.n+1)/(len(z)+.5))) for j,w in z] for t,z in postings.items()}
    def scores(self,terms):
        score=[0.]*self.n
        for t in dict.fromkeys(terms):
            for i,w in self.post.get(t,()):score[i]+=w
        return score
    def features(self,q,opts):
        query=words(q)
        answers=[words(z) for z in opts]
        allans=[t for z in answers for t in z]
        qset=set(query)
        aset=set(allans)-qset
        both=qset|aset
        seq=set(zip(query,query[1:]))
        for z in answers:seq.update(zip(z,z[1:]))
        optsets=[set(z)-qset for z in answers]
        qa=self.scores(query+allans)
        qs=self.scores(query)
        ans=self.scores(allans)
        norm=max(max(qa),1e-7)
        qnorm=max(max(qs),1e-7)
        anorm=max(max(ans),1e-7)
        for j,v in enumerate(self.vocab):
            x=overlap(qset,v)
            y=overlap(aset,v)
            local=qa[j]/norm
            left=qa[j-1]/norm if j else 0.
            right=qa[j+1]/norm if j+1<self.n else 0.
            hit=[overlap(a,v) for a in optsets]
            yield (1.,local,qs[j]/qnorm,ans[j]/anorm,x,y,x*y,
                   overlap(v,both),overlap(seq,self.bigrams[j]),max(hit,default=0.),
                   sum(z>0 for z in hit)/max(1,len(hit)),left,right,
                   float(j==0),float(j==self.n-1),j/self.n,
                   min(40,len(v))/40.,float(local==1.),float(qs[j]==qnorm),
                   float(local==0.),float(bool(hit) and max(hit)==1.))
    def rank(self,q,options,method,model):
        if method=='bm25':
            score=self.scores(words(q+' '+' '.join(options)))
        elif method=='jaccard':
            z=set(words(q+' '+' '.join(options)))
            score=[len(z&v)/max(1,len(z|v)) for v in self.vocab]
        elif method=='ridge':
            score=[dot(model['rank'],z) for z in self.features(q,options)]
        else:raise ValueError(method)
        return sorted(range(self.n),key=lambda j:-score[j])

def answer_rows(texts,q,options):
    """Separate small answer head. Concatenated visible evidence only, no hidden labels."""
    qset=set(words(q))
    vocab=[set(words(s)) for s in texts]
    merged=set().union(*vocab)
    lowered=' '.join(texts).casefold()
    token_sets=[set(words(z)) for z in options]
    for opt,v in zip(options,token_sets):
        fresh=v-qset
        simultaneous=max((overlap(fresh,s)*overlap(qset,s) for s in vocab),default=0.)
        total=max((overlap(v,s) for s in vocab),default=0.)
        neg=bool(v&{'not','no','never','none',"didn't","wasn't","isn't","don't"})
        yield (1.,overlap(fresh,merged),overlap(v,merged),total,simultaneous,
               float(bool(opt.strip()) and opt.casefold() in lowered),min(16,len(v))/16.,
               float(not fresh),float(neg),float(opt.strip().casefold()=='yes'),float(opt.strip().casefold()=='no'),
               sum(bool(fresh&s) for s in vocab)/max(1,len(vocab)),overlap(v,qset),overlap(qset,merged))
def answer(texts,q,options,model):
    return [dot(model['answer'],row)>=.5 for row in answer_rows(texts,q,options)]
def train(docs):
    import numpy as np
    class Regression:
        def __init__(self,k):
            self.gram=np.eye(k)*10.
            self.gram[0,0]=0.
            self.rhs=np.zeros(k)
            self.x=[]
            self.y=[]
        def add(self,row,y):
            self.x.append(row)
            self.y.append(y)
            if len(self.x)==128:self.flush()
        def flush(self):
            if self.x:
                a=np.asarray(self.x,dtype=np.float64)
                self.gram+=a.T@a
                self.rhs+=a.T@np.asarray(self.y,dtype=np.float64)
                self.x.clear()
                self.y.clear()
        def solve(self):
            self.flush()
            return np.linalg.solve(self.gram,self.rhs).tolist()
    xr=Regression(21)
    xa=Regression(14)
    folds=Counter()
    count=0
    for d in docs:
        count+=1
        p=d['paragraph']
        rows=split(p['text'])
        idx=Index(rows)
        texts=[s for _,_,s in rows]
        for z in p['questions']:
            key,q,options=raw_query(z)
            gold=set(z['sentences_used'])
            assert gold and min(gold)>=0 and max(gold)<len(rows)
            for j,vec in enumerate(idx.features(q,options)):
                xr.add(vec,int(j in gold))
            for v,description in zip(answer_rows(texts,q,options),z['answers'],strict=True):
                xa.add(v,int(description['isAnswer']))
            folds.update(questions=1,options=len(options),sentences=len(rows))
    return dict(rank=xr.solve(),answer=xa.solve(),counts=folds,train_docs=count,numpy=np.__version__)
