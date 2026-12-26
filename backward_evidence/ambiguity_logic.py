"""Certified early exits for a fixed raw-text parser, without gold labels.
Absence of proof means Unknown here. All clauses are positive Horn.
A witness is the minimum tree length then lexical preorder of raw spans.
"""
from collections import defaultdict,Counter
from functools import lru_cache
from natrewrite_logic import NAMES, ATTRS, statement, split, query
import ast
SCALE=10**7

def shape(x):
    return '@' if x in NAMES else '#' if x in ATTRS else x

def score_tables(weights):
    w={f:round(v*SCALE) for f,v in weights.items()}
    assert all(abs(v-w[k]/SCALE)<1e-12 for k,v in weights.items())
    # Every prefix contribution is a sum along a trie path. The path
    # can leave the trie at any point, in which case remaining terms vanish.
    lex={ast.literal_eval(k[len(a):]):v for k,v in w.items()
          for a in ('starts','pair','triple') if k.startswith(a+'(')}
    paths={x[:j] for x in lex for j in range(len(x)+1)}
    assert all(len(x)<=3 for x in lex)
    bounds=defaultdict(list)
    for path in sorted(paths):
        y=sum(lex.get(path[:i],0) for i in range(1,len(path)+1))
        for i in range(len(path)+1):bounds[path[:i]].append(y)
    bounds={p:(min(v),max(v)) for p,v in bounds.items()}
    side=[{k[len(a):]:v for k,v in w.items() if k.startswith(a)} for a in ('contains_','left_')]
    table={}
    for hasx in (False,True):
      for hasy in (False,True):
       for a in range(5):
        for b in range(5):
          h=hasx,hasy
          table[h,a,b]=sum(w.get(f,0) for f in ['bias','shape'+str(h),'counts'+str((a,b)),
                   'right'+str(b),'counts_names'+str((h,a,b)),'right_unnamed'+str(not hasy),
                   'has_left_name'+str(hasx)])
    mask={k:(w.get(k+'False',0),w.get(k+'True',0)) for k in ('same','different','common_attr')}
    return table,mask,side,lex,bounds

def sign_interval(base,lo,hi):
    if base+lo>0:return True
    if base+hi<=0:return False
    return None

class Pending:
    """Right function words are observed cheaply. Hidden prefix lexical
    features and left function words are computed only on a reveal."""
    def __init__(self,ps,tables,mode='coarse'):
        self.ps=ps
        tab,aux,self.side,self.lex,self.bounds=tables
        self.mode=mode
        self.hidden={}
        self.init={}
        left=self.side[1]
        lneg=sum(x for x in left.values() if x<0)
        lpos=sum(x for x in left.values() if x>0)
        a,b=self.bounds[()]
        for i in range(len(ps)-1):
            x,y=ps[i],ps[i+1]
            xn,yn=set(x.names),set(y.names)
            h=bool(xn),bool(yn)
            score=tab[h,min(len(x.properties),4),min(len(y.properties),4)]
            score+=aux['same'][bool(xn&yn)]+aux['different'][bool(xn and yn and xn!=yn)]
            score+=aux['common_attr'][bool(set(x.properties).intersection(y.properties))]
            score+=sum(w for k,w in self.side[0].items() if k in y.words)
            if mode=='eager':
                self.hidden[i]=score
                continue
            if mode=='tight':
                score+=sum(w for k,w in left.items() if k in x.words)
                lo,hi=self.bounds.get((shape(y.words[0]),),(0,0)) if y.words else (0,0)
            else:
                lo,hi=a+lneg,b+lpos
            decision=sign_interval(score,lo,hi)
            if decision is None:self.hidden[i]=score
            else:self.init[i]=decision
    def reveal(self,i):
        x,y=self.ps[i:i+2]
        path=tuple(map(shape,y.words[:3]))
        v=self.hidden[i]+sum(self.lex.get(path[:j],0) for j in range(1,len(path)+1))
        if self.mode!='tight':v+=sum(w for k,w in self.side[1].items() if k in x.words)
        return v>0
    def resolve(self):
        return self.init|{i:self.reveal(i) for i in self.hidden}

def lattice(parts,decisions):
    """Exact membership conditions for each potentially active segment.
    Each clause retains all missing JOIN/SPLIT literals of its span.
    A segment [i,j) consists of joins and is flanked by splits.
    """
    n=len(parts)
    possible=[]
    for a in range(n):
        if a and decisions.get(a-1):continue
        fixed=((a-1,False),) if a and (a-1) not in decisions else ()
        for j in range(a+1,n+1):
            right=decisions.get(j-1,False) if j==n else decisions.get(j-1)
            if right is not True:
                more=((j-1,False),) if right is None else ()
                k,m,z=statement(range(a,j),parts)
                if k!='skip':possible.append(((a,j),k,m,z,fixed+more))
            if right is False:break
            if right is None:fixed+=((j-1,True),)
    return possible

def forest(clauses,targets):
    """Best proof tree per target by (node count, ordered source intervals).
    A strictly smaller child keeps its parent strictly smaller. No cap.
    """
    entities={x for x,y in targets}
    memo={k:{} for k in entities}
    rules=[]
    for span,k,key,attrs,_ in clauses:
        if k=='fact' and key in entities:
            for a in attrs:
                memo[key].setdefault(a,(1,(span,)))
                if span<memo[key][a][1][0]:memo[key][a]=(1,(span,))
        if k=='rule':rules.append((key,tuple(sorted(attrs)),span))
    for row in memo.values():
        while True:
            changed=False
            for head,body,s in rules:
                old=row.get(head)
                if old and old[0]<=len(body):continue
                if not all(k in row for k in body):continue
                size=1+sum(row[k][0] for k in body)
                if old and old[0]<size:continue
                path=(size,(s,)+tuple(p for k in body for p in row[k][1]))
                if not old or path<old:
                    row[head]=path
                    changed=True
            if not changed:break
    return tuple(memo[x].get(y) for x,y in targets)

def signatures(witness,level):
    return tuple(bool(s) for s in witness) if level=='answer' else witness

def settle(parts,known,targets,level):
    clauses=lattice(parts,known)
    deps={span:cond for span,k,m,z,cond in clauses}
    upper=forest(clauses,targets)
    if level=='answer' and any(upper) and any(deps.values()):
        lower=forest([e for e in clauses if not e[-1]],targets)
    else:lower=upper
    plans={}
    for j,path in enumerate(upper):
        if not path:continue
        if level=='answer' and lower[j]:continue
        depset=frozenset(i for s in path[1] for i,b in deps[s])
        if depset:plans[j]=depset
    return signatures(upper,level),plans,len(clauses)

def adapt(pending,targets,level,mode='adaptive',op=None):
    if not pending.hidden or mode=='exact':
        if op is not None:op.update(refined=len(pending.hidden),rounds=1)
        return signatures(forest(lattice(pending.ps,pending.resolve()),targets),level)
    d=dict(pending.init)
    while True:
        preds,plan,n=settle(pending.ps,d,targets,level)
        if op is not None:op.update(rounds=1,upper_units=n)
        if not plan:return preds
        counts=Counter(i for needs in plan.values() for i in needs)
        if mode=='batch':chosen=sorted(counts)
        elif mode=='adaptive':chosen=[min(counts,key=lambda k:(-counts[k],k))]
        else:raise ValueError(mode)
        for i in chosen:d[i]=pending.reveal(i)
        if op is not None:op.update(refined=len(chosen))

def fresh(text,qs,tables,level,version,op=None):
    ps=split(text)
    items=[query(q) for q in qs]
    targets=tuple(z[:2] for z in items)
    tight=version.startswith('tight')
    variant=version.removeprefix('tight_')
    p=Pending(ps,tables,'tight' if tight else 'eager' if variant=='eager' else 'coarse')
    if op is not None:op.update(boundaries=len(ps)-1,hidden=len(p.hidden))
    return adapt(p,targets,level,'exact' if variant=='eager' else variant,op)
