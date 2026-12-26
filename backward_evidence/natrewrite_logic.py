"""Low-cost segmentation and evidence selection on OWA/NatLang raw text.
No row fields other than theory and query text enter these functions.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from proofext_logic import parse_sentence

WORD = re.compile(r'[A-Za-z]+')
BREAK = re.compile(r'(?<=[.!?])\s+')
ATTRS = frozenset('blue kind big rough green young nice cold red round'.split())
NAMES = frozenset('eric gary charlie harry bob fred dave alan'.split())
CUE = re.compile(r"\b(?:never|none|nobody|no|not|isn't|doesn't|don't|cannot|can't)\b", re.I)
STRONG_CUE = re.compile(r"\b(?:never|isn't|doesn't|not(?! only\b))\s+(?:very\s+|really\s+|also\s+)?(?:"
                        + '|'.join(sorted(ATTRS))+r')\b',re.I)


@dataclass(frozen=True,slots=True)
class Part:
    text: str
    span: tuple
    words: tuple
    names: tuple
    properties: tuple


def words(text):
    return tuple(WORD.findall(text.lower()))


def split(text):
    parts = []
    start = 0
    def add(a,b):
        if b<=a:
            return
        piece=text[a:b]
        sequence=words(piece)
        parts.append(Part(piece,(a,b),sequence,tuple(w for w in sequence if w in NAMES),
                          tuple(w for w in sequence if w in ATTRS)))
    for sep in BREAK.finditer(text):
        add(start,sep.start())
        start=sep.end()
    add(start,len(text))
    return parts


def features(left,right):
    """Only syntax, local function words and shape. No raw property/name identity."""
    def shape(w):
        if w in NAMES:
            return '@'
        if w in ATTRS:
            return '#'
        return w
    x,y = left,right
    a,b = len(x.properties),len(y.properties)
    h = (bool(x.names),bool(y.names))
    head = tuple(map(shape,y.words[:4]))
    links = ('he','him','his','they','she','it','also','who','someone','if','but','and')
    return ['bias','shape'+str(h),'same'+str(bool(set(x.names)&set(y.names))),
            'different'+str(bool(x.names and y.names and set(x.names)!=set(y.names))),
            'counts'+str((min(a,4),min(b,4))), 'right'+str(min(4,b)),
            'counts_names'+str((h,min(a,4),min(b,4))), 'common_attr'+str(bool(set(x.properties)&set(y.properties))),
            'starts'+str(head[:1]),'pair'+str(head[:2]),'triple'+str(head[:3]),
            'right_unnamed'+str(not y.names),'has_left_name'+str(bool(x.names)),
            *['contains_'+w for w in links if w in y.words],
            *['left_'+w for w in links if w in x.words]]


def merge(parts,model):
    out=[]
    for i,p in enumerate(parts):
        if i and sum(model.get(f,0.) for f in features(parts[i-1],p))>0:
            out[-1].append(i)
        else:
            out.append([i])
    return tuple(tuple(x) for x in out)


def statement(group,parts,reverse=False):
    names={n for i in group for n in parts[i].names}
    props=tuple(dict.fromkeys(w for i in group for w in parts[i].properties))
    if len(names)==1 and props:
        return ('fact',next(iter(names)),frozenset(props))
    if not names and len(props)>=2:
        if reverse:
            props=props[::-1]
        return ('rule',props[-1],frozenset(props[:-1]))
    return ('skip','',frozenset())


def query(text):
    try:
        body,(s,p,o,sign)=parse_sentence(text)
        if body or p!='is' or s.lower() not in NAMES or o not in ATTRS:
            return None
        return s.lower(),o,sign
    except Exception:
        return None


def outcome(item, proof):
    if not item or not proof:
        return 'Unknown'
    return item[2]=='+'


class Graph:
    """Per-theory symbolic index. Each entity's forward agenda is independent."""
    def __init__(self,parts,model,reverse=False,raw=False):
        self.parts=parts
        self.groups=tuple((i,) for i in range(len(parts))) if raw else merge(parts,model)
        self.units=[statement(g,parts,reverse) for g in self.groups]
        self.facts=defaultdict(list)
        self.heads=defaultdict(list)
        self.guard=defaultdict(list)
        self.rules=[]
        self.cache={}
        self.targets={}
        self.op=Counter()
        for j,(kind,key,properties) in enumerate(self.units):
            if kind=='fact':
                self.facts[key].append(j)
            if kind=='rule':
                self.rules.append(j)
                self.heads[key].append(j)
                for condition in sorted(properties):
                    self.guard[condition].append(j)
        self.op['indexed_units']=len(self.units)
        self.op['guard_postings']=sum(map(len,self.guard.values()))

    def close(self,person,mode='indexed'):
        if mode!='independent' and person in self.cache:
            return self.cache[person]
        self.op['entity_closures']+=1
        proof={}
        for j in self.facts.get(person,()):
            _,_,props=self.units[j]
            for word in sorted(props):
                new=(0,self.groups[j])
                if word not in proof or (len(new[1]),new[1])<(len(proof[word][1]),proof[word][1]):
                    proof[word]=new
        frontier=set(proof)
        while frontier:
            if mode=='scan':
                pending=self.rules
            else:
                candidates=set()
                for word in frontier:
                    candidates.update(self.guard.get(word,()))
                pending=sorted(candidates)
            next_frontier=set()
            changed={}
            self.op['rules_checked']+=len(pending)
            for j in pending:
                _,head,conditions=self.units[j]
                if head in proof or not conditions.issubset(proof):
                    continue
                support=set(self.groups[j])
                depth=0
                for w in conditions:
                    support.update(proof[w][1])
                    depth=max(depth,proof[w][0]+1)
                new=(depth,tuple(sorted(support)))
                if head not in changed or (depth,len(new[1]),new[1])<(changed[head][0],len(changed[head][1]),changed[head][1]):
                    changed[head]=new
                next_frontier.add(head)
            proof.update(changed)
            frontier=next_frontier
        if mode!='independent':
            self.cache[person]=proof
        self.op['derived']+=len(proof)
        return proof

    def prove(self,item,mode='indexed'):
        if not item:
            return None
        s,w,_=item
        if mode=='direct':
            return next(((0,self.groups[i]) for i in self.facts.get(s,()) if w in self.units[i][2]),None)
        if mode=='routed':
            if (s,w) in self.targets:
                return self.targets[s,w]
            # Safe cheap exits for positive unary rules. If no producer exists,
            # no proof can appear. A depth-zero fact beats every rule.
            if s in self.cache:
                ans=self.cache[s].get(w)
            else:
                direct=[self.groups[i] for i in self.facts.get(s,()) if w in self.units[i][2]]
                if direct:
                    ans=0,min(direct,key=lambda z:(len(z),z))
                    self.op['direct_exits']+=1
                elif not self.heads.get(w) or not self.facts.get(s):
                    ans=None
                    self.op['absent_exits']+=1
                else:
                    ans=self.close(s).get(w)
            self.targets[s,w]=ans
            return ans
        return self.close(s,mode).get(w)


def bm25(parts,item):
    terms=item[:2] if item else ()
    n=len(parts)
    avg=sum(len(p.words) for p in parts)/max(n,1) or 1
    df={t:sum(t in p.words for p in parts) for t in terms}
    def score(i):
        p=parts[i]
        value=0.
        for term in terms:
            f=p.words.count(term)
            idf=math.log1p((n-df[term]+.5)/(df[term]+.5))
            value+=idf*f*2.2/(f+1.2*(.25+.75*len(p.words)/avg))
        return -value,i
    return tuple(sorted(range(n),key=score))


def order(graph,item,mode,fallback):
    """All rankers output raw punctuation segments; decode a top-k subset later."""
    if mode=='bm25' or not item:
        return fallback
    person,target,_=item
    groups,units=graph.groups,graph.units
    if mode in ('directed','unmerged','reverse'):
        match=graph.prove(item,'routed')
        if match:
            selected=match[1]
            return selected+tuple(i for i in fallback if i not in selected)
        mode='onehop'
    facts=graph.facts.get(person,())
    known=set()
    for i in facts:
        known.update(units[i][2])
    relevant=set(known)
    selected=[]
    if facts:
        for j in facts:
            selected.extend(groups[j])
    if mode=='onehop':
        heads=graph.heads.get(target,())
        ranked=sorted(heads,key=lambda j:(len(units[j][2]-known),len(units[j][2]),j))
        for j in ranked:
            selected.extend(groups[j])
    elif mode=='undirected':
        pool={j:units[j][2]|{units[j][1]} for j in graph.rules}
        relevant.add(target)
        while pool and len(selected)<8:
            j=min(pool,key=lambda z:(-int(target in pool[z] and not any(target in units[h][2]|{units[h][1]} for h in graph.rules if h not in pool)),
                                      -len(pool[z]&relevant),len(pool[z]-relevant),z))
            selected.extend(groups[j])
            relevant.update(pool.pop(j))
    return tuple(dict.fromkeys((*selected,*fallback)))


def legacy(parts,item):
    """Strict old controlled-parser negative control on each raw sentence."""
    statements={}
    for i,p in enumerate(parts):
        try:
            body,head=parse_sentence(p.text)
        except Exception:
            continue
        if any(z[1]!='is' or z[2] not in ATTRS or z[0].lower() not in NAMES|{'someone','something'}
               for z in (*body,head)):
            continue
        statements[i]=(body,head)
    known={}
    if not item:
        return len(statements),None
    s,target,sign=item
    for i,(body,head) in statements.items():
        if not body and head[0].lower()==s and head[-1]=='+':
            known[head[2]]=(0,(i,))
    while True:
        updated=False
        for i,(body,head) in statements.items():
            if not body or head[2] in known or head[-1]!='+':
                continue
            if head[0].lower() not in ('someone','something',s):
                continue
            if all(z[0].lower() in ('someone','something',s) and z[-1]=='+' and z[2] in known for z in body):
                known[head[2]]=(1+max(known[z[2]][0] for z in body),tuple(sorted({i}|{k for z in body for k in known[z[2]][1]})))
                updated=True
        if not updated:
            return len(statements),known.get(target)

