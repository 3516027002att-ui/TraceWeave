"""One-coordinate sign changes and simultaneous four-valued Horn propagation."""
from collections import deque, defaultdict
from dataclasses import dataclass
from itertools import combinations
from proofext_logic import domain_of, instances, dual, parse_theory, parse_sentence, close_full, compile_full, reconstruct
import re

NOT=524
STATE=('U','T','F','C')  # low bit = goal, high bit = opposite

@dataclass(frozen=True,slots=True)
class Change:
    source:str
    slot:int
    role:str
    at:int
    pos:int
    delete:bool

    def export(self):
        return [self.source,self.slot,self.role,self.at,self.pos,'-' if self.delete else '+']

def prepare(doc):
    clauses, spans=parse_theory(doc['theory'])
    q={k:parse_sentence(v['question'])[1] for k,v in doc['questions'].items()}
    return clauses,spans,q

def candidates(text,clauses,spans,enc):
    """No alternative text is tokenized here. Audit performs full re-encoding."""
    start={lo:i for i,(lo,hi) in enumerate(enc.offsets)}
    ids=enc.ids
    changes=[]
    excluded=defaultdict(int)
    for k,(body,h) in clauses.items():
        lo,hi=spans[k]
        s=text[lo:hi-1]
        if s.startswith('If '):
            parts=re.split(' and | then ',s[3:])
            assert len(parts)==len(body)+1
            offset=lo+3
        elif body:
            excluded['generic_attributes']+=len(body)
            parts=[None]*len(body)+[s]
            offset=lo
        else:
            parts=[s]
            offset=lo
        for i,(part,a) in enumerate(zip(parts,body+(h,))):
            if part is None:
                continue
            p=text.index(part,offset)
            offset=p+len(part)
            delete=a[-1]=='-'
            if delete:
                at=text.index(' not ',max(0,p-1),offset)
                assert text[at:at+4]==' not'
            elif a[1]=='is':
                at=offset-len(a[2])-1
                assert text[at:offset]==' '+a[2]
            else:
                excluded['affirmative_lexical_verbs']+=1
                continue
            pos=start[at]
            if delete: assert ids[pos]==NOT
            role='fact' if not body else 'premise' if i<len(body) else 'head'
            changes.append(Change(k,i,role,at,pos,delete))
    assert all(a.at<b.at and a.pos<b.pos for a,b in zip(changes,changes[1:]))
    return changes,excluded

def edit(text,ids,changes,world):
    expected=ids.copy()
    for i in reversed(world):
        c=changes[i]
        size=int(c.delete)
        text=text[:c.at]+('' if size else ' not')+text[c.at+4*size:]
        expected[c.pos:c.pos+size]=[] if size else [NOT]
    return text,expected

def revised(clauses,changes,world):
    out=clauses.copy()
    for i in world:
        c=changes[i]
        body,h=out[c.source]
        if c.slot==len(body): h=dual(h)
        else: body=body[:c.slot]+(dual(body[c.slot]),)+body[c.slot+1:]
        out[c.source]=(body,h)
    return out

def worlds(n,pairs=True):
    yield ()
    for i in range(n): yield (i,)
    if pairs: yield from combinations(range(n),2)

def layout(n,pairs=True):
    """Flip bitsets in lexicographic order without a loop over pairs."""
    size=1+n+(n*(n-1)//2 if pairs else 0)
    flips=[]
    col=0
    first=n+1
    for i in range(n):
        length=n-1-i if pairs else 0
        row=((1<<length)-1)<<first
        flips.append((1<<(i+1))|col|row)
        if length: col=(col<<1)|(1<<first)
        first+=length
    assert first==size
    flips.append(0)   # index -1 is never edited
    return size,(1<<size)-1,flips

class Program:
    """Ground once. Each atom and its opposite occupy adjacent slots."""
    def __init__(self,clauses,changes,questions):
        names={}
        def index(a):
            v=names.get(a)
            if v is None:
                v=len(names)
                names[a]=v
                names[dual(a)]=v+1
            return v
        slots={(c.source,c.slot):i for i,c in enumerate(changes)}
        by_source=defaultdict(list)
        for i,c in enumerate(changes): by_source[c.source].append(i)
        domain=domain_of(clauses)
        facts=[]
        rules=[]
        uses=defaultdict(list)
        for k,(body,h) in clauses.items():
            group=tuple(by_source[k])
            slot=slots.get((k,len(body)),-1)
            if not body:
                facts.append((index(h),slot,group))
                continue
            for e in instances(k,body,h,domain):
                parts=tuple((index(a),slots.get((k,j),-1)) for j,a in enumerate(e.body))
                for a,o in parts:
                    uses[a].append((len(rules),o,0))
                    if o!=-1: uses[a^1].append((len(rules),o,1))
                rules.append((parts,index(e.head),slot,group))
        self.goals=[index(q) for q in questions.values()]
        self.names=names
        self.n=len(changes)
        self.facts=facts
        self.rules=rules
        self.need=[len(r[0]) for r in rules]
        self.uses=[uses[a] for a in range(len(names))]
        self.callers=[list(dict.fromkeys(x[0] for x in row)) for row in self.uses]

def scalar(p,world):
    """Indexed single-world agenda. Full compilation is shared even across questions."""
    changed=bytearray(p.n+1)
    for i in world:changed[i]=1
    need=p.need.copy()
    known=bytearray(len(p.names))
    agenda=[]
    for a,o,_ in p.facts:
        dest=a^changed[o]
        if not known[dest]:
            known[dest]=1
            agenda.append(dest)
    for a in agenda:
        for j,o,s in p.uses[a]:
            if changed[o]==s:
                need[j]-=1
                if not need[j]:
                    _,b,slot,_=p.rules[j]
                    dest=b^changed[slot]
                    if not known[dest]:
                        known[dest]=1
                        agenda.append(dest)
    return known

def conventional(p,ws,goals,independent=False):
    """Return row-major byte arrays. Matched outputs including unchanged answers."""
    rows=[bytearray() for a in goals]
    if independent:
        for row,a in zip(rows,goals):
            for w in ws:
                x=scalar(p,w)
                row.append(x[a]|(x[a^1]<<1))
    else:
        for w in ws:
            x=scalar(p,w)
            for row,a in zip(rows,goals): row.append(x[a]|(x[a^1]<<1))
    return rows

def solve(p,pairs=True,drop=False):
    """Event queue. Unsigned deletion control switches off a whole changed source."""
    size,allbits,flips=layout(p.n,pairs)
    marks=[0]*len(p.names)
    queue=deque()
    queued=bytearray(len(p.rules))
    def put(a,x):
        if x & ~marks[a]:
            marks[a]|=x
            for j in p.callers[a]:
                if not queued[j]:
                    queued[j]=1
                    queue.append(j)
    def write(a,o,group,x):
        if drop:
            for i in group: x &= ~flips[i]
            put(a,x)
        elif o<0:put(a,x)
        else:
            put(a,x & ~flips[o])
            put(a^1,x & flips[o])
    for a,o,g in p.facts:write(a,o,g,allbits)
    steps=0
    while queue:
        j=queue.popleft()
        queued[j]=0
        parts,a,o,g=p.rules[j]
        x=allbits
        steps+=1
        for b,m in parts:
            if drop or m<0: x &= marks[b]
            else: x &= (marks[b] & ~flips[m]) | (marks[b^1] & flips[m])
            if not x:break
        if x: write(a,o,g,x)
    return size,marks,steps

def query(result,goals):
    n,x,_=result
    return [(x[a],x[a^1]) for a in goals]

SPREAD=[int.from_bytes(bytes((i>>j)&1 for j in range(8)),'little') for i in range(256)]
def unpack(result,goals):
    n,x,_=result
    # Compact signed masks -> same row-major bytes as conventional.
    k=(n+7)//8
    rows=[]
    for a in goals:
        pos,neg=x[a].to_bytes(k,'little'),x[a^1].to_bytes(k,'little')
        rows.append(bytearray(b''.join((SPREAD[i] | (SPREAD[j]<<1)).to_bytes(8,'little')
                                     for i,j in zip(pos,neg)))[:n])
    return rows

def explain(cls,target,text,spans):
    depths,reasons,_=close_full(compile_full(cls))
    paths={}
    for name,a in [('goal',target),('opposite',dual(target))]:
        if a in depths:
            keys,_=reconstruct(reasons,a)
            paths[name]=dict(depth=depths[a],sources={k:text[slice(*spans[k])] for k in sorted(keys)})
    return paths
