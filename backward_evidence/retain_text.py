"""Public text-only parser and algorithms. No import of the generator or labels.

An integer node is a public condition index. Tree leaves are scalars. A node
(i, no, yes) branches on the i-th parsed Boolean value, never a world ID.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import re


@dataclass(frozen=True)
class Parsed:
    observations: int
    positions: tuple
    queries: dict
    signature: tuple


def parse(text):
    """Supported contracts have exactly two groups, two cases and one root.

    The third vocabulary variant (取反 / 听从 / 赞同) has deliberately not
    been added to this parser. Reject unseen forms and partial records.
    """
    votes, choices, flips, offsets, vals = {}, {}, {}, [], []
    def push(places, flag):
        i=len(offsets)
        offsets.append(tuple(places))
        vals.append(int(flag))
        return i
    def checked(d,key,value):
        if key in d: raise ValueError("duplicate")
        d[key]=value
    if not text.endswith("。"): raise ValueError("unterminated")
    start=0
    for line in text[:-1].split("。"):
        pred=re.fullmatch(r"(.)组([已未])(?:赞成|同意)",line)
        neg=re.fullmatch(r"(.)案([已未])(?:翻转|反转)",line)
        if pred:
            checked(votes,pred[1],push([start+pred.start(2)],pred[2]=="已"))
        elif neg:
            checked(flips,neg[1],push([start+neg.start(2)],neg[2]=="已"))
        else:
            args=line.split("，")
            if len(args)!=2: raise ValueError("unsupported")
            parts=[re.fullmatch(r"(.)案([已未])(?:选|采纳|选择)(.)(组|案)",s) for s in args]
            if not all(parts): raise ValueError("unknown rule")
            first,second=parts
            if (first[1]!=second[1] or first[4]!=second[4] or first[2]==second[2] or
                    first[3]==second[3]):
                raise ValueError("not a binary selection")
            k=push((start+first.start(2),start+len(args[0])+1+second.start(2)),first[2]=="已")
            checked(choices,first[1],(k,second[3],first[3],first[4]))
        start+=len(line)+1
    roots=[x for x,(_,_,_,kind) in choices.items() if kind=="案"]
    lower=[x for x in choices if x not in roots]
    if len(votes)!=2 or len(roots)!=1 or len(lower)!=2 or set(flips)!=set(choices):
        raise ValueError("incomplete")
    root=roots[0]
    for x,(i,a,b,_) in choices.items():
        if {a,b}!=set(lower if x==root else votes): raise ValueError("bad binding")
    def select(case,values):
        i,no,yes,_=choices[case]
        return (i,values[no],values[yes])
    def boolean(i,inv=0):
        return (i,inv,inv^1)
    def ident(keys):
        return {k:k for k in keys}
    def verdict(k,inv=0):
        return (flips[k],select(k,{g:boolean(v,inv) for g,v in votes.items()}),
                select(k,{g:boolean(v,inv^1) for g,v in votes.items()}))
    def local(inv=0):
        return select(root,{k:verdict(k,inv) for k in lower})
    qs={g+"组投票":(boolean(i),) for g,i in votes.items()}
    qs.update({k+"案是否翻转":(boolean(i),) for k,i in flips.items()})
    qs.update({k+"案所选组别":(select(k,ident(votes)),) for k in lower})
    qs.update({k+"案结论":(verdict(k),) for k in lower})
    def add(s,*items):
        qs[root+"案"+s]=tuple(items)
    add("结论",(flips[root],local(0),local(1)))
    add("最终组别",select(root,{k:select(k,ident(votes)) for k in lower}))
    add("所选案件",select(root,ident(lower)))
    add("翻转前结论",local())
    add("最终组别的原投票",select(root,{k:select(k,{g:boolean(v) for g,v in votes.items()}) for k in lower}))
    add("所选案件是否翻转",select(root,{k:boolean(flips[k]) for k in lower}))
    add("完整依据",*(qs[root+"案"+s][0] for s in
          ("所选案件","最终组别","最终组别的原投票","所选案件是否翻转","是否翻转","结论")))
    if len(qs)!=16 or len(vals)!=8:
        raise ValueError("bad grammar")
    # All variable signs are masked before a reusable template is keyed.
    signature=(re.sub("[已未]","?",text),tuple(offsets))
    return Parsed(sum(v<<i for i,v in enumerate(vals)),tuple(offsets),qs,signature)


def evaluate(expr,v):
    dep=0
    while type(expr) is tuple:
        bit=1<<expr[0]
        dep |= bit
        expr=expr[2 if v&bit else 1]
    return expr,dep


def read(queries,v):
    return tuple(evaluate(x,v)[0] for x in queries)


def leaves(expr):
    """Generate partial assignments, not global candidate strings.

    A partial assignment denotes all completions. No coordinate may be
    rebound on the same path in this grammar.
    """
    def visit(node,seen,values):
        if type(node) is not tuple:
            yield (seen,values,node)
            return
        bit=1<<node[0]
        if seen&bit: raise ValueError("rebound atom")
        yield from visit(node[1],seen|bit,values)
        yield from visit(node[2],seen|bit,values|bit)
    return tuple(visit(expr,0,0))


def minimal(masks):
    result=[]
    for x in sorted(set(masks),key=lambda i:(i.bit_count(),i)):
        if not any((m & x)==m for m in result):
            result.append(x)
    return tuple(result)


def errors(rows,truth,v):
    return minimal((v^setting)&dep for dep,setting,value in rows if value!=truth)


def hit(edges):
    """Enumerate all inclusion-minimal transversals, with exact antichain reduction."""
    frontier=(0,)
    for mask in edges:
        nxt=set()
        for certificate in frontier:
            if certificate & mask:
                nxt.add(certificate)
            else:
                left=mask
                while left:
                    nxt.add(certificate | (left & -left))
                    left &= left-1
        frontier=minimal(nxt)
    return frontier


def union_queries(qs):
    return tuple(dict.fromkeys(x for q in qs for x in q))


def path(queries,v):
    kept=0
    for q in queries:
        kept |= evaluate(q,v)[1]
    return kept


def point(queries,v):
    ref=read(queries,v)
    return sum(1<<i for i in range(8) if read(queries,v^(1<<i))!=ref)


def brute(queries,v):
    truth=read(queries,v)
    edges=minimal(w^v for w in range(256) if read(queries,w)!=truth)
    return hit(edges),edges


def symbolic(queries,v,compiled,cache=None):
    if cache is None:
        cache={}
    for q in queries:
        if q not in cache:cache[q]=errors(compiled[q],evaluate(q,v)[0],v)
    edges=minimal(mask for q in queries for mask in cache[q])
    return hit(edges),edges


def all_questions(doc):
    return union_queries(doc.queries.values())


def index(queries):
    """Strong offline baseline. Membership is a 256-bit truth table per scalar output."""
    result={}
    for q in queries:
        lookup={}
        values=[]
        for i in range(256):
            y=evaluate(q,i)[0]
            values.append(y)
            lookup[y]=lookup.get(y,0)|(1<<i)
        result[q]=tuple(lookup[y] for y in values)
    return result

MASKS=tuple(sorted(range(256),key=lambda j:(j.bit_count(),j)))
ALL=(1<<256)-1
COLUMN=tuple(sum(1<<j for j in range(256) if j&(1<<i)) for i in range(8))


def packed(queries,v,table):
    target=ALL
    for q in queries:target &= table[q][v]
    wrong=target^ALL
    choices=[c if v&(1<<i) else c^ALL for i,c in enumerate(COLUMN)]
    compatible={0:ALL}
    for count,keep in enumerate(MASKS,1):
        if keep:
            previous=keep&(keep-1)
            compatible[keep]=compatible[previous]&choices[(keep^previous).bit_length()-1]
        if not (compatible[keep]&wrong):return keep,count
    raise AssertionError("impossible")
