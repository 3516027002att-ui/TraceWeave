"""Audit positions via literal website headings and projection of all feasible tuples."""
from check_shared import ROOT, GOODS, TR, read, cli, verify
from verify_passes import Tokenizer, folder, sha, MODELS
from itertools import product
from collections import Counter,defaultdict
import re

def headings():
    verify(TR/'正文封存.json')
    evidence=defaultdict(list)
    for f in sorted((TR/'正文').glob('*.json')):
        if f.stem<'2024-07':continue
        for r in read(f):
            if r['text'].startswith('Annual Summary for'):break
            if re.match(r'^(Exports|Imports) \(exhibits',r['text']):
                evidence[r['text']].append([f.stem,r['id']])
    assert len(evidence)==2 and all(len(q)==12 for q in evidence.values())
    return evidence

def layout(raw,shape):
    pieces=[re.fullmatch(r'(\w+) \(exhibits (\d), 6, and (\d)\)',s).groups() for s in sorted(raw)]
    assert pieces==[('Exports','3','7'),('Imports','4','8')]
    if shape=='short':
        return [pieces[i&1][0]+' (exhibits 6 and '+pieces[i>>1][2]+')' for i in range(4)]
    out=[]
    for i in range(8):
        d=pieces[i&1][0]
        x,y=pieces[(i>>1)&1][1],pieces[i>>2][2]
        if shape=='reverse':
            x,y=y,x
        out.append(f'{d} (exhibits {x}, 6, and {y})')
    return out

def flags(S,domain,anchor):
    def view(a):
        return tuple((a>>k)&1 for k in S)
    hist=defaultdict(list)
    for j in domain: hist[view(j)].append(j)
    candidates=list(hist.values()) if anchor is None else [hist[view(anchor)]]
    identity=all(len(vals)==1 for vals in candidates)
    direction=all(len({z&1 for z in vals})==1 for vals in candidates)
    return identity,direction

def decode(domain,anchor,where):
    tested={}
    for s in product((False,True),repeat=len(where)):
        chosen=frozenset(j for j,t in enumerate(s) if t)
        tested[chosen]=flags(chosen,domain,anchor)
    answers=[]
    for s,(enough,_) in tested.items():
        if not enough or any(tested[s-{j}][0] for j in s):continue
        critical={j for j in s if not tested[s-{j}][1]}
        answers.append([sorted(where[j] for j in z) for z in (s,critical)])
    return sorted(answers)

def compute(tk,g,truth,shape,old=None):
    texts=layout(truth,shape)
    rows=[]
    for s in texts:
        e=tk.encode(s,add_special_tokens=False)
        assert tk.decode(e.ids,skip_special_tokens=False)==s
        rows.append([s,e.ids,[list(pair) for pair in e.offsets]])
    assert rows==g['versions']
    width=2 if shape=='short' else 3
    places=[]
    for i in range(width):
        [j]=[l for l,(a,b) in enumerate(zip(rows[0][1],rows[1<<i][1],strict=True)) if a!=b]
        places.append(j)
    assert len(set(places))==width
    for i,row in enumerate(rows):
        for j,w in enumerate(row[1]):
            expect=rows[0][1][j] if j not in places else rows[i&(1<<places.index(j))][1][j]
            assert w==expect
    versions=len(rows)
    active=[m for m in range(1<<versions) if m&1 and m>>(versions-1)]
    used=Counter()
    changes={}
    allroles=[]
    escaped=[]
    no_single=Counter()
    distance=defaultdict(Counter)
    brute=[]
    essential=Counter()
    for rec,m in zip(g['sets'],active,strict=True):
        assert m==rec[0]
        domain=[i for i in range(versions) if m>>i&1]
        masks=[]
        check=[]
        for tag,z,supplied in zip(('x0','x1','global'),(0,versions-1,None),rec[1:],strict=True):
            a=decode(domain,z,places)
            if old is not None:
                assert a==supplied,(m,z,a,supplied)
                oldrow=old['sets'][len(allroles)]
                assert oldrow[0]==m and old['versions']==rows
                first=oldrow[len(check)+1]
                assert [s for s,_ in a]==[s for s,_ in first]
                if first!=a:
                    assert z is not None
                    assert all(set(w)<=set(bad) for (_,w),(_,bad) in zip(a,first,strict=True))
                    escaped.append([m,tag,first,a])
            # Minimum number of positions that must be jointly hidden to lose D.
            comparisons=[(x,y) for x in domain for y in domain
                         if ((x^y)&1) and (x==z if z is not None else x<y)]
            costs=[]
            for group,critical in a:
                dist=min(sum(rows[x][1][j]!=rows[y][1][j] for j in group) for x,y in comparisons)
                assert bool(critical)==(dist==1)
                costs.append(dist)
            distance[tag][str(min(costs))]+=1
            check.append(costs)
            valid=sorted(set(places.index(j) for _,q in a for j in q))
            if not valid:no_single[tag]+=1
            masks.append(sum(1<<j for j in valid))
            for j in range(width):
                if j in valid:used[f'{tag}-{j}']+=1
            if 0 not in valid:changes.setdefault(tag,[m,domain,a])
            if all(places[0] in q for _,q in a):
                essential[tag]+=1
        allroles.append([m,*masks])
        brute.append([m,*check])
    return dict(versions=versions,sets=len(active),slots=places,
                actual=[[r[0][r[2][j][0]:r[2][j][1]] for j in places] for r in [rows[0],rows[-1]]],
                roles=dict(used),essential=dict(essential),counterexamples=changes,trajectory=allroles,
                distance={k:dict(v) for k,v in distance.items()},costs=brute,no_single=dict(no_single),initial_mismatch=escaped)

def main():
    for f in ('题头原词前.json','题头原词封存.json'):
        verify(ROOT/f)
    for f in ('题头订正前.json','题头订正封存.json'):
        verify(ROOT/f)
    old=read(ROOT/'题头原词/native.json')
    g=read(ROOT/'题头订正/native.json')
    raw=headings()
    out={}
    agree={}
    for k in MODELS:
        p=folder(k)/'tokenizer.json'
        assert sha(p)==read(GOODS/f'执行/{k}/000.json')['tokenizer']
        tk=Tokenizer.from_file(str(p))
        out[k]={}
        for shape in ('forward','reverse','short'):
            x=compute(tk,g[k][shape],raw,shape,old[k][shape])
            out[k][shape]=x
            which='two' if shape=='short' else 'three'
            assert x['trajectory']==agree.setdefault(which,x['trajectory'])
            print(k,shape,x['slots'],x['actual'][0])
    for s in ('forward','short'):
        v=out['dec'][s]
        print(s,v['roles'],v['essential'],v['counterexamples'],v['distance'],len(v['initial_mismatch']))
    return dict(raw=dict(raw),details=out)


if __name__=='__main__':
    cli(main)
