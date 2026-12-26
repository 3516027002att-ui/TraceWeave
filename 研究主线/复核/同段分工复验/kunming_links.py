"""Joint changes to named inputs, checked against an exhaustive small fixture.
Run after kunming_figure.py. Reads only the source-derived labels, no model outputs.
"""
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent

def graph(years, banned, pairs):
    # 0 is the unmodified text/assignment, and is feasible by hypothesis.
    assert all(a for i,a in banned)
    out={i:set() for i in years}
    no={i for i,_ in banned}
    both=set()
    for i,a,j,b in pairs:
        assert a or b
        if a and b:
            both.add((i,j))
        elif a:
            out[i].add(j)
        else:
            out[j].add(i)
    def minimal(u):
        seen={u}
        q=[u]
        while q:
            for j in out[q.pop()]:
                if j not in seen:
                    q.append(j)
                    seen.add(j)
        hit=sorted(no&seen)
        bad=[list(p) for p in sorted(both) if set(p)<=seen]
        return dict(required=sorted(seen), endpoint_conflicts=hit, pair_conflicts=bad, feasible=not (hit or bad))
    details={str(u):minimal(u) for u in years}
    closures={u:set(details[str(u)]['required']) for u in years if details[str(u)]['feasible']}
    assert all(c<=closures.keys() for c in closures.values())
    # Minimum pins for the one observed assignment, versus distinguishing all compatible assignments.
    sinks={tuple(sorted(c)) for c in closures.values() if all(closures[v]==c for v in c)}
    all_sccs={tuple(sorted(v for v in c if u in closures[v])) for u,c in closures.items()}
    return dict(needs={str(i):sorted(p) for i,p in out.items() if p}, fatal=sorted(no),
                disjoint=[list(p) for p in sorted(both)], audit=details,
                one_map=[list(c) for c in sorted(sinks)], all_maps=[list(c) for c in sorted(all_sccs)])

def brute(record, ends):
    # Rebuild possible assignments without using the listed implications.
    items=record['assumptions']['entries']
    from fractions import Fraction as F
    events=[(row['year'],list(map(F,row['values'])),row['fig']) for row in items if not row['swapped']]
    feasible=[]
    for mask in range(1<<len(events)):
        for c,(lo,hi) in enumerate(((30,120),(40,70))):
            data=[(vals[c^((mask>>i)&1)],g[c]) for i,(_,vals,g) in enumerate(events)]
            if ends and any((x<lo and h!=1) or (x>hi and h!=5) for x,h in data):
                break
            # For every pair of consecutive *observed* grade groups test strict separation.
            groups=[[x for x,h in data if h==g] for g in sorted({g for x,g in data})]
            if any(max(a)>=min(b) for a,b in zip(groups,groups[1:])):
                break
        else:
            feasible.append(mask)
    return [y for y,_,_ in events],feasible

def run():
    b=(HERE/'昆明图表分级.json').read_bytes()
    rec=json.loads(b)
    r=rec['monotone']
    ret={'source_sha':hashlib.sha256(b).hexdigest()}
    for ends,key in enumerate(('order','order_and_strict_ends')):
        years,maps=brute(rec,ends)
        assert len(maps)==r[key]['n_wirings'] and maps[0]==0
        g=graph(years,r['forbidden_endpoint'] if ends else [],r['forbidden_pairs'])
        def bits(m):
            return [y for i,y in enumerate(years) if (m>>i)&1]
        checks=0
        reachable=set()
        for i,y in enumerate(years):
            keep=[m for m in maps if (m>>i)&1]
            a=g['audit'][str(y)]
            assert bool(keep)==a['feasible']
            if keep:
                size = min(v.bit_count() for v in keep)
                assert [bits(m) for m in keep if m.bit_count()==size]==[a['required']]
                assert all(set(a['required'])<=set(bits(m)) for m in keep)
                reachable.add(y)
            checks+=len(keep)
        assert sorted(set(years)-reachable)==r[key]['forced_original']
        # Check certificates for both pin counts on this example, with singleton components.
        for goal in ('one_map','all_maps'):
            assert all(len(c)==1 for c in g[goal])
            mask=sum(1<<years.index(y) for y, in g[goal])
            if goal=='one_map':
                assert [m for m in maps if m&mask==0]==[0]
            else:
                assert len({m&mask for m in maps})==len(maps)
            witness={}
            catalog=set(maps)
            for y, in g[goal]:
                bit=1<<years.index(y)
                start=next(m for m in maps if (m&bit)==0 and (m|bit) in catalog)
                assert goal!='one_map' or start==0
                witness[str(y)]=[bits(start),bits(start|bit)]
            g[goal+'_lower_bound']=witness
        ret[key]=dict(total=len(maps),memberships_checked=checks,**g)
    return ret

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    obj=run()
    p=HERE/'昆明连换.json'
    if sys.argv[1]=='--make':
        with p.open('x',encoding='utf8') as f:
            json.dump(obj,f,indent=1)
    assert json.loads(p.read_bytes())==obj
    for k in ('order','order_and_strict_ends'):
        print(k,{a:v for a,v in obj[k].items() if a in ('total','needs','fatal','one_map','all_maps')})
