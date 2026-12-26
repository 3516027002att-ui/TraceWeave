"""Recover all cut errors, forced relations and minimum certificates from raw scores."""
from check_cuts import *
def audit_local():
    verify('邻项前');verify('邻项封存')
    q=truth()
    ref=get('邻项/near.json')
    output={}
    for k,data in get('scores.json').items():
        model=output[k]={}
        for t in range(4):
            task=model[str(t)]={}
            a=[[v for v,_,i in groups(data,g//12*4+t,'cj')[g%12]] for g in range(24)]
            near=ref[k][str(t)]
            for radius in (1,2,3):
                # W[i,j] is the number of witnesses against answering yes at i and no at j.
                W=[[[int(row[i]<=row[j] and 0<(i^j).bit_count()<=radius) for j in Q] for i in Q] for row in a]
                directed=[[sum(x*(1<<j) for j,x in enumerate(r))|(1<<i) for i,r in enumerate(g)] for g in W]
                for w in (0,1,2):
                    ix=list(range(24)) if w==2 else list(range(w*12,w*12+12))
                    matrix=[[sum(W[b][i][j] for b in ix) for j in Q] for i in Q]
                    costs=[sum(matrix[i][j] for i in Q for j in Q if bit(i,y) and not bit(j,y)) for y in range(256)]
                    reach=close([directed[b] for b in ix])
                    allowed=possible(reach)
                    submitted=near[str(w)][str(radius)]
                    assert costs==submitted['errors']
                    assert allowed==[i for i,v in enumerate(costs) if not v]==submitted['allowed']
                    if w==2:
                        live=allowed[1:-1]
                        min_cost=min(costs[1:-1])
                        row=dict(allowed=allowed,components=[sum(1<<j for j in Q if bit(i,reach[j]) and bit(j,reach[i])) for i in Q],
                                min_errors=min_cost,optima=[y for y in range(1,255) if costs[y]==min_cost],
                                gold=q[t],conflicts=costs[q[t]],as_good=sum(v<=costs[q[t]] for v in costs[1:-1]))
                        if radius==3:assert allowed==get('分界核对.json')[k]['blind']['cj']['by_t'][t]
                        if radius==1:
                            row['edges']=[[i,j,sorted({bit(j,y)-bit(i,y) for y in live})] for i,j in combinations(Q,2) if (i^j).bit_count()==1]
                            # Exhaustively check singles and pairs instead of the set-cover solver.
                            row['cert']=list(next(js for n in (1,2) for js in combinations(ix,n)
                                                  if close([directed[x] for x in js])==reach))
                            assert row['cert']==submitted['minimum'] and row['edges']==submitted['edges']
                            row['witnesses']=[[g,i,j] for g in ix for i in Q for j in Q if W[g][i][j] and bit(i,q[t]) and not bit(j,q[t])]
                            assert len(row['witnesses'])==row['conflicts']
                            print(k,t,live,row['cert'],row['conflicts'],row['as_good'],min_cost)
                        task[str(radius)]=row
        for radius in ('1','2','3'):
            joint=[]
            for b,c,d in product(*(model[i][radius]['allowed'] for i in ('1','2','3'))):
                if {tuple(bit(j,m) for m in (b,c,d)) for j in Q}=={(0,0,0),(1,1,0),(0,1,1)}:joint.append([b,c,d])
            assert ref[k]['joint'][radius]==joint
            model.setdefault('joint',{})[radius]=joint
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--out');a.add_argument('--check')
    opts=p.parse_args();result=audit_local()
    if opts.check:assert get(opts.check)==result
    else:
        with (ROOT/opts.out).open('x',encoding='utf8') as target:json.dump(result,target,ensure_ascii=False,indent=1)
