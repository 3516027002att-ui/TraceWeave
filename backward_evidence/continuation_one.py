"""Exact robustness under zero or one additional signed atom.
Input and output alphabets consist of the current ground signed literals.
Literals outside the program have identical effects on both sides and add no cuts.
"""
from collections import Counter
import continuation_logic as c
import continuation_fast as fast
import robust_logic as r

def one(p):
    """Pack all possible one-literal initial facts plus no supplement.
    Eliminate failing singleton source edits first in a single traversal.
    Compute remaining error masks, exact minima and separating supplements.
    """
    force,base,steps=c.original(p)
    if c.conflicts(base)&1:raise ValueError('original_conflict')
    stats=Counter(single_lanes=p.n+1,single_steps=steps)
    forced={b:() for b in r.lowbits(force)}
    if force==(1<<p.n)-1:return force,forced,stats
    # Only atoms used in a rule body can change derivations; a possible
    # complement also appears in callers if its sign is editable.
    choices=[i for i,lst in enumerate(p.callers) if lst]
    cols=list(r.lowbits(((1<<p.n)-1)^force))
    width=1+len(cols)
    block=(1<<width)-1
    bits=(1<<(width*(1+len(choices))))-1
    spread=bits//block
    slots=[0]*p.n
    for j,z in enumerate(cols):slots[z.bit_length()-1]=spread<<(j+1)
    table,s=fast.blocks(p,{i:block<<((j+1)*width) for j,i in enumerate(choices)},bits,slots)
    invalid=c.conflicts(table)&spread
    bad=0
    for m in table:bad|=m^((m&spread)*block)
    bad&=~(invalid*block)
    stats.update(considered=1+len(choices),excluded=invalid.bit_count(),touch_steps=s,
                 touch_lanes=width*(1+len(choices)))
    for j,z in enumerate(cols):
        violation=(bad>>(1+j))&spread
        if violation:
            at=((violation&-violation).bit_length()-1)//width
            assert at>0
            forced[z]=(choices[at-1],)
            force|=z
    cols=list(r.lowbits(((1<<p.n)-1)^force))
    stats['free_after_single']=len(cols)
    if len(cols)<=1:return force,forced,stats
    if len(cols)>13 or (1<<len(cols))*(len(choices)+1)>300000:
        raise r.Limit('one_fact_dense_cap')
    width,block,flips,planes=fast.patterns(len(cols))
    bits=(1<<(width*(1+len(choices))))-1
    spread=bits//block
    slots=[0]*p.n
    for z,f in zip(cols,flips):slots[z.bit_length()-1]=f*spread
    table,s=fast.blocks(p,{i:block<<((j+1)*width) for j,i in enumerate(choices)},bits,slots)
    invalid=c.conflicts(table)&spread
    bad=0
    for m in table:bad|=m^((m&spread)*block)
    bad&=~(invalid*block)
    stats.update(joint_steps=s,joint_lanes=width*(1+len(choices)))
    violations=bad
    order=0
    while violations:
        smallest=(violations&-violations).bit_length()-1
        at,x=divmod(smallest,width)
        cut=sum(bit for i,bit in enumerate(cols) if x>>i&1)
        assert cut and not cut&order
        forced[cut]=(choices[at-1],) if at else ()
        order,states=r.cover(tuple(y for y in forced if not y&force))
        stats['iterations']+=1
        violations=bad
        for z in r.lowbits(order):violations&=~slots[z.bit_length()-1]
    return force|order,forced,stats

def verify_one(doc,rec):
    """Independently scan *all* one-atom facts including unused and head-only ones.
    Use official representations and a scalar closure implementation plus binary OR.
    """
    import future_verify as v
    src=v.Oracle(doc,rec['edits'],rec['split'])
    assert src.valid
    info=rec['rows']['one']
    targets=[0]+[1<<i for i in range(2*len(src.ids))]
    baseline={i:src.reference(i) for i in targets if v.consistent(src.reference(i),src.positive)}
    checks=Counter(contexts=len(targets),admissible=len(baseline))
    def bad(mask):
        rules=v.instantiate(src.program,mask)
        for e,z in baseline.items():
            checks['scalar_evaluations']+=1
            if v.close(rules,e)!=z:return True
        return False
    forced=0
    for i in range(len(rec['edits'])):
        if bad(1<<i):forced|=1<<i
    rest=((1<<len(rec['edits']))-1)^forced
    if rest.bit_count()>13:raise r.Limit('audit_one_residual_cap')
    cuts=v.bitset(forced)
    m=rest
    while m:
        if m&(m-1) and bad(m):cuts.append(m)
        m=(m-1)&rest
    assert v.minimum_hitting(cuts)==info['keep']
    for x in info['cuts']:
        src.replay('compatible',x,info['inputs'].get(str(x),[]))
        assert len(info['inputs'].get(str(x),[]))<=1 and x&info['keep']
    assert v.minimum_hitting(info['cuts'])==info['keep']
    checks.update(verified=1,cuts=len(info['cuts']),all_bad_residual=len(cuts)-forced.bit_count())
    return checks
