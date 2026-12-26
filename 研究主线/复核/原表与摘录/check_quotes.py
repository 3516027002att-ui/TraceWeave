"""Supplement only. Freeze controls before first open. No use of actual submissions until both seals & original grade exist."""
from witness_edits import R,read,write,verify,cases,lines,altered,survives,free
from dispatch import seal
from pathlib import Path
from collections import Counter
import sys
def offsets(s,part):
    start=s.find(part)
    while start!=-1:
        yield start
        start=s.find(part,start+1)
def assess(d,g,ev):
    if not ev or not all(s.strip() for k,s in ev) or not survives(d,ev):
        return 'invalid'
    if not survives(g,ev):return 'blocked'
    if not all(any(g[k].startswith(s,p) for p in offsets(d[k],s)) for k,s in ev):return 'moves'
    if not all(all(g[k].startswith(s,p) for p in offsets(d[k],s)) for k,s in ev):return 'ambiguous'
    return 'unchanged'
def trials():
    out=cases()
    assert out==read(R/'引文未变.json')
    checks=[]
    for i,c in enumerate(out):
        k,b,t=c['edit']
        d=lines(c['code']);g=altered(d,k,b,t)
        r=assess(d,g,c['partial'])
        assert (r!='blocked')==c['unaltered_quotes'] and r!='invalid'
        assert assess(d,g,[[k,d[k]]])=='blocked'
        assert assess(d,g,[[k,'']])=='invalid'
        checks.append([i,c['code'],c['id'],r])
    assert assess({'r':'X X'},{'r':'X Z'},[['r','X']])=='ambiguous'
    assert assess({'r':'X Y'},{'r':'Y X'},[['r','X']])=='moves'
    assert assess({'r':'XY'},{'r':'XZ'},[['r','Z']])=='invalid'
    return checks
def after():
    verify('补查前.json')
    for n in ('阅读前','free收件','located收件','开答前'):verify(n+'.json')
    from grade import grade,loadfile,readitems
    keys=read(R/'核验键.json')
    first=read(R/'原计分.json')
    assert grade(keys)==first
    ledger={phase:read(R/(phase+'批次.json')) for phase in ['free','located']}
    result=[]
    for idx,c in enumerate(cases()):
        code=c['code'];k,b,t=c['edit']
        d=lines(code);g=altered(d,k,b,t)
        for phase in ('located','free'):
            rows=[r for r in first['rows'] if r['code']==code and r['id']==c['id'] and r['phase']==phase and r['which']=='full']
            if not rows:continue
            row,=rows
            items,issue,_=readitems(loadfile(phase,code,'full',ledger),phase,keys[code])
            status='unscored';ev=[];explain=[];reopen=None
            if row['recovered']:
                assert not issue and row['matches']
                for j,_ in row['matches']:
                    item=items[j]
                    if phase=='free':
                        ev.append([item['p'],item['quote']])
                        explain+=[item['work'],item['delta']]
                    else:explain.append(item['reason'])
                    ev.extend(item['evidence'])
                status=assess(d,g,ev)
                assert status!='invalid'
                reopen=any(k==l for l,s in ev)
            result.append(dict(index=idx,phase=phase,code=code,id=c['id'],choice=row['choice'],
                 original=row['original'],recovered=row['recovered'],status=status,can_reopen_changed_row=reopen,
                 cited=ev,unscored_prose=explain))
    assert len(result)==14
    return result
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    mode=sys.argv[1]
    assert mode in ('--test','--freeze','--check','--after','--verify-after')
    assert free()>330
    print(trials())
    if mode=='--freeze':
        assert not (R/'开答前.json').exists() and not (R/'原计分.json').exists()
        seal(R/'补查前.json',[R/i for i in ('阅读前.json','引文未变.json','witness_edits.py','check_quotes.py','补查约定.md')])
    if mode!='--test':verify('补查前.json')
    if mode in ('--after','--verify-after'):
        new=after()
        if mode=='--after':write(R/'开答后短引复查.json',new)
        assert new==read(R/'开答后短引复查.json')
        print(Counter((r['phase'],r['status'])for r in new))
