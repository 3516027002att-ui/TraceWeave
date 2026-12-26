"""Inspect an arbitrary question/variant or recheck all index counts without a tokenizer."""
import argparse,json,sys,math
from collections import Counter
import flipworld_main as m
import flipworld_audit as a
import flipworld_logic as f
import flipworld_measure as metric
def records():
    with a.INDEX.open(encoding='utf8') as fh:
        for row in fh:yield json.loads(row)
def at(x,y,j):return ((x>>j)&1)+2*((y>>j)&1)
def verify():
    prior=m.verify()
    out=json.loads(m.OUT.read_text(encoding='utf8'))
    assert out['benchmark_lock']==a.digest(m.LOCK) and out['audit_lock']==prior['lock']
    assert out['details']==a.digest(m.DETAILS) and out['examples']==a.digest(m.EXAMPLES)
    text=json.loads((a.BASE/'flipworld_text_results.json').read_text(encoding='utf8'))
    textlock=a.BASE/'flipworld_text_lock.json'
    assert text['lock']==a.digest(textlock)
    assert json.loads(textlock.read_text())['script']==a.digest(a.BASE/'flipworld_text.py')
    assert all(json.loads((a.BASE/n).read_text(encoding='utf8'))['exit']==0 for n in
               ('flipworld_resource.json','flipworld_audit_resource.json','flipworld_text_resource.json'))
    checks=Counter()
    for row in records():
        n=len(row['edits'])
        assert row['worlds']==1+n+math.comb(n,2)
        pairstart=n+1
        changes1=changes2=only=0
        checks['docs']+=1
        checks['min_edits']=min(checks.get('min_edits',n),n)
        checks['max_edits']=max(checks['max_edits'],n)
        for x,y in row['q'].values():
            x,y=int(x,16),int(y,16)
            limit=(1<<row['worlds'])-1
            assert x<=limit and y<=limit
            change=((x ^ (limit if x&1 else 0)) | (y ^ (limit if y&1 else 0)))
            one=change&((1<<pairstart)-1)
            two=change>>pairstart
            changes1|=one
            changes2|=two
            checks['single']+=one.bit_count()
            checks['pair']+=two.bit_count()
            checks['queries']+=1
            checks['singles_tested']+=n
            checks['pairs_tested']+=math.comb(n,2)
            checks['neither_single_changes']+=math.comb(n-one.bit_count(),2)
            anyjoint=False
            # Independent row slices, no world layout function or unpacker.
            tail=two
            for i in range(n-1):
                run=n-i-1
                bits=tail&((1<<run)-1)
                tail>>=run
                if one&(2<<i):continue
                both=bits&~(one>>(i+2))
                checks['joint']+=both.bit_count()
                anyjoint |= bool(both)
            assert not tail
            checks['query_joint']+=anyjoint
            checks['only_joint']+=anyjoint and not one
            only+=anyjoint
        checks['docs_with_joint']+=bool(only)
        checks['docs_with_changed_single']+=bool(changes1)
        checks['single_worlds_any']+=changes1.bit_count()
        checks['pair_worlds_any']+=changes2.bit_count()
    stats=out['stats']
    for key,section,measure in [('single','single','changed'),('pair','pair','changed'),
          ('singles_tested','single','tested'),('pairs_tested','pair','tested'),
          ('joint','pair','joint_only'),('neither_single_changes','pair','neither_single_changes'),
          ('single_worlds_any','worlds1','any_change'),('pair_worlds_any','worlds2','any_change'),
          ('queries','docs','queries'),('query_joint','docs','queries_any_joint_only'),('only_joint','docs','queries_joint_but_no_single_anywhere')]:
        assert checks[key]==stats[section][measure],key
    assert checks['docs']==948
    print(json.dumps(checks,indent=1))
def inspect(docid,qid,edits):
    src=next(x for x in records() if x['id']==docid)
    d=next(x for x in a.read() if x['id']==docid)
    cls,sp,q=f.prepare(d)
    cs=[f.Change(*r[:5],r[5]=='-') for r in src['edits']]
    x,y=(int(z,16) for z in src['q'][qid])
    base=at(x,y,0)
    single=[at(x,y,i+1) for i in range(len(cs))]
    ws=list(f.worlds(len(cs)))
    if edits:
        sel=tuple(sorted(next(i for i,c in enumerate(cs) if c.pos==pos) for pos in edits))
        if sel not in ws:raise ValueError('choose one or two distinct original token offsets')
    else:
        sel=next((w for j,w in enumerate(ws) if len(w)==2 and at(x,y,j)!=base and
                  all(single[i]==base for i in w)),None)
        if not sel:sel=next((w for j,w in enumerate(ws) if at(x,y,j)!=base),())
    j=ws.index(sel)
    after=at(x,y,j)
    removed={cs[i].source for i in sel}
    retained=[k for k in cls if k not in removed]
    support=a.replay(cls,retained)
    target=q[qid]
    drop=int(target in support)+2*int(f.dual(target) in support)
    alt=f.revised(cls,cs,sel)
    expected=a.replay(alt,alt)
    assert int(target in expected)+2*int(f.dual(target) in expected)==after
    data=metric.example(d,qid,cls,sp,q,cs,sel,base,after,drop,[single[i] for i in sel])
    data.update(world=j,all_candidate_token_offsets=[c.pos for c in cs],
      changed_single_token_offsets=[c.pos for i,c in enumerate(cs) if single[i]!=base],
      joint_only_token_offsets=[[cs[i].pos for i in w] for k,w in enumerate(ws)
         if len(w)==2 and at(x,y,k)!=base and all(single[i]==base for i in w)])
    print(json.dumps(data,indent=1,ensure_ascii=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--query',nargs=2,metavar=('DOC','QID'))
    parser.add_argument('--tokens',nargs='+',type=int)
    args=parser.parse_args()
    if args.query:inspect(*args.query,args.tokens)
    else:verify()
