"""Exhaustive subcube of deletions of existing native not IDs (at most ten)."""
import flipworld_audit as a
import flipworld_logic as f
import flipworld_lookup as look
from collections import Counter
from tokenizers import Tokenizer
from time import perf_counter_ns as now
from itertools import combinations
import sys,json
LOCK=a.BASE/'flipworld_higher_lock.json'
OUT=a.BASE/'flipworld_higher_results.json'
def config():
    a.check_lock()
    return dict(script=a.digest(a.BASE/'flipworld_higher.py'),audit=a.digest(a.LOCK),index=a.digest(a.INDEX),
          plan='Exploratory followup restricted to 421 documents with existing not. All deletion subsets including sizes above 2, verify all full native IDs, parsing and independent proof replay. Single-only and single-plus-neutral-pair endpoints kept, delete remainder and count observed errors. Separately minimum retained tokens preserving all original question states for this one deletion pattern, and minimum to preserve any further subset of allowed deletions. Score all questions. Compare deletion-minimal wrong subsets across orders. Exact exhaustive search restricted to n<=10. No unseen data.')
def run():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
    if a.mem()['available']<700*2**20:raise MemoryError()
    tok=Tokenizer.from_file(str(a.TOKEN))
    c=Counter()
    examples={}
    trace=[]
    for j,(src,d) in enumerate(zip(look.records(),a.read(),strict=True)):
        assert src['id']==d['id']
        idx=[i for i,r in enumerate(src['edits']) if r[5]=='-']
        if not idx:continue
        changes=[f.Change(*src['edits'][i][:5],True) for i in idx]
        n=len(changes)
        assert n<=10
        if j%100==0:
            print(j,a.mem())
            if a.mem()['available']<360*2**20:raise MemoryError()
        full=(1<<n)-1
        c['docs']+=1
        c['tokens']+=n
        text=d['theory']
        ids=tok.encode(text,add_special_tokens=False).ids
        cls,sp,q=f.prepare(d)
        c['queries']+=len(q)
        ref=[(int(x,16),int(y,16)) for x,y in src['q'].values()]
        originals=[look.at(x,y,0) for x,y in ref]
        keys=list(q)
        prev=list(f.worlds(len(src['edits'])))
        states=[]
        errors=[]
        for w in range(1<<n):
            sel=tuple(i for i in range(n) if w&(1<<i))
            alt,expected=f.edit(text,ids,changes,sel)
            assert tok.encode(alt,add_special_tokens=False).ids==expected
            new,_=f.parse_theory(alt)
            assert new==f.revised(cls,changes,sel)
            reach=a.replay(new,new)
            values=[int(g in reach)+2*int(f.dual(g) in reach) for g in q.values()]
            states.append(values)
            if len(sel)<=2:
                bit=prev.index(tuple(idx[i] for i in sel))
                assert values==[look.at(x,y,bit) for x,y in ref]
            wrong=sum(1<<i for i,(b,x) in enumerate(zip(values,originals)) if b!=x)
            errors.append(wrong)
            c['worlds']+=1
            c['checks']+=len(values)
            if len(sel)>2:
                c['higher_worlds']+=1
                c['higher_checks']+=len(values)
        any_error=errors.copy()
        for i in range(n):
            for w in range(1<<n):
                if w&(1<<i):any_error[w]|=any_error[w^(1<<i)]
        single=pair=0
        minbad=[]
        for w in range(1,1<<n):
            lower=0
            for i in range(n):
                if w&(1<<i):lower|=any_error[w^(1<<i)]
            if not lower and errors[w]:minbad.append(w)
            novel=errors[w]&~lower
            if not novel:continue
            k=w.bit_count()
            c['question_minimal_order_'+str(k)]+=novel.bit_count()
            if k==1:single|=w
            if k==2:pair|=w
            if k>=3 and 'higher' not in examples:
                qi=(novel&-novel).bit_length()-1
                examples['higher']=dict(id=d['id'],qid=keys[qi],query=d['questions'][keys[qi]]['question'],
                   positions=[x.pos for i,x in enumerate(changes) if w&(1<<i)],old=f.STATE[originals[qi]],new=f.STATE[states[w][qi]])
        c['pair_extra_tokens']+=(pair&~single).bit_count()
        c['single_tokens']+=single.bit_count()
        c['all_minimal_wrong_docs']+=bool(minbad)
        for w in minbad:c['doc_minimal_order_'+str(w.bit_count())]+=1
        def best(bad):
            return min((full^w for w,x in enumerate(bad) if not x),key=lambda v:(v.bit_count(),v))
        exact=best(errors)
        robust=best(any_error)
        assert all(robust&w for w in minbad)
        assert exact.bit_count()<=robust.bit_count()
        c['minimum_exact_kept']+=exact.bit_count()
        c['minimum_robust_kept']+=robust.bit_count()
        c['exact_fewer_than_robust_docs']+=exact.bit_count()<robust.bit_count()
        for name,keep in [('single',single),('pluspair',single|pair),('exact',exact),('robust',robust)]:
            w=full^keep
            c[name+'_bad_docs']+=bool(errors[w])
            c[name+'_bad_queries']+=errors[w].bit_count()
            c[name+'_fragile_docs']+=bool(any_error[w])
            c[name+'_fragile_queries']+=any_error[w].bit_count()
            if errors[w] and name not in examples:
                qi=(errors[w]&-errors[w]).bit_length()-1
                examples[name]=dict(id=d['id'],qid=keys[qi],query=d['questions'][keys[qi]]['question'],
                   removed_positions=[x.pos for i,x in enumerate(changes) if w&(1<<i)],old=f.STATE[originals[qi]],new=f.STATE[states[w][qi]])
        trace.append([d['id'],[x.pos for x in changes],single,pair,exact,robust,minbad])
    assert c['docs']==421 and c['tokens']==1550 and c['single_tokens']==584 and c['pair_extra_tokens']==23
    assert not c['exact_bad_queries'] and not c['robust_fragile_queries']
    a.write(OUT,dict(lock=a.digest(LOCK),stats=c,examples=examples,end=a.mem(),columns=['doc','token_positions','single_keep','joint_endpoints','minimum_exact_keep','minimum_robust_keep','minimal_bad_subsets'],trace=trace))
    print(c,examples)
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError(sys.argv)
