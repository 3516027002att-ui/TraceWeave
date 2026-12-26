"""Post-hoc subset limited to not tokens actually present in the source."""
import flipworld_lookup as look
import flipworld_audit as a
import flipworld_logic as f
from collections import Counter
from itertools import combinations
from math import comb

def main():
    stats=Counter()
    for src in look.records():
        idx=[i for i,r in enumerate(src['edits']) if r[5]=='-']
        n=len(src['edits'])
        stats['existing_tokens']+=len(idx)
        stats['pairs']+=comb(len(idx),2)
        if not idx:continue
        stats['docs']+=1
        stats['questions']+=len(src['q'])
        if len(idx)>1:
            stats['pair_docs']+=1
            stats['pair_questions']+=len(src['q'])
        single_any=set()
        double_any=set()
        for x,y in src['q'].values():
            x,y=int(x,16),int(y,16)
            base=look.at(x,y,0)
            singles={k for k in idx if look.at(x,y,k+1)!=base}
            single_any.update(singles)
            stats['single_tests']+=len(idx)
            stats['single_changed']+=len(singles)
            stats['questions_any_single']+=bool(singles)
            joint=False
            for i,j in combinations(idx,2):
                # count all rows before i, followed by column j within row i
                bit=1+n+i*(2*n-1-i)//2+(j-i-1)
                changed=look.at(x,y,bit)!=base
                stats['pair_tests']+=1
                stats['pair_changed']+=changed
                if i not in singles and j not in singles:
                    stats['neutral_tests']+=1
                    stats['joint']+=changed
                    if changed:
                        joint=True
                        double_any.update((i,j))
            stats['questions_joint']+=joint
            stats['questions_joint_no_single']+=joint and not singles
        stats['tokens_affecting_any_question']+=len(single_any)
        stats['tokens_in_joint']+=len(double_any)
        stats['tokens_in_joint_but_never_singly']+=len(double_any-single_any)
    out=a.OUT.parent/'flipworld_existing_results.json'
    assert stats['existing_tokens']==1550
    assert stats['single_changed']==552+346+111+380
    assert stats['pair_changed']==1775+984+301+1205
    a.write(out,dict(index_sha=a.digest(a.INDEX),script_sha=a.digest(a.BASE/'flipworld_existing.py'),stats=stats))
    print(stats)
if __name__=='__main__':main()
