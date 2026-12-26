"""Small proofs for alternative evidence regimes. Cell costs are conditional and offline."""
from check_bounds import *
from check_names import hit,changes


def check():
    data=read('bits.json'); rows=read('rows.json')
    truth=Counter(data.values())
    zeros={k:t for k,t in data.items() if t[0]=='0'}
    assert zeros=={'CAF':'001','CNA':'010','ENA':'010','SSA':'000'}
    z=[sum(t[j]=='0' for t in data.values()) for j in range(3)]
    # With only margins, <=9 queries. b,c retain both values, so each unqueried b,c
    # coordinate can be set at will, with compensation on untouched non-a-zero rows.
    assert z==[4,26,32] and min(z[1],z[2],45-z[1],45-z[2])>9+3
    # Given <=9 probes and at least one a-zero left, an entirely fresh row could
    # receive it. If it does, each of its b,c bits can change independently.
    # Otherwise a-zero positions are already determined. Exhaust b,c probes on them.
    assert 45-9>=4 and 45-z[0]>9
    local=[k+i for k in zeros for i in 'bc']
    good=[]
    for n in range(6):
        for s in combinations(local,n):
            lo=hi=0
            for k,t in zeros.items():
                if all(k+i in s for i in 'bc') and t=='000':lo+=1
                if all(k+i not in s or t['abc'.index(i)]=='0' for i in 'bc'):hi+=1
            if lo==hi==1:good.append(sorted(s))
    assert good==[['CAFc','CNAb','ENAb','SSAb','SSAc']]
    # With the whole frequency table any permutation is admissible. Check extra
    # three-cycles in addition to swaps (a swap-only lower bound need not be sharp).
    def exchange(states,budget):
        target='SSA'; names=[k for k in states if k!=target]
        rivals=[]
        for k in names:
            rivals.append(changes(states,{k:states[target],target:states[k]}))
            for l in names:
                if k==l:continue
                rivals.append(changes(states,{k:states[target],l:states[k],target:states[l]}))
        return sorted(sorted(x) for x in hit(rivals,budget))
    triples=exchange(data,3)
    assert triples==[['SSAa','SSAb','SSAc']]
    safe={k:[r[0][0],*list(data[k][1:])] for k,r in rows.items()}
    split=exchange(safe,2)
    assert split==[['SSAa','SSAc']]
    assert all(t[1]=='0' for t in safe.values() if t[0]=='grey')
    assert sum(t[0]=='grey' and t[2]=='0' for t in safe.values())==1
    assert not any(t[1]=='0' for t in safe.values() if t[0]=='striped')
    # Recovering SSA's failure categories from binary addresses is impossible:
    # keep every bit by swapping its actual cells with regions of a different reason.
    alternatives=[]
    for j in range(3):
        ss=rows['SSA'][j]
        k=next(k for k,t in rows.items() if bit(t[j][0])==0 and t[j][0]!=ss[0])
        alternatives.append([j,k,ss,rows[k][j]])
    bzero=sum(t[1]=='0' for t in data.values())
    czero=sum(t[2]=='0' for t in data.values())
    assert bzero==26 and czero==32
    # Check stronger information with two detailed tables but no b-c.
    # Each of SSA's b and c reasons is determined by a-grey in the first
    # case and c=0 plus a-grey in the second.
    assert {r[1][0] for r in rows.values() if r[0][0]=='grey'}=={'grey'}
    assert {r[2][0] for r in rows.values() if r[0][0]=='grey' and bit(r[2][0])==0}=={'striped'}
    out={'margins':{'a0':sorted(zeros),'bc':good},'triples':triples,'splitStar':split,'changes':alternatives}
    print(out)
    return out


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();obj=check()
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
