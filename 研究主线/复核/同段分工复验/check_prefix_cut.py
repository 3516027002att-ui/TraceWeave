"""One user-supplied sentence and separate constructed controls. No model weights."""
from check_cell_tokens import HERE, local, file_digest
import os, json, sys
from itertools import product
from collections import defaultdict
os.environ['TOKENIZERS_PARALLELISM']='false'


def solve():
    from tokenizers import Tokenizer
    path,digest=local('qwen')
    with path.open('rb') as fp:
        assert file_digest(fp,'sha256').hexdigest()==digest
    model=Tokenizer.from_file(str(path))
    def encode(s):
        t=model.encode(s,add_special_tokens=False)
        pieces=[s[i:j] for i,j in t.offsets]
        assert model.decode(t.ids,skip_special_tokens=False)==s and ''.join(pieces)==s
        return list(zip(t.ids,pieces,t.offsets))
    def observe(s,k):
        a=encode(s)
        return dict(full=a,kept=[p[0] for p in a if p[2][1]<=k],online=[p[0] for p in encode(s[:k])])

    raw='因为暂停时间，所以无法上榜，想上榜就别暂停时间'
    assert raw in (HERE.parents[1]/'同一条规则倒过来说为什么不多一步.md').read_text(encoding='utf8')
    cases=[raw.replace('就别',a+b) for a,b in product(('就','请'),('别','不要'))]
    # Study a rule on eligibility only. A ban excludes P=1 and L=1 in the same round.
    prior={(p,l) for p,l in product([0,1],repeat=2) if not (p and l)}
    inverse={(p,l) for p,l in product([0,1],repeat=2) if (not l or not p)}
    sufficient={(p,l) for p,l in product([0,1],repeat=2) if (p or l)}
    assert prior==inverse and prior-sufficient=={(0,0)}
    repeat=[observe(s,len(s)) for s in cases]
    assert [len(r['online']) for r in repeat]==[13,13,14,13]
    # A separate controlled task. "可能" doesn't assert that P excludes L.
    # k is a Unicode-character count, not a token index.
    pre='确认暂停就'
    words=['一定','必然','可能','也许']
    variants=[pre+w+'无法上榜。' for w in words]
    res=[observe(s,len(pre)) for s in variants]
    assert len(set(tuple(x['online']) for x in res))==1
    assert [len(x['kept']) for x in res]==[2,3,2,3]
    def scores(indices,mode):
        groups=defaultdict(list)
        for i in indices: groups[tuple(res[i][mode])].append(i<2)
        return sum(max(z.count(True),z.count(False)) for z in groups.values())
    pairs=list(product(range(2),range(2,4)))
    bypair=[[words[i],words[j],scores([i,j],'online'),scores([i,j],'kept')] for i,j in pairs]
    assert [row[-1] for row in bypair]==[1,2,2,1] and scores(range(4),'kept')==2
    # For each prefix, all completions with the same characters must agree.
    def unequal(mode,k):
        seen={}
        for s in variants:
            key=s[:k]
            val=observe(s,k)[mode]
            if seen.setdefault(key,val)!=val: return True
        return False
    leaks={mode:[k for k in range(len(variants[0])+1) if unequal(mode,k)] for mode in ['kept','online']}
    assert leaks=={'kept':[5],'online':[]}
    return dict(tokenizer=digest,original=raw,rephrased=repeat,pre=pre,
        variants=res,correct_online_then_kept=bypair,all_four_kept=scores(range(4),'kept'),different=leaks)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']): raise SystemExit('make | check')
    out=solve()
    path=HERE/'中文切口.json'
    raw=json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n'
    if sys.argv[1]=='make':
        with path.open('x',encoding='utf8',newline='\n') as f: f.write(raw)
    if raw!=path.read_text(encoding='utf8'): raise SystemExit('mismatch')
    print(out['correct_online_then_kept'],out['different'])
