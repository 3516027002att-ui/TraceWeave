"""Independent replay by hitting differences, with cache by entire variation structure."""
from check_roles import HERE, read, verify
from itertools import permutations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse, json


def bits(mask):
    while mask:
        yield mask & -mask
        mask &= mask-1


def grade(rows, group):
    everything = sum(group)
    def loss(selection):
        mismatch = 0
        for d,r in rows:
            if not d & selection:
                mismatch |= r
        return mismatch
    @lru_cache(None)
    def without(selection, i):
        elsewhere = selection & ~group[i]
        top = sum(f for f in group if f & elsewhere)
        first = 0
        for f in bits(selection & group[i]):
            first |= loss(selection ^ f)
        return [first,loss(elsewhere),loss(top),loss(everything ^ group[i])]

    answers = []
    for q in range(16):
        if loss(everything) & q:
            answers.append(None)
            continue
        minimal={0}
        for support in {d for d,r in rows if r & q}:
            choices={t|b for t in minimal for b in bits(support)}
            minimal={c for c in choices if not any(d!=c and c&d==d for d in choices)}
        out=[len(minimal)]
        for i,field in enumerate(group):
            result=[0]*4
            for subset in minimal:
                if subset & field:
                    for j,a in enumerate(without(subset,i)):
                        result[j] |= a&q
            out.append(result)
        answers.append(out)
    return answers


@lru_cache(maxsize=12000)
def compute(rows, width):
    cells=tuple(((1<<width)-1)<<(width*k) for k in range(3))
    ret=grade(rows,cells)
    full=tuple((sum(1<<k for k,c in enumerate(cells) if diff&c),r) for diff,r in rows)
    return ret,grade(full,(1,2,4))


def signature(x,y,mode,representation):
    width=max(map(len,representation))
    rows=[]
    for a,b,c in permutations(range(3)):
        z=[y[a],y[b],y[c]]
        if mode and (z[0]>x[1])!=(y[0]>x[1]):continue
        # Keep the identity query independent of the displayed values.
        r=(int((z[2]>x[0])!=(y[2]>x[0]))+2*int((z[0]>x[0])!=(y[0]>x[0]))+
           4*int((z[2]>x[1])!=(y[2]>x[1]))+8*int(b!=1))
        diff=0
        for i,j in enumerate((a,b,c)):
            src=representation[i]
            dst=representation[j]
            for t in range(1,width+1):
                left=src[-t] if t<=len(src) else None
                right=dst[-t] if t<=len(dst) else None
                if left!=right:diff |= 1<<(i*width+t-1)
        rows.append((diff,r))
    return tuple(rows),width


def per_entry(path):
    # Stream one top-level key at a time to limit memory on a shared machine.
    text=path.read_text(encoding="utf8")
    decoder=json.JSONDecoder()
    def skip(start,symbol):
        while text[start].isspace(): start+=1
        assert text[start]==symbol
        start+=1
        while start<len(text) and text[start].isspace():start+=1
        return start
    start=skip(0,'{')
    for it in range(6):
        if it:start=skip(start,',')
        key,sep=decoder.raw_decode(text,start)
        value,start=decoder.raw_decode(text,skip(sep,':'))
        yield key,value
        del value
    assert skip(start,'}')==len(text)


def main():
    verify("补全前.json")
    verify("补全封存.json")
    spec=read("inputs.json")
    enc=read("encoding.json")
    result={}
    for typ,received in per_entry(HERE/"补全/fine.json"):
        assert typ not in result and typ in enc
        summary=Counter()
        records=iter(received)
        show={}
        changed=set()
        for k,e,v in spec:
            for ids in permutations(range(len(e)),3):
                x=[e[i] for i in ids]
                y=[v[i] for i in ids]
                rep=[enc[typ][str(t)] for t in y]
                for b in (0,1):
                    cur=next(records)
                    assert cur[:3]==[k,list(ids),b]
                    actual,field=compute(*signature(x,y,b,rep))
                    assert cur[3]==actual,(typ,cur,actual)
                    summary["triples"]+=1
                    for q,packet in enumerate(actual):
                        if packet is None:
                            assert field[q] is None and q&8 and (y[1]==y[0] or y[1]==y[2])
                            summary["underidentified"]+=1
                            continue
                        summary["solved"]+=1
                        for i,(single,together,restored,all_other) in enumerate(packet[1:]):
                            direct=field[q][i+1]
                            assert len(set(direct[:3]))==1 and restored==direct[0]
                            assert (single & ~together)==(restored & ~together)==(all_other & ~restored)==0
                            summary["tests"]+=q.bit_count()
                            for mode,t in [
                                ("block",restored),
                                ("single_extra",single&~restored),
                                ("single_missing",restored&~single),
                                ("partners",together&~restored),
                                ("whole_extra",together&~single),
                                ("all_lost",restored&~all_other),
                            ]:
                                summary[mode]+=t.bit_count()
                                if t and mode!="block":
                                    show.setdefault(mode,[k,list(ids),b,q,i,t])
                                    if mode=="partners":changed.add(k)
        assert next(records,None) is None and summary["triples"]==5292
        assert summary["underidentified"]==136*2*8
        summary["groups_with_partner_effect"]=len(changed)
        print(typ,dict(summary))
        result[typ]=dict(summary=dict(summary),first=show)
        del received
    assert set(result)==set(enc)
    return result


if __name__=="__main__":
    assert __debug__
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group()
    g.add_argument("--out",type=Path)
    g.add_argument("--check",type=Path)
    opts=a.parse_args()
    result=main()
    if opts.out:
        with opts.out.open("x",encoding="utf8") as f:json.dump(result,f,ensure_ascii=False,indent=1)
    if opts.check:
        assert json.loads(opts.check.read_bytes())==result
