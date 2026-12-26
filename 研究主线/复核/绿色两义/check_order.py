"""Post-hoc: which symmetry check rejects the off-scope proposal?"""
from check_scope import *
from itertools import product


def run():
    s=read("范围核对.json");m=read("核对.json")
    out={}
    for k,v in m.items():
        proposals={}
        for d in v["details"]:
            g=d["g"]
            for j in range(8):
                vals=[i for i in range(3) if all((2*t[i]-1)*z[j]>E for t,z in zip(d['truth'],d['scores']))]
                assert len(vals)<2
                proposals[g,j]=vals[0] if vals else None
        absent={(x['g'],x['j']):x['i'] for x in s[k]['examples']}
        assert absent=={(g,j):i for (g,j),i in proposals.items() if i!=None and j%4==3}
        def classify(items):
            return Counter('none' if i==None else 'offscope' if j%4==3 else 'true' if j%4==i else 'extra' for (g,j),i in items.items())
        report={}
        for tag,dx,dy in [('base',0,0),('order',4,0),('letter',2,0),('swapColors',1,0),('ask',0,4)]:
            shared={(g,j):i if proposals[g^dx,j^dy]==i else None for (g,j),i in proposals.items()}
            report[tag]=dict(classify(shared))
        # Each of three sources is offered twice if an extra fourth relation copies one.
        # Without knowing which use is missing, all eight behavioural signs give no way to resolve the alias.
        ambiguity=[]
        for (g,j),i in absent.items():
            t=i+(4 if j>=4 else 0)
            if proposals[g,t]==i:
                assert all(z[t]*z[j]>0 for z in v['details'][g]['scores'])
                ambiguity.append([g,j,t])
        out[k]=dict(paired=report,alias=ambiguity,base=sorted([g,j,i] for (g,j),i in absent.items()))
        print(k,report,'ambiguous',len(ambiguity))
    assert out['dec']['base']==out['qwen']['base']
    return out


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();obj=run()
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
