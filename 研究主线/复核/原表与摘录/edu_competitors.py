"""A fixed alternative across all five checks. No models or submitted materials."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_variants import *
from collections import Counter

def compare(row,kind):
    # Same reference assignment outside section 4. Swap its first two subheadings.
    rep=reprs(row,kind)
    wins=[]
    terms={}
    for i in (0,1,3,4,5):
        a=matrix(rep[2],rep[i])
        x,y=P[GOLD[i]][0],P[GOLD[i]][2]
        diff=a[0][x]+a[1][y]-a[0][y]-a[1][x]
        assert diff==costs(a)[REL[1][GOLD[i]]]-costs(a)[REL[3][GOLD[i]]]
        wins.append(diff)
        terms[REGIONS[i]]=dict(aligned=list(map(str,[a[0][x],a[1][y]])),
                               exchanged=list(map(str,[a[0][y],a[1][x]])),gap=str(diff))
    return dict(terms=terms,total=str(sum(wins)),decimals=list(map(fmt,wins)),
                all_strictly_against=max(wins)<0)

def trace():
    # Only compare already given units; the mapping of each statement to its
    # grammatical surface is built in and cannot be claimed as automatic discovery.
    art=article('d05')
    para=art['P102']
    part=para[:-1].split('. ')
    assert len(part)==3
    r=[part[0].split('discussion, ')[1],part[1].split('Moreover, ')[1],part[2].split('Hence, ')[1]]
    assert r[0].startswith('the flipped classroom') and r[1].endswith('English scores')
    assert 'intrinsic motivation' in r[0] and 'intrinsic motivation' in r[1]
    assert r[2]=='the flipped classroom can elevate students’ English proficiency'
    orig={role:content for role,content in zip('ABC',r)}
    # Use is made explicit in every derived case. The word inventory is identical by construction.
    frames={}
    for order in permutations('ABC'):
        one,two,last=order
        words3=[orig[one],orig[two],orig[last]]
        v='The report states that '+words3[0]+'. It also states that '+words3[1]+'. It uses both findings to argue that '+words3[2]+'.'
        frames[''.join(order)]=dict(text=v,grounds=sorted([one,two]),conclusion=last)
    def counted(s):return tuple(sorted(Counter(words(s)).items()))
    z=packets()
    def replace(v):
        r=z[:3]+[[article_s for article_s in z[3]]]+z[4:]
        r[3][2]=v
        return r
    texts=[row['text'] for row in frames.values()]
    assert len({counted(s)for s in texts})==len({len(s)for s in texts})==1
    assert len({posthoc(s)for s in texts})==1
    for kind in ('word','trigram','length'):
        xs=[edge_values(reprs(replace(v),kind))for v in texts]
        assert all(xx==xs[0]for xx in xs)
    assert Counter(v['conclusion'] for v in frames.values())=={'A':2,'B':2,'C':2}
    # Limited extraction using the explicit target, plus a surface-only shortcut for this frame.
    def explicit(text):
        tail=text.split('to argue that ')[1]
        ans,=[a for a,b in orig.items() if tail==b+'.']
        return ans
    assert all(explicit(v['text'])==v['conclusion']for v in frames.values())
    return dict(roles=orig,ordered_cases=frames,visible_char_count=len(texts[0]),
                best_symmetric=2,best_grounds_given_target=6,explicit_final_match=6,unseen=False)

def run():
    stages=dict(proposals())
    out={}
    for key in ('as_is','edit1'):
        out[key]={kind:compare(stages[key],kind) for kind in ('word','trigram')}
        for k,v in out[key].items():print(key,k,v['decimals'],float(F(v['total'])))
    assert out['edit1']['word']['all_strictly_against']
    assert not out['edit1']['trigram']['all_strictly_against']
    tr=trace()
    print('conclusion test',tr['best_symmetric'],tr['explicit_final_match'])
    return dict(base=sha((ROOT/'标题与段落对齐.json').read_bytes()),direction='original minus exchanged',
                paired=out,argument=tr)
if __name__=='__main__':execute('换接与论证.json',run)
