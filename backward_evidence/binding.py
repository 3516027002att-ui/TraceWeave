"""Paired tests of whether a later source token can select an earlier report.
The world generator and string segmentation have separate implementations.
All model fitting is over training examples. Tests use fresh entities and templates.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from collections import Counter,defaultdict
from hashlib import sha256
import re, json, random
from itertools import product
from worlds import PHRASES,ENTITIES,TEMPLATE
import numpy as np

POL={
 'train':[('已确认','待确认'),('已经证实','尚未证实'),('已经核实','有待核实'),
          ('认定属实','仍需查证'),('确认无误','暂未确认'),('核查通过','仍在核查')],
 'new':[('现已核准','目前待核准'),('予以确认','暂不确认'),('已查证属实','尚待查证'),
        ('可以确定','无法确定')],
 'challenge':[('核查已告完成并确认属实','核查仍未完成，结论待定'.replace('，','')),
              ('并非尚待核实','并非已核实'),('已予采信','保留意见'),('属实无疑','仍存疑问')]
}
SOURCES={'train':'春夏秋冬金银风雨云水火木山海天星','new':'文理松竹梅兰江河日月茶花飞雪光明'}
SELECT={'train':['以{}组为准','听取{}组的最终结论','采纳{}组的判断','按{}组的结论处理'],
        'new':['最终依据{}组的意见','决定采用{}组的结果','本条由{}组定夺'],
        'other':['忽略{}组，以另一组为准','舍弃{}组的意见，采纳另一组的判断','排除{}组，听另一组的']}
SIZES={'train':256,'dev':64,'iid':96,'names':96,'style':96,'both':96,'other':96,'challenge':96}
ORDER=tuple(product(range(2),range(2),range(2)))  # first status, second status, selected source index
@dataclass(frozen=True)
class Example:
    split:str
    gid:int
    text:str
    bits:tuple[int,int]
    selected:int
    y:int
    family:tuple[int,int]
    offsets:tuple[int,...]
    reports:tuple[str,str]
    keys:tuple[str,str]
    target:str
    decision:str
    def functional(self):
        return (self.keys.index(self.target)^int('另一组' in self.decision))

def parse(text):
    """Only punctuation, mention type 组 and clause order. No status or gold labels."""
    parts=text.rstrip('。').split('，')
    assert len(parts) in (4,5)
    s1,s2=parts[1:3]
    assert s1[1]==s2[1]=='组'
    decision='，'.join(parts[3:])
    target,=re.findall(r'([^一])组',decision)
    i=len(parts[0])+1
    j=i+len(s1)+1
    z=j+len(s2)+1+decision.index(target+'组')
    return ((i,j,z,j-1,j+len(s2),len(text)-1),(s1[2:],s2[2:]),(s1[0],s2[0]),target,decision)

def generate(seed=782011):
    rng=random.Random(seed)
    examples=[]
    used=set()
    for split,count in SIZES.items():
        names=split in ('names','both','other','challenge')
        style=split in ('style','both','other','challenge')
        pol='challenge' if split=='challenge' else 'new' if style else 'train'
        ent=ENTITIES['new' if names else 'seen']
        src=SOURCES['new' if names else 'train']
        kinds=TEMPLATE['new' if style else 'seen']
        choices=SELECT['other' if split=='other' else 'new' if style else 'train']
        group=0
        while group<count:
            task=rng.randrange(2)
            proposition=rng.choice(kinds[task]).format(rng.choice(ent[task]),rng.choice(ent[task+1]))
            a,b=rng.sample(src,2)
            decision=rng.choice(choices)
            family=tuple(rng.randrange(len(POL[pol])) for _ in range(2))
            key=(proposition,a,b,decision,family,pol)
            # Prevent any common skeleton with the same actor pair across train and test.
            canon=(proposition,*sorted((a,b)))
            if canon in used:continue
            used.add(canon)
            variants=[]
            for u,v,selected in ORDER:
                source=(a,b)[selected^int(split=='other')]
                sig1=POL[pol][family[0]][1-u]
                sig2=POL[pol][family[1]][1-v]
                text=f'{proposition}，{a}组{sig1}，{b}组{sig2}，{decision.format(source)}。'
                r=Example(split,group,text,(u,v),selected,(u,v)[selected],family,*parse(text))
                assert r.functional()==selected and r.keys[selected]==(a,b)[selected]
                assert r.reports==(sig1,sig2)
                variants.append(r)
            for s,t in zip(variants[::2],variants[1::2]):
                assert [i for i,(a,b) in enumerate(zip(s.text,t.text)) if a!=b]==[s.offsets[2]]
                assert (s.y!=t.y)==(s.bits[0]!=s.bits[1])
            examples.extend(variants)
            group+=1
    assert len(set(x.text for x in examples))==len(examples)
    return examples

def fingerprint(examples):
    return sha256('\n'.join(x.text for x in examples).encode('utf8')).hexdigest()

def encode(arch,tok,rows):
    encs=tok.encode_batch([c.text for c in rows],add_special_tokens=arch!='dec')
    out=[]
    for r,e in zip(rows,encs):
        pos=[]
        for off in r.offsets:
            matches=[i for i,(a,b) in enumerate(e.offsets) if a<=off<b]
            assert matches
            pos.append(matches[-1])
        out.append((e.ids,pos))
    one=[]
    for (a,p),(b,q) in zip(out[::2],out[1::2]):
        one.append(int(len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1 and p==q and a[p[2]]!=b[q[2]]))
    return out,np.asarray(one)

def extract(arch,batch=48):
    from features import tokenizer,load,CACHE,OUT,LAYERS,collate,run_anchors,torch,transformers
    import time
    rows=generate()
    tok=tokenizer(arch)
    encs,one=encode(arch,tok,rows)
    print('paired condition',arch,len(rows),one.mean(),max(len(e[0]) for e in encs),flush=True)
    transformers.logging.set_verbosity_error()
    base,mods=load(arch)
    L=LAYERS[arch]
    CACHE.mkdir(parents=True,exist_ok=True)
    arr=np.lib.format.open_memmap(CACHE/f'bind_{arch}.npy',mode='w+',dtype=np.float16,
          shape=(len(L),len(rows),6,base.config.hidden_size))
    # Keep pairs together and pad them identically even when tokenization differs.
    pairs=sorted(range(0,len(rows),2),key=lambda z:max(len(encs[z][0]),len(encs[z+1][0])))
    order=[k for i in pairs for k in (i,i+1)]
    start=time.perf_counter()
    diff=[]
    with torch.inference_mode():
        for i in range(0,len(order),batch):
            ii=order[i:i+batch]
            x=collate(encs,ii,4)
            h=run_anchors(base,mods,L,x).float()
            assert torch.isfinite(h).all()
            arr[:,ii]=h.half().cpu().numpy()
            if i%(batch*40)==0:print(arch,i,len(order),round(time.perf_counter()-start,2),flush=True)
    arr.flush()
    for index,l in enumerate(L):
        before=arr[index,::2,3:5].astype(np.float32)
        after=arr[index,1::2,3:5].astype(np.float32)
        d=np.max(np.abs(after-before),axis=(1,2))
        diff.append(float((d[one>0]>0).mean()))
    bounds=np.cumsum([0]+[4*n for n in SIZES.values()])
    result={'arch':arch,'layers':L,'rows':len(rows),'data_hash':fingerprint(rows),
        'one_token_pairs':int(one.sum()),'all_pairs':len(one),'one_token_by_split':{k:int(one[a:b].sum()) for k,a,b in zip(SIZES,bounds,bounds[1:])},
        'earlier_report_anchors_changed_on_one_token_pairs':diff,'elapsed_s':time.perf_counter()-start}
    (OUT/f'bind_{arch}_features.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result,flush=True)
if __name__=='__main__':
    import sys
    examples=generate()
    print(fingerprint(examples),len(examples),examples[2],examples[-1],flush=True)
    if len(sys.argv)>1:
        import gc, torch
        torch.set_num_threads(3)
        for arch in sys.argv[1:]:
            extract(arch)
            gc.collect()
            torch.cuda.empty_cache()
