"""Fixed-character-multiset source binding. Independent logical worlds and surface indexing.
Four binary axes: vote of first listed party, disposition of first mentioned party
in the ruling, whether its order is swapped, and naming order. All 16 are rendered.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from itertools import product
import random, re, hashlib, json, tempfile
import numpy as np

OUT=Path(__file__).resolve().parent
CACHE=Path(tempfile.gettempdir())/'openo1-evidence-181217'
HUBS=('风雨金银星云山海春夏秋冬水火松竹','文理兰梅日月茶雪海波明光江河石林'.replace('海','玉'))
# Phrases are automatically labeled by the polarity of the formal production rule.
VOTES=(
 [('{}组赞成','{}组反对'),('{}组投赞成票','{}组投反对票'),('{}组建议通过','{}组建议驳回'),
  ('{}组支持','{}组不支持'),('{}组认可','{}组不认可'),('{}组同意','{}组不同意'),
  ('{}组认为应当批准','{}组认为应当否决'),('{}组主张准许','{}组主张禁止')],
 [('{}组表示赞同','{}组表示反对'),('{}组建议准予执行','{}组建议不予执行'),
  ('{}组允许实施','{}组拒绝实施'),('{}组表态支持','{}组表态抵制')],
 [('{}组并不反对','{}组并不赞成'),('{}组并非不支持','{}组并非支持'),
  ('{}组否认曾投反对票','{}组否认曾投资成票'.replace('资','赞')),('{}组反对否决','{}组反对批准')]
)
# In the stress split, voting is binary, with no abstention under the toy semantics.
RULES=(
 [('采纳{}组的意见','忽略{}组的意见'),('保留{}组的判断','舍弃{}组的判断'),
  ('接受{}组的建议','拒绝{}组的建议'),('采用{}组的意见','不采用{}组的意见'),
  ('以{}组为准','不以{}组为准'),('听从{}组','不听从{}组'),
  ('依据{}组的结论','排除{}组的结论'),('遵循{}组的意见','驳回{}组的意见')],
 [('采信{}组的说法','驳回{}组的说法'),('按{}组的意见办理','不按{}组的意见办理'),
  ('采用{}组的主张','排除{}组的主张'),('听取并遵照{}组意见','搁置{}组意见')],
 [('并未忽略{}组','并未采纳{}组'),('不能不听{}组','不能听从{}组'),
  ('不排除而采信{}组','不采信而排除{}组'),('拒绝舍弃{}组的意见','拒绝接受{}组的意见')]
)
# Choose sizes and sampling classes BEFORE scoring. All label distributions are identical.
# Three test sets are held apart from validation, including a stress-only cohort.
SPLITS={'train':(96,0,0),'dev':(32,0,0),'names':(48,1,0),'paraphrase':(64,1,1),'scope':(64,1,2)}
AXES=tuple(product(range(2),repeat=4))
LAYERS={'tiny':[0,1,2],'mac':[0,1,2,3,4,6,8,10,12],'dec':[0,1,2,4,8,12,16,20,24],
        'qwen7':[0,1,2,4,6,8,10,12,14]}
@dataclass(frozen=True)
class Case:
    split:str
    group:int
    axes:tuple[int,int,int,int]
    text:str
    positions:tuple[int,int,int,int]
    keys:tuple[str,str,str,str]
    candidates:tuple[str,str,str,str]
    source:str
    y:int
    template:tuple[int,int]
def parse(text):
    parts=tuple(re.split('[，。]',text)[:-1])
    assert len(parts)==4
    keys=[]
    positions=[]
    end=-1
    for s in parts:
        k,=re.findall('(.)组',s)
        keys.append(k)
        end+=len(s)+1
        positions.append(end)
    return tuple(positions),tuple(keys),parts
def generate(seed=332918):
    rng=random.Random(seed)
    rows=[]
    used=set()
    assert not set(HUBS[0])&set(HUBS[1])
    for split,(n,hh,mode) in SPLITS.items():
        ids=0
        while ids<n:
            names=tuple(sorted(rng.sample(HUBS[hh],2)))
            i=rng.randrange(len(VOTES[mode]))
            j=rng.randrange(len(RULES[mode]))
            key=(names,mode,i,j)
            if key in used:continue
            used.add(key)
            subj=VOTES[mode][i]
            action=RULES[mode][j]
            cluster=[]
            for vote,accept,rev,flip in AXES:
                x,y=names[flip],names[1-flip]
                a,b=(y,x) if rev else (x,y)
                votes={x:vote,y:1-vote}
                src=a if accept else b
                label=votes[src]
                text=(subj[1-vote].format(x)+'，'+subj[vote].format(y)+'。'+
                      action[1-accept].format(a)+'，'+action[accept].format(b)+'。')
                positions,keys,parts=parse(text)
                assert keys==(x,y,a,b)
                assert label==(1^vote^accept^rev)
                cluster.append(Case(split,ids,(vote,accept,rev,flip),text,positions,keys,parts,src,label,(i,j)))
            assert len({r.text for r in cluster})==16
            assert all(Counter(r.text)==Counter(cluster[0].text) for r in cluster)
            assert sum(r.y for r in cluster)==8
            rows.extend(cluster)
            ids+=1
    assert len(set(r.text for r in rows))==len(rows)
    return rows

def digest(rows):return hashlib.sha256('\n'.join(r.text for r in rows).encode('utf8')).hexdigest()

def encode(tok,arch,rows):
    encs=tok.encode_batch([c.text for c in rows],add_special_tokens=arch in ('tiny','mac'))
    out=[]
    for r,e in zip(rows,encs):
        positions=[max(i for i,(a,b) in enumerate(e.offsets) if a<=pos<b) for pos in r.positions]
        assert all(e.offsets[k][1]==i+1 for k,i in zip(positions,r.positions))
        assert len(positions)==4 and len(set(positions))==4
        out.append((e.ids,positions))
    return out

def extract(a,batch=64):
    from features import load,tokenizer,torch,transformers,collate,run_anchors
    import time
    rows=generate()
    encs=encode(tokenizer(a),a,rows)
    transformers.logging.set_verbosity_error()
    base,mods=load(a)
    L=LAYERS[a]
    print('Scope',a,len(rows),max(len(e[0]) for e in encs),flush=True)
    arr=np.lib.format.open_memmap(CACHE/f'scope_{a}.npy',mode='w+',dtype=np.float16,shape=(len(L),len(rows),4,base.config.hidden_size))
    start=time.perf_counter()
    order=sorted(range(len(rows)),key=lambda i:len(encs[i][0]))
    with torch.inference_mode():
        for k in range(0,len(order),batch):
            ix=order[k:k+batch]
            b=collate(encs,ix,2)
            hid=run_anchors(base,mods,L,b).float()
            assert torch.isfinite(hid).all()
            arr[:,ix]=hid.half().cpu().numpy()
    arr.flush()
    meta={'arch':a,'shape':arr.shape,'data_hash':digest(rows),'elapsed_s':time.perf_counter()-start,'layers':L}
    (OUT/f'scope_{a}_features.json').write_text(json.dumps(meta,indent=1)+'\n',encoding='utf8')
    print(meta,flush=True)
if __name__=='__main__':
    import sys,gc
    rows=generate()
    print(digest(rows),len(rows),rows[0],rows[-1],flush=True)
    if len(sys.argv)>1:
        import torch
        torch.set_num_threads(3)
        for arch in sys.argv[1:]:
            extract(arch)
            gc.collect()
            torch.cuda.empty_cache()
