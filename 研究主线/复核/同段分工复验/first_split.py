"""Post hoc check of the two known L12 prefix conflicts. No new model call."""
from pathlib import Path
import hashlib,json,math,csv
from tokenizers import Tokenizer
import numpy as np
import cue_job

def read(p):return json.loads(p.read_bytes())
def unit(data):
    v=np.sum(data,axis=0,dtype=np.float64)
    return v/math.sqrt(v@v)
def run():
    d=Path(__file__).resolve().parent
    p=d/'停读分歧复核.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='9401ce9676eb5162f8f02583668767251cbee5002977a59ddaacf05c03c49fc4'
    groups=read(p)['results']['all.h12.2']['modes'][3]['examples']
    src=cue_job.inputs()
    pack=read(src['pack.json'])
    tk=Tokenizer.from_file(str(src['tokenizer.json']))
    tk.no_truncation()
    tk.no_padding()
    off=read(src['tap.json'])['offsets']
    f=np.memmap(src['qwen-h12.bin'],dtype='<f4',mode='r').reshape(-1,1024)
    assert len(f)==off[-1]
    starts={}
    cur=0
    for doc,v in pack.items():
        starts[doc]=cur
        cur+=len(v['p'])+len(v['f'])
    with (d/'三套段号.tsv').open(encoding='utf8')as r:marks=list(csv.DictReader(r,delimiter='\t'))
    for name,h in [('原件逐处.json','da86482c9098099181c5ad54e99301327eb0d9b360eb36d8a4ca2b9d69116130'),
                   ('三套段号.tsv','d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141'),
                   ('后读地址程序1/output/cues.json','75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6')]:
        assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h
    objects=read(d/'原件逐处.json')
    raw=read(d/'后读地址程序1/output/cues.json')
    for ids,left,right in groups:
        decisions={}
        ref=marks[ids[0]]['doc']
        doc=pack[ref]
        first=starts[ref]+len(doc['p'])
        titles=np.stack([unit(f[off[t]:off[t+1]])for t in range(first,first+len(doc['f']))])
        for i in ids:
            row=marks[i]
            assert row['doc']==ref
            index=int(row['p'])
            text=doc['p'][index]
            tokens=tk.encode(text,add_special_tokens=False)
            seq=tokens.ids
            b=raw[i][3]
            assert raw[i][4]>=b+4 and len(seq)==off[starts[ref]+index+1]-off[starts[ref]+index]
            start=off[starts[ref]+index]
            history=[]
            for a in range(1,5):
                end=b+a
                frag=text[:tokens.offsets[end-1][1]]
                assert tk.encode(frag,add_special_tokens=False).ids==seq[:end]
                scores=titles@unit(f[start+max(end-24,0):start+end])
                if a in (1,4):
                    old=raw[i][5][1 if a==1 else 2][4]
                    assert np.max(abs(scores-old))<1e-12
                top=np.flatnonzero(scores.max()-scores<=1e-8).tolist()
                history.append((tuple(seq[:end]),frag,top))
            decisions[i]=history
        for a in range(4):
            cases={i:decisions[i][a]for i in ids}
            clashes=[(i,j)for i in left for j in right if cases[i][0]==cases[j][0]]
            hits=[i for i in ids if cases[i][2]==[int(marks[i]['col'])]]
            print(ref,a+1,len(set(x[0]for x in cases.values())),clashes,hits)
        if ref=='d04':
            assert [(i,decisions[i][2][2]) for i in ids]==[(140,[9]),(141,[8]),(147,[9]),(148,[9]),(149,[9])]
            assert [objects[ref]['objects'][i]['id'].split('.')[-1] for i in (8,9)]==['t011','t008']
        elif ref=='d17':
            assert all(decisions[i][1][2]==[7] for i in ids)
            assert objects[ref]['objects'][7]['id'].endswith('.g002')
        for i in ids:
            print(i,[(x[1],[(c,objects[ref]['objects'][c]['id'].split('.')[-1])for c in x[2]]) for x in decisions[i]])

if __name__=='__main__':
    assert __debug__
    run()
