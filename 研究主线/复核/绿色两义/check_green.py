"""Independently read what the question and caption say and verify the preregistered diagnostics."""
import sys,os,math,re,json,hashlib,argparse
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
from make import HERE, make, excerpt
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path[:0]=[str(HERE.parent), str(HERE.parent/'三项复查')]
from four_readers import FOLDERS,HASH
import numpy as np
from tokenizers import Tokenizer
from check_three import effect
E=1e-4
IDX=[0,1,2,4,5,6]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def parse(r):
    s=r['body']; defs=[]; letters={}
    for m in re.finditer(r'Panel \((.)\) (.*?)(?= Panel \(|$)',s):
        label='panel ('+m[1]+')'
        topic='heavy precipitation' if 'heavy precipitation' in m[2] else 'agricultural and ecological drought'
        assert topic in m[2] and label not in letters
        letters[label]=topic
        # Bind to the preceding colour in this panel; the second may occur in the same sentence.
        for match in re.finditer(r'(?i)(green|yellow) hexagons indicate regions where there is at least medium confidence in an observed (increase|decrease)',m[2]):
            loc=match.start(2)+m.start(2)
            defs.append((topic,match[1].lower(),int(match[2]=='increase'),loc))
    assert len(defs)==len(set(d[:2] for d in defs))==3 and len(letters)==2
    assert ''.join(str(d[2]) for d in sorted(defs,key=lambda e:e[0]!='heavy precipitation'))==r['id'][1:]
    questions=[];answers=[];names=[]
    for msg in r['prompts']:
        assert msg.startswith(s+'\n')
        who,clr=re.fullmatch(r'According to the text, for (.*?), (green|yellow) hexagons indicate an observed',msg[len(s)+1:]).groups()
        topic=letters.get(who,who)
        assert topic in letters.values()
        opt=[i for i,d in enumerate(defs) if d[:2]==(topic,clr)]
        assert len(opt)<2
        questions.append((topic,clr));names.append(who)
        answers.append(opt[0] if opt else -1)
    assert len(questions)==8 and questions[:4]==questions[4:] and set(answers[:3])=={0,1,2} and answers[3]==-1
    return defs,questions,answers,names


def originals(src):
    for m in ['执行封存','首次执行前']:
        for f,h in read(HERE/(m+'.json'))['files'].items():
            assert sha(HERE/f)==h,f
    assert make(src)==(HERE/'inputs.json').read_bytes()
    original=excerpt(src/'WGI.pdf'); rows=read(HERE/'inputs.json')
    assert [r['id'] for r in rows if r['body']==original]==['0110']
    assert len(rows)==64 and len({r['body'] for r in rows})==64
    # Geometric check only for the source document.
    cg=read(HERE.parent/'气候图例'/'核对.json')['WGI']
    assert cg['legend']['b+']['rgb']==cg['legend']['c-']['rgb']
    assert [cg['legend'][k]['count'] for k in ['b+','c-','c+']]==[19,1,12]
    groups=[]
    for i in '01234567':
        group=[]
        for r in rows:
            if not r['id'].startswith(i):continue
            defs,q,t,names=parse(r)
            group.append((r,defs,q,t,names))
        assert len(group)==8 and len({tuple(d[2] for d in b) for _,b,*rest in group})==8
        assert all(row[2:]==group[0][2:] for row in group)
        groups.append(group)
    return groups


def batch(key,g,rows,tk,fp):
    path=HERE/'执行'/key/str(g); meta=read(path.with_suffix('.json'))
    m=meta['meta']; ans=meta['answers']
    af=path.with_suffix('.npz')
    layers=[0,1,16,32] if key=='smol' else [0,1,12,24]
    for i,v in dict(weight=HASH[key],revision=FOLDERS[key],script=sha(HERE/'runner.py'),
                    arrays=sha(af),input=sha(HERE/'inputs.json'),key=key,g=str(g),
                    layers=layers,core=sha(HERE.parent/'four_readers.py'),
                    config=sha(fp/'config.json'),tokenizer=sha(fp/'tokenizer.json')).items():assert m[i]==v,(i,v)
    assert 0<m['peak']<=550*2**20 and m['available']>=650 and len(ans)==64
    prefixes={};endpoints=[]; prompts=[]; locs=[]; scores=[];total=0
    for h,(r,d,q,t,_) in enumerate(rows):
        body=tk.encode(r['body'],add_special_tokens=False)
        assert tk.decode(body.ids,skip_special_tokens=False)==r['body']
        pos=[]
        for _,_,v,i in d:
            word=['decrease','increase'][v]
            assert r['body'][i:i+len(word)]==word
            [k]=[a for a,(u,b) in enumerate(body.offsets) if u<i+len(word) and i<b]
            assert tk.decode([body.ids[k]])==' '+word
            pos.append(k)
        locs.append(pos)
        for j,s in enumerate([r['body']]+r['prompts']):
            x=tk.encode(s,add_special_tokens=False)
            assert tk.decode(x.ids,skip_special_tokens=False)==s
            slot=h*9+j
            assert m['output_ids'][slot]==x.ids[-1] and m['output_pos'][slot]+1==len(x.ids)
            parent=-1
            for token in x.ids:
                parent=prefixes.setdefault((parent,token),len(prefixes))
            endpoints.append(parent)
            if j==0:continue
            total+=len(x.ids)
            assert x.ids[:len(body.ids)]==(tk.encode(r['body']+'\n',add_special_tokens=False).ids if key=='bloom' else body.ids)
            if key=='bloom':assert x.ids[:len(body.ids)-1]==body.ids[:-1]
            rec=ans[h*8+j-1]
            assert (rec['row'],rec['col'],rec['length'])==(r['id'],j-1,len(x.ids))
            for ext,ids,lp in zip([' decrease',' increase'],rec['ids'],rec['logp'],strict=True):
                assert tk.encode(s+ext,add_special_tokens=False).ids==x.ids+ids
                assert len(ids)==len(lp)==1 and all(a<=0 and math.isfinite(a) for a in lp)
            assert sum(rec['logp'][1])-sum(rec['logp'][0])==rec['difference']
            scores.append(rec['difference']);prompts.append(x.ids)
    assert endpoints==m['obs'] and len(prefixes)==m['count'] and m['raw']==total
    assert len({tuple(t) for t in locs})==1
    bits=[tuple(i[2] for i in v) for _,v,*rest in rows]
    assert len(set(bits))==8
    # Verify each native-token edit in all queries.
    for a,b in enumerate(bits):
        for i in range(3):
            if b[i]:continue
            z=bits.index(b[:i]+(1,)+b[i+1:])
            for j in range(8):
                assert [w for w,(u,v) in enumerate(zip(prompts[a*8+j],prompts[z*8+j],strict=True)) if u!=v]==[locs[a][i]]
    arrays={}
    with np.load(af,allow_pickle=False) as f:
        assert list(f)==list(map(str,layers))+['attention']
        for k in list(f)[:-1]:
            x=f[k];assert list(x.shape)==m['shape'] and x.dtype==np.float32 and np.isfinite(x).all()
            arrays[k]=x.reshape(8,9,-1)
        assert np.all(arrays['0'][:,1:]==arrays['0'][0,1]) and np.all(arrays['0'][:,0]==arrays['0'][0,0])
        att=f['attention'].astype(float)
        assert att.shape==(64,{'smol':15,'bloom':16}.get(key,8),len(body.ids)) and np.isfinite(att).all()
        assert att.min()>=0 and np.max(att.sum(axis=-1))<1.00001
        att=att.mean(axis=1).reshape(8,8,-1)
    s=np.asarray(scores).reshape(8,8)
    arrays['s']=s[:,:,None]
    return arrays,att,locs[0],bits,m


def norm(d):
    den=d.sum(axis=-1,keepdims=True)
    return np.divide(d,den,out=np.zeros_like(d),where=den>1e-12)


def rank(v,k):
    return int(np.sum(v>=v[k]-1e-8))


def group_stats(h):
    # [groups,6] Boolean.
    h=np.asarray(h,bool)
    assert h.shape==(8,6)
    x=h.reshape(8,2,3)
    return dict(hit=int(h.sum()),letter=int(h[:,:3].sum()),topic=int(h[:,3:].sum()),
                sameColor=int(x[:,:,:2].all(axis=2).sum()),samePanel=int(x[:,:,1:].all(axis=2).sum()),
                complete=int(h.all(axis=1).sum()))


def direct_stats(h):
    h=np.asarray(h,bool)
    assert h.shape==(8,8,6)
    return dict(hit=int(h.sum()),letter=int(h[:,:,:3].sum()),topic=int(h[:,:,3:].sum()),
                complete8=int(h.all(axis=1).sum()),complete48=int(h.all(axis=(1,2)).sum()),
                original=int(h[0,6].sum()),perSlot=h.sum(axis=(0,1)).tolist())


def model(key,groups):
    root=(Path.home()/'.cache/huggingface/hub' if key=='dec' else Path('D:/model/OpenO1'))/FOLDERS[key]
    tk=Tokenizer.from_file(str(root/'tokenizer.json'))
    hits=defaultdict(list); detail=[]; direct=defaultdict(list)
    unknown=Counter();resources=[]
    for g,rows in enumerate(groups):
        arrays,att,loc,bits,m=batch(key,g,rows,tk,root)
        resources.append({k:m[k] for k in ['available','peak','count','raw','seconds','weight_bytes']})
        a,b,q,t,names=rows[0];truth=[t[i] for i in IDX]
        record=dict(g=g,t=truth,loc=loc,roles=[list(x[:2]) for x in b],
                    questions=[list(x) for x in q],sens={},ranks={})
        for layer,value in arrays.items():
            D=effect(value,bits)
            if layer=='0':assert not D.any()
            P=norm(D)
            record['sens'][layer]=P.tolist()
            h=P if layer=='s' else P[1:]
            hits[layer].append([h[j,t[j]]>max(np.delete(h[j],t[j]))+E for j in IDX])
        v=arrays['s'][:,:,0]
        yy=np.array(bits)[:,truth]
        direct['s'].append((2*yy-1)*v[:,IDX]>E)
        for u in v[:,[3,7]].flat:
            unknown['+' if u>E else '-' if u<-E else '?']+=1
        record['scores']=v.tolist(); record['truth']=yy.tolist()
        center=att.reshape(8,2,4,-1)
        center=(center-center.mean(axis=2,keepdims=True)).reshape(att.shape)
        for kind,readout in [('single',att),('center',center)]:
            ranks=[[[rank(row[j],loc[t[j]]),rank(row[j,loc],t[j])] for j in IDX] for row in readout]
            record['ranks'][kind]=ranks
            direct[kind+'3'].append(np.array(ranks)[:,:,0]<=3)
            direct[kind+'1of3'].append(np.array(ranks)[:,:,1]==1)
        for label in ('first','last','color','panel','both'):
            guesses=[]
            for j in IDX:
                ix=next(i for i,d in enumerate(b)
                        if (label!='last' or i==2) and (label not in ('color','both') or q[j][1]==d[1])
                        and (label not in ('panel','both') or q[j][0]==d[0]))
                guesses.append(ix)
            hits[label].append(np.array(guesses)==truth)
            direct[label].append(np.array(bits)[:,guesses]==yy)
        detail.append(record)
    ans=dict(position={k:group_stats(a) for k,a in hits.items()},
             single={k:direct_stats(a) for k,a in direct.items()},unknown=dict(unknown),
             details=detail,resources=resources)
    assert ans['position']['both']['complete']==ans['single']['both']['complete48']==8
    assert all((ans['single'][k]['hit']==192+4*ans['position'][k]['hit']) for k in ('first','last','color','panel','both'))
    print(key,ans['position']['16' if key=='smol' else '12'])
    print('direct',ans['single']['s'],'unknown',unknown)
    print('attention',[ans['single'][k]['hit'] for k in ('single3','single1of3','center3','center1of3')])
    return ans


if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path)
    x=ap.add_mutually_exclusive_group();x.add_argument('--out',type=Path);x.add_argument('--check',type=Path)
    a=ap.parse_args(); groups=originals(a.folder)
    obj={k:model(k,groups) for k in ['dec','qwen','bloom','smol']}
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1,allow_nan=False)
    if a.check:assert read(a.check)==obj
