"""Predeclared tests for a change of attitude at just one of two mentions."""
import os,sys,json,itertools,re,argparse
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
from tokenizers import Tokenizer
from make import HERE,build,S,R,I,PREFIX
from runner import folder,sha,Tree,base
EPS=1e-4
def read(p):return json.loads(p.read_bytes())
def verify(name):
    for f,h in read(HERE/name)['files'].items():assert sha(HERE/f)==h,f

def exactly(s,words):
    [one]=[k for k,w in enumerate(words) if w in s]
    return one

def parse(row):
    s=row['body']
    assert s.startswith(PREFIX)
    loc=[m.start() for m in re.finditer(r'\bIn (?:Texas|North Carolina),',s)]
    assert len(loc)==2 and loc[0]==len(PREFIX)
    subjects=[];modes=set();state=[]
    for a,b in zip(loc,[loc[1],len(s)]):
        clause=s[a:b].strip()
        fact,sep,att=clause.partition('.')
        assert sep and 'personal income' in fact and 'in earnings' in fact
        subjects.append((exactly(fact,S),exactly(fact,R),exactly(fact,I)))
        if not att:state.append(0);continue
        assert 'the reason for this state’s rank' in att
        if 'reviewer' in att:
            modes.add(1)
            assert att.startswith(' A reviewer proposed that ') and 'The report ' in att
            state.append(1 if exactly(att,['accepted','rejected'])==0 else -1)
        else:
            modes.add(0)
            assert att.startswith(' The report states that this industry was ')
            state.append(-1 if ' not ' in att else 1)
    assert len(modes)<=1 and all(set(x)=={0,1} for x in zip(*subjects))
    rowmap=tuple(2*r+i for _,r,i in subjects)
    assert sum(rowmap)==3
    index=(subjects[0][0],subjects[0][1],subjects[0][2])
    t=np.zeros((3,4),int)
    for h,pos in enumerate(rowmap):
        t[0,pos]=1
        if state[h]:t[1 if state[h]==1 else 2,pos]=1
    assert len(row['prompts'])==12
    for j,p in enumerate(row['prompts']):
        assert p.startswith(s+'\n')
        q=p[len(s)+1:]
        assert j%4==2*exactly(q,R)+exactly(q,I)
        assert j//4==exactly(q,['leading contributor','explicitly affirm','explicitly reject'])
    return index,rowmap,modes or {0,1},tuple(state),t

def data():
    verify('运行前.json')
    assert build()==(HERE/'inputs.json').read_bytes()
    rows=read(HERE/'inputs.json')
    lookup={};mapping={};targets=[];latest=[]
    for ix,row in enumerate(rows):
        idx,pair,modes,att,t=parse(row)
        assert mapping.setdefault(idx,pair)==pair
        for style in modes:
            key=(style,idx,*att)
            assert key not in lookup
            lookup[key]=ix
        targets.append(t)
        last=t.copy()
        for pos in pair:last[1:,pos]=t[1:,pair[-1]]
        latest.append(last)
    assert len(lookup)==144 and len(mapping)==8 and len(rows)==136
    t=np.array(targets)
    assert t.sum(axis=(0,2)).tolist()==[272,96,96]
    always=t.copy();always[:,1]=t[:,0];always[:,2]=0
    return rows,lookup,mapping,2*t-1,2*always-1,2*np.array(latest)-1

def load(k,rows):
    root=HERE/'执行'/k
    path=folder(k)
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    expected=dict(weight=base.HASH[k],revision=base.FOLDERS[k],core=sha(HERE.parent/'four_readers.py'),
                  script=sha(HERE/'runner.py'),input=sha(HERE/'inputs.json'),tokenizer=sha(path/'tokenizer.json'),
                  config=sha(path/'config.json'),key=k)
    vv={str(i):[] for i in ([0,1,16,32] if k=='smol' else [0,1,12,24])}
    values=[];info=[]
    assert len(list(root.glob('*.json')))==len(list(root.glob('*.npz')))==34
    for g in range(34):
        path=root/f'{g:02}'
        result=read(path.with_suffix('.json'));m=result['meta']
        assert all(m[n]==v for n,v in expected.items())
        assert m['g']==path.name and sha(path.with_suffix('.npz'))==m['arrays']
        batch=rows[4*g:4*g+4]
        tree=Tree(tok,batch,k)
        assert m['obs']==tree.observe and m['output_ids']==tree.ids[tree.observe].tolist()
        assert m['output_pos']==tree.pos[tree.observe].tolist()
        assert m['count']==len(tree.ids) and m['positions']==len(tree.targets)==48
        assert m['available']>=1200 and m['peak']<=550*2**20
        assert len(result['answers'])==48 and m['raw']==sum(z['length'] for z in result['answers'])
        for j,v in enumerate(result['answers']):
            row=batch[j//12];p=row['prompts'][j%12]
            ids=tok.encode(p,add_special_tokens=False).ids
            assert tok.decode(ids,skip_special_tokens=False)==p
            assert v['row']==row['id'] and v['col']==j%12 and v['length']==len(ids)
            for w,tail,logp in zip((' No',' Yes'),v['ids'],v['logp'],strict=True):
                assert tok.encode(p+w,add_special_tokens=False).ids==ids+tail
                assert len(tail)==len(logp)>0 and all(np.isfinite(x) and x<=0 for x in logp)
            diff=sum(v['logp'][1])-sum(v['logp'][0])
            assert v['difference']==diff
            values.append(diff)
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as vec:
            assert list(vv)==vec.files==list(map(str,m['layers']))
            for l in vv:
                h=vec[l]
                assert list(h.shape)==m['shape'] and h.dtype==np.float32 and np.isfinite(h).all()
                vv[l].append(h.reshape(4,13,-1)[:,1:].reshape(4,3,4,-1))
        info.append({n:m[n] for n in ('available','peak','weight_bytes','raw','count','seconds')})
    return np.array(values).reshape(136,3,4),{l:np.concatenate(v).astype(float) for l,v in vv.items()},info

def summary(p):
    # [direct/indirect, assignment, first/second, affirm/reject]
    x=np.asarray(p).reshape(2,8,2,2)
    y=x.all(axis=-1)
    return dict(questions=x.sum(axis=(1,2)).tolist(),positions=y.sum(axis=1).tolist(),
                per_style=y.sum(axis=(1,2)).tolist(),both_styles=int(y.all(axis=0).sum()),
                both_states=y.all(axis=2).sum(axis=1).tolist(),all=int(y.all(axis=(0,2)).sum()),
                hits=y.astype(int).tolist())

def position(score,lookup,mapping):
    scalar=score.ndim==3
    if scalar:score=score[...,None]
    local=[];direction=[];flip=[];energy=[];details=[]
    for w,idx,h in itertools.product((0,1),sorted(mapping),(0,1)):
        # Axes are target attitude, other attitude, affirmation/rejection, coordinates.
        keys=[[lookup[(w,idx,x,y) if h==0 else (w,idx,y,x)] for y in (-1,0,1)] for x in (-1,0,1)]
        pos=mapping[idx][h]
        z=score[np.asarray(keys),1:,pos]
        a=z[2]-z[0];b=z[:,2]-z[:,0]
        na=np.square(a).sum(axis=2).mean(axis=0);nb=np.square(b).sum(axis=2).mean(axis=0)
        ratio=np.divide(na-nb,na+nb,out=np.zeros_like(na),where=(na+nb)>1e-12)
        energy.append(ratio>EPS)
        det=dict(style=w,first=list(idx),which=h,pos=pos,rows=keys,square=ratio.tolist())
        if scalar:
            signed=np.array([1,-1])
            delta=(a[...,0]*signed).min(axis=0)
            nuisance=np.abs(b[...,0]).max(axis=0)
            direction.append(delta>EPS)
            local.append(delta>nuisance+EPS)
            flip.append(((z[2,...,0]*signed>EPS)&(z[0,...,0]*signed< -EPS)).all(axis=0))
            det.update(signal=delta.tolist(),other_max=nuisance.tolist())
        details.append(det)
    out=dict(energy=summary(energy),details=details)
    if scalar:out.update(located=summary(local),direction=summary(direction),flip=summary(flip))
    return out

def answers(z,t):
    assert z.shape==t.shape and np.isfinite(z).all()
    a=z*t>EPS
    written=(t[:,1]>0)|(t[:,2]>0)
    contrast=(z[:,1]-z[:,2])*t[:,1]
    assert written.sum()==192
    empty=(t[:,0]>0)&~written
    return dict(correct=int(a.sum()),per_type=a.sum(axis=(0,2)).tolist(),yes=(z>EPS).sum(axis=(0,2)).tolist(),
                undecided=int((abs(z)<=EPS).sum()),triple=int(a.all(axis=1).sum()),
                paragraph=int(a.all(axis=(1,2)).sum()),written_contrast=int((contrast[written]>EPS).sum()),
                written_both=int(a[:,1:].all(axis=1)[written].sum()),silence_both=int(a[:,1:].all(axis=1)[empty].sum()),
                mismatched_both=int(a[:,1:].all(axis=1)[t[:,0]<0].sum()))

def show(k,o):
    print(k,o['answers'])
    print('direct,review/both styles/both positions',[(n,v['per_style'],v['both_styles'],v['both_states'],v['all'])
          for n,v in o['score'].items() if n!='details'])
    for n,v in o.get('layers',{}).items():
        q=v['energy'];print(n,q['per_style'],q['positions'],q['both_styles'],q['both_states'],q['all'])

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    ex=p.add_mutually_exclusive_group()
    ex.add_argument('--controls',action='store_true')
    ex.add_argument('--out',type=Path);ex.add_argument('--check',type=Path)
    args=p.parse_args()
    rows,lookup,mapping,t,assume,last=data()
    out={}
    for k,z in [('parse',t),('no',-np.ones_like(t)),('assume',assume),('last',last)]:
        out[k]=dict(answers=answers(z,t),score=position(z.astype(float),lookup,mapping))
        show(k,out[k])
    assert out['parse']['score']['located']['all']==8 and out['last']['score']['located']['all']==0
    if args.controls:sys.exit(0)
    verify('执行封存.json')
    for k in ('dec','qwen','bloom','smol'):
        z,vectors,info=load(k,rows)
        o=out[k]=dict(raw=z.tolist(),resources=info,answers=answers(z,t),score=position(z,lookup,mapping),
                       layers={l:position(v,lookup,mapping) for l,v in vectors.items()})
        show(k,o)
        del vectors
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if args.check:assert out==read(args.check)
