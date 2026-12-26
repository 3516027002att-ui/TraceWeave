"""One calibration shared by all endings. No table, graph, grade, or target labels here."""
from pathlib import Path
import hashlib,json,sys,os,time
B=Path(__file__).resolve().parent
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
MODELS=('qwen','dec','bloom','smol')
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,data):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
def pins():
    return {q:sha(B/q) for q in ('common.md','common.py','passages.json','seal.json','estimate.py')}
def one(k):
    import numpy as np
    g=read(B/(k+'.guard.json'))
    assert g['status']=='ok' and g['seal']==sha(B/'seal.json')
    for name,h in g['files'].items():assert sha(B/name)==h
    data=read(B/'passages.json')
    info=read(B/(k+'.input.json'))
    ends=[v[-1][-1] for v in info['slots']]
    ix={};rows={};words=[];end_tokens={}
    for j,r in enumerate(data):
        t=r['text']
        left,right=info['offsets'][j][-1]
        assert right==len(t) and t[left:right] in ('.','’.') and ends[j]==info['paths'][j][-1]
        idx,=[i for i,(a,b) in enumerate(info['offsets'][j]) if a<=t.rindex('workers')<b]
        a,b=info['offsets'][j][idx]
        assert t[a:b].strip()=='workers'
        words.append((info['paths'][j][idx],info['ids'][j][idx]))
        v=t[slice(*r['spans'][-1])].lower()
        token=info['ids'][j][-1]
        assert end_tokens.setdefault(v,token)==token
        if len(r['spans'])==2:
            col=int(t[slice(*r['spans'][0])])
            ix.setdefault(v,{})[col]=j
        else:rows[str(j)]=v
    texts=sorted(ix)
    assert len(ix)==2 and len(rows)==36 and set(rows.values())==set(ix)
    assert len({z for i,z in words})==1 and len(set(end_tokens.values()))==(1 if k=='bloom' else 2)
    out={}
    with np.load(B/(k+'.states.npz'),allow_pickle=False) as v:
        d=v['q12'].shape[-1]
        for depth,prefix,addresses in [(0,'0',ends),(12,'12',ends),(0,'0w',[a for a,t in words]),(12,'12w',[a for a,t in words])]:
            h=v['h'+str(depth)][addresses].astype('f8')
            n=np.linalg.norm(h,axis=1,keepdims=True)
            assert np.min(n)>0
            u=h/n
            proto=np.stack([[u[ix[t][q]] for q in (1,2,3)] for t in texts])
            for mode,x in [('unit',u),('raw',h)]:
                r={}
                for label,cal in [('shared',proto.mean(0)),('fixed0',proto[0]),('fixed1',proto[1])]:
                    mean=cal.mean(0)
                    scores=(x-mean)@(cal-mean).T
                    assert np.isfinite(scores).all()
                    assert np.abs(scores.sum(1)).max()<1e-9
                    for i in (0,1):
                        direct=(x-mean)@(cal[i]-cal[2])
                        assert np.abs(scores[:,i]-scores[:,2]-direct).max()<1e-9
                    r[label]={a:scores[int(a)].tolist() for a in rows}
                for name,b in [('own',0),('other',1)]:
                    r[name]={a:r['fixed'+str(texts.index(t)^b)][a] for a,t in rows.items()}
                out[prefix+mode]=r
    return dict(guard=sha(B/(k+'.guard.json')),endings=texts,head_dim=d,readouts=out,
                ends=end_tokens,workers=words[0][-1],word_addrs=[i for i,z in words])
def main(args):
    assert __debug__ and args in (['seal'],['plan'],['write'],['check'])
    src=B/'common.plan.json'
    if args==['seal']:
        assert not any(B.glob('*.start.json'))
        put(src,dict(utc=time.strftime('%FT%TZ',time.gmtime()),files=pins(),score=sha(B/'common_score.py')))
    assert pins()==read(src)['files']
    if args[0] in ('seal','plan'):
        assert sha(B/'common_score.py')==read(src)['score']
        print('common',sha(src))
        return
    rows={k:one(k) for k in MODELS}
    dst=B/'common.proposals.json'
    lock=B/'common.proposals.lock.json'
    if args==['write']:
        put(dst,rows)
        put(lock,dict(plan=sha(src),output=sha(dst)))
    assert read(dst)==rows and read(lock)==dict(plan=sha(src),output=sha(dst))
    print('PASS common proposals',sha(dst))
if __name__=='__main__':main(sys.argv[1:])
