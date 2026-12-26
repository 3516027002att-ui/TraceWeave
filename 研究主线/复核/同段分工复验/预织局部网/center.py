"""Post hoc, four legal query forms. Use no definition class to make a proposal."""
import sys,re,math
from paired import get,put,sha,decide,models
def prepare():
    passages=[case['text']for case in get('passages.json')]
    out={}
    for i,passage in enumerate(passages):
        prefix,s=passage.rsplit('\n',1)
        if not (s.startswith('For ')and 'report the slope for 'in s):continue
        field=s.split(', ')[0]
        yes,=re.findall('report the slope for (higher|lower) caste',s)
        no,=re.findall('(?:not|ignore) the slope for (higher|lower) caste',s)
        assert yes!=no
        def variants(a,b):
            x='the slope for '+a+' caste workers'
            y='the slope for '+b+' caste workers'
            return [field+', report '+x+', not '+y+'.',field+', ignore '+y+', report '+x+'.']
        keep=variants(yes,no)
        opposite=variants(no,yes)
        idx=keep.index(s)
        out[i]=[passages.index(prefix+'\n'+t)for t in [keep[idx],keep[1-idx],opposite[idx],opposite[1-idx]]]
    assert len(out)==16 and all(v[0]==k and len(set(v))==4 for k,v in out.items())
    return out
def propose(groups,m):
    out={}
    for i,indices in groups.items():
        a,b,c,d=(m[t]for t in indices)
        q=[(x-z)/2 for x,z in zip(a,c,strict=True)]
        four=[((x-z)+(y-w))/4 for x,y,z,w in zip(a,b,c,d,strict=True)]
        assert len(q)==len(four)==6
        out[i]={'single':a,'two':q,'four':four}
    for i,(n,j,k,h)in groups.items():
        f=out[i]['four']
        assert f==out[j]['four']==[-v for v in out[k]['four']]==[-v for v in out[h]['four']]
    return out
def evaluate(pred):
    labels=get('judge.lock.json')['labels']
    out={}
    for way in ('single','two','four'):
        pairs={};picks={}
        for i,versions in pred.items():
            r=labels[i]
            idx=decide(versions[way],1e-8)
            tag=r['label']
            z=None if idx is None else r['order'][idx]
            pairs.setdefault(tag,[]).append(z)
            if tag.endswith('1'):
                picks.setdefault(r['target'],[]).append(z)
        both=[tag for tag,t in sorted(pairs.items())if t==[tag[1:3]]*2]
        ok=[field+style for field in 'PC'for style in '12' if all('F'+field+r+style in both for r in 'bs')]
        rec=dict(choices=pairs,both=both,pairs=ok)
        if way=='four':
            assert len(ok)%2==0
            correct={k for k,u in picks.items()if u==[k,k]}
            # Only known high/low role targets. Never refer to any R or M score.
            diag={k:[r['label']for r in labels[:28]if r['label'][0]==k and r['target']in correct]for k in 'RM'}
            assert len(picks)==4 and len(diag['R'])==len(diag['M'])==len(correct)
            rec.update(tips=picks,returns=diag,all_four=len(correct)==4)
        out[way]=rec
    return out
def run():
    assert sha('center.md')=='8cd028d440407b773225c15934780203c80c3595097eca641b7f51a08339eb59'
    assert sha('factor.json')=='cf0bd54555684cc0a0a939c199f2b7bc7cc4b5998f44bee8807806d89f3392a7'
    assert all(sha(n)==h for n,h in get('paired.json')['pins'].items())
    groups=prepare()
    original=get('predictions.json')
    independent=dict(zip(models,get('cross1/output/cues.json'),strict=True))
    numbers={k:{n:propose(groups,m)for n,m in block.items()}for k,block in original.items()}
    # Recompute by averaging the four positions with signed coefficients.
    worst=0
    for k,ms in independent.items():
        for m,mat in ms.items():
            for i,ix in groups.items():
                z=numbers[k][m][i]
                for tag,co in [('two',[.5,0,-.5,0]),('four',[.25,.25,-.25,-.25])]:
                    arr=[math.fsum(mat[t][c]*v for t,v in zip(ix,co,strict=True))for c in range(6)]
                    worst=max(worst,max(abs(a-b)for a,b in zip(arr,z[tag],strict=True)))
                    assert decide(arr,1e-8)==decide(z[tag],1e-8)
    assert worst<1e-11
    results={k:{n:evaluate(pred)for n,pred in block.items()}for k,block in numbers.items()}
    return dict(pins={p:sha(p)for p in ['center.py','center.md','factor.json','paired.json']},worst=worst,results=results)
def show(data):
    print('max abs',data['worst'])
    for k,methods in data['results'].items():
        for name,v in methods.items():
            if k=='text' or v['four']['pairs'] or name in ['density12','mean12']:
                print(k,name,*[v[t]['pairs'] for t in ('single','two','four')],v['four']['tips'])
        print(k,'max',*[max(len(j[t]['pairs'])for j in methods.values())for t in ('single','two','four')])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    obj=run()
    if sys.argv[1:]==['write']:put('center.json',obj)
    assert get('center.json')==obj
    show(obj)
