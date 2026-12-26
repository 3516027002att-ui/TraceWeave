"""Use only fixed scores. No hidden-state recomputation or model fitting."""
import sys,re,math
from itertools import product
from paired import get,put,sha,decide,role
E=1e-8
def prepare():
    rows={}
    for i,d in enumerate(get('passages.json')):
        *options,s=d['text'].splitlines()
        if not(s.startswith('For ') and 'report the slope for ' in s):continue
        side=re.findall(r'(higher|lower) caste',s)
        assert sorted(side)==['higher','lower']
        u=1 if side[0]=='higher' else -1
        v=1 if s.split(', ')[1].startswith('report') else -1
        t='C'if 'self-confidence'in s else 'P'
        names=tuple(map(role,options))
        block=rows.setdefault((t,names),{})
        assert (u,v)not in block
        block[u,v]=i
    assert len(rows)==4 and all(set(c)==set(product([-1,1],repeat=2)) for c in rows.values())
    return rows
def diag(row,names,topic,mat):
    other='C'if topic=='P'else'P'
    gaps={};avg={}
    for field in 'PC':
        A={key:mat[i][names.index(field+'b')]for key,i in row.items()}
        B={key:mat[i][names.index(field+'s')]for key,i in row.items()}
        g={key:A[key]-B[key]for key in row}
        a,b,c,r=[math.fsum(g[u,v]*u**j*v**k for u,v in row)/4 for j,k in [(0,0),(1,0),(0,1),(1,1)]]
        assert all(abs(a+u*b+v*c+r*u*v-g[u,v])<1e-13 for u,v in row)
        pairs={v:(g[1,v]-g[-1,v])/2 for v in (1,-1)}
        assert (min(pairs[1],-pairs[-1])>E)==(r>abs(b)+E)
        gaps[field]=dict(constant=a,position=b,style=c,cross=r,two_both=r>abs(b)+E,four=r>E,
                         matches_first=2*sum(p>E for p in pairs.values()))
        avg[field+'b']=math.fsum(A[u,v] if u*v>0 else B[u,v] for u,v in row)/4
        avg[field+'s']=math.fsum(B[u,v] if u*v>0 else A[u,v] for u,v in row)/4
        avg[field+'d']=math.fsum(mat[i][names.index(field+'d')]for i in row.values())/4
        assert abs(avg[field+'b']-avg[field+'s']-r)<1e-13
    a=gaps[topic];w=gaps[other]
    truth=avg[topic+'b']
    margin=truth-max(v for k,v in avg.items()if k!=topic+'b')
    return dict(gaps=gaps,aligned=avg,margin=margin,selected=margin>E,
                correct_stronger=a['cross']>w['cross']+2*E,
                first=a['matches_first'],wrong_first=w['matches_first'])
def check(pts,rows,paired):
    al=get('judge.lock.json')['labels']
    results={}
    for topic in 'PC':
        other='C' if topic=='P'else'P'
        blocks=[]
        for (t,names),row in rows.items():
            if t!=topic:continue
            v=diag(row,names,topic,pts)
            blocks.append(v)
            first=wrong=0
            for (u,w),i in row.items():
                r=al[i];tag=r['label']
                assert r['order']==list(names) and r['target']==topic+('b' if u*w>0 else 's')
                first+=int(paired['paired']['two']['raw'][tag][i//28][0]==topic+('b'if u>0 else's'))
                wrong+=int(paired['paired']['wrong_topic']['raw'][tag][i//28][0]==other+('b'if u>0 else's'))
                # A direct, separately indexed four-question average, now checked with labels.
                z=[]
                for label in names:
                    votes=[]
                    for j in row.values():
                        new=label
                        if al[j]['target']!=r['target']:
                            new=label[0]+{'b':'s','s':'b','d':'d'}[label[1]]
                        votes.append(pts[j][names.index(new)])
                    z.append(sum(votes)/4)
                assert (decide(z,E)==names.index(r['target']))==v['selected']
            assert (first,wrong)==(v['first'],v['wrong_first'])
        assert len(blocks)==2
        obj=dict(blocks=blocks,two=all(q['gaps'][topic]['two_both']for q in blocks),
            four=all(q['gaps'][topic]['four']for q in blocks),
            wrong=all(q['gaps'][other]['four']for q in blocks),
            stronger=all(q['correct_stronger']for q in blocks),
            six=all(q['selected']for q in blocks),first=sum(q['first']for q in blocks),
            wrong_first=sum(q['wrong_first']for q in blocks))
        assert obj['two']==all('F'+topic+tag+style in paired['paired']['two']['both'] for tag in 'bs'for style in '12')
        assert not obj['six'] or obj['four']
        results[topic]=obj
    return results
def run():
    assert sha('factor.md')=='a64740af039004c6e7572057ba27c2ab625fe61d5faba409f49d7dd1c011d9ff'
    assert sha('paired.json')=='6dd52b7bede036fdc795ec34cb42e900d08ba3fa2811df490cab3cbdd47f2c18'
    base=get('paired.json')
    assert all(sha(k)==v for k,v in base['pins'].items())
    rows=prepare()
    out={}
    for model,block in get('predictions.json').items():
        out[model]={name:check(m,rows,base['F'][model][name])for name,m in block.items()}
    return dict(pins={k:sha(k)for k in ['factor.md','factor.py','paired.json']},data=out)
def show(result):
    def count(m):return [sum(z[k]for z in m.values())for k in ('two','four','wrong','stronger','six','first','wrong_first')]
    print('model method two four wrong stronger six first wrong_first')
    for k,v in result['data'].items():
        for name,m in v.items():
            if k=='text'or name=='mean12'or count(m)[4]or (count(m)[1]==count(m)[3]==2):
                print(k,name,*count(m))
        print('sums',k,*map(sum,zip(*(count(m)for m in v.values()))))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    obj=run()
    if sys.argv[1:]==['write']:put('factor.json',obj)
    assert get('factor.json')==obj
    show(obj)
