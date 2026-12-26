"""Attribute existing scores to recorded positions. The text and all hidden states stay fixed."""
import ast, hashlib, itertools, json, math, re, struct, sys, zipfile
from pathlib import Path
from fractions import Fraction as F
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from kunming_votes import checkfile,read,matrix,vote
A,B='1345','3415'
COLS = {'1':6,'3':5,'4':1,'5':9}
J = list(COLS.values())
MARK = [31,73,202,217]
ROLES = [(23,29),(60,71),(192,200),(206,215)]
EXACT = ['weight values of the evaluation indicators','linkage degree and linkage matrix of each relevant indicator in 2020',
         'WRCC of Kunming City from 2008 to 2020','rank of the subsystem carrying capacity in each year']
ORDER = {''.join(k):[COLS[t] for t in k] for k in itertools.permutations(A)}
TOL=1e-8

def score(x):
    arr={k:math.fsum(x[(i+3)*11+j] for i,j in enumerate(v)) for k,v in ORDER.items()}
    top=max(arr.values())
    return dict(gap=arr[A]-arr[B],best=[k for k,v in arr.items() if top-v<=TOL],
                better=sum(v>arr[A]+TOL for v in arr.values()),tied=sum(abs(v-arr[A])<=TOL for v in arr.values()),
                totals=arr)

def take(text, current):
    words=list(re.finditer(r'\S+',text))
    assert [i for i,m in enumerate(words) if m[0]=='[REF]']==MARK
    assert [' '.join(m[0]for m in words[i:j]) for i,j in ROLES]==EXACT
    seen={}; locations={}; result=[]
    for i,(r,m) in enumerate(zip(current['rows'],MARK)):
        a,b=ROLES[i]
        assert [x[0] for x in words[m-2:m]]==['(refer','to']
        left=[k for k in range(m) if k not in MARK][-24:]
        right=[k for k in range(m+1,len(words)) if k not in MARK][:24]
        units=left+right
        dist=list(range(len(left),0,-1))+list(range(1,len(right)+1))
        normal=math.fsum(1/d for d in dist)
        assert all(r['u'][j][0]<r['u'][j+1][0] for j in range(len(r['u'])-1))
        assert [t for t,w in r['u']]==[t for t,w in r['w']]
        p=0
        for u,d in zip(units,dist):
            t,w=r['u'][p]
            n=round(1/(len(units)*w))
            assert n>0 and p+n<=len(r['u'])
            pos=[t for t,w in r['u'][p:p+n]]
            assert all(abs(w-1/(len(units)*n))<1e-13 for t,w in r['u'][p:p+n])
            assert all(abs(w-1/(normal*d*n))<1e-13 for t,w in r['w'][p:p+n])
            assert pos==seen.setdefault(u,pos)
            assert all(locations.setdefault(j,u)==u for j in pos)
            kind=('role' if a<=u<b else 'refer' if m-2<=u<m else 'after' if u==m+1 else 'left' if u<m else 'right')
            result.append(dict(slot=i,word_index=u,text=words[u][0],range=list(words[u].span()),category=kind,
                               positions=pos,u=1/len(units),w=1/(normal*d)))
            p+=n
        assert p==len(r['u'])==len(r['w'])
    assert len(set(locations))<=current['n']
    return result

def check_offsets(text,words,n):
    import psutil
    assert psutil.virtual_memory().available>3150*2**20
    from tokenizers import Tokenizer
    path=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
    with path.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==read('原位续接/qwen.json')['hashes']['tokenizer.json']
    tok=Tokenizer.from_file(str(path))
    e=tok.encode(text,add_special_tokens=False)
    assert len(e.ids)==n and tok.decode(e.ids,skip_special_tokens=False)==text
    used={}
    for w in words:
        a,b=w['range']
        positions=[i for i,(l,r)in enumerate(e.offsets) if l<b and a<r]
        assert w['positions']==positions,(w,positions)
        for i in positions:
            used[str(i)]=[list(e.offsets[i]),e.ids[i],e.tokens[i]]
    return dict(sha=h,n=n,used=used)

def read_focus(z,k,nt,off,rows):
    # Only the relevant paragraph from an already scored article.
    with z.open(k+'.npy') as f:
        assert f.read(8)==b'\x93NUMPY\x01\x00'
        h=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode('ascii'))
        assert h==dict(descr='<f8',fortran_order=False,shape=(nt,11))
        f.read(off*11*8)
        return [struct.unpack('<11d',f.read(88)) for _ in range(rows)]

def group_totals(entries,weights,H):
    results=[]
    for s in range(4):
        rows=[w for w in entries if w['slot']==s]
        ag={}
        for k in ['role','refer','after','left','right']:
            g=[r for r in rows if r['category']==k]
            m=math.fsum(w[weights]for w in g)
            assert m>0
            vec=[math.fsum(H[t][j]*w[weights]/len(w['positions']) for w in g for t in w['positions']) for j in range(11)]
            ag[k]=(m,vec)
        results.append(ag)
    return results

def point(terms,kind,H,raw,text_vote):
    agg=group_totals(terms,kind,H)
    for i,g in enumerate(agg):
        assert abs(math.fsum(m for m,v in g.values())-1)<1e-12
        assert all(abs(math.fsum(v[j]for m,v in g.values())-raw[11*(i+3)+j])<1e-10 for j in range(11))
    def metrics(v):
        q=vote(v)
        return dict(raw=score(v),rank=score(q),combined=score([a+b for a,b in zip(text_vote,q)]))
    base=metrics(raw)
    groups={}
    for k in agg[0]:
        masses=[g[k][0]for g in agg]
        part=[g[k][1]for g in agg]
        avgs=[[v/m for v in row] for m,row in zip(masses,part)]
        shared=[math.fsum(col)/4 for col in zip(*avgs)]
        ds=[row[a]-row[b] for row,a,b in zip(part,ORDER[A],ORDER[B])]
        replaced=list(raw); solo=list(raw)
        for i in range(4):
            for j in range(11):
                x=11*(i+3)+j
                replaced[x]+=masses[i]*shared[j]-part[i][j]
                solo[x]=avgs[i][j]
        groups[k]=dict(masses=masses,by_slot=ds,gap=math.fsum(ds),
                       solo_equal=score(solo),pooled=metrics(replaced))
    unit=[]
    for w in terms:
        i=w['slot'];a,b=ORDER[A][i],ORDER[B][i]
        contributions=[w[kind]*(H[t][a]-H[t][b])/len(w['positions']) for t in w['positions']]
        unit.append(dict(parts=contributions,gap=math.fsum(contributions)))
    assert abs(math.fsum(v['gap']for v in groups.values())-base['raw']['gap'])<1e-10
    assert abs(math.fsum(v['gap']for v in unit)-base['raw']['gap'])<1e-10
    return dict(original=base,groups=groups,units=unit)

def run(tokens=False):
    for seal,f in [('材料封存','pack.json'),('原位续接封存','原位续接/qwen.json'),
                   ('距离分数封存','距离分数/weights.json'),('距离分数封存','距离分数/distance.npz'),
                   ('全体提议封存','全体提议/combined.npz')]:
        checkfile(seal+'.json',f)
    assert hashlib.sha256((ROOT/'qwenpack.json').read_bytes()).hexdigest()==read('原位续接/qwen.json')['hashes']['pack.json']
    doc=read('qwenpack.json')['u18']
    assert doc==read('pack.json')['u18'] and len(doc['f'])==len(set(doc['f']))==11
    text=doc['p'][3]
    z=read('距离分数/weights.json')['u18']
    current=z[3]
    nt=sum(t['n']for t in z)
    off=sum(t['n'] for t in z[:3])
    assert sum(len(x['rows'])for x in z[:3])==3 and len(current['rows'])==4 and current['n']==365
    units=take(text,current)
    if tokens:
        return check_offsets(text,units,current['n'])
    votes=read('昆明拆票.json')
    assert votes['columns']==COLS
    record=dict(model='Qwen3.5-0.8B-Base',paragraph=3,article='u18',base=A,cycle=B,columns=COLS,roles=EXACT,
                marks=MARK,units=units,n=current['n'],scores={},n_positions=len(set(p for w in units for p in w['positions'])))
    with zipfile.ZipFile(ROOT/'距离分数/distance.npz') as dist,zipfile.ZipFile(ROOT/'全体提议/combined.npz') as comb:
        T=matrix(comb,'u18_b_T',15,11)
        for layer in ('0','12'):
            H=read_focus(dist,'u18_H_'+layer,nt,off,current['n'])
            for kind in 'uw':
                name=kind+'_qwen'+layer
                raw=matrix(dist,'u18_'+kind+'_'+layer,15,11)
                assert raw==matrix(comb,'u18_'+name,15,11)
                data=point(units,kind,H,raw,T)
                if layer=='0':
                    assert data['groups']['refer']['solo_equal']['tied']==24
                for typ,lab in [('raw',name+'.raw'),('rank',name),('combined',kind+'_Tqwen'+layer)]:
                    orig=votes['score'][lab]['totals']
                    curr=data['original'][typ]['totals']
                    assert len(orig)==len(curr)==24 and all(abs(v-curr[k])<1e-11 for k,v in orig.items())
                record['scores'][name]=data
    return record

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--tokens'],['--check-tokens'])
    tokens='tokens' in sys.argv[1]
    obj=run(tokens)
    p=ROOT/('昆明分词核验.json' if tokens else '昆明同词读数.json')
    if sys.argv[1] in ('--make','--tokens'):
        with p.open('x',encoding='utf8') as f:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=1)
    assert obj==json.loads(p.read_bytes())
    if tokens:
        print(obj['n'],len(obj['used']))
    else:
        print('units',len(obj['units']),obj['n_positions'])
        def show(d):
            return '%.7f/%d/%d'%(d['gap'],d['better'],d['tied'])
        for name,d in obj['scores'].items():
            print(name,'base',[show(x) for x in d['original'].values()])
            for k,g in d['groups'].items():
                print(k,'delta %+.7f'%g['gap'],'solo',show(g['solo_equal']),'pooled',[show(x)for x in g['pooled'].values()])
