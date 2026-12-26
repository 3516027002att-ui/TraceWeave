"""Single released paragraph, no model or tokenizer. Recover wordpieces from sealed weights."""
from pathlib import Path
import hashlib, json, math, struct, sys
from math import fsum, sqrt

ROOT = Path(__file__).resolve().parent
TOL = 1e-8
NAME = '同表两用.json'
PLACES = {'first':(8,28),'middle':(9,29),'end':(10,30),'comma':(11,31)}
ANCHORS = {'noun':([6],[26]), 'span':([5,6],[22,23,24,25,26]),
           **{f'lag{k}':([8-k],[28-k]) for k in (1,3,4,5)}}
BASE,TAIL='原位续接','移位续接'

def sha(p):
    with (ROOT/p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads((ROOT/p).read_bytes())

def verify(seal, name, hashes):
    key=seal+'封存.json'
    hashes[key]=sha(key)
    hashes[name]=sha(name)
    assert hashes[name]==read(key)['files'][name],name

def reconstruct(doc, weight):
    """Both anchors and the two following commas are covered by both windows."""
    words=doc.split()
    marks=[i for i,w in enumerate(words) if w=='[REF]']
    assert marks==[0,6,22] and weight['n']==104
    assert words[3:8]==['analogous','model','to','[REF]',',']
    assert words[17:24]==['Consistent','with','the','findings','in','[REF]',',']
    pieces={}
    for m,row in zip(marks,weight['rows'],strict=True):
        units=[j for j in range(m) if j not in marks][-24:]+[j for j in range(m+1,len(words)) if j not in marks][:24]
        offsets=row['u']
        start=0
        for j in units:
            count=round(1/(len(units)*offsets[start][1]))
            group=offsets[start:start+count]
            assert count>0 and len(group)==count
            assert all(abs(w-1/(len(units)*count))<1e-13 for _,w in group)
            ids=[i for i,w in group]
            assert pieces.setdefault(j,ids)==ids
            start+=count
        assert start==len(offsets)
    assert {j:pieces[j] for j in (3,4,5,7,17,18,19,20,21,23)}=={
        3:[5],4:[6],5:[7],7:[11],17:[22,23],18:[24],19:[25],20:[26],21:[27],23:[31]}
    return [[j,words[j],pieces[j]] for j in range(24) if j not in marks]

def dot(a,b):
    return fsum(x*y for x,y in zip(a,b,strict=True))

def unit(a):
    norm=sqrt(dot(a,a))
    assert norm>0 and math.isfinite(norm)
    return tuple(x/norm for x in a)

def diff(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))

def average(v, ids):
    return tuple(fsum(z)/len(ids) for z in zip(*(v[i] for i in ids),strict=True))

def classify(v):
    return 1 if v>TOL else -1 if v<-TOL else 0

def score(v,anchors,pair,spans):
    a,b=(unit(v[i]) for i in pair)
    x,y=(unit(average(anchors,s)) for s in spans)
    cells=[[dot(p,q) for q in [x,y]] for p in [a,b]]
    margins=[cells[0][0]-cells[0][1],cells[1][1]-cells[1][0]]
    dx=diff(a,b)
    dy=diff(x,y)
    gap=dot(dx,dy)
    assert abs(gap-sum(margins))<1e-13
    return dict(cells=cells,margins=margins,D=gap,sign=classify(gap),
                direction=dot(unit(dx),unit(dy)) if any(dx) and any(dy) else None,
                hits=sum(classify(m)>0 for m in margins),
                ties=sum(classify(m)==0 for m in margins),
                same=classify(margins[0])*classify(margins[1])<0)

def decode(text, vecs, hashes):
    """Match the ASCII paragraph against raw BF16 embedding rows. No model loaded."""
    path=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68')
    assert text.isascii()
    tk='tokenizer.json'
    weights='model.safetensors-00001-of-00001.safetensors'
    for fname in (tk,weights):
        hashes[fname]=sha(path/fname)
        for a in (BASE,TAIL):
            assert hashes[fname]==read(a+'/qwen.json')['hashes'][fname]
    index={}
    for i,v in enumerate(vecs):
        raw=v.tobytes()
        assert not any(raw[::4]) and not any(raw[1::4])
        bf=bytearray(2048)
        bf[::2]=raw[2::4]
        bf[1::2]=raw[3::4]
        index.setdefault(bytes(bf),[]).append(i)
    result=[None]*len(vecs)
    with (path/weights).open('rb') as f,(path/tk).open(encoding='utf8') as tok:
        length,=struct.unpack('<Q',f.read(8))
        data=json.loads(f.read(length))['model.language_model.embed_tokens.weight']
        assert data['dtype']=='BF16' and data['shape']==[248320,1024]
        offset=8+length+data['data_offsets'][0]
        for line in tok:
            if line.strip()=='"vocab": {':
                break
        for line in tok:
            line=line.strip().rstrip(',')
            if line=='}':
                break
            atom, ident = line.rsplit(':',1)
            word=json.loads(atom).replace('Ġ',' ')
            if word not in text or not word:
                continue
            f.seek(offset+int(ident)*2048)
            for i in index.get(f.read(2048),[]):
                assert result[i] is None
                result[i]=[int(ident),word]
    assert ''.join(t for i,t in result)==text
    assert [i for i,(tid,t) in enumerate(result) if t.isspace()]==[51,61]
    assert all(result[i]==[220,' '] for i in (51,61))
    assert [result[i][1].strip() for i in (6,26,11,31)]==['model','findings',',',',']
    return result

def run():
    hashes={f:sha(f) for f in ['同表两用前.md','同表空格核对.md','use_pair.py']}
    for a,k in [('材料','answers.json'),('距离分数','距离分数/weights.json')]:
        verify(a,k,hashes)
    slots=read('answers.json')['w18']['slots'][2:5]
    assert [(s['p'],s['j'],s['at']) for s in slots]==[(2,3,0),(2,1,5),(2,1,19)]
    for a in [BASE,TAIL]:
        for k in ['pack.json','tap.json','qwen.json','qwen-pool.json']+(['move.json'] if a==TAIL else []):
            verify(a,a+'/'+k,hashes)
        assert hashes[a+'/pack.json']==read(a+'/qwen.json')['hashes']['pack.json']
    assert hashes[BASE+'/pack.json']==hashes[TAIL+'/pack.json']
    docs=read(BASE+'/pack.json')
    items=[(code,k,i) for code,d in docs.items() for k in ('p','f') for i in range(len(d[k]))]
    ix=items.index(('w18','p',2))
    text=docs['w18']['p'][2]
    pieces=reconstruct(text,read('距离分数/weights.json')['w18'][2])
    move=read(TAIL+'/move.json')[ix]
    order=move['order']
    assert move['keep']==95 and order[95:]==[0,1,2,8,9,10,28,29,30]
    assert sorted(order)==list(range(104)) and order[:95]==sorted(order[:95])
    rev={k:i for i,k in enumerate(order)}
    plan=read(BASE+'/qwen-pool.json')['plan'][ix]
    assert [[rev[j] for j in row] for row in plan]==read(TAIL+'/qwen-pool.json')['plan'][ix]
    assert set(plan[3])==set(order[:95])-{51,61}
    states={}; fragments={}
    for a in [BASE,TAIL]:
        tap=read(a+'/tap.json')
        assert tap['dim']==1024 and tap['dtype']=='float32'
        assert len(tap['offsets'])==len(items)+1
        size=4096
        start,end=tap['offsets'][ix:ix+2]
        assert (start,end)==(51967,52071)
        states[a]={}
        for layer in (0,12):
            fname=f'qwen-h{layer}.bin'
            path=a+'/'+fname
            verify(a,path,hashes)
            assert hashes[path]==tap['sha256'][fname]
            assert (ROOT/path).stat().st_size==size*tap['offsets'][-1]
            with (ROOT/path).open('rb') as f:
                f.seek(start*size)
                buf=f.read(size*(end-start))
            fragments[path]=hashlib.sha256(buf).hexdigest()
            states[a][layer]=[memoryview(buf)[size*j:size*(j+1)].cast('f')
                              for j in (range(104) if a==BASE else map(rev.get,range(104)))]
    assert all(a==b for a,b in zip(states[BASE][0],states[TAIL][0],strict=True))
    tokens=decode(text,states[BASE][0],hashes)
    assert all(''.join(tokens[i][1] for i in ids).strip()==word for _,word,ids in pieces)
    for i,j in PLACES.values():
        assert states[BASE][0][i]==states[BASE][0][j]
    scores={}
    for a,v in states.items():
        scores[a]={}
        for l,k in [(0,0),(12,0),(12,12)]:
            rows={p:{name:score(v[l],v[k],pair,ids) for name,ids in ANCHORS.items()} for p,pair in PLACES.items()}
            if l==0:
                assert all(x['D']==0 and x['direction'] is None for r in rows.values() for x in r.values())
            scores[a][f'{l}/{k}']=rows
    return dict(hashes=hashes,fragments=fragments,paragraph_index=ix,sites=slots,words=pieces,tokens=tokens,
                anchors=ANCHORS,places=PLACES,movement=order,tol=TOL,scores=scores)

if __name__=='__main__':
    assert __debug__ and sys.byteorder=='little' and sys.argv[1:] in (['--make'],['--check'])
    data=run()
    if sys.argv[1]=='--make':
        with (ROOT/NAME).open('x',encoding='utf8') as f:
            json.dump(data,f,ensure_ascii=False,indent=1,allow_nan=False)
    assert read(NAME)==json.loads(json.dumps(data))
    print('OK',sha(NAME),len(data['fragments']))
    for a,v in data['scores'].items():
        for p,r in v['12/12'].items():
            print(a,p,*[f"{k}={x['D']:.5f}/{x['hits']}" for k,x in r.items()])
