"""Verify a reviewed run using a separate text parser and independent vector arithmetic. No live jobs."""
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import file_digest
import math,os,sys,json,re,unicodedata
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from cue_job import D,inputs,digest,PLAN,SPEC,psutil

METHODS=('literal','first','order','multi','left','h0','h12')
TOL=1e-8

def parse(path):
    def unique(items):
        x=dict(items)
        if len(x)!=len(items):raise ValueError('duplicate key')
        return x
    return json.loads(path.read_bytes(),object_pairs_hook=unique)

def articles(doc,pack):
    desc=pack[doc]['f']
    caps=[re.split('[^a-zA-Z]+',s) for s in desc]
    caps=[[t.lower() for t in parts if t] for parts in caps]
    df=Counter(x for ts in caps for x in set(ts))
    for pi,paragraph in enumerate(pack[doc]['p']):
        words=[]
        markers=[]
        for i,m in enumerate(re.finditer(r'\[REF\]|[a-zA-Z]+|[.?!]',paragraph)):
            if m.group()=='[REF]':markers.append(i)
            words.append((m.start(),m.end(),m.group()))
        assert len(markers)==paragraph.count('[REF]')>0
        def term(i):
            return words[i][2]
        for j,at in enumerate(markers):
            # Find candidates by growing a cell around each mark, cut at the nearest midpoint.
            L=at
            R=at
            while L>0 and term(L-1) not in '.?!':L-=1
            while R+1<len(words) and term(R+1) not in '.?!':R+=1
            num=sum(L<=t<=R for t in markers)
            low=max(L,at-12)
            high=min(R,at+12)
            if j>0 and markers[j-1]>=L:low=max(low,(at+markers[j-1])//2+1)
            if j+1<len(markers) and markers[j+1]<=R:high=min(high,(at+markers[j+1])//2)
            keep=[]
            for k in range(low,high+1):
                w=term(k).lower()
                if len(w)>=4 and df[w] and k!=at:
                    keep.append((df[w],abs(k-at),k,w))
            before={w for _,_,k,w in keep if k<at}
            vocab={w for _,_,k,w in keep}
            q=None
            values={k:None for k in METHODS[:5]}
            if keep:
                n,d,k,w=min(keep)
                a,b=words[k][:2]
                q=[w,a,b,n,d]
                values['literal']=[int(w in r) for r in caps]
                values['first']=[int(w in r)+int(r[:1]==[w]) for r in caps]
                values['order']=[1/(1+r.index(w)) if w in r else 0 for r in caps]
                for m,subset in [('left',before),('multi',vocab)]:
                    if subset:
                        values[m]=[math.fsum(1/df[t] for t in set(r)&subset) for r in caps]
            yield dict(doc=doc,p=pi,m=j,at=words[at][0],n=num,cue=q),values,sorted(vocab),sorted(before)

def matrix(t):
    return t if t is not None else []

def check_vec(expected,received,position):
    assert (expected is None)==(received is None),position
    assert all(type(x) in (int,float) and math.isfinite(x) for x in matrix(received))
    diff=max((abs(a-b) for a,b in zip(matrix(expected),matrix(received),strict=True)),default=0)
    assert diff<=1e-10,(position,diff)
    assert top(expected)==top(received),(position,'top')
    return diff

def top(v,idx=None):
    if v is None:return []
    if idx is None:idx=range(len(v))
    if not idx:return []
    best=max(v[i]for i in idx)
    return [i for i in idx if v[i]>=best-TOL]

def independent(folder,data):
    from tokenizers import Tokenizer
    import numpy as np
    p=inputs()
    receipt=parse(folder/'output'/'receipt.json')
    sent=parse(folder/'run.json')
    assert receipt['source']==digest(folder/'cue.py')==sent['outputs']['cue.py']
    assert receipt['output']==digest(folder/'output'/'cues.json') and not receipt['exit']
    assert not receipt.get('aborted') and receipt['unchanged'] and not receipt['extra']
    assert receipt['inputs']=={k:digest(v) for k,v in p.items()}==sent['inputs']
    for file in (PLAN,SPEC):assert sent['files'][file.name]==digest(file)
    pack=parse(p['pack.json'])
    offsets=parse(p['tap.json'])['offsets']
    tokenizer=Tokenizer.from_file(str(p['tokenizer.json']))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    assert len(data)==637 and len(pack)==33
    at=0
    start=0
    extra=[]
    max_diff=defaultdict(float)
    widths=Counter()
    for doc,items in pack.items():
        decoded=[tokenizer.encode(s,add_special_tokens=False) for s in items['p']+items['f']]
        first=start+len(items['p'])
        end=start+len(decoded)
        for i,e in enumerate(decoded,start):
            assert len(e.ids)==offsets[i+1]-offsets[i]
        batch=[]
        for q,verify,all_terms,left in articles(doc,pack):
            submitted=data[at]
            assert set(submitted)==set(q)|{'scores','tok'} and all(submitted[k]==v for k,v in q.items()),(at,q)
            scores=submitted['scores']
            assert set(scores)==set(METHODS)
            for k,v in verify.items():
                max_diff[k]=max(max_diff[k],check_vec(v,scores[k],(at,k)))
            tok=[]
            crossing=False
            if q['cue']:
                _,a,b,*_=q['cue']
                enc=decoded[q['p']]
                text=items['p'][q['p']]
                tok=[i for i,(s,t) in enumerate(enc.offsets) if s<b and t>a]
                assert tok and min(enc.offsets[j][0] for j in tok)<=a and max(enc.offsets[j][1] for j in tok)>=b
                other=''.join(text[s:min(a,t)]+text[max(s,b):t]for s,t in (enc.offsets[j]for j in tok))
                crossing=bool(re.search('[a-zA-Z]|[\\[\\]]',other))
                widths[len(tok)]+=1
            assert tok==submitted['tok']
            extra.append(dict(terms=all_terms,left=left,crossing=crossing))
            batch.append((at,q['p']+start,tok))
            at+=1
        for name in ('h0','h12'):
            def get(f,rows):
                xs=[]
                for r in rows:
                    f.seek(4096*r)
                    xs.append(np.frombuffer(f.read(4096),'<f4').astype('f8'))
                v=np.add.reduce(xs)
                mag=math.sqrt(float(v@v))
                return v/mag if mag>len(xs)*1e-12 else None
            with p['qwen-'+name+'.bin'].open('rb')as vec:
                labels=[get(vec,range(offsets[i],offsets[i+1]))for i in range(first,end)]
                assert all(y is not None for y in labels)
                basis=np.stack(labels)
                for ix,seg,tok in batch:
                    v=get(vec,[offsets[seg]+i for i in tok]) if tok else None
                    result=None if v is None else (basis@v).tolist()
                    max_diff[name]=max(max_diff[name],check_vec(result,data[ix]['scores'][name],(ix,name)))
        start=end
    assert len(data)==at and start==793 and offsets[-1]==84972
    return dict(max_diff=dict(max_diff),widths={str(k):n for k,n in widths.items()},metadata=extra)

def mark(state,gold):
    if not state:return 'empty'
    if len(state)==1:return 'hit' if gold in state else 'wrong'
    return 'tie' if gold in state else 'excluded'

def attach(data,extra):
    src=D/'原件逐处.json'
    assert digest(src)=='da86482c9098099181c5ad54e99301327eb0d9b360eb36d8a4ca2b9d69116130'
    index=parse(src)
    seal=D/'材料封存.json'
    assert digest(seal)=='a4bafe859047a81efcfe3de76723f8c8b5d8f85a21180e2d1a2827f59e4b6714'
    for name in ('answers.json','地址.json'): assert digest(D/name)==parse(seal)['files'][name]
    gold=parse(D/'answers.json')
    pack=parse(D/'原位续接'/'pack.json')
    order=parse(D/'地址.json')
    rows=[]
    for doc,v in pack.items():
        key=index[doc]
        assert [x['id']for x in key['objects']]==order[doc]['ids']
        assert [x['caption']for x in key['objects']]==v['f']
        slots=iter(gold[doc]['slots'])
        for pi,para in enumerate(key['paragraphs']):
            assert unicodedata.normalize('NFC',para['visible'])==v['p'][pi]
            targets=para['targets']
            for j,obj in enumerate(targets):
                answer=next(slots)
                token=data[len(rows)]
                cue=token['cue']
                info=extra[len(rows)]
                assert (token['doc'],token['p'],token['m'])==(doc,pi,j)
                g=answer['j']
                assert answer['p']==pi and order[doc]['ids'][g]==obj
                cand=[i for i,x in enumerate(matrix(token['scores']['literal']))if x]
                assert len(cand)==(cue[3] if cue else 0)
                output={k:top(vv)for k,vv in token['scores'].items()}
                for name in ('h0','h12'):
                    output['masked_'+name]=top(token['scores'][name],cand)
                s={k:mark(w,g)for k,w in output.items()}
                rows.append(dict(doc=doc,p=pi,m=j,n=token['n'],gold=g,object=obj,
                     same_caption=sum(t==v['f'][g]for t in v['f'])>1,
                     repeated=targets.count(obj)>1,risk=answer['risk'],multi=len(targets)>1,
                     cue=cue,tok=token['tok'],side='none' if cue is None else 'left' if cue[1]<token['at'] else 'right',
                     at=token['at'],incl=g in cand,choices=output,state=s,**info))
        assert next(slots,None) is None
    assert len(rows)==len(data)==637
    return rows

def table(rows):
    result={}
    for method in rows[0]['state']:
        c=Counter()
        by_doc=defaultdict(list)
        by_p=defaultdict(list)
        for row in rows:
            label=row['state'][method]
            c[label]+=1
            by_doc[row['doc']].append(label=='hit')
            by_p[row['doc'],row['p']].append(label=='hit')
        result[method]=dict(counts=[c[k] for k in ('hit','wrong','tie','excluded','empty')],
            macro=math.fsum(sum(v)/len(v) for v in by_doc.values())/len(by_doc),
            articles=len(by_doc),p_all=sum(all(v) for v in by_p.values()),p=len(by_p))
    return result

def compare(rows,a,b):
    cells=Counter()
    docs=Counter()
    for r in rows:
        x,y=(int(r['state'][k]=='hit')for k in (a,b))
        cells[('neither',b,a,'both')[x*2+y]]+=1
        docs[r['doc']]+=x-y
    return dict(cells=dict(cells),by_doc=dict(docs))

def analyze(folder):
    data=parse(folder/'output'/'cues.json')
    verified=independent(folder,data)
    rows=attach(data,verified.pop('metadata'))
    by=defaultdict(list)
    for r in rows:
        by['all'].append(r)
        for k,v in dict(no_risk=not r['risk'],without_t16=r['doc']!='t16',multi_mark=r['multi'],
              same_sentence=r['n']>1,caption_tie=r['same_caption'],repeat=r['repeated'],
              absent=r['cue'] is not None and not r['incl'],present=r['incl'],
              **{r['side']:True},**{('none' if not r['cue'] else 'unique' if r['cue'][3]==1 else 'multiple')+'_df':True}).items():
            if v:by[k].append(r)
    methods=[('h12','h0'),('h12','multi'),('h12','order'),('masked_h12','masked_h0'),
             ('multi','left'),('first','literal'),('order','first')]
    assert sum(len(by[k]) for k in ('left','right','none'))==637
    return dict(verified=verified,sha={p.name:digest(p)for p in [Path(__file__),folder/'output'/'receipt.json',
                folder/'output'/'cues.json',PLAN,SPEC,D/'材料封存.json',D/'原件逐处.json']},
                crossing=sum(r['crossing']for r in rows),
                good_cue=sum(r['incl']for r in rows),counts={k:len(v)for k,v in by.items()},
                tables={k:table(v)for k,v in by.items()},comparisons={a+'-'+b:compare(rows,a,b)for a,b in methods},rows=rows)

if __name__=='__main__':
    if not __debug__ or sys.argv[1] not in ('make','check') or sys.argv[2] not in ('1','2'):
        raise SystemExit('make|check trial')
    result=D/'自动选词复核.json'
    if sys.argv[1]=='make':assert not result.exists()
    out=analyze(D/('自动选词程序'+sys.argv[2]))
    raw=json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if sys.argv[1]=='make':
        with result.open('x',encoding='utf8',newline='\n')as f:f.write(raw)
    assert result.read_bytes()==raw.encode()
    print(out['counts'],out['verified'])
    for name,y in out['tables']['all'].items():print(name,y['counts'],round(y['macro'],4),y['p_all'])
    for key,item in out['comparisons'].items():print(key,item['cells'])
    for row in out['rows']:
        if row['doc']=='t08' and row['p']==22:print(row['cue'],row['choices'])
    print('OK',len(out['rows']),psutil.Process().memory_info().peak_wset//2**20,'MiB')
