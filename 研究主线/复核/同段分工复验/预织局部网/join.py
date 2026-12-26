"""Post-screen diagnostic. No graph, XML, oracle keys, table contents or target addresses."""
from pathlib import Path
import json,hashlib,re,sys,math,time
B=Path(__file__).resolve().parent
C=B/'continuous'
K=('qwen','dec','bloom','smol')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,data):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
def choose(options,row):
    if not options:return None
    assert all(math.isfinite(row[j])for j in options)
    m=max(row[j] for j in options)
    best=[j for j in options if m-row[j]<=1e-8]
    return best[0] if len(best)==1 else None
def pool(kind):
    inputs=[C/'text.json',C/'text.lock.json',C/'stream.json',B/'join.md',B/'join.py']
    base=read(C/'text.json')
    assert sha(C/'text.json')==read(C/'text.lock.json')['score']
    raw=read(C/'stream.json')
    data=base['candidates']
    assert [raw['text'][a:b]for a,b in raw['spans']]==data['text']
    scores={'text':base['scores']}
    if kind=='all':
        for k in K:
            path=C/(k+'.proposals.json')
            lock=C/(k+'.proposals.lock.json')
            assert sha(path)==read(lock)['score'] and sha(C/'seal.json')==read(lock)['seal']
            scores[k]=read(path)['stream']
            inputs.extend([path,lock])
    return raw,data,scores,{p.relative_to(B).as_posix():sha(p) for p in inputs}
def run(kind):
    raw,data,scores,pins=pool(kind)
    defs=data['definition']
    candidates=data['text']
    cols={}
    paragraphs=[]
    for i,(s,(l,r)) in enumerate(zip(candidates,raw['spans'],strict=True)):
        paragraphs.append(raw['text'].count('\n',0,l))
        q=re.findall(r'\bcolumns?\s+\((\d+)\)(?: and \((\d+)\))?',s,re.I)
        if len(q)!=1:continue
        table=re.findall(r'\bTable (\d+)\b',raw['text'][raw['text'].rfind('\n',0,l)+1:r],re.I)
        cols[i]=dict(table=int(table[-1]) if table else None,cols=[int(x) for x in q[0] if x])
    gates=dict(old=data['target'],expanded=sorted(set(data['target'])|set(cols)),located=list(range(len(candidates))))
    def extra(i,options):
        if i not in cols or 'less emphasis on lower caste workers' not in candidates[i].lower():return None
        hit=[j for j in options if 'differential' in candidates[j].lower()and any(
            re.search(r'\b'+v+r'\b',candidates[j],re.I) and re.search(r'\b'+v+r'\b',candidates[i],re.I)
            for v in ('practice','confidence'))]
        return hit[0]if len(hit)==1 else None
    out={}
    for model,methods in scores.items():
        methods_out={}
        for name,mat in methods.items():
            records=[]
            for i,s in enumerate(candidates):
                a=[j for j in defs if j<i]
                c=[j for j in cols if j<i]
                past=c[-1]if c else None
                local=past if past is not None and paragraphs[past]==paragraphs[i]else None
                rule=choose(a,scores['text']['rule'][i])
                chosen=choose(a,mat[i])
                ranks=dict(only=chosen,fill=rule if rule is not None else chosen)
                if model=='text'and name=='rule':
                    ranks['repair']=rule if rule is not None else extra(i,a)
                refs=dict(near=past,same=local,scored=choose(c,mat[i]))
                if i in cols:refs=dict.fromkeys(refs,i)
                records.append(dict(roles=ranks,sources=refs))
            methods_out[name]=records
        out[model]=methods_out
    return dict(pins=pins,gates=gates,locations={str(i):v for i,v in cols.items()},proposals=out)
def saved(kind):
    return B/('join.'+kind+'.json'),B/('join.'+kind+'.lock.json')
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    cmd,kind=sys.argv[1:]
    assert kind in ('text','all') and cmd in ('write','check')
    data=run(kind)
    path,lock=saved(kind)
    if kind=='all':
        before=read(saved('text')[0])
        assert before['proposals']['text']==data['proposals']['text'] and before['locations']==data['locations']
    if cmd=='write':
        put(path,data)
        put(lock,dict(utc=time.strftime('%FT%TZ',time.gmtime()),output=sha(path),code=sha(B/'join.py')))
    assert read(path)==data and read(lock)['output']==sha(path)and read(lock)['code']==sha(B/'join.py')
    print('join',kind,sha(path),{k:len(v)for k,v in data['gates'].items()},data['locations'])
