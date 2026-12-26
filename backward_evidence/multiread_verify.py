"""Independent parsing, scalar scores, wire construction and four matched-output checks."""
import multiread_main as m
import re,json,zlib,math,sys
from collections import Counter
from pathlib import Path
d=m.data
ROOT=d.ROOT
CHECK=ROOT/'multiread_check.json'
def parse(text):
    out=[]
    i=0
    while i<len(text):
        if text[i].isspace():i+=1;continue
        marker='<b>Sent '+str(len(out)+1)+': </b>'
        assert text.startswith(marker,i)
        start=i+len(marker)
        end=text.index('<br>',start)
        out.append((start,end,text[start:end]))
        i=end+4
    return out

def tokens(s):
    return [w for w in re.findall(r"[^\W_]+(?:'[^\W_]+)?",s.casefold()) if w not in m.rank.STOP]
def scalar_rank(rows,q,opts,method,model):
    docs=[tokens(e) for _,_,e in rows]
    a=tokens(q)
    choices=[tokens(o) for o in opts]
    b=[w for opt in choices for w in opt]
    u,v=set(a),set(b)-set(a)
    both=u|v
    if method=='jaccard':
        vals=[len(both.intersection(ws))/max(1,len(both.union(ws))) for ws in docs]
    else:
        n=len(docs)
        avg=max(1,sum(len(ws) for ws in docs)/n)
        def scores(ts):
            df={w:sum(w in ws for ws in docs) for w in dict.fromkeys(ts)}
            def value(ws):
                x=0.
                for w,count in df.items():
                    f=ws.count(w)
                    if f:x+=2.2*f/(f+1.2*(.25+.75*len(ws)/avg))*math.log((n+1)/(count+.5))
                return x
            return [value(ws) for ws in docs]
        vals=scores(a+b)
        if method=='ridge':
            def scaled(items):
                maximum=max(max(items),1e-7)
                return [s/maximum for s in items]
            def coverage(x,y):return len(set(x).intersection(y))/max(1,len(set(x)))
            def bigrams(ws):return {(ws[j],ws[j+1]) for j in range(len(ws)-1)}
            qa=scaled(vals)
            qs=scaled(scores(a))
            ans=scaled(scores(b))
            grams=bigrams(a)
            for c in choices:grams|=bigrams(c)
            vals=[]
            for j,ws in enumerate(docs):
                ta=coverage(u,ws)
                tb=coverage(v,ws)
                per=[coverage(set(c)-u,ws) for c in choices]
                z=[1.,qa[j],qs[j],ans[j],ta,tb,ta*tb,coverage(ws,both),coverage(grams,bigrams(ws)),
                   max(per,default=0.),sum(bool(t) for t in per)/max(1,len(per)),
                   qa[j-1] if j else 0.,qa[j+1] if j+1<n else 0.,float(not j),float(j+1==n),
                   j/n,min(40,len(set(ws)))/40.,float(qa[j]==1.),float(qs[j]==1.),
                   float(qa[j]==0.),float(bool(per) and max(per)==1.)]
                assert len(z)==len(model['rank'])
                vals.append(sum(z[i]*model['rank'][i] for i in range(len(z))))
    return sorted(range(len(vals)),key=lambda i:(-vals[i],i))

def number(n):
    return bytes(((n>>j)&127)+(128 if n>>(j+7) else 0) for j in range(0,max(1,n.bit_length()),7))
def sequence(ids):
    return number(len(ids))+b''.join(map(number,ids))
def fields(tk,text):
    ids=tk.encode(text,add_special_tokens=False).ids
    assert tk.decode(ids,skip_special_tokens=False)==text
    return sequence(ids),len(ids)
def utf8_size(title,rows,qs,picks,full):
    def blob(s):
        bs=s.encode('utf8')
        return number(len(bs))+bs
    cache=set()
    frames=[]
    for j,(q,selected) in enumerate(zip(qs,picks,strict=True)):
        header=bytes([1])+number(len(rows))+blob(title) if j==0 else bytes([0])
        need=sorted((set(range(len(rows))) if full else set(selected))-cache)
        cache.update(need)
        fields=[q['question']]+[z['text'] for z in q['answers']]
        msg=(header+number(len(need))+b''.join(number(i)+number(rows[i][0])+number(rows[i][1])+blob(rows[i][2]) for i in need)+
             blob(str(q['idx']))+number(len(fields))+b''.join(map(blob,fields))+
             number(len(selected))+b''.join(map(number,selected)))
        frames.append(msg)
    raw=b''.join(frames)
    return len(raw),len(zlib.compress(raw)),sum(len(zlib.compress(q)) for q in frames)
def verify(doc,row,tk,model):
    title=doc['id']
    p=doc['paragraph']
    source=p['text']
    assert row['source']==d.sha(source.encode()) and row['id']==title
    rows=parse(source)
    assert len(rows)==row['sentences']
    qs=p['questions']
    assert len(qs)==row['queries']
    tids,nt=fields(tk,title)
    static=bytes([1])+number(len(rows))+tids
    table=[]
    counts=[]
    for i,(start,end,s) in enumerate(rows):
        ids,n=fields(tk,s)
        table.append(number(i)+number(start)+number(end)+ids)
        counts.append(n)
    req=[]
    qtokens=0
    for q in qs:
        key=str(q['idx']).encode()
        raw=[q['question']]+[a['text'] for a in q['answers']]
        coded=[fields(tk,x) for x in raw]
        req.append(number(len(key))+key+number(len(raw))+b''.join(x for x,_ in coded))
        qtokens+=sum(n for _,n in coded)
    result=Counter(docs=1,questions=len(qs),native_title=nt,native_questions=qtokens,native_article=sum(counts))
    for method in m.METHODS:
        trace=row['methods'][method]
        picks=[]
        for z,q in zip(trace['records'],qs,strict=True):
            pred=scalar_rank(rows,q['question'],[a['text'] for a in q['answers']],method,model)
            assert z['rank']==pred,(title,q['idx'],method,pred,z['rank'])
            assert z['gold']==sorted(q['sentences_used']) and z['multi']==bool(q['multisent'])
            assert z['key']==str(q['idx'])
            assert z['answers']==[bool(a['isAnswer']) for a in q['answers']]
            opts=[a['text'] for a in q['answers']]
            sel=sorted(pred[:m.K])
            for label,indices in [('empty',()),('selected',sel),('all',range(len(rows))),('annotation',z['gold'])]:
                texts=[rows[i][2] for i in indices]
                assert m.rank.answer(texts,q['question'],opts,model)==z['pred'][label]
            picks.append(sel)
            result['rank_checks']+=1
        for full in (False,True):
            sizes=utf8_size(title,rows,qs,picks,full)
            for name,size in zip(('bytes','zlib','packet_zlib'),sizes):
                result[method+('_full_utf8_' if full else '_lazy_utf8_')+name]+=size
        for arm in m.ARMS:
            full=arm=='full'
            repeated=arm in ('index','separate')
            cache=set()
            out=[]
            st=Counter()
            for j,(packet,chosen) in enumerate(zip(req,picks,strict=True)):
                init=repeated or j==0
                if init:cache.clear()
                newly=sorted((set(range(len(rows))) if full else set(chosen))-cache)
                transmitted=number(len(newly))+b''.join(table[i] for i in newly)
                cache.update(newly)
                mapping=number(len(chosen))+b''.join(number(i) for i in chosen)
                header=static if init else bytes([0])
                frame=header+transmitted+packet+mapping
                out.append(frame)
                st.update(bytes=len(frame),static_bytes=len(header),evidence_bytes=len(transmitted),mapping_bytes=len(mapping),
                    query_bytes=len(packet),mapped_fields=len(chosen),transmitted_article_fields=len(newly),
                    transmitted_article_ids=sum(counts[i] for i in newly),title_ids=nt if init else 0)
            st.update(query_ids=qtokens,index_builds=len(qs) if arm=='separate' else 1,
                          article_ids=sum(counts) if arm in ('eager','full') else st['transmitted_article_ids'],
                          article_fields=len(rows) if arm in ('eager','full') else st['transmitted_article_fields'])
            actual=trace['arms'][arm]
            assert dict(st)==actual['work'],(arm,st,actual['work'])
            raw=b''.join(out)
            assert d.sha(raw)==actual['sha'] and list(map(len,out))==actual['packet_sizes']
            assert len(zlib.compress(raw))==actual['zlib']
            assert sum(len(zlib.compress(frame)) for frame in out)==actual['packet_zlib']
            result.update(packets=len(out),streams=1,bytes=len(raw))
    return result

def main():
    assert json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']==m.config()
    saved=json.loads(m.OUT.read_text(encoding='utf8'))
    assert saved['trace']==d.digest(m.TRACE) and saved['lock']==d.digest(m.LOCK)
    assert saved['dev_sha']==d.sha(d.payload('dev'))
    print('guard',m.gate())
    seen={d.sha(z['paragraph']['text'].encode()) for z in d.iter_docs('train')}
    tk=m.tokenizers.Tokenizer.from_file(str(m.TOKEN))
    model=json.loads(m.MODEL.read_text())
    counts=Counter()
    error=[]
    with m.TRACE.open(encoding='utf8') as file:
        for j,doc in enumerate(d.iter_docs('dev')):
            if j%20==0:print(j,m.gate(light=True))
            h=d.sha(doc['paragraph']['text'].encode())
            if h in seen:
                counts['overlap']+=1
                continue
            seen.add(h)
            if any(it[0]==j for it in saved['notices']):error.append(j);continue
            row=json.loads(next(file))
            counts.update(verify(doc,row,tk,model))
        assert next(file,None) is None
    assert counts['docs']==saved['counts']['docs']
    report=dict(lock=saved['lock'],trace=saved['trace'],results=d.digest(m.OUT),counts=counts,
        first_run_errors=error,memory=m.memory())
    m.dump(CHECK,report)
    print(report)
if __name__=='__main__':main()
