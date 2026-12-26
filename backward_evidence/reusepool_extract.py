"""Read original HotpotQA audit pools in order. No labels are requested."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import json, hashlib, sys, psutil
from pathlib import Path
from collections import Counter
from openhop_source import FILE, verified, split
from openhop_light import index, features, compact
from openhop_rank import order
from openhop_wire import question,record,quote,fulltext,lazy
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parent
CAP=(256,1024)
PROC=psutil.Process()

def checks():
    current=PROC.memory_info()
    peak=getattr(current,'peak_wset',current.rss)/2**20
    if peak>397:raise MemoryError(peak)
    return round(peak,3)

def scan(questions_only=False):
    assert verified()
    cols=['id','question'] if questions_only else ['id','question','context']
    for chunk in pq.ParquetFile(FILE).iter_batches(batch_size=12,use_threads=False,columns=cols):
        for d in chunk.to_pylist():
            assert set(d)==set(cols)
            if split(d['id'])=='audit':yield d

def rankdata(path):
    import lightgbm as gb
    model_path=BASE/'openhop_skim.txt'
    design=json.loads((BASE/'openhop_design.json').read_bytes())
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==design['models']['skim']['sha']
    model=gb.Booster(model_file=str(model_path))
    c=Counter()
    with path.open('x',encoding='utf8') as file:
        for d in scan():
            ix=index(d['context'])
            ranking=order(model.predict(features(ix,d['question']),num_threads=1).tolist())
            assert sorted(ranking)==list(range(len(ix[2])))
            c.update(questions=1,candidates=len(ranking))
            print(json.dumps([d['id'],ranking],separators=(',',':')),file=file)
            if c['questions']%300==0:checks()
    assert c['questions']==3692
    return dict(counts=c,peak_mib=checks())

def parts(c,i,j):
    return (f'E\t{i}\t{j}','\t'+quote(c['title'][i]),'\t'+quote(c['sentences'][i][j])+'\n')

def docs(c,i):
    return 'D\t'+str(i)+'\t'+quote(c['title'][i])+'\t'+quote(''.join(c['sentences'][i]))+'\n'

def enc(tk,s):
    e=tk.encode(s,add_special_tokens=False)
    return list(zip(e.ids,e.offsets))

def append(seq,extra,offset):
    seq.extend((v,(a+offset,b+offset)) for v,(a,b) in extra)

def token_data(rank_path,out):
    from seam_core import tokenizer
    tk=tokenizer()
    alphabet='E\t0123456789'
    table={ch:enc(tk,ch) for ch in alphabet}
    assert all(len(v)==1 and v[0][1]==(0,1) for v in table.values())
    for i in range(10):
        for j in range(85):
            s=f'E\t{i}\t{j}'
            assert enc(tk,s)==[(table[ch][0][0],(p,p+1)) for p,ch in enumerate(s)]
    c=Counter()
    call=Counter()
    packet=hashlib.sha256()
    class Trace:
        def encode(self,text,add_special_tokens=False):
            if text.startswith('E\t'):
                key=text.split('\t',3)
                trace.append(loc[int(key[1]),int(key[2])])
            return tk.encode(text,add_special_tokens=False)
    with rank_path.open(encoding='utf8') as f,out.open('x',encoding='utf8') as o:
        for i0,d in enumerate(scan()):
            uid,rank=json.loads(next(f))
            assert uid==d['id']
            q,g=d['question'],d['context']
            head=question(q)
            seq=enc(tk,head)
            h=len(seq)
            raw=[head]
            compact_text=[head]
            de=seq.copy()
            off=doff=len(head)
            result=[]
            doc_cost=[]
            loc={}
            prefixes={}
            for i,title in enumerate(g['title']):
                dtext=docs(g,i)
                denc=enc(tk,dtext)
                doc_cost.append(len(denc))
                append(de,denc,doff)
                doff+=len(dtext)
                compact_text.append(dtext)
                title_enc=enc(tk,'\t'+quote(title))
                for j,s in enumerate(g['sentences'][i]):
                    loc[i,j]=len(result)
                    text=record(g,i,j)
                    a,b,e=parts(g,i,j)
                    assert a+b+e==text
                    whole=enc(tk,text)
                    if a not in prefixes:prefixes[a]=enc(tk,a)
                    prefix=prefixes[a]
                    assert prefix==[(table[ch][0][0],(p,p+1)) for p,ch in enumerate(a)]
                    tail=enc(tk,e)
                    joined=prefix.copy()
                    append(joined,title_enc,len(a))
                    append(joined,tail,len(a)+len(b))
                    valid=joined==whole
                    c['fallback']+=int(not valid)
                    c['nonempty_fail']+=int(not valid and bool(title) and bool(s))
                    result.append((len(whole),len(prefix),len(title_enc),len(tail),int(valid)))
                    append(seq,whole,off)
                    raw.append(text)
                    off+=len(text)
            assert seq==enc(tk,''.join(raw))
            assert ''.join(compact_text)==fulltext(q,g) and de==enc(tk,''.join(compact_text))
            trace=[]
            selected,ids,msg=lazy(Trace(),q,g,rank,CAP,'floor',call)
            assert set(selected)<=set(trace) and len(trace)==len(set(trace))
            assert ids==tk.encode(msg,add_special_tokens=False).ids
            assert msg==head+''.join(raw[k+1] for k in selected)
            c.update(questions=1,docs=len(doc_cost),sentences=len(result),
                     all_ids=len(seq),all_bytes=sum(len(s.encode()) for s in raw),
                     head_ids=h,head_bytes=len(head.encode()),
                     compact_ids=len(de),compact_bytes=sum(len(s.encode()) for s in compact_text),
                     picked_ids=len(ids),picked_bytes=len(msg.encode()),picked_rows=len(selected))
            packet.update(len(msg.encode()).to_bytes(4,'big')+msg.encode())
            print(json.dumps([uid,h,doc_cost,result,trace,selected],separators=(',',':')),file=o)
            if (i0+1)%600==0:
                print(i0+1,'questions, peak MiB',checks(),flush=True)
        assert not f.read()
    # Validate only cost totals AFTER obtaining all ranks and packets.
    ref=json.loads((BASE/'openhop_audit.json').read_bytes())
    a=ref['stats']
    assert a['n']==c['questions']==3692
    for key in ['docs','sentences','all_ids','all_bytes','head_ids','head_bytes','compact_ids','compact_bytes']:
        assert c[key]==a[key],(key,c[key],a[key])
    assert call==ref['costs']['256/floor']
    for k,v in [('picked_ids','ids'),('picked_bytes','bytes'),('picked_rows','sentences')]:
        assert c[k]==ref['rows']['256/skim'][v]
    return dict(counts=c,costs=call,packet_sha=packet.hexdigest(),peak_mib=checks(),
                prefix_table={k:v[0][0] for k,v in table.items()},prefix_combinations=850)

if __name__=='__main__':
    assert __debug__
    stage,folder=sys.argv[1:]
    p=Path(folder)
    if stage=='rank':
        result=rankdata(p/'reusepool_rank.tmp')
    else:
        assert stage=='tokens'
        result=token_data(p/'reusepool_rank.tmp',p/'reusepool_tokens.tmp')
    (p/('reusepool_'+stage+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print(stage,result,flush=True)
