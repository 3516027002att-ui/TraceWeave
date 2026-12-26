"""When generator already supplied its native ID stream, avoid re-encoding.
All references synthetic replays of the *token input* interface. No inference.
Original bytes, token intervals and char offsets audited separately.
"""
from __future__ import annotations
import json, random, statistics as st, sys, itertools, hashlib, platform, time
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import psutil
from evidence_units import BASE, TOKENIZER, REV, load, nr, tokenize, Units, fingerprints, ns
from stream_workload import make_inputs, DEFAULT_DOCS

# Inverse of GPT-style reversible byte -> printable Unicode transformation.
visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
dec={chr(i):i for i in visible}
for i,b in enumerate(b for b in range(256) if b not in set(visible)):
    dec[chr(256+i)]=b
assert sorted(dec.values())==list(range(256))

class Table:
    def __init__(self,tk):
        self.tk=tk
        self.limit=tk.get_vocab_size(with_added_tokens=False)
        self.table={}
    def lookup(self,k):
        if k in self.table: return self.table[k]
        if k>=self.limit or k<0:
            raise ValueError('Control tokens need an explicit model-specific policy.')
        raw=bytes(dec[c] for c in self.tk.id_to_token(k))
        try:
            s=raw.decode('utf8')
        except UnicodeDecodeError:
            s=None
        self.table[k]=s,raw
        return s,raw
    def run(self,ids):
        table=self.table
        out=[]
        spans=[]
        owner=[]
        i0=0
        prefix=b''
        j=0
        for i,k in enumerate(ids):
            s,b= table[k] if k in table else self.lookup(k)
            if prefix or s is None:
                prefix+=b
                try:
                    s=prefix.decode('utf8')
                except UnicodeDecodeError as e:
                    if e.reason!='unexpected end of data': raise
                    continue
                prefix=b''
            out.append(s)
            owner.extend([len(spans)]*len(s))
            spans.append((j,j+len(s),i0,i+1))
            j+=len(s)
            i0=i+1
        if prefix:
            raise ValueError("truncated UTF-8 stream")
        return ''.join(out),Units(spans,ids,owner)

def oracle_bytes(tk,ids,table):
    # UTF-8 leading bytes give the exact character positions independently of
    # the stream decoder. A group ends exactly at an ID boundary that does
    # not cut a character.
    raw=b''.join(table.lookup(k)[1] for k in ids)
    chars=raw.decode("utf8")
    assert tk.decode(ids,skip_special_tokens=False)==chars
    boundaries={0:0}
    p=0
    for j,c in enumerate(chars):
        p+=len(c.encode())
        boundaries[p]=j+1
    spans=[]
    p=0
    last=0
    j0=0
    for i,k in enumerate(ids):
        p+=len(table.lookup(k)[1])
        if p in boundaries:
            spans.append((j0,boundaries[p],last,i+1))
            last=i+1
            j0=boundaries[p]
    return chars,spans

def changed_streams(tk,ss):
    # Intervention is deterministic and constrained to valid vocabulary IDs.
    out=[]
    for s in ss:
        ids=tk.encode(s,add_special_tokens=False).ids
        bychar=list(itertools.chain.from_iterable(tk.encode(c,add_special_tokens=False).ids for c in s))
        out.append((s,ids,bychar))
    return out

def digest_record(h,s,u):
    h.update(s.encode())
    h.update(str(u.spans).encode())
    h.update(str(u.ids).encode())

def audit(tk,rows,interventions):
    table=Table(tk)
    cnt=Counter()
    witnesses=[]
    h=hashlib.sha256()
    for s,ids,ref in rows:
        text,z=table.run(ids)
        assert s==text
        assert z.spans==ref.spans and z.ids==ref.ids and z.owner==ref.owner
        cnt.update(canonical_records=1,canonical_ids=len(ids),canonical_units=len(z.spans),
                   shared_character_units=sum(m-j>1 for _,_,j,m in z.spans))
        digest_record(h,text,z)
    for s,orig,bychar in interventions:
        wc,sp=oracle_bytes(tk,bychar,table)
        text,z=table.run(bychar)
        assert s==wc==text and z.spans==sp
        retok=tk.encode(text,add_special_tokens=False).ids
        assert retok==orig
        cnt.update(alternatives=1,alternative_ids=len(bychar),
                   roundtrip_alters_ids=int(retok!=bychar),
                   roundtrip_alters_count=int(len(retok)!=len(bychar)))
        digest_record(h,text,z)
    for s in ('不得','只有','经营者','甲囧𨫥','不支持'):
        original=tk.encode(s,add_special_tokens=False).ids
        other=list(itertools.chain.from_iterable(tk.encode(c,add_special_tokens=False).ids for c in s))
        val,ref=oracle_bytes(tk,other,table)
        text,z=table.run(other)
        assert val==text and z.spans==ref
        witnesses.append(dict(text=s,canonical=original,alternative=other,units=z.spans))
    simple=0
    for k in table.table:
        if table.table[k][0] is None: simple+=1
    cnt.update(vocabulary_entries=len(table.table),partial_bytes_entries=simple)
    for bad in ([table.limit],[-1]):
        try: table.run(bad)
        except ValueError: pass
        else: raise AssertionError
    return dict(cnt),witnesses,h.hexdigest()

def run(tk,rows,method,known=None):
    # Contract: return original IDs plus aligned code-point intervals/ownership.
    # IDs with text supplied use the same model vocabulary identity throughout.
    table=Table(tk) if known is None else known
    data=[]
    if method=='text_bpe':
        for s,_,_ in rows:
            data.append((s,tokenize(tk,s)))
    elif method in ('ids_cold','ids_hot'):
        for _,ids,_ in rows:
            data.append(table.run(ids))
    elif method=='decode_reencode':
        for _,ids,_ in rows:
            raw=tk.decode(ids,skip_special_tokens=False)
            data.append((raw,tokenize(tk,raw)))
    elif method=='offsets_supplied':
        # Return a view, not a per-unit rescan. Operation counts are explicit.
        for s,_,u in rows: data.append((s,u))
    else: raise ValueError(method)
    return data

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--reps',type=int,default=5)
    args=p.parse_args()
    t0=ns()
    tk=Tokenizer.from_file(str(TOKENIZER))
    texts=[s for _,_,d,_ in load() for s in d.values()]
    local,files=make_inputs(DEFAULT_DOCS)
    src=json.loads((BASE/'stream_results.json').read_text('utf8'))
    changes_from_first=sorted(x for x in set(src["files"])|set(files) if src["files"].get(x)!=files.get(x))
    previous=BASE/'native_stream_results.json'
    if previous.exists():
        assert json.loads(previous.read_text(encoding='utf8'))['markdown_files']==files, "Do not overwrite a different dated replay."
    bench={}
    rng=random.Random(4157)
    for name,ss in [('laws',texts),('markdown',local)]:
        rows=[]
        # NFC changes can alter offsets; reject out-of-contract records.
        skipped=Counter()
        for s in ss:
            ids=tk.encode(s,add_special_tokens=False).ids
            if tk.decode(ids,skip_special_tokens=False)!=s:
                skipped['normalization']+=1
                continue
            if any(k>=tk.get_vocab_size(with_added_tokens=False) for k in ids):
                skipped['special_records']+=1
                continue
            u=tokenize(tk,s)
            rows.append((s,ids,u))
        selected=[s for s,_,_ in rows[::8]]
        changes=changed_streams(tk,selected)
        stats,examples,sha=audit(tk,rows,changes)
        hot=Table(tk)
        for _,ids,_ in rows: hot.run(ids)
        samples= {k:[] for k in ('text_bpe','ids_cold','ids_hot','decode_reencode','offsets_supplied')}
        for rep in range(args.reps+1):
            order=list(samples)
            rng.shuffle(order)
            for method in order:
                a=ns()
                data=run(tk,rows,method,hot if method=='ids_hot' else None)
                ms=(ns()-a)/1e6
                assert len(data)==len(rows)
                for (out,u),(s,ids,ref) in zip(data,rows):
                    assert out==s and u.spans==ref.spans and u.ids==ids and u.owner==ref.owner
                del data
                if rep: samples[method].append(ms)
        costs={k:{"ms":st.median(v),"samples_ms":v} for k,v in samples.items()}
        bench[name]={"excluded":dict(skipped),"checked":stats,"ms":costs,"proof_sha256":sha,
            "distinct_observed_ids":len(hot.table),"u32_id_bytes":4*stats["canonical_ids"],
            "u32_two_offset_bytes":8*stats["canonical_ids"]}
        print(name,stats,{k:round(v["ms"],4) for k,v in costs.items()},skipped,flush=True)
    nr.dump(BASE/'native_stream_results.json',{
        'plan':'Canonical prerecorded record IDs and valid alternative ID sequences. Every eighth in-scope record retokenized per code point to construct a different legal stream. Not a sample of actual model decoding. Same vocabulary, no control tokens, no normalization changes, complete UTF8 at record end. Re-encoding assesses canonical cost only.',
        'scope':'Per-record CPU alignment from pre-loaded text or IDs to native intervals. No ranking, model, network, IPC or token generation. Hot uses a precomputed observed-ID dictionary. Offsets supplied is a reference-only lower bound, costs to produce/transfer the alignment are excluded. Reuse rows across methods but allocation and table cold start included unless marked hot.',
        'source_sha':fingerprints('native_stream.py','stream_results.json','evidence_units.py','natural_ref_sources.json'),
        "tokenizer":REV,"python":platform.python_version(),"inputs":bench,
        "markdown_files":files,"changes_from_first_stream":changes_from_first,
        "witnesses":examples,"peak_mib":getattr(psutil.Process().memory_info(),'peak_wset',0)/2**20,
        "elapsed_s":(ns()-t0)/1e9})
if __name__=='__main__': main()
