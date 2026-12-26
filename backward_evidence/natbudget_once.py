"""Protocol-specific direct assembly of token IDs. Always checked against full tokenizer."""
from natbudget_main import (BASE,DEFAULT,SEED,LEVELS,rows,data,Tokenizer,Cost,split,query,Graph,
                            Counter,defaultdict,json,sys,now,median,process_time,sha256,
                            make,indices,exact,individual,canonical,greedy)
from natbudget_select import candidates
from natbudget_wire import LETTERS,line,header,queryline
from natbudget_pool import pool_exact,encode,verify,receive
from natbudget_audit import prep

MODES=('pool','independent','mapped')


def encode_ids(tk,s):
    return tk.encode(s,add_special_tokens=False).ids


class SparseCost(Cost):
    """Only price fragments occurring in some maximal-workload candidate proof.
    The partial per-index cost is never used outside the set of priced raw rows.
    """
    def __init__(self,parts,options,tk):
        relevant=0
        for opts in options:
            for m in opts:
                relevant|=m
        self.lines={i:line(parts[i],i) for i in indices(relevant)}
        self.ids={i:encode_ids(tk,r) for i,r in self.lines.items()}
        self.tok={i:len(v) for i,v in self.ids.items()}
        self.nbytes={i:len(r.encode('utf8')) for i,r in self.lines.items()}
        self.memo={0:(0,0)}


def codebook(tk):
    lut=[encode_ids(tk,' '+c) for c in LETTERS]
    assert all(len(v)==1 for v in lut)
    lut=[v[0] for v in lut]
    assert len(set(lut))==len(lut)
    return lut


def fast(text,qs,tk,lut,model,method,cap):
    """No document cache. Derive proofs, tokenize relevant rows, assemble once."""
    parts=split(text)
    items=tuple(map(query,qs))
    opts=candidates(Graph(parts,model),items)
    c=SparseCost(parts,opts,tk)
    if method=='pool':
        selected=list(indices(pool_exact(opts,c,cap)))
        masks=(0,)*len(qs)
        tag='EV2'
    elif method=='independent':
        masks=individual(canonical(opts,c),c,cap)
        selected=[i for m in masks for i in indices(m)]
        tag='EV1'
    elif method=='mapped':
        masks=exact(opts,c,cap)[0]
        selected=sorted({i for m in masks for i in indices(m)})
        tag='EV1'
    else:
        raise ValueError(method)
    first=tag+header(text)[3:]
    ids=encode_ids(tk,first)
    fixed=len(ids)
    lines=[first]
    for i in selected:
        lines.append(c.lines[i])
        ids.extend(c.ids[i])
    for i,(q,m) in enumerate(zip(qs,masks)):
        empty=queryline(i,q,0)
        tokens=encode_ids(tk,empty)
        fixed+=len(tokens)
        if m:
            tokens[-1:-1]=[lut[j] for j in indices(m)]
        ids.extend(tokens)
        lines.append(queryline(i,q,m) if m else empty)
    wire=''.join(lines).encode('utf8')
    return wire,ids,fixed+sum(c.tok.values()),len(c.tok)


def timed(text,qs,tk,lut,model,cap,control):
    modes=tuple((v,m) for v in ('original','fast') for m in MODES)
    times=defaultdict(list)
    for j in range(len(modes)):
        for v,m in modes[j:]+modes[:j]:
            t0=now()
            if v=='original':
                wire,n=encode(text,qs,tk,model,m,cap)
            else:
                wire,ids,_,_=fast(text,qs,tk,lut,model,m,cap)
                n=len(ids)
            t1=now()
            answers=receive(wire,model)
            t2=now()
            assert (wire,n,answers)==control[m]
            times[v+'_'+m+'_tx'].append(t1-t0)
            times[v+'_'+m+'_both'].append(t2-t0)
    return {k:int(median(v)) for k,v in times.items()}


def main(splitname):
    start=process_time()
    path,meta=data(splitname)
    tk=Tokenizer.from_file(str(DEFAULT/'tokenizer.json'))
    lut=codebook(tk)
    model=json.loads((BASE/'natrewrite_model.json').read_text(encoding='utf8'))['model']
    totals=defaultdict(Counter)
    timing=defaultdict(Counter)
    for z,row in enumerate(rows(path)):
        text=row['theory']
        parts=split(text)
        for group,records in prep(row).items():
            qs=tuple(q['question'] for q in records)
            cost=Cost(text,parts,qs,tk)
            for level,cap in LEVELS.items():
                methods=MODES if level=='middle' else ('pool',)
                control={}
                for m in methods:
                    wire,ids,price,n=fast(text,qs,tk,lut,model,m,cap)
                    expected,n_ids=encode(text,qs,tk,model,m,cap)
                    assert expected==wire and n_ids==len(ids)
                    assert ids==encode_ids(tk,wire.decode('utf8'))
                    assert tk.decode(ids,skip_special_tokens=False).encode('utf8')==wire
                    out=receive(wire,model)
                    control[m]=wire,n_ids,out
                    totals[f'{group}_{level}_{m}'].update(batches=1,relevant_rows=n,all_rows=len(parts),
                              native_ids=n_ids,wire_bytes=len(wire),
                              original_units_tokenized=cost.fixed[0]+sum(cost.tok)+n_ids,
                              fast_units_tokenized=price)
                if level=='middle' and z%12==0:
                    counter=timing[group]
                    counter.update(timed(text,qs,tk,lut,model,cap,control))
                    counter['batches']+=1
    hashes={f:sha256((BASE/f).read_bytes()).hexdigest() for f in
           ['natbudget_once.py','natbudget_main.py','natbudget_wire.py',
            'natbudget_select.py','natbudget_pool.py','natbudget_audit.py','natrewrite_model.json']}
    report=dict(scope='OWA/NatLang, exploratory. Fast and original transmit bit-for-bit identical UTF8 and native IDs. All middle-budget encoders checked on both workloads, tight and large for shared pool only. Fast tokenizes each relevant unique source record and fixed header/question once and uses a 26-letter tokenizer-specific shared dictionary for mappings. Original prices all evidence lines and fixed rows then tokenizes full output. Units tokenized is tokenizer output work, not communication cost or transformer tokens.',
                hashes=hashes,tokenizer_hash=sha256((DEFAULT/'tokenizer.json').read_bytes()).hexdigest(),
                seed=SEED,source=meta,counts=totals,
                timing='Every twelfth document, six rotated measurements, mean of per-document medians in ns. Includes final UTF8 and token IDs. End-to-end uses ordinary wire decoding and receiver once per batch. Original timing does not retain IDs. Shared tokenizer model and 26-token mapping initialized beforehand. No disk, normalization checks, official replay, or neural inference in timed section.',
                means_ns={k:{a:round(v/t['batches']) for a,v in t.items() if a!='batches'} for k,t in timing.items()},
                timed_batches=timing['distinct12']['batches'],cpu_s=round(process_time()-start,3))
    (BASE/f'natbudget_once_{splitname}.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(report['means_ns'],report['cpu_s'])
    print(totals['distinct12_middle_pool'])


if __name__=='__main__':
    assert sys.argv[1] in ('dev','test')
    main(sys.argv[1])

