"""Controlled English under the existing candidate policy, no model loading.
A strict subset of the pinned BPE sufficient for the generated ASCII strings.
"""
import psutil
proc=psutil.Process()
from pathlib import Path
import re,hashlib,json,sys,tokenizers
from probe import DEFAULT
import flipworld_logic as f
from future_theory_check import game,explicit,oracle
from future_theory_logic import Compatible
from proofext_logic import parse_theory,domain_of

HERE=Path(__file__).resolve().parent
OUT=HERE/'future_theory_surface.json'
PIN='06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'
PATTERN=re.compile(r' ?[A-Za-z]+|\.')
def split(text):
    words=PATTERN.findall(text)
    assert ''.join(words)==text
    return [w.replace(' ','Ġ') for w in words]

def encoder(text):
    # Every BPE merge within a pretoken forms one of its substrings.
    # This ASCII grammar consists only of words with one optional leading
    # space and singleton periods. The pinned pretokenizer agrees exactly.
    path=DEFAULT/'tokenizer.json'
    with path.open('rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==PIN
    words=set(split(text))
    substrings={w[i:j] for w in words for i in range(len(w)) for j in range(i+1,len(w)+1)}
    vocab={}
    ranks={}
    with path.open(encoding='utf8') as fh:
        for line in fh:
            if '"vocab": {' in line:break
        for line in fh:
            if '"merges": [' in line:break
            m=re.fullmatch(r' +"([A-Za-zĠ.]+)": ([0-9]+),?\n',line)
            if m and m[1] in substrings:vocab[m[1]]=int(m[2])
        for rank,line in enumerate(fh):
            if line.strip()!='[':break
            left=next(fh).strip()[1:-2]
            right=next(fh).strip()[1:-1]
            assert next(fh).strip() in (']','],')
            if left+right in substrings:ranks[left,right]=rank
    def merge(w):
        a=list(w)
        while True:
            opts=[(ranks[x,y],i) for i,(x,y) in enumerate(zip(a,a[1:])) if (x,y) in ranks]
            if not opts:break
            _,i=min(opts)
            a[i:i+2]=[''.join(a[i:i+2])]
        return a
    parts={w:merge(w) for w in words}
    assert parts['Ġnot']==['Ġnot'] and vocab['Ġnot']==524
    assert tokenizers.__version__=='0.23.2'
    # Keep the original pipeline except the omitted, unreachable merges
    # and added tokens (all begin '<', never present in this grammar).
    with path.open(encoding='utf8') as f:
        prefix=f.read(20000).split('"vocab": {')[0]
    spec=json.loads(prefix+'"vocab":{},"merges":[]}}')
    assert all(z['content'].startswith('<') for z in spec['added_tokens'])
    spec['added_tokens']=[]
    spec['model']['vocab']=vocab
    spec['model']['merges']=list(ranks)
    rust=tokenizers.Tokenizer.from_str(json.dumps(spec))
    def encode(s):
        z=0
        ids=[]
        offsets=[]
        for w in split(s):
            for part in parts[w]:
                ids.append(vocab[part])
                offsets.append((z,z+len(part)))
                z+=len(part)
        assert z==len(s)
        result=rust.encode(s,add_special_tokens=False)
        assert result.ids==ids and result.offsets==offsets
        return result
    return encode,len(words),len(vocab),len(ranks)

def render(p,h):
    """Swap + and - for A only. Use positive lexical verbs elsewhere.
    Complete the saturation for all extra domain entities from object names.
    """
    inv={v:k for k,v in p.names.items()}
    labels={a[2] for a in p.names}
    names={key:'zz'+chr(97+i) for i,key in enumerate(sorted(labels))}
    entities={'a':'alice','b':'bob','something':'something'}
    def lit(u,predicate,neg=False,with_aux=False):
        subj='something' if u=='something' else 'the '+u
        pred=' does not like ' if neg else ' does like ' if with_aux else ' likes '
        return subj+pred+'the '+names[predicate]
    def emit(a):
        u,_,v,s=inv[a]
        neg=(s=='-')^v.startswith('A')
        return lit(entities[u],v,neg)
    lines=[emit(a)+'.' for a,i,g in p.facts]
    for terms,head,i,g in p.rules:
        if g:continue
        lines.append('If '+' and '.join(emit(a) for a,j in terms)+' then '+emit(head)+'.')
    for i in range(p.n):
        lines.append('If '+lit('something','A'+str(i),True)+' then it likes the '+names['L'+str(i)]+'.')
        for extra in names.values():
            lines.append('If '+emit(p.names[h])+' then '+lit(extra,'L'+str(i))+'.')
    return ' '.join(lines)

def run():
    # nx=1,ny=1; two representative truth tables with and without winning x.
    examples=[]
    for truth in [0b1001,0b1010]:
        p,h=game(1,1,truth)
        text=render(p,h)
        examples.append((truth,text))
    native,words,vocab,ranks=encoder(' '.join(x[1] for x in examples))
    rows=[]
    for truth,text in examples:
        z=native(text)
        clauses,spans=parse_theory(text)
        changes,excluded=f.candidates(text,clauses,spans,z)
        p=f.Program(clauses,changes,{})
        assert p.n==6 and all(x.delete for x in changes)
        assert [x.role for x in changes]==['fact']*3+['premise']*3
        base=oracle(explicit(p,0))
        solutions=[]
        for x in range(64):
            w=[i for i in range(p.n) if x>>i&1]
            raw,ids=f.edit(text,z.ids,changes,w)
            assert ids==native(raw).ids
            q,_=parse_theory(raw)
            assert q==f.revised(clauses,changes,w)
            actual=oracle(explicit(p,x))
            if base!=actual:solutions.append(x)
        k=min((s for s in range(64) if all(s&x for x in solutions)),key=lambda s:(s.bit_count(),s))
        assert k==Compatible(p).minimum()[0]
        assert k&7==7 and (k.bit_count()<=4)==(truth==0b1010)
        rows.append(dict(truth=truth,words=len(text.split()),ids=len(z.ids),domain=len(domain_of(clauses)),
                         edits=p.n,fact_locks=3,worlds=64,bad=len(solutions),optimum=k,kept=k.bit_count(),
                         sample=[text[slice(*spans[c.source])] for c in changes],excluded=excluded))
    return dict(pin=PIN,words=words,vocab=vocab,ranks=ranks,rows=rows,rust=tokenizers.__version__,
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

if __name__=='__main__':
    assert __debug__
    result=run()
    if '--save' in sys.argv:
        with OUT.open('w',encoding='utf8') as fh:print(json.dumps(result,indent=1),file=fh)
    else:assert result==json.loads(OUT.read_bytes())
    print(result)
    mem=proc.memory_info()
    print('PASS affinity',proc.cpu_affinity(),'peak MiB',getattr(mem,'peak_wset',mem.rss)/2**20)
