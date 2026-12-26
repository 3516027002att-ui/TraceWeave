"""Exhaustive Chinese counterfactual probe. Only reads local safetensors.

python probe.py --symbolic
python probe.py --model <Mapika/decider-0.8b snapshot> --out results.json
Use --symbolic for the independent finite-domain oracle without transformers.
"""
from __future__ import annotations
import argparse
import itertools as it
import json
import math
from pathlib import Path
import statistics as st
import sys

REV = '1ea54127d3bd52f6d753d9257b32a6380b873907'
DEFAULT = Path.home()/'.cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots'/REV
WORLD = tuple(it.product((0, 1), repeat=4))
ORDERS = tuple(it.product((0, 1), repeat=2))
FIELDS = ('甲的牌', '乙的牌', '红牌去向', '蓝牌去向')
VALUES = ('红蓝', '红蓝', '东西', '东西')
TASKS = ('card', 'hall')
TEAMS = '甲乙'
CHOICES = {'card': ('红牌','蓝牌'), 'hall': ('东厅','西厅')}
KEYS = tuple(it.product(WORLD, ORDERS, range(2), TASKS))

def context(w, order):
    pieces = [f'{t}队拿到{"红蓝"[w[i]]}牌' for i,t in enumerate(TEAMS)]
    routes = [f'{t}牌去{"东西"[w[i+2]]}厅' for i,t in enumerate('红蓝')]
    a,b=order
    return f'{pieces[a]}。{pieces[1-a]}。{routes[b]}，{routes[1-b]}。'

def question(t,task):
    return f'{TEAMS[t]}队'+('拿到什么牌？' if task=='card' else '应去哪个厅？')

def truth(w,t,task):
    return w[t] if task=='card' else w[2+w[t]]

def switch(w,i):
    return tuple(b ^ int(j==i) for j,b in enumerate(w))

def proofs(w,t,task):
    # Every possible completion agrees on the answer. Keep inclusion-minimal sets.
    out=[]
    for k in range(5):
        for ids in it.combinations(range(4),k):
            if any(set(old)<=set(ids) for old in out):
                continue
            if all(truth(v,t,task)==truth(w,t,task) for v in WORLD if all(w[j]==v[j] for j in ids)):
                out.append(ids)
    return out

def symbolic():
    assert len(set(context(w,o) for w,o in it.product(WORLD,ORDERS)))==64
    for w,t,task in it.product(WORLD,range(2),TASKS):
        paths=proofs(w,t,task)
        expected=[(t,)] if task=='card' else [(t,2+w[t])]
        if task=='hall' and w[2]==w[3]:
            expected.append((2,3))
        assert paths==expected
        critical=set.intersection(*map(set,paths))
        flips={j for j in range(4) if truth(w,t,task)!=truth(switch(w,j),t,task)}
        assert critical==flips
    return {'worlds':len(WORLD),'orders':len(ORDERS),'questions_per_task':len(KEYS)//2,
            'distinct_hall_proofs':proofs((0,1,0,1),0,'hall'),
            'same_hall_proofs':proofs((0,1,0,0),0,'hall')}

def render(key, reverse):
    w,o,t,task=key
    a,b=CHOICES[task][::(-1 if reverse else 1)]
    return f'Context:\n{context(w,o)}\n\nQuestion: {question(t,task)}\nOptions:\n(A) {a}\n(B) {b}\nAnswer: ('

def evaluate(snapshot,device,batch):
    import torch,transformers,tokenizers
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(snapshot/'tokenizer.json'))
    enc=lambda x: tok.encode(x, add_special_tokens=False).ids
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.bfloat16 if device.startswith('cuda') and torch.cuda.is_bf16_supported() else torch.float32
    m=AutoModelForCausalLM.from_pretrained(str(snapshot),trust_remote_code=False,local_files_only=True,
        use_safetensors=True,dtype=dtype).eval().to(device)
    labels=[enc(k) for k in 'AB']
    assert all(len(k)==1 for k in labels)
    weight=m.lm_head.weight[[s[0] for s in labels]].detach()
    temperature=json.loads((snapshot/'decider_config.json').read_text(encoding='utf-8'))['temperature']
    bylen={}
    token_rows={}
    for w,o in it.product(WORLD, ORDERS):
        s=context(w,o)
        e=tok.encode(s,add_special_tokens=False)
        spans=[]
        for i in range(4):
            other=enc(context(switch(w,i),o))
            assert len(e.ids)==len(other)
            d=[j for j,(a,b) in enumerate(zip(e.ids,other)) if a!=b]
            assert len(d)==1
            j=d[0]
            a,b=e.offsets[j]
            assert s[a:b]==VALUES[i][w[i]]
            spans.append({'token':s[a:b],'index':j+1,'id':e.ids[j],'char_span':[a,b]})
        token_rows[w,o]=spans
    for key,rev in it.product(KEYS,range(2)):
        ids=enc(render(key,rev))
        bylen.setdefault(len(ids),[]).append((key,rev,ids))
        for i in range(4):
            v=(switch(key[0],i),*key[1:])
            alt=enc(render(v,rev))
            assert len(ids)==len(alt) and sum(a!=b for a,b in zip(ids,alt))==1
    raw={}
    with torch.inference_mode():
        for size,items in sorted(bylen.items()):
            for start in range(0,len(items),batch):
                b=items[start:start+batch]
                x=torch.tensor([a[2] for a in b],device=device)
                h=m.model(input_ids=x,use_cache=False).last_hidden_state[:,-1,:]
                z=torch.nn.functional.linear(h,weight).float()/temperature
                for (key,rev,_),(a,c) in zip(b,z.cpu().tolist()):
                    raw[key,rev]=(a-c)*(-1 if rev else 1)
    # Positive log-odds favour red/east. Symmetrise A/B label bias.
    logits={k:st.mean([raw[k,0],raw[k,1]]) for k in KEYS}
    info={'snapshot':snapshot.name,'model':'Mapika/decider-0.8b','device':str(device),
          'dtype':str(dtype),'temperature':temperature,'batch':batch,'torch':torch.__version__,
          'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,
          'forward_examples':len(raw),'distinct_prompt_lengths':sorted(bylen)}
    return info,token_rows,raw,logits

def acc(y,z):
    return 0.5 if z==0 else float(y==int(z<0))

def measure(token_rows,raw,logits):
    rows=[]
    for k in KEYS:
        w,o,t,task=k
        y=truth(w,t,task)
        delta=[]; pivots=[]
        for i in range(4):
            alt=(switch(w,i),o,t,task)
            delta.append((1-2*y)*(logits[k]-logits[alt]))
            pivots.append(truth(alt[0],t,task)!=y)
        # Independent conditional truth and model evidence remain separate.
        rows.append(dict(world=''.join(map(str,w)),order=''.join(map(str,o)),team=t,task=task,
            context=context(w,o),question=question(t,task),tokens=token_rows[w,o],
            answer=CHOICES[task][y],log_odds=[raw[k,0],raw[k,1]],correct=acc(y,logits[k]),
            margin=(1-2*y)*logits[k],effects=delta,pivotal=pivots,proofs=proofs(w,t,task)))
    return rows

def win(a,b):
    return 1 if a>b else 0 if a<b else 0.5

def report(rows):
    by_key={(r['world'],r['order'],r['team'],r['task']):r for r in rows}
    def pair_ok(r,i):
        w=''.join(map(str,switch(tuple(map(int,r['world'])),i)))
        other=by_key[w,r['order'],r['team'],r['task']]
        assert (r['answer']!=other['answer'])==r['pivotal'][i]
        signed=(r['margin']-r['effects'][i])*(-1 if r['pivotal'][i] else 1)
        assert math.isclose(signed,other['margin'],abs_tol=1e-9)
        # Require both to beat chance strictly. The correct label can stay the same.
        return float(r['margin']>0 and other['margin']>0)
    stats={}
    for group in ('card','hall','hall_distinct','hall_same'):
        s=[r for r in rows if r['task']==group.split('_')[0] and
            ('_' not in group or (r['world'][2]!=r['world'][3])==(group=='hall_distinct'))]
        mean=lambda f: st.mean(f(r) for r in s)
        u=lambda r: r['team']
        v=lambda r: 2+int(r['world'][u(r)])
        diff=lambda r,i:abs(r['effects'][i])
        stats[group]=dict(n=len(s),correct_credit=sum(r['correct'] for r in s),accuracy=mean(lambda r:r['correct']),
            ties=sum(r['correct']==0.5 for r in s),
            team_rank=mean(lambda r:win(diff(r,u(r)),diff(r,1-u(r)))),
            route_rank=mean(lambda r:win(diff(r,v(r)),diff(r,5-v(r)))),
            mean_abs_change=[mean(lambda r:diff(r,f(r))) for f in (u,lambda r:1-u(r),v,lambda r:5-v(r))],
            correct_both_option_orders=mean(lambda r:float(min(r['log_odds'])>0 if r['answer'] in ('东厅','红牌') else max(r['log_odds'])<0)),
            pair_exact_team=mean(lambda r:pair_ok(r,u(r))),
            pair_exact_route=mean(lambda r:pair_ok(r,v(r))))
    return stats

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=DEFAULT)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('results.json'))
    parser.add_argument('--symbolic',action='store_true')
    args=parser.parse_args()
    sym=symbolic()
    print(sym,flush=True)
    if args.symbolic:return
    meta,token_rows,raw,logits=evaluate(args.model,args.device,args.batch)
    rows=measure(token_rows,raw,logits)
    stats=report(rows)
    print(json.dumps(dict(meta=meta,summary=stats),indent=2,ensure_ascii=False))
    args.out.write_text(json.dumps(dict(meta=meta,fields=FIELDS,oracle=sym,summary=stats,rows=rows),
        ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
