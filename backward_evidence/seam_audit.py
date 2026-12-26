"""Differential tests, full replay at each prefix. Run without -O."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from itertools import product
import hashlib, json, random, platform, time, sys, unicodedata
from seam_core import *
from evidence_units import load, nr, BASE, fingerprints
from stream_workload import make_inputs, DEFAULT_DOCS
import psutil
SEED=334109
def audit(tk,ctrl,rows,block=1,broken=True,step=0):
    counts=Counter()
    cases={}
    rng=random.Random(SEED)
    outputs=hashlib.sha256()
    for ix,s in enumerate(rows):
        modes=['join','floor']+(['one','split'] if broken else [])
        model={k:Stream(tk,ctrl,k) for k in modes}
        patches={k:[] for k in modes[:2]}
        before=[]
        failed=set()
        start=0
        counts['records']+=1
        counts['total_chars']+=len(s)
        while start<len(s):
            n=min(len(s),start+(block if block else rng.randint(1,17)))
            part=s[start:n]
            oracle=encode(tk,s[:n])
            changed=0
            k=0
            while k<min(len(before),len(oracle)) and before[k]==oracle[k]: k+=1
            changed=len(before)-k
            counts['prefixes']+=1
            counts['oracle_ids']+=len(oracle)
            counts['oracle_retract']+=changed
            counts['oracle_emit']+=len(oracle)-k
            counts['max_retract']=max(counts['max_retract'],changed)
            counts['any_retract']+=changed>0
            counts['multi_retract']+=changed>1
            if changed>1 and 'multi' not in cases:
                cases['multi']=dict(prefix=s[max(0,start-20):start],new=part,prior=before[k:],after=oracle[k:])
            for m,live in model.items():
                pop,push=live.append(part)
                if m in patches:
                    p=patches[m]
                    if pop: del p[-pop:]
                    p.extend(push)
                    assert pop==changed and p==oracle and tuple(p)==live.materialize(),(ix,m,repr(s[:n]),part,live.snapshot(),p,oracle)
                elif live.materialize()!=tuple(oracle):
                    failed.add(m)
                    counts['bad_prefix_'+m]+=1
                    if m not in cases: cases[m]=dict(left=s[max(0,start-35):start],new=part,wrong=live.materialize()[-9:],right=oracle[-9:])
            counts['complete_fallback_prefixes']+=int(model['join'].fallback)
            before=oracle
            start=n
        for m in failed: counts['bad_record_'+m]+=1
        for m in modes[2:]:counts['bad_final_'+m]+=model[m].materialize()!=tuple(before)
        outputs.update(str(before).encode())
        if step and ix%step==step-1:print('audited',ix+1,counts['prefixes'],flush=True)
    return dict(counts=counts,witnesses=cases,final_sha=outputs.hexdigest())

def challenge(tk,ctrl):
    examples=['甲囧𨫥设备','????\\','가각각나다','切分A\u0301规则','é正常e\u0301\u0300e','T\u0308\u0323a','n\u0345\u0313',
              'A🤝🏽💻','x\u200d🐈妹妹','一\t中文 \r\n  \t \r  !A1','\u3000'*23+'。  ',
              'x'+"'ll're'll've's't'm'd"+'zh', 'A   \n \t\n    letter','𠮷😀👍⚠️','\x00 0A\u2028B',
              '人力资源社会保障制度','an'+'jutkan','应当经审批方可实施','控诉方在审理结束时不同意该意见',
              'only if and only when','\t' *95+'\n'+ ' '*35+'S', '!'*71+'?AA',
              '中'*173,'abcdefghijklmnopqrstuvwxyz'*4,' '*191+'abc','x<|im_sta未闭合z']
    for added in tk.get_added_tokens_decoder().values():
        v=added.content
        examples.extend(['alpha '+v+'beta>下文', '<'+v+'<'+v, 'x'+v[:-1]+'x'+v])
    return examples

def random_rows(rng):
    atoms=['一','的','于','法','人','力','资','源','条','A','b','v','r','i','s','m','ll','llama','d','re','t',
        '0','9',"'",'!',".",',','?','≤',' ','①','“','x','–','。','，','；','<=','\t','\n','\r',' ','   ',
        ' \n  ','😉','👍','<thi','nk>','Z','ω','\u3000','\x00','//','é','e\u0301','\x0b','µ','ζ','₀','~']
    for _ in range(1000):
        yield ''.join(rng.choices(atoms,k=rng.randint(3,75)))
    letters='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ汉语中文哲学材料相关有多少信息可以保留中国社会主义人民政府'
    for _ in range(600): yield ''.join(rng.choices(letters,k=rng.randint(10,100)))

def cases_joins(tk,ctrl):
    rng=random.Random(SEED)
    checked=Counter()
    for _ in range(800):
        alphabet='的经营者不得他人实施人力资源社会保障法甲乙丙ABCdefghijabcdefghijklm01234567890a\t \n\'lre!，;'
        s=''.join(rng.choices(alphabet,k=rng.randint(1,75)))+rng.choice(['不得','经营','<thin','，','e','机构','  \r\n ','a\'r',"won'"])
        r=Stream(tk,ctrl)
        r.append(s)
        root=r.snapshot()
        expected=tuple(encode(tk,s))
        tails=[rng.choice(['得','者','k>','\u0301','ll','e','!','\r','   '])+''.join(rng.choices(alphabet,k=rng.randint(4,16))) for b in range(4)]
        live=[Stream(tk,ctrl,root=root) for b in tails]
        copy=[list(expected) for b in tails]
        for i in range(max(map(len,tails))):
            order=list(range(len(tails)))
            rng.shuffle(order)
            for b in order:
                if i>=len(tails[b]):continue
                pop,push=live[b].append(tails[b][i])
                if pop: del copy[b][-pop:]
                copy[b].extend(push)
                assert root.tokens==expected
                assert copy[b]==encode(tk,s+tails[b][:i+1])
                assert tuple(copy[b])==live[b].materialize()
                checked['updates']+=1
                checked['reopens_root']+=live[b].limit<len(expected)
        checked['forks']+=1
    return dict(checked)

def main():
    t=time.perf_counter()
    assert __debug__
    tk=tokenizer()
    ctrl=controls(tk)
    laws=[s for _,_,d,_ in load() for s in d.values()]
    docs,files=make_inputs(DEFAULT_DOCS)
    tests={}
    for name,samples,block in [('adversarial',challenge(tk,ctrl),1),
                                ('small_exhaustive',map(''.join,product('a1 \n\'r，',repeat=5)),1),
                                ('fuzz',random_rows(random.Random(SEED)),0),
                                ('laws',laws,1),('markdown',docs,1)]:
        tests[name]=audit(tk,ctrl,samples,block,step=1000 if name in ('laws','markdown') else 0)
        print(name,tests[name]['counts'],flush=True)
    forks=cases_joins(tk,ctrl)
    print('forks',forks,flush=True)
    out=dict(tokenizer_sha=SHA,version=tokenizers.__version__,python=platform.python_version(),
        code=fingerprints('seam_audit.py','seam_core.py','natural_ref_sources.json','natural_ref.py','stream_workload.py'),
        plan='All code point prefixes for short exhaustive, adversarial and complete legal and Markdown records. Fuzz uses random 1..17 character appends. Both supported streams checked against complete native IDs and offsets and minimal edit patch at every append. Incorrect one-unit and chunk-only controls scored separately. Fallback is repeated full native tokenization. Sibling test interleaved, not wall concurrency.',
        tests=tests,forks=forks,markdown=files,seed=SEED,
        peak_mib=getattr(psutil.Process().memory_info(),'peak_wset',0)/2**20,seconds=time.perf_counter()-t)
    nr.dump(BASE/'seam_audit.json',out)
if __name__=='__main__': main()
