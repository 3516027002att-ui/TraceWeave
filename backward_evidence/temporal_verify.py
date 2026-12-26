"""Raw native-ID verification for time-dependent joint cuts. No reuse of interval algebra."""
from __future__ import annotations
import json,hashlib,sys,psutil
from collections import defaultdict,Counter
from pathlib import Path
from time import perf_counter
from proofext_joint import edited
from proofext_measure import edit_candidates,replay
from proofext_logic import parse_theory,parse_sentence,dual
from temporal_eval import source,sha,TOKENIZER,BASE
from temporal_logic import graph,solve,bits
from tokenizers import Tokenizer
def main():
    start=perf_counter()
    p,sign=source('test')
    tk=Tokenizer.from_file(str(TOKENIZER))
    c=Counter()
    seen=[]
    digest=hashlib.sha256()
    examples=[]
    length=Counter()
    unique=Counter()
    with p.open(encoding='utf8') as f:
        for line in f:
            d=json.loads(line)
            text=d['theory']
            cls,spans=parse_theory(text)
            keys=tuple(cls)
            g=graph(cls)
            out=solve(g)
            cases=defaultdict(list)
            for qid,q in d['questions'].items():
                goal=parse_sentence(q['question'])[1]
                for atom in (goal,dual(goal)):
                    ans=out[g.lookup[atom]] if atom in g.lookup else None
                    if ans is None:continue
                    t,s,z=ans
                    for pair,(a,b) in z.items():
                        if b>g.n:continue
                        src=tuple(keys[u.bit_length()-1] for u in bits(pair))
                        cases[(atom,src,t,a,b)].append(qid)
            if not cases:continue
            c['source_theories']+=1
            edits=edit_candidates(text,cls,spans,tk,Counter())
            cache={}
            def test(n,src):
                assert 1<=n<=len(keys)
                actual=tuple(i for i in src if keys.index(i)<n)
                if (n,actual) not in cache:
                    prefix=text[:spans[keys[n-1]][1]]
                    ids=tk.encode(prefix,add_special_tokens=False).ids
                    if actual:
                        cache[n,actual]=edited(prefix,edits,actual,ids,tk)
                        c['edited_native_replays']+=1
                        c['native_ids_changed']+=len(actual)
                    else:
                        pc,_=parse_theory(prefix)
                        cache[n,actual]=replay(pc,pc)
                        c['untouched_replays']+=1
                return cache[n,actual]
            for (atom,src,t,a,b),qs in cases.items():
                if not all(i in edits for i in src):
                    c['multi_id_pairs_skipped']+=1
                    continue
                c['distinct_pairs']+=1
                c['distinct_delayed_transient_pairs']+=a>t
                c['pairs_by_question']+=len(qs)
                length[b-a]+=1
                for qid in qs:
                    seen.append((d['id'],qid,t<a))
                path=[]
                # All relevant prefixes, including both sides of every boundary.
                for n in range(1,len(keys)+1):
                    vals=tuple(atom in test(n,key) for key in [(),src[:1],src[1:],src])
                    assert vals[0]==(t<=n)
                    assert (vals==(True,True,True,False))==(a<=n<b),(d['id'],src,t,a,b,n,vals)
                    c['tested_pair_prefixes']+=1
                    c['active_pair_prefixes']+=int(a<=n<b)
                    if not path or path[-1][1]!=vals:path.append((n,vals))
                digest.update(str((d['id'],atom,src,t,a,b,path)).encode())
                if len(examples)<5:
                    examples.append(dict(doc=d['id'],q=qs,atom=atom,sources=src,source_id_edits=[edits[k] for k in src],
                        starts=t,interval=[a,b],events=path))
                key=atom,d['id']
                unique[key]|=1+int(a>t)*2
    c['unique_question_transient']=len({(doc,q) for doc,q,late in seen})
    c['unique_question_delayed_and_transient']=len({(doc,q) for doc,q,late in seen if late})
    c['unique_atom_transient']=len(unique)
    c['unique_atom_delayed_and_transient']=sum(1 for val in unique.values() if val&2)
    stats=json.loads((BASE/'temporal_test.json').read_text('utf8'))['counts']
    assert c['unique_question_transient']==stats['q_transient_native_pair']
    assert c['unique_question_delayed_and_transient']==stats['q_appears_and_lost_native_pair']
    print(c,length,flush=True)
    output=dict(scope='Every transient pair of eligible native one-ID source edits identified by sparse propagation replayed at every sentence prefix including earlier ones. Edits to sources not yet present are inactive. Compare the original, one edit, the other, both. Tokenize the whole edited prefix, verify the exact ID differences, independently reparse the edited text and apply repeated scans. Duplicate signed goals coalesced within theory. Does not search for additional pairs.',
       input_sha=sign,tokenizer_sha=sha(TOKENIZER.read_bytes()),
       code={f:sha((BASE/f).read_bytes()) for f in ['temporal_logic.py','temporal_eval.py','temporal_verify.py','proofext_logic.py','proofext_measure.py','proofext_joint.py']},
       counts=c,durations=length,examples=examples,changes_sha=digest.hexdigest(),elapsed_s=perf_counter()-start,peak_mib=getattr(psutil.Process().memory_info(),'peak_wset',0)/2**20)
    (BASE/'temporal_verify.json').write_text(json.dumps(output,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
