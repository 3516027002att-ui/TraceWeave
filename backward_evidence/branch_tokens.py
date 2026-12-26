"""Native one-token interventions in a fixed, closed event grammar.

No model weights. The decoder recognizes only complete records from the fixed
lexicon by native token IDs. No parser generalization is being measured.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
from tokenizers import Tokenizer
import tokenizers
import psutil
import branch_logic as bl
from probe import DEFAULT,REV

OUT=Path(__file__).resolve().parent
RECORDS=(
    ("甲组反对。","甲组赞成。"),
    ("乙组反对。","乙组赞成。"),
    ("采用甲组。","采用乙组。"),
    ("本地取正。","本地取反。"),
    ("假设为真。","假设为假。"),
)
TOMBSTONES=("甲组撤回。","乙组撤回。")
PAIRS={"select":RECORDS[2],"local_negation":RECORDS[3],"global_assumption":RECORDS[4],
       "retract_source":TOMBSTONES,"vote_a":RECORDS[0],"vote_b":RECORDS[1]}
QUESTION="项目能通过吗？"


def evaluate(values,slots,edit):
    """Independent truth-table formula for this closed binary grammar."""
    values=list(values)
    slots=list(slots)
    key,event=edit
    values[key],slots[key]=event
    a,b,r,l,h=values
    val=b if r else a
    if val is not None:
        if l:
            val=1-val
        if h:
            val=1-val
    return (val,slots[2],slots[r],slots[3],slots[4])


def main():
    start=time.perf_counter()
    path=DEFAULT/"tokenizer.json"
    fingerprint=sha256(path.read_bytes()).hexdigest()
    tk=Tokenizer.from_file(str(path))
    def encode(s):
        return tuple(tk.encode(s,add_special_tokens=False).ids)
    mapping={encode(text):(i,bit) for i,pair in enumerate(RECORDS) for bit,text in enumerate(pair)}
    mapping.update({encode(text):(i,None) for i,text in enumerate(TOMBSTONES)})
    assert len(mapping)==12
    reverse={v:k for k,v in mapping.items()}
    counts=Counter()
    types=defaultdict(Counter)
    examples={}
    records=[]
    answers=defaultdict(Counter)
    activated=[]
    for values in product((0,1),repeat=5):
        parts=[RECORDS[i][v] for i,v in enumerate(values)]
        prefix="".join(parts)
        root_tokens=encode(prefix)
        root=tuple((key,(value,i+1)) for i,s in enumerate(parts)
                    for key,value in [mapping[encode(s)]])
        assert root_tokens==sum((reverse[i,v] for i,v in enumerate(values)),())
        for kind,pair in PAIRS.items():
            full=[encode(prefix+edit+QUESTION) for edit in pair]
            assert len(full[0])==len(full[1])
            diff=[i for i,(a,b) in enumerate(zip(*full)) if a!=b]
            assert len(diff)==1 and diff[0]>=len(root_tokens)
            edits=[]
            expected=[]
            for j,edit in enumerate(pair):
                update=full[j][len(root_tokens):-len(encode(QUESTION))]
                assert update==encode(edit) and full[j]==root_tokens+update+encode(QUESTION)
                key,value=mapping[update]
                edits.append((j,key,(value,6+j),(0,)))
                expected.append(evaluate(values,[1,2,3,4,5],(key,(value,6+j))))
                answers[edit][expected[-1][0]]+=1
            p=bl.Program(kind,1,2,1,root,tuple(edits))
            machine=bl.ProofMemo(p)
            obs=[machine.step(*e)[0] for e in edits]
            assert obs==expected==[r[0] for r in bl.oracle(p)]
            assert not bl.errors(p,[(a,) for a in obs],[(s,) for s in expected])["sibling_ids"]
            if obs[0][0]!=obs[1][0]:
                cls="unknown_transition" if any(x[0] is None for x in obs) else "flip"
            elif obs[0][1:]!=obs[1][1:]:
                cls="same_value_different_chain"
            else:
                cls="ignored"
            types[kind][cls]+=1
            counts[cls]+=1
            counts["pairs"]+=1
            counts["full_positions_both_sides"]+=sum(map(len,full))
            counts["shared_prefix_positions_once_per_pair"]+=len(root_tokens)
            pos=diff[0]
            e=dict(prefix=prefix,alternatives=pair,query=QUESTION,changed_index_zero_based=pos,
                   changed_ids=[x[pos] for x in full],changed_tokens=[tk.decode([x[pos]]) for x in full],
                   answers=[x[0] for x in obs],trace_ids=[x[1:] for x in obs])
            examples.setdefault(kind+"_"+cls,e)
            records.append(e)
            activated.append(sum(machine.counts.get(k,0) for k in ("routes","locals","outputs")))
    assert counts["pairs"]==192 and counts["flip"]==112 and counts["ignored"]==32
    assert counts["unknown_transition"]==32 and counts["same_value_different_chain"]==16
    best=sum(max(v.values()) for v in answers.values())
    totals=dict(task="12-record lexicon, trivalent withdrawal, branch-local proof tokens, identical question",
       tokenizer_revision=REV,tokenizer_sha256=fingerprint,tokenizers=tokenizers.__version__,
       script_hash=sha256(Path(__file__).read_bytes()).hexdigest(),
       corpus_hash=sha256(json.dumps(records,ensure_ascii=False).encode()).hexdigest(),
       worlds=32,counts=dict(counts),per_edit={k:dict(v) for k,v in types.items()},
       distinct_edit_texts=len(answers),edit_text_only_best_correct=best,
       joint_correct=len(records)*2,sibling_id_errors=0,
       proof_memo_evaluations=sum(activated),examples=examples,
       elapsed_s=time.perf_counter()-start,peak_working_set_mib=psutil.Process().memory_info().peak_wset/1048576)
    (OUT/"branch_token_results.json").write_text(json.dumps(totals,indent=1,ensure_ascii=False)+"\n",encoding="utf8")
    print({k:v for k,v in totals.items() if k!="examples"},flush=True)


if __name__=="__main__":
    main()
