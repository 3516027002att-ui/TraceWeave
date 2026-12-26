"""Freeze or independently reparse all altered theories using the real native tokenizer."""
import os
for var,val in [('TOKENIZERS_PARALLELISM','false'),('RAYON_NUM_THREADS','1'),('OMP_NUM_THREADS','1')]:
    os.environ[var]=val
import hashlib,sys,time,json,psutil,platform
from collections import Counter
from pathlib import Path
from probe import DEFAULT
from proofext_fetch import CACHE
from proofext_measure import replay
import flipworld_logic as f
P=psutil.Process()
P.cpu_affinity([P.cpu_affinity()[-1]])
BASE=Path(__file__).resolve().parent
DATA=CACHE/'OWA-depth-5-meta-test.jsonl'
TOKEN=DEFAULT/'tokenizer.json'
LOCK=BASE/'flipworld_audit_lock.json'
INDEX=BASE/'flipworld_index.jsonl'
OUT=BASE/'flipworld_audit_results.json'
def digest(path):
    with path.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def config():
    data=digest(DATA)
    tok=digest(TOKEN)
    assert data=='c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842'
    assert tok=='06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'
    return dict(data=data,tokenizer=tok,code={x:digest(BASE/x) for x in ['flipworld_audit.py','flipworld_logic.py','proofext_logic.py','proofext_measure.py','probe.py','proofext_fetch.py']},
      split='Only previously inspected ProofWriter OWA-depth-5 meta test, exploratory. All documents, original questions, no proof labels during inference.',
      interventions='Original, all single and unordered distinct paired sign changes by insertion/deletion of native token 524. All explicit is/are properties, elided conjuncts, negative lexical verbs. Exclude generic implicit attributes and affirmative lexical verbs. Include same-rule edits. Derive candidates from text, never from answers.',
      validation='Full re-encode with native tokenizer plus reparse original and every resulting text. Check exact ID sequence after stipulated insert/delete, exact clause changes, compare all provable signed literals against fresh independent scan and all original labels. Abort on mismatch.',
      benchmark='Same data, all questions x all worlds. Single-CPU common parsing and native-token matching once, compile once, then per question per world vs once per world shared vs bitsets, byte-identical state output. Single-edits-only condition, earlier 1 vs 4 vs all questions in file order, separate timings of proof propagation, compact read and byte expansion, deletion-only control. Additional benchmark precommit before timing.',
      states=['U','T','F','C'],encoding='one row per theory, slots and character/token offsets source-relative zero based, - means delete, + means insert. Row 0 original, then slot order, then lexicographic pairs. q[qid] = [goalHex,oppositeHex], bit j is world j.')
def read():
    with DATA.open(encoding='utf8') as source:
        for line in source: yield json.loads(line)
def check_lock():assert json.loads(LOCK.read_text(encoding='utf8'))==config()
def mem():
    m=P.memory_info()
    return {'rss':m.rss,'peak':getattr(m,'peak_wset',m.rss),'available':psutil.virtual_memory().available}
def write(path,info):
    path.write_text(json.dumps(info,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
def run():
    import tokenizers
    check_lock()
    begin=time.perf_counter()
    cpu=time.process_time()
    clock=time.perf_counter_ns
    times=Counter()
    counts=Counter()
    samples=[]
    if psutil.virtual_memory().available<670*2**20:raise MemoryError('available RAM below startup margin')
    t=clock()
    tok=tokenizers.Tokenizer.from_file(str(TOKEN))
    times['tokenizer_load']+=clock()-t
    assert tok.encode(' not',add_special_tokens=False).ids==[f.NOT]
    with INDEX.open('w',encoding='utf8',newline='\n') as sink:
        for j,d in enumerate(read()):
            if j%50==0:
                sample=mem()
                samples.append([j,sample])
                print(j,counts['worlds'],round(time.perf_counter()-begin,2),sample,flush=True)
                if sample['rss']>160*2**20 or sample['available']<360*2**20: raise MemoryError()
            text=d['theory']
            t=clock()
            clauses,spans,questions=f.prepare(d)
            times['parse']+=clock()-t
            t=clock()
            enc=tok.encode(text,add_special_tokens=False)
            ids=enc.ids
            times['tokenize_once']+=clock()-t
            t=clock()
            changes,exclude=f.candidates(text,clauses,spans,enc)
            times['map_edits']+=clock()-t
            counts.update(exclude)
            counts.update(dict(documents=1,queries=len(questions),native_ids=len(ids),edits=len(changes),
                              slots=sum(len(b)+1 for b,h in clauses.values()),clauses=len(clauses)))
            for c in changes:
                counts[c.role+('_delete' if c.delete else '_insert')]+=1
            t=clock()
            p=f.Program(clauses,changes,questions)
            times['ground']+=clock()-t
            t=clock()
            result=f.solve(p)
            times['signed_worlds']+=clock()-t
            t=clock()
            masks=f.query(result,p.goals)
            times['compact_query']+=clock()-t
            for (a,b),q in zip(masks,d['questions'].values()):
                label=('Unknown',True,False,'Conflict')[(a&1)+2*(b&1)]
                assert label==q['answer']
                counts['original_'+str(label)]+=1
            counts['ground_rules']+=len(p.rules)
            counts['signed_atom_slots']+=len(p.names)
            counts['steps']+=result[2]
            t=clock()
            signed=list(p.names.items())
            for i,w in enumerate(f.worlds(len(changes))):
                alt,expected=f.edit(text,ids,changes,w)
                assert tok.encode(alt,add_special_tokens=False).ids==expected,(j,i,w)
                parsed,_=f.parse_theory(alt)
                assert parsed==f.revised(clauses,changes,w),(j,i,w)
                actual=replay(parsed,parsed)
                bit=1<<i
                predicted={a for a,k in signed if result[1][k]&bit}
                assert predicted==actual,(j,i,w,predicted^actual)
                counts['provable']+=len(actual)
                counts['atom_world_checks']+=len(signed)
                counts['worlds']+=1
                counts['query_checks']+=len(questions)
                counts['worlds_'+str(len(w))]+=1
                if len(w)==2 and changes[w[0]].source==changes[w[1]].source:
                    counts['same_source_pairs']+=1
            assert i+1==result[0]
            times['audit_full_retokenize_parse_replay']+=clock()-t
            t=clock()
            sink.write(json.dumps(dict(id=d['id'],edits=[c.export() for c in changes],worlds=result[0],
                             q={k:[format(a,'x'),format(b,'x')] for k,(a,b) in zip(questions,masks)}),separators=(',',':'))+'\n')
            times['dump_jsonl']+=clock()-t
    assert counts['documents']==948 and counts['queries']==20030
    assert counts['slots']==counts['edits']+counts['generic_attributes']+counts['affirmative_lexical_verbs']
    out=dict(lock=digest(LOCK),index=digest(INDEX),bytes=INDEX.stat().st_size,python=sys.version,tokenizers=tokenizers.__version__,
             platform=platform.platform(),affinity=P.cpu_affinity(),counts=counts,times_ns=times,samples=samples,end=mem(),
             elapsed=time.perf_counter()-begin,cpu=time.process_time()-cpu)
    write(OUT,out)
    print(counts,times,out['end'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError(sys.argv)
