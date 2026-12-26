"""Read existing paragraph states at all unnumbered reference sites in the same pass."""
from pathlib import Path
import sys,re,json
import runner as r
import numpy as np
def layout(s,enc,cap):
    if cap:return [list(range(len(enc.ids)))]
    spans=list(re.finditer(r'\S+',s))
    marks=[m for m in spans if m.group()=='[REF]']
    rest=[m for m in spans if m.group()!='[REF]']
    assert marks and len(marks)==s.count('[REF]')
    locations=[]
    for j,(b,e) in enumerate(enc.offsets):
        if not 0<=b<=e<=len(s):raise ValueError('offset')
        if any(b<m.end() and m.start()<e for m in marks):continue
        locations.append((j,b,e))
    def indices(sel):
        keep=[j for j,b,e in locations if any(t.start()<e and b<t.end()for t in sel)]
        assert bool(sel)==bool(keep)
        return keep
    result=[]
    for t in marks:
        left=[x for x in rest if x.end()<=t.start()][-24:]
        right=[x for x in rest if x.start()>=t.end()][:24]
        for group in [left+right,left,right,rest]:
            result.append(indices(group))
    return result
def index(key,pack_path):
    root=(Path.home()/'.cache/huggingface/hub' if key=='dec' else Path('D:/model/OpenO1'))/r.base.FOLDERS[key]
    tok=r.tokenizers.Tokenizer.from_file(str(root/'tokenizer.json'))
    tok.no_padding();tok.no_truncation()
    data=json.loads(pack_path.read_bytes())
    starts=[0];plan=[];lengths=[]
    for doc in data.values():
        for kind in ['p','f']:
            for s in doc[kind]:
                enc=tok.encode(s,add_special_tokens=False)
                assert tok.decode(enc.ids,skip_special_tokens=False)==s
                lengths.append(len(enc.ids))
                plan.append(layout(s,enc,kind=='f'))
                starts.append(starts[-1]+len(plan[-1]))
    return plan,starts,lengths
def main():
    assert __debug__ and len(sys.argv) in (2,3) and (len(sys.argv)==2 or sys.argv[-1]=='--dry')
    key=sys.argv[1];name=Path('pack.json')
    plan,starts,lengths=index(key,name)
    print('index',len(plan),starts[-1],sum(lengths),sum(not a for p in plan for a in p),flush=True)
    if '--dry'in sys.argv:
        r.main();return
    outputs={};read_rows={}
    original=r.record_state
    def record(tree,x,depth,means,lasts,filled):
        original(tree,x,depth,means,lasts,filled)
        if depth not in outputs:
            outputs[depth]=np.zeros((starts[-1],x.shape[1]),dtype=np.float64)
            read_rows[depth]=set()
        for start,end,i in tree.ranges:
            assert i not in read_rows[depth] and end-start==lengths[i]
            vals=x[start:end].astype(np.float64)
            for offset,tok in enumerate(plan[i]):
                if tok:outputs[depth][starts[i]+offset]=vals[tok].mean(0)
            read_rows[depth].add(i)
    r.record_state=record
    r.main()
    meta=json.loads(Path(key+'.json').read_bytes())
    assert len(outputs)==4 and meta['lengths']==lengths
    assert all(sorted(v)==list(range(len(plan))) for v in read_rows.values())
    path=Path(key+'-pool.npz')
    with path.open('xb')as f:np.savez(f,**{'m'+str(k):v for k,v in outputs.items()})
    peak=getattr(r.psutil.Process().memory_info(),'peak_wset',0)/2**20
    low=r.psutil.virtual_memory().available/2**20
    assert peak<880 and low>=1750
    r.write_json_exclusive(Path(key+'-pool.json'),{'plan':plan,'starts':starts,'rows':starts[-1],'lengths':lengths,
        'module':r.sha256_file(__file__),'output':r.sha256_file(path),'peak':peak,'available_end':low})
    print('pooled',starts[-1],flush=True)
if __name__=='__main__':main()
