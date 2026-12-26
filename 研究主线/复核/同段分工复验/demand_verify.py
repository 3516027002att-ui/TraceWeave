"""Independently reproduce variable horizons, prefix costs and strict choices."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
import sys,json,os,psutil
os.environ['TOKENIZERS_PARALLELISM']='false'
import demand_job as j
from cue_verify import digest,parse
from tokenizers import Tokenizer
D=j.D
METHODS=['h0','h12','words']
NAMES=['zero','all16','dup16','until','end']
def check_delivery(folder):
    seal=D/'按需后读读前.json'
    h=j.verify()
    assert parse(seal)['hash']==h
    files=j.inputs()
    run=parse(folder/'run.json')
    rec=parse(folder/'output/receipt.json')
    assert run['provider']=='opencode-free' and run['endpoint']=='https://opencode.ai/inference/go/v1' and run['model']=='deepseek-v4.1-flash'
    assert all(h[x]==v for x,v in run['files'].items())
    for v in (run,rec):
        assert not v['exit']and not v['extra']and not v.get('issue')and not v.get('aborted')
    assert rec['unchanged']and rec['run']==digest(folder/'run.json')
    assert rec['inputs']==run['inputs']=={k:digest(p)for k,p in files.items()}
    assert rec['source']==run['outputs']['cue.py']==digest(folder/'cue.py')
    assert rec['output']==digest(folder/'output/cues.json')
    return files,parse(folder/'output/cues.json'),{p.name:digest(p)for p in (
        Path(__file__),folder/'run.json',folder/'cue.py',folder/'output/receipt.json',folder/'output/cues.json',seal)}
def tree_cost(strings):
    # Distinct prefixes of a lexicographically sorted sequence minus adjacent overlap.
    seq=sorted(strings)
    total=0;prev=()
    for s in seq:
        lcp=next((k for k,(a,b)in enumerate(zip(s,prev))if a!=b),min(len(s),len(prev)))
        total+=len(s)-lcp
        prev=s
    # Cross-check via a second prefix trie implementation.
    tree={};n=0
    for s in seq:
        node=tree
        for t in s:
            if t not in node:node[t]={};n+=1
            node=node[t]
    assert total==n
    return n
def verify(files,data):
    pack=parse(files['pack.json'])
    old=parse(D/'后读地址程序1/output/cues.json')
    enc=Tokenizer.from_file(str(files['tokenizer.json']))
    enc.no_padding();enc.no_truncation()
    def tokenize(s):return enc.encode(s,add_special_tokens=False)
    rows=[];stats={}
    for d,obj in pack.items():
        starts=len(rows)
        L=[tuple(tokenize(s).ids)for s in obj['p']]
        segments=[]
        for p,s in enumerate(obj['p']):
            a=s.split('[REF]')
            for m in range(len(a)-1):
                i=starts+len(segments)
                left='[REF]'.join(a[:m+1])+'[REF]'
                b=len(tokenize(left).ids)
                assert tuple(tokenize(left).ids)==L[p][:b]
                limit=len(left+a[m+1])
                end=sum(1 for x,y in tokenize(s).offsets if y<=limit)
                assert old[i][:5]==[d,p,m,b,end]
                cuts=[min(b+k,end)for k in (0,1,4,16,64)]+[end]
                assert cuts==[v[0]for v in old[i][5]]
                segments.append((p,m,b,end,cuts))
        for r,(p,m,b,end,cuts)in enumerate(segments):
            peers=[s for h,s in enumerate(segments)if h!=r and L[s[0]][:s[2]]==L[p][:b]]
            initial=bool(peers)
            z=0
            while z<3:
                peers=[s for s in peers if L[p][:cuts[z]]==L[s[0]][:s[4][z]]]
                if not peers:break
                z+=1
            opt=[0,3,3 if initial else 0,z,5]
            rows.append([d,p,m,b,end,cuts,opt])
        docs=[]
        for h in range(5):
            segs=[L[p][:cuts[opt[h]]] for _,p,m,b,e,cuts,opt in rows[starts:]]
            far=[0]*len(L)
            for s,(p,*_) in zip(segs,segments,strict=True):
                far[p]=max(far[p],len(s))
            summed=sum(map(len,segs))
            cost=[summed,sum(far),tree_cost(segs),summed-sum(x[2]for x in segments)]
            assert cost[2]<=cost[1]<=cost[0]
            docs.append(cost)
        stats[d]=[sum(map(len,L)),sum(len(tokenize(s).ids)for s in obj['f']),docs]
    assert len(rows)==637
    assert json.dumps(data,sort_keys=True)==json.dumps({'docs':stats,'sites':rows},sort_keys=True)
    return rows,stats
def report(files,data,h):
    rows,stats=verify(files,data)
    t=parse(D/'后读地址复核.json')
    assert not t['changed'] and t['methods']==METHODS
    raw=parse(D/'后读地址程序1/output/cues.json')
    assert digest(D/'answers.json')==parse(D/'材料封存.json')['files']['answers.json']
    ans=parse(D/'answers.json')
    pos=Counter()
    clear=[];correct=[];picks=[];targets=[];dups=[]
    for i,(d,p,m,b,end,cuts,actions)in enumerate(rows):
        q=ans[d]['slots'][pos[d]];pos[d]+=1
        assert q['p']==p and q['j']==t['timeline'][str(i)]['gold']
        if not q['risk']:clear.append(i)
        if actions[2]==3:dups.append(i)
        def read(z):
            return [[y for y,u in enumerate(a)if u>=max(a)-1e-8]for a in raw[i][5][z][3:]]
        r=[read(z)for z in actions]
        assert r==[t['timeline'][str(i)]['picks'][z]for z in actions]
        targets.append(q['j'])
        picks.append(r)
        correct.append([[x==[q['j']] for x in chosen] for chosen in r])
    same=parse(D/'三处同文复核.json')
    assert dups==sorted(i for g in same['shared']for i in g[1])
    conflict=sorted(map(int,same['all']['examples']))
    assert len(dups)==70 and len(conflict)==68 and len(clear)==635
    scopes={'all':list(range(637)),'clear':clear,'conflict':conflict}
    out=dict(hashes=h,full=[sum(v[i]for v in stats.values())for i in range(2)],
                policies={},targets=targets,picks=picks)
    for h,name in enumerate(NAMES):
        cost=[sum(g[2][h][k] for g in stats.values())for k in range(4)]
        act=[r[6][h]for r in rows]
        tests=0 if h not in(2,3)else len(rows)if h==2 else sum(min(a+1,3)for a in act)
        g=dict(cost=cost,hist=[act.count(i)for i in range(6)],checks=tests,rows=len(rows),
               readouts=sum(len(r[h])for r in picks),score_cells=sum(3*len(raw[i][5][actions[h]][3])for i,(*_,actions)in enumerate(rows)),by_scope={})
        for scope,ids in scopes.items():
            target=g['by_scope'][scope]={}
            for m,method in enumerate(METHODS):
                ok=lambda i,a:correct[i][a][m]
                by=defaultdict(list)
                for i in ids:by[rows[i][0]].append(int(ok(i,h)))
                def delta(base):return dict(win=[i for i in ids if ok(i,h) and not ok(i,base)],
                    lost=[i for i in ids if ok(i,base) and not ok(i,h)],
                    change=[i for i in ids if picks[i][h][m]!=picks[i][base][m]])
                rec=dict(tp=sum(ok(i,h)for i in ids),macro=fmean(fmean(v)for v in by.values()),
                         vs0=delta(0),vs16=delta(1))
                if h in(0,1,4):
                    ref=t['raw']['collision'if scope=='conflict'else scope]['results'][[0,3,None,None,5][h]]['methods'][method]
                    assert rec['tp']==ref['tp']and abs(rec['macro']-ref['macro'])<1e-13
                target[method]=rec
        out['policies'][name]=g
    return out
def main(k):
    files,data,h=check_delivery(D/('按需后读程序'+k))
    out=report(files,data,h)
    p=D/'按需后读复核.json'
    blob=(json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sys.argv[1]=='make':
        with p.open('xb')as f:f.write(blob)
    assert blob==p.read_bytes()
    print('full',out['full'],digest(p))
    for n,v in out['policies'].items():
        print(n,v['cost'],v['hist'],v['checks'])
        for s,g in v['by_scope'].items():print(s,[(r['tp'],round(100*r['macro'],2),len(r['vs16']['win']),len(r['vs16']['lost']))for r in g.values()])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('make','check') and sys.argv[2]in ('1','2')
    main(sys.argv[2])
