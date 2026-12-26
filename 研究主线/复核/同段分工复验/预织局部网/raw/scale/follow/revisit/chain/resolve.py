"""Post-seal, no model edits. Recoverability is relative to the stated alternatives."""
import collect as c
from fractions import Fraction as F
from itertools import product,combinations
import re,sys,math,json
P=c.J
hs=['H'+str(i)for i in range(1,8)]
names=('low','above')
def paths(rows):
    return [[F(rows[g+'/'+h]['beta'])for g in names]for h in hs]
def coherent(x,j,epsilon):
    # Open error intervals avoid exact rounding ties. Multiplication by common positive slope.
    b=x[4][j]
    left=[b-epsilon];right=[b+epsilon]
    for i,k in [(0,5),(2,6)]:
        a=x[i][j];z=x[k][j]
        assert a< -epsilon and b>epsilon and z< -epsilon
        left.append((z+epsilon)/(a-epsilon))
        right.append((z-epsilon)/(a+epsilon))
    return max(left)<min(right),str(max(left)),str(min(right))
def agree(target,pattern,base):
    return [base[k][::-1] if u else base[k] for k,u in enumerate(pattern)]
def clues(rows,raw,ref,stream):
    def pos(l,r):
        indices=[i for i,(a,b)in enumerate(stream['offsets'])if a<r and b>l]
        assert indices
        return dict(span=[l,r],tokens=indices,ids=[stream['ids'][j]for j in indices],raw=raw[l:r])
    def exact(a,b,v):
        l=raw.index(v,a,b)
        assert raw.count(v,a,b)==1
        return pos(l,l+len(v))
    proof={}
    for p,g,group in [(47,'low','low-FES'),(48,'above','above-average FES')]:
        a,b=ref['paragraphs'][str(p)]
        label=exact(a,b,group)
        fields={}
        for name in hs:
            hid=exact(a,b,name)
            nxt=raw.index(')',hid['span'][1],b)
            beta=re.search(r'β\s*=\s*(-?\s*\d+\.\d+)',raw[hid['span'][1]:nxt])
            record=dict(identifier=hid,reported=None)
            if beta:
                x,y=beta.span(1);key=hid['span'][1]
                value=pos(key+x,key+y)
                assert F(value['raw'].replace(' ',''))==F(rows[g+'/'+name]['beta'])
                record['reported']=value
            else:
                assert name=='H2'
                record['denial']=exact(a,b,'no effect on self-esteem')
            fields[name]=record
        proof[str(p)]=dict(group=label,items=fields)
    marks={}
    for i,h in enumerate(hs):
        marks[h]={}
        for j,g in enumerate(names):
            v=rows[g+'/'+h];u=rows[names[1-j]+'/'+h]
            a,b=v['printed'][2];value=raw[a:b]
            parts=re.search(r'(\d)\.(\d)(\d)$',value)
            other=re.search(r'(\d)\.(\d)(\d)$',u['beta'])
            assert parts and other
            items=[]
            for t in (1,2,3):
                if parts[t]==other[t]:continue
                slot=pos(a+parts.start(t),a+parts.end(t))
                assert len(slot['tokens'])==1 and list(stream['offsets'][slot['tokens'][0]])==slot['span']
                items.append(dict(slot=slot,place=t-1,other=other[t]))
            if value.startswith('-')!=u['beta'].startswith('-')and value.startswith('-'):
                items.append(dict(slot=pos(a,a+1),place='minus',other='absent'))
            marks[h][g]=items
    return proof,marks
def minimum(patterns):
    # Inclusion-minimal sets of fixed path assignments, each coordinate location given externally.
    out=[]
    assert [0]*7 in patterns
    for n in range(8):
        for idx in combinations(range(7),n):
            keep=[hs[i]for i in idx]
            if any(set(w)<=set(keep)for w in out):continue
            if sum(not any(u[i]for i in idx)for u in patterns)==1:out.append(keep)
    return out
def check(write):
    c.check()
    h,p=c.setup();raw=(P/(h+'.txt')).read_bytes().decode()
    ref=c.read(P/'private.json')
    assert c.sha(P/'judged.json')=='be022ec8015f5f7c6bfdc056641171f2c84050998e9bc25a4a5af5f8022f4ca5'
    baseline=c.read(P/'judged.json')['swap']
    rows=ref['rows'];base=paths(rows)
    streams={m:c.read(c.cache/m/h/'output.json')for m in c.models}
    proofs,digits=clues(rows,raw,ref,streams['qwen'])
    assert (proofs,digits)==clues(rows,raw,ref,streams['dec'])
    bound=F(1,200)
    combos=[];slices={}
    for pr in product((0,1),repeat=7):
        x=agree(None,pr,base)
        low=[a-b for a,b in x];d=[k<0 for k in low]
        group=[coherent(x,g,bound) for g in range(2)]
        fit=all(r[0]for r in group)
        terms=[all(d[k]for k in (0,2,4)),d[3],d[6],low[3]+low[6]<0]
        shared,first,second,total=terms
        val=shared and(first or second)
        assert val==([hs[j]for j,i in enumerate(pr)if i]in baseline['all_consistent'])
        combos.append(dict(pattern=list(pr),labels=[hs[j]for j,i in enumerate(pr)if i],direct=shared and first,
            indirect=shared and second,both=shared and first and second,sum=shared and total,any=val,
            prose=not any(pr[i]for i,h0 in enumerate(hs)if proofs['47']['items'][h0]['reported']),
            common_product=fit,products=group,whole_table=not any(pr),
            signs_only=not pr[1],consistent_with_verdict=True))
    forms=[[],['any'],['direct'],['indirect'],['both'],['sum'],['common_product'],['prose'],
           ['any','prose'],['any','common_product'],['both','common_product'],['any','signs_only'],
           ['any','prose','common_product'],['prose','signs_only'],['whole_table']]
    for fields in forms:
        masks=[z['pattern']for z in combos if all(z[t]for t in fields)]
        needed=minimum(masks)
        fixed=[hs[i]for i in range(7)if not any(u[i]for u in masks)]
        options={k:[t['slot']['tokens'][0]for gg in digits[k].values()for t in gg]for k in hs}
        counts=[math.prod(len(options[k])for k in v)for v in needed]
        name='+'.join(fields)or 'none'
        slices[name]=dict(n=len(masks),pinned=fixed,minimal=needed,token_family_counts=counts,remaining_masks=masks)
        print(name,len(masks),needed,counts)
    assert slices['any']['n']==12 and slices['common_product']['n']==8
    assert slices['prose']['n']==slices['any+prose+common_product']['n']==2
    # A fully unanchored role swap never changes a single input token or state.
    out=dict(code=c.sha(P/'resolve.py'),original=c.sha(P/'judged.json'),states=c.sha(P/'states.json'),
             prose=proofs,digits=digits,choices=combos,views=slices)
    dst=P/'resolved.json'
    if write:c.put(dst,out)
    assert c.read(dst)==json.loads(json.dumps(out))
    print(c.sha(dst))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    check(sys.argv[1]=='write')
