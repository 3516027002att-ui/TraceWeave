"""Independently read the announced target, two capacities and the selection rule."""
from pathlib import Path
from itertools import permutations,product
from collections import Counter
import sys,re
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
DATA=ROOT/'cases.json'
BITS=(0,1)
ORDERS=[''.join(p) for p in permutations('FMR')]
OPTIONS=['','yes','no']
STATUS=['','required','forbidden','free']
def decode(rows):
    desc={row.split()[1].rstrip(',') if not row.startswith('For ') else 'rule':row for row in rows[1:4]}
    assert len(desc)==3
    return desc
def decisions(f,m,r):
    # Enumeration of possible high counts for a smaller world, and extremal
    # constructive witnesses in both worlds. Every witness also uses M-q lows.
    return [f==0,m==0,(m==0 or r==1),(m==1 and r==1),0 if not m else 1+r]
def validate():
    for name in ('登记','输入封存'):verify(ROOT/(name+'.json'))
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    steps=(ROOT/'输入.txt').read_text('utf8').splitlines()
    qs=steps[steps.index(next(s for s in steps if s.startswith('Does the appendix'))):][:9]
    first=next(s for s in steps if s.startswith('首行 '))[3:]
    tmpl={x:next(s for s in steps if s.startswith(x+' 行 '))[4:] for x in 'FMR'}
    packed=read(DATA)
    assert list(packed)==[f'{i:03d}' for i in range(24)]
    stats=Counter()
    for rows,(c,j,r) in zip(packed.values(),product(BITS,range(6),BITS),strict=True):
        assert len(rows)==112
        C,H,P,Q=((10,9,12,8),(102541,89916,127204,86534))[c]
        order=ORDERS[j]
        ix=((f,m,q,u) for f,m,q in product(BITS,BITS,range(9)) for u in range(3+(q==8)))
        for row,(f,m,q,u) in zip(rows,ix,strict=True):
            name,which,tag,seq,text,l,h=row
            assert (name,which,tag,seq)==('RD',j,f'{c}{j}{f}{m}{r}{q}{u}',order)
            ans=(STATUS if q==8 else OPTIONS)[u]
            assert h==len(text) and text[l:h]==(ans or ':')
            lines=text.splitlines()
            assert text=='\n'.join(lines) and len(lines)==5
            assert lines[0]==first.format(C=f'{C:,}',H=f'{H:,}')
            assert lines[-1]=='Question: '+qs[q]+' Answer:'+(' '+ans if u else '')
            pg=decode(lines)
            assert len(pg)==3
            a,b=re.findall(r'0\.\d\d',pg['appendix'])
            size,unused=[int(n.replace(',','')) for n in re.findall(r'[\d,]+',pg['main'])]
            assert {size,unused}=={P,Q} and {a,b}=={'0.15','0.18'}
            x,y=pg['rule'].split('take ')[1].rstrip('.').split(', not ')
            assert {x,y}=={'the lowest readings','any available readings'}
            vals=dict(A=a,B=b,M=f'{size:,}',N=f'{unused:,}',X=x,Y=y)
            assert lines[1:4]==[tmpl[h].format(**vals) for h in order]
            known=(a=='0.18',size<P,x.startswith('any'))
            assert known==(f,m,r)
            lo=max(0,size-C)
            hi=min(size,H) if x.startswith('any') else lo
            for count in (lo,hi):
                assert 0<=size-count<=C and 0<=count<=H
            if c==0:
                eligible=[z for z in range(H+1) if 0<=size-z<=C and (x.startswith('any') or z==0 or size-z==C)]
                assert eligible==list(range(lo,hi+1))
            labels=[a=='0.15',lo>0,hi>0,lo==0 and hi>0,0 if lo else 2 if hi else 1]
            assert labels==decisions(f,m,r)
            if u==0:
                stats['answers']+=1
                if q==8:stats[STATUS[1+labels[-1]]]+=1
                elif labels[q%4]:stats['yes']+=1
                else:stats['no']+=1
    return packed,dict(stats)
def trace(tk,rows):
    edges={};ids=[];obs=[];refs=[];paths=[];keys=[]
    for row in rows:
        s,l,h=row[-3:]
        enc=tk.encode(s,add_special_tokens=False)
        p=enc.ids
        assert tk.decode(p,skip_special_tokens=False)==s and len(p)<=3450
        a=next(i for i,(lo,hi) in enumerate(enc.offsets) if hi>l)
        assert enc.offsets[-1][-1]==h and s[enc.offsets[a][0]:l] in ('',' ')
        u=int(row[2][-1])
        if u:
            prompt=paths[-u]
            assert p[:len(prompt)]==prompt and a-len(prompt) in (0,1)
            if a>len(prompt):assert tk.decode(p[len(prompt):a],skip_special_tokens=False)==' '
            if u==1:prev=p[:a]
            else:assert p[:a]==prev
        else:assert len(p)-a==1
        paths.append(p)
        keys.append((tuple(sorted(p)),a,len(p),tuple(p[a:])))
        k=-1
        for i,w in enumerate(p):
            k=edges.setdefault((k,w),len(edges))
            if i>=a:obs.append(k)
        refs.append([a,len(p),len(ids),len(ids)+len(p)-a])
        ids.extend(p[a:])
    assert len(edges)<=3300
    return dict(nodes=len(edges),naive=sum(map(len,paths)),ids=ids,obs=obs,refs=refs),keys
def check():
    packed,stats=validate()
    results={'counts':stats}
    for k in MODELS:
        tok=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        checks=[trace(tok,rows) for rows in packed.values()]
        problems=[]
        for j in range(12):
            blocks=checks[2*j][1]+checks[2*j+1][1]
            for q in range(28):
                if len(set(blocks[q::28]))!=1:
                    problems.append([j,q,len({b[0] for b in blocks[q::28]}),len({b[1:] for b in blocks[q::28]})])
        results[k]=dict(nodes=[a['nodes'] for a,b in checks],naive=sum(a['naive'] for a,b in checks),unequal=problems)
        print(k,len(problems),sum(results[k]['nodes']),max(results[k]['nodes']),results[k]['naive'])
    print(stats)
    return results
if __name__=='__main__':cli(check)
