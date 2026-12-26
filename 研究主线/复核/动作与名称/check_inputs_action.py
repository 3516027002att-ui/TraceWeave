"""Check the actual wording, roles and visibility in every counterbalanced continuation."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys,re,hashlib
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'哪版在用'
sys.path.insert(0,str(PREV))
from check_inputs import fresh,folder,Tokenizer,read,verify,sha,MODELS,HEAD,cli,np,base
CASES=ROOT/'造输入/cases.json'
B=(0,1)


def action(text):
    if ' was ' in text:
        rule=r'the (initial|revised) classification was (used|rejected)'
        pairs=re.findall(rule,text)
        tail=' and '.join(f'the {v} classification was {act}' for v,act in pairs)
    else:
        rule=r'(use|ignore) the (initial|revised) classification'
        pairs=[(v,action) for action,v in re.findall(rule,text)]
        tail=' and '.join(f'{act} the {v} classification' for v,act in pairs)
    assert len(pairs)==2 and {z[0] for z in pairs}=={'initial','revised'}
    assert text==f'For this entry, {tail}.'
    [used]=[v for v,act in pairs if act in ('used','use')]
    return int(used=='revised'),int(pairs[0][0]=='revised'),int(pairs[0][1] in ('rejected','ignore'))


def cases():
    verify(ROOT/'读前.json')
    verify(ROOT/'输入封存.json')
    old=fresh()
    data=read(CASES)
    assert list(data)==list(old)
    tallies=Counter()
    for g,rows in data.items():
        m,j,_,_,text,lo,hi=old[g][0]
        orig=text.splitlines()
        for row,coords in zip(rows,product(B,B,B,B,B,range(4)),strict=True):
            o,i,f,n,a,u=coords
            mm,jj,tag,unknown,raw,l,r=row
            assert (mm,jj,tag,unknown)==(m,j,''.join(map(str,coords)),'')
            lines=raw.split('\n')
            assert len(lines)==len(orig) and orig[:j]==lines[:j] and orig[j+3]==lines[j+3]
            assert lines[j+o]=='Initial classification: '+HEAD[i]+'.'
            assert lines[j+1-o]=='Revised classification: '+HEAD[1-i]+'.'
            assert lines[j+4]==orig[j+4]+(' '+HEAD[u-2] if u>=2 else '')
            assert (' was ' in lines[j+2])==(not f)
            used,m1,a1=action(lines[j+2])
            assert (m1,a1)==(n,a)
            label=HEAD.index(lines[j+(o^used)].split(': ')[1][:-1])
            assert label==i^n^a
            target=(text[lo:hi],'is',*HEAD)[u]
            assert raw[l:r]==target
            assert l==(len('\n'.join(lines[:j+3]))+1 if u==0 else len(raw)-len(target))
            if u==0:
                tallies['n']+=1
                for key,guess in [('parsed',label),('nearest',i^(1-o)),('first',i^o),('initial',i),('first_name',i^n),
                                  ('first_action',i^a),('action_only',a)]:
                    tallies[key]+=int(guess==i^n^a)
    return data,dict(tallies)


def path(tk,row):
    raw,l,r=row[-3:]
    e=tk.encode(raw,add_special_tokens=False)
    assert tk.decode(e.ids,skip_special_tokens=False)==raw
    ix=[j for j,(a,b) in enumerate(e.offsets) if a<r and b>l]
    L,R=ix[0],ix[-1]+1
    assert ix==list(range(L,R)) and R<=3450
    assert e.offsets[ix[-1]][1]==r and not raw[e.offsets[L][0]:l].strip()
    return e.ids[:R], L, R


def check(k,data):
    p=folder(k)/'tokenizer.json'
    assert sha(p)==read(PREV.parent/f'同组子项/执行/{k}/000.json')['tokenizer']
    tk=Tokenizer.from_file(str(p))
    out=[]
    candidates=set()
    for g,rows in data.items():
        same={}
        nodes=set()
        sequences={}
        total=0
        for row in rows:
            o,i,f,n,a,u=map(int,row[2])
            ids,l,w=path(tk,row)
            assert w==len(ids)
            sequences[o,i,f,n,a,u]=ids
            total+=w
            z=hashlib.sha256()
            for token in ids:
                z.update(token.to_bytes(4,'little'))
                nodes.add(z.digest())
            # Across o,i,n,a, the bag of observed ids and the entire target span must be identical.
            val=(sorted(ids),l,w,ids[l:])
            assert same.setdefault((f,u),val)==val
            if u>=2:
                assert w-l==2 and sequences[o,i,f,n,a,1]==ids[:l]
                candidates.add(tuple(ids[l:]))
            if u==1:
                prefix=sequences[o,i,f,n,a,0]
                assert prefix==ids[:len(prefix)]
        assert len(nodes)<=3300 and len(sequences)==128
        out.append([g,rows[0][0],rows[0][1],len(nodes),total,max(map(len,sequences.values()))])
    assert len(candidates)==2
    print(k,sum(t[3] for t in out),sum(t[4] for t in out),max(t[3] for t in out),sorted(candidates))
    return dict(table=out,candidates=sorted([list(q) for q in candidates]))


def main():
    d,ans=cases()
    print(ans)
    return dict(text=ans,models={k:check(k,d) for k in MODELS})


if __name__=='__main__':
    cli(main)
