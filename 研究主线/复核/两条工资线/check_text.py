"""Rebuild roles and native prefix addresses from the public excerpt, with no model execution."""
from pathlib import Path
from itertools import product
import sys, re, json
from collections import Counter
ROOT=Path(__file__).resolve().parent
CK=ROOT.parent/'快餐店的两种对照'
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
B=range(2)
DATA=ROOT/'cases.json'
AMT=['5.00','5.05']
DIRECT=[
    'In New Jersey, the minimum starting wage for the high-wage group in Table 3, in dollars per hour, is',
    'In New Jersey, the minimum starting wage for a zero wage gap in the formula, in dollars per hour, is',
    'The lower endpoint in dollars of the high-wage category for New Jersey stores is',
    'The lower endpoint in dollars of the zero-GAP category for New Jersey stores is']
ASK=['in the high-wage group','its wage gap zero','below the high-wage group','its wage gap positive']
W=['5.00','4.99','5.05']
def question(q):
    if q<4:return DIRECT[q]
    pos=q%4
    return ('For a New Jersey store paying $'+W[q//4-1]+' per hour in wave 1, is '+
            ('it ' if pos%2==0 else '')+ASK[pos]+'? The answer is')

def validate():
    verify(ROOT/'登记.json')
    verify(ROOT/'输入封存.json')
    excerpt=read(CK/'passage.json')
    data=read(DATA)
    assert list(data)==['%03d'%i for i in range(12)]
    assert list(data.values())==list(read(ROOT/'输入/cases.json').values())
    tally=Counter()
    for ix,((c,h,g),batch) in enumerate(zip(product(range(3),B,B),data.values(),strict=True)):
        paras=[list(range(1,13)),[1,4,5,6],[6,1,4,5]][c]
        first=batch[0][4].split('\n')[:-1]
        assert len(first)==len(paras)
        # Check all edited spans by counting occurrences in the original.
        for n,content in zip(paras,first):
            src=excerpt[str(n)]
            if n in (1,4,5):
                assert src.count('$5.00')==1
                src=src.replace('$5.00','$'+AMT[h])
                if n==1:
                    assert src.count('$4.99')==1
                    src=src.replace('$4.99',['$4.99','$5.04'][h])
            if n==6:
                assert src.count('5.05')==2
                src=src.replace('5.05',AMT[g])
            assert content==src
        body='\n'.join(first)
        assert len(batch)==48
        for row,(q,u) in zip(batch,product(range(16),range(3)),strict=True):
            answer=(AMT if q<4 else ['yes','no'])[u-1] if u else 'is'
            text=body+'\n'+question(q)+((' '+answer) if u else '')
            assert row==['1994-09',c,'%02d%d'%(q,u),str(h)+str(g),text,len(text)-len(answer),len(text)]
            if u:continue
            # A literal, case-specific parser; it never sees the input's h,g bits.
            bound0=re.findall(r'\$(\d\.\d\d) or more per hour \[column \(vi\)\]',body)
            bound1=re.findall(r'W_1i ≥ \$(\d\.\d\d)',body)
            assert len(bound0)==len(bound1)==1
            cut=bound0[0] if 'high-wage' in question(q) else bound1[0]
            if q<4: pred=AMT.index(cut)
            else:
                [val]=re.findall(r'\$(\d\.\d\d)',question(q))
                yes=val>=cut
                if re.search(r'below|positive',question(q)):yes=not yes
                pred=int(not yes)
            gold=(h,g)[q%2] if q<8 else int(q<12)
            if q>=4 and q%4>=2:gold=1-gold
            assert pred==gold
            tally['literal']+=1
            if q<4:
                # Last H/G threshold in document and mode of the four textual threshold statements.
                refs=re.findall(r'\$(5\.0[05])\b',body)
                assert len(refs)==4
                tally['last']+=int(AMT[pred]==refs[-1])
                tally['frequent']+=int(AMT[pred]==Counter(refs).most_common(1)[0][0])
    return data,dict(tally)

def trace(tk,rows):
    paths=[];addrs=[]
    # No need to retain tuple prefixes. Each node is keyed by parent id and next token.
    edges={}
    ids=[];watch=[]; parent_list=[]
    for row in rows:
        text,l,r=row[-3:]
        enc=tk.encode(text,add_special_tokens=False)
        assert tk.decode(enc.ids,skip_special_tokens=False)==text
        assert len(enc.ids)<=3450
        a=next(i for i,(s,t) in enumerate(enc.offsets) if t>l and s<r)
        b=len(enc.ids)
        assert r==len(text) and a>0 and enc.offsets[-1][1]==r
        assert enc.offsets[a][0]<=l and text[enc.offsets[a][0]:l] in ('',' ')
        if row[2][-1]!='0':
            prompt=paths[-int(row[2][-1])]
            assert enc.ids[:len(prompt)]==prompt
            # Some tokenizers encode the single separator separately from a number.
            assert a-len(prompt) in (0,1)
            if a>len(prompt):
                assert tk.decode(enc.ids[len(prompt):a],skip_special_tokens=False)==' '
            if row[2][-1]=='1':
                prev=enc.ids[:a]
            else:
                assert enc.ids[:a]==prev
        else: assert b-a==1
        paths.append(enc.ids)
        stem=-1
        for j,w in enumerate(enc.ids):
            if (stem,w) not in edges:edges[stem,w]=len(edges)
            stem=edges[stem,w]
            if j>=a:watch.append(stem)
        addrs.append([a,b,len(ids),len(ids)+b-a])
        ids.extend(enc.ids[a:])
    assert len(edges)<=3300
    return dict(nodes=len(edges),obs=watch,ids=ids,refs=addrs,naive=sum(map(len,paths)))

def check():
    data,tally=validate()
    out={'tally':tally}
    for k in MODELS:
        t=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        checks=[trace(t,rows) for rows in data.values()]
        lengths=[[z['refs']==checks[4*(i//4)]['refs'] for i,z in enumerate(checks)]]
        result=dict(equal=all(lengths[0]),details=lengths[0],nodes=[z['nodes'] for z in checks],
                    naive=sum(z['naive'] for z in checks),observed=[len(z['ids']) for z in checks])
        out[k]=result
        print(k,result['equal'],result['nodes'],result['naive'])
    print(tally)
    return out
if __name__=='__main__':
    cli(check)
