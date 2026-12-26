"""Reconstruct each truth-bearing phrase by local grammar, independent of the word swapper."""
from pathlib import Path
from itertools import product
from collections import Counter
import re,sys,importlib.util
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'同组子项'))
from verify_passes import MODELS,Tokenizer,folder,read,sha,cli,verify,base,np
DATA=ROOT/'cases.json'
spec=importlib.util.spec_from_file_location('prev',ROOT.parent/'研究对象和样本/check_text.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
trace=old.trace
def literal(doc,g):
    if g==2:rx=[r'you make it (\w+) probable',r'it will be (\w+) difficult for all']
    else:rx=[r'let us assume them to be (\w+),',r'that the received opinion may be (\w+), and some other opinion']
    words=[]
    for pat in rx:
        [w]=re.findall(pat,doc)
        words.append(w)
    return words+['yes' if words[0]==words[1] else 'no']
def validate():
    for f in ('登记','输入封存','造输入前'):verify(ROOT/(f+'.json'))
    assert sha(DATA)==sha(ROOT/'输入/cases.json')
    data=read(DATA);src=read(ROOT/'text.json');qs=read(ROOT/'问法.json')
    assert list(data)==['%03d'%n for n in range(12)]
    for k,v in src.items():assert read(ROOT.parent/'立论与回顾'/('second.json' if k=='20' else 'first.json'))[k]==v
    results={}
    for k,rows in data.items():
        g,z=divmod(int(k),4);a,b=divmod(z,2)
        tag=('21+34','34+21','20')[g]
        doc=rows[0][4].split('\n\nRead the excerpt')[0]
        orig='\n\n'.join(src[i] for i in tag.split('+'))
        assert len(doc)==len(orig) and Counter(doc)==Counter(orig)
        diffs=[]
        for key,actual in zip(tag.split('+'),doc.split('\n\n'),strict=True):
            x=list(re.finditer(r'\w+|\W+',src[key]));y=list(re.finditer(r'\w+|\W+',actual))
            diffs.extend((key,u.start(),u.group(),v.group()) for u,v in zip(x,y,strict=True) if u.group()!=v.group())
        if g==2:
            expected=a*[('20',454,'more','less'),('20',800,'less','more')]+b*[('20',250,'less','more'),('20',955,'more','less')]
        else:
            expected=a*[('21',128,'false','true'),('21',160,'true','false')]+b*[('34',336,'false','true'),('34',381,'true','false')]
        assert sorted(diffs)==sorted(expected)
        answers=literal(doc,g)
        choices=['true','false'] if g<2 else ['more','less']
        result=[int(x==choices[0]) for x in answers[:2]]+[int(answers[2]=='yes')]
        assert result==([1-a,b,int(a!=b)] if g<2 else [a,1-b,int(a!=b)])
        last=re.findall(r'\b(?:'+choices[0]+'|'+choices[1]+r')\b',doc)[-1]
        results[k]=dict(labels=result,words=answers,last=last)
        for row,(w,q,u) in zip(rows,product(range(2),range(3),range(3)),strict=True):
            name,idx,test,key,text,l,h=row
            assert [name,idx,test,key]==['branch',g,f'{a}{b}{w}{q}{u}',tag]
            options=choices if q<2 else ['yes','no']
            suffix='\n\nRead the excerpt as printed, even if it conflicts with other statements.\nQuestion: '+qs[int(g==2)][w][q]+'\nAnswer:'
            assert text==doc+suffix+(' '+options[u-1] if u else '')
            assert l==len(doc+suffix)+(1 if u else -1) and h==len(text)
    return data,results
def inspect():
    data,detail=validate()
    res={'counts':detail}
    for k in MODELS:
        tk=Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
        vals=[trace(tk,v) for v in data.values()]
        unequal=[[g,q] for g in range(3) for q in range(18) if len({vals[4*g+h][1][q] for h in range(4)})!=1]
        nodes=[v['nodes'] for v,_ in vals]
        res[k]=dict(nodes=nodes,maxlen=max(a[2] for _,w in vals for a in w),naive=sum(v['naive'] for v,_ in vals),unequal=unequal)
        print(k,sum(nodes),max(nodes),res[k]['maxlen'],len(unequal))
    return res
if __name__=='__main__':cli(inspect)
