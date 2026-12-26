"""Challenge early reader with replaced unseen suffixes. Does not run any model."""
from pathlib import Path
import tempfile,sys,os,shutil
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from corpus import *
import ranker as r
def run(write):
    original=r.dat
    tt=tokenizers()['qwen'];x=read(B/'new/inventory.json')
    results=[]
    for m in ('qwen','dec'):
        for h in x['order'][:8]:
            root=B/'reads_new'/m/h
            with tempfile.TemporaryDirectory()as tmp:
                p=Path(tmp)/h;p.mkdir()
                for f in ('read.npz','read.json','output.json','input.txt'):
                    src=B/'new/text'/(h+'.txt')if f=='input.txt'else B/'runs_new'/m/h/f if f=='output.json'else root/f
                    shutil.copyfile(src,p/f)
                data=original(p)
            s,o,V,J,idx,voc,W,U,E,Z,dots,values,pre=data
            r.dat=lambda x:data
            before=[(u,f)for u,f,_ in r.examples(h,False)if u['mode']=='pre'and len(u['top'])>=2]
            numerator=0
            for u,F in before[:8]:
                j=u['j'];a,b=V[j][:2];t=u['t'];i=o['offsets'][t][0]
                assert s[i].isdigit()
                new=s[:i]+''.join(str((int(x)+1)%10)for x in s[i:b])
                if tt.encode(new,add_special_tokens=False).ids[:t]!=o['ids'][:t]:continue
                y=dict(values);y[j]=new[a:b];ids=list(o['ids']);ids[t:]=[-1]*(len(ids)-t)
                # Leave the causal record only. Even the current item, remaining IDs,
                # later positions and final number's content become unavailable.
                sub=new[:i]+new[i:b]
                seen=[k for k in J if k<=j]
                alt=V[:j+1];alt[-1]=[*V[j][:5],new[a:b]]
                other=(sub,dict(o,ids=ids),alt,seen,idx,voc,W,U,E,Z,dots,y,pre)
                r.dat=lambda x:other
                p2=next((z,f)for z,f,_ in r.examples(h,False)if z['j']==j and z['mode']=='pre')
                assert (u,F)==p2
                numerator+=1
            results.append([m,h,numerator,len(before)])
    r.dat=original
    item=dict(program=sha(Path(__file__)),worker=sha(A/'ranker.py'),total=sum(x[2]for x in results),windows=results)
    if write:put(A/'no_peek.json',item)
    assert read(A/'no_peek.json')==item and item['total']>30
    print(item['total'],item['worker'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
