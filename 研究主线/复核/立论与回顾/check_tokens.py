"""Validate local changes against native tokenization without running a model."""
from check_swap import *
import sys
sys.path.insert(0,str(P.parent))
import four_readers as core
from tokenizers import Tokenizer
def terms():
    verify('交换前');verify('交换封存')
    r=load('词对核对.json');x=load('首读核对.json')
    out={}
    for k,path in core.FOLDERS.items():
        folder=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/path
        path=folder/'tokenizer.json'
        tk=Tokenizer.from_file(str(path))
        info=out[k]={'tokenizer':hashlib.sha256(path.read_bytes()).hexdigest(),'cases':[]}
        for kind in r:
            doc=load(kind+'.json')
            for a in r[kind]['selected']:
                p,t,i,j,_,_=a['edge']
                text=doc[str(p)]
                other=swap(text,i,j,*PAIRS[t])
                h,z=[tk.encode(s,add_special_tokens=False) for s in [text,other]]
                assert tk.decode(h.ids,skip_special_tokens=False)==text
                assert tk.decode(z.ids,skip_special_tokens=False)==other
                eq=Counter(h.ids)==Counter(z.ids)
                def get(e,start,end):
                    return [n for n,(l,r) in enumerate(e.offsets) if r>start and l<end]
                labels=details(x[kind],str(p))
                same=[]
                for l,b in labels:
                    one,two=get(h,l,b),get(z,l,b)
                    same.append(one==two and [(h.ids[n],h.offsets[n]) for n in one]==[(z.ids[n],z.offsets[n]) for n in two])
                indices=[n for n,(aa,bb) in enumerate(zip(h.ids,z.ids)) if aa!=bb]
                masks=[]
                for e,start,end in [(h,i,i+len(PAIRS[t][0])),(h,j,j+len(PAIRS[t][1]))]:
                    masks.append([[n,e.ids[n],list(e.offsets[n])] for n in get(e,start,end)])
                change=[dict(pos=n,old=h.ids[n],new=z.ids[n],old_range=list(h.offsets[n]),new_range=list(z.offsets[n])) for n in indices]
                info['cases'].append(dict(doc=kind,p=p,length=[len(h),len(z)],same_bag=eq,
                    change=change if len(h)==len(z) else None,selection=masks,quotes=same))
                print(k,kind,p,len(h),len(z),eq,all(same),indices[:6],len(indices))
    return {'原生词核对.json':out}
if __name__=='__main__':handle(terms)
