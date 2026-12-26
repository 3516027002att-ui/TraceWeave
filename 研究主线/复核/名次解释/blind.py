from pathlib import Path
import json,sys
from check_reason import HERE,data,verify,read
def build():
    verify('交叉封存.json');rows,lookup,mapping,*_=data()
    index={}
    for (w,idx,x,y),i in lookup.items():
        index[w,i]=(idx,x,y)
    output=[]
    # Arbitrary design IDs are not a file of answers. Never derive conclusions from
    # the execution model's accuracy: it must return every four-vector for auditing.
    perm=[6,0,5,2,3,4,1,7]
    for k,layers in read(HERE/'交叉/cross.json').items():
        for l,obs in layers.items():
            for v in obs:
                w,h=v['style'],v['which']
                idx,x,y=index[w,v['lo']]
                a,b,c=index[w,v['hi']]
                assert a==idx and ((x,b,y)==(-1,1,c) if h==0 else (y,c,x)==(-1,1,b))
                col=mapping[idx][h]
                # Undo reordering to 00,01,10,11, then serialize the natural question order.
                z=v['four']
                output.append(dict(key=k+'.'+l,style=w,h=h,arr=perm[sorted(mapping).index(idx)],
                                   ask=v['ask'],c=x if h else y,a=[z[(3-col)^p] for p in range(4)]))
    output.sort(key=lambda x:tuple(x[t] for t in ('key','style','arr','c','ask','h')))
    for i,v in enumerate(output):v['id']=i
    assert len(output)==3840
    return json.dumps(output,allow_nan=False).encode()
if __name__=='__main__':
    out=build();f=HERE/'合读输入.json'
    if '--create' in sys.argv:
        with f.open('xb') as h:h.write(out)
    assert f.read_bytes()==out;print(len(out))
