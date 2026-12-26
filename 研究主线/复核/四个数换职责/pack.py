"""Map the old 12 batches and 132 fresh ones to a single scoring order without rewriting their metadata."""
from check_text import *
import argparse,shutil
def mapping():
    result={}
    for d,p,j,r in product(range(2),range(6),range(6),range(2)):
        old,src=origin(d,p,j,r)
        z=len(result)
        assert z==(((d*6+p)*6+j)*2+r)
        assert (old,src)==((True,z-36) if 48<=z<60 else (False,z if z<48 else z-12))
        result['%03d'%z]=dict(old=old,g='%03d'%src,bag=d,p=p,order=orders[j],r=r)
    assert len(result)==144
    return result
def work(dest,copy):
    sources=mapping()
    assert sources==read(ROOT/'批次来源.json')
    for root in (ROOT,prior):
        verify(root/'执行封存.json')
    for k in MODELS:
        if copy:(dest/k).mkdir()
        for name,item in sources.items():
            place=prior if item['old'] else ROOT
            dat=read(place/'执行'/k/(item['g']+'.json'))
            assert dat['g']==item['g'] and dat['input']==sha(place/'cases.json')
            for ext in ('.json','.npz'):
                a=place/'执行'/k/(item['g']+ext)
                b=dest/k/(name+ext)
                if copy:
                    assert not b.exists()
                    shutil.copyfile(a,b)
                assert sha(a)==sha(b)
        assert len(list((dest/k).iterdir()))==288
    print('verified',len(MODELS),len(sources))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    m=a.add_mutually_exclusive_group(required=True)
    m.add_argument('--out',action='store_true')
    m.add_argument('--verify',action='store_true')
    m.add_argument('--copy',type=Path)
    m.add_argument('--compare',type=Path)
    p=a.parse_args()
    if p.out:
        import json
        with (ROOT/'批次来源.json').open('x',encoding='utf8') as f:json.dump(mapping(),f,ensure_ascii=False,indent=1)
    elif p.verify:assert mapping()==read(ROOT/'批次来源.json')
    else:work(p.copy or p.compare,p.copy is not None)
