"""Prepare anonymized literal rows. Ask only for code. Run once after source review."""
from pathlib import Path
import sys,json
from xml.etree import ElementTree as E
D=Path(__file__).resolve().parent
P=D.parent
sys.path.insert(0,str(P))
import cue_job as j
d,sha=j.d,j.digest
j.PLAN,j.SPEC=D/'plan.md',D/'spec.txt'
pack,objects,xml=P/'原位续接/pack.json',P/'原件逐处.json',P/'原件范围.json'
anon,lock=D/'in.json',D/'sealed.json'
def build():
    assert sha(pack)=='659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6'
    assert sha(objects)=='da86482c9098099181c5ad54e99301327eb0d9b360eb36d8a4ca2b9d69116130'
    assert sha(xml)=='39088dc6d8ae02a79ecb49c44314d51a206f3a2685c73356d34d2f837cc5cb29'
    mask,full,files=map(d.read,(pack,objects,xml))
    assert mask.keys()==files.keys()==full.keys()
    out=[]
    for key,data in mask.items():
        p=P/files[key]['path']
        assert sha(p)==files[key]['sha']
        body=E.parse(p).getroot().find('body')
        obs={e.get('id'):e for e in body.iter() if e.tag in ('table-wrap','fig')}
        objects0=[]
        for ob,caption in zip(full[key]['objects'],data['f'],strict=True):
            src=obs[ob['id']]
            assert ob['caption']==caption
            strings=[[' '.join(''.join(c.itertext()).split()) for c in row if c.tag in ('th','td')] for row in src.iter('tr')]
            assert bool(strings)==(src.tag=='table-wrap')
            objects0.append(strings)
        out.append([data['p'],objects0])
    assert len(out)==33 and sum(len(v) for v,_ in out)==408
    assert sum(len(o) for _,o in out)==385
    assert sum(s.count('[REF]') for v,_ in out for s in v)==637
    assert sum(len(z) for _,o in out for z in o)==3765
    assert sum(len(r) for _,o in out for z in o for r in z)==22700
    return out
def inputs():
    assert d.read(anon)==build()
    return {'in.json':anon}
j.inputs=inputs
def pins():
    src=[Path(__file__),pack,objects,xml,anon,j.PLAN,j.SPEC,Path(j.__file__),P/'return_code.py',P/'dispatch_fifty.py',j.B/'dispatch.py']
    return {f.relative_to(P.parent).as_posix():sha(f) for f in src}
def check():
    assert d.read(lock)['pins']==pins()
    inputs()
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        assert not anon.exists() and not lock.exists()
        data=build()
        with anon.open('x',encoding='utf8')as f:json.dump(data,f,separators=(',',':'),ensure_ascii=False)
        d.write(lock,dict(utc=d.utc(),pins=pins()))
        check()
        print(sha(lock),sha(anon),anon.stat().st_size)
    else:
        check()
        mode,num=sys.argv[1:3]
        assert num in ('1','2')
        dest=P/('数字回指程序'+num)
        if mode=='ask'and len(sys.argv)==3:
            if num=='2':
                old=d.read(P/'数字回指程序1/run.json')
                assert not old['outputs']and not old['stdout_bytes']and old['exit']
            j.ask(dest)
        elif mode=='run'and len(sys.argv)==4:j.run(dest,sys.argv[3])
        else:raise ValueError(mode)
