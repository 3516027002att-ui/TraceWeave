"""Adapt only oN JSON container to delivered offset-list interface, preserving source hashes."""
from cross_job import *
from pathlib import Path
import re
from hashlib import sha256
def values():
    raw=inputs();dest=S/'cross1'
    r=j.d.read(dest/'run.json')
    assert r['inputs']=={k:j.digest(p)for k,p in raw.items()}
    assert r['outputs']['cue.py']==j.digest(dest/'cue.py')=='28fca388428162a2a194c421d421e63bb28b5961acd081eaaecc1236bc4a83d7'
    out=dest/'adapted'
    if not out.exists():
        out.mkdir()
        for k,p in raw.items():
            if not k.startswith('o'):continue
            j.d.write(out/k,j.d.read(p)['offsets'])
        with (out/'cue.py').open('xb')as f:f.write((dest/'cue.py').read_bytes())
    for k,p in list(raw.items()):
        if k.startswith('o'):
            assert j.d.read(p)['offsets']==j.d.read(out/k)
            raw[k]=out/k
    assert j.digest(out/'cue.py')==r['outputs']['cue.py']
    info=dict(r,inputs={k:j.digest(p)for k,p in raw.items()},original=j.digest(dest/'run.json'),adapter=j.digest(Path(__file__)))
    if not (out/'run.json').exists():j.d.write(out/'run.json',info)
    assert j.d.read(out/'run.json')==info
    return raw
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    j.inputs=values;values()
    j.run(S/'cross1/adapted','28fca388428162a2a194c421d421e63bb28b5961acd081eaaecc1236bc4a83d7')
