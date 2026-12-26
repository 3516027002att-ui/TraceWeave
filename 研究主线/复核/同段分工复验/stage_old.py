"""Stage only the old test articles. No answer columns outside this process."""
import json, sys
from pathlib import Path
import numpy as np
from stage_scores import H, digest, read, copy, sealed, lock, exclusive, validate_provider

O = H/'..'/'一段里的不同用处'
NAME = '旧八篇再列'
KEYS = 'h4 h5 h7 i4 i5 i7 t5 t6'.split()
FIELDS = "Sym BM Chr Mini qwen0 qwen12 T Tqwen0 Tqwen12".split()

def original_files():
    return [O/(t+'.json') for t in ('提议齐备','相同输入封存','answers','三法逐对','各处预测','分组全表')]+[
        H/'再列一段交回.json', H/'再列一段/duplicate.py', H/'stage_old.py', H/(NAME+'前.md'), H/(NAME+'.txt')]

def verify_input(work):
    data=read(O/'answers.json')
    assert read(work/'slots.json')=={k:dict(slots=[dict(p=t['p']) for t in data[k]['slots']]) for k in KEYS}
    assert digest(work/'duplicate.py')==digest(H/'再列一段/duplicate.py')
    with np.load(O/'相同输入/fixed.npz') as src, np.load(work/'scores.npz') as target:
        assert set(target.files)=={k+'_b_'+m for k in KEYS for m in FIELDS}
        for item in target.files:
            assert np.array_equal(src[item],target[item])
    return {f:digest(work/f) for f in ['duplicate.py','slots.json','scores.npz']}

def prepare(work):
    for item in original_files()[:2]+[H/'再列一段交回.json']:sealed(item)
    assert not work.exists()
    data=read(O/'answers.json')
    slots={k:dict(slots=[dict(p=t['p']) for t in data[k]['slots']]) for k in KEYS}
    assert sum(len(s['slots'])for s in slots.values())==132
    assert sum(len({a['p']for a in s['slots']})for s in slots.values())==105
    work.mkdir()
    exclusive(work/'slots.json',json.dumps(slots).encode())
    with np.load(O/'相同输入/fixed.npz') as src:
        np.savez(work/'scores.npz',**{k+'_b_'+m:src[k+'_b_'+m] for k in KEYS for m in FIELDS})
    copy(H/'再列一段/duplicate.py',work/'duplicate.py')
    registry=H/(NAME+'输入.json')
    exclusive(registry,json.dumps(verify_input(work),indent=2).encode())
    lock(H/(NAME+'前.json'),original_files()+[registry])
    print('8 articles, 105 paragraphs, 132 rows')

def collect(work):
    pre=H/(NAME+'前.json')
    sealed(pre)
    assert verify_input(work)==read(H/(NAME+'输入.json'))
    out=H/NAME
    item=read(out/'run.json')
    validate_provider(item)
    assert item['exit']==0 and item['spec_sha256']==digest(H/(NAME+'.txt'))
    copy(work/'changes.json',out/'changes.json')
    lock(H/(NAME+'交回.json'), [pre,*out.iterdir()])
    print('received',item['seconds'])

if __name__=='__main__':
    assert __debug__
    {'prepare':prepare,'collect':collect}[sys.argv[1]](Path(sys.argv[2]))
