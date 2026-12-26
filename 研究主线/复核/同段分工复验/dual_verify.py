"""Independent equality-partition audit of both directions. Never starts a model."""
from pathlib import Path
import json, sys, re, gc
from collections import Counter
from itertools import combinations, product
from xml.etree import ElementTree as ET
from tokenizers import Tokenizer
import dual_job as db
from dual_job import j,D
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
X=['income inequality','tourism development']
Y=['income distribution','globalization']
def variants():
    q=j.d.read(j.SOURCE/'pack.json')['w17']['p'][9]
    original=' '.join(''.join(ET.parse(D/'取材/w17.xml').find('.//body').findall('.//p')[43].itertext()).split())
    values=[]
    for a,b in (X,Y):
        terms=[('from',a,'to',b),('from',b,'to',a),('to',b,'from',a),('to',a,'from',b)]
        assert original.count(' '.join(terms[0]))==q.count(' '.join(terms[0]))==1
        values.append(terms)
    pre,_,rest=q.partition(' '.join(values[0][0]))
    middle,_,end=rest.partition(' '.join(values[1][0]))
    fs=[[*u,*v] for u,v in product(*values)]
    texts=[pre+' '.join(row[:4])+middle+' '.join(row[4:])+end for row in fs]
    assert q==texts[0] and len(set(texts))==16
    return fs,texts

def powers(rowids,labels,focus=None):
    """Independent certificate through direct equivalence classes of projections of 4 rows."""
    m=len(rowids[0])
    varying=[k for k in range(m) if len({s[k] for s in rowids})>1]
    assert len(varying)<17
    family=[]
    for n in range(len(varying)+1):
        for s in combinations(varying,n):
            if any(T.issubset(s) for T in family):continue
            projection=[tuple(row[t] for t in s) for row in rowids]
            if focus is None:
                good=len(set(zip(projection,labels)))==len(set(projection))
            else:
                good=all(label==labels[focus] for k,label in enumerate(labels) if projection[k]==projection[focus])
            if good:family.append(frozenset(s))
    return family
def audit(rows):
    # Check an independent *product* representation first. Exact factorization then reduces
    # all 255 local and global family checks to tiny one-dimensional truth tables.
    m=max(map(len,rows))
    arr=[r+[-1]*(m-len(r)) for r in rows]
    vs=[k for k in range(m) if len({r[k]for r in arr})>1]
    one=[arr[i*4]for i in range(4)]
    two=arr[:4]
    masks=[]
    for block in (one,two):
        masks.append({k for k in vs if len({r[k] for r in block})>1})
    assert not masks[0]&masks[1] and masks[0]|masks[1]==set(vs)
    for u,v in product(range(4),repeat=2):
        assert arr[4*u+v]==[one[u][k] if k in masks[0] else two[v][k] for k in range(m)]
    labels=[0,1,0,1]
    out={'lengths':list(map(len,rows)),'vary':vs,'values':[[row[k]for k in vs]for row in arr]}
    out.update({t:{'local':[]} for t in ('first','second','both')})
    conv=lambda a:sorted([sorted(x) for x in a],key=lambda r:(len(r),r))
    def fam(block):
        return [powers(block,labels,i) for i in [0,1,2,3,None]]
    f1,f2=fam(one),fam(two)
    for n in [*range(16),None]:
        a,b=(f1[-1],f2[-1]) if n is None else (f1[n//4],f2[n%4])
        paired=[x|y for x,y in product(a,b)]
        for t,value in [('first',a),('second',b),('both',paired)]:
            if n is None:out[t]['global']=conv(value)
            else:out[t]['local'].append(conv(value))
    return out
def read_rep(k,source,slots,paths):
    if k=='slots':return slots
    tk=Tokenizer.from_file(str(paths[k+'.json']))
    tk.no_truncation()
    tk.no_padding()
    return [v.ids for v in tk.encode_batch(source,add_special_tokens=False)]
def run(n):
    assert j.d.read(db.pin)['hash']==db.pins()
    base=D/(db.name+'程序'+n)
    dest=base/'output'
    job=j.d.read(base/'run.json')
    rec=j.d.read(dest/'receipt.json')
    assert (job['provider'],job['endpoint'],job['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert job['outputs']=={'cue.py':j.digest(base/'cue.py')} and not(job['exit'] or job['extra'] or job.get('issue') or job.get('aborted'))
    assert rec['source']==job['outputs']['cue.py'] and rec['run']==j.digest(base/'run.json') and rec['launcher']==j.digest(Path(j.__file__))
    assert rec['unchanged'] and not(rec['extra'] or rec['exit'] or rec.get('aborted')) and rec['output']==j.digest(dest/'cues.json')
    assert job['inputs']==rec['inputs']==db.pins()['inputs']
    actual=j.d.read(dest/'cues.json')
    paths=db.inputs()
    assert set(actual)==set(db.hashes)|{'slots'}
    slots,src=variants()
    for k in [*db.hashes,'slots']:
        rows=read_rep(k,src,slots,paths)
        expected=audit(rows)
        assert set(expected)==set(actual[k])
        for field in expected:
            assert json.dumps(expected[field],sort_keys=True)==json.dumps(actual[k][field],sort_keys=True),(k,field)
        print(k,sorted(set(map(len,rows))),'vary',expected['vary'],'same bag', all(Counter(r)==Counter(rows[0]) for r in rows))
        for key in ['first','second','both']:
            ref=expected[key]
            print(key,'global',dict(Counter(map(len,ref['global']))),'focal',*[dict(Counter(map(len,ref['local'][i]))) for i in [0,5,10,15]])
        if k in ('qwen','slots'):
            print('second',expected['second']['global'],'r0',expected['second']['local'][0])
        gc.collect()
    print('PASS: all 255 families, 80 full projected rows')
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['1'],['2'])
    run(sys.argv[1])
