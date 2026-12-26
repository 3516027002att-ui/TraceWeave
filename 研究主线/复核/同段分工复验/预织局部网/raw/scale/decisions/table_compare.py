"""Independent raw XML comparison. Record, rather than silently fixing, sublabel failures."""
from audit_job import *
from xml.etree import ElementTree as ET
import re,collections
def own(f):
    out=[]
    for i,w in enumerate(ET.parse(f).getroot().find('body').iter('table-wrap')):
        for t,row in enumerate(w.iter('tr')):
            names=[];decs=[]
            for j,x in enumerate(row):
                u=''.join(x.itertext()).strip()
                for m in re.finditer(r'\bH[ \t]*([1-9][0-9]?[a-f]?)\b',u):
                    flag=int(bool(re.match(r'(?:[-‐–]\d|\([a-f]\d?\))',u[m.end():])))
                    names.append([j,m.start(),m.end(),m[1],flag])
                if re.fullmatch(r'(?i)(?:not\s+)?(?:accept(?:ed)?|support(?:ed)?|reject(?:ed)?|yes|no|confirmed|valid(?:ated)?)\.?',u):decs.append([j,u])
            if names or decs:out.append([i,t,names,decs])
    return out
def main(write):
    d=G/'audit1';output=d/'output'
    log=j.d.read(output/'receipt.json');r=j.d.read(d/'run.json')
    assert not log['exit']and log['unchanged']and not log.get('aborted')and not log['extra']and log['run']==j.digest(d/'run.json')
    assert r['outputs']['cue.py']==j.digest(d/'cue.py')==log['source']
    assert log['output']==j.digest(output/'cues.json')and r['inputs']=={k:j.digest(p)for k,p in inputs().items()}
    results=j.d.read(output/'cues.json')
    errors=[];cnt=collections.Counter()
    for (kind,k,f),rows in zip(items(),results,strict=True):
        cnt['docs']+=1;ours=own(f);cnt['matched_docs']+=int(rows==ours)
        for a,b in zip(ours,rows,strict=True):
            cnt['table_rows']+=1
            assert a[:2]==b[:2] and a[3]==b[3]
            cnt['decision_cells']+=len(a[3])
            for x,y in zip(a[2],b[2],strict=True):
                cnt['names']+=1
                assert x[:-1]==y[:-1]
                if x!=y:
                    assert x[-1]==1 and y[-1]==0
                    errors.append([kind,k,*a[:2],x,y])
    payload=dict(source=j.digest(Path(__file__)),log=j.digest(output/'receipt.json'),counts=dict(cnt),subflag_miss=errors)
    f=G/'table_compare.json'
    if write:j.d.write(f,payload)
    assert j.d.read(f)==payload
    print(cnt,len(errors),errors[:2],j.digest(f))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    main(sys.argv[1]=='write')
