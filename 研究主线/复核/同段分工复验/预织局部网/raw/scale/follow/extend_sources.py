"""Predeclared extra distribution. Does not combine scores with the preceding wave."""
from pathlib import Path
import sys,inspect,json
X=Path(__file__).resolve().parent
Z=X/'extra'
sys.path.insert(0,str(X))
import collect_more as old
from urllib.parse import urlencode
c=old.c;f=old.f;s=old.s
def known():
    prior=old.known()
    prior.update(q['doi'] for q in f.read(X/'sources.json').values())
    for p in sorted((X/'raw').glob('?.json')):
        prior.update(i.get('doi','').lower()for i in f.read(p)['resultList']['result'])
    return prior
terms={'u':'TABLE:"not supported" AND (BODY:"hypotheses" OR TABLE:"H1")',
       'd':'TABLE:"H1" AND TABLE:"H2" AND (BODY:"structural equation" OR BODY:"PLS-SEM" OR BODY:"mediating")',
       'p':'(BODY:"not supported" OR BODY:"rejected") AND (ABSTRACT:"PLS-SEM" OR ABSTRACT:"structural equation modeling")',
       't':'TABLE:"supported" AND BODY:"hypothesis" AND (BODY:"bootstrapping" OR BODY:"indirect effect")'}
def queries():
    for a,b in terms.items():
        expr=f.f.BASE_QUERY+' AND '+b
        yield a,f.f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=510,resultType='lite'))
class Batch(set):
    pass
def seen():
    v=Batch(known());v.taken=0;return v
def choices(v,raw):
    data=json.loads(raw)['resultList']['result'][:510]
    for x in range(0,len(data),80):
        for doi,pid,skip in c.f0(v,json.dumps(dict(resultList=dict(result=data[x:x+80]))).encode()):
            if not skip:
                if v.taken>=360:skip='cap'
                else:v.taken+=1
            yield doi,pid,skip
def spec():
    return dict(program=f.digest(Path(__file__)),base=f.digest(X/'source_lock.json'),known=sorted(known()),
       query=list(map(list,queries())),files={p.name:f.digest(p)for p in (X/'extension.md',X/'design.md',X/'graphs.py',X/'collect_more.py',X.parent/'decisions/collect.py',old.c.A/'fetch_hold.py',old.c.A/'source.py')})
for lib in (f,s):
    lib.known=seen;lib.queries=queries;lib.A=Z;lib.O=Z/'raw';lib.spec=spec;lib.choices=choices
src=(c.A/'fetch_hold.py').read_text(encoding='utf8').split('def run(tag):',1)[1].split("if __name__==",1)[0]
assert src.count('<=75')==1
exec('def run(tag):'+src.replace('<=75','<=510'),vars(f))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='fetch':
        assert sys.argv[2].isalnum()
        f.run(sys.argv[2])
    elif sys.argv[1:]in (['write'],['check']):s.scan(sys.argv[1]=='write')
    else:raise ValueError()
