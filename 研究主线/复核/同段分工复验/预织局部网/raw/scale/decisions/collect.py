"""Use the previous downloader with a separate corpus, explicit query list and complete lineage."""
from pathlib import Path
import sys,json
G=Path(__file__).resolve().parent
A=G.parent/'hold'
sys.path.insert(0,str(A))
import fetch_hold as f,source as s
from urllib.parse import urlencode
old_known=f.known
def known():
    prev=old_known()
    for p in (A/'raw').glob('?.json'):prev.update(x.get('doi','').lower()for x in f.read(p)['resultList']['result'])
    for j in ('dev','test'):
        prev.update(q['doi'].lower()for q in f.read(G.parent/'long'/j/'private.json').values())
    return prev
def queries():
    method='(ABSTRACT:"structural equation" OR ABSTRACT:"mediation")'
    for key,condition in [('n','TABLE:"not supported" AND '+method),('r','TABLE:"rejected" AND '+method),('f','(BODY:"not supported" OR BODY:"rejected") AND (ABSTRACT:"PLS-SEM" OR ABSTRACT:"structural equation modeling")')]:
        expr=f.f.BASE_QUERY+' AND '+condition
        yield key,f.f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=180,resultType='lite'))
def choices(seen,raw):
    items=json.loads(raw)['resultList']['result'][:180]
    for x in range(0,len(items),80):
        yield from f0(seen,json.dumps(dict(resultList=dict(result=items[x:x+80]))).encode())
f0=f.choices;orig=f.spec
def spec():return dict(**orig(),new=f.digest(Path(__file__)),reader=f.digest(A/'source.py'),query=list(map(list,queries())))
for x in [s,f]:
    x.known=known;x.queries=queries;x.A=G;x.O=G/'raw';x.choices=choices;x.spec=spec
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='fetch':
        assert len(sys.argv)==3 and sys.argv[2].isalnum()
        f.run(sys.argv[2])
    elif sys.argv[1:] in (['write'],['check']):s.scan(sys.argv[1]=='write')
    else:raise ValueError()
