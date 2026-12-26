"""Research-side catalog. Reuse exact downloader and audit code from prior waves."""
from pathlib import Path
import sys,inspect,json
X=Path(__file__).resolve().parent
G=X.parent/'decisions'
sys.path.insert(0,str(G))
import collect as c
from urllib.parse import urlencode
f,s=c.f,c.s
def known():
    prev=c.known()
    prev.update(v['doi'].lower()for v in f.read(G/'sources.json').values())
    for p in sorted((G/'raw').glob('?.json')):
        prev.update(i.get('doi','').lower()for i in f.read(p)['resultList']['result'])
    return prev
terms={
'h':'TABLE:"H1" AND (ABSTRACT:"hypotheses" OR ABSTRACT:"mediating" OR ABSTRACT:"mediating effect" OR ABSTRACT:"structural equation")',
'v':'BODY:"hypotheses" AND (TABLE:"supported" OR TABLE:"rejected")',
'm':'ABSTRACT:"mediating effect" AND (ABSTRACT:"self-efficacy" OR ABSTRACT:"satisfaction" OR ABSTRACT:"work engagement" OR ABSTRACT:"social support")',
'e':'(ABSTRACT:"regional development" OR ABSTRACT:"economic growth" OR ABSTRACT:"policy effects" OR ABSTRACT:"policy effect" OR ABSTRACT:"environmental policy") AND (ABSTRACT:"panel data" OR ABSTRACT:"difference-in-differences" OR ABSTRACT:"spatial")'}
def queries():
    for a,b in terms.items():
        expr=f.f.BASE_QUERY+' AND '+b
        yield a,f.f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=180,resultType='lite'))
def spec():
    return dict(**c.orig(),catalog=f.digest(G/'collect.py'),controller=f.digest(Path(__file__)),reader=f.digest(c.A/'source.py'),query=list(map(list,queries())))
for lib in (f,s):
    lib.known=known;lib.queries=queries;lib.A=X;lib.O=X/'raw';lib.spec=spec
src=inspect.getsource(f.run)
prev="assert 0<len(json.loads(data)['resultList']['result'])<=75"
assert src.count(prev)==1
exec(src.replace(prev,prev.replace('75','180')),vars(f))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='fetch':
        assert sys.argv[2].isalnum()
        f.run(sys.argv[2])
    elif sys.argv[1:]in (['write'],['check']):s.scan(sys.argv[1]=='write')
    else:raise ValueError()
