"""Adapt the old page limit only. Preserve earlier receipt and its charter."""
from collect import *
import inspect
before="assert 0<len(json.loads(data)['resultList']['result'])<=75"
after=before.replace('75','180')
src=inspect.getsource(f.run)
assert src.count(before)==1 and f.read(G/'fetch_spec.json')==spec()
exec(src.replace(before,after),vars(f))
pin=G/'catalog_spec.json'
payload=dict(old=f.digest(G/'fetch_spec.json'),initial=f.digest(G/'raw/r1.jsonl'),program=f.digest(Path(__file__)),from_line=before,to_line=after)
if __name__=='__main__':
    assert __debug__
    if not pin.exists():s.put(pin,payload)
    assert f.read(pin)==payload
    if sys.argv[1]=='fetch':
        assert len(sys.argv)==3 and sys.argv[2].isalnum()
        f.run(sys.argv[2])
    elif sys.argv[1:]in (['write'],['check']):s.scan(sys.argv[1]=='write')
    else:raise ValueError()
