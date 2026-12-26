"""Continue the same job, following publisher redirects to its manuscript host only."""
from publisher import *
from pathlib import Path
from urllib.parse import urlsplit
class Download(requests.Session):
    def get(self,url,**kw):
        r=super().get(url,**kw)
        if r.status_code!=302:return r
        with r:
            assert urlsplit(url).hostname=='journals.plos.org'
            target=r.headers['Location']
            x=urlsplit(target)
            assert x.scheme=='https'and x.netloc=='corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com'
        try:return super().get(target,**kw)
        except Exception as e:raise RuntimeError(type(e).__name__)from None
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    assert {n:digest(BASE/n)for n in ('design.md','gather.json','gather.py','publisher.py')}==json.loads((BASE/'publisher.json').read_bytes())
    pin=BASE/'redirect.json'
    cfg={'source':digest(Path(__file__)),'parent':digest(BASE/'publisher.json'),'first':digest(O/'a.jsonl')}
    if not pin.exists():
        with pin.open('x')as out:json.dump(cfg,out)
    assert json.loads(pin.read_bytes())==cfg
    requests.Session=Download
    run(sys.argv[1])
