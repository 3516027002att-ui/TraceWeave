"""Fetch public metadata only. Avoid loading the LLM harness with little available RAM."""
from fetch import *
import os
root=Path(__file__).resolve().parent
def main():
    folder=root/'题录'
    folder.mkdir(exist_ok=True)
    for k in TERMS:
        dest=folder/(k+'.json')
        receipt=folder/(k+'_receipt.json')
        if receipt.exists():continue
        assert not dest.exists()
        if psutil.virtual_memory().available<345*M:
            print('pause before',k,flush=True)
            return
        url=directory(k)
        row={'code':k,'url':url,'begin':utc()}
        try:
            with opener.open(Request(url,headers={'User-Agent':'ResearchEvidence/1.0 (article text comparison)'}),timeout=28) as resp, dest.open('xb') as out:
                n=0
                h=hashlib.sha256()
                while block:=resp.read(64*1024):
                    n+=len(block)
                    if n>16*M:raise ValueError('length')
                    h.update(block);out.write(block)
                row.update(status=resp.status,size=n,sha256=h.hexdigest())
            recs=json.loads(dest.read_bytes())['resultList']['result']
            row['records']=len(recs)
        except HTTPError as e:row.update(status=e.code)
        except Exception as e:row.update(status='failed',reason=type(e).__name__)
        row.update(end=utc(),remaining=round(psutil.virtual_memory().available/M,1),rss=round(psutil.Process().memory_info().rss/M,1))
        with receipt.open('x',encoding='utf8') as f:json.dump(row,f,indent=1)
        print(k,row['status'],row.get('records',0),row['remaining'],flush=True)
        time.sleep(1.4)
if __name__=='__main__':main()
