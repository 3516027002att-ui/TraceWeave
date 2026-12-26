"""One public publisher attempt for each failed original identifier. No fallback after this attempt."""
import json,time,re,psutil
from pathlib import Path
import getpublic as lib
start=time.monotonic()
data=json.loads(Path('missing.json').read_bytes())
assert len(set(u['doi']for u in data))==len(data)
with Path('results.jsonl').open('x',encoding='utf8')as f:
    for rec in data:
        if time.monotonic()-start>2050 or psutil.virtual_memory().available<2650*2**20 or psutil.Process().memory_info().rss>290*2**20:raise RuntimeError('resource limit')
        code,doi=rec['code'],rec['doi']
        assert re.fullmatch('[udwts][0-9]{2}',code)and re.fullmatch(r'10\.1371/journal\.pone\.[0-9]+',doi)
        url=f'https://{lib.PUBLISHER_HOST}/plosone/article/file?id={doi}&type=manuscript'
        entry,ok=lib.perform_attempt(code,url,lib.PUBLISHER_HOST,doi,'publisher',lib.STORAGE_HOST)
        f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        f.flush()
        time.sleep(1.3)
print('completed',len(data))
