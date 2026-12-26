"""Resume the same fixed list, without opening a second connection or repeating a receipt."""
import time
from pathlib import Path
import stream_public as public
from fetch import utc
import json
if __name__=='__main__':
    due=time.monotonic()+4200
    with Path('取件续接.jsonl').open('a',encoding='utf8') as log:
        rows=public.parse('目录.json')
        while time.monotonic()<due:
            todo=[k for k,r in rows.items() if not r['exclude'] and (not Path('epmc/'+k+'.json').exists()
                  or not public.parse('epmc/'+k+'.json')['ok'] and not Path('plos/'+k+'.json').exists())]
            if not todo:
                print('queue empty',flush=True)
                break
            if public.avail()>=360:
                log.write(json.dumps(dict(utc=utc(),remaining=len(todo),free=public.avail()))+'\n');log.flush()
                public.run()
            time.sleep(6)
        else:print('time cap',flush=True)
