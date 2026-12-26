"""Read only required byte ranges of the pinned public AWQ safetensors shard.
A full checkpoint, remote model code and model API are never needed.
"""
from __future__ import annotations
from pathlib import Path
from tempfile import gettempdir
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib, struct, time, json, requests, threading
REV='b25037543e9394b818fdfca67ab2a00ecc7dd641'
MODEL='Qwen/Qwen2.5-7B-Instruct-AWQ'
ROOT=Path(gettempdir())/'openo1-evidence-181217'/'awq'
ROOT.mkdir(exist_ok=True,parents=True)
URL=f'https://huggingface.co/{MODEL}/resolve/{REV}/'
FILE='model-00001-of-00002.safetensors'
SIZE=3996422976
DEPTH=14
LOCAL=threading.local()

def get(file,begin=None,end=None):
    if not hasattr(LOCAL,'s'):LOCAL.s=requests.Session()
    f=ROOT/(file if begin is None else f'range_{begin}_{end-1}')
    if f.is_file() and (begin is None or f.stat().st_size==end-begin):return f
    for attempt in range(5):
        try:
            kw={'Range':f'bytes={begin}-{end-1}','Accept-Encoding':'identity'} if begin is not None else {}
            with LOCAL.s.get(URL+file,headers=kw,stream=True,timeout=(12,50)) as reply:
                reply.raise_for_status()
                if begin is not None:
                    assert reply.status_code==206 and reply.headers.get('Content-Range')==f'bytes {begin}-{end-1}/{SIZE}'
                tmp=f.with_suffix('.partial')
                with tmp.open('wb') as stream:
                    for chunk in reply.iter_content(256*1024):stream.write(chunk)
                if begin is not None:assert tmp.stat().st_size==end-begin
                tmp.replace(f)
                return f
        except Exception as exc:
            if attempt==4:raise RuntimeError(f'{file} at {begin} {type(exc).__name__}') from None
            time.sleep(1+attempt)
def header():
    raw=get(FILE,0,131072).read_bytes()
    n=struct.unpack('<Q',raw[:8])[0]
    meta=json.loads(raw[8:8+n])
    assert n==70456 and meta['model.embed_tokens.weight']['shape']==[152064,3584]
    return n+8,meta

def fetch(inter,runners=5):
    work=[]
    for a,b in inter:
        for x in range(a,b,16*1024**2):
            work.append((x,min(b,x+16*1024**2)))
    start=time.perf_counter()
    with ThreadPoolExecutor(runners) as pool:
        futures=[pool.submit(get,FILE,a,b) for a,b in work]
        for n,job in enumerate(as_completed(futures)):
            job.result()
            if n%12==0 or n==len(futures)-1:print('ranges',n+1,len(futures),round(time.perf_counter()-start,1),flush=True)
    return work

def chunks(layer):
    origin,meta=header()
    answer=[]
    for dt in ('I32','F16'):
        bounds=sorted(v['data_offsets'] for k,v in meta.items() if k.startswith(f'model.layers.{layer}.') and v['dtype']==dt)
        assert bounds and all(u[1]==v[0] for u,v in zip(bounds,bounds[1:]))
        answer.append((origin+bounds[0][0],origin+bounds[-1][1]))
    return answer

def weights():
    start=time.perf_counter()
    for f in ('config.json','tokenizer.json'):get(f)
    ranges=[b for i in [0,1,2,3,4,5,6,7,8,9,10,11,12,13] for b in chunks(i)]
    assert len(ranges)==2*DEPTH
    blocks=fetch(ranges)
    manifest=[]
    for a,b in blocks:
        data=get(FILE,a,b).read_bytes()
        manifest.append([a,b,hashlib.sha256(data).hexdigest()])
    payload={'model':MODEL,'revision':REV,'ranges':manifest,'bytes':sum(b-a for a,b in blocks),
             'config':hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest(),
             'tokenizer':hashlib.sha256((ROOT/'tokenizer.json').read_bytes()).hexdigest(),
             'header':hashlib.sha256(get(FILE,0,131072).read_bytes()[:header()[0]]).hexdigest()}
    Path(__file__).with_name('qwen_blocks.json').write_text(json.dumps(payload,indent=1)+'\n',encoding='utf8')
    print('completed',payload['bytes'],round(time.perf_counter()-start,1),flush=True)

def embedding_chunks(ids):
    offset,meta=header()
    origin=offset+meta['model.embed_tokens.weight']['data_offsets'][0]
    ranges=[]
    step=3584*2
    for i in sorted(set(ids)):
        begin=origin+int(i)*step
        if ranges and begin-ranges[-1][1]<=256*1024:
            ranges[-1][1]=begin+step
        else:ranges.append([begin,begin+step])
    return origin,ranges

if __name__=='__main__':
    weights()
