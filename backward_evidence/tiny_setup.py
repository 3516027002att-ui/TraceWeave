"""Download only the three pinned UER data files. Verify their exact public blob hashes."""
from pathlib import Path
from hashlib import sha256,sha1
from concurrent.futures import ThreadPoolExecutor
from tempfile import gettempdir
import requests
REV='151f4204cbb5784c4126a89a94ef0bb044273ac0'
ROOT=Path(gettempdir())/'openo1-evidence-181217'/'uer'/REV
HASH={'config.json':'da18aa8120b2e71393339640bc435ceb39e8ab1c','vocab.txt':'d6d2cba4b300610ee478af74ec2a7d5afcc7ddbd','pytorch_model.bin':'194e5adf1875070804fb6117eb52f66be1fbcfb6a0f04c885e1f85f707ea423c'}
def check(file,data):
    value=sha256(data).hexdigest() if file.endswith('.bin') else sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    if value!=HASH[file]:
        raise ValueError((file,value))
def download(file):
    f=ROOT/file
    if not f.exists():
        url=f'https://huggingface.co/uer/chinese_roberta_L-2_H-128/resolve/{REV}/{file}'
        r=requests.get(url,timeout=60)
        r.raise_for_status()
        check(file,r.content)
        f.write_bytes(r.content)
    check(file,f.read_bytes())
    print(file,f.stat().st_size,flush=True)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download,HASH))
