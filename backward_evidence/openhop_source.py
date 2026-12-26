"""Fetch a versioned HotpotQA validation parquet, no dataset loader code."""
import hashlib,os,tempfile,urllib.request
from pathlib import Path
from contextlib import closing
REV="1908d6afbbead072334abe2965f91bd2709910ab"
URL="https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"+REV+"/distractor/validation-00000-of-00001.parquet"
DIGEST="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
SIZE=27452575
FILE=Path(tempfile.gettempdir())/'openo1-ev-hotpot-181313'/'dev.parquet'
def verified(path=FILE):
    if not path.is_file() or path.stat().st_size!=SIZE:return False
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
def acquire():
    if verified():return FILE
    FILE.parent.mkdir(exist_ok=True,parents=True)
    block=FILE.with_suffix('.part')
    last=None
    for suffix in ['','?download=true','?raw=true']:
        try:
            with urllib.request.urlopen(URL+suffix,timeout=40) as f,block.open('wb') as o:
                while b:=f.read(262144):
                    if o.tell()+len(b)>SIZE:raise ValueError("Oversize")
                    o.write(b)
            if not verified(block):raise ValueError("Incorrect file size or SHA-256")
            block.replace(FILE)
            return FILE
        except (OSError,ValueError) as e:last=e
    raise last
def split(uid):
    bucket=int(hashlib.sha256(('OpenO1 7: '+uid).encode()).hexdigest()[:8],16)%10
    return 'design' if bucket<2 else 'cal' if bucket<5 else 'audit'
def examples(stage):
    import pyarrow.parquet as pq
    f=pq.ParquetFile(acquire())
    for chunk in f.iter_batches(batch_size=48,use_threads=False):
        for d in chunk.to_pylist():
            if split(d['id'])==stage:yield d
if __name__=='__main__':
    path=acquire()
    print(path,path.stat().st_size,DIGEST)
    for j,d in enumerate(examples('design')):
        if j>=2:break
        print(d.keys(),d['question'],d['supporting_facts'],d['context']['title'],str(d['context']['sentences'][0])[:320])
