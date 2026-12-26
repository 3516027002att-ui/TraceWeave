"""Read the official ProofWriter static archive by validated HTTP byte ranges."""
import io
import json
import hashlib
import struct
from pathlib import Path
import tempfile
import urllib.request
import zipfile
import zlib

CACHE=Path(tempfile.gettempdir())/'openo1-proofext-181233-ba19'
URL='https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip'
SIZE=214185889
TAG='"abe79e94eb3205ff0978c88eeffaeedc-26"'
SUFFIX=65536

def readbytes(start,end):
    req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}','If-Match':TAG})
    with urllib.request.urlopen(req,timeout=30) as r:
        if r.status!=206 or r.headers['Content-Range']!=f'bytes {start}-{end}/{SIZE}' or r.headers['ETag']!=TAG:
            raise ValueError('Wrong archive version or unsupported HTTP Range')
        answer=r.read(end-start+2)
        assert len(answer)==end-start+1
        return answer

def fetch(name):
    CACHE.mkdir(exist_ok=True,parents=True)
    directory=CACHE/'directory.bin'
    if not directory.exists():
        directory.write_bytes(readbytes(SIZE-SUFFIX,SIZE-1))
    with zipfile.ZipFile(io.BytesIO(directory.read_bytes())) as z:
        member='proofwriter-dataset-V2020.12.3/'+name
        info=z.getinfo(member)
    start=SIZE-SUFFIX+info.header_offset
    assert info.compress_type==8 and info.file_size<=50_000_000 and info.compress_size<3_000_000
    raw=CACHE/(name.replace('/','-')+'.raw')
    result=CACHE/name.replace('/','-')
    if not raw.exists():
        raw.write_bytes(readbytes(start,start+info.compress_size+512))
    block=raw.read_bytes()
    assert block[:4]==b'PK\x03\x04'
    n,e=struct.unpack_from('<HH',block,26)
    assert block[30:30+n].decode()==member
    payload=block[30+n+e:30+n+e+info.compress_size]
    assert len(payload)==info.compress_size
    sha=hashlib.sha256()
    crc=length=0
    dec=zlib.decompressobj(-15)
    with result.open('wb') as f:
        for pos in range(0,len(payload),32768):
            chunk=dec.decompress(payload[pos:pos+32768])
            f.write(chunk);sha.update(chunk)
            crc=zlib.crc32(chunk,crc)
            length+=len(chunk)
    assert dec.eof and length==info.file_size and crc==info.CRC
    return result,dict(path=member,bytes=length,zip_offset=start,compressed_size=info.compress_size,
                   crc32=hex(crc),sha256=sha.hexdigest())

