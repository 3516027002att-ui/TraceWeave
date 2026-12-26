"""Official HTTP range + CRC/SHA checks. The new member payload is never cached."""
import io,hashlib,json,struct,zipfile,zlib
from proofext_fetch import URL,SIZE,TAG,CACHE,SUFFIX,readbytes
from flipworld_audit import digest
SETS={'depth-2':0xe13fce48,'birds-electricity':0xb6ce1881}
OLD=['OWA-'+kind+'-meta-'+sp+'.jsonl' for kind in ('depth-3','depth-5','NatLang')
    for sp in (('dev','test','train') if kind=='NatLang' else ('dev','test'))]
def member(kind):
    name='proofwriter-dataset-V2020.12.3/OWA/'+kind+'/meta-test.jsonl'
    with zipfile.ZipFile(io.BytesIO((CACHE/'directory.bin').read_bytes())) as z:
        info=z.getinfo(name)
    assert info.CRC==SETS[kind] and info.compress_type==8
    return dict(name=name,start=SIZE-SUFFIX+info.header_offset,crc=hex(info.CRC),
                compressed=info.compress_size,bytes=info.file_size)
def config():
    return dict(url=URL,size=SIZE,etag=TAG,central=digest(CACHE/'directory.bin'),
                old={k:digest(CACHE/k) for k in OLD},new={k:member(k) for k in SETS})
def key(doc):
    return hashlib.sha256(doc['theory'].encode()).hexdigest()
def excluded():
    result=set()
    for k in OLD:
        with (CACHE/k).open(encoding='utf8') as data:
            for line in data:result.add(key(json.loads(line)))
    return result
def load(kind):
    info=member(kind)
    block=readbytes(info['start'],info['start']+info['compressed']+512)
    assert block[:4]==b'PK\x03\x04'
    n,e=struct.unpack_from('<HH',block,26)
    assert block[30:30+n].decode()==info['name']
    pos=30+n+e
    payload=block[pos:pos+info['compressed']]
    assert len(payload)==info['compressed']
    sha=hashlib.sha256()
    crc=length=0
    dec=zlib.decompressobj(-15)
    for start in range(0,len(payload),8192):
        x=dec.decompress(payload[start:start+8192])
        crc=zlib.crc32(x,crc)
        sha.update(x)
        length+=len(x)
    assert dec.eof and length==info['bytes'] and crc==SETS[kind]
    info.update(sha256=sha.hexdigest(),payload_sha256=hashlib.sha256(payload).hexdigest())
    return info,payload
def docs(payload):
    tail=b''
    dec=zlib.decompressobj(-15)
    for start in range(0,len(payload),8192):
        chunk=tail+dec.decompress(payload[start:start+8192])
        *lines,tail=chunk.split(b'\n')
        for line in lines:yield json.loads(line)
    if tail.strip():yield json.loads(tail)
    assert dec.eof
