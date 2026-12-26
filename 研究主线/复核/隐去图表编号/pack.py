"""Combine only anonymised files. The packed order is the order of examples, never a cross-document context."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
KEYS=['t0','i0','h0','t1','t2','i2','i3','h1','h2']
def material():
    d={}
    hashes=json.loads((HERE/'材料封存.json').read_bytes())['files']
    for tag,folder in [('v','匿名'),('d','去断口')]:
        for k in KEYS:
            f=folder+'/'+k+'.json'
            b=(HERE/f).read_bytes()
            assert hashlib.sha256(b).hexdigest()==hashes[f]
            a=json.loads(b)
            assert list(a)==['p','f'] and len(a['p'])==24 and 4<=len(a['f'])<=36
            assert all(u.strip() for v in a.values()for u in v)
            d[tag+k]=a
    for k in KEYS:assert len(d['v'+k]['f'])==len(d['d'+k]['f'])
    return d
if __name__=='__main__':
    q=argparse.ArgumentParser()
    g=q.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--make',action='store_true')
    dest=HERE/'pack.json'
    raw=json.dumps(material(),ensure_ascii=False,allow_nan=False,indent=1).encode('utf8')
    if q.parse_args().check:assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:f.write(raw)
    print('pack',len(raw),hashlib.sha256(raw).hexdigest())
