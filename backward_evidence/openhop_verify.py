"""Independent check of the primary budget directly from original rows.
No model loading, no retrieval metadata, no packet or score helper imports.
"""
from pathlib import Path
import hashlib,json,math,collections,os,sys
from openhop_source import acquire,DIGEST
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from probe import DEFAULT
from statistics import median
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads((ROOT/p).read_bytes())
def escape(x):
    return x.translate(str.maketrans({'\\':r'\\','\t':r'\t','\r':r'\r','\n':r'\n'}))
def line(col):return '\t'.join(map(escape,col))+'\n'
def split_num(uid):return int.from_bytes(hashlib.sha256(b'OpenO1 7: '+uid.encode()).digest()[:4],'big')%10
def items():
    for chunk in pq.ParquetFile(acquire()).iter_batches(batch_size=40,use_threads=False):
        yield from chunk.to_pylist()
def main():
    assert __debug__
    data=obj('openhop_audit.json')
    lock=obj('openhop_lock.json')
    assert data['lock']==digest(ROOT/'openhop_lock.json')
    assert data['cal']==digest(ROOT/'openhop_cal.json')
    assert obj('openhop_cal.json')['sha']==data['lock']
    for name,h in lock['hash_files'].items():assert digest(ROOT/name)==h
    assert digest(ROOT/'openhop_cases.jsonl')==data['cases_sha']
    assert lock['source']==DIGEST==digest(acquire())
    tok=DEFAULT/'tokenizer.json'
    assert digest(tok)==lock['tokenizer']
    t=Tokenizer.from_file(str(tok))
    known=set();design=set();parts=collections.Counter()
    for d in items():
        assert d['id'] not in known
        known.add(d['id'])
        x=split_num(d['id'])
        parts['design' if x<2 else 'cal' if x<5 else 'audit']+=1
        if x<2:design.update(d['supporting_facts']['title'])
    assert parts['cal']==obj('openhop_cal.json')['unique'] and parts['design']==obj('openhop_design.json')['statistics']['q']
    by={n:collections.Counter() for n in lock['methods']}
    groups=collections.defaultdict(collections.Counter)
    details=collections.Counter()
    cross=collections.defaultdict(collections.Counter)
    with (ROOT/'openhop_cases.jsonl').open(encoding='utf8') as raw:
        for d,z in zip((d for d in items() if split_num(d['id'])>=5),raw,strict=True):
            uid,ok,new,n,methods=json.loads(z)
            assert uid==d['id'] and uid in known
            c=d['context']
            sf=d['supporting_facts']
            labels=set(zip(sf['title'],sf['sent_id'],strict=True))
            assert n==len(labels) and new==design.isdisjoint(sf['title'])
            locs=[(i,j,title,s) for i,(title,row) in enumerate(zip(c['title'],c['sentences'],strict=True)) for j,s in enumerate(row)]
            keys={(u,j) for i,j,u,s in locs}
            assert ok==bool(n and labels<=keys and len(keys)==len(locs))
            head=line(['Q',d['question']])
            lines=[line(['E',str(i),str(j),u,s]) for i,j,u,s in locs]
            cache={}
            for name,r in by.items():
                hit,ids,bs,k=methods[name]; assert len(set(k))==len(k)
                assert all(type(a)==int and 0<=a<len(locs) for a in k)
                predicted={(locs[a][2],locs[a][1]) for a in k}
                payload=head+''.join(lines[a] for a in k)
                if not bs:
                    assert not k and not ids and (len(head.encode())>1024 or len(t.encode(head,add_special_tokens=False).ids)>256)
                else:
                    if payload not in cache:
                        cache[payload]=(len(t.encode(payload,add_special_tokens=False).ids),len(payload.encode()))
                    assert (ids,bs)==cache[payload]
                assert ids<=256 and bs<=1024
                success=bool(ok and not labels-predicted)
                assert hit==success
                overlap=len(predicted&labels) if ok else 0
                r.update(n=1,all=hit,ids=ids,bytes=bs,hit=overlap,gold=n,em=int(success and predicted==labels),sentences=len(k))
                for group in (str(d['type']),str(d['level']),'no_title_overlap' if new else 'overlap','all'):
                    groups[group+'/'+name].update(all=hit,n=1,ids=ids,bytes=bs)
            for pair in data['paired']['contrasts']:
                u,v=pair.split(' - ')
                a=methods[u][0]-methods[v][0]
                cross[pair].update(wins=int(a>0),losses=int(a<0),n=1)
            details.update(n=1,unique_packets=len(cache),unseen=new)
    for m,z in by.items():
        a=data['rows']['256/'+m]
        assert all(z[k]==a[k] for k in z)
    for m,z in cross.items():
        a=data['paired']['contrasts'][m]
        assert z['wins']==a['wins'] and z['losses']==a['losses']
        assert math.isclose((z['wins']-z['losses'])/z['n'],a['diff'])
    assert data['stats']['n']==parts['audit']==details['n']
    assert details['unseen']==data['paired']['new_titles']
    result=dict(lock=data['lock'],source=DIGEST,script=digest(Path(__file__)),splits=parts,summary=details,
                primary=by,groups=groups,contrasts=cross,comparisons=details['n']*len(by),
                scope='Independent rescoring of primary budget using flat selected ordinals from audit log. Not an independent retrieval system or semantic judge. Groups exploratory.')
    (ROOT/'openhop_verify.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
    print(parts,details,result['comparisons'])
if __name__=='__main__':main()
