"""Re-read all XML rows in publisher order. Integer thresholds, SciPy F survival and exact pair checks.
Post-hoc sensitivity: propagate half of each printed F's last decimal as well as p's.
Usage: tri_verify.py 1 [save]. No model calls or network.
"""
from pathlib import Path
import os, sys, json, hashlib, math, re
from collections import defaultdict
from decimal import Decimal
from itertools import combinations, product
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from lxml import etree
from scipy.stats import f as fdist
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def flat(node):return ' '.join(node.xpath('string(.)').split())
def thresholds(value):return ''.join(str(int(value<t))for t in [100,500,1000])
def range_last(num):
    x=Decimal(num)
    unit=Decimal(1).scaleb(x.as_tuple().exponent)/2
    return [float(max(0,x-unit)),float(x+unit)]
def tails(fs):
    a,b=range_last(fs)
    return [float(fdist.sf(v,2,13)) for v in [b,a]]
def pins(folder):
    pre=D/'三表方向读前.json'
    assert sha(pre)=='27634ae2c7f0b1733c18f3295e68270b6d198848c9044ddd1d2d0a3bb2d7cb57'
    pins=load(pre)['hash']
    for rel,h in pins['docs'].items():assert sha(D.parent/rel)==h
    run=load(folder/'run.json')
    receipt=load(folder/'output/receipt.json')
    assert run['inputs']==pins['inputs']==receipt['inputs']
    assert (run['provider'],run['endpoint'],run['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert not any(v.get(k) for v in [run,receipt]for k in ['exit','extra','issue','aborted'])
    assert run['outputs']=={'cue.py':receipt['source']} and receipt['source']==sha(folder/'cue.py')
    assert receipt['run']==sha(folder/'run.json') and receipt['unchanged']
    assert receipt['output']==sha(folder/'output/cues.json')
    assert receipt['launcher']==sha(D/'cue_job.py')
    return pins['inputs']
def verify(num):
    folder=D/('三表方向程序'+num)
    sources=pins(folder)
    raw=load(folder/'output/cues.json')
    tc=['w17','w19','u03']
    assert set(raw)==set(tc)
    files=['取材','后三类补取','前两类补取']
    ids=['pone.0301628.t008','pone.0291651.t003','pone.0301287.t007']
    notes=['','(*: statistically significant at %5, ** statistically significant at %10)','Note: * p<0.1 ** p<0.05 *** p<0.01']
    report={}
    for ix,k in enumerate(tc):
        p=D/files[ix]/(k+'.xml')
        assert sha(p)==sources[p.name]
        doc=etree.parse(str(p),etree.XMLParser(resolve_entities=False,no_network=True))
        table,=doc.xpath('//body//table-wrap[@id=$i]',i=ids[ix])
        foot=' '.join(map(flat,table.xpath('.//table-wrap-foot//fn')))
        check=raw[k]
        assert set(check)=={'id','note','rows','pairs'}
        assert foot==notes[ix]==check['note'] and ids[ix]==check['id']
        xml_rows=table.xpath('.//tbody/tr')
        assert len(xml_rows)==[8,6,24][ix]==len(check['rows'])
        pairs=defaultdict(list)
        labels=[]
        mismatch=[]
        sensitivity=[]
        for j,(tr,actual) in enumerate(zip(xml_rows,check['rows'],strict=True),1):
            c=list(map(flat,tr.xpath('td')))
            assert len(c)==[3,3,5][ix]
            if k=='w19':
                a,b=map(str.strip,c[0].split('→'))
                assert c[1]=='2'
            else:
                a,*mid,b=c[0].split()
                assert ' '.join(mid)==('does not Granger cause' if k=='w17' else 'is not the Granger reason for')
            assert a!=b
            pairs[frozenset((a,b))].append(j)
            v=c[2].rstrip('*')
            assert re.fullmatch('0[.][0-9]{3}',v)
            stars=len(c[2])-len(v)
            units=int(v[-3:])*10
            rates=[thresholds(units+d)for d in (0,5,-5)]
            cert=None
            if k!='w17':
                level=([101,5,10] if k=='w19' else [101,10,5,1])[stars]
                cert=''.join(str(int(level<=a))for a in (1,5,10))
            val=fc=None
            if k=='u03':
                assert c[3:]==['2','13']
                val=float(fdist.sf(float(c[1]),*map(int,c[3:])))
                assert math.isclose(val,actual[4],abs_tol=3e-15,rel_tol=0)
                fc=thresholds(val*10000)
                lo,hi=tails(c[1])
                u,w=range_last(v)
                if lo>w or hi<u:mismatch.append(j)
                changes=[]
                for alpha in (.01,.05,.10):
                    if (hi<alpha<=u or w<alpha<=lo):changes.append(round(100*alpha))
                sensitivity.append([j,c[1],v,[u,w],[lo,hi],changes])
            else:assert actual[4] is None
            codes=[*rates,cert,fc]
            assert actual[:4]==[a,b,v,stars] and actual[5:]==codes and len(actual)==10,(k,j)
            labels.append((a,b,codes))
        entities={a for a,b,r in labels}
        expected=[{frozenset(('IE',z)) for z in ('lnTO','lnGDP','Glob','HC')},
                  set(map(frozenset,combinations(entities,2))),
                  set(map(frozenset,product(['lnPU','lnRU','lnEU','lnSU'],['lnEP','lnES','lnER'])))]
        assert expected[ix]==set(pairs)
        bits=[]
        for m,n in pairs.values():
            a,b,r=labels[m-1]
            x,y,s=labels[n-1]
            assert (a,b)==(y,x)
            merged=[]
            for u,v in zip(r,s,strict=True):
                if u is None or v is None:assert u is v is None
                merged.append(None if u is None else ''.join(str(int(i)+2*int(j))for i,j in zip(u,v,strict=True)))
            bits.append([m,n,*merged])
        assert bits==check['pairs']
        # Pair membership and edge counts computed by a second route from the directed row set.
        count={}
        for t,method in enumerate(['printed','upper','lower','stars','F']):
            if labels[0][2][t] is None:continue
            counts=[]
            for digit in range(3):
                edges={(a,b) for a,b,r in labels if r[t][digit]=='1'}
                rev={(b,a)for a,b in edges}
                mask=[int(m[t+2][digit])for m in bits]
                assert len(edges)==sum(m.bit_count()for m in mask)
                assert len(edges&rev)==2*mask.count(3)
                counts.append([len(edges),len(edges&rev)//2])
            count[method]=counts
        report[k]=dict(counts=count,F_p_rounding_conflicts=mismatch,rounding=sensitivity,
                       robust_changes={str(r[0]):r[-1] for r in sensitivity if r[-1]})
        print(k,count,'nonoverlap',mismatch,'robust flips',report[k]['robust_changes'])
    return report
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['1'],['1','save'])
    out=verify(sys.argv[1])
    payload={'script':sha(Path(__file__)),'input':sha(D/'三表方向程序1/output/cues.json'),'audit':out}
    result=D/'三表方向复核.json'
    if sys.argv[2:]:
        with result.open('x',encoding='utf8')as f:json.dump(payload,f,indent=1,ensure_ascii=False,allow_nan=False)
    if result.exists():assert load(result)==payload
    print('PASS 38 rows, 19 reverse pairs, 5 methods incl. unavailable, 3 thresholds')
