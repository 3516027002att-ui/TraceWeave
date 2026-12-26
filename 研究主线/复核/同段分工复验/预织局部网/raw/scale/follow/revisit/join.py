"""Exact crosswalk only. Repeated mentions are grouped after XML checks; do not label new research using attention."""
from pathlib import Path
import hashlib,json,sys,collections,xml.etree.ElementTree as ET
Q=Path(__file__).resolve().parent
D=Q.parents[5]
def sha(p):
    with p.open('rb')as u:return hashlib.file_digest(u,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,d):
    with p.open('x',encoding='utf8',newline='\n')as u:json.dump(d,u,ensure_ascii=False,allow_nan=False,indent=1)
def short(x):
    sel={s+'_'+n:v[n]['hit'] for s,v in x['stages'].items() for n in ('body12','bodyend')}
    return dict(strong=x['strong'],text=x['text'][x['strong']]['hit'],literal=x['literal']['hit'],
                top_all=all(v['top_hit'] for v in x['steps']),rank=[v['rank']for v in x['steps']],
                p=[v['p']for v in x['steps']],borders=[v['border']for v in x['stages'].values()],**sel)
def stats(rows):
    out={'mentions':len(rows),'codes':len({(v['k'],v['h'])for v in rows}),'papers':len(set(v['k']for v in rows))}
    for m in ['qwen','dec']:
        c=collections.Counter()
        for v in rows:c.update({k:int(t)for k,t in v['models'][m].items() if type(t)is bool})
        out[m]=dict(c)
    return out
def run(write):
    pri={n:sha(Q/n)for n in ['trace.json','repeats.json','join.py','trace.py','repeats.py']}
    assert pri['trace.json'].startswith('2c3d3740e14ca625') and pri['repeats.json'].startswith('cebb1c7e96525a38')
    sets=read(Q/'trace.json')['sets']
    index={}
    for split,data in sets.items():
        for k,d in data['docs'].items():
            for i,row in enumerate(d['rows']):
                key=(d['doi'].lower(),row['p'],row['code'],tuple(row['trim_span']))
                assert key not in index
                index[key]=(split,k,i,row,d['raw_source_sha'])
    seen=[];miss=[]
    for wave,data in read(Q/'repeats.json')['waves'].items():
        for k,d in data['docs'].items():
            if not any(s['local'] for s in d['items'].values()):continue
            fp=D/d['path']
            assert sha(fp)==d['source']
            body=ET.parse(fp).getroot().find('body');ps=list(body.iter('p'))
            for h,s in d['items'].items():
                if not s['local']:continue
                occ=[e for e in s['mentions']if e['local']]
                first=min(e['p']for e in occ)
                for e in occ:
                    p=e['p'];a,b=e['span'];raw=''.join(ps[p].itertext())
                    offset=e['shift'];u=raw.strip()
                    assert hashlib.sha256(u.encode()).hexdigest()==e['sha'] and raw[offset+a:offset+b]==u[a:b]==e['raw']
                    for c in e['cues']:
                        for l,r,t in [c['span'],*c['neg'],*c['qual']]:assert u[l:r]==t
                    v=dict(wave=wave,k=k,doi=d['doi'],p=p,trim_span=[a,b],itertext_span=[a+offset,b+offset],h=h,
                           y=e['y'],expected=s['expected'],stratum=s['stratum'],later=p>first)
                    key=d['doi'].lower(),p,h,(a,b)
                    if key not in index:
                        miss.append(v)
                        continue
                    split,source,i,item,digest=index[key]
                    assert item['raw']==u[a:b]and digest==d['source']
                    v.update(ref=[split,source,i],models={m:short(x)for m,x in item['models'].items()})
                    seen.append(v)
    assert len(seen)+len(miss)==186
    counts={'matched':stats(seen),'first':stats([v for v in seen if not v['later']]),'later':stats([v for v in seen if v['later']])}
    missing=dict(collections.Counter(v['wave']for v in miss))
    both={}
    for k,h in sorted(set((v['k'],v['h'])for v in seen)):
        rows=[v for v in seen if (v['k'],v['h'])==(k,h)]
        if len({v['p']for v in rows})<2:continue
        both[k+' H'+h]=stats(rows)
    z=dict(pins=pri,total_mentions=len(index),counts=counts,matched=seen,both=both,missing_counts=missing,missing=miss)
    file=Q/'join.json'
    if write:put(file,z)
    assert read(file)==z
    print(sha(file),missing,len(both),counts)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
