"""Use the same-release printed tables to test a named inclusion and a rank."""
import sys,json,re,argparse,hashlib
from pathlib import Path
from decimal import Decimal
import pymupdf as pm
from check_early import read,xmlbook,sha,HERE,READ,DC,STATES
P=HERE/'田纳西'
def load_pdf():
    item=next(i for i in read(READ/'index.json') if i['quarter']=='2021Q4')
    fps=[P/url.split('/')[-1] for url in item['pdf']]
    assert [sha(f) for f in fps]==['ca0ae68e6d2670d07b34e6acef341aa1d631d49f9e7da2b69addaa3f4cdc4349',
                                    '6a6a9179eff270cafa514d3e6ccc04786e8239205826d2cb4fbba65c107ed3a3']
    with pm.open(fps[0]) as doc:
        assert len(doc)==12
        s=' '.join(doc[1].get_text(sort=True).split())
        line=item['body'][5]
        assert line in s and 'eight states including Tennessee and Oregon' in line
        result=[]
        for j,k in [(5,9),(6,12),(7,10)]:
            page=doc[j]
            t=' '.join(page.get_text(sort=True).split())
            assert ('Table 1.' if j==5 else 'Table 2.') in t
            assert '2021:Q4' in t
            w=page.get_text('words',sort=True)
            rows={}
            for n in STATES+[DC]:
                # Use the leftmost phrase at this vertical coordinate,
                # including multi-word states. Match exactly against the 51 names.
                for a in w:
                    if a[0]>100 or a[4]!=n.split()[0]:continue
                    ln=[s[4] for s in sorted(w) if abs(a[1]-s[1])<2.0]
                    if ' '.join(ln[:-k])!=n:continue
                    assert n not in rows,(j,n)
                    rows[n]=ln[-k:]
            assert len(rows)==51,(j,set(STATES+[DC])-rows.keys())
            result.append(rows)
    return result

def compare(folder):
    first,left,right=load_pdf()
    f=xmlbook(folder/'2021Q4.xlsx','2021Q4')
    assert f['size']==21
    lead=[];witness={}
    for n,v in {**f['states'],DC:f['district']}.items():
        assert float(first[n][-2])==float(left[n][0])==v['percent'],n
        if n!=DC:assert int(first[n][-1])==v['rank']
        pts=[int(Decimal(x)*100) for x in left[n][1:]+right[n]]
        assert pts==v['points']
        if n==DC:continue
        rival=max(pts[:11]+pts[12:])
        margin=pts[11]-rival
        if margin>0:lead.append(n)
        if margin>0 or n=='Tennessee':
            witness[n]=dict(percent=v['percent'],rank=v['rank'],row=v['rows'],RE=pts[11]/100,other=rival/100,
                            nearest=f['head'][pts.index(rival)],margin=margin/100)
    assert len(lead)==8 and 'Tennessee' not in lead and 'Oregon' in lead
    assert min(witness[n]['margin'] for n in lead)>.01
    assert all(witness[n]['percent']>0 for n in lead)
    assert [witness[n]['rank'] for n in ('Tennessee','Oregon')]==[2,3]
    assert witness['Tennessee']['margin']==-.48 and witness['Tennessee']['nearest'].lower().startswith('acco')
    return dict(lead=lead,details=witness,pp_cells=51*21,required_if_also_Tennessee=len(lead)+1)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=HERE/'早年取表')
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=compare(a.folder);print(out['lead'],out['details']['Tennessee'])
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
