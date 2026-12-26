"""Locate the definitions, the rounded GDP row and the HTML claims."""
import json, argparse, re, hashlib
from pathlib import Path
from urllib.parse import urlsplit
from bs4 import BeautifulSoup
import pymupdf as pdf
from text_method import read,HERE,verify
from links import sha
def norm(s):return ' '.join(s.split())
def main():
    verify('口径封存.json')
    p=HERE/'口径'
    req=[json.loads(x) for x in (p/'requests.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(req)==len(set(d['url'] for d in req))==18
    assert all(urlsplit(t['url']).hostname in ['www.bea.gov','apps.bea.gov'] for t in req)
    assert [r['seq'] for r in req]==list(range(1,19))
    ok={r['file']:r for r in req if r['status']==200}
    assert len(ok)==16 and [r['seq'] for r in req if r['status']==404]==[5,7]
    man=read(p/'manifest.json');assert len(man)==len(ok)
    assert {e['file'] for e in man}==set(ok)
    counts={};issues=[];joined=[];total=0
    for e in man:
        f=p/e['file'];u=ok[f.name];total+=f.stat().st_size
        assert u['url']==e['url'] and u['sha256']==e['sha256']==sha(f)
        assert u['bytes_received']==f.stat().st_size<12*2**20
        if f.suffix=='.pdf':
            with pdf.open(f) as doc:pages={n+1:norm(q.get_text()) for n,q in enumerate(doc)}
        else:
            s=BeautifulSoup(f.read_bytes(),'html.parser') if e['hits'] else None
        counts[f.name]=len(e['hits'])
        for j,h in enumerate(e['hits']):
            if f.suffix=='.pdf':
                t=pages[h['pdf_page']]
            else:
                a=s
                for tag,n in re.findall(r'/([a-z0-9]+)\[(\d+)\]',h['node']):
                    nodes=a.find_all(tag,recursive=False)
                    if len(nodes)<int(n):a=None;break
                    a=nodes[int(n)-1]
                t=norm(a.get_text(' ',strip=True)) if a else ''
            if norm(h['quote']) not in t:
                if f.suffix=='.html' and a and norm(h['quote']) in norm(a.get_text()):
                    joined.append([f.name,j])
                else:issues.append([f.name,j,h['quote'][:90]])
    assert total<45*2**20
    with pdf.open(p/'004_chapter-04.pdf.pdf') as doc:
        assert 'any differences are small and due to rounding.' in norm(doc[23].get_text())
        assert 'based on chain-type quantity indexes rather than on the chained-dollar estimates' in norm(doc[18].get_text())
    faq=norm(BeautifulSoup((p/'010_122.html').read_bytes(),'html.parser').find('article').get_text(' ',strip=True))
    assert 'It is computed by compounding the quarterly rate for four quarters.' in faq
    assert 'nearest tenth of a percent' in faq
    with pdf.open(HERE/'补件/2024Q4_3.pdf') as doc:
        row=next(u for u in doc[8].get_text(sort=True).splitlines() if 'Gross domestic product (GDP)' in u)
        assert row.split()[-6:]==['23,400.3','23,542.3','633.9','176.4','142.1','1']
        row1=next(u for u in doc[6].get_text(sort=True).splitlines() if 'Gross domestic product (GDP)' in u)
        assert row1.split()[-2:]==['2.4','1']
    print(total,sum(counts.values()),len(issues),issues[:2])
    return dict(bytes=total,quotes=counts,issues=issues,inline=joined,row=norm(row),row1=norm(row1))
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
