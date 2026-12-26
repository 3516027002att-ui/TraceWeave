"""Title-only eligibility from public archived search responses."""
import re
from pathlib import Path
from dispatch import read,sha,write,seal,verify, R
from fetch import TERMS,directory,skip
def compute():
    older=set(read('old.json'))
    seen=set(older)
    records={}
    for k in TERMS:
        path=R/'题录'/(k+'.json')
        receipt=read('题录/'+k+'_receipt.json')
        assert receipt['url']==directory(k) and receipt['sha256']==sha(path)
        group=read(path)['resultList']['result'][:16]
        for i,t in enumerate(group):
            code=k+str(i).zfill(2)
            doi=t.get('doi','').lower()
            pmc=t.get('pmcid','')
            flags=[c.get('type','') for c in t.get('commentCorrectionList',{}).get('commentCorrection',[])]
            reason=('invalid identity' if not re.fullmatch(r'10\.1371/journal\.pone\.\d+',doi) or not re.fullmatch(r'PMC\d+',pmc) else
                'previous DOI' if doi in older else 'duplicate' if doi in seen else
                'publication status' if any(re.search(r'concern|retraction|correction|erratum',row,re.I)for row in flags) else
                'review, correction or outside scope' if skip(t['title']) else
                'medical focus' if code in ['c07','d01','d09','d12','d13'] else None)
            seen.add(doi)
            records[code]=dict(title=t['title'],doi=doi,pmc=pmc,flags=flags,exclude=reason)
    assert len(records)==57
    return records
if __name__=='__main__':
    verify('取件前.json')
    verify('题录前.json')
    rows=compute()
    if Path('目录.json').exists():assert rows==read('目录.json')
    else:write('目录.json',rows)
    seal('原件前.json',[*Path('题录').glob('*.json'),'题录前.json','题录筛选.md','目录.json','frame.py','stream_public.py'])
    print('目录',len(rows),'请求',sum(not r['exclude'] for r in rows.values()))

