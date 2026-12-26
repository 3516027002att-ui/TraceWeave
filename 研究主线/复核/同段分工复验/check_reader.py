"""Check completeness, provenance and quote spans only. No correct document links are loaded."""
import re,os,json,sys
from collections import Counter,defaultdict
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'隐去图表编号'))
from structure import sha,read,verify
def positions(full,part):
    if not isinstance(part,str)or not part:return []
    return [m.start()for m in re.finditer('(?='+re.escape(part)+')',full)]
def check():
    verify(H/'阅读登记.json')
    expected=read(H/'阅读安排.json')['codes']
    data=read(H/'readers.json')
    assert expected==list(data)
    receipts={};audit={};root=H/'逐处阅读'
    for k,d in data.items():
        for n in ('读前','交回'):
            for path,hh in read(root/(k+'-'+n+'.json'))['files'].items():
                assert sha(H/path)==hh
        rec=read(root/k/'run.json')
        assert rec['provider']=='opencode-free'and rec['endpoint']=='https://opencode.ai/inference/go/v1'and rec['model']=='deepseek-v4.1-flash'and rec['spec_sha256']==sha(H/'逐处阅读.txt')
        counts=Counter();f=root/k/'result.json'
        status='ok';r=[]
        if rec.get('exit')!=0:status='session_failure'
        if f.is_file():
            try:
                candidate=read(f)
                if type(candidate)==list:r=candidate
                else:status='not_list'
            except Exception:status='invalid_json'
        else:status='missing_file'
        loc={(p,i):m.start() for p,s in enumerate(d['p'])for i,m in enumerate(re.finditer(re.escape('[REF]'),s))}
        buckets=defaultdict(list);sequence=[]
        for j,item in enumerate(r):
            if type(item)!=dict or type(item.get('i'))!=int or type(item.get('p'))!=int:
                counts['bad_object']+=1;continue
            key=item['p'],item['i']
            if key not in loc:counts['unexpected']+=1;continue
            sequence.append(key);buckets[key].append((j,item))
        if sequence!=list(loc):counts['order_or_keys']+=1
        rows=[]
        for (p,i),s in loc.items():
            row=dict(p=p,i=i,at=s,choice=None,strict=False,unique=False,caption_unique=False)
            items=buckets[(p,i)]
            if len(items)!=1:counts['duplicate'if items else'missing']+=1
            else:
                j,x=items[0];row['index']=j
                a=x.get('f')
                if type(a)==int and 0<=a<len(d['f']):
                    counts['submitted']+=1;row['choice']=a
                    q=x.get('quote');c=x.get('caption')
                    spans=positions(d['p'][p],q);caps=positions(d['f'][a],c)
                    contained=[t for t in spans if t<=s and s+5<=t+len(q)]
                    valid=bool(contained and caps and len(q)<=180 and len(c)<=180)
                    indicated={z for (pn,z),pos in loc.items() if pn==p and any(t<=pos and pos+5<=t+len(q)for t in spans)}
                    row.update(strict=valid,unique=valid and len(indicated)==1,caption_unique=valid and len(caps)==1,marks=sorted(indicated),quotes=contained,captions=caps)
                    counts['strict']+=int(valid);counts['unique']+=int(row['unique'])
                    counts['both_unique']+=int(row['unique']and len(caps)==1)
                    counts['no_use']+=int(not bool(x.get('use')))
                else:counts['bad_column']+=1
            rows.append(row)
        receipts[k]=dict(exit=rec['exit'],duration=rec['seconds'],status=status,expected=len(loc),entries=len(r),**counts)
        audit[k]=rows
    sums={q:sum(r.get(q,0)for r in receipts.values())for q in ('expected','entries','duration','submitted','strict','unique','both_unique','no_use','order_or_keys','bad_object','bad_column','missing','duplicate','unexpected')}
    print(sums,[(k,r['status'])for k,r in receipts.items() if r['status']!='ok'])
    for name,z in [('盲读收件',dict(totals=sums,docs=receipts)),('盲读位置',audit)]:
        path=H/(name+'.json')
        if path.exists():assert read(path)==z
        else:
            with path.open('x',encoding='utf8')as file:json.dump(z,file,ensure_ascii=False,indent=1)
if __name__=='__main__':
    assert __debug__
    check()
