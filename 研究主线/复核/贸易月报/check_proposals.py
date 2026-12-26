"""Verify every proposed location before opening held-out tables. No numerical scoring."""
from pathlib import Path
from collections import Counter
import json,re,argparse,calendar,sys
from prepare import HERE,HELD,MONTHS,FREE,read,verify
def verify_free():
    verify('自由封存.json');verify('正文封存.json')
    out={}
    for i,k in enumerate(FREE):
        verify(f'提议{i}封存.json')
        p=HERE/f'提议{i}'
        doc=read(p/'article.json');assert doc==read(HERE/'正文'/(k+'.json'))
        data=read(p/'result.json')
        assert 0<len(data)<=12 and [z['n'] for z in data]==list(range(1,len(data)+1))
        pr={'n':len(data),'uses':[],'quotes':[],'bad':[],'multi':[]}
        for obj in data:
            n=obj['n']
            assert obj['quotes'] and all(isinstance(obj[t],str) for t in ('from','to','relation','qualifier'))
            for typ in ('quotes','uses'):
                for item in obj[typ]:
                    if typ=='uses':
                        other,j,s=item;assert other in range(1,len(data)+1) and other!=n
                    else:
                        j,s=item;other=None
                    assert isinstance(s,str) and len(s)>0
                    t=doc[j]['text'];assert j==doc[j]['id']
                    hits=[[h,h+len(s)] for h in range(len(t)) if t.startswith(s,h)]
                    rec=[n,other,j,s,hits];pr[typ].append(rec)
                    if not hits:pr['bad'].append(rec)
                    if len(hits)>1:pr['multi'].append(rec)
        out[k]=pr
        print(k,[pr['n']]+[len(pr[tag]) for tag in ('quotes','uses','multi','bad')])
    return out
def verify_text(data,months,quotes):
    out={};assert set(data)==set(months)
    for k in months:
        doc=read(HERE/'正文'/(k+'.json'));info=data[k]
        parts=Counter();monthly=calendar.month_name[int(k[5:])]
        prev=calendar.month_name[(int(k[5:])-2)%12+1]
        coverage=set()
        for n,_,j,s,hits in quotes.get(k,{}).get('quotes',[]):
            if len(hits)==1:coverage.update((j,h) for h in range(*hits[0]))
        audit=[]
        for no,rec in enumerate(info):
            label=rec['kind']+rec['col'];parts[label]+=1
            assert rec['kind'] in ('M','R') and rec['col'] in ('BCDEFGHIJ' if rec['kind']=='M' else 'FGIJ')
            issues=[]
            if rec['current']!=monthly:issues.append('month')
            if rec['reference']!=prev:issues.append('reference' if rec['reference'] else 'unspecified')
            assert rec['direction'] in (-1,1) and type(rec['lt']) is bool
            assert re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',rec['amount'])
            assert rec['quotes']
            addr=set();frac=[];per_use=[]
            for t in ['quotes','uses']:
                for j,a,b,s in rec[t]:
                    assert 0<=a<b<=len(doc[j]['text']) and doc[j]['text'][a:b]==s,(k,label,j,a,b)
                    if t=='quotes':addr.update((j,i) for i in range(a,b) if doc[j]['text'][i].isalnum())
            t=rec['quotes'][0][3]
            if '$'+rec['amount'] not in t:issues.append('amount')
            if rec['lt']!=bool(re.search(r'less than\s+\$'+re.escape(rec['amount'])+r'\b',t,re.I)):issues.append('lt')
            if not rec['uses'] and label in ('MC','MD'):issues.append('no_uses')
            if rec['uses'] and label not in ('MC','MD'):issues.append('unexpected_uses')
            if k in quotes:
                addr0={(j,i) for j,a,b,s in rec['quotes'][:1] for i in range(a,b) if doc[j]['text'][i].isalnum()}
                for z in [addr0,addr]:
                    frac.append([len(z&coverage),len(z)])
                for j,a,b,s in rec['uses']:
                    z={(j,i) for i in range(a,b) if doc[j]['text'][i].isalnum()}
                    per_use.append([len(z&coverage),len(z)])
            audit.append(dict(index=no,label=label,problems=issues,coverage=frac,uses=per_use))
        allkeys=['M'+k for k in 'BCDEFGHIJ']+['R'+k for k in 'FGIJ']
        missing=[t for t in allkeys if not parts[t]]
        dupl=[t for t in allkeys if parts[t]>1]
        out[k]=dict(n=len(info),records=audit,missing=missing,repeated=dupl)
        print(k,len(info),missing,dupl,Counter(u for z in audit for u in z['problems']))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--held',action='store_true');p.add_argument('--dev',action='store_true')
    g=p.add_mutually_exclusive_group();g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    free=verify_free();out={'free':free}
    if a.dev:out['text']=verify_text(read(HERE/'文字开发/devout.json'),MONTHS[1:3],free)
    if a.held:
        verify('提议封存.json')
        out['text']=verify_text(read(HERE/'文字输出.json'),HELD,free)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
if __name__=='__main__':
    assert __debug__
    main()
