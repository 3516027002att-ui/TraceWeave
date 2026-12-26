"""Offline, limited, anchor-based audit. Never reads the files of an unfinished round."""
from collections import Counter
from pathlib import Path
from dispatch import R,sha,read,write,verify
from pack import generate,article
import sys,re,json
PHASE=('free','located')
MODES=('full','short')
def normalize(word):
    word=re.sub(r'(?i)(?:%|\s+percent)$','',word.strip().lstrip('$£€¥')).replace('−','-')
    return re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',word)
def has(t):
    return isinstance(t,str) and bool(t.strip())
def answer(v):
    return v if isinstance(v,str) and v in ('Y','N','U') else 'bad_label'
def terms(q,which,quotes):
    loc=[];field=[]
    for i,options in enumerate(q['proof'][which]):
        if not any(k==p for k,s in quotes for p,target in options):loc.append(i)
        if not any(k==p and target in s for k,s in quotes for p,target in options):field.append(i)
    return loc,field
def is_focus(q,item):
    f=item.get('focus')
    return item.get('p')==q['p'] and has(f) and normalize(f)==normalize(q['focus'])
def audit_one(q,which,a,item,free):
    no=[];quotes=[];wrong_address=False
    valid_answer=answer(item.get('prior' if free else 'answer'))
    if free:
        f=item.get('focus');text=item.get('quote','')
        source=a[q['p']]
        if not has(f) or f not in source or len(f)>64:no.append('focus')
        if not has(text) or len(text)>220 or text not in source or not has(f) or f not in text:no.append('quote')
        else:quotes.append([q['p'],text])
        wrong_address=q['t']!='U' and item.get('t')!=q['t']
        if not all(has(item.get(k)) for k in ['work','delta']):no.append('description')
    elif not has(item.get('reason')):no.append('description')
    ev=item.get('evidence')
    if not isinstance(ev,list) or len(ev)>(6 if free else 8):no.append('evidence_format')
    if isinstance(ev,list):
        for n,pair in enumerate(ev):
            if not isinstance(pair,list) or len(pair)!=2 or not all(has(x) for x in pair):
                no.append('malformed_'+str(n));continue
            k,s=pair
            if k not in a or len(s)>(180 if free else 220) or s not in a[k]:
                no.append('citation_'+str(n));continue
            quotes.append([k,s])
    miss,fields=terms(q,which,quotes)
    return dict(choice=valid_answer,format=no,bad_address=wrong_address,miss_loc=miss,miss_field=fields)
def evaluate(q,which,a,items,phase,issue=None):
    free=phase=='free'
    matches=[];near=[]
    if not issue:
        for i,item in enumerate(items):
            if not isinstance(item,dict):continue
            if is_focus(q,item) if free else item.get('id')==q['id']:
                matches.append([i,audit_one(q,which,a,item,free)])
            elif free and item.get('p')==q['p'] and has(item.get('quote')) and q['focus'] in item['quote']:
                near.append(i)
    if not matches:choice=issue or 'omitted'
    elif len(matches)>1 and not free:choice='duplicate'
    elif len({r['choice'] for i,r in matches})>1:choice='conflict'
    else:choice=matches[0][1]['choice']
    stated=choice in ('Y','N','U')
    decided=choice in ('Y','N')
    good=stated and all(not r['format'] for i,r in matches)
    wrong_table=any(r['bad_address'] for i,r in matches)
    validloc=good and not wrong_table and all(not r['miss_loc'] for i,r in matches)
    fields=validloc and all(not r['miss_field'] for i,r in matches)
    orig=q['ref']['full'];ref=q['ref'][which]
    actual=decided and choice==orig
    visible=choice==ref
    oldnew='none'
    if decided and orig!='U' and not actual:
        if q['kind']=='R':oldnew='role'
        elif (q['kind']=='H')==(orig=='Y'):oldnew='over'
        else:oldnew='erase'
    tier='unknown' if orig=='U' else 'both' if q['ref']['short']!='U' else 'full_only'
    return dict(phase=phase,code=q['code'],which=which,id=q['id'],kind=q['kind'],tier=tier,orig=orig,expected=ref,
                choice=choice,matches=matches,near=near,reported=stated,decided=decided,wrong_table=wrong_table,
                valid=good,locations=validloc,fields=fields,original=actual,visible=visible,
                supported=visible and fields,recovered=actual and visible and fields,
                overclaim=decided and ref=='U',abstained=choice=='U' and ref!='U',error=oldnew)
def summarize(rows):
    out=dict(total=len(rows))
    for f in ('reported','decided','wrong_table','valid','locations','fields','original','visible','supported','recovered','overclaim','abstained'):
        out[f]=sum(r[f] for r in rows)
    out.update(unknown=sum(r['orig']=='U' for r in rows),can=sum(r['expected']!='U' for r in rows),
               choices=dict(Counter(r['choice']for r in rows)),errors=dict(Counter(r['error']for r in rows)))
    return out
def numbers(t,k):
    if re.fullmatch('T[0-9]+R[0-9]+',k):
        t=' '.join(v.partition('=')[2] for v in t.split(' | '))
    return [normalize(m[0]) for m in re.finditer(r'(?<![\d.])[−-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?!\d|\.\d)',t)]
def baseline(keys):
    out=[]
    for code,items in keys.items():
        a=article(code)
        for q in items:
            if q['kind']!='H':continue
            for m in MODES:
                prev=[]
                for loc,t in a[m].items():
                    if loc==q['p']:break
                    if normalize(q['focus']) in numbers(t,loc):prev.append(loc)
                cast='Y' if prev else 'N'
                out.append(dict(code=code,id=q['id'],p=q['p'],focus=q['focus'],mode=m,prior=prev,
                      orig=q['ref']['full'],expected=q['ref'][m],literal=cast,
                      cautious='U' if m=='short' and not prev else cast,unknown='U'))
    return out
def readitems(path,phase,keys):
    if not path:return [],'no_file',{}
    try:items=read(path)
    except Exception as e:return [],'parse_error',{'issue':type(e).__name__}
    if not isinstance(items,list):return [],'not_list',{}
    ids={q['id'] for q in keys}
    bad=[i for i,t in enumerate(items) if not isinstance(t,dict) or (phase=='located' and str(t.get('id','')) not in ids)]
    return items,None,dict(count=len(items),extras=bad,over_limit=phase=='free' and len(items)>48)
def loadfile(phase,code,mode,ledger):
    target=ledger[phase][code+'_'+mode]
    if not target.get('result'):return None
    p=R/target['result']
    assert p.resolve().is_relative_to(R/'提交') and sha(p)==target['digest']
    return p
def grade(keys):
    for w in ('阅读前','free收件','located收件','开答前'):verify(w+'.json')
    ledger={p:read(p+'批次.json') for p in PHASE}
    allrows=[];meta={}
    for code,qs in keys.items():
        doc=article(code)
        for phase in PHASE:
            for mode in MODES:
                file=loadfile(phase,code,mode,ledger)
                items,issue,diag=readitems(file,phase,qs)
                meta[phase+'_'+code+'_'+mode]=dict(issue=issue,**diag)
                for q in qs:
                    if phase=='free' and q['kind']!='H':continue
                    allrows.append(evaluate(q,mode,doc[mode],items,phase,issue))
    agg={};pairs=[]
    for phase in PHASE:
        for kind in ['H','D','R']:
            data=[r for r in allrows if r['phase']==phase and r['kind']==kind]
            if not data:continue
            for mode in MODES:
                for tier in ['total','unknown','both','full_only']:
                    part=[r for r in data if r['which']==mode and (tier=='total' or r['tier']==tier)]
                    if part:agg['_'.join((phase,kind,mode,tier))]=summarize(part)
            bykey={(r['code'],r['id'],r['which']):r for r in data}
            for r in data:
                if r['which']!='full':continue
                other=bykey[r['code'],r['id'],'short']
                pairs.append(dict(code=r['code'],id=r['id'],phase=phase,kind=kind,tier=r['tier'],orig=r['orig'],
                                  choices=[r['choice'],other['choice']],raw=[r['original'],other['original']],
                                  recovered=[r['recovered'],other['recovered']],error=[r['error'],other['error']]))
    return dict(meta=meta,agg=agg,rows=allrows,pairs=pairs)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--check'],['--open'])
    keys=generate(False)
    result=grade(keys)
    assert len(result['rows'])==280 and len(result['pairs'])==140
    if sys.argv[1]=='--open':write('原计分.json',result)
    assert result==read('原计分.json')
    for k,v in result['agg'].items():
        if k.endswith('total'):print(k,v)
