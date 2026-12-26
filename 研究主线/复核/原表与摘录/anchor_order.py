"""检查两个位置互换的旁路和真值。全部改写仅供开发，不进入读者任务。"""
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from math import comb, prod
from pathlib import Path
import re, sys, tempfile
from move_reports import CLUES, NUM, num, changed, append_text, digest
from pack import article, document, packet, origin, et
from dispatch import read, write, verify, sha

# 每个下界严格小于原文点值，精度、字符、位置都不变。下界是复核者所作弱化。
SLOTS={
'a13':[
('Baseline ESG coefficient','0.050'),
('Coefficient on ESG times annual management compensation','4.000'),
('SYS-GMM coefficient on ESG','0.010'),
('Baseline social dimension coefficient','0.010')],
'b02':[
('Reported Pearson correlation of Big-4 with firm size','0.400'),
('Mean Fog Index','16.000'),
('Mean Flesch Kincaid Grade level','11.000')],
'c03':[
('Rural non-farm gender pay gap in Malawi','40'),
('Rural non-farm gender pay gap in Tanzania','10'),
('Share of the rural Nigerian non-farm gender pay gap explained by differences in characteristics','60'),
('Rural non-farm gender pay gap in Nigeria','70')],
'd00':[
('Reported male share among participants','30.0%'),
('Number of participants','200'),
('Mean age of participants in years','20.0'),
('Age standard deviation in years','1.0')],
'b03':[
('PSM estimate of the ATT of WP in VSLAs on CSA adoption','60%'),
('Matched sample total effect of WP on CSA adoption','40%'),
('Matched sample effect of AgI on CSA adoption accounting for WP','30%'),
('Pooled sample total effect of WP on CSA adoption','50%')],
'c06':[
('Magnitude of the advertised hourly gender pay gap at age 60 and over','$0.10'),
('Number of tasks completed by women','2,500,000'),
('Across-gender mean estimated actual hourly pay','$5.00'),
('Magnitude of the advertised hourly gender pay gap at ages 18–29','$0.25')],
'd05':[
('Experimental class mean total motivation at pre-test','2.70'),
('Experimental class mean English proficiency at post-test','68.00'),
('Experimental class mean total motivation at post-test','3.50'),
('Cronbach’s alpha for autonomous learning motivation','0.900'),
('Experimental class mean English proficiency at pre-test','61.00')],
'b05':[
('Mean ICC in the combined Australia and New Zealand sample','0.270'),
('IV2SLS coefficient on IRQ times CGQ in the ICC regression','0.170'),
('Hausman chi-square statistic for model selection','60.00'),
('IV2SLS coefficient on IRQ in the ICC regression','-0.200')]
}
# 收窄到四对同数异项。数字与两个名称在两版都出现。
FORK={
'a13':('q12','the social dimension coefficient in the baseline regression','the ListAge coefficient in the SYS-GMM regression','0.019','T3R7',4,'T7R14',2),
'b03':('q12','the WP coefficient in the pooled CSA regression without AgI','the R-square in the pooled CSA regression without AgI','0.612','T2R4',2,'T2R20',2),
'c06':('q13','the advertised hourly gender pay gap for workers aged 18–29','the advertised hourly gender pay gap for workers with no college degree','-$0.31','T4R5',8,'T4R26',8),
'd05':('q09','the experimental class post-test mean for total motivation','the experimental class post-test mean for intrinsic motivation','3.58','T9R10',4,'T9R8',4)
}

def identifiers(bits,offsets):
    groups=defaultdict(list)
    for sig in bits:
        groups[sum(v for v,b in zip(offsets,sig) if b=='Y')].append(sig)
    return dict(values=len(groups),confusions=[a for a in groups.values() if len(a)>1])

def bounds(code,keys,ordered):
    assert list(CLUES[code])==ordered and len(SLOTS[code])==len(ordered)
    result={}
    for key,(role,w) in zip(ordered,SLOTS[code]):
        q=keys[key]
        v=q['focus']
        assert num(w)<num(v) and re.sub(r'[0-9]','#',w)==re.sub(r'[0-9]','#',v)
        assert num(v)-num(w)>=2*Decimal(10)**num(v).as_tuple().exponent
        suffix=' percent' if code=='c03' else ''
        exact=role+' = '+v+suffix+'.'
        weak=role+' > '+w+suffix+'.'
        assert len(exact)==len(weak)
        result[key]=[exact,weak]
    return result

def cell(d,row,col):
    t,i=row.split('R')
    val,=[c[-1]for c in d['tables'][t]['rows'][int(i)-1] if c[0]==col]
    return val

def field_frame(text):
    pos=0;out=[]
    for row in text.splitlines(keepends=True):
        loc=row.partition('\t')[0]
        out.append((loc,pos))
        pos+=len(row.encode())
    return out

def fork_cases(code,d,keys,patch):
    if code not in FORK:return []
    key,name,other,val,at,col,bt,j=FORK[code]
    for place,c in [(at,col),(bt,j)]:
        assert NUM.match(cell(d,place,c))[0]==val
    q=keys[key]
    if code=='b03':
        assert round(num(val)*100)==num(q['focus']) and 'WP' in d['full'][at] and 'R-square' in d['full'][bt]
        assert '2-7=Pooled' in d['full']['T2R1'] and '2-3=CSA (1)' in d['full']['T2R2']
    else: assert abs(num(val))==num(q['focus'])
    if code=='a13':
        assert '1x2=S |'in d['full'][at] and 'ListAge' in d['full'][bt] and '2=SYS-GMM' in d['full']['T7R3']
    if code=='c06':
        assert '18–29' in d['full'][at] and 'No College degree' in d['full'][bt] and '8=Mean Gender Gap in Advertised Hourly Pay'in d['full']['T4R1']
    if code=='d05':
        assert 'Total' in d['full'][at] and 'Intrinsic' in d['full'][bt] and '4=Mean' in d['full']['T9R1']
    rows=[]
    for rev,word in product(range(2),repeat=2):
        first,second=([other,name] if rev else [name,other])
        msg='Consider '+first+' and '+second+' together. The '+['former','latter'][word]+' was '+val+'.'
        alt='Consider '+first+' and '+second+' together. The '+['latter','former'][word]+' was '+val+'.'
        f,t,meta=patch([msg],[alt])
        # 只读这两句而不用生成位，分别核出两个不同的指向。
        roles=[]
        for p,msg0 in [('A1',msg),(t,alt)]:
            assert f[p].endswith(msg0)
            body=f[p][-len(msg0):]
            l,r=re.fullmatch(r'Consider (.*?) together\. The (former|latter) was '+re.escape(val)+r'\.',body).groups()
            pair=l.split(' and ')
            assert sorted(pair)==sorted([name,other])
            roles.append(pair[int(r=='latter')])
        assert roles==([name,other] if rev==word else [other,name])
        assert list(f).index('A1')<list(f).index(q['p'])<list(f).index(t)
        rows.append(dict(order=rev,pointer=word,earlier='Y' if roles[0]==name else 'N',key=key,
                         claims=[msg,alt],rows=[at,bt],**meta))
    for axis in ('order','pointer'):
        for bit in (0,1):assert {x['earlier'] for x in rows if x[axis]==bit}=={'N','Y'}
    for k in ['frame','word_bag','bytes','abstract_bytes','body_start']:
        assert len({x[k]for x in rows})==1,(code,k)
    assert len({x['digest'] for x in rows})==4
    return rows

def verify_packet(code,d,m,keys,temp,tk=None):
    short=packet(d,'short')
    xml=origin(code)
    assert sha(xml)==m['xml_sha256'] and digest(short)==m['short_sha256']
    tks=[]
    normalized=[]
    def patch(top,bottom):
        tree=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
        a,b,end,rows=changed(code,d,tree)
        append_text(a,top);append_text(b,bottom)
        path=temp/(code+'.xml')
        tree.write(str(path),encoding='utf-8')
        v=document(path,main=True)
        assert packet(v,'short')==short and v['refs']==d['refs'] and list(v['full'])==list(d['full'])
        f=v['full']
        assert {p for p in f if f[p]!=d['full'][p]}==rows|{'A1',end}
        assert all(f[p]==m['changed_rows'][p] for p in rows)
        raw=packet(v,'full')
        frame=field_frame(raw.decode())
        meta=dict(digest=digest(raw),word_bag=digest('\n'.join(sorted(raw.decode().split())).encode()),
                  bytes=len(raw),abstract_bytes=len(f['A1'].encode()),body_start=frame[3][1],frame=digest(repr(frame).encode()))
        if tk is not None:
            s=raw.decode()
            enc=tk.encode(s,add_special_tokens=False)
            # The first run failed on d00 at T3R2. Keep the exact raw-byte
            # check for the article and record the two NFC changes separately.
            import unicodedata
            decoded=tk.decode(enc.ids,skip_special_tokens=False)
            assert decoded==unicodedata.normalize('NFC',s) and len(decoded)==len(s)
            changed_at=[i for i,(u,v) in enumerate(zip(s,decoded)) if u!=v]
            assert len(changed_at)==(2 if code=='d00' else 0)
            assert all((s[i],decoded[i])==('\u0387','\u00b7') and
                       s[s.rfind('\n',0,i)+1:i].startswith('T3R2\t') for i in changed_at)
            normalized.append(changed_at)
            starts=[s.index('\n'+p+'\t')+1 for p in list(f) if p in v['short']]
            from bisect import bisect_left
            offsets=[a for a,b in enc.offsets]
            ids=[bisect_left(offsets,j) for j in starts]
            assert all(offsets[i]==j for i,j in zip(ids,starts))
            tks.append((len(enc.ids),tuple(ids),digest(repr(sorted(enc.ids)).encode())))
        return f,end,meta
    slots=bounds(code,keys,m['ordered_keys'])
    records=[]
    for v in m['variants']:
        bits=v['earlier']
        pair=list(zip(slots.values(),bits))
        at=[s[int(b=='N')] for s,b in pair]
        late=[s[int(b=='Y')] for s,b in pair]
        f,end,meta=patch(at,late)
        assert f['A1']==m['controlled_abstract']+' '+' '.join(at)
        assert f[end]==d['full'][end]+' '+' '.join(late)
        earlier=''
        for qid,(precise,weak) in slots.items():
            candidates=[p for p in ('A1',end) if precise in f[p]]
            assert len(candidates)==1 and sum(weak in f[p]for p in ('A1',end))==1
            earlier+='Y' if candidates[0]=='A1' else 'N'
        assert earlier==bits
        records.append(dict(earlier=earlier,**meta))
    assert all(len({r[k] for r in records})==1 for k in ('frame','bytes','body_start','word_bag'))
    assert len({r['digest']for r in records})==len(records)
    if tk is not None:
        first=set(tks)
        assert len(first)==1
        tks.clear()
    forks=fork_cases(code,d,keys,patch)
    if tk is not None:
        other=set(tks)
        assert len(other)==int(bool(forks))
        assert len(set(map(tuple,normalized)))==1
        return dict(normalized_codepoint_positions=normalized[0],exact_decode=not normalized[0],
                    slots=list(first)[0][0],forks=next(iter(other))[0] if other else None,
                    excerpt_row_indices=list(next(iter(first))[1]),
                    fork_excerpt_indices=list(next(iter(other))[1]) if other else [])
    weights=[len(s.encode())+1 for s in m['sentences'].values()]
    return dict(sentences=slots,variants=records,matched=forks,byte_increments=weights,
                previous=identifiers([r['earlier']for r in records],weights),
                previous_known_counts=identifiers(m['given_count'],weights))

def history(d):
    counts=Counter({0:1})
    for r in d.values():
        at=r['original_earlier'];n=len(at);k=at.count('Y')
        local=Counter(sum(u!=v for u,v in zip(w,at))for w in r['given_count'])
        assert local=={i*2:comb(k,i)*comb(n-k,i) for i in range(min(n-k,k)+1)}
        a=Counter()
        for i,c in counts.items():
            for j,e in local.items():a[i+j]+=c*e
        counts=a
    return {str(k):counts[k] for k in sorted(counts)}

def calculate(tokenizer=False):
    verify('阅读前.json');verify('原件后.json')
    base=read('首报换位.json')
    answers=read('核验键.json')
    tk=None
    if tokenizer:
        from read_cost import TK,free
        assert free()>=3150
        from tokenizers import Tokenizer
        assert sha(TK)==read('回读次序.json')['tokenizer']
        tk=Tokenizer.from_file(str(TK))
    with tempfile.TemporaryDirectory(prefix='anchor_pair_') as tmp:
        detail={k:verify_packet(k,article(k),m,{q['id']:q for q in answers[k]},Path(tmp),tk)
                for k,m in base['details'].items()}
    if tokenizer:return dict(sha256=sha(TK),details=detail)
    hist=history(base['details'])
    assert sum(hist.values())==11520 and max(map(int,hist))==16
    assert prod(t['previous_known_counts']['values'] for t in detail.values())==11520
    assert all(not t['previous']['confusions'] for k,t in detail.items() if k!='d05')
    return dict(moves_sha=sha('首报换位.json'),count_preserving_hamming=hist,details=detail)

if __name__=='__main__':
    assert __debug__ and set(sys.argv[1:])<={'--make','--check','--tokens'}
    assert ('--make'in sys.argv)!=('--check'in sys.argv)
    tk='--tokens'in sys.argv
    out=calculate(tk)
    name='定长分词.json' if tk else '定长换位.json'
    if '--make'in sys.argv:write(name,out)
    assert read(name)==out
    print('checked',name,len(out['details']))
    if not tk:print(out['count_preserving_hamming'])
