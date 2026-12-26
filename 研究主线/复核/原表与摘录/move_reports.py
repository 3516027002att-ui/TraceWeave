"""Counterfactual reports. No submitted text is opened. Do not alter the original XML."""
import hashlib, itertools, math, re, sys, tempfile
from collections import Counter
from decimal import Decimal
from fractions import Fraction as Q
from pathlib import Path
from pack import article, origin, document, packet, words, et
from dispatch import R, read, write, verify, sha

# One occurrence of each of these synthetic sentences per full version.
# Each lives in the abstract OR the closing paragraph. Never both, never in the excerpt.
CLUES = {
'a13': {
'q03': 'In the baseline regressions of green innovation, the overall ESG score had a coefficient of 0.056.',
'q08': 'The coefficient on the interaction of ESG performance with annual management compensation was 4.211.',
'q10': 'The SYS-GMM estimate for the ESG coefficient in the green innovation regression was 0.014.',
'q12': 'In the baseline regressions of green innovation, the social dimension had a coefficient of 0.019.'},
'b02': {
'q06': 'The text reports a Pearson correlation of 0.426 between Big-4 and Firm size.',
'q08': 'The sample mean of the Fog Index was 16.167.',
'q13': 'The sample mean of the Flesch Kincaid Grade level was 11.692.'},
'c03': {
'q05': 'The reported rural gender pay gap in non-farm employment in Malawi was 44 percent.',
'q07': 'The reported rural gender pay gap in non-farm employment in Tanzania was 12 percent.',
'q10': 'In rural Nigeria, differences in characteristics explained 70 percent of the non-farm gender pay gap.',
'q12': 'The reported rural gender pay gap in non-farm employment in Nigeria was 77 percent.'},
'd00': {
'q01': 'The study reports that 36.2% of participants were male.',
'q02': 'The study involved 284 participants.',
'q06': 'Participants had a mean age of 21.2 years.',
'q09': 'The standard deviation of the ages of the participants was 1.7 years.'},
'b03': {
'q01': 'The PSM estimate of the ATT of WP in VSLAs on CSA adoption was 68%.',
'q08': 'The total effect of WP in VSLAs on CSA adoption in the matched sample was about 47%.',
'q11': 'In the matched sample, the estimated effect of AgI on CSA adoption in the model including WP was about 36%.',
'q12': 'The total effect of WP in VSLAs on CSA adoption in the pooled sample was about 61%.'},
'c06': {
'q03': 'Among workers aged 60 and over, the reported gender gap in advertised hourly pay had a magnitude of $0.13.',
'q04': 'Women completed 2,539,229 tasks during the study period.',
'q08': 'Across genders the mean estimated actual pay was $5.70 per hour.',
'q13': 'Among workers aged 18–29, the reported gender gap in advertised hourly pay had a magnitude of $0.31.'},
'd05': {
'q07': 'In the experimental class, the mean total motivation score on the pre-test was 2.77.',
'q08': 'In the experimental class, the mean English proficiency score on the post-test was 68.06.',
'q09': 'In the experimental class, the mean total motivation score on the post-test was 3.58.',
'q13': 'The reliability coefficient (Cronbach’s alpha) for autonomous learning motivation was 0.910.',
'q14': 'In the experimental class, the mean English proficiency score on the pre-test was 61.20.'},
'b05': {
'q03': 'The mean ICC in the combined Australia and New Zealand sample was 0.274.',
'q05': 'In the IV2SLS model of ICC, the coefficient on the interaction between IRQ and CGQ was 0.173.',
'q11': 'The Hausman test for model selection yielded a chi-square statistic of 67.61.',
'q12': 'In the IV2SLS model of ICC, the coefficient on IRQ was -0.196.'}
}
# Omit previous explicit statements before moving them. Preserve the unrelated 3.58.
ABSTRACT = {
'c03':[
('The gender pay gap in rural areas ranges from (a statistically insignificant) 12 percent in Tanzania to 77 percent in Nigeria.',
 'The gender pay gap in rural areas varies across the three countries.'),
('(81 percent in Malawi, 83 percent in Tanzania and 70 percent in Nigeria)', '(including 81 percent in Malawi and 83 percent in Tanzania)')],
'd00': [('284 university students participated in this study, averaging 21.2 years old, of whome 36.2% were male and 63.4% female.',
 'University students participated in this study.')],
'b03': [(', with a total effect size of 47%. Notably, 66% of this effect is mediated through AgI,',
 '. Part of this effect is mediated through AgI,')],
'd05': [('; from the perspective of total motivation, the mean value of the post-test was 3.58, with a SD of 0.69, a t-value of 4.477, a P-value of 0.000**and a Cohen’s d of 1.070.', '.'),
('The mean value of the post-test in the experimental class was 68.06, with a SD of 8.00, a t-value of 3.336, and a P-value of 0.001**and a Cohen’s d of 0.797. ', '')]
}
# Replace selected entries by a coarse band known to contain the printed estimate.
# Bands are editorial bounds on the point value, NOT confidence intervals.
BANDS = {
'b03': [('T2',4,2,'0.612***','0.60 to 0.64'),('T2',4,8,'0.473***','0.45 to 0.49'),
        ('T2',5,12,'0.361***','0.34 to 0.38')],
'c06': [('T4',5,6,'$4.95 CI: $4.94 - $4.96','4.80 to 5.00'),
        ('T4',5,7,'$4.63 CI: $4.62 - $4.64','4.50 to 4.70'),
        ('T4',5,8,'-$0.31 CI: -$0.26. -$0.37','-0.39 to -0.25'),
        ('T4',9,6,'$4.30 CI: $4.28 - $4.31','4.20 to 4.40'),
        ('T4',9,7,'$4.43 CI: $4.41 - $4.44','4.40 to 4.60'),
        ('T4',9,8,'-$0.13 CI: $0.02, -$0.23','-0.20 to -0.08')],
'd05': [('T5',2,8,'0.910','0.900 to 0.920'), ('T8',10,4,'2.77','2.70 to 2.80')],
'b05': [('T4',3,5,'-0.196*** (0.055)','-0.200 to -0.190'), ('T4',5,5,'0.173** (0.074)','0.170 to 0.180')]
}
VISIBLE = {'b03':('q06','P44','16%'),'c06':('q14','P25','$5.70'),'d05':('q11','P49','0.691')}

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def replace_content(node,text):
    for x in list(node):
        node.remove(x)
    node.text=text

def append_text(node,messages):
    if not messages: return
    extra=' '+' '.join(messages)
    if len(node):node[-1].tail=(node[-1].tail or '')+extra
    else:node.text=(node.text or '')+extra

def changed(code,d,tree):
    a=tree.find('front/article-meta/abstract')
    paras=list(a.iter('p'))
    for old,new in ABSTRACT.get(code,[]):
        p,=[p for p in paras if old in words(p)]
        raw=words(p)
        assert raw.count(old)==1
        replace_content(p,raw.replace(old,new))
    body=tree.find('body')
    end=[k for k in d['full'] if k.startswith('P') and k not in d['short']][-1]
    last,=[x for x in body.iter('p') if words(x)==d['full'][end]]
    changes=set()
    for k,r,c,val,band in BANDS.get(code,[]):
        tbl,=[t for t in body.iter('table-wrap') if t.get('id')==d['tables'][k]['id']]
        row=d['tables'][k]['rows'][r-1]
        ix,=[j for j,col in enumerate(row) if col[0]==c and col[-1]==val]
        entry=[x for x in list(tbl.iter('tr'))[r-1] if x.tag in ('th','td')][ix]
        assert words(entry)==val
        lo,hi=map(Decimal,band.split(' to '))
        point=Decimal(re.match(r'-?\$?\d+\.\d+',val)[0].replace('$',''))
        assert lo<point<hi
        replace_content(entry,'[point estimate between '+band.replace(' to ',' and ')+']')
        changes.add(k+'R'+str(r))
    return paras[-1],last,end,changes

NUM=re.compile(r'(?<!\d)[−-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?!\d)')
def num(s):
    return Decimal(s.replace('−','-').replace('$','').replace(',','').replace('%',''))

def possible(q,blocks):
    """Conservative numeric lookup only, cannot prove semantic equivalence."""
    x=abs(num(q['focus']))
    e=Decimal('0.5')*Decimal(10)**x.as_tuple().exponent
    percent='%' in q['focus'] or q['code']=='c03'
    out=[]
    for loc,line in blocks.items():
        if loc==q['p']:break
        fields=[(None,line)]
        if re.fullmatch(r'T\d+R\d+',loc):
            fields=[s.split('=',1) for s in line.split(' | ')]
        for col,fragment in fields:
            for m in NUM.finditer(fragment):
                y=abs(num(m[0]))
                if abs(x-y)<=e or (percent and abs(x-100*y)<=e):
                    out.append([loc,col,m[0],fragment[max(0,m.start()-22):m.end()+25]])
    return out

def make(code,qs,root):
    d=article(code)
    src=origin(code)
    digest0=sha(src)
    short=packet(d,'short')
    assert short==(R/'材料'/code/'short.txt').read_bytes()
    assert packet(d,'full')==(R/'材料'/code/'full.txt').read_bytes()
    labels=list(CLUES[code])
    assert set(labels)=={q for q in qs if qs[q]['ref']['short']=='U'}
    n=len(labels)
    true=''.join(qs[k]['ref']['full'] for k in labels)
    fixed=true.count('Y')
    logs=[];wordbags=set();lengths=set();options=[];excluded=None
    rows={}; locations={}
    for choices in itertools.product('NY',repeat=n):
        tree=et.parse(str(src),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
        a,b,end,changes=changed(code,d,tree)
        letters=dict(zip(labels,choices))
        for flag,place in [('Y',a),('N',b)]:
            append_text(place,[s for k,s in CLUES[code].items() if letters[k]==flag])
        variant=root/(code+'.xml')
        tree.write(str(variant),encoding='utf-8')
        now=document(variant,main=True)
        assert list(now['full'])==list(d['full']) and packet(now,'short')==short and d['refs']==now['refs']
        f=now['full'];ks=list(f)
        diffs={p for p in ks if d['full'][p]!=f[p]}
        assert changes<=diffs<=changes|{'A1',end}
        if code in VISIBLE:
            key,pos,w=VISIBLE[code]
            assert qs[key]['ref']=={'full':'Y','short':'Y'}
            assert ks.index(pos)<ks.index(qs[key]['p']) and w in now['short'][pos]
        bits=[]
        for key,s in CLUES[code].items():
            q=qs[key]
            assert q['focus'] in s and q['focus'] in f[q['p']]
            assert ks.index('A1')<ks.index(q['p'])<ks.index(end)
            hits=[loc for loc in ('A1',end) if s in f[loc]]
            assert len(hits)==1 and f[hits[0]].count(s)==1
            bits.append('Y' if ks.index(hits[0])<ks.index(q['p']) else 'N')
        assert list(choices)==bits
        if not logs:
            excluded={k:possible(qs[k],f) for k in labels}
            rows={p:f[p] for p in sorted(changes)}
            locations={k:possible(qs[k],d['full']) for k in labels}
            base_abstract=words(tree.find('front/article-meta/abstract'))
            assert all(s not in '\n'.join(d['full'].values()) for s in CLUES[code].values())
        blob=packet(now,'full')
        # Same string multiset by line after factoring out the added sentences.
        residue=[f[p] for p in ('A1',end)]
        for sentence in CLUES[code].values():
            residue=[v.replace(' '+sentence,'') for v in residue]
        assert residue==[base_abstract,d['full'][end]]
        assert rows=={p:f[p] for p in sorted(changes)}
        wordbags.add(digest('\n'.join(sorted(blob.decode().split())).encode()))
        lengths.add(len(blob))
        logs.append(dict(earlier=''.join(bits),digest=digest(blob)))
        if bits.count('Y')==fixed:options.append(''.join(bits))
    assert len(wordbags)==len(lengths)==1 and len(set(t['digest'] for t in logs))==len(logs)==2**n
    assert len(options)==math.comb(n,fixed) and true in options and sha(src)==digest0
    for j in range(n):
        assert sum(x['earlier'][j]=='Y' for x in logs)==2**(n-1)
    return dict(doi=d['doi'],ordered_keys=labels,original_earlier=true,short_sha256=digest(short),
                xml_sha256=digest0,variants=logs,total_bytes=lengths.pop(),word_bag=wordbags.pop(),
                tail=end,controlled_abstract=base_abstract,changed_rows=rows,sentences=CLUES[code],
                prefix_hits_published=locations,prefix_hits_without_added_precedents=excluded,
                given_count=options,count_only_best=max(fixed,n-fixed),
                same_count_expected_hits=str(Q(fixed**2+(n-fixed)**2,n)))

def check():
    verify('阅读前.json')
    verify('原件后.json')
    keys=read('核验键.json')
    with tempfile.TemporaryDirectory(prefix='o1_moves_') as w:
        out={c:make(c,{q['id']:q for q in values if q['kind']=='H'},Path(w)) for c,values in keys.items()}
    counts=dict(changing=sum(len(x['ordered_keys']) for x in out.values()),stable=len(VISIBLE),
                rendered=sum(len(x['variants']) for x in out.values()),
                possible_vectors=math.prod(len(x['variants']) for x in out.values()),
                same_count_vectors=math.prod(len(x['given_count']) for x in out.values()),
                hits_known_counts=sum(x['count_only_best'] for x in out.values()),
                hits_if_forced_counts=str(sum(Q(x['same_count_expected_hits']) for x in out.values())))
    assert counts['changing']==32 and counts['stable']==3
    return dict(counts=counts,stable=VISIBLE,details=out)

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    ans=check()
    ans['stable']={c:list(x) for c,x in VISIBLE.items()}
    if sys.argv[1]=='--make':write('首报换位.json',ans)
    assert read('首报换位.json')==ans
    print(ans['counts'])
