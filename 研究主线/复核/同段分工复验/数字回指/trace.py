"""Development extraction. Discover a narrow formula class, trace typed inputs, check later text.
Uses XML directly, no gold file, shortlist, model or manually selected paper as extraction input.
The assertion section tests known cases only after the scan. Code written after inspecting the cases.
"""
from pathlib import Path
import re,sys,json,hashlib
from decimal import Decimal as N
from collections import Counter
from itertools import product
from lxml import etree as ET
C=Path(__file__).resolve().parent
P=C.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def txt(e):return ' '.join(''.join(e.itertext()).split())
def norm(s):return s.translate(str.maketrans({'–':'-','−':'-'}))
def decimal(t):
    m=re.fullmatch(r'([+-]?\d+\.\d+)\**',norm(t))
    return N(m[1]) if m else None
def coord(s,m):
    return [m.start(),m.end(),s[m.start():m.end()]]
def mentions(s,pat):
    return [coord(s,m)for m in re.finditer(pat,s)]
def read_xml(key,files):
    p=P/files[key]['path']
    assert sha(p)==files[key]['sha']
    return ET.parse(str(p),ET.XMLParser(load_dtd=False,resolve_entities=False,no_network=True)).find('body')
def table(obj):
    return [[txt(c)for c in r.xpath('th|td')]for r in obj.xpath('.//tr')]
def propose(paras,pno,node,body):
    # No order assumption on the two summands or on the two definitions.
    s=txt(paras[pno]);symbol='[α-ω][0-9]+'
    terms=re.sub(r'\s','',txt(node)).split('+')
    record=dict(p=pno,source=node.get('id'),terms=terms,
                sum_span=mentions(s,re.escape(txt(node))),links=[],later=[])
    roles={}
    for z in terms:
        for role,pattern in [('base','represents the impact|captures the effect'),('difference','measures the differential effect')]:
            loc=mentions(s,r'coefficient '+re.escape(z)+r' (?:'+pattern+')')
            if loc:roles.setdefault(role,[]).append([z,loc])
    record['roles']=roles
    if len(roles)!=2 or any(len(a)!=1 for a in roles.values()):return record
    names=[roles[k][0][0] for k in ('base','difference')]
    # Link only the cited equation. No expression substitution across different instances.
    ids=paras[pno].xpath('.//xref[@ref-type="disp-formula"]/@rid')
    eqs=[e for e in body.iter('disp-formula')if e.get('id')in ids]
    if len(eqs)!=1:return record
    eq=txt(eqs[0]);record['eq']=eqs[0].get('id')
    fields={}
    for coef in names:
        m=re.search(re.escape(coef)+r'([a-zA-Z]+i(?:·[a-zA-Z]+i)?)\s*(?:[+,])',eq)
        if not m:return record
        fields[coef]='·'.join(x.removesuffix('i')for x in m[1].split('·'))
    if not fields[names[1]].startswith(fields[names[0]]+'·'):return record
    record['field']=fields
    # Only the immediate next report. Read the locally stated column before each actual xref.
    if pno+1>=len(paras):return record
    rep=paras[pno+1];text=txt(rep)
    record['report']=pno+1
    table_ids={o.get('id'):o for o in body.iter('table-wrap')}
    # Include the printed column and the clause up to the start of the next named column scope.
    sites=list(re.finditer(r'(?i)\bcolumns? \(\d+\)(?: and \(\d+\))? of Table \d+',text))
    refs=rep.xpath('.//xref[@ref-type="table"]')
    if len(sites)!=len(refs):return record
    for idx,(site,r)in enumerate(zip(sites,refs,strict=True)):
        if not site[0].casefold().startswith('column '):continue
        rid=r.get('rid')
        if rid not in table_ids or not site[0].endswith(txt(r)):continue
        rows=table(table_ids[rid]);column=re.search(r'\(\d+\)',site[0])[0]
        candidates=[(i,j)for i,row in enumerate(rows)for j,a in enumerate(row)if a==column and len([b for b in row if re.fullmatch(r'\([0-9]+\)',b)])>=2]
        if len(candidates)!=1:continue
        head,j=candidates[0]
        pairs=[]
        for coef in names:
            hits=[i for i,row in enumerate(rows)if i>head and len(row)>j and row[0]==fields[coef]and decimal(row[j])is not None]
            if len(hits)!=1:break
            i=hits[0]
            pairs.append([coef,fields[coef],i,j,rows[i][j],str(decimal(rows[i][j]))])
        if len(pairs)!=2:continue
        total=str(sum(N(v[-1])for v in pairs))
        stop=sites[idx+1].start()if idx+1<len(sites)else len(text)
        loc=[a for a in mentions(text,r'(?<![\d.])'+re.escape(total)+r'(?![0-9])')if site.end()<=a[0]<stop]
        if not loc:continue
        record['links'].append(dict(table=rid,header=[head,j],scope=coord(text,site),end=stop,
                                    values=pairs,total=total,total_span=loc))
    # Later text is kept out of the arithmetic. Locate symbol returns with new evidence.
    if len(record['links'])==1:
        link=record['links'][0]
        for i in range(pno+2,len(paras)):
            later=txt(paras[i])
            for q,(coef,field,_,_,_,a) in enumerate(link['values']):
                if not re.search(re.escape(coef)+r'(?!\d)',later):continue
                loc=mentions(later,re.escape(coef)+r'(?!\d)')
                vals=mentions(later,r'(?<![\d.])'+re.escape(str(abs(N(a))))+r'(?![0-9])')
                record['later'].append(dict(p=i,symbol=coef,symbol_span=loc,number_span=vals,source=
                    link['table']in paras[i].xpath('.//xref[@ref-type="table"]/@rid')))
    return record
def scan(files):
    totals=Counter();found=[]
    for key in files:
        body=read_xml(key,files)
        paras=body.findall('.//p')
        totals.update(docs=1,paragraphs=len(paras))
        for i,p in enumerate(paras):
            for node in p.iter('inline-formula'):
                totals.update(formulas=1)
                if re.fullmatch(r'[α-ω][0-9]+\+[α-ω][0-9]+',re.sub(r'\s','',txt(node))):
                    found.append(dict(doc=key,**propose(paras,i,node,body)))
    return dict(totals=dict(totals),items=found)
def source_checks(files,output):
    # Post-hoc controlled negatives and preservation of counterexamples; not an open-world grader.
    assert output['totals']==dict(docs=33,paragraphs=2421,formulas=435)
    cases=output['items']
    assert [(x['doc'],x['p'])for x in cases]==[('w01',37),('w01',47)]
    w=read_xml('w01',files)
    pp=w.findall('.//p')
    assert 'LowerCaste=0 for higher caste' in txt(pp[35]) and 'LowerCaste=1 for lower caste' in txt(pp[35])
    assert 'standard deviation' in txt(pp[35])
    later=txt(pp[50])
    names=sorted(x.get('id')for x in pp[50].iter('inline-formula'))
    assert [x.rsplit('.',1)[-1]for x in names]==['e090','e091']
    assert '1.265 puzzles lower' in later and '0.831 more puzzle' in later
    assert 'column (1)' in later
    vows={}
    for z,flag,term in zip(cases,[-1,1],['Practice','Confidence'],strict=True):
        assert len(z['links'])==1 and z['eq'].endswith('.e027')
        h=z['links'][0];a,b=h['values']
        assert a[1]==term and b[1]==term+'·LowerCaste' and h['table'].endswith('.t004')
        assert h['header']==[2,1]and a[3]==b[3]==1
        assert len(h['total_span'])==1 and [q['p']for q in z['later']]==[50]
        msg=z['later'][0]
        assert msg['symbol']==b[0] and msg['source']and len(msg['number_span'])==1
        difference=msg['symbol_span'][0];number=msg['number_span'][0]
        assert difference[1]<number[0] and N(number[2])*flag==N(b[-1])
        assert N(a[-1])+N(b[-1])==N(h['total'])
        vows[term]=[a[-1],b[-1],h['total']]
    # All assignments of base/difference roles to the two addends. Preserve sum, table, column, row set.
    swaps=[]
    for bits in product([0,1],repeat=2):
        vals=[list(map(N,v[:2]))[::(-1 if bit else 1)]for bit,v in zip(bits,vows.values())]
        bp,dp=vals[0];bc,dc=vals[1]
        assert bp+dp==N('3.333') and bc+dc==N('2.169')
        swaps.append(dict(bits=list(bits),delta=[str(dp),str(dc)],sign=[dp<0,dc>0],
                          later=[dp==N('-1.265'),dc==N('0.831')]))
    # A typed proof rejects exact sums from the right table that differ in field or row.
    papers={}
    for name,idx,nums in [('u02',29,[3]),('u04',52,[2,5]),('w01',28,[2,3])]:
        body=read_xml(name,files)
        doc=txt(body.findall('.//p')[idx]);tabs={int(o.get('id').split('.t')[-1]):table(o)for o in body.iter('table-wrap') if o.get('id').split('.t')[-1].isdigit()}
        if name=='u02':
            q=tabs[3]
            assert '6.05%'in doc and 'respectively' in doc
            assert q[5][0]=='4'and q[5][2]=='6.053'and q[6][0]=='5'and q[8][0]=='7'
            assert N(q[6][4])+N(q[8][4])==N('6.05')==N(q[5][2]).quantize(N('.01'))
            papers[name]=dict(reference=[3,5,2],mismatch=[[3,6,4],[3,8,4]])
        if name=='u04':
            q=tabs[5];t=tabs[2]
            assert 'approximately 0.22' in doc and 'particularly in S5'in doc
            assert q[3][0]=='WY-SR' and q[1][4]=='S5'and q[0][1]=='In 2020'
            assert all(x in t[2]for x in ('RCP4.5','RCP8.5'))
            delta=N(q[3][6])-N(q[3][1])
            exact=[[a,b,c,d]for a,r in enumerate(q[2:],2)for b,x in enumerate(r[1:],1)
                  for c,s in enumerate(q[2:],2)for d,y in enumerate(s[1:],1)if decimal(x)-decimal(y)==N('0.22')]
            assert exact==[[3,5,4,1],[5,6,3,1]]and delta==N('0.225')
            assert q[4][0]=='WY-CS'and q[4][5]=='0.255'
            papers[name]=dict(exact=exact,actual=str(delta),S4_WY_CS=q[4][5])
        if name=='w01':
            assert tabs[2][3][3]=='3.3' and tabs[2][7][4]=='2.9**' and tabs[3][4][1]=='(2.9)'and tabs[3][4][3]=='(3.3)'
            assert 'Standard deviations' in txt(body.findall('.//p')[31])
            assert 'productivity gap of 2.9' in doc
            papers[name]=dict(reference=[[2,3,3],[2,7,4]],mismatch=[[3,4,1],[3,4,3]])
    return dict(role_values=vows,swaps=swaps,controls=papers)
def main():
    assert __debug__
    assert sha(P/'原件范围.json')=='39088dc6d8ae02a79ecb49c44314d51a206f3a2685c73356d34d2f837cc5cb29'
    files=load(P/'原件范围.json')
    output=scan(files)
    output['checks']=source_checks(files,output)
    dest=C/'trace.json'
    if sys.argv[1:]==['run']:
        with dest.open('x',encoding='utf8')as f:json.dump(output,f,ensure_ascii=False,indent=1)
    else:assert sys.argv[1:]==['check']
    assert load(dest)==output
    print(sha(dest),output['totals'],output['checks'])
if __name__=='__main__':main()
