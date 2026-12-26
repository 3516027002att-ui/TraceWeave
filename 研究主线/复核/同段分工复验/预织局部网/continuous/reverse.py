"""Development-only reverse lookup from printed interaction rows; no prior graph as input."""
from xml.etree import ElementTree as ET
from decimal import Decimal
from pathlib import Path
from copy import deepcopy
import re,hashlib,sys,json
B=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(e):return ''.join(e.itertext())
def tag(v):
    try:return Decimal(v.rstrip('*').replace('–','-').replace('−','-'))
    except ArithmeticError:return None
def decode(s,cells):
    header,columns=cells[1:3]
    if header[0]!='Employers':return []
    m=re.search(r'columns \((\d+)\) and \((\d+)\)',s,re.I)
    if not m:return []
    if any(columns.count('('+x+')')!=1 for x in m.groups()):return []
    js=[columns.index('('+x+')')for x in m.groups()]
    if min(js)<=0 or max(js)>=len(header)or {header[j]for j in js}!={'Higher caste','Lower caste'}:return []
    # These narrow expressions encode comparison scope. Refuse polarity exclusions.
    if re.search(r'\b(?:not|no|never|cannot)\b',s,re.I):return []
    if 'lower caste workers' not in s:return []
    if 'less emphasis on lower caste workers' in s:direction=-1
    elif 'lower caste workers is stronger than that of higher caste workers'in s:direction=1
    else:return []
    hits=[]
    for i,row in enumerate(cells[3:],start=3):
        if not row[0].endswith('·LowerCaste')or len(row)<=max(js):continue
        var=row[0].split('·')[0]
        if not re.search(r'\b'+re.escape(var)+r'\b',s,re.I):continue
        values=[tag(row[j]) for j in js]
        if any(v is None or v*direction<=0 for v in values):continue
        hits.append(dict(row=i,field=row[0],columns=js,sign=direction,
            readings=[dict(column=columns[j],group=header[j],print=row[j],number=str(v))for j,v in zip(js,values,strict=True)]))
    return hits
def scan(body):
    paragraphs=list(body.iter('p'))
    tables={e.get('id'):[[text(c)for c in r] for r in e.iter('tr')]for e in body.iter('table-wrap')}
    eligible={ref for ref,c in tables.items() if len(c)>3 and c[1][0]=='Employers' and any(row[0].endswith('·LowerCaste')for row in c)}
    expressions={e.get('id'):text(e)for e in body.iter('disp-formula')}
    lines=[];tests=[]
    for n,p in enumerate(paragraphs):
        s=text(p)
        ids={v.get('rid') for v in p.iter('xref') if v.get('ref-type')=='table'}
        for q in re.split(r'(?<=\.) +',s):
            if not re.search(r'columns \(\d+\) and \(\d+\)',q,re.I):continue
            item=dict(paragraph=n,refs=sorted(ids),text=q,line_table=bool(re.search(r'Table \d+',q)),links=[])
            lines.append(item)
            if len(ids)!=1 or not ids.issubset(eligible):continue
            rid,=ids
            cells=tables[rid]
            links=decode(q,cells)
            for hit in links:
                # Recover a previously defined symbol in the closest preceding equation reference,
                # restricted to a sentence defining the differential for this variable.
                var=hit['field'].split('·')[0]
                refs=[]
                for a in range(n-1,-1,-1):
                    refs=[e.get('rid')for e in paragraphs[a].iter('xref')if e.get('ref-type')=='disp-formula']
                    if refs:break
                if len(refs)!=1:continue
                pat=r'([α-ω]\d+)'+re.escape('i·'.join(hit['field'].split('·'))+'i')
                syms=re.findall(pat,expressions[refs[0]])
                if len(syms)!=1:continue
                if not re.search(re.escape(syms[0])+r' measures the differential [^.]*\b'+var+r'\b',text(paragraphs[a]),re.I):continue
                item['links'].append({**hit,'equation':refs[0],'definition':a,'symbol':syms[0]})
                i=hit['row']
                j,k=hit['columns']
                badcol=re.sub(r'columns \(\d+\) and \(\d+\)','columns (5) and (6)',q,flags=re.I)
                badcase=decode(badcol,cells)
                assert not badcase
                for remove in [[j],[k],[j,k]]:
                    copy=deepcopy(cells)
                    for v in remove:copy[i][v]=''
                    assert not decode(q,copy)
                    assert copy[i][1]==cells[i][1]
                copy=deepcopy(cells)
                copy[1][j],copy[1][k]=copy[1][k],copy[1][j]
                new,=decode(q,copy)
                assert [x['group']for x in new['readings']]==[x['group']for x in hit['readings']][::-1]
                assert [x['number']for x in new['readings']]==[x['number']for x in hit['readings']]
                tests.append(dict(paragraph=n,redirect=badcol,missing_rejected=[[j],[k],[j,k]],names_follow_header=new['readings']))
    return dict(eligible=sorted(eligible),lines=lines,tests=tests)
def verify(proposals):
    truth=json.loads((B/'extra.json').read_bytes())['rows']
    actual=[(q,r)for q in proposals['lines']for r in q['links']]
    assert len(actual)==len(truth)==2
    for (line,link),a in zip(actual,truth,strict=True):
        assert (line['text'],line['paragraph'],line['refs'])==(a['quote'],a['paragraph'],[a['table']])
        assert all(a[t]==link[t]for t in ('row','columns','symbol'))
        assert [u['number']for u in link['readings']]==a['value']
    return [line['paragraph'] for line,r in actual]
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    xml=B.parent.parent/'后三类补取/w01.xml'
    assert sha(xml)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    out=scan(ET.parse(xml).getroot().find('body'))
    out['files']={f:sha(B/f)for f in ['reverse.py','reverse.md']}
    path=B/'reverse.json'
    if sys.argv[1]=='write':
        with path.open('x',encoding='utf8')as f:json.dump(out,f,ensure_ascii=False,indent=1)
    assert out==json.loads(path.read_bytes())
    print(out['eligible'],[(x['paragraph'],len(x['links']))for x in out['lines']],verify(out))
