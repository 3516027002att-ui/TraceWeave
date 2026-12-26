"""Development replay. Fixed source-specific bindings, not automatic extraction."""
from collections import Counter, defaultdict
from decimal import Decimal as D, localcontext
import hashlib, json, re, sys
from pathlib import Path
from dispatch import verify

ROOT = Path(__file__).resolve().parent
def sha(blob):
    return hashlib.sha256(blob).hexdigest()

# Focus-cell row, column and contextual evidence in the new prefix only.
# Requiring the literal dependent-variable spelling would change a13.q08's target.
BIND = {
    'a13.q03': (3,2,'T1R3=ESG rating scores|T3=Baseline results|T3R1=GRDO|T3R3=1x2=ESG'),
    'a13.q08': (3,2,'T1R7=Annual remuneration of management|H18=ESG×MW|T4R1=GDRO|T4R3=1x2=ESG×MW'),
    'a13.q10': (4,2,'T1R3=ESG rating scores|T7R3=2=SYS-GMM|T7R4=1x2=ESG'),
    'a13.q12': (7,4,'T1R5=Social dimension rating scores|T3=Baseline results|T3R1=GRDO|T3R7=1x2=S '),
    'b02.q06': (16,5,'T3=Correlation matrix|T3R5=(4) Big-4|T3R1=5=4 |T3R16=(15)Firm size'),
    'b02.q08': (2,2,'T1R3=Gunning Fog Index|P34=FI=|T2R1=2=Mean|T2R2=RAR_(FI)'),
    'b02.q13': (3,2,'P34=Flesch-Kincaid grade level|P34=FKGL=|T2R1=2=Mean|T2R3=RAR_(FKGL)'),
    'c03.q05': (3,2,'P21=log points and is exponentiated|T4=non-farm employed|T4R1=2-3=Malawi|T4R2=2=Rural|T4R3=Mean gender pay gap'),
    'd00.q09': (2,3,'T1=Participants|T1R2=1=Age|T1R2=SD= 1.7'),
    'b03.q01': (2,2,'P30=WP in VSLA on CSA adoption|P40=Average Treatment Effect on the Treated (ATT)|T4=PSM|T4R1=2=Coeficient|T4R2=1=ATT'),
    'c06.q04': (3,3,'P4=Human Intelligence Tasks|T1R1=3=Women|T1R3=1=Total HITs'),
    'c06.q08': (None,None,'T2=regression|T2R1=2=β|T2R3=1=Women|T2R5=1=Women|T2R7=1=Women'),
    'd05.q14': (2,4,'T12=pre-test scores of English|T12R1=4=Mean|T12R2=2=Experimental'),
    'b05.q03': (2,3,'P30=Australia and New Zealand|T2R1=3=Mean|T2R2=ICC|T2R2=2=Overall'),
    'b05.q11': (15,4,'T3R1=4=Model III|T3R15=Hausman test (Chi-square)'),
}

def move(source,p,t):
    seq=list(source)
    i,j=seq.index(p),seq.index(t)
    part=[k for k in seq if re.fullmatch(t+r'(?:R\d+|N)?',k)]
    k=j+len(part)
    gap=seq[i+1:j]
    assert i<j and gap in ([],['F1']) and part==seq[j:k] and len(part)>1
    shuffled=seq[:i]+part+seq[i:j]+seq[k:]
    assert Counter(shuffled)==Counter(seq)
    assert [x for x in shuffled if x not in part]==[x for x in seq if x not in part]
    assert shuffled.index(p)==i+len(part)
    assert set(shuffled[:shuffled.index(p)])==set(seq[:i])|set(part)
    assert {x for x in seq if seq.index(x)<i}==set(shuffled[:i])
    return shuffled,part,gap

def read_cell(prefix,address,col):
    values=[v.partition('=')[2] for v in prefix[address].split(' | ') if v.partition('=')[0]==str(col)]
    assert len(values)==1
    return values[0]

def percent(value,rule):
    with localcontext() as ctx:
        ctx.prec=42
        def convert(x):
            return D(100)*((x.exp()-1) if rule=='exp' else x)
        x=D(value.rstrip('*'))
        d=D(5).scaleb(x.as_tuple().exponent-1)
        return [convert(v) for v in (x-d,x,x+d)]

def match(name,focus,prefix,t,parts):
    row,col,tests=BIND[name]
    refs=[]
    for s in tests.split('|'):
        loc,term=s.split('=',1)
        assert term in prefix[loc],(name,s,prefix.get(loc))
        refs.append([loc,term])
    out={'refs':refs,'row':row,'column':col}
    # The two negatives concern the named result, not all content of the table.
    if name=='c06.q08':
        assert not any('5.70' in prefix[k] for k in parts)
        assert [read_cell(prefix,t+'R'+str(r),2) for r in [3,5,7]]==['-0.60','-0.46','-0.32']
        return dict(out,kind='different statistic',status='N')
    cell=read_cell(prefix,t+'R'+str(row),col)
    out['cell']=cell
    if name=='b02.q06':
        assert cell=='0.401' and focus=='0.426' and not any(focus in prefix[k] for k in parts)
        return dict(out,kind='conflict',status='N')
    if name in ('c03.q05','b03.q01'):
        rule='exp' if name=='c03.q05' else 'scale'
        v=percent(cell,rule)
        n=D(focus.rstrip('%'))
        assert n-D('0.5')<v[0]<=v[1]<=v[2]<n+D('0.5')
        return dict(out,kind=rule,interval=list(map(str,v)),status='Y')
    assert re.search(r'(?<![\d.,])'+re.escape(focus)+r'(?![\d.,])',cell), (name,focus,cell)
    return dict(out,kind='same form',status='Y')

def compute():
    verify('阅读前.json')
    keys=json.loads((ROOT/'核验键.json').read_bytes())
    details={}
    edits={}
    all_hashes={}
    for code,items in keys.items():
        path=ROOT/'材料'/code/'full.txt'
        blob=path.read_bytes()
        header,*lines=blob.decode('utf8').splitlines()
        raw=dict(x.split('\t',1) for x in lines)
        assert len(lines)==len(raw)
        all_hashes[code]=sha(blob)
        for q in items:
            if q['kind']!='H' or q['ref']['full']!='N':continue
            name=code+'.'+q['id']
            p,t,focus=q['p'],q['t'],q['focus']
            assert focus in raw[p]
            order,part,gap=move(raw,p,t)
            before={k:raw[k] for k in order[:order.index(p)]}
            doc='\n'.join([header]+[k+'\t'+raw[k] for k in order])+'\n'
            assert Counter(doc.splitlines())==Counter(blob.decode('utf8').splitlines())
            eid=code+'.'+p
            edit=dict(table=t,blocks=part,skipped=gap,first_position=list(raw).index(p),
                      shifted_position=order.index(p),hash_lf=sha(doc.encode()))
            assert edits.setdefault(eid,edit)==edit
            details[name]=dict(edit=eid,focus=focus,original='N',**match(name,focus,before,t,part))
        assert sha(path.read_bytes())==sha(blob)
    assert set(details)==set(BIND)
    groups=defaultdict(list)
    for item in details.values():
        groups[item['edit']].append(item['status'])
    assert all(len(set(a))==1 for a in groups.values())
    return dict(source_sha=all_hashes,plan=sha((ROOT/'表格移位前.md').read_bytes()),
                program=sha(Path(__file__).read_bytes()),key=sha((ROOT/'核验键.json').read_bytes()),
                counts=dict(q=len(details),kinds=dict(Counter(a['kind'] for a in details.values())),
                    moved=sum(a['status']=='Y' for a in details.values()),edits=len(edits),
                    flipped_edits=sum(v[0]=='Y' for v in groups.values()),
                    gap_edits=sum(bool(e['skipped']) for e in edits.values())),
                details=details,edits=edits)

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    data=compute()
    content=(json.dumps(data,ensure_ascii=False,indent=1)+'\n').encode()
    target=ROOT/'表格移位复核.json'
    if sys.argv[1]=='make':
        with target.open('xb') as f:f.write(content)
    assert content==target.read_bytes()
    print(data['counts'])
    for k,v in data['details'].items():
        if v['kind']!='same form':print(k,v['kind'],v.get('interval',v.get('cell')))
