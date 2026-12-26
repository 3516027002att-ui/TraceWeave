"""Audit the journal supplement from native Word tables and align literal roles to four tokenizers."""
from pathlib import Path
from xml.dom.minidom import parseString
from zipfile import ZipFile
from fractions import Fraction as Q
import os,sys,json,hashlib,re
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from four_readers import FOLDERS
def read(p):return json.loads((HERE/p).read_bytes())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def texts(p):return ''.join(k.firstChild.data for k in p.getElementsByTagName('w:t') if k.firstChild)
def check():
    for m in ['附表续取封存','原数对读前','原数对读封存']:
        for p,h in read(m+'.json')['files'].items():assert sha(HERE/p)==h
    rows={};items=[];notes={}
    for s in ('S4','S5'):
        xml=parseString(ZipFile(HERE/f'附表续取/{s}.docx').read('word/document.xml'))
        body,=xml.getElementsByTagName('w:body')
        table,=body.getElementsByTagName('w:tbl')
        a=[[texts(c)for c in row.getElementsByTagName('w:tc')]for row in table.getElementsByTagName('w:tr')]
        assert [a]==read('附表续取/tables.json')[s] and all(len(r)==6 for r in a)
        notes[s]=[texts(p)for p in body.childNodes if getattr(p,'tagName',None)=='w:p']
        for i,r in enumerate(a[1:],1):
            rows[f'{s}/{i}']=r
            for col in range(2,6):items.append([s,i,a[0][col],r[col]])
    assert len(rows)==24 and len(items)==96
    p=read('匿名/i2.json')['p']
    raw=read('原数对读/result.json')
    numbers=[];phrases=[]
    for i,line in enumerate(p):
        for m in re.finditer(r'[0-9]*\.[0-9]+|[0-9]+',line):
            a,b=m.span()
            if a and line[a-1] in '+-' and not re.search('[A-Za-z0-9_.]$',line[:a-1]):a-=1
            if re.search('[A-Za-z0-9_.]$',line[:a]) or re.match(r'[A-Za-z0-9_]|\.[0-9]',line[b:]): continue
            candidates=[t for t in items if abs(Q(t[-1]))==abs(Q(line[a:b]))]
            numbers.append(dict(p=i,a=a,b=b,s=line[a:b],cands=candidates))
        for m in re.finditer('Double ML|Partialling-out Lasso|overall gender effect|parental dependency|far more important|less important',line):
            phrases.append(dict(p=i,a=m.start(),b=m.end(),s=m[0]))
    assert raw==dict(numbers=numbers,phrases=phrases)
    hold=[t for t in numbers if t['p']==20 and t['s']=='0.005']
    assert [t['a'] for t in hold]==[238,247,1285] and all(t['cands']==hold[0]['cands']for t in hold)
    def estimates(value):
        return [k for k,r in rows.items()if abs(Q(r[2]))==Q(value)]
    e=estimates('0.005')
    filters={'magnitude':e,'negative':[k for k in e if Q(rows[k][2])<0],
       'below':[k for k in e if Q(rows[k][5])<Q('0.005')],
       'negative_below':[k for k in e if Q(rows[k][2])<0 and Q(rows[k][5])<Q('0.005')],
       'overall':[k for k in e if rows[k][1]=='daughterYes'],
       'dml':[k for k in e if rows[k][0]=='Double ML'],
       'dependency_size':estimates('0.1'),'interaction_size':estimates('0.015')}
    assert filters['overall']==filters['dml']==['S5/18'] and filters['dependency_size']==['S4/6'] and filters['interaction_size']==['S5/2']
    spans=[r for r in numbers+phrases if r['p'] in [17,18,19,20,23]]
    for m in re.finditer(r'p<|effect size|size of|education inequality|too small to compare|no longer a serious issue',p[20]):
        spans.append(dict(p=20,a=m.start(),b=m.end(),s=m[0]))
    out=[];hashes={}
    for name in ['qwen','dec','bloom','smol']:
        path=(Path.home()/'.cache/huggingface/hub' if name=='dec'else Path('D:/model/OpenO1'))/FOLDERS[name]/'tokenizer.json'
        hashes[name]=sha(path);tok=Tokenizer.from_file(str(path));tok.no_padding();tok.no_truncation()
        for i in [17,18,19,20,23]:
            enc=tok.encode(p[i],add_special_tokens=False)
            assert tok.decode(enc.ids,skip_special_tokens=False)==p[i]
            for r in sorted((t for t in spans if t['p']==i),key=lambda t:(t['a'],t['b'])):
                a,b=r['a'],r['b']
                loc=[j for j,(l,h) in enumerate(enc.offsets) if max(a,l)<min(b,h)]
                assert loc==list(range(loc[0],loc[-1]+1))
                l,h=enc.offsets[loc[0]][0],enc.offsets[loc[-1]][1]
                assert l<=a<b<=h
                out.append(dict(model=name,p=i,a=a,b=b,s=r['s'],start=loc[0],end=loc[-1]+1,
                        ids=[enc.ids[j] for j in loc],cover=p[i][l:h],context=p[i][max(0,a-32):b+25]))
    return dict(tables=rows,notes=notes,native_cells=156,numbers=len(numbers),phrases=len(phrases),filters=filters,tokenizer_sha256=hashes,positions=out)
if __name__=='__main__':
    assert __debug__
    got=check();file=HERE/'代际流动原数核对.json'
    if file.exists():assert got==read(file)
    else:
        with file.open('x',encoding='utf8') as f:json.dump(got,f,indent=1,ensure_ascii=False)
    print(got['numbers'],got['phrases'],got['filters'])
    for r in got['positions']:
        if r['p']==20 and r['s']=='0.005':print(r['model'],r['a'],r['start'],r['end'],r['ids'],repr(r['cover']))
