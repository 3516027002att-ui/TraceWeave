"""Construct the original, concealed and exchanged lists from frozen HTML spans."""
import sys,json,re,hashlib,calendar
from pathlib import Path
HERE=Path(__file__).resolve().parent
TR=HERE.parent/'贸易月报'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p):
    for rel,s in read(p)['files'].items():assert sha(p.parent/rel)==s,rel
RX=re.compile(r'(?P<name>.+?) (?P<dir>increased|decreased) \$(?P<amount>\d+(?:\.\d+)?) billion\.?',re.I)
TITLE=re.compile(r'(exports|imports)\s*\(\s*exhibits?\b',re.I)
def parse(x):
    m=RX.fullmatch(x['text'])
    if not m:return None
    return dict(id=x['id'],name=m['name'],sign=1 if m['dir'].lower()=='increased' else -1,amount=m['amount'])
def groups(doc):
    parents=sorted(set(a['parent'] for a in doc if a['parent'] is not None));out=[];skip=[]
    for i in parents:
        p=parse(doc[i]);kids=[x for x in doc if x['parent']==i];rows=[parse(x) for x in kids]
        head=next(((r['id'],m[1].lower()) for r in doc[:i][::-1] if (m:=TITLE.match(r['text']))),None)
        if not p or not all(rows) or not head:
            skip.append(dict(id=i,kids=[x['id'] for x in kids],bad=[x['id'] for x in [doc[i]]+kids if parse(x) is None],noheader=head is None));continue
        out.append(dict(parent=p,scope=head[1],heading=head[0],children=rows))
    assert len(skip)+len(out)==len(parents)
    return dict(nested=len([x for x in doc if x['parent'] is not None]),groups=out,skipped=skip)
def make(doc,account,classes,version):
    rows=[r['text'] for r in doc];obs=[]
    for g in account['groups']:
        p=g['parent'];name=p['name'];i=p['id']
        if version=='B':name='Category'
        if version=='C':name=classes[(classes.index(name)+1)%len(classes)] if name in classes else classes[0]
        assert rows[i].startswith(p['name'])
        rows[i]=name+rows[i][len(p['name']):]
        obs.append([i,name])
        for item in g['children']:obs.append([item['id'],item['name']])
    text='\n'.join(rows)
    spans=[]
    for j,name in obs:
        start=sum(len(t)+1 for t in rows[:j])
        assert text[start:start+len(name)]==name
        spans.append([j,start,start+len(name)])
    return dict(text=text,spans=spans)
def generate():
    verify(TR/'正文封存.json')
    docs={p.stem:read(p) for p in sorted((TR/'正文').glob('*.json'))};assert len(docs)==15
    account={k:groups(x) for k,x in docs.items()}
    names=sorted({g['parent']['name'] for k in ['2024-04','2024-05'] for g in account[k]['groups']})
    assert len(names)>=2
    data={};index={}
    for m,x in docs.items():
        for v in 'ABC':
            ix=f'{len(data):03}';data[ix]=make(x,account[m],names,v);index[ix]=[m,v]
    return {'classes':names,'months':account,'index':index},data
if __name__=='__main__':
    assert __debug__
    a,b=generate()
    for name,item in [('groups',a),('inputs',b)]:
        p=HERE/(name+'.json')
        if '--create' in sys.argv:
            with p.open('x',encoding='utf8') as f:json.dump(item,f,ensure_ascii=False,indent=1)
        assert read(p)==item;print(name,sha(p))
    print('counts',[(e['nested'],len(e['groups']),len(e['skipped'])) for e in a['months'].values()])
