"""Only the verifier reads source XML, reference graph and additional anchors."""
from join import B,C,K,sha,read,put,saved
from decimal import Decimal as D, InvalidOperation
from xml.etree import ElementTree as ET
import sys,re,itertools
def text(x):return ''.join(x.itertext())
def number(s):
    try:return D(s.strip().rstrip('*').replace('–','-').replace('−','-'))
    except InvalidOperation:return None
def lookup(tables,definitions,j,loc):
    """No default zero or fallback to another estimate. Preserve identities even if values collide."""
    if j not in definitions or not loc or loc['table']not in tables:return None
    tab=tables[loc['table']]
    ds=definitions[j]
    items=[]
    for col in loc['cols']:
        if tab['headers'].count('('+str(col)+')')!=1:return None
        actual=tab['headers'].index('('+str(col)+')')
        inputs=[]
        for symbol,field in ds['terms']:
            rows=[(r,s[actual])for r,s in enumerate(tab['cells']) if s[0]==field and len(s)>actual]
            if len(rows)!=1 or number(rows[0][1]) is None:return None
            r,raw=rows[0]
            inputs.append(dict(symbol=symbol,field=field,row=r,column=actual,cell=raw,value=str(number(raw))))
        v=sum(D(z['value'])for z in inputs)
        items.append(dict(column=col,employer=tab['groups'][actual],inputs=inputs,value=str(v)))
    return dict(equation=ds['equation'],table=tab['id'],columns=items)
def reference():
    xml=B.parent/'后三类补取/w01.xml'
    g=read(B/'graph.json')
    assert sha(xml)==g['sha256']=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    body=ET.parse(xml).getroot().find('body')
    ps=list(body.iter('p'))
    db={}
    for tab in body.iter('table-wrap'):
        rows=[[text(c)for c in r]for r in tab.iter('tr')]
        if len(rows)<3 or rows[1][0]!='Employers':continue
        name=text(tab.find('label'))
        num=int(re.fullmatch(r'Table (\d+)\.?',name)[1])
        db[num]=dict(id=tab.get('id'),headers=rows[2],groups=rows[1],cells=rows)
    assert db[4]['groups'][1]==db[4]['groups'][4]=='All'
    assert db[4]['groups']==db[5]['groups']
    assert db[4]['id']==g['nodes']['col']['anchors'][0]['container']
    stream=read(C/'stream.json')
    assert stream['text']=='\n'.join(text(v)for v in ps[34:52])
    strings=[stream['text'][a:b]for a,b in stream['spans']]
    def index(q):
        i,=[i for i,s in enumerate(strings)if q in s]
        return i
    loc=lambda tag:index(g['nodes'][tag]['anchors'][0]['quote'])
    defs={}
    for j,s in enumerate(strings):
        terms=re.findall(r'[α-ω]\d+',s)
        if not terms or not (re.search('coefficient [α-ω][0-9]+ ',s) or re.search('[α-ω][0-9]+[+][α-ω][0-9]+',s)):continue
        pid=34+stream['text'].count('\n',0,stream['spans'][j][0])
        ids=[q.get('rid') for q in ps[pid].iter('xref') if q.get('ref-type')=='disp-formula']
        if len(ids)!=1:continue
        eq,=[el for el in body.iter('disp-formula') if el.get('id')==ids[0]]
        parsed=[]
        for coef in terms:
            term,=re.findall(re.escape(coef)+r'([a-zA-Z]+i(?:·[a-zA-Z]+i)?)(?=\+|,)',text(eq))
            parsed.append([coef,'·'.join(a.removesuffix('i')for a in term.split('·'))])
        defs[j]=dict(equation=ids[0],terms=parsed)
    assert sorted(defs)==sorted(loc(t)for t,n in g['nodes'].items()if n['kind']=='definition')
    tasks={}
    def new(t,i,j,h,cols):
        addr=dict(table=4,cols=cols)
        assert h<=i and j<i and i not in [v['target']for v in tasks.values()]
        assert ('column (1)'in strings[h]) if cols==[1] else ('columns (2) and (3)'in strings[h].lower())
        proof=lookup(db,defs,j,addr)
        assert proof and proof['equation']==g['nodes']['context']['anchors'][1]['container']
        pid=34+stream['text'].count('\n',0,stream['spans'][i][0])
        assert set(r.get('rid')for r in ps[pid].iter('xref')if r.get('ref-type')=='table')=={proof['table']}
        tasks[t]=dict(target=i,definition=j,source=h,address=addr,proof=proof,span=stream['spans'][i])
        return proof['columns']
    for key in 'PC':
        for suf in ['b!','d!','s!','d*']:
            target=key+suf
            s=strings[loc(target)]
            src=loc(key+'b!' if suf[-1]=='!'else 'Pd*')
            cell,=new(target,loc(target),loc(key+suf[0]),src,[1])
            expected=['b','d']if suf=='s!'else[suf[0]]
            assert len(cell['inputs'])==len(expected)
            for row,r in zip(cell['inputs'],expected,strict=True):
                gold=g['nodes'][key+r+'#']
                a=gold['anchors'][1]
                assert (row['field'],row['value'],row['symbol'])==(gold['field'],gold['value'],g['nodes'][key+r]['symbol'])
                assert (row['row'],row['column'],row['cell'])==(a['row'],a['col'],a['quote'])
            nums=re.findall(r'\d+\.\d+',s)
            assert nums==([] if target=='Cd!'else[str(abs(D(cell['value'])))])
            if suf=='d*':
                assert cell['inputs'][0]['symbol'] in s
                assert ('more puzzle'in s if D(cell['value'])>0 else 'puzzles lower'in s)
    for z in read(C/'extra.json')['rows']:
        k=z['variable'][0]
        q=index(z['quote'])
        both=new(k+'g',q,loc(k+'d'),q,[2,3])
        assert [r['value']for r in both]==z['value']
        assert [r['employer']for r in both]==['Higher caste','Lower caste']
        assert all(r['inputs'][0]['row']==z['row']for r in both)
    assert len(tasks)==10
    return tasks,db,defs
def falsify(tasks,tables,defs):
    tests={}
    for name,z in tasks.items():
        if name[1]not in 'ds' or name[-1]=='g':continue
        j=z['definition']
        for table,col in [(4,4),(5,1)]:
            assert tables[table]['groups'][col]==tables[4]['groups'][1]
            loc=dict(table=table,cols=[col])
            tests[name+'.'+str(table)+'.'+str(col)]=lookup(tables,defs,j,loc) is None
    assert len(tests)==12 and all(tests.values())
    # Locate other genuine printed scopes that supply the same cell and are already visible.
    wrong={}
    sources={r['source']:r['address']for r in tasks.values()}
    for name,z in tasks.items():
        if name.endswith('g'):continue
        wrong[name]=[i for i,addr in sources.items() if i<z['target'] and i!=z['source'] and
                     z['proof']==lookup(tables,defs,z['definition'],addr)]
    assert wrong['Cd*'] and not wrong['Ps!']
    return dict(empty_rejected=tests,other_mentions_same_proof=wrong)
def evaluate(tasks,data,records,gate,role,src):
    loc=data['locations']
    scope=set(data['gates'][gate])
    complete={i for i,r in enumerate(records)if i in scope and r['roles'][role]is not None and
           r['sources'][src]is not None and loc[str(r['sources'][src])]['table'] is not None}
    stages={key:[]for key in ('definition','same_cell','anchored')}
    for name,z in tasks.items():
        i=z['target']
        if i not in scope:continue
        r=records[i]
        j,h=r['roles'][role],r['sources'][src]
        if j!=z['definition']:continue
        stages['definition'].append(name)
        if i not in complete or loc[str(h)]!=z['address']:continue
        stages['same_cell'].append(name)
        if h!=z['source']:continue
        stages['anchored'].append(name)
    valid=stages['anchored']
    return dict(**stages,submitted=len(complete),ungraded=sorted(complete-{z['target']for z in tasks.values()}),
        both_later=all(k+'d*'in valid for k in 'PC'),branches=[k for k in 'PC' if all(k+q+'!'in valid for q in 'bds')])
def run(kind):
    p,l=saved(kind)
    data=read(p)
    assert sha(p)==read(l)['output'] and sha(B/'join.py')==read(l)['code']
    for file,h in data['pins'].items():assert sha(B/file)==h
    tasks,tables,defs=reference()
    trials=falsify(tasks,tables,defs)
    assert len(data['gates']['located'])==63
    out={}
    for model,methods in data['proposals'].items():
        rows={}
        for method,rec in methods.items():
            assert len(rec)==63
            modes=[('only',s)for s in ('near','same','scored')]+[('fill','near')]
            if 'repair'in rec[0]['roles']:modes.append(('repair','near'))
            rows[method]={gate:{mode+'_'+s:evaluate(tasks,data,rec,gate,mode,s) for mode,s in modes} for gate in data['gates']}
        out[model]=rows
    pins={str(path.relative_to(B)):sha(path)for path in [B/'join_score.py',l,C/'extra.json',C/'stream.json',B/'graph.json']}
    return dict(pins=pins,targets=tasks,negative=trials,results=out)
def show(d):
    print('scope swaps',d['negative']['other_mentions_same_proof'])
    for k,methods in d['results'].items():
        for name,v in methods.items():
            print(k,name,*[str(len(r['anchored']))+'/'+str(r['submitted'])for r in v['expanded'].values()],
                  'fill missing',sorted(set(d['targets'])-set(v['expanded']['fill_near']['anchored'])))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1]in ('write','check')and sys.argv[2]in ('text','all')
    rec=run(sys.argv[2])
    f=B/('join.'+sys.argv[2]+'.checked.json')
    if sys.argv[1]=='write':put(f,rec)
    assert read(f)==rec
    show(rec)
