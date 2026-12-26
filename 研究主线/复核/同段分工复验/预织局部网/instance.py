"""Read-only inputs. Hold printed sentences fixed, change only the direct evidence links.
Also test recovery of the explicit scope anchor, separately from retrieval of a definition.
"""
from pathlib import Path
from decimal import Decimal as D
from itertools import product
from xml.etree import ElementTree as ET
import json,re,hashlib,sys,math
B=Path(__file__).resolve().parent
C=B/'continuous'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def txt(node):return ''.join(node.itertext())
def num(a):return D(a.rstrip('*').replace('–','-'))
def put(p,x):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(x,f,ensure_ascii=False,indent=1,allow_nan=False)
def anchors():
    assert sha(B/'instance.md')=='6c43203bb350b4e50a0a510af8e2ae9ddce1f6ff458e66d065a72976129b95be'
    assert sha(B/'graph.json')=='d2d4b8201d3be0ee25d20945f86918733b5ec9a3cb4fc75d2a4bc0a453fb935f'
    assert sha(C/'extra.json')=='a89be1a8159869a7c5b9cecb8b686f9d57e3d92963595515d8d41050f6d3d7ac'
    assert sha(C/'text.json')=='988a5c419c6cbf036ff499b4fdfc013c15e7dcb8f35d7c28b729d9d72c731a5a'
    g=get(B/'graph.json')
    xml=B.parent/'后三类补取/w01.xml'
    assert sha(xml)==g['sha256']
    body=ET.parse(xml).getroot().find('body')
    p=list(body.iter('p'))
    tab,=[el for el in body.iter('table-wrap') if el.get('id').endswith('.t004')]
    assert 'in the confidence treatment' in txt(tab.find('caption'))
    cells=[[txt(c)for c in r]for r in tab.iter('tr')]
    assert cells[1][:4]==['Employers','All','Higher caste','Lower caste']
    assert cells[2][1:4]==['(1)','(2)','(3)']
    ref=get(C/'extra.json')['rows']
    nodes=g['nodes']
    text=get(C/'text.json')['candidates']['text']
    def loc(s):
        i,=[i for i,q in enumerate(text)if s==q]
        return i
    def at(k):return nodes[k]['anchors'][0]['quote']
    branches={}
    for name,item in zip('PC',ref,strict=True):
        n=item['paragraph']
        field=nodes[name+'d#']['field']
        r,=[i for i,q in enumerate(cells) if q[0]==field]
        assert r==item['row'] and item['table']==tab.get('id')
        assert {z.get('rid') for z in p[n].iter('xref')if z.get('ref-type')=='table'}=={item['table']}
        assert 'column (1) of Table 4' in at(name+'b!')
        statement=at(name+'d!')
        end=item['quote']
        assert txt(p[n]).endswith(end)and 'columns (2) and (3)'in end.lower()
        assert txt(p[n]).startswith(' '.join([at(name+u+'!')for u in 'bds']))
        assert 'column'not in statement.lower() and 'column'not in at(name+'s!').lower()
        assert nodes[name+'d!']['target']==nodes[name+'d*']['target']==name+'d'
        assert item['symbol']==nodes[name+'d']['symbol'] and item['symbol']in statement
        assert 'coefficient '+item['symbol']+' measures' in text[item['definition']]
        vals=[num(z)for z in cells[r][1:4]]
        assert str(vals[0])==nodes[name+'d#']['value'] and list(map(str,vals[1:]))==item['value']
        assert ('smaller' in statement and 'less emphasis' in end) if name=='P' else ('stronger' in statement and 'stronger' in end)
        assert all(v<0 if name=='P' else v>0 for v in vals)
        claims=[re.findall(r'\b\d+\.\d+\b',s)for s in (statement,end)]
        assert claims==([['1.265'],[]] if name=='P'else [[],[]])
        b=D(nodes[name+'b#']['value'])
        total,=re.findall(r'\b\d+\.\d+\b',at(name+'s!'))
        assert b+vals[0]==D(total)
        later=at(name+'d*')
        assert item['symbol'] in later and str(abs(vals[0]))in later
        assert sum(str(abs(v))in later for v in vals)==1
        qs=[loc(at(name+s))for s in ('b!','d!','s!')]+[loc(end),loc(later)]
        assert qs==sorted(qs) and qs[3]==item['query']
        branches[name]=dict(positions=qs,role=item['definition'],field=field,row=r,values=list(map(str,vals)),
            claims=claims,base=str(b),total=total,paragraph=n,explicit_columns=[[1],[2,3]])
    return branches
def errors(branches):
    trials={}
    for flags in product((0,1),repeat=2):
        code=''.join(map(str,flags))
        record={}
        for name,swap in zip('PC',flags,strict=True):
            z=branches[name]
            expected=z['explicit_columns']
            links=expected[::-1]if swap else expected
            # For both reports hold fixed the definition, row and declared sign.
            row=list(map(D,z['values']))
            hits=[[row[j-1]for j in cols]for cols in links]
            same=sorted(v for q in hits for v in q)==sorted(row)
            sign=all(v*row[0]>0 for q in hits for v in q)
            magnitude=all(not a or (len(q)==1 and [str(abs(q[0]))]==a)for a,q in zip(z['claims'],hits,strict=True))
            joint=(links[0]==[1]and D(z['base'])+hits[0][0]==D(z['total']))
            record[name]=dict(links=links,role=z['role'],same_values=same,direction=sign,
                  printed_magnitudes=magnitude,scope=links==expected,shared_estimate=joint)
        trials[code]=record
    stages=[['same_values','direction'],['printed_magnitudes'],['scope'],['shared_estimate']]
    passed={cols[-1]:[k for k,v in trials.items()if all(t[c]for t in v.values()for c in cols)]for cols in stages}
    assert list(passed.values())==[['00','01','10','11'],['00','01'],['00'],['00']]
    return dict(unchanged='roles, field rows, sum operands, numerical totals and named uses unchanged by construction',
                trials=trials,passes=passed)
def rank(i,j,ids,mat):
    assert j in ids and i not in ids
    a={v:mat[max(i,v)][min(i,v)] for v in ids}
    assert all(math.isfinite(z)for z in a.values())
    winners=[k for k,v in a.items()if v>=max(a.values())-1e-8]
    return dict(i=i,j=j,n=len(ids),top=winners,correct=winners==[j],rank=sum(v>=a[j]-1e-8 for v in a.values()))
def score(mats,d,branches,cols):
    output={}
    for method,mat in mats.items():
        # Read the reverse triangle only when score(a,b)=score(b,a) on the SAME cached states.
        symmetric=method in ('word','rule','symbol','mean12','last8','last12')
        assert len(mat)==len(d['text'])and all(len(row)==i for i,row in enumerate(mat))
        tasks={'past':{},'extra':{}}
        if symmetric:tasks['offline']={}
        for name,z in branches.items():
            first,diff,total,extra,later=z['positions']
            for tag,i,j in [(name+'d',diff,first),(name+'s',total,first)]+([('later',later,branches['P']['positions'][-1])] if name=='C' else []):
                ids=[v for v in cols if v<i]
                tasks['past'][tag]=rank(i,j,ids,mat)
                if symmetric:tasks['offline'][tag]=rank(i,j,[v for v in cols if v!=i],mat)
            tasks['extra'][name]=dict(rank(extra,z['role'],[v for v in d['definition'] if v<extra],mat),detected=extra in d['target'])
        for key,rows in list(tasks.items()):
            success=[label for label,row in rows.items()if label!='later' and row['correct']]
            tasks[key]=dict(found=success,pairs=[]if key=='extra'else [name for name in 'PC'if all(name+v in success for v in 'ds')],items=rows)
        output[method]=tasks
    return output
def run(mode):
    branches=anchors()
    tests=errors(branches)
    text=get(C/'text.json')
    data=text['candidates']
    cols=[i for i,s in enumerate(data['text'])if re.search(r'\bcolumns?\s*\(\d+\)',s,re.I)]
    expected=[(i,a)for r in branches.values()for a,i,j in [r['positions'][:3]]for i in (i,j)]
    latest=[max(t for t in cols if t<i) for i,_ in expected]
    assert latest==[v for i,v in expected] and len(cols)==8
    assert [sum(t<i for t in cols)for i,v in expected]==[1,1,6,6]
    out={'text':score(text['scores'],data,branches,cols)}
    sources=[B/'instance.md',B/'instance.py',B/'graph.json',C/'text.json',C/'extra.json',C/'seal.json']
    if mode=='all':
        for k in ('qwen','dec','bloom','smol'):
            path=C/(k+'.proposals.json')
            lock=C/(k+'.proposals.lock.json')
            assert get(lock)['score']==sha(path)and get(lock)['seal']==sha(C/'seal.json')
            out[k]=score(get(path)['stream'],data,branches,cols)
            sources+=[path,lock]
        assert get(B/'instance.text.json')==run('text')
    return dict(sources={p.relative_to(B).as_posix():sha(p)for p in sources},columns=cols,branches=branches,checks=tests,latest=latest,result=out)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    cmd,mode=sys.argv[1:]
    assert cmd in ('write','check')and mode in ('text','all')
    rec=run(mode)
    path=B/('instance.'+mode+'.json')
    if cmd=='write':put(path,rec)
    assert get(path)==rec
    print(rec['checks']['passes'],rec['columns'])
    for key,model in rec['result'].items():
        for name,record in model.items():
            print(key,name,*[(k,','.join(q['found'])or '-',int(q['items'].get('later',{}).get('correct',False)))for k,q in record.items()])
