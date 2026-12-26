"""Scoring side only. Build a private address graph, independent of model computation."""
from pathlib import Path
import sys,os,json,hashlib,re,time,collections,itertools,math
from xml.etree import ElementTree as ET
from tokenizers import Tokenizer
B=Path(__file__).resolve().parent
R=B.parent
N=R.parent
D=N.parent.parent
FOLDERS=['原表与摘录/epmc','原表与摘录/plos','同段分工复验/前两类补取','同段分工复验/取材','同段分工复验/后三类补取','隐去图表编号/公开补件','隐去图表编号/原件']
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,r):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(r,f,allow_nan=False,ensure_ascii=False,indent=1)
def text(e):return ''.join(e.itertext())
def sha_text(s):return hashlib.sha256(s.encode()).hexdigest()
def folder(m):
    return (Path.home()/'.cache/huggingface/hub'if m=='dec'else Path('D:/model/OpenO1'))/MODELS[m]['snapshot']
MODELS=read(N/'seal.json')['pins']['models']
K=('qwen','dec','bloom','smol')
EXCL={'10.1371/journal.pone.0327299','10.1371/journal.pone.0291651'}
num=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
ref=re.compile(r'(?i)\b(?:Fig(?:ure)?|Table)[.]?[ \t\u00a0\u2009]+[0-9]+(?![0-9A-Za-z])')
def extract(body):
    para=[];tables={};labels={};seq=[];size=0
    pindex={item:i for i,item in enumerate(body.iter('p'))}
    def emit(v,sep='\n'):
        nonlocal size
        if seq:seq.append(sep);size+=len(sep)
        u=size;seq.append(v);size+=len(v)
        return u,size
    def marked(e):
        parts=[];pos=0;refs=[]
        def walk(x):
            nonlocal pos
            a=pos
            if x.text:parts.append(x.text);pos+=len(x.text)
            for child in x:
                walk(child)
                if child.tail:parts.append(child.tail);pos+=len(child.tail)
            if x.tag=='xref'and x.get('ref-type')in ('table','fig'):
                refs.append((a,pos,x.get('ref-type'),x.get('rid')))
        walk(e)
        s=''.join(parts)
        assert s==text(e)
        return s,refs
    def flow(e):
        if e.tag=='p':
            s,xrefs=marked(e);l,h=emit(s)
            q=dict(p=pindex[e],l=l,h=h,refs=[(l+a,l+b,k,v)for a,b,k,v in xrefs])
            para.append(q)
        elif e.tag in ('fig','table-wrap'):
            name=e.get('id')
            if not name:return
            assert name not in labels
            labels[name]=e.tag
            for c in e:
                if c.tag in ('label','caption'):emit(text(c))
                elif c.tag=='table':
                    cells=[]
                    for i,row in enumerate(c.iter('tr')):
                        for j,col in enumerate(row):
                            if col.tag not in ('td','th'):continue
                            lo,hi=emit(text(col),'\t' if j else '\n')
                            if col.tag=='td':cells.append([lo,hi,i,j])
                    tables[name]=dict(cells=cells,span=[u for u in [cells[0][0],cells[-1][1]]] if cells else [])
                elif c.tag=='table-wrap-foot':emit(text(c))
        elif e.tag in ('title','disp-formula','label'):emit(text(e))
        elif e.tag not in ('graphic','inline-graphic','alternatives','media'):
            for c in e:flow(c)
    flow(body)
    return ''.join(seq),para,tables,labels
def candidates(s,paras,tables,ids):
    matches=[];xm=collections.defaultdict(list);drops=collections.Counter()
    def values(l,h):
        for m in num.finditer(s[l:h]):yield m[0].replace('−','-'),[l+m.start(),l+m.end()]
    for p in paras:
        ts=set()
        for a,b,k,rid in p['refs']:
            if k=='table':ts.add(rid)
            if rid in ids and ids[rid]==('table-wrap'if k=='table'else 'fig')and ref.fullmatch(s[a:b]):
                xm[rid].append([p['p'],[a,b],k])
            else:drops['noncanonical_ref']+=1
        if len(ts)!=1 or not ts<=set(tables):
            if ts:drops['unresolved_or_multiple_table_paragraphs']+=1
            continue
        table,=ts
        block=tables[table]
        cells=collections.defaultdict(list);nums=collections.defaultdict(list)
        for a,b,r,c in block['cells']:
            vals=list(values(a,b))
            for v,sp in vals:cells[v].append((sp,r,c,len(vals),s[a:b]))
        for v,sp in values(p['l'],p['h']):nums[v].append(sp)
        for v,L in nums.items():
            if not cells[v]:drops['not_in_table']+=len(L);continue
            if len(L)!=1 or len(cells[v])!=1:drops['not_unique']+=len(L);continue
            sp,r,c,count,shown=cells[v][0]
            if count!=1:drops['multi_value_cell']+=1;continue
            x,y=sorted([sp,L[0]])
            assert x[1]<=y[0]
            matches.append(dict(kind='num',src=x,dst=y,key=v,group=[p['p'],table],cell=[r,c],display=shown,
                orientation='table_first'if x==sp else 'prose_first'))
    for rid,items in xm.items():
        hist=collections.Counter(a[0]for a in items)
        for (i,x,k),(j,y,l) in itertools.pairwise(items):
            if i==j or hist[i]>1 or hist[j]>1:drops['duplicate_ref']+=1;continue
            assert k==l and i<j and x[1]<=y[0]
            matches.append(dict(kind='ref',src=x,dst=y,key=rid,group=[i,j],orientation=k))
    return matches,dict(drops)
def tokenizers():
    out={}
    for k in K:
        p=folder(k)/'tokenizer.json'
        assert sha(p)==MODELS[k]['tokenizer']
        tk=Tokenizer.from_file(str(p));tk.no_truncation();tk.no_padding()
        out[k]=tk
    return out
def select(s,edges,tk):
    if not edges:return None
    starts=sorted(set(range(0,max(1,len(s)-3800),950))|{max(0,len(s)-3800)})
    best=None;record=None
    for u in starts:
        end=min(len(s),u+3800)
        pool=[e for e in edges if u<=e['src'][0]and e['dst'][1]<=end]
        if not pool:continue
        def criteria(xs):
            g=collections.Counter(tuple(e['group'])for e in xs if e['kind']=='num')
            return (max(g.values(),default=0),sum(e['kind']=='ref'for e in xs),sum(g.values()),-u)
        if best and criteria(pool)<=best:continue
        while True:
            enc=[t.encode(s[u:end],add_special_tokens=False)for t in tk.values()]
            bound=min([end]+[u+e.offsets[1535][0]for e in enc if len(e.ids)>1536])
            if bound>=end:break
            end=bound
        pool=[e for e in pool if e['dst'][1]<=end]
        if not pool:continue
        score=criteria(pool)
        if best and score<=best:continue
        best=score
        rec=[]
        for e in pool:
            v=dict(e)
            for a in ('src','dst'):v[a]=[c-u for c in e[a]]
            rec.append(v)
        record=dict(bounds=[u,end],tokens={k:len(t.ids)for k,t in zip(tk,enc,strict=True)},hash=sha_text(s[u:end]),edges=rec)
    return record
def corpus():
    tk=tokenizers();seen={};docs={};kept={}
    for idx,home in enumerate(FOLDERS):
        for p in sorted((D/home).glob('*.xml')):
            root=ET.parse(p).getroot()
            doi=next(v.text for v in root.findall('.//article-id')if v.get('pub-id-type')=='doi')
            name=p.relative_to(D).as_posix()
            k=f'{idx}-{p.stem}'
            docs[k]=a=dict(path=name,doi=doi,title=text(root.find('.//article-title')),type=root.get('article-type'),source=sha(p))
            skip='dev'if doi in EXCL else 'other_type'if root.get('article-type')!='research-article' else 'duplicate'if doi in seen else None
            if skip:a['excluded']=skip;continue
            seen[doi]=name
            s,paras,tables,labels=extract(root.find('body'))
            edges,drops=candidates(s,paras,tables,labels)
            a.update(drops=drops,whole=len(s),total=collections.Counter(e['kind']for e in edges))
            pick=select(s,edges,tk)
            if not pick:
                a['excluded']='no_window'if edges else 'no_anchor'
                continue
            a['selection']=pick
            l,h=pick['bounds'];short=s[l:h]
            id_hash=pick['hash']
            assert id_hash not in kept
            kept[id_hash]=short
            for item in pick['edges']:
                for role in ['src','dst']:
                    surface=short[slice(*item[role])]
                    if item['kind']=='num':assert surface.replace('−','-')==item['key']
                    else:assert ref.fullmatch(surface)
    return docs,kept
def summary(all_docs):
    skip=collections.Counter(q.get('excluded','in')for q in all_docs.values())
    rr=collections.Counter();items=collections.Counter();tot={k:0 for k in K}
    for q in all_docs.values():
        if 'selection'not in q:continue
        e=q['selection'];edges=e['edges']
        rr.update(set(w['orientation']for w in edges));items.update(w['orientation']for w in edges)
        for k in K:tot[k]+=e['tokens'][k]
        for typ in ['table_first','prose_first']:
            c=collections.Counter(tuple(v['group'])for v in edges if v['orientation']==typ)
            n=sum(z*(z-1)//2 for z in c.values())
            if n:rr[typ+'_pair']+=1;items[typ+'_pair']+=n
    return dict(universe=len(all_docs),selection=dict(skip),papers=dict(rr),items=dict(items),tokens=tot)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    docs,data=corpus();description=summary(docs);out=B/'text'
    print(description,flush=True)
    if sys.argv[1]=='write':
        out.mkdir()
        for key,raw in data.items():
            with (out/(key+'.txt')).open('xb')as f:f.write(raw.encode())
        put(B/'researcher.json',docs)
        put(B/'inventory.json',dict(summary=description,source=sha(B/'corpus.py'),plan=sha(B/'design.md'),graph=sha(B/'researcher.json'),order=sorted(data)))
    assert all(sha(out/(key+'.txt'))==key for key in data)
    assert read(B/'researcher.json')==docs
    assert read(B/'inventory.json')==dict(summary=description,source=sha(B/'corpus.py'),plan=sha(B/'design.md'),graph=sha(B/'researcher.json'),order=sorted(data))
    print('graph',sha(B/'researcher.json'))
    import psutil
    print('peak',psutil.Process().memory_info().peak_wset/2**20)
