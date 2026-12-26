"""Publication-side enumeration. Regex hits are not links or evidence of use."""
from catalogue_job import *
import re,json
from collections import defaultdict,Counter
sys.path.insert(0,str(M.parents[1]))
from compare_source import qualify,ET,text,sha,read,put
ARR=re.compile(r'[-–—=]+[>＞]|[→⇒➔⟶⟹➜➝⟾➞⟿]')
MED=re.compile(r'\b(mediat[a-z]*|indirectly|indirect|intervening)\b',re.I)
def verify():
    d=M/'volume1';o=d/'output'
    log=read(d/'run.json');report=read(o/'receipt.json')
    assert [log[k]for k in ('provider','endpoint','model')]==['opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash']
    assert log['exit']==report['exit']==0 and report['unchanged'] and not log['extra'] and not report['extra']
    assert not log.get('aborted') and not report.get('aborted')
    assert sha(o/'cues.json')==report['output'] and report['run']==sha(d/'run.json')
    assert sha(d/'cue.py')==report['source']==log['outputs']['cue.py']
    assert report['inputs']==log['inputs'] and len(log['inputs'])==1566
    assert all(log['files'][n]==sha(M/n)for n in ('scope.md','request.txt'))
    return report,read(o/'cues.json')
def rec(body):
    a=[];p=[]
    for i,w in enumerate(body.iter('table-wrap')):
        for u,row in enumerate(w.iter('tr')):
            cs=list(map(lambda c:text(c).strip(),row))
            hits=[[t,*m.span()]for t,s in enumerate(cs)for m in ARR.finditer(s)]
            if hits:a.append([i,u,cs,hits])
    for t,node in qualify(body):
        hits=[list(m.span())for m in MED.finditer(text(node).strip())]
        if hits:p.append([t,hits,[r.get('rid')for r in node.iter('xref')if r.get('ref-type')=='table']])
    return [a,p]
def name(s):return ' '.join(s.casefold().split())
def summarize(body,entry):
    rows,ps=entry
    tables=list(body.iter('table-wrap'))
    cnt=Counter(rows=len(rows),paras=len(ps),papers=1,with_rows=int(bool(rows)),with_paras=int(bool(ps)))
    paths=defaultdict(list);linked=[]
    for w,r,cs,hits in rows:
        for c in sorted(set(q[0]for q in hits)):
            s=cs[c]
            words=tuple(name(u)for u in ARR.split(s))
            cnt['cells']+=1
            if not all(words):cnt['empty']+=1;continue
            paths[words].append([w,r,c])
            cnt['arity_'+str(len(words))]+=1
    triples={k:v for k,v in paths.items()if len(k)==3 and len(set(k))==3}
    ends=defaultdict(set)
    for a,b,c in triples:ends[a,c].add(b)
    pp=list(body.iter('p'))
    for (a,b,c),spans in sorted(triples.items()):
        fields=dict(chain=[a,b,c],locations=spans,co_paths=sorted(ends[a,c]-{b}),
                    ab=paths.get((a,b),[]),bc=paths.get((b,c),[]),ac=paths.get((a,c),[]))
        keys={tables[w].get('id')for w,r,l in spans}-{None}
        def contains(t):return all(re.search(r'(?<!\w)'+re.escape(z)+r'(?!\w)',t)for z in (a,b,c))
        fields['refs']=[n for n,_,rr in ps if keys.intersection(rr)]
        fields['lex']=[n for n,_,rr in ps if contains(name(text(pp[n])))]
        fields['joint']=sorted(set(fields['refs'])&set(fields['lex']))
        linked.append(fields)
    flags={'candidate':lambda a:True,'rival':lambda a:a['co_paths'],'direct':lambda a:a['ac'],
        'pieces':lambda a:a['ab'] and a['bc'],'triangle':lambda a:a['ab'] and a['bc'] and a['ac'],
        'lex':lambda a:a['lex'],'joint':lambda a:a['joint'],'rival_joint':lambda a:a['joint']and a['co_paths'],
        'rival_lex':lambda a:a['lex']and a['co_paths'],'cited':lambda a:a['refs']}
    for n,fn in flags.items():
        cnt[n]=sum(bool(fn(f)) for f in linked)
        cnt[n+'_docs']=int(cnt[n]>0)
    return cnt,linked
def run(mode):
    report,output=verify()
    totals=Counter();docs={};by=defaultdict(Counter)
    for i,((wave,k,r,p),v)in enumerate(zip(x.docs(),output,strict=True)):
        assert report['inputs'][f'u{i}.xml']==r['source']
        body=ET.parse(p).getroot().find('body')
        raw=rec(body)
        assert raw==v,(wave,k)
        c,links=summarize(body,raw)
        by[wave].update(c);totals.update(c)
        if links:docs[wave+'/'+k]=dict(doi=r['doi'],source=r['source'],chains=links)
    assert totals['papers']==1566
    dst=M/'volume.json'
    out=dict(program=sha(Path(__file__)),launcher=sha(M/'catalogue_job.py'),receipt=sha(M/'volume1/output/receipt.json'),
             qualify=sha(M.parents[1]/'compare_source.py'),totals=dict(totals),by=dict(by),docs=docs)
    if mode=='write':put(dst,out)
    assert read(dst)==out
    print(sha(dst),dict(totals))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1])
