"""Compare the code-only second implementation against all XML positions. Retain cross-checks, not truth labels."""
import sys,re
from pathlib import Path
X=Path(__file__).resolve().parent
G=X.parent/'decisions'
sys.path.insert(0,str(G))
from reference import *
pp=re.compile(r'(?i)p(?:[\s\-]*values?)?\.?')
def check(write):
    home=X/'rows1';log=read(home/'run.json')
    rec=read(home/'output/receipt.json')
    f=home/'output/cues.json'
    assert rec['unchanged'] and rec['exit']==0 and not rec['extra']
    assert rec['source']==sha(home/'cue.py')==log['outputs']['cue.py'] and rec['run']==sha(home/'run.json')
    assert rec['output']==sha(f) and rec['inputs']==log['inputs']
    total=read(f)
    cnt=collections.Counter();cases=[];diff=[];papers=set();okpapers=set()
    for i,(stage,k,r)in enumerate((s,k,v)for s in ['dev','test']for k,v in read(G/s/'private.json').items()):
        p=D/r['path'];assert sha(p)==r['source']==rec['inputs']['u%d.xml'%i]
        assert r['doi']not in papers;papers.add(r['doi'])
        b=ET.parse(p).getroot().find('body');assert b is not None
        out=[]
        accepted={(a['w'],a['row']):a for a in r['table']['rows']}
        for w,t in enumerate(b.iter('table-wrap')):
            tt=[[text(c).strip()for c in tr]for tr in t.iter('tr')]
            if not tt:continue
            pi=[j for j,z in enumerate(tt[0])if pp.fullmatch(z)]
            for j,row in enumerate(tt):
                codes=[[z,*v.span(),v[1],int(bool(sub.match(u[v.end():])))]for z,u in enumerate(row)for v in idrx.finditer(u)]
                if not codes:continue
                ds=[[z,u]for z,u in enumerate(row)if verdict.fullmatch(u)]
                vs=[[z,*v.span(),v[0]]for z,u in enumerate(row)for v in num.finditer(u)]
                links=[z for z,u in enumerate(row)if any(y in u for y in ('→','->','⇒','➔'))]
                tests=[[z,tt[0][z],row[z]]for z in pi]if len(row)==len(tt[0])else []
                out.append([w,j,len(row),codes,ds,vs,links,tests])
                cnt.update(dict(rows=1,codes=len(codes),extensions=sum(z[-1]for z in codes),decisions=len(ds),numbers=len(vs),arrows=len(links),p_cells=len(tests)))
                a=accepted.pop((w,j),None)
                if not a:continue
                cnt['accepted']+=1
                assert len(codes)==len(ds)==1 and (a['h'],a['decision'])==(codes[0][3],ds[0][1])
                if len(tests)!=1 or not re.fullmatch(r'(?:[01]?\.\d+|[01])',tests[0][2]):continue
                pval=float(tests[0][2])
                if not 0<=pval<=1:continue
                cnt['p_number']+=1;okpapers.add(r['doi'])
                if pval==.05:cnt['exact_threshold']+=1
                if (pval<.05)!=(a['y']==1):
                    cases.append(dict(stage=stage,k=k,doi=r['doi'],tid=a['tid'],r=j,code=a['h'],decision=a['decision'],test=tests[0],header=tt[0],row=row))
        assert not accepted
        if out!=total[i]:diff.append([i,k])
    assert i+1==len(total)==1042
    answer=dict(job=sha(Path(__file__)),xml_receipt=sha(home/'output/receipt.json'),rows_file=sha(f),papers=len(papers),mismatches=diff,counts=dict(cnt),p_papers=len(okpapers),p_discrepancies=cases)
    target=X/'rows.json'
    if write:put(target,answer)
    assert read(target)==answer and not diff
    print(sha(target),cnt,len(okpapers),len(cases),len(set(q['doi']for q in cases)))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    check(sys.argv[1]=='write')
