"""Study side only. Printer positions in rendered contiguous XML, not model inputs."""
from pathlib import Path
import sys,re,json
J=Path(__file__).resolve().parent
X=J.parents[1];S=X.parent;L=S/'long'
sys.path[:0]=[str(X),str(S)]
import graphs as g
from decimal import Decimal
from graphs import sha,read,put,text
def build():
    d=S/'decisions/test'
    assert sha(d/'private.json')==read(d/'plan.json')['graph']
    doc=read(d/'private.json')['n110'];fp=g.D/doc['path']
    assert sha(fp)==doc['source'] and doc['doi']=='10.1371/journal.pone.0288530'
    body=g.ET.parse(fp).getroot().find('body')
    raw,pos=g.old.ranges(body)
    raw2,para,tabs,_=g.extract(body)
    assert raw==raw2
    lo,hi=pos[45][0],pos[59][1]
    s=raw[lo:hi]
    blocks={str(p):[a-lo,b-lo]for p,(a,b)in pos.items() if lo<=a<b<=hi}
    def span(p,a,b,check):
        a+=pos[p][0]-lo;b+=pos[p][0]-lo
        assert s[a:b]==check,(a,b,s[a:b],check)
        return [a,b]
    rows={}
    for i in (3,4):
        w=list(body.iter('table-wrap'))[i]
        tab=tabs[w.get('id')];cells={(r,c):[a-lo,b-lo]for a,b,r,c in tab['cells']}
        tr=list(w.iter('tr'))
        assert [text(c).strip() for c in tr[0]][-5:]==['Path coefficient','Stdev','t (p)','BCa 95% CI','Decision']
        assert tr[0][-6].get('colspan')=='2'
        for j,row in enumerate(tr):
            if i==4 and j in (1,10):
                group='low'if j==1 else 'above'
                assert row[0].get('rowspan')=='9'and text(row[0]).strip()==('Low-FES' if j==1 else 'Above-average FES')
            if i==3:group='all'
            if not re.fullmatch(r'H[1-7]',text(row[0]).strip()):continue
            data=[text(c).strip()for c in row];h=data[0]
            assert len(data)==7 and data[-1] in ('Supported','Not supported')
            assert all(s[slice(*cells[j,k])].strip()==v for k,v in enumerate(data))
            name=group+'/'+h
            assert name not in rows
            rows[name]=dict(w=i,row=j,h=h,group=group,path=data[1],beta=data[2],verdict=data[6],
                            printed=[cells[j,k]for k in range(7)],span=[cells[j,0][0],cells[j,6][1]])
    assert len(rows)==21
    for h in range(1,8):
        z=[rows[k+'/H'+str(h)]for k in ['all','low','above']]
        assert len({r['path']for r in z})==len({r['verdict']for r in z})==1
        assert Decimal(z[1]['beta'])<Decimal(z[2]['beta'])if h!=2 else Decimal(z[1]['beta'])>Decimal(z[2]['beta'])
    tests=[]
    for p,a,word,options,mode in [(49,344,'more',[[1],[3],[4],[6],[7]],'overview'),
                (57,166,'greater',[[4],[7]],'route_unspecified'),
                (57,237,'greater',[[1,3]],'joint'),
                (57,433,'weaker',[[5]],'direct_component'),
                (59,784,'more',[[4],[7]],'route_unspecified'),
                (59,829,'less',[[5]],'direct_compatible')]:
        ref=span(p,a,a+len(word),word)
        end=s.index('.',ref[1])+1
        start=max(s.rfind('.',0,ref[0])+1,blocks[str(p)][0])
        while s[start].isspace():start+=1
        tests.append(dict(p=p,anchor=ref,sentence=[start,end],mode=mode,
                          admissible=[['H'+str(v)for v in opt]for opt in options],predicate='low coefficient < above coefficient'))
    rec=span(59,911,916,'Hence')
    assert 'economic status should be considered' in s[rec[1]:]
    targets=dict(doi=doc['doi'],source=doc['source'],bounds=[lo,hi],paragraphs=blocks,rows=rows,
                 tests=tests,reuse=[tests[-1]['sentence'],[rec[0],len(s)]])
    return targets,s
def pins():
    files=[J/'design.md',J/'weave.py',S/'corpus.py',S/'source_audit.py',S/'pool.py',S/'operations.md',
           S/'calibration.json',L/'reader.py',L/'run.py',L/'forward.md',L/'render.py',L/'short_ok.json',L/'dev/long_ok.json']
    return {f.relative_to(S).as_posix():sha(f) for f in files}
def freeze(write):
    d,s=build();h=g.sha_text(s);private=J/'private.json';f=J/(h+'.txt')
    tk=g.tokenizers()
    nums={k:len(tk[k].encode(s,add_special_tokens=False).ids)for k in ('qwen','dec')}
    assert nums['qwen']==nums['dec']and max(nums.values())<16384
    if write:
        put(private,d)
        with f.open('xb')as u:u.write(s.encode())
    assert sha(f)==h and read(private)==d
    lock=dict(source=d['source'],private=sha(private),text=h,tokens=nums,models={m:g.MODELS[m] for m in nums},pins=pins())
    if write:put(J/'plan.json',dict(utc=g.now(),lock=lock))
    assert read(J/'plan.json')['lock']==lock
    print(sha(J/'plan.json'),h,nums)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    freeze(sys.argv[1]=='write')
