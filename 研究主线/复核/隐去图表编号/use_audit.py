"""Enumerate the registered evidence review, marker transpositions, and visible numbering warnings."""
from check_result import *
from blind import parse,verify_design,collect,text,ALL
from itertools import combinations
def swaps(rows,ps):
    ret=[]
    for a,b in combinations(rows,2):
        if a['p']<0 or a['p']!=b['p'] or len(a['ids'])!=1 or len(b['ids'])!=1 or a['ids']==b['ids']:continue
        if a['matches']!=[1] or b['matches']!=[1]:continue
        old=Counter((v['p'],j)for v in rows for j in v['ids'])
        new=Counter((v['p'],j)for v in rows for j in (a['ids']if v==b else b['ids']if v==a else v['ids']))
        assert old==new
        ret.append(dict(p=a['p'],a=a['i'],b=b['i'],objects=[a['ids'][0],b['ids'][0]],labels=[a['text'],b['text']],text=text(ps[a['p']])))
    return ret
def run():
    assert __debug__
    files=verify_design()
    data=material();gold=read('truth.json');info=read('交叉引用核验.json')
    audit=read('全篇审计/audit.json')
    scores=read('明示计分/result.json')
    records={};exchanges={};warnings=[];changes={}
    for k in ALL:
        root=parse(files[k]);p_all=list(root.find('body').iter('p'))
        _,_,objs,win,start=collect(root)
        idx=read('密封/'+k+'.json');ids=idx['ids'];ob={v.get('id'):v for v in objs}
        a=data['v'+k]
        for field,items in a.items():
            for i,s in enumerate(items):
                for m in re.finditer(r'(?i)\b(?:figure|fig|table)s?\.?\s*\d|\b\d+[.][ivx]+[.][a-z]\b|\b(?:figures?|tables?)\s*[A-Za-z]?\s*[–-]\s*\d',s):
                    warnings.append(dict(doc=k,field=field,item=i,start=m.start(),stop=m.end(),match=m.group(),around=s[max(m.start()-35,0):m.end()+35]))
        rows=audit[k];ms={mark for r,c,mark in info[k]['slots']}
        sub=[e for e in rows if e['i']in ms]
        ex=exchanges[k]=dict(single_full=swaps(rows,p_all),single_window=swaps(sub,p_all),multi=[o['i']for o in rows if len(o['ids'])>1],
                no_p=[o['i']for o in rows if o['p']<0],range_flags=info[k]['range_alert'])
        for row in ex['single_window']:
            row['window']=win.index(p_all[row['p']])
        g=set(map(tuple,gold[k]));rset=groups(g)
        choice={m:list(map(tuple,scores['v'+k][m]['top'][:12])) for m in (T,E,Q)}
        proposed=read('独立阅读/'+k+'/result.json')
        choice['free']=[(v['p'],v['f'])for v in proposed[:12]]
        assert len(set(choice['free']))==len(choice['free'])
        trace=defaultdict(list)
        def first(key,order,pred):
            row=next((e for e in order if pred(e)),None)
            if row is not None:trace[row].append(key)
        for key in [T,Q,'free']:
            first(key+' 首项',choice[key],lambda e:True)
            first(key+' 首个未匹配',choice[key],lambda e:e not in g)
            first(key+' 首个无标号段',choice[key],lambda e:e[0] not in rset)
        # Cover both readings of 三种方法, plus every registered method.
        for keys in [(T,Q,'free'),(T,E,Q),tuple(choice)]:
            found=set().union(*(set(choice[u])for u in keys))
            first(','.join(keys)+' 首个共同漏项',sorted(g),lambda e:e not in found)
        changes[k]={}
        for j,m in ((T,Q),(T,E),(E,Q)):
            for label,delta in [('新增',set(choice[m])-set(choice[j])),('挤出',set(choice[j])-set(choice[m]))]:
                name=j+'→'+m+' '+label
                changes[k][name]=[list(e)for e in sorted(g&delta)]
                for e in sorted(g&delta):trace[e].append(name)
        for m in [T,E,Q]:
            for e in set(choice[m])^set(choice[T]):
                if e in g:assert e in trace
        table=[]
        for (i,j),why in sorted(trace.items()):
            slot=choice['free'].index((i,j)) if (i,j)in choice['free'] else None
            table.append(dict(p=i,f=j,rid=ids[j],why=why,matched=(i,j)in g,marked=sorted(rset.get(i,set())),
                 ranks={h:li.index((i,j))+1 for h,li in choice.items()if (i,j)in li},
                 before=text(win[i-1])if i else None,paragraph=text(win[i]),after=text(win[i+1])if i+1<len(win)else None,
                 caption=text(ob[ids[j]].find('caption')),foot=text(ob[ids[j]].find('table-wrap-foot')),proposed=proposed[slot]if slot is not None else None))
        records[k]=table
        print(k,len(table),len(ex['single_window']),len(ex['single_full']),len(ex['multi']),len(ex['range_flags']))
    print('warnings',warnings)
    writenew('用途位置.json',records);writenew('换位候选.json',exchanges);writenew('残留线索.json',warnings);writenew('新增挤出.json',changes)
if __name__=='__main__':run()
