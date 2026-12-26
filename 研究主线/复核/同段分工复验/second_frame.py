"""Incrementally cross-check the article frame with a different XML engine, opening the key only after predictions."""
import sys,itertools,collections
from xml.etree import ElementTree as ET
from cohort import HERE,read,dump,files,verify,sha
from check_xml import render,risks
from mask import EXCLUDED,OMIT,MARK
import re
def parse(path,r,open_key):
    root=ET.parse(path).getroot()
    assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').lower()==r['doi']
    if root.get('article-type')!='research-article':return 'type',None
    if root.get('{http://www.w3.org/XML/1998/namespace}lang','en')not in ('en','eng','en-US','en-GB'):return 'xml_language',None
    body=root.find('body')
    parent={v:t for t in body.iter()for v in t}
    def anc(t):
        while t in parent:
            t=parent[t];yield t.tag
    objs=[t for t in body.iter() if t.tag in ('fig','table-wrap') and not set(anc(t))&{'fig','table-wrap','app','app-group','supplementary-material'}]
    assert len(objs)==r['m']
    if len(objs)<4 or len(objs)>25:return 'size',None
    cap=[render(o.find('caption'),'f')[0] if o.find('caption')is not None else '' for o in objs]
    if not all(re.search('[A-Za-z0-9]',s)for s in cap):return 'caption',None
    ids=[o.get('id')for o in objs]
    assert len(set(ids))==len(ids)
    slots=[];paras=[];marks=[];evidence=[];parents=[];kept=set();pairs=0
    ps=[t for t in body.iter('p') if parent[t].tag in ('sec','body') and not EXCLUDED.intersection(anc(t))]
    for pos,p in enumerate(ps):
        s,ms=render(p,'p')
        if not ms:continue
        n=len(paras);paras.append(s);parents.append(pos)
        parts=s.split(MARK);assert len(parts)==len(ms)+1
        unsafe=bool(risks(s));js=[]
        for i,x in enumerate(ms):
            targets=list(dict.fromkeys(x.get('rid','').split()))
            j=ids.index(targets[0]) if len(targets)==1 and targets[0]in ids else -1
            kind=x.attrib['ref-type']
            if j!=-1 and objs[j].tag!={'fig':'fig','table':'table-wrap'}[kind]:j=-1
            js.append(j)
            at=sum(len(re.findall('[A-Za-z0-9]+',u))for u in parts[:i+1])
            slots.append(dict(p=n,j=j,risk=unsafe,kind=kind,at=at))
            marks.append(dict(target=targets,label=''.join(x.itertext()),char=len(MARK.join(parts[:i+1]))))
            kept.add(x)
        if not unsafe:
            for i,j in itertools.combinations(range(len(ms)),2):
                if js[i]<0 or js[j]<0 or js[i]==js[j]:continue
                if len(re.findall('[A-Za-z0-9]+',' '.join(parts[i+1:j+1])))>=8:pairs+=1
        if open_key:evidence.append(dict(p=n,orig=pos,text=''.join(p.itertext()),visible=s,targets=[x.get('rid')for x in ms]))
    if not slots:return 'no_reference',None
    assert (len(paras),len(slots),pairs)==(r['p'],r['slots'],r['pair_count'])
    if not pairs:return 'no_pair',None
    if not open_key:return 'eligible',None
    allrefs=[x for x in body.iter('xref')if x.get('ref-type')in ('table','fig')]
    exc=collections.Counter(next((v for v in anc(x)if v in OMIT|EXCLUDED),'other_parent')for x in allrefs if x not in kept)
    assert len(slots)+sum(exc.values())==len(allrefs)
    return 'eligible',dict(captions=cap,slots=slots,paragraphs=paras,labels=marks,parents=parents,ids=ids,evidence=evidence,excluded=exc)
def run(open_key):
    for f in ['筛选前','取材封存','前两类补取封存','后三类补取封存']:verify(HERE/(f+'.json'))
    if open_key:
        verify(HERE/'提议齐备.json')
        address=read(HERE/'地址.json');answers=read(HERE/'answers.json')
    cf=read(HERE/'资格.json');records=cf['records'];t,paths=files()
    count=collections.Counter();take=[];audit={};evidence={}
    for k,v in t.items():
        r=records[k]
        if v['reason']:
            assert v['reason']==r['reason']
            continue
        reason,info=parse(paths[k],r,open_key and r['reason']=='in')
        if reason=='eligible':
            count[k[0]]+=1
            reason='in' if count[k[0]]<=8 else 'capacity'
        assert r['reason']==reason,k
        if reason!='in':continue
        take.append(k)
        if not open_key:continue
        a=address[k];order=a['order'];m=len(order)
        assert sorted(order)==list(range(r['m']))
        view=read(HERE/'盲包'/(k+'.json'))
        ids=[info['ids'][i]for i in order]
        assert a['parents']==info['parents'] and a['ids']==ids and a['labels']==info['labels']
        assert view['p']==info['paragraphs']and view['f']==[info['captions'][j]for j in order]
        rows=[dict(x,j=order.index(x['j'])if x['j']>=0 else -1)for x in info['slots']]
        assert dict(m=m,slots=rows)==answers[k]
        assert a['caprisk']==[i for i,s in enumerate(view['f'])if risks(s)]
        audit[k]=dict(path=paths[k].relative_to(HERE).as_posix(),sha=sha(paths[k]),excluded=info['excluded'],p=len(view['p']),n=len(rows),invalid=sum(x['j']<0 for x in rows),objects=m)
        evidence[k]=dict(paragraphs=info['evidence'],objects=[dict(id=i,caption=s)for i,s in zip(ids,view['f'],strict=True)])
    assert take==cf['selected']
    result=dict(n=len(paths),considered=count,selected=take,primary=sum(records[k]['pair_count']for k in take))
    dump('结构复核.json',result,(HERE/'结构复核.json').exists())
    print(len(t),len(paths),count,len(take),result['primary'])
    if open_key:
        assert take==list(answers)==list(address)
        for name,z in [('原件范围',audit),('原件逐处',evidence)]:dump(name+'.json',z,(HERE/(name+'.json')).exists())
        print([sum(x[a]for x in audit.values())for a in ['p','n','objects','invalid']],sum(sum(x['excluded'].values())for x in audit.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['--screen'],['--open'])
    run(sys.argv[1]=='--open')
