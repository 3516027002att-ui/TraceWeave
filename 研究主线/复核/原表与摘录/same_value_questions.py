"""Counterfactual development controls, never inputs to the registered run.
Test identical questions against shared and distinct prior reports."""
from pathlib import Path
import sys,re,json,tempfile
from statistics import median
from collections import Counter,defaultdict
from itertools import product
from anchor_order import FORK,field_frame
from move_reports import changed,append_text,replace_content,digest
from pack import article,origin,document,packet,et,words
from dispatch import read,write,verify,sha

MISSING = {
 'b03': ('T2R20',2,'0.612','[point estimate between 0.60 and 0.64]'),
 'c06': ('T4R26',8,'-$0.31 CI: -$0.26, -$0.35','[point estimate between -0.39 and -0.25]'),
 'd05': ('A1',None,'in terms of intrinsic motivation, the mean value of the post-test was 3.58, with a SD of 0.94',
                   'in terms of intrinsic motivation, the mean value of the post-test was above 3.50, with a SD of 0.94')
}


def coarsen(k,tree,d):
    if k not in MISSING:return
    loc,col,old,new=MISSING[k]
    if col is None:
        el,=[p for p in tree.findall('front/article-meta/abstract/p') if old in words(p)]
        assert words(el).count(old)==1
        replace_content(el,words(el).replace(old,new))
    else:
        t,i=loc.split('R')
        row=d['tables'][t]['rows'][int(i)-1]
        ix,=[j for j,c in enumerate(row) if c[0]==col and c[-1]==old]
        tbl,=[a for a in tree.find('body').iter('table-wrap') if a.get('id')==d['tables'][t]['id']]
        el=[a for a in list(tbl.iter('tr'))[int(i)-1] if a.tag in ('th','td')][ix]
        assert words(el)==old
        replace_content(el,new)


def majority(records,ask,observed):
    freq=defaultdict(Counter)
    for r in records:
        freq[tuple(r[x] for x in observed)][r[ask]]+=1
    return sum(max(x.values())for x in freq.values())


def run(work):
    verify('原件后.json')
    verify('阅读前.json')
    keys=read('核验键.json')
    fixed=read('定长换位.json')['details']
    result=[]; audit={}
    lengths={k:[len(t)for t in v[1:3]]for k,v in FORK.items()}
    for k,(key,a,b,val,loc,col,other,col2) in FORK.items():
        mid=median(e for j in lengths if j!=k for e in lengths[j])
        assert abs(len(a)-mid)<abs(len(b)-mid)
        q,=[q for q in keys[k] if q['id']==key]
        d=article(k)
        allrows=list(d['full'])
        assert (allrows.index(other)<allrows.index(q['p']))==(k in ('b03','c06'))
        if k in MISSING:assert allrows.index(MISSING[k][0])<allrows.index(q['p'])
        audit[k]=dict(names=[a,b],lengths=lengths[k],median_other_six=mid,
                      value=val,cutoff=q['p'],rows=[loc,other],edits=MISSING.get(k),cases=[])
        for prior in ([0,1] if k in MISSING else [0]):
            frames=set(); bags=set()
            for v in fixed[k]['matched']:
                tree=et.parse(str(origin(k)),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
                p,z,end,changes=changed(k,d,tree)
                if not prior:coarsen(k,tree,d)
                m0,m1=v['claims']
                append_text(p,[m0]);append_text(z,[m1])
                file=work/(k+'.xml')
                tree.write(str(file),encoding='utf8')
                now=document(file,main=True)
                assert packet(now,'short')==packet(d,'short') and now['refs']==d['refs']
                assert list(now['full'])==allrows
                raw=packet(now,'full')
                frames.add(digest(repr(field_frame(raw.decode())).encode()))
                bags.add(digest('\n'.join(sorted(raw.decode().split())).encode()))
                f=now['full']
                if prior or k not in MISSING:assert digest(raw)==v['digest']
                if k in MISSING:
                    addr,_,old,new=MISSING[k]
                    assert (old in f[addr])==bool(prior) and (new in f[addr])!=bool(prior)
                for msg,addr in [(m0,'A1'),(m1,end)]:assert f[addr].endswith(msg)
                # Resolve by parsing the message, not by reading its generated answer field.
                s,ref=re.fullmatch(r'Consider (.*?) together\. The (former|latter) was '+re.escape(val)+r'\.',m0).groups()
                pair=s.split(' and ')
                assert set(pair)=={a,b}
                pointer=int(ref=='latter')
                picked=pair[pointer]
                guess=abs(len(pair[pointer])-mid)<abs(len(pair[1-pointer])-mid)
                assert guess==(picked==a)==(v['earlier']=='Y')
                idx=len(result)
                for role,phrase in enumerate((a,b)):
                    result.append(dict(doc=k,prior=prior,version=digest(raw),order=int(pair[0]!=a),
                            pointer=pointer,role=role,refers=int(phrase==picked),
                            reported=int(phrase==picked or (prior and role==1)),
                            shortcut=int(guess)))
                assert result[idx]['refers']+result[idx+1]['refers']==1
                assert result[idx]['reported']+result[idx+1]['reported']==1+int(prior and picked==a)
                audit[k]['cases'].append(dict(raw=digest(raw),abstract=m0,last=m1,prior=prior,
                                item_answers=[r['reported']for r in result[-2:]],mentions=[r['refers'] for r in result[-2:]]))
            assert len(frames)==len(bags)==1
    out={}
    for name,filt in [('withdrawn',lambda r:not r['prior']),('retained',lambda r:r['prior']),('all',lambda r:True)]:
        sample=[r for r in result if filt(r)]
        columns={'whole_article_only':['version'],'question_only':['doc','role'],
                 'omit_order':['doc','prior','role','pointer'],
                 'omit_pointer':['doc','prior','role','order'],
                 'omit_prior':['doc','role','order','pointer'],
                 'joint':['doc','role','prior','order','pointer']}
        out[name]=dict(n=len(sample),distinct_articles=len({r['version']for r in sample}),
                   best={topic:{nm:majority(sample,topic,xs)for nm,xs in columns.items()} for topic in ('refers','reported')},
                   by_reference_only=sum(r['refers']==r['reported']for r in sample),
                   posthoc_length=sum(r['shortcut']==r['reported']for r in sample))
    assert out['withdrawn']['n']==32 and out['retained']['n']==24
    assert out['withdrawn']['best']['reported']['whole_article_only']==16
    assert out['withdrawn']['posthoc_length']==16
    assert out['all']['by_reference_only']==50
    return dict(counts=out,details=audit)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--dry'])
    with tempfile.TemporaryDirectory(prefix='roles_') as work:
        report=run(Path(work))
    f=Path('双问换位.json')
    print(report['counts'])
    if sys.argv[1:]==['--make']:write(f,report)
    if sys.argv[1:]!=['--dry']:assert read(f)==json.loads(json.dumps(report))
