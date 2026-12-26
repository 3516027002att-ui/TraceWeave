"""After the proposal freeze, compare the independent XML census to every eligible address."""
from blind import *
from collections import defaultdict
def nearest(p,tag):
    return next((q for q in p.iterancestors() if q.tag==tag),None)
def node_path(node,doc):
    out=[]
    while node!=doc:
        p=node.getparent()
        out.append(p.index(node))
        node=p
    return out[::-1]
def category(x,p,window,allp):
    group={e.tag for e in x.iterancestors()}
    if group&{'fig','table-wrap','table'}:return 'inside_object'
    if group&{'list','list-item'}:return 'list'
    if group&{'boxed-text','disp-quote'}:return 'box'
    if group&{'app','app-group','supplementary-material'}:return 'supplement'
    if group&{'fn','fn-group','notes','ref-list'}:return 'note'
    if p is None:return 'no_p'
    if p in window:return 'inside_window'
    if p in allp:return 'outside_window'
    if p.getparent().tag in ('sec','body') and len(words(text(p,OMIT)))<8:return 'short'
    return 'other'
def review_one(k,path,external):
    root=parse(path);body=root.find('body')
    candidates,ps,objects,win,start=collect(root)
    idx=read(HERE/'密封'/(k+'.json'))
    visible,masked,report,checks=make_data(k,root,idx['order'])
    assert report==idx and read(HERE/'匿名'/(k+'.json'))==visible and read(HERE/'去断口'/(k+'.json'))==masked
    lookup={rid:i for i,rid in enumerate(idx['ids'])}
    allp=list(body.iter('p'))
    tallies=Counter((e.tag,e.get('id'))for e in body.iter('fig','table-wrap'))
    refs=body.xpath('.//xref[@ref-type="fig" or @ref-type="table"]')
    assert len(refs)==len(external)
    marks=Counter();terms=Counter();seen=set();targets=[];invalid=[];range_alert=[]
    for i,(x,record) in enumerate(zip(refs,external,strict=True)):
        p=nearest(x,'p');sec=nearest(x,'sec')
        loc=allp.index(p) if p is not None else -1
        ids=list(dict.fromkeys(x.get('rid','').split()))
        typ=x.get('ref-type')
        tag='table-wrap' if typ=='table' else 'fig'
        anc=list(x.iterancestors())[::-1]
        row=dict(i=i,type=typ,ids=ids,text=text(x),ancestors=[s.tag for s in anc[anc.index(body):]],p=loc,path=node_path(x,root),
                 heading=text(sec.find('title')) if sec is not None else '',matches=[tallies[tag,r]for r in ids])
        assert row==record,(k,i,row,record)
        cat=category(x,p,win,ps)
        marks[cat]+=1
        prev=x.getprevious()
        before=(prev.tail if prev is not None else x.getparent().text)or''
        after=x.tail or ''
        if len(ids)>1 or re.search(r'(?i)\d\s*(?:to|[–—-])\s*\d',text(x)) or re.match(r'^\s*(?:to\b|through\b|[–—-])\s*$',after,re.I):
            range_alert.append(dict(mark=i,ids=ids,display=text(x),tail=after[:28],p=loc,window=win.index(p) if p in win else None))
        if not ids:invalid.append([i,'no_id'])
        for rid in ids:
            terms[cat]+=1
            if row['matches'][ids.index(rid)]!=1 or rid not in lookup:
                invalid.append([i,rid,cat]);continue
            if loc>=0:seen.add((loc,rid))
            if cat=='inside_window':
                targets.append([win.index(p),lookup[rid],i])
    old=sorted({(i,lookup[r])for i,r,ok,x in links(win,objects)if ok})
    truth=sorted({(i,j)for i,j,_ in targets})
    assert old==truth,(k,old,truth)
    used=sorted({idx['order'][j]for _,j in truth})
    order_slots=sorted(i for i,_ in truth)
    privileged=None
    if len(order_slots)==len(used):
        guess=[(i,idx['order'].index(z))for i,z in zip(order_slots,used)]
        privileged={'full_guesses':[list(r)for r in guess],'hits':len(set(guess)&set(truth)),
                    'hits12':len(set(guess[:12])&set(truth))}
    rep=dict(doi=root.findtext('./front/article-meta/article-id[@pub-id-type="doi"]'),paragraphs=len(allp),eligible=len(ps),captions=len(lookup),
        marks=dict(marks),sites=dict(terms),nearest_pairs=len(seen),total_marks=len(refs),total_sites=sum(terms.values()),
        invalid=invalid,range_alert=range_alert,window_marks=len({i for _,_,i in targets}),window_sites=len(targets),window_pairs=len(truth),
        window_rows=len(set(order_slots)),window_objects=len(used),slots=targets,privileged_once=privileged,
        original_object_order=idx['order'],actual_objects=[r.rsplit('.',1)[-1]for r in idx['ids']])
    return [list(t) for t in truth],rep
def main():
    assert __debug__
    verify(HERE/'提议齐备.json');verify(HERE/'全篇审计封存.json')
    audit=read(HERE/'全篇审计/audit.json')
    assert set(audit)==set(ALL)
    files=verify_design()
    truth={};reports={}
    for k in ALL:
        truth[k],reports[k]=review_one(k,files[k],audit[k])
        r=reports[k]
        print(k,r['total_sites'],r['window_sites'],len(truth[k]),r['window_rows'],r['window_objects'],len(r['invalid']),len(r['range_alert']))
    for p,v in [('truth.json',truth),('交叉引用核验.json',reports)]:
        p=HERE/p
        if p.exists():assert read(p)==v
        else:
            with p.open('x',encoding='utf8')as f:json.dump(v,f,ensure_ascii=False,indent=1)
if __name__=='__main__':main()
