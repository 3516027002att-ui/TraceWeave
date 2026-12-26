"""Use repeated vertical lines and re-extract the headings to audit a separate horizontal-line proposal.
This is a check of the printed entries; the table is not a second climate observation."""
from prepare_table import HERE, sha, DIG, read, build, pymupdf, re, unicodedata, json, argparse, Path
from collections import Counter,defaultdict
def norm(t):
    return ' '.join(unicodedata.normalize("NFKC",t).split())


def figure_names(src):
    with pymupdf.open(src/'WGI.pdf') as d:
        s=norm(d[9].get_text()).split('reference regions:')[1]
    names=defaultdict(set)
    for m in re.finditer(r'\b([A-Z]{2,4}) \(([^,)]+)',s):
        names[m.group(1)].add(m.group(2))
    assert len(names)==45 and all(len(x)==1 for x in names.values()),names
    return {next(iter(s)):k for k,s in names.items()}


def table(src):
    for nm in ['抽表封存','开表前','抽取前','分级前']:
        for f,h in read(HERE/(nm+'.json'))['files'].items(): assert sha(HERE/f)==h,f
    assert sha(src/'WGI.pdf')==DIG['WGI']
    g=read(HERE/'抽表'/'grid.json')
    data=build(src)
    allrows=[];header={};summary=[];used=set()
    for num,comp in data.items():
        words=comp['words']
        x=lambda i:(words[i][2][0]+words[i][2][2])/2
        y=lambda i:(words[i][2][1]+words[i][2][3])/2
        w=lambda i:words[i][1]
        rng=range(len(words))
        lines=comp['lines']
        # Repeated vertical strokes inside the table distinguish section labels and records.
        intervals=defaultdict(set)
        for a,b,c,d in lines:
            if abs(a-c)<.02 and d-b>10:
                intervals[round(b,1),round(d,1)].add(round(a,1))
        count=30 if num!='96' else 6
        spans=sorted((k,sorted(vals)) for k,vals in intervals.items() if len(vals)>=count and k[1]-k[0]<65)
        assert spans,(num,{k:len(t) for k,t in intervals.items()})
        left=[a for (a,b),vals in intervals.items() if len(vals)>=count-1 and b-a>=65]
        assert left,(num,intervals.keys())
        upper=min(left)
        cuts=sorted(a for a in set.intersection(*(set(v) for k,v in spans)))
        assert len(cuts)==count+2,(num,cuts)
        centers=[(a+b)/2 for a,b in zip(cuts[1:],cuts[2:])]
        def col(i):
            return min(range(count),key=lambda h:abs(centers[h]-x(i)))
        head=[i for i in rng if upper<y(i)<spans[0][0][0]-13 and cuts[1]<x(i)<cuts[-1]]
        columns=[' '.join(w(i) for i in head if col(i)==j) for j in range(count)]
        assert all(columns),(num,columns)
        if count in header:assert header[count]==columns,(num,columns,header[count])
        else:header[count]=columns
        found=[r for r in g['rows'] if r['page']==int(num)]
        assert len(spans)==len(found),(num,len(spans),len(found))
        for ((a,b),vals),r in zip(spans,found,strict=True):
            assert abs(r['top']-a)<.29 and abs(r['bottom']-b)<.29,(num,a,b,r)
            ids=[i for i in rng if a<y(i)<b and cuts[0]<x(i)<cuts[-1]]
            label=[i for i in ids if x(i)<cuts[1]]
            assert label and label==r['label'],(num,label,r['label'])
            vals=['']*count
            for j,t in enumerate(centers):
                members=[i for i in ids if x(i)>cuts[1] and col(i)==j]
                assert set(members)==set(r['cells'][j]) and len(members)==len(r['cells'][j]),(num,j,members,r)
                assert all(cuts[j+1]<x(i)<cuts[j+2] for i in members)
                vals[j]=''.join(w(i) for i in sorted(members,key=x))
                assert re.fullmatch(r'[↗↘*0-9.,]*',vals[j])
            assert not any((num,i) in used for i in ids)
            used.update((num,i) for i in ids)
            allrows.append(dict(page=int(num),top=r['top'],name=' '.join(w(i) for i in label),values=vals))
        # All arrow-like words in the original page except the two repeated legend examples.
        remain=[i for i in rng if ('↗' in w(i) or '↘' in w(i)) and (num,i) not in used]
        assert sorted(w(i) for i in remain)==['↗','↘'] and all(y(i)>spans[-1][0][1] for i in remain)
        summary.append(dict(page=int(num),rows=len(spans),cells=len(spans)*count,arrows=sum(('↗' in w(i) or '↘' in w(i)) and (num,i) in used for i in rng)))
    assert len({t['name'] for t in allrows})==len(allrows)
    assert [header[30][j-1] for j in [1,2,4,7,11,26]]==['Mean air temperature','Extreme heat','Frost','Heavy precipitation and pluvial flood','Agricultural and ecological drought','Marine heatwave'],header[30]
    with pymupdf.open(src/'WGI_TS.pdf') as d:
        section=norm(d[87].get_text())
        assert 'summarizes multiple lines of evidence' in section
        summary90=norm(d[89].get_text())
        for term in ['North Africa is not an AR6 WGI reference region','Arrows indicate medium to high confidence trends derived from observations','The colours represent their projected aggregate characteristic changes','asterisks indicate medium and high confidence in attribution']:
            assert term in summary90
        for n in range(90,97):
            legend=norm(d[n-1].get_text())
            for phrase in ('Past upward trend','Past downward trend','Key for attribution evidence','Key for level of confidence in future changes'):
                assert phrase in legend,(n,phrase)
        assert 'Central and South America (projections)' in norm(d[96].get_text())
    names=figure_names(src)
    # Distinguish literal name matches, spelling aliases and uncertain alignment.
    aliases={'Greenland and Iceland':'Greenland/Iceland','Pacific':'Pacific Small Islands','North Central America':'Northern Central America'}
    fig=read(HERE.parent/'气候图例'/'核对.json')['WGI']['cells']
    assert set(names.values())=={i[2:] for i in fig}
    extra=[];strict=[];details=[];compare=[];seen=set()
    for row in allrows:
        name=row['name']
        if name not in names:
            extra.append(name)
        k=names.get(aliases.get(name,name))
        if not k:continue
        assert k not in seen
        seen.add(k)
        if name in names:strict.append(k)
        else:details.append([name,k])
        for j,p in zip([2,7,11],'abc'):
            val=row['values'][j-1]
            glyph='+' if '↗' in val else '-' if '↘' in val else '?'
            stars=val.count('*')
            cell=fig[p+'/'+k]
            direction=cell['color'] if cell['color'] in ('+','-') else '?'
            points=int(cell['mark']) if cell['mark'] in ('2','3') else 0
            compare.append(dict(panel=p,name=k,exact=name in names,table=[glyph,stars],figure=[direction,points],page=row['page'],field=j,raw=val))
    [ssa]=[r for r in allrows if r['name']=='Southern South America']
    assert [ssa['values'][i-1] for i in (1,2,4,7,11,26)]==['↗','','↘','','','↗']
    counts={}
    for tag in ('strict','aliases'):
        counts[tag]={}
        for p in 'abc':
            subset=[r for r in compare if r['panel']==p and (r['exact'] or tag=='aliases')]
            counts[tag][p]=dict(n=len(subset),direction=[r['name'] for r in subset if r['table'][0]!=r['figure'][0]],attribution=[r['name'] for r in subset if r['table'][1]!=r['figure'][1]])
    print(summary,'tokens',len(used),'extra',extra,'alias',details,'missing',set(names.values())-seen)
    print(counts,'SSA',ssa)
    return dict(header={str(k):v for k,v in header.items()},rows=allrows,summary=summary,words=len(used),figureNames=names,strict=strict,aliases=details,extra=extra,unused=sorted(set(names.values())-seen),comparison=compare,counts=counts)


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    a.add_argument('src',type=Path)
    group=a.add_mutually_exclusive_group()
    group.add_argument('--out',type=Path);group.add_argument('--check',type=Path)
    args=a.parse_args(); obj=table(args.src)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert obj==read(args.check)
