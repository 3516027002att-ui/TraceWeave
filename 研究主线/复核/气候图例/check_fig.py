"""Read two original PDF drawings by the labels, validate visible patches, join only afterwards.
Numbers in the data are zero-based PyMuPDF word/path offsets. PDF pages are one-based.
"""
from pathlib import Path
import argparse, itertools, re, sys, os, unicodedata, math
from collections import Counter, defaultdict
import numpy as np
from prepare_fig import HERE, DIG, sha, read, raw, pymupdf, hashlib, json
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
sys.path.insert(0,str(HERE.parent))
from four_readers import FOLDERS
KINDS=['+','-','striped','grey']
PANELS='abc'


def xy(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def rgb(c):
    return tuple(round(255*k) for k in c) if c else ()


def pixel(dl,x,y,unit):
    # Local coordinates are normalized to the width of an outline.
    # Read actual pixels independently of the path IDs or assigned fill.
    s=12
    box=pymupdf.Rect(x-.4*unit,y-.42*unit,x+.4*unit,y+.34*unit)
    pix=dl.get_pixmap(matrix=pymupdf.Matrix(s,s),clip=box,alpha=False)
    a=np.frombuffer(pix.samples,dtype=np.uint8).reshape((pix.height,pix.width,3))
    xs=((np.arange(pix.width)+pix.x+.5)/s-x)/unit
    ys=((np.arange(pix.height)+pix.y+.5)/s-y)/unit
    b=a[(ys>-.40)&(ys<-.265)][:,np.abs(xs)<.19]
    m=np.median(b,axis=(0,1)).round().astype(int)
    if m.min()>226:
        assert b.max()>252 and 224<b.min()<247,(x,y,m,b.min(),b.max())
        m=[]
    # Count distinct dark runs through the mark. A hollow ring has a white middle.
    band=a[(ys>.19)&(ys<.205)]
    ink=(band.max(axis=2)<100).any(axis=0)
    runs=np.diff(np.pad(ink.astype(int),1))
    edges=list(zip(xs[runs[:-1]==1],xs[runs[1:]==-1],strict=True))
    assert edges,(x,y,edges)
    if len(edges)==2 and min(v-u for u,v in edges)<.04:
        assert band[:,np.abs(xs)<.03].min()>245 and edges[0][1]<0<edges[1][0],(x,y,edges)
        code='open'
    else:
        assert 1<=len(edges)<=3 and all(.075<v-u<.13 for u,v in edges),(x,y,edges)
        code=str(len(edges))
    return tuple(map(int,m)),code


def caption(s,tk):
    s=' '.join(unicodedata.normalize('NFKC',s).replace(chr(7),' ').split())
    start=s.index('The IPCC AR6 WGI inhabited')
    end=s.index('increases in marine heatwaves.',start)+len('increases in marine heatwaves.')
    text=s[start:end]
    enc=tk.encode(s, add_special_tokens=False)
    assert tk.decode(enc.ids,skip_special_tokens=False)==s
    keys=['region as a whole','1950s to the present','might differ','Striped hexagons',
          'grey hexagons','at least medium confidence','human influence','three dots',
          'two dots','one dot','single, filled dot','limited agreement','empty dot','limited evidence',
          'Panel (a)','Red hexagons','Panel (b)','Green hexagons','Panel (c)','Yellow hexagons',
          'green hexagons','observed increase','observed decrease','Table TS.5','Southern South America',
          'only','does not display','in this figure','but','increases in mean temperature',
          'decreases in frost','increases in marine heatwaves']
    marks={}
    for k in keys:
        out=[]
        for match in re.finditer(r'(?<!\w)'+re.escape(k)+r'(?!\w)',text):
            a,b=match.start()+start,match.end()+start
            src=[j for j,(u,v) in enumerate(enc.offsets) if a<v and u<b]
            out.append(dict(chars=[a,b],tokens=[min(src),max(src)+1],ids=enc.ids[min(src):max(src)+1]))
        assert out,k
        marks[k]=out
    return dict(sha=hashlib.sha256(s.encode()).hexdigest(),length=len(enc.ids),marks=marks)


def extract(pdf,pg,tk):
    assert sha(pdf)==DIG[pdf.stem]
    with pymupdf.open(pdf) as doc:
        page=doc[pg-1]
        cap=caption(doc[pg].get_text(),tk)
        words=page.get_text('words')
        paths=page.get_drawings()
        dl=page.get_displaylist()
        def marked(w):
            [idx]=[i for i,p in enumerate(words) if p[4]==w]
            return idx
        headings=[xy(words[marked('('+p+')')]) for p in PANELS]
        limit=xy(words[marked('Each')])[1]
        # Read panel titles and the four legend swatches in each panel, using their printed counts.
        def panel(y):
            return [p for p,(_,start) in zip(PANELS,headings) if start<y][-1]
        nums=[i for i,w in enumerate(words) if re.fullmatch(r'\(\d+\)',w[4]) and headings[0][1]<xy(w)[1]<limit and xy(w)[0]<headings[0][0]+12]
        nums.sort(key=lambda i: xy(words[i])[1])
        assert len(nums)==12,nums
        outlines={i:d['rect'] for i,d in enumerate(paths) if d['color'] and len(d['items'])==6 and all(it[0]=='l' for it in d['items'])}
        legends={}; lookup=defaultdict(dict)
        for j,i in enumerate(nums):
            w=words[i]; x,y=xy(w); p=panel(y)
            [index]=[a for a,b in outlines.items() if xy(b)[0]<w[0] and abs(xy(b)[1]-y)<2]
            color=rgb(paths[index]['fill'])
            k=KINDS[j%4]
            assert color not in lookup[p] and (not color)==(k=='striped')
            lookup[p][color]=k
            legends[p+k]=dict(word=i,count=int(w[4][1:-1]),path=index,rgb=list(color))
        cells={}
        for i,w in enumerate(words):
            u,v=xy(w)
            if not (u>headings[0][0] and headings[0][1]<v<limit and re.fullmatch(r'[A-Z]{2,5}',w[4])):
                continue
            p=panel(v)
            h=[a for a,b in outlines.items() if abs(xy(b)[0]-u)<.12*b.width and 0<xy(b)[1]-v<.23*b.width]
            if not h and u>page.rect.width*.95 and w[4]=='TS':
                assert pdf.stem=='WGI_TS' and i==3
                continue
            assert h,(i,w)
            a=max(h,key=lambda a:paths[a]['seqno'])
            x,y=xy(outlines[a]); unit=outlines[a].width
            assert all(max(abs(a-b) for a,b in zip(outlines[h[0]],outlines[c]))<.1 for c in h)
            col=rgb(paths[a]['fill'])
            marks=[]
            for j,d in enumerate(paths):
                b=d['rect']
                if not (.05*unit<b.width<.18*unit and abs(xy(b)[0]-x)<.28*unit and .12*unit<xy(b)[1]-y<.28*unit):continue
                assert all(k[0]=='c' for k in d['items'])
                marks.append(j)
            shape=[len(paths[b]['items']) for b in marks]
            if shape==[4,8]:
                assert rgb(paths[marks[0]]['fill'])==(255,255,255)
                shapeval='open'
            else:
                assert 1<=len(marks)<=3 and set(shape)=={4} and all(max(rgb(paths[m]['fill']))<20 for m in marks)
                shapeval=str(len(marks))
            observed,mark=pixel(dl,x,y,unit)
            assert len(observed)==len(col) and all(abs(a-b)<=2 for a,b in zip(col,observed)) and shapeval==mark,(i,w,observed,mark,col,shapeval)
            key=p+'/'+w[4]
            assert key not in cells
            cells[key]=dict(word=i,paths=h,front=a,markPaths=marks,color=lookup[p][col],mark=mark,pixels=list(observed))
        for key,c in legends.items():
            assert c['count']==sum(k[0]==key[0] and e['color']==key[1:] for k,e in cells.items())
        return dict(page=pg,caption=cap,legend=legends,cells=dict(sorted(cells.items())))


def tests(cells):
    result={}
    for p in PANELS:
        subset={k:v for k,v in cells.items() if k[0]==p}
        pairs=defaultdict(list)
        for i,j in itertools.combinations(subset,2):
            a,b=subset[i],subset[j]
            c=a['color']==b['color']; d=a['mark']==b['mark']
            if c and not d:pairs['fixedColor'].append([i,j])
            if not c and d:pairs['fixedMark'].append([i,j])
            if {a['mark'],b['mark']}=={'1','open'}:pairs['oneDot'].append([i,j])
            if not c and not d:pairs['cross'].append([i,j])
        result[p]=dict(counts={b:len(v) for b,v in pairs.items()},first={b:v[0] for b,v in pairs.items()})
        for name in ('fixedColor','cross'):
            i,j=pairs[name][0]
            def bag(change):
                return Counter((r['color'],subset[{i:j,j:i}.get(k,k) if change else k]['mark']) for k,r in subset.items())
            old,new=bag(False),bag(True)
            assert (old==new)==(name=='fixedColor')
            for w in [0,1]:
                assert Counter(k[w] for k in old.elements())==Counter(k[w] for k in new.elements())
    return result


def main(src):
    for name in ('定位封存','读图前','提取前'):
        for f,h in read(HERE/(name+'.json'))['files'].items():
            assert sha(HERE/f)==h
    fp=Path('D:/model/OpenO1')/FOLDERS['qwen']/'tokenizer.json'
    tk=Tokenizer.from_file(str(fp))
    out={'versions':dict(pdf=pymupdf.VersionBind,tokenizer=sha(fp))}
    for k,n in [('WGI',10),('WGI_TS',77)]:
        out[k]=extract(src/(k+'.pdf'),n,tk)
    cells=out['WGI']['cells']; alt=out['WGI_TS']['cells']
    assert {key:(v['color'],v['mark']) for key,v in cells.items()}=={key:(v['color'],v['mark']) for key,v in alt.items()}
    assert all(len([1 for key in cells if key.startswith(p)])==45 for p in PANELS)
    assert len({k[2:] for k in cells})==45
    base=read(HERE/'定位'/'cells.json')
    shapes=json.loads(raw(src))['paths']
    out['input']=hashlib.sha256(raw(src)).hexdigest()
    old=set()
    rejected=[]
    for p,name,w,a,dots,c in base['cells']:
        k=p+'/'+name
        row=cells[k]
        if a!=row['front']:
            rejected.append([k,w,a,'overpainted' if a in row['paths'] else 'outside'])
            continue
        assert w==row['word'] and dots==row['markPaths'] and c==shapes[a][3] and k not in old
        old.add(k)
    assert set(cells)==old
    out['extra']=rejected
    out['tests']=tests(cells)
    print('matched',len(old),'extra',rejected)
    print(out['tests'])
    return out


if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    opt=ap.add_mutually_exclusive_group()
    opt.add_argument('--out',type=Path)
    opt.add_argument('--check',type=Path)
    a=ap.parse_args()
    q=main(a.folder)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(q,f,indent=1,ensure_ascii=False)
    if a.check:assert read(a.check)==q
