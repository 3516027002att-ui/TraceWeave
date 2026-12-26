"""Read the quantifier on the original page, the chapter on attribution and the Errata list."""
from check_bounds import BASE,read,digest,math,json,argparse
from prepare_table import pymupdf,Path,sha,DIG,unicodedata,sys,re
from itertools import product
from tokenizers import Tokenizer
import hashlib,os
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path.insert(0,str(BASE.parent))
from four_readers import FOLDERS

F={'Chapter11':'d0dc4fae531a7b6a76a456cb12db9c7d68099265e377973d508484c3289ddce1',
   'Chapter12':'4f1bb6b1ecce77b7a0f7f2322a2ba34e53c1a1e5bcb48d5db7f6a2d80b0fd4a0',
   'Errata':'3894b028c7df8b4791b1052f44eb4604aa502e1d4b99e19fa504aaf3014935b9'}


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).replace(chr(7),' ').split())


def diff(u,v):
    if u==v:return []
    p=0
    while p<min(len(u),len(v)) and u[p]==v[p]:p+=1
    s=0
    while s<min(len(u),len(v))-p and u[-s-1]==v[-s-1]:s+=1
    return [p,u[p:len(u)-s],v[p:len(v)-s]]


def trace(tk,text,meta):
    assert hashlib.sha256(text.encode()).hexdigest()==meta['sha']
    old=tk.encode(text,add_special_tokens=False)
    assert text.count('is the only region that')==text.count('but is affected by')==1
    out={}
    for a,b in product(['the only','the sole','a'],['but','and']):
        v=text.replace('is the only region that','is '+a+' region that').replace('but is affected by',b+' is affected by')
        e=tk.encode(v,add_special_tokens=False)
        assert tk.decode(e.ids,skip_special_tokens=False)==v
        # Hold the other factor fixed. Never attribute all following positions to a length change.
        e1=tk.encode(text.replace('but is affected by',b+' is affected by'),add_special_tokens=False)
        e2=tk.encode(text.replace('is the only region that','is '+a+' region that'),add_special_tokens=False)
        delta=[diff(e1.ids,e.ids),diff(e2.ids,e.ids)]
        spans=[[d[0],tk.decode(d[1]),tk.decode(d[2])] if d else [] for d in delta]
        assert 'does not display observed changes in the metrics shown in this figure' in v
        assert 'is affected by observed increases in mean temperature, decreases in frost and increases in marine heatwaves.' in v
        out[a+'/'+b]={'delta':delta,'words':spans,'length':len(e.ids),
          'explicit':['is the only region that' in v or 'is the sole region that' in v, True,True,'but is affected by' in v]}
    return out


def arp(src):
    f={k:src/('IPCC_AR6_WGI_'+k+'.pdf') for k in F}
    for k,v in f.items():assert sha(v)==F[k]
    with pymupdf.open(f['Chapter11']) as d:
        assert 'Table 11.7' in norm(d[118].get_text())
        page=d[119]
        ws=page.get_text('words')
        names={w[4]:(i,w[0],w[1]) for i,w in enumerate(ws) if w[4] in ('(ARP)','(WCA)','Detection','Attribution;','Event','Attribution')}
        [(x,y,h,t,u,*_)]=[b for b in page.get_text('blocks') if norm(b[4]).startswith('Medium confidence in a human contribution')]
        assert x<=names['Detection'][1]<h and names['(ARP)'][2]<y<t<names['(WCA)'][2]
        assert 'hot extremes' in norm(u) and 'cold extremes' in norm(u)
        excerpt=dict(pdfPage=120,printed=1632,box=[round(n,2) for n in (x,y,h,t)],label=norm(u),anchors=names)
    with pymupdf.open(f['Chapter12']) as d:
        t=norm(d[37].get_text())
        assert 'Table 12.4' in t and 'Already emerged in the historical period' in t and 'Arabian Peninsula' in t
    with pymupdf.open(f['Errata']) as d:
        assert len(d)==33
        s=[norm(p.get_text()) for p in d]
        assert 'Version 7 October 2025' in s[0]
        assert 'TS 104' in s[1] and 'Chapter 11 1566' in s[2]
        assert 'TS 110 Line 4, the line of sight was omitted.' in s[18]
        mentions={k:[i+1 for i,line in enumerate(s) if re.search(k,line,re.I)] for k in (r'Arabian Peninsula',r'\bARP\b',r'SPM\.\s?3\b',r'TS\.\s?5\b',r'Box TS\.10')}
        images=[i+1 for i,p in enumerate(d) if p.get_images()]
    fig=read('../气候图例/核对.json');tab=read('原表核对.json')
    assert all(fig[k]['cells']['a/ARP']['mark']=='2' for k in ['WGI','WGI_TS'])
    [record]=[v for v in tab['comparison'] if v['name']=='ARP' and v['panel']=='a']
    assert record['raw']=='↗***'
    return dict(digests=F,table=record,chapter=excerpt,errataText=mentions,errataPagesWithImages=images)


def main(src):
    for k,h in read('原词前.json')['files'].items():assert digest(k)==h
    out={'arp':arp(src)}
    file=Path('D:/model/OpenO1')/FOLDERS['qwen']/'tokenizer.json'
    fig=read('../气候图例/核对.json')
    assert sha(file)==fig['versions']['tokenizer']
    tk=Tokenizer.from_file(str(file))
    for k in DIG:
        pdf=src/(k+'.pdf')
        assert sha(pdf)==DIG[k]
        with pymupdf.open(pdf) as d:
            out[k]=trace(tk,norm(d[fig[k]['page']].get_text()),fig[k]['caption'])
            print(k,[v['words'] for v in out[k].values()])
    print(out['arp']['errataText'])
    return json.loads(json.dumps(out))


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path)
    g=a.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();obj=main(args.folder)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
