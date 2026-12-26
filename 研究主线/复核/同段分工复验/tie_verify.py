"""Check every winner against raw score arrays before opening address keys."""
import csv, json, math, sys
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
from cue_verify import parse,digest
import tie_job as j
D=j.D
names=['word']+[a+'/'+b for a in ('local','grams','tailgrams','static','L12') for b in ('in','out')]

def take(trial):
    q=D/(j.name+'程序'+trial)
    raw,out=q/'run.json',q/'output/receipt.json'
    src,written=q/'cue.py',q/'output/cues.json'
    a,b=map(parse,(raw,out))
    pins=j.verify()
    assert pins==parse(j.pin)['hash']
    assert (a['provider'],a['endpoint'],a['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    for r in a,b:
        assert r['exit']==0 and not r['extra'] and not r.get('aborted') and not r.get('issue')
    assert a['inputs']==b['inputs']=={k:digest(p) for k,p in j.inputs().items()}
    assert all(pins[k]==v for k,v in a['files'].items())
    assert a['outputs']=={'cue.py':digest(src)} and b['source']==digest(src)
    assert b['run']==digest(raw) and b['output']==digest(written) and b['unchanged']
    assert b['launcher']==pins['cue_job.py']
    assert pins['局部文字复核.json']=='8f229b87995373e87fab4739ba88cb6d13eed42880f745d1f3a8cd77a926fb12'
    files=[Path(__file__),j.pin,raw,out,src,written]
    return {p.relative_to(D).as_posix():digest(p) for p in files},parse(written)

def winners(vec,eligible):
    return [x for x in sorted(eligible) if all(vec[x]>=vec[t]-1e-8 for t in eligible)]

def validate(choices):
    raw,txt=(parse(j.inputs()[n]) for n in ('scores.json','text.json'))
    assert len(raw)==len(txt)==len(choices)==637
    packed=[]
    for s,t,got in zip(raw,txt,choices,strict=True):
        doc,p,m,b,L,reads=s
        assert len(reads)==6 and s[:5]==t[:5] and len(t)==10
        end,_,_,s0,h,w=reads[3]
        assert end==min(b+16,L)==t[5] and w==t[6]
        arrays=[*t[7:],s0,h]
        n=len(w)
        assert n>=2 and all(len(row)==n and all(map(math.isfinite,row))for row in [w,*arrays])
        assert min(w)>=0
        allcols=set(range(n))
        first=winners(w,allcols)
        assert [r[0] for r in got]==first
        flags=[]
        for i,a,pairs in got:
            others=allcols-{i}
            assert a==winners(w,others) and len(pairs)==len(arrays)==5
            assert type(i)is int and all(type(t)is int for t in a)
            for v,(inside,outside) in zip(arrays,pairs,strict=True):
                assert all(type(c)is int for c in inside+outside)
                assert inside==winners(v,a)
                assert outside==(winners(v,others) if len(a)>1 else a)
            flag='off' if len(a)==1 else 'zero' if not any(w[c]for c in others) else 'positive'
            if flag=='zero':
                assert set(a)==others and all(x==y for x,y in pairs)
            flags.append(flag)
        packed.append((doc,p,m,got,flags))
    assert sum(len(b[3]) for b in packed)==976
    return packed

def avg(xs):
    xs=list(xs)
    return sum(xs,F(0))/len(xs)

def score(i,rows,ref,prior):
    doc,p,m,choices,flags=rows
    assert (i,doc,p,m)==(int(ref['global']),ref['doc'],int(ref['p']),int(ref['m']))
    assert prior['doc']==doc and prior['i']==i
    y=int(ref['col'])
    points=[]
    for (a,base,pairs),flag,previous in zip(choices,flags,prior['choices'],strict=True):
        assert [a,base]==previous[:2]
        picks=[base]+[x for pair in pairs for x in pair]
        if flag!='off':assert picks[2::2]==previous[2:]
        sets=[set(int(y in (a,c))for c in x) for x in picks]
        values=[F(1)if a==y else F(int(y in x),len(x)) for x in picks]
        independent=[(min(x)-max(sets[0]),max(x)-min(sets[0]))for x in sets]
        shared=[v if x!=base else (0,0)for v,x in zip(independent,picks,strict=True)]
        assert all(lo<=v-values[0]<=hi for v,(lo,hi)in zip(values,shared,strict=True))
        assert all(v<=max(sets[0]) for v in values[1::2])
        points.append(dict(g=flag,c=values,u=max(sets[0]),d=shared,ind=independent))
    cover=[avg(x['c'][k] for x in points)for k in range(len(names))]
    assert cover[0]==F(prior['probs'][0])
    def bounds(key):
        return [(min(x[key][k][0] for x in points),max(x[key][k][1] for x in points))for k in range(len(names))]
    gain={g:[avg((x['c'][k]-x['c'][0]) if x['g']==g else F(0) for x in points)
             for k in range(len(names))]for g in ['zero','positive']}
    assert all(cover[k]-cover[0]==gain['zero'][k]+gain['positive'][k] for k in range(len(names)))
    return dict(i=i,doc=doc,cover=cover,gates=flags,upper=avg(x['u'] for x in points),
                shared=bounds('d'),ind=bounds('ind'),gain=gain)


def aggregate(rows,unseen):
    docs=defaultdict(list)
    for r in rows:docs[r['doc']].append(r)
    assert len(docs)==33
    def micro(col):return sum((col(r) for r in rows),F(0))
    def macro(col):return avg(avg(col(r)for r in group) for group in docs.values())
    def report(k):
        get=lambda r:r['cover'][k]
        info=dict(cover=micro(get),macro=macro(get))
        for label in ('shared','ind'):
            info[label]=[micro(lambda r:r[label][k][j]) for j in (0,1)]
        info['saved']=[r['i'] for r in rows if r['shared'][k][0]==1]
        info['lost']=[r['i'] for r in rows if r['shared'][k][1]==-1]
        info['by_gate']=[micro(lambda r:r['gain'][g][k]) for g in ('zero','positive')]
        return info
    stats=[report(k)for k in range(len(names))]
    base=stats[0]
    for info in stats:
        assert info['shared'][0]<=info['cover']-base['cover']<=info['shared'][1]
        assert sum(info['by_gate'])==info['cover']-base['cover']
    triggered={}
    for g in ('on','zero','positive','off'):
        match=lambda t:t!='off' if g=='on' else t==g
        frac=lambda r:avg(int(match(t))for t in r['gates'])
        triggered[g]=dict(branches=sum(sum(map(match,r['gates']))for r in rows),
                          sure=sum(frac(r)==1 for r in rows), possible=sum(frac(r)>0 for r in rows),
                          total=micro(frac),macro=macro(frac))
    assert triggered['on']['total']+triggered['off']['total']==len(rows)
    kept={}
    for r in rows:
        if r['i'] not in unseen:continue
        assert r['cover'][0]==r['upper']==r['cover'][-2]==0
        assert r['cover'][-1]==avg(int(t!='off') for t in r['gates'])
        kept[r['i']]=r['cover'][-1]
    return dict(n=len(rows),summary=stats,trigger=triggered,upper=micro(lambda r:r['upper']),
                upper_macro=macro(lambda r:r['upper']),residual=kept)

def main(trial,make):
    sig,output=take(trial)
    inputs=validate(output)
    previous=parse(D/'局部文字复核.json')
    raw=parse(D/'原件逐处.json')
    with (D/'三套段号.tsv').open(encoding='utf8')as f:
        refs=list(csv.DictReader(f,delimiter='\t'))
    assert [i for i,r in enumerate(refs) if r['risk']!='0']==[477,478]
    rows=[]
    for i,(data,r,old) in enumerate(zip(inputs,refs,previous['rows'],strict=True)):
        assert raw[r['doc']]['objects'][int(r['col'])]['id']==r['rid']
        rows.append(score(i,data,r,old))
    pin=previous['results']['all']['missing']
    assert len(pin)==19
    overall={}
    for tag,subset in [('all',rows),('clear',[r for r,g in zip(rows,refs,strict=True) if g['risk']=='0'])]:
        z=aggregate(subset,pin)
        overall[tag]=z
        for k in ('cover','macro'):
            assert z['summary'][0][k]==F(previous['results'][tag]['coverage' if k=='cover'else k][0])
        print(tag,z['n'],'upper',float(z['upper']),float(z['upper_macro']))
        for gate,counts in z['trigger'].items():
            print(gate,*(round(float(x),5) for x in counts.values()))
        print('word baseline then each in/out: total, macro %, bounds shared, separate, sure gain/loss, delta zero/positive')
        for name,info in zip(names,z['summary'],strict=True):
            print(name,round(float(info['cover']),5),round(float(info['macro']*100),5),
                  *[list(map(int,info[k])) for k in ('shared','ind')],len(info['saved']),len(info['lost']),
                  *[round(float(x),5) for x in info['by_gate']])
        print('19',[(k,str(v))for k,v in z['residual'].items()])
    passes={names[i]:all(s['summary'][i][k]>s['summary'][base][k]
        for s in overall.values()for k in ('cover','macro')for base in [0,i-8,i-6,i-4,i-2])for i in (9,10)}
    report=dict(hashes=sig,names=names,results=overall,passed=passes,rows=rows)
    blob=(json.dumps(report,ensure_ascii=False,allow_nan=False,default=str,separators=(',',':'))+'\n').encode()
    path=D/'文字并列复核.json'
    if make:
        with path.open('xb')as f:f.write(blob)
    assert path.read_bytes()==blob
    print('OK',passes,digest(path))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1]in ('make','check')and sys.argv[2]in ('1','2')
    main(sys.argv[2],sys.argv[1]=='make')
