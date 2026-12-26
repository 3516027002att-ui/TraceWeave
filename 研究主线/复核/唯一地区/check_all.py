"""Check the universal claim separately from its adjacent, particular example."""
from check_bounds import *
def direction(t):
    return next((z for z in ('↗','↘') if z in t),'')
def extract(row):
    return {i:direction(v) for i,v in enumerate(row['values'],1) if direction(v)
            and (len(row['values'])==6 or i not in (2,7,11))}


def inspect(rows):
    by={r['name']:extract(r) for r in rows}
    assert len(by)==len(rows)
    missing=[k for k,r in by.items() if not r]
    allcols=sorted(set.intersection(*(set(v) for v in by.values())))
    same=sorted(set.intersection(*(set(v.items()) for v in by.values())))
    cover=[]
    if not missing:
        cols=sorted(set.union(*(set(v) for v in by.values())))
        for k in range(1,len(cols)+1):
            cover=[c for c in combinations(cols,k) if all(set(c)&set(t) for t in by.values())]
            if cover:break
    failures={int(i):{r['name']:r['values'][i-1] for r in rows if direction(r['values'][i-1])!=s}
              for i,s in [(1,'↗'),(4,'↘'),(26,'↗')]} if len(rows[0]['values'])==30 else {}
    valid=[k for k in by if all(k not in v for v in failures.values())] if failures else None
    print(len(rows),missing,allcols,same,cover[:3],{i:len(t) for i,t in failures.items()},len(valid) if valid is not None else '-')
    return dict(n=len(by),each={k:len(r) for k,r in by.items()},missing=missing,uniform=allcols,
                same=same,cover=cover,failures=failures,triple=valid)


def run():
    for k,h in read('全称前.json')['files'].items():assert digest(k)==h
    g=read('原表核对.json')
    land=[r for r in g['rows'] if len(r['values'])==30]
    ocean=[r for r in g['rows'] if len(r['values'])==6]
    known=[r for r in land if r['name'] in g['figureNames']]
    likely=[r for r in land if r in known or r['name'] in dict(g['aliases'])]
    assert [len(z) for z in [known,likely,land,ocean]]==[42,45,51,12]
    return json.loads(json.dumps({k:inspect(rows) for k,rows in zip(['exact','aliases','all30','ocean'],[known,likely,land,ocean])}))


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    args=a.parse_args();obj=run()
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
