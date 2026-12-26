"""Offline audit on one paragraph. No model, no new external data."""
import json,sys,itertools
from collections import Counter
from dual_verify import db, j,D,variants,powers,Tokenizer
P=D/'移动副词前.md'
S=D/'移动副词封存.json'
O=D/'移动副词结果.json'
C=D/'两处方向程序1/output/cues.json'
def pins():
    assert db.pins()==j.d.read(db.pin)['hash']
    assert j.digest(C)=='a0ccff06ed4566dd4bc4e11683e845f71b61d7069b7f0ccaed5ec3a5f058b3d3'
    return {p.name:j.digest(p) for p in [P,C,db.pin,D/'dual_verify.py',D/'shift.py']}
def compute():
    slots,sources=variants()
    # The two original mentions of "also" and "there" are not presumed unique.
    base=sources[:4]
    edits=[]
    for row in base:
        a='Similarly, there is a uni-directional'
        b='is also confirmed.'
        assert row.count(a)==row.count(b)==1
        edits.append(row.replace(a,'Similarly, there is also a uni-directional').replace(b,'is confirmed.'))
    short=[row.replace('running '+' '.join(slots[k][4:]),'running '+' '.join(slots[k][4:]).replace('income distribution','IE').replace('globalization','Glob')) for k,row in enumerate(base)]
    assert len(set(base+edits+short))==12
    prev=j.d.read(C)
    res={}
    for name,path in db.inputs().items():
        if name=='pack.json':continue
        k=name[:-5]
        tok=Tokenizer.from_file(str(path))
        tok.no_truncation()
        tok.no_padding()
        texts=base+edits+short
        rows=[tok.encode(row,add_special_tokens=False).ids for row in texts]
        assert all(tok.decode(r,skip_special_tokens=False)==s for r,s in zip(rows,texts,strict=True))
        assert all(Counter(r)==Counter(rows[0]) for r in rows[:8])
        assert all(Counter(r)==Counter(rows[8]) for r in rows[8:])
        def families(index):
            indexes=list(index)
            cuts=[rows[i]for i in indexes]
            # For variable length use an explicit absence value. All actual IDs >=0.
            n=max(map(len,cuts))
            cuts=[s+[-1]*(n-len(s)) for s in cuts]
            labels=[i%2 for i in indexes]
            def answer(f):
                return sorted([sorted(a) for a in powers(cuts,labels,f)],key=lambda x:(len(x),x))
            return dict(local=[answer(i) for i in range(len(indexes))],common=answer(None))
        one=families(range(4))
        assert one['common']==prev[k]['second']['global'] and one['local']==prev[k]['second']['local'][:4]
        ix,=one['local'][0][0]
        triple=dict(marker=ix,ids=[x[ix]for x in rows],text=[tok.decode([x[ix]]) for x in rows],lengths=list(map(len,rows)))
        assert triple['text'][0].strip()=='to'
        groups={'source':one,'plusOne':families([0,1,2,3,5]),'shift':families(range(8)),'abbrev':families(range(8,12))}
        # With a one-token shortening, a long unchanged suffix shifts. Its columns repeat
        # the same row partition. Use exact one-column checks rather than a suffix powerset.
        mixed=rows[:4]+rows[8:]
        absent=-1
        def single(i):
            return [n for n,x in enumerate(mixed[i]) if all(i%2==q%2 or x!=(v[n] if n<len(v) else absent) for q,v in enumerate(mixed))]
        res[k]=dict(**triple,**groups,mixedOriginalSingles=single(0))
        del tok
    return res
def output(r):
    for name,a in r.items():
        print(name,a['marker'],a['text'],a['lengths'][0::4],a['mixedOriginalSingles'])
        for key in ('source','plusOne','shift','abbrev'):
            r0=a[key]
            print(key,'focal', [min(map(len,t)) for t in r0['local']], 'orig',r0['local'][0],'common',r0['common'])
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    if sys.argv[1]=='seal':j.d.write(S,dict(when=j.d.utc(),hash=pins()))
    else:
        assert j.d.read(S)['hash']==pins()
        if sys.argv[1]=='run':
            assert not O.exists()
            r=compute()
            j.d.write(O,dict(when=j.d.utc(),seal=j.digest(S),results=r))
        elif sys.argv[1]=='check':
            r=compute()
            assert j.d.read(O)['seal']==j.digest(S) and j.d.read(O)['results']==r
        else:raise ValueError('seal | run | check')
        output(r)
