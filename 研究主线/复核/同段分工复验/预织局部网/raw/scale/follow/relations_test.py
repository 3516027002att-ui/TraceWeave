"""Scope, reversible evidence, noise and temporal alignment before sealing."""
from graphs import *
import relations as r, tempfile, shutil
def trial(s):
    M,C,N=r.candidates(s)
    rec={(j,i):dict(visible=True,a12=.3/(1+i),aend=.2/(2+i))for j in range(len(N))for i in range(len(M))}
    clusters=r.link(s,M,C,N,rec,False)
    return [m['decisions']['linked'][0] for m in M],[n['picks']['link12']for n in N],clusters,M,C,N
def synthetic():
    cases=[
      ('H1 was supported, but H2 was not.',[1,-1]),
      ('H1 was supported. H2 was partially supported.',[1,None]),
      ('H1 was supported and H2 was not rejected.',[1,None]),
      ('The results support H1. H1 was rejected.',[None,None]),
      ('H1 and H2 were supported, except H3.',[1,1,None]),
      ('H1 (β = 0.13, p = 0.04) was supported and H2 (β = 0.22) was not.',[1,-1]),
      ('Parental rejection did not affect H1.',[None]),
      ('H1 had no effect, and H2 was supported.',[None,1]),
      ('H1 was sup-ported. H2 was refuted.',[1,-1]),
      ('H1 and H2 were supported. H3 was not confirmed.',[1,1,-1]),
      ('Both H1 and H2 have not received support.',[-1,-1]),
      ('H2a was not rejected.',[None]),
      ('H1 was supported (β = 0.13). H1 was supported (β = 0.42).',[1,1]),
      ('0.32, 0.14 and −0.15 were observed.',[]),
      ('H1 was supported.\nH2 0.17',[1,None]),
      ('H1 had unverifiable support.',[None]),
      ('We failed to reject H1. H2 was confirmed.',[None,1]),
      ('H1(a1) and H2-1. H3 was rejected.',[-1]),
    ]
    for s,ys in cases:
        z=trial(s);assert z[0]==ys,(s,z[0],ys)
    assert trial(cases[5][0])[1]==[['1',1],['1',1],['2',-1]]
    assert trial(cases[12][0])[3][0]['decisions']['linked'][1]==[0,1]
    assert trial(cases[13][0])[1]==[[None,None]]*3
    assert trial(cases[14][0])[1]==[['2',None]]
    assert trial('H1 and H2 were supported (β = 0.10, β = 0.11).')[1]==[['1',1],['2',1]]
    assert trial('0.24 and 0.11. The results supported H1 and H2.')[1]==[['1',1],['2',1]]
    assert trial('H1 was supported (p = 0.04). H2 was rejected (p = 0.04).')[1]==[['1',1],['2',-1]]
    assert r.winner({0:[1,2],1:[1,2]},{0:'a',1:'a'})==('a',[0,1])
    assert r.winner({0:[1,2],1:[1,2]},{0:'a',1:'b'})==(None,[0,1])
    print('synthetic',len(cases),'scope / 9 mapping checks')
def oldsmoke():
    from collect_states import ROOT
    old=G/'dev'
    plan=read(old/'plan.json')
    state=read(old/'states.json')
    # Use only the first four old development windows.
    for m in K:
        tk=Tokenizer.from_file(str(folder(m)/'tokenizer.json'));tk.no_padding();tk.no_truncation()
        count=0;arcs=0
        for h in plan['order'][:4]:
            src=ROOT/'runs_dev'/m/h
            with tempfile.TemporaryDirectory(dir=ROOT)as d:
                f=Path(d)/h;f.mkdir()
                for n,digest in state['models'][m]['files'][h].items():
                    assert sha(src/n)==digest;os.link(src/n,f/n)
                shutil.copyfile(old/'text'/(h+'.txt'),f/'input.txt')
                z=r.doc(f,tk,m=='bloom')
                json.dumps(z,allow_nan=False)
                assert all(w['source'][1]<=w['query']for w in z['pairs']if w['visible'])
                assert len(z['rows'])==len(num.findall((f/'input.txt').read_bytes().decode()))
                arcs+=len(z['pairs']);count+=len(z['rows'])
        assert arcs>0
        print(m,count,arcs)
if __name__=='__main__':
    assert __debug__
    synthetic()
    if sys.argv[1:]==['old']:oldsmoke()
