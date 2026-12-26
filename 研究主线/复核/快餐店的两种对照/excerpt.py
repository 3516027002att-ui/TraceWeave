"""Rebuild the contiguous excerpt from the 1994 AER scan. See 取段.md for the visual check."""
import json, re, hashlib, pathlib, sys
import fitz

HERE = pathlib.Path(__file__).resolve().parent
PDF = HERE/'来源/min-wage-ff-nj.pdf'
assert hashlib.sha256(PDF.read_bytes()).hexdigest() == 'ee1c49a69983b1d274c8c50dabb2cee8734b37e8dcf01af8cfee07673d6d86c9'
pdf = fitz.open(PDF)
assert len(pdf) == 27
def read(p, b):
    return " ".join(re.sub(r'- *\n', '', pdf[p].get_text('blocks')[b][4]).split())
def fix(s, *pairs):
    for x, y in pairs:
        assert s.count(x) == 1, (x, s)
        s=s.replace(x,y)
    return s
def assemble():
    # Section III.A through the regional adjustment paragraph of III.B. Keep the printed (iv).
    t = [
        fix(read(7,6)+' '+read(7,10), ('(viil-(viii)', '(vii)–(viii)')),
        read(7,11),
        read(7,12),
        fix(read(7,13)+' '+read(8,1), ('(- 2.16','(−2.16'),(' -2.28','−2.28')),
        fix(read(8,2),('1992.13','1992.'),('factors.14','factors.')),
        read(8,4)+read(8,7)+' '+
        "(1a) ΔE_i = a + bX_i + cNJ_i + ε_i or (1b) ΔE_i = a′ + b′X_i + c′GAP_i + ε′_i "+
        fix(read(8,10),('AE,','ΔE_i'), ('1to','1 to'),('Xi','X_i'),('NJ,','NJ_i'),('GAP,','GAP_i'),('(W,,)','(W_1i)'))+
        " GAP_i = 0 for stores in Pennsylvania, = 0 for stores in New Jersey with W_1i ≥ $5.05, = (5.05 − W_1i) / W_1i for other stores in New Jersey.",
        fix(read(8,14)+' '+read(8,15),('R*','R²'),('.l5','.')).replace('GAP,','GAP_i'),
        read(8,16)+' '+read(10,1),
        read(10,2),
        fix(read(10,3),('(iiil-(v)','(iii)–(v)'),('GAPi','GAP_i')),
        fix(read(10,4),('GAP, varies','GAP_i varies'),('GAP, and NJ,','GAP_i and NJ_i')),
        fix(read(10,5)+' '+read(10,6),
            ('regions~ecific demand shocks and identifv the effeet of the minimum wage by employment changes at higher- and lowerwage within',
             'region-specific demand shocks and identify the effect of the minimum wage by comparing employment changes at higher- and lower-wage stores within'),
            ('error.16','error.')),
    ]
    assert 'column (iv), row 4 of Table 3' in t[7]
    assert 'The test is clearly passed' in t[3]
    return {str(i+1):s for i,s in enumerate(t)}
if __name__=='__main__':
    data=assemble()
    target=HERE/'passage.json'
    if sys.argv[1:]==['--out']:
        with target.open('x',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
    elif sys.argv[1:]==['--check']:
        assert data==json.loads(target.read_text(encoding='utf-8'))
    else:
        raise SystemExit('use --out or --check')
    print(fitz.VersionBind,len(data),sum(map(len,data.values())))
