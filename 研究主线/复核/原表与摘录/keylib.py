"""Fixed expected observations. No submitted answers are available to this module."""
from screen import article,read,sha,R
from pathlib import Path
import re,json
def require(expr):
    if expr=='-':return []
    # Blank separates necessary observations; / denotes an alternative.
    out=[]
    for part in expr.split():
        alts=[]
        for piece in part.split('/'):
            pos,_,word=piece.partition('=')
            alts.append([pos,word.replace('~',' ')])
        out.append(alts)
    return out
def key(code):
    a=article(code)
    rows=[];focus=[]
    for n,line in enumerate((R/'清单'/(code+'.tsv')).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip() or line.startswith('#'):continue
        try:
            kind,ref,target,req,sub,ask,why=line.split('\t')
            assert kind in ['H','D','R'] and len(ref)==2 and set(ref)<=set('YNU')
            assert ref[0]==ref[1] or ref[1]=='U'
            assert len(ask)>10 and len(why)>6
            task={'kind':kind,'question':ask}
            rec=dict(code=code,**task,ref=dict(zip(['full','short'],ref)),
                proof=dict(full=require(req),short=require(req if sub=='*' else sub)),why=why)
            if kind=='H':
                p,t,f=target.split()
                assert p in a['short'] and (t in a['tables'] or t=='U') and f in a['short'][p], (p,t,f)
                assert t=='U' or t in a['refs'][p] or 'Table '+t[1:] in a['short'][p]
                assert any(x.startswith('T') for x in a['refs'][p])
                assert (p,f) not in focus
                focus.append((p,f))
                assert p in ask
                rec.update(p=p,t=t,focus=f)
            else:assert target=='-'
            for pack,rules in rec['proof'].items():
                assert rules
                for group in rules:
                    for loc,term in group:
                        assert loc in a[pack] and term in a[pack][loc],(pack,loc,term)
                if kind=='H' and rec['ref'][pack]=='Y':
                    order=list(a[pack])
                    assert any(all(order.index(loc)<order.index(p) for loc,term in group) for group in rules)
            rows.append(rec)
        except Exception as error:
            raise ValueError((code,n,str(error),line[:96])) from error
    # Keep questions independent and sorted without label blocks.
    import hashlib
    rows.sort(key=lambda r:hashlib.sha256((code+'|'+r['question']).encode()).hexdigest())
    for i,r in enumerate(rows,1):r.update(id='q%02d'%i)
    assert len({r['question'] for r in rows})==len(rows)
    return rows
def tasks(rows):
    return [{k:r[k] for k in ['id','kind','question']} for r in rows]
if __name__=='__main__':
    from collections import Counter
    for path in sorted((R/'清单').glob('*.tsv')):
        rows=key(path.stem)
        print(path.stem,len(rows),Counter((r['kind'],r['ref']['full']+r['ref']['short']) for r in rows))
