"""Template check. No access to the keys or row numbers in extract()."""
from pathlib import Path
import json, re, sys, itertools
HERE=Path(__file__).resolve().parent
A='the ratio of private credit to total income'
B='the ratio of bank liquid reserves to bank assets'
N=(A,B)
def extract(text):
    # Frozen micro-domain only. Return named referents and the local antecedent type.
    pre,post=text.split('In the literature, for developing countries, ')
    subject,post=post.split(' is commonly chosen. ')
    pair=None
    if 'under consideration are ' in pre:
        pair=pre.split('under consideration are ')[1].removesuffix('. ').split(' and ')
        assert sorted(pair)==sorted(N)
    def name(s):
        if s in N:return s
        assert pair and s in ('the former','the latter')
        return pair[int(s.endswith('latter'))]
    old=name(subject)
    m=re.fullmatch(r'(That is why in|In) this paper, (.*?) is (not )?employed(, as well)?\.',post)
    assert m
    phrase=m[2]
    if phrase=='one of the two':
        assert pair
        who=None
        way='unspecified'
    elif phrase=='this variable':
        who=old
        way='previous'
    else:
        who=name(phrase)
        way='literal' if phrase in N else 'pair'
    return dict(literature=old,use=None if m[3] else who,denied=who if m[3] else None,
                reason=m[1].startswith('That'),way=way)
def check(c):
    assert N==tuple(c['names'])
    readings=list(map(extract,c['texts']))
    code=lambda w:None if w is None else N.index(w)
    for a,b in zip(readings,c['metadata'],strict=True):
        for k in ('literature','use','denied'):assert code(a[k])==b.get(k)
        assert (a['way']=='unspecified')==('alternatives'in b)
        assert a['reason']==(b['key'][0] in 'RK')
    hist={}
    for group in 'RKND EOU'.replace(' ',''):
        rows=[a for a,b in zip(readings,c['metadata']) if b['key'].startswith(group)]
        applicable=[a for a in rows if a['use'] is not None]
        hist[group]=dict(rows=len(rows),specified=len(applicable),
            swapped_correct=sum(a['use']==a['literature'] for a in applicable))
    return readings,hist
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['check']
    cases=json.loads((HERE/'cases.json').read_bytes())
    _,hist=check(cases)
    print(hist)
