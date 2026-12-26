"""Unprompted text features. Every English word is eligible. No reference data."""
import re,math
from collections import Counter
import numpy as np
WORD=re.compile(r"(?<!\w)[A-Za-z][A-Za-z0-9]*(?:[-‐’'][A-Za-z0-9]+)*(?!\w)")
NUM=re.compile(r'(?<![\w.−+\-])(?:[+−-][ \t\u00a0\u2009\u202f]*)?(?:[0-9]+)?\.[0-9]{2,}(?!\w|[.][0-9])')
ARW=re.compile(r'[-–—=]+[>＞]|[→⇒➔⟶⟹➜➝⟾➞⟿]')
BREAK=re.compile(r'[.!?](?=\s|$)|\n')
GAP=re.compile(r'[;:；]|\b(?:however|whereas|although|but|while|conversely)\b',re.I)
STOP=set("""the this these those a an we our to from on into as between of for and in by at via with that or if are is was were has have had might may should can it there their they which who th p b ci se llci ulci sd t z f df vaf sig model studies indicated results showed showed suggests show effects effect significant insignificant negative positive significantly positively negatively estimated estimates estimate coefficient coefficients indirect direct directly indirectly total mediation mediating mediator mediators mediates mediated mediate relationship relationships association relationships links link path paths analysis confidence interval intervals percentage through found impacts impact effect sizes size data supported support indicates more no test see table fig figure such does study therefore but respectively not partially partial fully only because less more higher lower respectively after than first second third last panel hypothesis hypotheses values value testing case also except all both groups results include zero results point points at about""".split())
# Patterns locate generic provisional slots. End boundaries are exclusive.
OUT=r'(?:\s+|\s*\b)(?:is|are|was|were|has|have|had|which|when|with|by|for|showed|resulted|affects?|significant(?:ly)?|whereas|accounted|played|on|through|via|of|to|between|as|in|under|medi\w+)\b|[,;():=.!?→\n]|$'
STEM=r'\b(?:mediat\w*|indirect\w*)\b'
RX=[
 (1,r'\b(?:through|via|by means of|mediated by|mediating role of|mediating (?:effect|effects) of|mediation (?:effect|effects) of|mediator was)\s+'),
 (0,r'\b(?:effect(?:s)? of|impact of|from|influence of|between|relationship of)\s+'),
 (2,r'\b(?:effect(?:s)? on|impact on|influence on|on|to)\s+'),
]
def words(s):
    return [(v.start(),v.end(),v[0])for v in WORD.finditer(s)]
def slots(s,w):
    n=len(w)
    q=np.zeros((3,n),float)
    def bump(role,a,b,size):
        ix=[i for i,(l,r,t)in enumerate(w)if a<=l and r<=b and t.casefold()not in STOP]
        if not ix:return
        for j in ix:q[role,j]=max(q[role,j],size)
    for role,pat in RX:
        for m in re.finditer(pat,s,re.I):
            e=re.search(OUT,s[m.end():m.end()+90],re.I)
            bump(role,m.end(),m.end()+e.start(),2.8 if role==1 else 2.3)
    for m in re.finditer(r'\bbetween\s+([^.,:;()]{1,80}?)\s+and\s+',s,re.I):
        tail=m.end()
        bump(0,*m.span(1),2.1)
        bump(2,tail,tail+re.search(OUT,s[tail:tail+90],re.I).start(),2.7)
    for m in re.finditer(r"\b(?:(?:(?:plays?|played|had|have|has|showed|demonstrated)\s+)(?:\w+\s+){0,4}mediat\w*|(?:(?:partially|fully|significantly|positively|negatively)\s+)*mediate[ds]?\b)",s,re.I):
        last=[t.end() for t in re.finditer(r'[,;:.()\n]|\b(?:that|and also|whereas|between|through|effect of|path from)\b',s[:m.start()],re.I)]
        bump(1,max(last[-1] if last else 0, m.start()-64),m.start(),2.15)
    arrows=list(ARW.finditer(s))
    for a,b in zip(arrows,arrows[1:]):
        if b.start()-a.end()>70 or re.search(r'[.,;():\n]',s[a.end():b.start()]):continue
        bump(1,a.end(),b.start(),4.1)
        bump(0,max([m.end()for m in re.finditer(r'[,;:.()→\n]',s[:a.start()])]+[0]),a.start(),3.1)
        bump(2,b.end(),b.end()+re.search(OUT,s[b.end():b.end()+70],re.I).start(),3.1)
    return q
def scan(s):
    w=words(s);nums=[m.span()for m in NUM.finditer(s)];n=len(w)
    cues=slots(s,w)
    def before(x,rg):return sum(1 for m in rg.finditer(s,0,x))
    def calc(x):return before(x,BREAK),before(x,GAP)
    past=[calc(l)for l,_,t in w]
    freq=Counter(t.casefold()for _,_,t in w)
    penalties=np.array([-5 if t.casefold()in STOP or re.fullmatch(r'(?i)H\d+\w*',t) else
                  (0.65 if t.isupper()and len(t)>1 else 0.)+0.24*math.log(freq[t.casefold()]) for _,_,t in w])
    ans=[]
    for j,(a,b)in enumerate(nums):
        event,group=calc(a)
        gap=np.array([max(a-r,l-b,0)for l,r,t in w],float)
        near=-np.log1p(gap/12)
        curve=np.array([abs(e-event)*1.65+0.45*abs(h-group)for e,h in past])
        direction=np.array([int(l>b)for l,r,t in w],float)
        root=near-curve-0.48*direction+penalties
        lexical=cues+root
        ordered=lexical.copy()
        # A numeric run is split at ';' or a new cue, not at commas within intervals.
        k=sum(int(bool(re.search(r';|, and |\b(?:via|through|whereas|while)\b',s[y:q],re.I)))for (_,y),(q,_)in zip(nums[:j],nums[1:j+1]) if calc(q)[0]==event and calc(y)[0]==event)
        cand=[i for i in range(n)if past[i][0]==event and cues[1,i]>1]
        branches=[]
        for i in cand:
            if not branches or re.search(r'\b(?:and|or|while|via|through|but)\b|[,.;()→]',s[w[branches[-1][-1]][1]:w[i][0]],re.I):branches.append([])
            branches[-1].append(i)
        if len(branches)>1 and k<len(branches):
            ordered[1,branches[k]]+=2.6
        ans.append(dict(near=np.tile(near,(3,1)),content=np.tile(root,(3,1)),syntax=lexical,parallel=ordered))
    return w,nums,ans
