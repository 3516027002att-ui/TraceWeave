"""Extract product noun phrases of result-producing verbs."""
_V=set((
"compute derive measure create generate construct fit estimate obtain predict produce extract record collect determine "
"sample select recover train calculate build analyze analyse assess evaluate quantify identify characterize characterise investigate "
"examine test detect find model simulate reconstruct infer approximate synthesize synthesise formulate develop design acquire gather "
"capture retrieve compile assemble enumerate count map monitor classify categorize categorise rank score forecast project calibrate "
"validate verify output").split())
_MK=lambda b:{b,b+"s",b+"es",b+"ed",b+"d",b+"ing"}|({b[:-1]+"ing"} if b.endswith("e") else set())|({b[:-1]+"ies",b[:-1]+"ied"} if b.endswith("y") else set())|({b+b[-1]+"ed",b+b[-1]+"ing"} if len(b)>2 else set())
_FORM={f:b for b in _V for f in _MK(b)}; _FORM.update({"built":"build","found":"find"}); _W=[]; _K=[]; _N=0
_PRON=set("it this that these those they them their we us our i me my you your he him his she her its which what who whom whose something anything everything nothing one ones both all each none some many few several others such".split())
_PREPS=set("of in on at by from to for with without within during between among through into onto over under after before since across around about as than via per against toward towards upon off out up down near behind beyond despite except inside outside past throughout till until".split())
_BE=set("be am is are was were been being get got gotten".split()); _AUX=set("be am is are was were been being get got have has had do does did will would shall should can could may might must".split()); _SUBJ=set("i we you he she it they".split())
_HARD={".","!","?",";",":"}; _OBJ={"obj","dobj","object"}; _PASS={"nsubj:pass","nsubjpass","subjpass"}; _ACL={"acl","acl:relcl","amod","partmod"}; _CONJ={"conj","conj:and","conj:or"}
_MOD={"amod","compound","compound:nn","nummod","poss","nmod:poss","quantmod","flat","flat:name","fixed"}; _PRE=_MOD|{"neg","advmod"}
def _low(i,k): return str(_W[i].get(k,"") or "").lower()
def _dep(i): return _low(i,"d")
def _pos(i): return _low(i,"u")
def _same(i,j): return 0<=i<_N and 0<=j<_N and _W[i].get("s")==_W[j].get("s")
def _hard(i): return _low(i,"t") in _HARD
def _nom(i): return bool(_low(i,"t")) and not _pron(i) and _pos(i).startswith(("n","prop"))
def _pron(i): return _low(i,"t") in _PRON or _pos(i) in {"pron","prp","prp$","wp","wdt","wps","ex"}
def _base(i): return next((_FORM[x] for x in (_low(i,"l"),_low(i,"t")) if x in _FORM), None)
def _auxword(i): return _low(i,"t") in _AUX or _low(i,"l") in _AUX or _pos(i) in {"aux","md","modal"} or _dep(i) in {"aux","auxpass","aux:pass"}
def _part(i):
    t=_low(i,"t"); b=_base(i)
    return bool(b) and not t.endswith("ing") and (_pos(i) in {"vbn","vbd","vbg"} or not (t==b or t==b+"s" or t==b+"es" or (b.endswith("y") and t==b[:-1]+"ies")))
def _passive_aux(v):
    if any(_dep(c) in {"aux:pass","auxpass"} for c in _K[v]): return True
    return _part(v) and any(_same(j,v) and (_low(j,"t") in _BE or _low(j,"l") in _BE) for j in range(v-1,max(-1,v-5),-1))
def _own(v):
    ko=_K[v]; objs=[c for c in ko if _dep(c) in _OBJ and _nom(c)]; ps=[c for c in ko if (_dep(c) in _PASS or _dep(c).startswith("nsubj:pass")) and _nom(c)]
    if objs or ps: return (objs or ps),False
    h=_W[v].get("h",-1)
    if _dep(v) in _ACL and isinstance(h,int) and _same(h,v) and _nom(h): return [h],False
    if any(_dep(c) in _OBJ or _dep(c) in _PASS or _dep(c).startswith("nsubj:pass") for c in ko) or any(_dep(c) in {"ccomp","xcomp","csubj","csubj:pass"} for c in ko): return [],True
    ss=[c for c in ko if _dep(c) in {"nsubj","csubj"} and _nom(c)]; return (ss,False) if _passive_aux(v) and ss else ([],False)
def _anchors(v):
    a,b=_own(v); cur=v; hops=0
    while not (a or b) and hops<7:
        h=_W[cur].get("h",-1)
        if not (isinstance(h,int) and _same(h,cur) and _dep(cur) in _CONJ and _base(h)): break
        cur=h; hops+=1; a,b=_own(cur)
    return a,b
def _group(a):
    r=a
    while _dep(r) in _CONJ and isinstance(_W[r].get("h"),int) and _same(_W[r].get("h"),r) and _nom(_W[r].get("h")): r=_W[r].get("h")
    out=[]; st=[r]
    while st:
        x=st.pop()
        if x not in out: out.append(x); st += [c for c in _K[x] if _dep(c) in _CONJ and _nom(c)]
    return sorted(out)
def _pre_sub(m,n): return [m]+[x for c in _K[m] if c<n and _dep(c) in _PRE and not _pron(c) for x in _pre_sub(c,n)]
def _span(n):
    a=min([n]+[min(_pre_sub(c,n)) for c in _K[n] if c<n and _dep(c) in _MOD and not _pron(c)]); b=n+1
    while b<_N and _same(b,n) and _W[b].get("h")==n and _dep(b) in {"flat","flat:name","fixed"}: b+=1
    return a,b
def _prep_gov(j):
    h=_W[j].get("h",-1)
    if any(_dep(c)=="case" for c in _K[j]) or (isinstance(h,int) and _same(h,j) and (_dep(j) in {"pobj","pcomp"} or _low(h,"t") in _PREPS)): return True
    return any(_low(k,"t") in _PREPS or _pos(k) in {"adp","in","prep"} for k in range(max(0,j-3),j) if _same(k,j))
def _pre(j): h=_W[j].get("h",-1); return _dep(j) in _MOD and isinstance(h,int) and h>j and _same(h,j) and _nom(h)
def _verb_ctx(i):
    if _pos(i).startswith(("v","aux")) or _pos(i) in {"md","modal"} or any(_dep(c) in {"aux","auxpass","aux:pass","obj","dobj","nsubj","nsubj:pass"} for c in _K[i]): return True
    for j in range(i-1,max(-1,i-4),-1):
        if not _same(j,i): break
        if _auxword(j) or _low(j,"t") in _SUBJ: return True
        if _low(j,"u").startswith(("v","aux","n")): break
    return False
def _forward(v):
    s=_W[v].get("s")
    for j in range(v+1,min(_N,v+11)):
        if _W[j].get("s")!=s or _hard(j): break
        t=_low(j,"t"); u=_pos(j)
        if not t or t in {",","-","--"}: continue
        if t in {"that","whether","if"} and u in {"sconj","in","mark"}: return []
        if _nom(j):
            if not (_dep(j) in {"det","det:poss"} or _prep_gov(j) or _pre(j)): return _group(j)
        elif (_base(j) or u.startswith(("v","aux")) or u in {"md","modal","vbd","vbz","vbp","vbf"}) and not (_pre(j) and _dep(j) in {"amod","acl","partmod"}): break
    return []
def _backward(v):
    s=_W[v].get("s")
    for j in range(v-1,max(-1,v-12),-1):
        if _W[j].get("s")!=s or _hard(j): break
        t=_low(j,"t"); u=_pos(j)
        if not t or t in {",","-","--"}: continue
        if _nom(j):
            if not _prep_gov(j): return _group(j)
        elif not (_auxword(j) or u in {"adv","rb","neg","part"} or t in _PREPS or u in {"adp","in","prep"} or _pron(j)) and (_base(j) or u.startswith(("v","aux"))): break
    return []
def _fallback(v):
    if _passive_aux(v): return _backward(v) or _forward(v)
    return _forward(v) or (_backward(v) if _part(v) and _pos(v) not in {"vbd","vbp","vbz","vbf"} and not any(_dep(c) in {"nsubj","nsubj:pass"} for c in _K[v]) else [])
def origins(w):
    global _W,_K,_N; _W=w or []; _N=len(_W); _K=[[] for _ in _W]
    for i,x in enumerate(_W):
        if isinstance(h:=x.get("h",-1),int) and 0<=h<_N and h!=i and _W[h].get("s")==x.get("s"): _K[h].append(i)
    out=[(v,lo,hi) for v in [i for i in range(_N) if _base(i)] for a,b in [_anchors(v)] for x in (a or (_fallback(v) if not b and _verb_ctx(v) else [])) for m in _group(x) for lo,hi in [_span(m)]]
    return sorted(set(out),key=lambda z:(z[1],z[0],z[2]))
