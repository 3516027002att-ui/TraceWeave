"""开发实现。依存句法给出产物，承接另查共享主语、明写回指和用途。"""
from itertools import groupby

def links(w, origins):
    t = [z["t"].lower() for z in w]
    l = [z["l"].lower() for z in w]
    u = [z["u"] for z in w]
    s = [z["s"] for z in w]
    accept = {"use","employ","apply","utilize","utilise"}
    order = {"former":0, "latter":1}
    def kind(i):
        return l[i] in accept or t[i] in {"used","uses","using","employed","applied","utilized","utilised"}
    def same(i,j):
        return 0<=i<len(w) and 0<=j<len(w) and s[i]==s[j]
    def bound(i,step):
        k=i+step
        while same(k,i) and t[k] not in {",",";",":","while","whereas",".","though"}:
            k+=step
        return k
    def status(start,end):
        flags=t[start:end]
        neg=any(a in {"not","never","n't","no"} for a in flags)
        modal=any(a in {"may","might","could","can","possibly","perhaps"} for a in flags)
        if modal and neg:return "unknown"
        if neg:return "deny"
        return "possible" if modal else "assert"
    def purpose(a,b):
        return next((i+1 for i in range(a,b-1) if t[i]=="to" and
            (u[i+1] in ("VERB","AUX") or w[i]["d"]=="mark")),None)
    def previous(m):
        return [z for z in origins if max(z[0],z[2]-1)<m and 0<=s[m]-s[z[0]]<=1]
    def ordinal(m):
        choices=[]
        for verb,items in groupby(sorted(previous(m)),key=lambda r:r[0]):
            g=list(items)
            if len(g)==2 and "and" in t[g[0][2]:g[1][1]]:
                choices.append(g)
        if choices:
            return choices[-1][order[t[m]]]
    def send(z,m,v,start,rule):
        if z and v is not None and z[0]!=v:
            yield (*z,m,v,status(start,max(m,v)+1),rule)

    for m in range(len(w)):
        start=bound(m,-1)+1
        end=bound(m,1)
        if t[m] in order:
            if not any(kind(k) for k in range(start,m)):continue
            yield from send(ordinal(m),m,purpose(m+1,end),start,"ordinal")
        if t[m]=="resulting":
            a=b=m+1
            while b<end and u[b] in ("NOUN","PROPN","ADJ","NUM"):b+=1
            op=next((k for k in range(m-1,start-1,-1) if u[k]=="VERB"),None)
            if b>a and u[b-1] in ("NOUN","PROPN") and op is not None:
                prods=[z for z in previous(op) if s[z[0]]==s[op] and "and" in t[z[0]:op]]
                if prods:
                    yield from send((prods[-1][0],a,b),m,op,start,"result")
        if not kind(m):continue
        v=purpose(m+1,end)
        pre=False
        if v is None and start>0 and t[start-1]=="," and same(start-1,m):
            start0=bound(start-1,-1)+1
            v=purpose(start0,start-1)
            pre=v is not None
        if v is None:continue
        stop=end if pre else v-1
        if any(x in order for x in t[m+1:stop]):continue
        pp=previous(m)
        pron=next((k for k in range(m+1,stop) if t[k] in ("it","them")),None)
        if pron is not None:
            if pp:
                yield from send(pp[-1],pron,v,start,"pronoun")
            continue
        if m+1>=stop:
            shared=[z for z in pp if z[0]>=start and ("and" in t[z[0]:m] or "but" in t[z[0]:m])]
            if shared:
                yield from send(shared[-1],m,v,start,"shared")
            continue
        # 先在实际宾语内部寻找后置修饰的产出词，再核前文完整同名项。
        inside=[z for z in origins if m<z[1]<z[2]<=stop and z[2]<=z[0]<stop]
        if len(inside)==1:
            yield from send(inside[0],m,v,start,"direct")
            continue
        k=m+1
        while k<stop and u[k]=="DET":k+=1
        matched=[z for z in pp if t[z[1]:z[2]]==t[k:stop]]
        if matched:
            yield from send(matched[-1],m,v,start,"direct")
