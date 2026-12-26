"""Independent blind alternatives for the joint address and verdict probe."""
import sys,re,json,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import propose as p, frames as frame
from tokenizers import Tokenizer
import numpy as np
EPS=1e-8
METHODS=['near','syntax','ordered','parallel','linked','pure12','link12','linkend']
NUM=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
CUE=re.compile(r'(?i)\b(?:sup[-‐]ported|support(?:s|ed|ing)?|reject(?:s|ed|ing|ion)?|confirm(?:s|ed|ing|ation)?|accept(?:s|ed|ing|ance)?|validat(?:e|ed|es|ing|ion)|unsupported|unconfirmed|pass(?:es|ed)?\s+the\s+test|approv(?:e|es|ed|ing)|established|upheld|verified|substantiated|corroborated|refuted|disconfirmed)\b')
BLOCK=re.compile(r'(?i)\b(?:technical|parental|faculty|institutional|emotional|peer|academic|organizational|organisational|student|customer|perceived|management|social|family|financial|government|leader|supervisor|workplace|political|community|teacher|unverifiable|inconclusive|limited|mixed|insufficient|weak|indirect|partial|partially)\s+$')
SPLIT=re.compile(r'(?i)\b(?:but|whereas|while|yet|however|though|nevertheless|although|contrary|conversely|except|in contrast)\b|[;；]')
SENT=re.compile(r'(?i)[?!。]|\.(?=\s+|$)(?<!\bi\.e\.)(?<!\be\.g\.)(?<!\bet al\.)')
ELL=re.compile(r'(?i)\b(?:is|was|are|were|did|do|does|could|can|has|have)\s+(not)\b(?=\s*[,.;:]|$)')
QUAL=re.compile(r'(?i)\b(?:partial(?:ly)?|partly|in part|unverifiable|inconclusive|insufficient|unable|unclear)\b')
STATS=re.compile(r'\s*(?:\([^()\n]*[0-9]\.[0-9][^()\n]*\)|（[^（）\n]*[0-9]\.[0-9][^（）\n]*）)\s*')
def scoped(s,m,c):
    """A visible grammatical link can block inheritance from a nearby verdict."""
    u,v=m['chain'];a,b=c['span']
    gap=s[v:a] if v<=a else s[b:u]
    short=STATS.sub(' ',gap)
    return bool((frame.subject if v<=a else frame.object_).fullmatch(short))
def gap(a,b):
    l,r=p.between(a,b);return r-l
def candidates(s):
    p.WORD=CUE
    M,C=p.find(s)
    for c in C:
        a,b=c['span'];u=s[a:b].lower();prev=s[max(s.rfind('\n',0,a)+1,a-52):a]
        boundary=max([0]+[k.end()for k in re.finditer(r'(?i)(?:[,;]\s*(?:and\s+)?|and\s+)(?=H[ \t]*[1-9])',prev)])
        if boundary:
            start=a-len(prev)+boundary
            c['neg']=[v for v in c['neg']if v[0]>=start]
            c['qual']=[v for v in c['qual']if v[0]>=start]
            prev=prev[boundary:]
            negative=u.startswith(('reject','unsupported','unconfirmed'))
            c['y']=None if c['qual']or (negative and c['neg'])else -1 if negative or c['neg']else 1
        if u in ('refuted','disconfirmed'):c['y']=None if c['neg']else -1
        if BLOCK.search(prev) or re.search(r"(?i)\b(?:insufficient|unable|inconclusive|unverifiable)\b.{0,22}$",prev):c['y']=None
        if u=='support'and re.match(r'(?i) (?:services?|quality|systems?|factors?|staff|seeking|programs?)\b',s[b:]):c['y']=None
        if c['y']is None:
            c['unresolved']=bool(c['neg']or c['qual']or QUAL.search(prev))
    # Only a complete local verbal ellipsis after a positive decision.
    for m in M:
        stop=m['line'][1]
        for x in ELL.finditer(s,m['span'][1],stop):
            if STATS.sub('',s[m['span'][1]:x.start()]).strip():continue
            if any(c['y']==1 and c['span'][1]<m['span'][0] and not SENT.search(s[c['span'][1]:m['span'][0]])and c['span'][0]>=m['line'][0]for c in C):
                C.append(dict(span=list(x.span(1)),neg=[list(x.span(1))],qual=[],y=-1,ellipsis=True))
    for m in M:
        a,b=m['line'];m['choices']=[j for j,c in enumerate(C)if a<=c['span'][0]<b and c['y']is not None]
        m['unresolved']=[j for j,c in enumerate(C) if a<=c['span'][0]<b and c.get('unresolved') and scoped(s,m,c)]
        m['excepted']=bool(frame.exclude.search(s[max(a,m['chain'][0]-72):m['chain'][0]]))
    N=[dict(span=list(z.span()))for z in NUM.finditer(s)]
    return M,C,N
def winner(votes,values):
    if not votes:return None,[]
    low=min(votes.values());pool=[i for i,v in votes.items()if v[:-1]==low[:-1]and v[-1]-low[-1]<=EPS]
    vals={values[i]for i in pool}
    return (next(iter(vals))if len(vals)==1 else None),pool
def decisions(s,M,C):
    ats=collections.defaultdict(list)
    for i,m in enumerate(M):ats[m['line'][0],m['h']].append(i)
    for i,m in enumerate(M):
        out=m['decisions']={}
        for mode in ('near','syntax','linked'):
            scores={};direct_links=set()
            for a in (ats[m['line'][0],m['h']]if mode=='linked'else [i]):
                if M[a]['unresolved'] or M[a]['excepted']:continue
                for j in M[a]['choices']:
                    f=p.form(s,M[a],C[j])
                    v,direct=frame.features(s,M,C,dict(i=a,j=j,meta=f))
                    if mode=='linked':
                        if scoped(s,M[a],C[j]):
                            direct_links.add(j)
                        elif any(scoped(s,x,C[j]) for x in M if x['line']==m['line'] and x['chain']!=M[a]['chain']):
                            continue
                    value=[f[0]] if mode=='near'else f[3:]+[f[2],f[0]]if mode=='syntax'else v+[f[2],f[0]]
                    if j not in scores or value<scores[j]:scores[j]=value
            if direct_links:scores={j:[0]for j in sorted(direct_links)}
            out[mode]=winner(scores,{k:C[k]['y']for k in scores})
def format_line(s,M,N,ids,nums,a,b):
    stops=[q.end()for q in SENT.finditer(s,a,b)]
    def sent(pos):return sum(t<=pos for t in stops)
    sentences=collections.defaultdict(list);clusters=collections.defaultdict(list)
    for i in ids:
        h=M[i];h['sentence']=sent(h['span'][0]);sentences[h['sentence']].append(i)
    # Outermost parenthesis addresses allow β, standard error and t to remain together.
    opened=[];outer={}
    for j in range(a,b):
        if s[j]in '(（[':opened.append(j)
        elif s[j]in ')）]'and opened:opened.pop()
        if opened:outer[j]=opened[0]
    def quantity(pos):
        return re.search(r'(?i)(?:^|[^\w])(p|t|b|β|se|s\.e\.|z|coefficient|estimate|r2|f|ci)[^a-z0-9]{0,12}$',s[max(a,pos-28):pos])
    packs=[]
    for j in nums:
        n=N[j];x,y=n['span'];sn=n['sentence']=sent(x)
        label=quantity(x);label=label[1].lower()if label else None
        join=False
        if packs:
            k=packs[-1][-1];u=N[k];l,r=u['span']
            mid=s[r:x];same=outer.get(x)is not None and outer.get(x)==outer.get(l)
            seen={N[v]['label']for v in packs[-1]}
            join=sn==u['sentence']and not(SPLIT.search(mid)or p.ID.search(mid))and (
                same and (label is None or label not in seen) or
                (not same and label in ('t','se','s.e.','p','ci','z')and label not in seen and len(mid)<23 and not re.search(r'[()（）]',mid)))
        if not join:
            packs.append([]);clusters[sn].append(len(packs)-1)
        n['label']=label;n['pack']=len(packs)-1
        packs[-1].append(j)
    def distinct(lst):
        return list(dict.fromkeys(M[i]['h']for i in lst))
    def align(groups,targets,q):
        vals=distinct(targets)
        return vals[groups.index(q)] if len(groups)==len(vals) and len(groups)>1 else None
    def compact(sorted_ids):
        return len({tuple(M[i]['chain'])for i in sorted_ids})<=1
    for q,pack in enumerate(packs):
        start=N[pack[0]]['span'][0];end=N[pack[-1]]['span'][1];sn=N[pack[0]]['sentence']
        ordered=align(list(range(len(packs))),ids,q)
        paired=align(clusters[sn],sentences[sn],q)
        solo=distinct(sentences[sn])
        if len(solo)==1:paired=solo[0]
        if not solo:
            possible=[]
            for t in (sn+1,sn-1):
                if clusters[t]or not sentences[t]:continue
                pick=align(clusters[sn],sentences[t],q)
                if len(distinct(sentences[t]))==1:pick=M[sentences[t][0]]['h']
                if pick is not None:possible.append(pick)
            if len(set(possible))==1:paired=possible[0]
        if len(solo)>1 and not compact(sentences[sn]) and paired and len(clusters[sn])!=len(solo):paired=None
        rows={}
        for i in ids:
            h=M[i];u,v=h['span'];l,r=p.between([start,end],[u,v]);mid=s[l:r]
            dist=abs(h['sentence']-sn);change=len(SPLIT.findall(mid))
            others=len(p.ID.findall(mid))
            closed=0
            for pk in packs:
                x,y=N[pk[0]]['span'][0],N[pk[-1]]['span'][1]
                closed+=int(l<=x and y<=r)
            bracket=any(outer.get(u)is not None and outer.get(u)==outer.get(N[w]['span'][0])for w in pack)
            direct=not dist and not change and not others and (bracket or len(mid)<=16)
            grade=[int(not direct),dist,change,int(closed>0),int(others>0)]
            if paired:grade=[int(h['h']!=paired),*grade]
            rows[i]=dict(grade=grade,syntax=[dist,change,others,closed,r-l],distance=r-l)
        yield pack,ordered,paired,rows
def build(s,M,N):
    for line in re.finditer(r'[^\n]+',s):
        a,b=line.span()
        ids=[i for i,m in enumerate(M)if a<=m['span'][0]<b]
        nums=[i for i,m in enumerate(N)if a<=m['span'][0]<b]
        if not nums:continue
        yield from format_line(s,M,N,ids,nums,a,b)
def link(s,M,C,N,records,bloom):
    decisions(s,M,C)
    shapes=[]
    for pack,ordered,paired,rows in build(s,M,N):
        for i,a in rows.items():
            for level in ('12','end'):
                values=[records[j,i]['a'+level]for j in pack if records[j,i]['visible']]
                a[level]=(sum(values)/len(values))if len(values)==len(pack)else None
        shapes.append(dict(members=pack,ordered=ordered,parallel=paired,candidates=rows))
        for j in pack:
            n=N[j];n['picks']={};n['proof']={}
            for key in METHODS:
                stage='end'if key=='linkend'else '12'
                scores={}
                for i,a in rows.items():
                    if key=='near':cost=[gap(n['span'],M[i]['span'])]
                    elif key=='syntax':cost=a['syntax']
                    elif key=='ordered':cost=[int(M[i]['h']!=ordered),*a['syntax']]
                    elif key=='parallel':cost=[int(M[i]['h']!=(paired or ordered)),*a['syntax']]
                    elif key=='linked':cost=a['grade']+[a['distance']]
                    else:
                        if a[stage]is None:continue
                        cost=([]if key=='pure12'else a['grade'])+[-a[stage]]
                    scores[i]=cost
                h,wins=winner(scores,{i:M[i]['h']for i in scores})
                way=key if key in ('near','syntax')else 'linked'
                choices=[M[i]['decisions'][way]for i in wins]
                values={r[0]for r in choices};y=next(iter(values))if h is not None and len(values)==1 else None
                n['picks'][key]=[h,y]
                n['proof'][key]=[wins,sorted({j for v in choices for j in v[1]})]
            n['cluster']=len(shapes)-1
    return shapes
def doc(path,tk,bloom):
    s=(path/'input.txt').read_bytes().decode()
    assert p.sha(path/'input.txt')==path.name
    o=p.read(path/'output.json')
    M,C,N=candidates(s)
    for z in N:z.update(neg=[],qual=[])
    choices=[]
    for m in M:
        choices.append(m['choices'])
        m['choices']=[]
    p.enrich(s,tk,o,M,C+N)
    for m,old in zip(M,choices):m['choices']=old
    records={}
    for j,n in enumerate(N):
        for i,m in enumerate(M):
            if not(m['line'][0]<=n['span'][0]<m['line'][1]):continue
            first,last=(n,m)if n['span'][0]<m['span'][0]else(m,n)
            u,v=first['tokens'];t=last['tokens'][1]-1
            ok=v<=last['tokens'][0] and first['prefix'] and last['prefix']
            records[j,i]=dict(num=j,h=i,query=t,source=[u,v],visible=ok,late_number=last is n)
    for stage in ('12','end'):p.attention(path/'observations.npz',list(records.values()),bloom,stage)
    clusters=link(s,M,C,N,records,bloom)
    assert all(list(n['picks'])==METHODS for n in N)
    return dict(sha=path.name,methods=METHODS,rows=N,mentions=M,cues=C,clusters=clusters,pairs=list(records.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['standard'],['bloom'])
    tokenizer=Tokenizer.from_file('tokenizer.json');tokenizer.no_padding();tokenizer.no_truncation()
    for folder in sorted(Path('data').iterdir()):
        z=doc(folder,tokenizer,sys.argv[1]=='bloom')
        p.put(Path('out')/(folder.name+'.json'),z)
        print(folder.name[:10],len(z['rows']),len(z['pairs']),flush=True)
