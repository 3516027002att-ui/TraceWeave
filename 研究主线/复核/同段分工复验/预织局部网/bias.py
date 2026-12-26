"""Within-candidate diagnostics after the first screen. No reranking claims on future data."""
from judge import get,put,sha,B,labels,decide,sys,Counter
def same_bags(rows,k):
    z=get(B/(k+'.input.json'))
    d={}
    for i,row in enumerate(rows):
        if row['label'][0]!='F':continue
        idx={n:t for n,t in zip(z['paths'][i],z['ids'][i],strict=True)}
        q=z['slots'][i][6]
        d[(row['label'],i//28)]=Counter(idx[v]for v in q)
    return [d['F'+v+'b'+j,o]==d['F'+v+'s'+j,o] for v in 'PC'for j in '12' for o in (0,1)]
def one(rows,score):
    index={}
    for i,(r,s) in enumerate(zip(rows,score,strict=True)):
        index[r['label'],i//28]=dict(zip(r['order'],s,strict=True))
    out={}
    for tag in 'RMF':
        agree=firstlast=both=averaged=0
        top=Counter()
        for i in range(28):
            r=rows[i]
            if r['label'][0]!=tag:continue
            a,b=score[i],score[i+28]
            h1=decide(a,list(range(6)),1e-8)
            h2=decide(b,list(range(6)),1e-8)
            top[h1]+=1;top[h2]+=1
            agree+=int(h1==h2 and h1!='-')
            firstlast+=int(h1 in (0,5))+int(h2 in (0,5))
            z=[(u+v)/2 for u,v in zip(a,b[::-1],strict=True)]
            averaged+=int(decide(z,r['order'],1e-8)==r['target'])
            both+=int(h1!='-' and h2!='-' and r['order'][h1]==r['order'][5-h2]==r['target'])
        out[tag]=dict(same_slot=agree,ends=firstlast,both=both,averaged=averaged,slots=[top[t]for t in [0,1,2,3,4,5,'-']])
    for label in ['same','other']:
        raw=[]
        for theme in 'PC':
            v=theme if label=='same' else ('C'if theme=='P'else'P')
            for style in '12':
                for o in [0,1]:
                    def diff(t):
                        r=index['F'+theme+t+style,o]
                        return r[v+'b']-r[v+'s']
                    a,b=diff('b'),diff('s')
                    raw.append([a,b,(a>1e-8 and b< -1e-8),int((a-b)>2e-8)-int((b-a)>2e-8)])
        out[label]=dict(raw=raw,correct=sum(t[2]for t in raw),positive=sum(t[3]>0 for t in raw),negative=sum(t[3]<0 for t in raw),
            all_styles_both_orders=sum(all(t[3]>0 for t in raw[u:u+4])for u in [0,4]))
    out['later']=[]
    for item in ['Pd*','Cd*']:
        seen=[]
        for tag in 'RM':
            for o in [0,1]:
                pair=index[tag+item,o]
                seen.append(decide(list(pair.values()),list(pair),1e-8))
        out['later'].append(seen)
    return out
def build():
    rows=labels()
    raw=get(B/'predictions.json')
    assert get(B/'predictions.lock.json')['output']==sha(B/'predictions.json')
    out={}
    for k,methods in raw.items():
        trials={name:one(rows,s)for name,s in methods.items()}
        out[k]=dict(bags=same_bags(rows,k)if k!='text'else None,score=trials)
    return out
def view(out):
    for k,data in out.items():
        print(k,data['bags'],'R slots/agree/ends/avg, M avg, F paired right/wrong theme, F single, p50')
        for n,q in data['score'].items():
            r=q['R']
            if n in ('mean12','mass12','max4','rule','word1') or q['same']['positive']>=7 or r['averaged']>=6:
                print(n,r['slots'],r['same_slot'],r['ends'],r['averaged'],q['M']['averaged'],
                    q['same']['positive'],q['other']['positive'],q['same']['correct'],q['later'])
        print('maxpos',max(x['same']['positive']for x in data['score'].values()),'maxavg',max(x['R']['averaged'] for x in data['score'].values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    assert sha(B/'bias.md')=='c9a77914f8b98db9c1797b6b504ce7bdf2aeb1cc76a9972bc625b81e5e9da84b'
    out=build()
    pins={k:sha(B/k)for k in ['bias.md','bias.py','results.lock.json','judge.lock.json']}
    rec=dict(pins=pins,detail=out)
    name=B/'bias.json'
    if sys.argv[1]=='write':put(name,rec)
    assert rec==get(name)
    view(out)
