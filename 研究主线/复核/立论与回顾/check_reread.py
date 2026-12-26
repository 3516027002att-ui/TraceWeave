"""Check every frozen exchange proposal, retaining bad strings and empty addresses."""
from extract import *
from make_reread import inputs
from collections import Counter
def analyze():
    verify('全文再读登记');verify('全文再读更正')
    for key,value in inputs().items():assert load(key)==value
    draft=load('5.json')
    draft['20']=draft['20'].replace('if a common motive to invade the rights of other citizens exists,',
        'if a majority of the whole has a common motive to invade the rights of other citizens,')
    assert draft==load('5b.json')
    assert (P/'1.json').read_bytes()==(P/'first.json').read_bytes()
    assert (P/'3.json').read_bytes()==(P/'second.json').read_bytes()
    out={}
    for item in ['1','2','3','4','5b']:
        tag='重读'+item
        for f in ('前','封存'):verify(tag+f)
        rec=load(tag+'/run.json')
        assert rec['exit']==0 and rec['model']=='deepseek-v4.1-flash' and rec['provider']=='opencode-free'
        assert rec['endpoint']=='https://opencode.ai/inference/go/v1'
        assert rec['spec_sha256']==hashlib.sha256((P.parent/'断点两边/自由提议.txt').read_bytes()).hexdigest()
        raw=load(item+'.json');x=load(tag+'/proposal.json')
        mill=item in ['1','2']
        original=load('first.json' if mill else 'second.json')
        changed=[p for p in raw if raw[p]!=original[p]]
        assert changed=={'1':[],'2':['21'],'3':[],'4':['20'],'5b':['20']}[item]
        ids=set(r['id'] for r in x['steps'])
        assert len(ids)==len(x['steps'])<=24
        spans=[];bad=[];links=[];issues=[]
        for row in x['steps']:
            tid=row['id']
            for dep,what,why in row['uses']:
                if dep not in ids or dep==tid or not what or not why:issues.append([tid,dep])
                links.append([dep,tid,what,why])
            for p,s in row['evidence']:
                loc=[m.start() for m in re.finditer('(?='+re.escape(s)+')',raw[p])]
                if not 0<len(s)<=160 or not loc:
                    reason='unresolved'
                    if s.lower() in raw[p].lower():reason='case'
                    if s.replace('have oftener to be','have to be oftener') in raw[p]:reason='word order'
                    bad.append(dict(id=tid,p=p,raw=s,diagnostic=reason))
                spans.append([tid,p,len(s),loc])
        wanted=[]
        def find(p,rx):
            s=raw[p];[m]=list(re.finditer(rx,s))
            a,b=m.span()
            here=[(k,u,u+size) for k,v,size,addr in spans if v==p for u in addr if a<u+size and u<b]
            covered=sum(any(lo<=i<hi for _,lo,hi in here) for i in range(a,b))
            wanted.append(dict(p=p,substring=m.group(),start=a,end=b,overlap=covered,hits=here))
        if mill:
            find('2','the opinion we are endeavouring to stifle is a false opinion')
            find('21',r'any of the received opinions may be (?:true|false)')
            find('21',r'let us assume them to be (?:true|false)')
            find('34','the received opinion may be false, and some other opinion, consequently, true')
            find('34','share the truth between them')
            dst='21';src='2'
        else:
            find('12','Either the existence of the same passion or interest in a majority at the same time must be prevented')
            find('12','having such coexistent passion or interest')
            find('20',r'the (?:more|less) frequently will a majority')
            find('20',r'you make it (?:more|less) probable that a majority of the whole will have a common motive')
            find('20',r'if (?:such a common motive exists|a majority of the whole has a common motive to invade the rights of other citizens)')
            find('20','it will be more difficult for all who feel it to discover their own strength')
            find('20','and to act in unison with each other')
            dst='20';src='12'
        def cited(p):return {t for t,k,_,_ in spans if k==p}
        xlinks=[e for e in links if e[0] in cited(src) and e[1] in cited(dst)]
        claims=[[r['id'],r['claim']] for r in x['steps'] if r['id'] in cited(dst)]
        # Check exact wording only. Absence of a keyword is not semantic absence.
        flat=json.dumps(x,ensure_ascii=False)
        trace={v:flat.count(v) for v in ('力量','实力','自身','一致行动','strength','in unison')}
        out[item]=dict(steps=len(ids),links=len(links),quotes=len(spans),unique=sum(len(t[-1])==1 for t in spans),
                       paths=len(x['paths']),bad=bad,bad_edges=issues,addresses=spans,
                       original_sites=wanted,connections=xlinks,claims=claims,change=changed,literal_mentions=trace)
        print(item,len(ids),len(links),len(spans),out[item]['unique'],[t['diagnostic'] for t in bad],issues,
            [str(t['overlap'])+'/'+str(t['end']-t['start']) for t in wanted])
    return {'全文再读核对.json':out}
if __name__=='__main__':handle(analyze)
