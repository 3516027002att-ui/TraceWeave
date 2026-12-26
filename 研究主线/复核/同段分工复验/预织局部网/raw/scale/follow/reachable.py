"""Exact attainable sets, keeping sealed textual grades, visibility, pack tying and decision projections fixed."""
from graphs import *
from collections import defaultdict,Counter
def solve(groups):
    # A latent output per pack. Constraints couple items within that pack only.
    # Empty slots model an explicit abstention and score zero.
    def bound(cells,field):
        out=0;witness=[]
        for pack,items in cells.items():
            candidates=items[0][field]
            assert all(x[field]==candidates for x in items)
            hits=[(sum(u['target']==y for u in items),str(y),y)for y in candidates]
            n,_,pick=max(hits,default=(0,'',None))
            out+=n;witness.append([pack,len(items),n,pick])
        return out,witness
    def every(items,field):return sum(t['target']in t[field]for t in items)
    answer={}
    for kind in ['id','sign','joint']:
        c=Counter();rows=[]
        for key,items in groups.items():
            packs=defaultdict(list)
            for u in items:
                def convert(x):
                    h,y=x
                    return h if kind=='id'else y if kind=='sign'else (h,y)
                row=dict(target=convert(u['target']))
                for field in ('free','eligible','top','observed','base'):
                    row[field]=sorted(set(map(convert,u[field])),key=str)
                packs[u['pack']].append(row)
            a=[v for t in packs.values()for v in t];witness={}
            vals={}
            for field in ('free','eligible','top','observed','base'):
                vals[field]=every(a,field)
                vals[field+'_pack'],witness[field]=bound(packs,field)
                assert vals[field]>=vals[field+'_pack']
            assert vals['free']>=vals['eligible']>=vals['top']>=vals['observed']==vals['observed_pack']
            assert vals['free_pack']>=vals['eligible_pack']>=vals['top_pack']>=vals['observed_pack']
            assert vals['base']==vals['base_pack']
            event=dict(key=key,n=len(a),packs=len(packs),counts=vals,
                       all={f:v==len(a)for f,v in vals.items()},witness=witness)
            rows.append(event)
            c.update(vals);c.update({'groups_'+k:int(v)for k,v in event['all'].items()})
            c.update(dict(n=len(a),groups=1,packs=len(packs)))
        answer[kind]=dict(totals=dict(c),proof=rows)
    return answer
def diagnose(folder,m):
    score=read(folder/(m+'_b.json'))
    base=folder/'blind'/m;seal=read(base/'seal.json')
    source=base/seal['tag'];assert sha(source/'done.json')==seal['receipt']
    groups={};tally=Counter();counts=Counter();trans=[]
    for k,d in score['docs'].items():
        h=d['hash'];f=source/(h+'.json')
        assert sha(f)==score['proposals'][h]
        e=read(f);M=e['mentions']
        for g in d['paragraphs']:
            if not g['primary']:continue
            key=k+'@'+str(g['p']);items=groups[key]=[]
            for t in g['items']:
                if t['status']!='eligible':continue
                r=e['rows'][t['row']];assert r['span']==t['pos'] and r['picks']==t['picks']
                idx=r['cluster'];pack=e['clusters'][idx];assert t['row'] in pack['members']
                free=pack['candidates']
                possible={u:z for u,z in free.items()if z['12']is not None}
                best=min((z['grade']for z in possible.values()),default=None)
                top={u:z for u,z in possible.items()if z['grade']==best}
                def addresses(pool):
                    return sorted(set((M[int(j)]['h'],M[int(j)]['decisions']['linked'][0])for j in pool),key=str)
                item=dict(pos=t['pos'],pack=idx,target=(t['h'],t['y']),free=addresses(free),eligible=addresses(possible),top=addresses(top),
                          base=[tuple(t['picks']['linked'])],observed=[tuple(t['picks']['link12'])])
                assert len({a[0]for a in item['free']})==len(item['free']) # identical H maps to the same linked decision
                if item['observed'][0][0]is None:
                    item['observed']=[]
                elif item['observed'][0] not in item['top']:raise ValueError((key,item))
                if item['base'][0][0]is None:item['base']=[]
                if not top:counts['empty']+=1
                if len(item['top'])>1:counts['ties_id']+=1
                if len({a[1]for a in item['top']})>1:counts['ties_sign']+=1
                if len(top)>1:counts['ties_address']+=1
                if len(item['free'])>1:counts['possible_codes']+=1
                a=item['target']in item['base'];b=item['target']in item['observed']
                if item['base']!=item['observed']:
                    trans.append(dict(key=key,value=t['value'],a=a,b=b,**item))
                    counts['changes']+=1
                    counts['gain'if b and not a else 'loss'if a and not b else 'other']+=1
                items.append(item)
    q=solve(groups)
    a=q['joint']['totals']
    assert score['reports']['primary']['full']['link12']==a['groups_observed'] and score['reports']['primary']['hits']['link12']==a['observed']
    return dict(file=sha(folder/(m+'_b.json')),coverage=dict(counts),transitions=trans,projections=q,groups=groups)
def check():
    # One pack, two distinct H, one sign. All free items separately feasible, no common ID exists.
    items=[dict(pack=0,target=(h,1),free=[('1',1),('2',1)],eligible=[('1',1),('2',1)],top=[('1',1)],observed=[('1',1)],base=[('1',1)])for h in ('1','2')]
    demo=solve({'case':items})
    assert demo['joint']['totals']['free']==2 and demo['joint']['totals']['free_pack']==1
    assert demo['sign']['totals']['groups_free_pack']==1 and demo['joint']['totals']['groups_free_pack']==0
    items[1]['pack']=1
    assert solve({'case':items})['joint']['totals']['groups_free_pack']==1
def run(write):
    check()
    for z in (X,X/'extra'):
        out={m:diagnose(z/'joint',m) for m in K}
        result=json.loads(json.dumps(dict(code=sha(Path(__file__)),by=out)))
        f=z/'joint/reach.json'
        if write:put(f,result)
        assert read(f)==result
        print(z.name,sha(f))
        for m,d in out.items():
            print(m,d['coverage'],[[u,v]for u,v in d['projections']['joint']['totals'].items()if u not in ('groups_eligible','groups_eligible_pack','eligible','eligible_pack')])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
