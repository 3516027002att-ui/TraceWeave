"""Post-answer diagnostics only. No revisions to any scores or seals."""
import re,sys,json,hashlib
from collections import Counter
from pathlib import Path
from dispatch import verify

D=Path(__file__).resolve().parent
def file_id(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def load(f):return json.loads((D/(f+'.json')).read_bytes().decode('utf-8-sig'))
def spans(s):
    ps=set(map(int,re.findall(r'P(\d+)',s)))
    x=re.sub(r'P\d+','',s)
    return ps,set(re.findall(r'\d+(?:\.\d+)?',x)),set(re.findall(r'(?=([\u4e00-\u9fff]{4}))',x))
def predict(rows):
    # Takes only the actual questions, never the answer records.
    tests=[]
    for t in rows:
        k,s=t['kind'],t['question']
        notes=[]
        if k=='D':
            guess='N' if re.search(r'仅|只|表\s*\d',s) else 'Y'
        elif k=='R':
            guess='U' if re.search('问实际|问原始样本',s) else 'decided'
        else:
            target,values,words=spans(s)
            assert len(target)==1
            for u in rows:
                p,n,w=spans(u['question'])
                if u['kind']=='D' and target<=p and min(p)<min(target) and n<=values and w&words:
                    notes.append([u['id'],sorted(w&words)])
            guess='Y' if notes else 'U'
        tests.append(dict(id=t['id'],kind=k,prediction=guess,clues=notes))
    return tests
def audit():
    for name in ('阅读前','开答前','located收件','free收件'): verify(name+'.json')
    records=load('独立复算')
    assert not records['differences']
    assert all(file_id(k)==v for k,v in records['digests'].items())
    keys=load('核验键')
    predictions=[]
    costs=[]
    for code in keys:
        prefix='材料/'+code+'/'
        tasks=load(prefix+'tasks')
        assert all(set(t)=={'id','kind','question'} for t in tasks)
        assert tasks==sorted(tasks,key=lambda q:hashlib.sha256((code+'|'+q['question']).encode()).hexdigest())
        for m in ('full','short'):
            data=load('提交/located/'+code+'_'+m+'_1/run')
            assert data['input_unchanged']
            assert data['inputs']=={'article.txt':file_id(prefix+m+'.txt'),'tasks.json':file_id(prefix+'tasks.json')}
            assert data['spec_sha256']==file_id('定位题.txt')
            costs.append([data['minimum'],data['maximum']])
        for out in predict(tasks):
            q,=[x for x in keys[code]if x['id']==out['id']]
            orig=q['ref']['full']
            kind=out['kind']
            label={'D':orig,'R':('decided' if orig!='U' else 'U'),'H':q['ref']['short']}[kind]
            predictions.append(dict(code=code,**out,label=label,hit=out['prediction']==label))
    totals={}
    for k in 'DHR':
        subset=[r for r in predictions if r['kind']==k]
        totals[k]=dict(n=len(subset),match=sum(r['hit']for r in subset),
                       confusion=dict(Counter(r['label']+'-'+r['prediction'] for r in subset)),
                       misses=[r['code']+'.'+r['id']for r in subset if not r['hit']])
    # Supplemental filter by exact table address before grouping. Adjudication remains frozen.
    items=[]
    for r in records['rows']:
        if r['phase']!='free' or r['which']!='full' or r['choice']=='no_file':continue
        c=r['code']
        q,=[t for t in keys[c]if t['id']==r['id']]
        r0,=[z for z in records['runs'] if z['received'] and z['code']==c and z['phase']=='free' and z['which']=='full']
        base='提交/free/'+c+'_full_'+str(r0['attempt'])+'/'
        assert file_id(base+'result.json')==load('free收件')['files'][base+'result.json']
        src=load(base+'result')
        found=[(i,d) for i,d in r['matches'] if q['t']=='U' or src[i]['t']==q['t']]
        assert len(found)<=1
        exact=len(found)==1
        sign=exact and found[0][1]['choice']==q['ref']['full']
        assert not r['recovered'] or sign
        label=('verified' if r['recovered'] else 'unmatched' if not exact else
               'wrong_direction' if not sign else 'no_local_proof')
        items.append(dict(code=c,id=r['id'],entry=found[0][0] if exact else None,
                           original=r['choice'],case=label))
    assert len(items)==27
    visibility=load('缺交诊断')
    both=visibility['results']['located_all']['all']['fixed']['by_tier']
    changes=load('表格移位复核')
    assert changes['program']==file_id('table_shift.py') and changes['key']==file_id('核验键.json')
    assert all(file_id('材料/'+c+'/full.txt')==v for c,v in changes['source_sha'].items())
    # Only the changed question pairs have opposite binary labels under the declared reading.
    changed=[k for k,v in changes['details'].items() if v['status']!=v['original']]
    assert all(v['original']=='N'for v in changes['details'].values())
    ids={q['code']+'.'+q['id'] for q in predictions if q['kind']=='H'}
    assert changes['details'].keys()<=ids
    return dict(hashes={k:file_id(k) for k in ['独立复算.json','缺交诊断.json','核验键.json','表格移位复核.json',Path(__file__).name]},
        shortcut=totals,rows=predictions,free_full=dict(counts=dict(Counter(x['case'] for x in items)),cases=items),
        located={k:[v['n'],v['full']['V'],v['short']['V']]for k,v in both.items()},
        text_blind_bound=dict(flipped=len(changed),paired_exact=0,
                     all_15_max_correct=2*len(changes['details'])-len(changed)),
        located_mib=[min(x[0]for x in costs),max(x[1]for x in costs)])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    result=audit()
    data=(json.dumps(result,ensure_ascii=False,indent=1)+'\n').encode()
    path=D/'题面与焦点诊断.json'
    if sys.argv[1]=='make':
        with path.open('xb')as f:f.write(data)
    assert path.read_bytes()==data
    print(result['shortcut'],result['free_full']['counts'],result['located'],result['text_blind_bound'])
