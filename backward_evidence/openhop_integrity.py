"""Read-only, standard-library checks for the original OpenHop artifacts.
Does not load a model/tokenizer, read the underlying dataset or rerun timing.
Use openhop_verify.py separately for rescoring from source documents.
"""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,math,statistics
ROOT=Path(__file__).resolve().parent
PIN={
 'openhop_lock.json':'29baf640c3988ac1ab923a190e6e87f20ba51b0e899ef569d7d32ae19492e2a3',
 'openhop_cal.json':'38b4615753ce8e46299b39a1db074777e6eda281eb721f625be86619b24a40a4',
 'openhop_audit.json':'a4dd288034035aa99aa9716f268c40df57d5982575dfc6a891b9d9ad6f96dda9',
 'openhop_timing.json':'31d2f6b5df51a1cabbaa74893cfe0fadbe058b42165c4a447dba8cd30887e7a9',
 'openhop_verify.json':'ad2645a849a5ee2204ca36c31c62c734cce4324cb6efdd530bf99ab2e6c8edd0',
 'resource_openhop_time.json':'39ea5b52b89a7c50d8d90861c2ecaf038aa446d7f4e7ca36748da802294b8777',
 'resource_openhop_audit.json':'9c05bb120419c1b9ce902485bcfef816a979a616284d91e05c44125821fc2868',
 'resource_openhop_verify.json':'548177076b98a9030b1d0932f14e217c0bcf21a491a7eb481e1c4478c9ddef51'}
def digest(name):
    with (ROOT/name).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(name):return json.loads((ROOT/name).read_text(encoding='utf8'))
def close(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
def percentile(raw,p):
    v=sorted(raw);j=(len(v)-1)*p
    return v[math.floor(j)]*(1-j%1)+v[math.ceil(j)]*(j%1)
def require_fields(a,b,fields):
    for k in fields:assert a[k]==b[k],(k,a[k],b[k])
def run():
    if not __debug__:raise RuntimeError('Do not disable assertions')
    for name,ref in PIN.items():
        assert digest(name)==ref,name
        if name.startswith('resource'):assert load(name)['exit']==0
    p=load('openhop_lock.json');c=load('openhop_cal.json');a=load('openhop_audit.json')
    t=load('openhop_timing.json');v=load('openhop_verify.json');design=load('openhop_design.json')
    assert t['lock']==v['lock']==a['lock']==c['sha']==PIN['openhop_lock.json']
    assert a['cal']==t['cal']==PIN['openhop_cal.json']
    assert v['script']==digest('openhop_verify.py') and a['cases_sha']==digest('openhop_cases.jsonl')
    assert design['source']==v['source']==p['source']==load('openhop_linear.json')['source']
    for name,ref in p['hash_files'].items():assert digest(name)==ref,name
    for name,model in design['models'].items():
        f='openhop_'+name+'.txt'
        assert model['sha']==digest(f) and model['bytes']==(ROOT/f).stat().st_size
    n=a['stats']['n']
    assert v['splits']==dict(design=design['statistics']['q'],cal=c['unique'],audit=n)
    assert sum(v['splits'].values())==7405 and c['invalid']==0
    tags=set(p['methods'])
    for name in p['conf_models']:
        for kind in ('rank','prob','bytes'):
            cut=-math.inf
            for level in p['alphas_pct']:
                point=c['thresholds'][name][kind][str(level)]
                assert point['n']==c['unique']
                assert point['k']==math.ceil((point['n']+1)*(100-level)/100)
                assert cut<=point['threshold']
                cut=point['threshold']
                tags.add(f'cal/{name}/{kind}/{level}')
    totals=defaultdict(Counter);pairs=defaultdict(Counter);seen=set();new=0
    stats=Counter();packs=Counter()
    with (ROOT/'openhop_cases.jsonl').open(encoding='utf8') as src:
        for j,line in enumerate(src):
            uid,ok,fresh,gold,records=json.loads(line)
            assert uid not in seen and set(records)==tags
            assert int(hashlib.sha256(('OpenO1 7: '+uid).encode()).hexdigest()[:8],16)%10>=5
            if j<t['n']:assert uid==t['questions'][j]
            seen.add(uid);new+=fresh
            stats.update(n=1,invalid=1-ok,gold=gold)
            for label,(hit,ids,bs,sel) in records.items():
                assert ok or not hit
                assert hit in (0,1) and ids>=0 and bs>=0
                if label in p['methods']:
                    assert len(set(sel))==len(sel) and all(type(k)==int and k>=0 for k in sel)
                    assert ids<=256 and bs<=1024
                    count=len(sel)
                else:
                    assert type(sel)==int and sel>=0
                    count=sel
                    packs[label]+=int(hit and ids<=256 and bs<=1024)
                    if label.endswith('/5'):
                        old=records[label[:-1]+'10']
                        assert old[0]<=hit and old[1]<=ids and old[2]<=bs and old[3]<=count
                assert not hit or count>=gold
                totals[label].update(n=1,all=hit,gold=gold,sentences=count,ids=ids,bytes=bs,
                    em=int(hit and count==gold),empty=int(count==0),over256=int(ids>256 or bs>1024))
            for label in a['paired']['contrasts']:
                x,y=label.split(' - ')
                diff=records[x][0]-records[y][0]
                pairs[label].update(wins=int(diff>0),losses=int(diff<0),n=1,novel=fresh*diff)
    require_fields(stats,a['stats'],stats)
    assert len(seen)==n==v['summary']['n']
    assert new==v['summary']['unseen']==a['paired']['new_titles']
    assert v['comparisons']==len(p['methods'])*n
    for label,count in totals.items():
        fixed=label in p['methods']
        row=a['rows']['256/'+label if fixed else label]
        require_fields(row,count,count)
        assert close(row['rate'],count['all']/n)
        for k in ('ids','bytes','sentences'):assert close(row['avg_'+k],count[k]/n)
        if fixed:
            require_fields(row,v['primary'][label],v['primary'][label])
            for k in ('all','n','ids','bytes'):
                assert row[k]==sum(v['groups'][x+'/'+label][k] for x in ('bridge','comparison'))
                assert row[k]==sum(v['groups'][x+'/'+label][k] for x in ('overlap','no_title_overlap'))
    for name,pair in pairs.items():
        other=a['paired']['contrasts'][name]
        require_fields(pair,other,['wins','losses'])
        require_fields(pair,v['contrasts'][name],['wins','losses','n'])
        assert close((pair['wins']-pair['losses'])/n,other['diff'])
        assert close(pair['novel']/new,other['new_titles'])
    for limit in p['budgets']:
        for label in p['methods']:
            row=a['rows'][str(limit)+'/'+label]
            assert row['n']==n and row['all']<=a['stats']['feasible_'+str(limit)]
            assert row['ids']<=n*limit and row['bytes']<=n*4*limit
        e,l,b=[a['costs'][str(limit)+'/'+kind] for kind in ('eager','lazy','floor')]
        for k in ('native_ids','calls','bytes_in'):assert e[k]>=l[k]>=b[k]
        assert b['native_ids']>=a['rows'][str(limit)+'/skim']['ids']
    assert a['stats']['equal_lazy']==n*3*len(p['budgets'])
    assert a['stats']['equal_cal']==n*(len(tags)-len(p['methods']))
    assert t['n']==len(t['questions'])==128 and t['rounds']==7
    for name,row in t['methods'].items():
        assert len(row['sum_ms'])==t['rounds'] and len(row['per_question_ms'])==t['n']
        median=statistics.median(row['sum_ms'])
        assert close(row['median_batch_ms'],median) and close(row['avg_ms'],median/t['n'])
        assert close(row['p50_ms'],statistics.median(row['per_question_ms']))
        assert close(row['p95_ms'],percentile(row['per_question_ms'],.95))
    print('PASS',dict(splits=v['splits'],invalid=stats['invalid'],primary=n*len(p['methods']),
          calibrated=n*(len(tags)-len(p['methods'])),contrasts=len(pairs),timing_methods=len(t['methods'])))
    print('Calibrated hits within both primary limits, without repacking:',dict(sorted(packs.items())))
if __name__=='__main__':run()
