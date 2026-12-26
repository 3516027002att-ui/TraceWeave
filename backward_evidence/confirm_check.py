"""Read-only local integrity check for all four trials. No network or model."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(path):
    with path.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(name):
    return json.loads((ROOT/('confirm_'+name+'.json')).read_text(encoding='utf8'))
def main():
    p=read('lock')['protocol']
    for k,v in p['code'].items():assert digest(ROOT/(k+'.py'))==v,k
    assert digest(ROOT/'confirm_lock.json')=='9c5047e09ef6f822bc2d85a20210f0062bbda4c9ed7f66213e334a7055917c29'
    online=read('online_lock')['protocol']
    verify=read('verify_lock')['protocol']
    adapt=read('transfer_lock')['protocol']
    assert adapt['orig']==digest(ROOT/'confirm_results.json')
    assert adapt['aggregate']==digest(ROOT/'confirm_aggregate.py')
    assert adapt['transfer']==digest(ROOT/'confirm_transfer.py')
    assert online['code']==digest(ROOT/'confirm_online.py')
    assert verify['code']==digest(ROOT/'confirm_verify.py')
    assert verify['online_results']==digest(ROOT/'confirm_online_results.json')
    assert online['references']==[digest(ROOT/('confirm_'+name)) for name in
               ['trace.jsonl','transfer_trace.jsonl','results.json','transfer_results.json']]
    summary=read('summary')
    assert summary['input']==adapt['orig'] and summary['summary_script']==adapt['aggregate']
    for part in ('','transfer_','online_','verify_'):
        result=read(part+'results')
        assert result['lock']==digest(ROOT/('confirm_'+part+'lock.json'))
        assert result['trace']==digest(ROOT/('confirm_'+part+'trace.jsonl'))
        assert read(part+'resource')['exit']==0
        print(part or 'primary',result['lock'],result['trace'])
    total=0
    with (ROOT/'confirm_verify_trace.jsonl').open(encoding='utf8') as v, (ROOT/'confirm_online_trace.jsonl').open(encoding='utf8') as o:
        for part in ('','transfer_'):
            with (ROOT/('confirm_'+part+'trace.jsonl')).open(encoding='utf8') as src:
                for line in src:
                    sample=json.loads(line)
                    for scope,old in sample['scopes'].items():
                        checked=json.loads(next(v))
                        online=json.loads(next(o))
                        assert not online['caps'] and online['id']==checked['id']==sample['id']
                        assert online['scope']==checked['scope']==scope
                        assert online['dataset']==checked['dataset']==sample['dataset']
                        assert len(checked['rows'])==online['distinct']==old['goals']
                        assert [r[0] for r in checked['rows']]==old['each_kept']
                        for k,cuts,l,u in checked['rows']:
                            assert all(k&z for z in cuts) and l>=1 and u>=1
                        total+=len(checked['rows'])
        assert next(v,None) is next(o,None) is None
    assert total==29402
    print('Integrity verified:',total,'distinct prefixes. Full source replay in confirm_verify.py.')
if __name__=='__main__':main()
