"""Freeze input for a second, predicate-level audit of same-version claims."""
import json,sys
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_bytes())
def build():
    a=read('早年核对.json');b=read('核对.json');c=read('联合核对.json')
    assert not a['compare'] and not b['second_errors']
    frames={**a['frames'],**b['frames']}
    assert len(frames)==25
    out={}
    for row in [*a['claims'],*c['rows']]:
        if row['kind']=='moderate':continue
        q,j=row['q'],row['idx'];sign=1 if row['kind']=='plus' else -1
        key=q+('+' if sign==1 else '-')
        frame=frames[q]
        o=out.setdefault(key,dict(sgn=sign,states={name:[v['percent'],v['points']] for name,v in frame['states'].items()},claims=[]))
        assert len(o['states'])==50 and all(len(v[1])==len(frame['head']) for v in o['states'].values())
        addr=row.get('line',row.get('address'))
        o['claims'].append([addr,j,'total',row['n']])
        for name in row['named']:
            assert name in o['states']
            o['claims'].append([addr,j,'name',name])
    return json.dumps(out,ensure_ascii=False,indent=1).encode()
if __name__=='__main__':
    data=build();f=HERE/'合查输入.json'
    if '--create' in sys.argv:
        with f.open('xb') as handle:handle.write(data)
    assert data==f.read_bytes()
    a=json.loads(data);print(len(a),sum(len(o['claims']) for o in a.values()),sum(1 for o in a.values() for v in o['claims'] if v[2]=='total'),max(len(o['claims']) for o in a.values()))
