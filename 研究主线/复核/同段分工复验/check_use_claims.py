"""After verifying the original submissions, compare hypothetical reports in memory only."""
import contextlib
import inspect
import io
import sys
from copy import deepcopy
from pathlib import Path
from stage_scores import H, sealed, read, digest
from check_choices import save
import check_reader as old

CASES=[
    ('u02',1,'再指同一图','同一框架由另一份独立模型和另一张图再次验证。'),
    ('u07',2,'子图','把图2(a)当成列出27个中心城市的分图。'),
    ('d12',26,'操作','按算术平均把月度指数汇总成季度指标。'),
    ('t11',9,'方向','令z=0后的运行计划需要的车组比原来少。'),
]
CONTROL='原文同一图再次出现。这是同一模型的第二处指引。'


def check_material():
    for name in ['盲读齐备','阅读登记','提议齐备','核验前总封存']:
        sealed(H/(name+'.json'))
    trace=read(H/'原段重查.json')
    p=trace['u02_0']
    assert p['direct_targets']==['pone.0335960.g001']*2
    assert p['paragraph'].endswith('The conceptual model is shown as Fig 1.')
    assert '(c) 27 major cities' in trace['u07_1']['caption']
    assert 'shown in Fig 2(c)' in trace['u07_1']['paragraph']
    assert 'in the form of geometric average' in trace['d12_12']['paragraph']
    assert 'shown in Fig 3 is larger than the train operation plan shown in Fig 2' in read(H/'原件逐处.json')['t11']['paragraphs'][4]['text']
    assert digest(Path(old.__file__))==read(H/'盲读齐备.json')['files']['check_reader.py']
    assert inspect.getsource(old.check).count("x.get('use')")==1
    assert 'no_use' in inspect.getsource(old.check)
    return {k:read(H/'逐处阅读'/k/'result.json') for k in read(H/'readers.json')}


def scores(submissions):
    valid=read(H/'answers.json')
    locations=read(H/'盲读位置.json')
    trials=read(H/'逐处复算.json')['articles']
    n=first=both=entries=0
    for k,arr in submissions.items():
        flags=[]
        for q,t,record in zip(arr,valid[k]['slots'],locations[k],strict=True):
            assert (q['p'],q['i'],q['f'])==(record['p'],record['i'],record['choice'])
            flags.append(int(q['f']==t['j']))
        assert flags==trials[k]['reader']
        n+=len(flags);first+=sum(flags)
        for pair in trials[k]['methods']['b_T']['pairs']:
            i,j=pair['i'],pair['j']
            ok=flags[i]and flags[j]
            assert ok==pair['reader']
            entries+=1;both+=ok
    assert (first,n,both,entries)==(600,637,251,271)
    return [first,n,both,entries]


def replay(submissions,expected_no_use):
    # The original hash and provenance checks always read the real files.
    # Only the in-memory rows supplied to the location evaluator differ.
    seen=set()
    orig=old.read
    def inputs(path):
        real=orig(path)
        if path.name=='result.json' and path.parent.parent==H/'逐处阅读':
            k=path.parent.name
            seen.add(k)
            for a,b in zip(real,submissions[k],strict=True):
                assert set(a)==set(b) and all(a[q]==b[q]for q in a if q!='use')
            return deepcopy(submissions[k])
        if path==H/'盲读收件.json' and expected_no_use:
            assert real['totals']['no_use']==0
            real['totals']['no_use']=expected_no_use
            real['docs']['t11']['no_use']=expected_no_use
        return real
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            old.read=inputs
            old.check()
        finally:
            old.read=orig
    assert seen==set(submissions) and len(seen)==33
    import ast
    totals=ast.literal_eval(out.getvalue().split('}')[0]+'}')
    assert (totals['no_use'],totals['strict'],totals['both_unique'])==(expected_no_use,637,620)
    return dict(strict=totals['strict'],both_unique=totals['both_unique'],
                empty=totals['no_use'],address=scores(submissions))


def check():
    data=check_material()
    orig=replay(data,0)
    answer=read(H/'answers.json')
    evidence=read(H/'全篇逐字重查.json')
    tags=[*CASES,('u02',1,'保留原意',CONTROL),('t11',9,'空白','')]
    out=[]
    for k,i,tag,text in tags:
        alt=deepcopy(data)
        row=alt[k][i]
        assert row['f']==answer[k]['slots'][i]['j']
        assert not any(m['doc']==k and m['index']==i for m in evidence['exceptions'])
        assert row['use'] and row['use']!=text
        olduse=row['use'];row['use']=text
        stats=replay(alt,int(not text))
        assert (orig==stats)==bool(text)
        out.append(dict(doc=k,index=i,kind=tag,actual=olduse,constructed=text,result=stats))
    sealed(H/'盲读齐备.json')
    save('只换用途',dict(oldcheck=digest(Path(old.__file__)),reference=orig,tests=out))
    print(orig,[(q['kind'],q['result']['empty'])for q in out])


if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--check']
    check()
