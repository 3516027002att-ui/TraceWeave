"""从旧稿中的中文四段重建取表、两两投影与条件损失。不把给定口径当成语义预测。"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json,re

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent.parent
def quoted(name):
    return [s[2:]for s in (MAIN/(name+'.md')).read_text(encoding='utf8').splitlines()if s.startswith('> ')]
def canon(table):
    return [sorted(Counter((row[i],row[j])for row in table).items()) for i,j in combinations(range(3),2)]
def loss(numbers):
    avg=F(sum(numbers),len(numbers))
    return dict(prediction=str(avg),mse=str(sum((avg-x)**2 for x in numbers)/len(numbers)))
def audit():
    rows=quoted('从后文找回被配错的依据')
    check=next(t for t in rows if t.startswith('我在复核稿'))
    a,b=map(int,re.findall(r'\d+',check))
    texts=[next(t for t in rows if t.startswith(p))for p in ['甲版','乙版','用一','用二']]
    versions={}
    for t in texts[:2]:
        matrix=[]
        for name,avg,margin in re.findall(r'([一二]号表)的平均成本取(复核稿|原报告)，边际成本取(复核稿|原报告)',t):
            matrix.extend([(name,'平均',avg),(name,'边际',margin)])
        assert len(set(matrix))==4
        versions[t[:2]]=matrix
    assert canon(versions['甲版'])==canon(versions['乙版'])
    cases=[]
    for ending in texts[2:]:
        label=re.search(r'我只用([一二]号表)平均成本栏',ending)[1]
        cap=int(re.search(r'不足(\d+)卢比',ending)[1])
        assert a-b==cap
        for version,matrix in versions.items():
            source,=[src for tab,field,src in matrix if (tab,field)==(label,'平均')]
            used=source=='复核稿'
            # 公开的数值判断模型与另造的放行规则分别求组内变化。
            probes=[]
            for fee in [0,900,1099,1100,1101]:
                observations=[]
                for signed in [False,True]:
                    less=b+fee<a
                    observations.append((less, (signed if used else True) and less))
                probes.append(dict(fee=fee,branches=observations))
            def effective(k):
                return any(r['branches'][0][k]!=r['branches'][1][k]for r in probes)
            cases.append(dict(version=version,end=ending[:2],table=label,source=source,
                              cap=cap,path=1+int(used),numeric=1+int(effective(0)),
                              clearance=1+int(effective(1)),probes=probes))
        assert {r['source']for r in cases[-2:]}=={'复核稿','原报告'}
    assert [r['path']for r in cases]==[2,1,1,2]
    assert all(r['numeric']==1 and r['path']==r['clearance']for r in cases)
    changed=quoted('后文是补了一步还是讲清了前一步')
    assert any('指我这次复核的结果' in s for s in changed)
    bounds={}
    for key in ['path','numeric','clearance']:
        pre=[r[key]for r in cases]
        post=[r[key]for r in cases if r['source']=='复核稿']
        bounds[key]=dict(before=[min(pre),max(pre)],after=[min(post),max(post)],**loss(pre))
    assert bounds['path']['mse']=='1/4'and bounds['numeric']['mse']=='0'
    # 不把这里另造的许可输出写成原文。原文只给了必要条件，算术比较另按固定模型。
    return dict(common=check,versions=versions,quoted=texts,cases=cases,bounds=bounds)
if __name__=='__main__':
    assert __debug__
    result=audit()
    path=HERE/'取数.json'
    data=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if path.exists():assert path.read_text(encoding='utf8')==data
    else:
        with path.open('x',encoding='utf8')as f:f.write(data)
    print(result['bounds'])
