"""检索原有专题对两篇成本构造稿的直接引用。只登记旧稿，不读取任何试验答案。"""
import json,re,hashlib
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent.parent
SOURCES=('从后文找回被配错的依据','后文是补了一步还是讲清了前一步')
IGNORE={'采用复核稿就多一层吗','同一条规则倒过来说为什么不多一步','旧稿哪些数会跟着变'}
EXTRA=r'只有低于\s*1100|不足\s*1100|接入费|2202.{0,13}1102|(?:1100|均值).{0,28}复核稿|复核稿.{0,22}均值'
WORDS=r'另算一|新增(?:一|了|的工作|的是|关系|工作|动作|推|一层)|新做了|多算一(?:步|项|层)|多了一(?:层|步|条|项)|(?:记|加|计)(?:作|为|上)?(?:一|两)(?:步|项推进|层|次推进|次新增)|接长一|算两次|有效推进|算一步'

def audit():
    files=sorted(x for x in MAIN.glob('*.md') if x.stem not in IGNORE)
    manifest=HERE/'范围.json'
    if manifest.exists():
        names=json.loads(manifest.read_bytes())['names']
        files=[MAIN/name for name in names]
    else:
        with manifest.open('x',encoding='utf8') as f:
            json.dump(dict(names=[p.name for p in files]),f,ensure_ascii=False,indent=1)
    edges=[];hints=[];words=[]
    for file in files:
        for n,line in enumerate(file.read_text(encoding='utf-8-sig').splitlines(),1):
            if line.startswith('**2026-12-23 订正')or line.startswith('**2026-12-23 复核')or '采用复核稿就多一层吗.md' in line or '同一条规则倒过来说为什么不多一步.md' in line:continue
            def record(match):
                return dict(file=file.name,line=n,span=[match.start(),match.end()],excerpt=line[max(0,match.start()-36):match.end()+60],sha256=hashlib.sha256(line.encode('utf8')).hexdigest())
            for name in SOURCES:
                for match in re.finditer(r'\((?:\./)?'+re.escape(name)+r'\.md(?:#[^)\s]*)?\)',line):
                    edges.append(dict(**record(match),to=name))
            if match:=re.search(EXTRA,line):hints.append(record(match))
            if match:=re.search(WORDS,line):words.append(record(match))
    groups=dict(links=edges,cost=hints,count_words=words)
    summary={key:dict(documents=len(set(x['file']for x in rows)),records=len(rows))for key,rows in groups.items()}
    summary.update(scope=len(files),sources=dict(Counter(e['to']for e in edges)))
    print(summary)
    print('cost',sorted(set(r['file']for r in hints)))
    print('links',sorted(set(r['file']for r in edges)))
    data=json.dumps(dict(summary=summary,**groups),indent=1,ensure_ascii=False)+'\n'
    path=HERE/'直接引用.json'
    if path.exists():
        old=json.loads(path.read_bytes())
        def ids(rows):
            return Counter((x['file'],x['sha256'],tuple(x['span']))for x in rows)
        for key,rows in groups.items():
            if ids(old[key])!=ids(rows):
                print('changed',key,ids(old[key])-ids(rows),ids(rows)-ids(old[key]))
                raise AssertionError(key)
    else:
        with path.open('x',encoding='utf8')as f:f.write(data)
if __name__=='__main__':
    assert __debug__
    audit()
