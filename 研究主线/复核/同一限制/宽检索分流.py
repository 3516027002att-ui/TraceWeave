"""复核已读摘录的分流覆盖和原行地址。类别是此次审读记录，程序不裁定语义。"""
from pathlib import Path
from collections import Counter, defaultdict
import json,hashlib

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent.parent
FINDINGS={
 '已订正的旧例': [40,65],
 '限定条件后保留的例子': [1,9,21,22,43,50,131,135],
 '保留歧义或另候原件核验': [3,20,28,68,69,75,86,94,113,129,130,132],
 '明示不据此加分或有防重限制': [5,6,7,8,10,11,17,26,27,31,36,44,45,48,49,52,53,55,56,57,60,64,73,74,77,78,79,84,90,93,95,97,102,103,106,107,110,111,112,114,116,120,121,123,125,128,133,137,138],
 '既定规则下的形式构造或条件命题': [4,12,13,14,19,23,24,25,35,37,38,42,47,51,54,59,61,62,71,72,80,81,82,83,85,89,91,92,100,101,104,105,108,109,122,124,126,127,136],
 '操作次数、算法、术语、观察任务或检验计划': [2,15,16,18,29,30,32,33,34,39,41,46,58,63,66,67,70,76,87,88,96,98,99,115,117,118,119,134],
}
NOTES={
    1:'两趋势同负下同一大小限制，原文方向仍需核。',
    9:'总归因重申不加步，另一份回答仍有可查前提。',
    21:'名簿必须另有操作、资格及接收证据。',
    22:'附加资格下的占用例，不能把同源材料当成两份原始证据。',
    40:'阶段稿已给两个空值。核风险、排除和外查，不给同一观察再记一步。',
    43:'换算能否另算未定，原例仅给比较范围。',
    50:'计算图按合格操作计层，条件不是普遍的作者计步规则。',
    65:'标题下一段的签到表和月报。来源路径为1和2，可核连续研究深度均为1。',
    86:'胡适第87、88段是否另有输入要求仍有歧义。',
    131:'同一门槛排除了两个联合结果，不能证明规则在现实中成立。',
    135:'有第二个逐行比较，静态源码与印刷常量不给执行历史。',
}
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    source=HERE/'直接引用.json'
    rows=json.loads(source.read_bytes())['count_words']
    assert len(rows)==138 and len({r['file'] for r in rows})==80
    assert Counter(n for ids in FINDINGS.values()for n in ids)==Counter(range(1,139))
    groups={n:k for k,ids in FINDINGS.items()for n in ids}
    paths={}
    for name in {r['file']for r in rows}:
        loc=defaultdict(list)
        for i,line in enumerate((MAIN/name).read_text(encoding='utf-8-sig').splitlines(),1):
            loc[digest(line.encode())].append(i)
        paths[name]=loc
    out=[]
    for n,r in enumerate(rows,1):
        addresses=paths[r['file']][r['sha256']]
        assert addresses,(n,r['file'])
        out.append(dict(index=n,document=r['file'],original_line=r['line'],line_sha256=r['sha256'],
                        group=groups[n],comment=NOTES.get(n,'')))
    result=dict(source=digest(source.read_bytes()),summary={name:len(ids)for name,ids in FINDINGS.items()},rows=out)
    path=HERE/'宽检索分流.json'
    if path.exists():assert result==json.loads(path.read_bytes())
    else:
        with path.open('x',encoding='utf8')as f:json.dump(result,f,ensure_ascii=False,indent=1)
    print(result['summary'])
if __name__=='__main__':
    assert __debug__
    main()
