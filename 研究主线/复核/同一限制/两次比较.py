"""复查同一版本的源稿与 PDF 摘录。仅验静态引用和构造，不运行原论文程序。"""
from pathlib import Path
from tempfile import gettempdir
from decimal import Decimal as D
from statistics import median
import json,sys,hashlib,re,subprocess
HERE=Path(__file__).resolve().parent
ROOT=Path(gettempdir())/'openo1_huself_20261219'
def verify(rmd,pdf):
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha(rmd)=='5677e3944ca23ee600852d0ccccbda020021cc50a69a77d9dc658133ac1f3c56'
    assert sha(pdf)=='7bcbdf6b9ecd3a9383cafd03238299676f3e37f9b69e3447b011f21dc65f7858'
    src=['']+rmd.read_text(encoding='utf8').splitlines()
    text=subprocess.check_output(['pdftotext','-f','22','-l','22','-enc','UTF-8',str(pdf),'-']).decode('utf8')
    text=' '.join(s.strip()for s in text.splitlines()if s.strip() and not s.strip().isdigit())
    ops={}
    for i in [1249,1252,1258,1519,1522,1528]:
        f,a,b=re.fullmatch(r'\s*(\w+)\s*=\s*(\w+)\s*-\s*(\w+),\s*',src[i]).groups()
        ops[i]=[f,a,b]
    for i in [1249,1519]:
        assert ops[i+9][1:]==[ops[i][0],ops[i+3][0]]
        assert 'Self_Good' in ops[i][1] and 'Self_Neutral' in ops[i][2] and 'Other_Good' in ops[i+3][1] and 'Other_Neutral' in ops[i+3][2]
    vals=['0.08','-0.09','0.18']
    for signal in vals:
        assert 'median = '+signal+',' in src[1377] and 'median = '+signal+',' in text
    assert 'The difference between these two effects (median = 0.18,' in src[1377]
    assert 'median = -19,' in src[1628]and 'median = -19,'in text
    first,second,reported=map(D,vals)
    assert first-second==D('.17')!=reported
    ex1,ex2=D('.084'),D('-.094')
    assert [round(v,2)for v in (ex1,ex2,ex1-ex2)]==[first,second,reported]
    x=[7,8,9];y=[-10,-9,-8];yp=[-8,-10,-9]
    assert sorted(y)==sorted(yp)
    delta=lambda a,b:[v-w for v,w in zip(a,b,strict=True)]
    assert median(delta(x,y))==17 and median(delta(x,yp))==18
    return dict(sha256=dict(rmd=sha(rmd),pdf=sha(pdf)),operations=ops,inline_constants={1377:vals,1628:['-19']},
                printed_difference=str(first-second),rounding_example=[str(v)for v in (ex1,ex2,ex1-ex2)],
                constructed_hundredths=dict(x=x,y=y,yp=yp,before=delta(x,y),after=delta(x,yp)))
if __name__=='__main__':
    assert __debug__
    r=verify(*([Path(p)for p in sys.argv[1:]]if len(sys.argv)>1 else [ROOT.with_suffix('.rmd'),ROOT.with_suffix('.pdf')]))
    data=json.dumps(r,ensure_ascii=False,indent=1)+'\n'
    path=HERE/'两次比较.json'
    if path.exists():assert path.read_text(encoding='utf8')==data
    else:
        with path.open('x',encoding='utf8') as f:f.write(data)
    print(r['constructed_hundredths'],r['rounding_example'])
