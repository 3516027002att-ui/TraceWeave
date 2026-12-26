"""有限证据反例。程序只能看到已封存的材料和题，绝不打开阅读器提交。"""
from pathlib import Path
from decimal import Decimal
from dispatch import R, read, write, verify, free
from grade import evaluate
import re,sys
from collections import Counter
def lines(code,pack='full'):
    return dict(t.split('\t',1)for t in (R/'材料'/code/(pack+'.txt')).read_text(encoding='utf8').splitlines()[1:])
def col(d,k,j):
    values=[v.partition('=')[2] for v in d[k].split(' | ')if re.fullmatch(str(j)+r'(x\d+|-\d+)?',v.partition('=')[0])]
    assert len(values)==1,(k,j)
    return values[0]
def act(x):return 'Y' if x else 'N'
def testcases():
    # Article, ID, one local revision, decision computed independently, partial certificate.
    for j in range(2,6):
        yield 'a13','q13',('T3R25',str(j)+'=263',str(j)+'=262'),lambda d:all(col(d,'T3R25',i)=='263' for i in range(2,6)),[['T3R25','263'],['T3R2','2=(1)']]
    yield 'd00','q07',('T3R1','n = 75','n = 76'),lambda d:sum(int(re.search(r'n = (\d+)',col(d,'T3R1',i))[1])for i in (2,3,4))==283,[['T3R1','n = 107) | 4=Cluster 3 (n = 101)']]
    yield 'b02','q05',('T8R13','-0.0028','-0.0028*'),lambda d:'*' in col(d,'T8R13',3),[['T8R1','3=(1)'],['T8R13','3=-0.0028']]
    yield 'b05','q07',('T4R5','0.173**','0.173***'),lambda d:col(d,'T4R5',5).count('*')==2,[['T4R1','5=Model 4'],['T4R5','5=0.173**']]
    yield 'c06','q01',('T4R9','8=-$0.13','8=+$0.13'),lambda d:col(d,'T4R9',8).split()[0]=='-$0.13',[['T4R1','Gap'],['T4R9','$0.13']]
    def diff(d):
        val={col(d,'T4R2',c):Decimal(col(d,'T4R9',c).split()[0][1:])for c in (6,7)}
        assert len(val)==2
        return val['Female']-val['Male']==Decimal('-0.13')
    yield 'c06','q05',('T4R2','6=Male | 7=Female','6=Female | 7=Male'),diff,[['T4R2','3=Female'],['T4R9','6=$4.30'],['T4R9','7=$4.43']]
    def urban(d):
        assert col(d,'T4R1',6)=='Nigeria'
        i,=[c for c in [6,7]if col(d,'T4R2',c)=='Urban']
        return col(d,'T4R8',i)=='69.72%'
    yield 'c03','q04',('T4R2','6=Rural | 7=Urban','6=Urban | 7=Rural'),urban,[['T4R1','Nigeria'],['T4R2','3=Urban'],['T4R8','6=69.72%']]
    def total(d):
        p=list(d)
        assert [x for x in p[:p.index('P81')] if '3.58' in d[x]]==['A1']
        return re.search(r'from the perspective of total motivation, the mean value of the post-test was ([0-9.]+),',d['A1'])[1]=='3.58'
    yield 'd05','q09',('A1','total motivation, the mean value of the post-test was 3.58','total motivation, the mean value of the post-test was 3.59'),total,[['A1','in terms of intrinsic motivation, the mean value of the post-test was 3.58'],['A1','total motivation'],['P81','3.58']]
    # Controls in which the original literal rule must see the change.
    yield 'b03','q13',('T2R21','8=289','8=298'),lambda d:col(d,'T2R21',8)=='289',[['T2R1','Matched'],['T2R21','8=289']]
    yield 'd05','q05',('T5R6','7=0.696','7=0.697'),lambda d:all(Decimal(col(d,'T5R'+str(i),7))>Decimal('0.696') for i in range(2,18)),[['T5R1','7=CITC'],['T5R6','7=0.696'],['P51','0.696']]
def altered(doc,k,old,new):
    assert doc[k].count(old)==1 and old!=new
    return {**doc,k:doc[k].replace(old,new)}
def survives(doc,evidence):
    return all(k in doc and s in doc[k] for k,s in evidence)
def cases():
    verify(R/'阅读前.json')
    out=[]
    keys=read(R/'核验键.json')
    for code,num,edit,probe,ev in testcases():
        q,=[r for r in keys[code] if r['id']==num]
        d=lines(code)
        changed=altered(d,*edit)
        actual=act(probe(d))
        other=act(probe(changed))
        assert actual==q['ref']['full']!=other,(code,num)
        row=dict(id=num,answer=actual,reason='按所交短引作答',evidence=ev)
        score=evaluate(q,'full',d,[row],'located')
        assert score['recovered'],(code,num,score)
        assert survives(d,ev)
        weak=survives(changed,ev)
        assert weak==((code,num) not in {('b03','q13'),('d05','q05')}),(code,num)
        # Does a citation re-open the whole necessary row? Test separately.
        touched=edit[0]in {k for k,s in ev}
        assert touched and not survives(changed,[[edit[0],d[edit[0]]]])
        out.append(dict(code=code,id=num,question=q['question'],old=actual,new=other,edit=list(edit),
                        original_score=score['recovered'],partial=ev,unaltered_quotes=weak,row_reopen_detects=touched))
    assert len(out)==13 and len({(r['code'],r['id'])for r in out})==10
    assert sum(r['unaltered_quotes']for r in out)==11
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    assert free()>330
    out=cases()
    if sys.argv[1]=='--make':write(R/'引文未变.json',out)
    assert out==read(R/'引文未变.json')
    print(len(out),Counter(r['unaltered_quotes']for r in out),len({r['code'] for r in out}))
