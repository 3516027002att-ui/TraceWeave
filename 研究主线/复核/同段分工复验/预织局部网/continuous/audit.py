"""Post-hoc scope challenge, independent of the original six-role scoring key."""
from pathlib import Path
from xml.etree import ElementTree as ET
from decimal import Decimal as D
import hashlib,json,re,sys
B=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def text(node):return ''.join(node.itertext())
def extra():
    p=B.parent.parent/'后三类补取/w01.xml'
    assert sha(p)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    body=ET.parse(p).getroot().find('body')
    paras=list(body.iter('p'))
    table,=[x for x in body.iter('table-wrap')if x.get('id').endswith('.t004')]
    cells=[[text(c)for c in row]for row in table.iter('tr')]
    assert cells[0][1]=='Evaluation' and cells[1][:4]==['Employers','All','Higher caste','Lower caste']
    assert cells[2][1:4]==['(1)','(2)','(3)']
    assert 'LowerCaste=1 for lower caste workers'in text(paras[35])
    assert sha(B/'text.json')==get(B/'text.lock.json')['score']
    proposed=get(B/'text.json')
    c=proposed['candidates']
    def coef(cell):
        return D(cell.rstrip('*').replace('–','-'))
    out=[]
    for variable,paragraph,number,comparison in [
        ('Practice',38,'α3','less emphasis on lower caste workers’ practice performance'),
        ('Confidence',48,'α5','stronger than that of higher caste workers')]:
        sub=paras[paragraph]
        refs=[x.get('rid')for x in sub.iter('xref') if x.get('ref-type')=='table']
        assert table.get('id') in refs
        clause,=[s for s in re.split(r'(?<=\.) +',text(sub)) if 'columns (2) and (3)'in s.lower()]
        assert comparison in clause
        i,=[j for j,x in enumerate(c['text'])if x==clause]
        definition,=[j for j,x in enumerate(c['text'])if 'coefficient '+number+' measures the differential'in x]
        assert variable.lower() in c['text'][definition].lower()
        row,=[z for z,v in enumerate(cells)if v[0]==variable+'·LowerCaste']
        scores=proposed['scores']['rule'][i]
        allowed=[v for v in c['definition']if v<i]
        winners=[v for v in allowed if scores[v]==max(scores[t]for t in allowed)]
        facts=[coef(cells[row][col])for col in [2,3]]
        assert all(a<0 if 'less emphasis' in comparison else a>0 for a in facts)
        assert all(x!=coef(cells[row][1])for x in facts)
        out.append(dict(paragraph=paragraph,span=c['spans'][i],quote=clause,query=i,target_selected=i in c['target'],
            definition=definition,estimated_roles=winners,unique_without_gate=winners==[definition],
            variable=variable,symbol=number,table=table.get('id'),row=row,columns=[2,3],
            printed=cells[row][2:4],value=[str(a)for a in facts],column1=cells[row][1]))
    assert [obj['target_selected']for obj in out]==[False,True]
    classes=dict(context=[0,2],definitions=[8,9,10,48,49,50],null_hypotheses_and_alternative=[11,51,52],
        practice_interpretation=[16,17,25],baseline=[32,33,34,45,46,47],confidence_subgroups=[56],
        confidence_summary=[57],gap_discussion=[58,61,62])
    flat=[x for members in classes.values()for x in members]
    assert len(set(flat))==len(flat)==25
    assert sorted(flat)==get(B/'text.checked.json')['identified']['other_targets']
    return dict(sources={f:sha(B/f)for f in ['audit.py','audit.md','text.lock.json','text.checked.json']},grouped_for_review=classes,rows=out)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    rec=extra()
    name=B/'extra.json'
    if sys.argv[1]=='write':
        with name.open('x',encoding='utf8')as f:json.dump(rec,f,ensure_ascii=False,indent=1)
    assert get(name)==rec
    print(rec['rows'])
