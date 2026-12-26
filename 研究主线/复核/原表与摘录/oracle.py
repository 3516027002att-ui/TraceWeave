"""Independently read selected print cells with ElementTree; keep all source discrepancies."""
from xml.etree import ElementTree as ET
from decimal import Decimal as D
from collections import Counter
from pathlib import Path
from dispatch import R,read,sha
import re
# These are expectations, keyed by publisher's actual table number, row and physical column.
RUN={
'a13':{3:{(3,1):'ESG',(3,2):'0.056***',(5,3):'0.030**',(7,1):'S',(7,4):'0.019**',(9,5):'0.038***',(25,1):'Observations',**{(25,j):'263' for j in range(2,6)}},
       4:{(3,1):'ESG×MW',(3,2):'4.211*'},7:{(3,2):'SYS-GMM',(3,3):'DIF-GMM',(4,2):'0.014***',(4,3):'0.026*'}},
'b02':{2:{(1,2):'Mean',(1,3):'Std. Dev.',(2,2):'16.167',(3,2):'11.692',(2,3):'2.326',(3,3):'1.296',(10,2):'0.053',(11,2):'-0.176'},
       3:{(5,1):'(4) Big-4',(1,5):'4',(16,1):'(15)Firm size',(16,5):'0.401'},
       4:{(4,1):'ABEM(J)',(4,3):'0.1063*'},8:{(4,1):'ABEM(J)',(4,3):'0.5672***',(13,1):'ABEM(J)*IBD',(13,3):'-0.0028'}},
'c03':{4:{(1,6):'Nigeria',(2,6):'Rural',(2,7):'Urban',(8,1):'Endowment effect (share)',(8,6):'69.72%',(8,7):'81.09%',(8,2):'80.85%',(8,3):'49.43%'}},
'd00':{1:{(2,1):'Age',(2,3):'21.2 years (SD= 1.7)',(3,3):'38.0%',(4,3):'62.0%'},
       3:{(1,2):'Cluster 1 (n = 75)',(1,3):'Cluster 2 (n = 107)',(1,4):'Cluster 3 (n = 101)',(2,4):'15.53 (4.68)',(3,2):'6.07 (0.84)'}},
'b03':{1:{(2,3):'No WP (N = 149)',(2,4):'WP (N = 287)'},
       2:{(1,2):'Pooled',(1,8):'Matched',(2,8):'CSA (4)',(2,10):'AgI (5)',(2,12):'CSA (6)',(4,1):'WP',(5,1):'AgI',
          (4,2):'0.612***',(4,8):'0.473***',(4,10):'0.865***',(4,12):'0.161**',(5,12):'0.361***',(20,1):'R-square',(20,2):'0.612',(21,8):'289'},
       3:{(6,6):'0.161***',(6,8):'0.161***'},4:{(2,1):'ATT',(2,2):'0.680***'}},
'c06':{1:{(3,3):'N = 2,539,229 (51.4%)'},4:{(1,8):'Mean Gender Gap in Advertised Hourly Pay',(2,6):'Male',(2,7):'Female',(5,1):'18–29',
       (5,8):'-$0.31 CI: -$0.26. -$0.37',(9,1):'60+',(9,6):'$4.30 CI: $4.28 - $4.31',(9,7):'$4.43 CI: $4.41 - $4.44',(9,8):'-$0.13 CI: $0.02, -$0.23'}},
'd05':{5:{(1,7):'CITC',(2,8):'0.910',(6,3):'Q12',(6,7):'0.696'},6:{(4,4):'0.691'},
       8:{(10,1):'Total',(10,4):'2.77',(10,5):'0.68'},9:{(8,1):'Intrinsic',(8,4):'3.58',(8,5):'0.94',(10,1):'Total',(10,4):'3.58',(10,5):'0.69'},
       12:{(2,4):'61.20',(3,4):'62.23'},13:{(2,4):'68.06',(3,4):'61.71'}},
'b05':{3:{(15,4):'67.61***'},2:{(2,3):'0.274'},4:{(1,4):'Model 3',(1,5):'Model 4',(3,5):'-0.196*** (0.055)',(4,5):'-0.205** (0.094)',(5,4):'0.258*** (0.082)',(5,5):'0.173** (0.074)'}}}
def flatten(node):
    for br in node.iter('break'):
        assert not br.text or br.text.isspace()
        br.text=' '
    return ' '.join(''.join(node.itertext()).split())
def independent(k):
    source=read(R/'结构.json')['stats'][k]['source']
    p=R/source/(k+'.xml')
    assert sha(p)==read(p.with_suffix('.json'))['sha256']
    tr=ET.parse(p)
    grid={};table_order=[]
    for t in tr.find('body').iter('table-wrap'):
        num=int(re.search(r'\d+',flatten(t.find('label')))[0])
        table_order.append(num)
        if num not in RUN[k]:continue
        # Carry horizon of each occupied column down to the last row covered.
        last={}
        for ri,row in enumerate(t.find('.//table').iter('tr'),1):
            col=0
            for c in row:
                if c.tag not in ['td','th']:continue
                col+=1
                while last.get(col,0)>=ri:col+=1
                n=int(c.get('colspan','1'));h=int(c.get('rowspan','1'))
                grid[num,ri,col]=flatten(c)
                for j in range(col,col+n):
                    assert last.get(j,0)<ri
                    last[j]=ri+h-1
    checked={}
    for num,items in RUN[k].items():
        for (r,c),want in items.items():
            val=grid[num,r,c]
            assert val==want,(k,num,r,c,val,want)
            checked[f'T{num}R{r}C{c}']=val
    return table_order,checked
def check(keys):
    assert set(keys)==set(RUN)
    out={}
    for k in keys:
        order,cells=independent(k)
        raw=(R/'材料'/k/'full.txt').read_text(encoding='utf8').splitlines()[1:]
        lines=dict(t.split('\t',1)for t in raw)
        assert order==[int(t[1:]) for t in lines if re.fullmatch('T[0-9]+',t)]
        for z,val in cells.items():
            name,col=z.split('C')
            s=next(v.split('=',1)[1] for v in lines[name].split(' | ') if re.match(col+r'(?=x|-|=)',v))
            assert s==val,(k,z,s,val)
        earlier=[]
        for q in keys[k]:
            if q['kind']!='H':continue
            before=list(lines)[:list(lines).index(q['p'])]
            needle=q['focus'].lstrip('$').rstrip('%').replace(',','')
            found=[p for p in before if re.search(r'(?<![\d.])'+re.escape(needle)+r'(?!\d|\.\d)',re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',lines[p]))]
            earlier.append(dict(id=q['id'],p=q['p'],focus=q['focus'],blocks=len(before),literal_candidates=found,
                                outcome=q['ref']['full'],evidence=q['proof']['full']))
        out[k]=dict(table_order=order,cells=cells,earlier=earlier)
    assert out['b05']['table_order']==[3,1,2,4]
    assert D('4.43')-D('4.30')==D('0.13') and D('0.13')!=D('-0.13')
    assert D('0.865')*100-D('0.05')>D('85.5') and round(D('69.72'))==70
    assert 75+107+101==283 and 149*2==298 and 287+149==436 and 289+149!=436
    return out
if __name__=='__main__':
    assert __debug__
    out=check(read(R/'核验键.json'))
    print('checked',sum(len(z['cells']) for z in out.values()),'cells in',len(out),'articles')
    print('negative H with literal candidates',[(k,r['p'],r['focus'],r['literal_candidates'])for k,x in out.items()for r in x['earlier'] if r['outcome']=='N' and r['literal_candidates']])
