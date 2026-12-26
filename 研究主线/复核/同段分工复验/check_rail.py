"""Same printed result, a disclosed calculation and a different comparison. No model inference."""
from itertools import product
from lxml import etree as ET
from tokenizers import Tokenizer
from stage_scores import H, digest, sealed, read, TKN
from check_choices import save
import sys


def raw(el):
    return " ".join("".join(el.itertext()).split())


def body():
    for name in ['核验前总封存','盲读齐备','原位续接封存']:sealed(H/(name+'.json'))
    record=read(H/'原件范围.json')['t11']
    xml=H/record['path']
    assert digest(xml)==record['sha']=='1f511f9bf03175e94417ae39493e3cf89c7647242e0e29ea5ceca72533fed193'
    t=ET.parse(str(xml))
    nodes=t.xpath('/article/body//p')
    text=[raw(p)for p in nodes]
    assert all(s in text[17]for s in ['5 pairs of 6-car trains','6 pairs of 8-car trains','4 pairs of 6-car','z is the offset time'])
    assert all(s in text[18]for s in ['without cycle is the number of rolling stocks required','downward direction is 3.',
       'the total number of rolling stocks required to implement the train operation plan is 6.',
       'the number of trains minus the number of train cycles.','the number of trains is 30, and the number of train cycles is 24.',
       'Accordingly, the fleet size is 6.'])
    assert all(s in text[19]for s in ['the number of trains unchanged','let z=0','first come, first turn back',
        'shown in Fig 3 is larger than the train operation plan shown in Fig 2','further proves the necessity'])
    assert 'number of trains running minus the number of circulations' in text[26]
    assert 'uniqueness' in text[31] and 'departing' in text[31]
    eq=t.xpath('/article/body//disp-formula')
    assert [raw(f.find('label')) for f in eq[:12]]==['('+str(j)+')' for j in range(1,13)]
    menu=[raw(e)for e in eq[11].xpath('.//*[local-name()="munder"]')]
    assert len(menu)==4 and menu[0]==menu[2] and 'r′' in menu[0]
    assert all('γ' in raw(eq[i])and '≤1' in raw(eq[i])for i in (10,11))
    table=[[raw(q)for q in e.xpath('./td|./th')]for e in t.xpath('//table-wrap[label="Table 9"]//tr')]
    assert table[0][0]=='Train composition' and [q[0]for q in table[1:]]==['6','8']
    info=read(H/'原件逐处.json')['t11']['paragraphs']
    reader=read(H/'readers.json')['t11']
    answers=read(H/'answers.json')['t11']['slots']
    claimed=read(H/'逐处阅读/t11/result.json')
    scans=read(H/'全篇逐字重查.json')['exceptions']
    for i in (3,4):
        direct=[s.get('rid')for s in nodes[i+15].xpath('./xref')]
        assert direct==info[i]['targets']
        assert ''.join(text[i+15].split())==''.join(info[i]['text'].split())
    assert [s['j']for s in answers[4:11]]==[4,4,4,4,23,23,4]
    assert [s['f']for s in claimed[4:11]]==[4,16,4,4,23,23,4]
    assert read(H/'地址.json')['t11']['ids'][16].endswith('t009')
    missing,=[a for a in scans if a['doc']=='t11'and a['index']==5]
    assert missing['mark_options']==1 and missing['cap_options']==[16] and missing['correct']==4
    assert digest(TKN)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tok=Tokenizer.from_file(str(TKN))
    def encode(p):return tok.encode(p,add_special_tokens=False)
    edits=[]
    for i,start,new,positions in [(3,'is 6.','is 7.',[212,276]),(3,'is 24.','is 23.',[267]),
                        (3,' minus the number of train cycles',' plus the number of train cycles',[228]),
                        (4,' is larger than ',' is smaller than ',[175])]:
        paragraph=reader['p'][i]
        assert paragraph==read(H/'qwenpack.json')['t11']['p'][i]
        assert paragraph.count(start)==len(positions)
        orig=encode(paragraph);other=encode(paragraph.replace(start,new))
        assert len(orig.ids)==len(other.ids)=={3:278,4:207}[i]
        changed=[j for j,(a,b)in enumerate(zip(orig.ids,other.ids,strict=True))if a!=b]
        assert changed==positions,(i,changed)
        def get(q,j):
            l,r=q.offsets[j]
            return [l,r,q.ids[j]]
        edits.append(dict(p=i,source=start,edited=new,positions=positions,
            before=[get(orig,j) for j in positions],after=[get(other,j) for j in positions]))
    # Local signed counts under an explicit matching assumption. This is not a timetable generator.
    assert 2*(5+6+4)==30 and 30-24==6
    trials=[]
    for total in range(1,6):
        for picked in product([0,1],repeat=total):
            directly=sum(1 for v in picked if not v)
            indirectly=total-sum(picked)
            assert directly==indirectly
            trials.append([total,sum(picked),directly,indirectly])
    # Attaching two links to one receiving departure breaks this equality.
    assert sum(1 for n in [2,0,0] if n==0)==2 and 3-sum([2,0,0])==1
    # Positive reference count and total are used only for comparison, not physical feasibility.
    cases=[[cycles,30-cycles,(30-cycles)>6] for cycles in (23,24,25)]
    assert [q[-1]for q in cases]==[True,False,False]
    # Same published tuple for two candidate accounting histories. Different failure behavior.
    response=[]
    for total,claimed_count,observed_cycles in [(30,6,24),(30,6,23)]:
        response.append(dict(total=total,claim=claimed_count,source=observed_cycles,
              direct=total-observed_cycles,derived=total-(total-claimed_count)))
    assert response[0]['direct']==response[0]['derived']==6
    assert (response[1]['direct'],response[1]['derived'])==(7,6)
    record=dict(xml=record,anchor_indices=[17,18,19,26,31],formula12_printed_limits=menu,table9=table,
        xml_ids=[info[j]['targets']for j in (3,4)],answer=[v['j']for v in answers[4:11]],
        submitted=[v['f']for v in claimed[4:11]],edits=edits,assignments=len(trials),
        directions=cases,reconstruction=response,tokenizer_sha=digest(TKN))
    save('车组与接续',record)
    print('XML, formulas, 7 marks, 4 edits, 62 arithmetic cases, two accounting paths OK')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--check']
    body()
