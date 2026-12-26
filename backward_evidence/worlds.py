"""Controlled relation binding. Independent world generator, rendering and surface parser.
Python 3.12. No language model or human labeler is needed to verify these worlds.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import random
import re

# Each full message is an assertion or a pending report. Pending does not mean false.
# The context always contains exactly one confirmed value per key, by construction.
PHRASES = {
 'seen': [
   ('消息已经证实', '消息尚待证实'),
   ('此事已经确认', '此事仍待确认'),
   ('记录核实无误', '记录有待核实'),
   ('经查情况属实', '情况暂时不明'),
   ('该说法已获证实', '该说法未经证实'),
   ('这项安排已定', '这项安排待定'),
 ],
 'new': [
   ('现已得到证实', '目前尚未证实'),
   ('这一点可以确定', '这一点无法确定'),
   ('已被正式确认', '还未正式确认'),
   ('核查结果为真', '仍需继续查证'),
 ],
 'scope': [
   ('并非尚未确认', '并非已经确认'),
   ('并非仍待核实', '并非核实无误'),
   ('不能说尚未证实', '不能说已经证实'),
   ('并不是有待确认', '并不是已经确认'),
 ],
}
# 'scope' is a stress test, separate from ordinary held-out paraphrases.
ENTITIES = {'seen': ('赵钱孙李周吴郑王冯陈林何', '红蓝黄绿白黑', '东西南北上下'),
            'new':  ('张罗胡许徐马朱刘丁江方宋', '青紫灰橙棕粉', '左右前后甲乙')}
TEMPLATE = {
 'seen': (('{}队拿到{}牌','{}队持有{}牌','{}队领到{}牌'),
          ('{}牌通往{}厅','{}牌对应{}厅','{}牌去{}厅')),
 'new':  (('{}队分得{}牌','{}队抽中了{}牌'),
          ('{}牌的目的地是{}厅','{}牌需前往{}厅'))
}
QUERIES = {'seen':['{}队拿的是什么牌，应去哪个厅？','{}队领了哪张牌，该去哪个厅？'],
           'new':['{}队的牌色和目的厅分别是什么？','{}队持哪种牌，要到哪一厅？']}
# n = number of independently generated base worlds. No group straddles splits.
SPLITS = {
 'train': (512, 3, 'seen','seen','seen'),
 'dev':   (128, 3, 'seen','seen','seen'),
 'iid':   (96, 3, 'seen','seen','seen'),
 'names': (96, 3, 'new','seen','seen'),
 'style': (96, 3, 'seen','new','new'),
 'both':  (96, 3, 'new','new','new'),
 'long':  (96, 5, 'new','new','new'),
}
VARIANTS = ('base','team','rule','irrelevant')
ENTITY_RE = re.compile(r'([\u4e00-\u9fff])([队牌厅])')
@dataclass(frozen=True)
class Record:
    split: str
    group: int
    variant: str
    text: str
    n: int
    target: str
    subjects: tuple[str,...]
    objects: tuple[str,...]
    kinds: tuple[int,...]
    truth: tuple[int,...]
    proof: tuple[int,int]
    answer: tuple[str,str]
    stops: tuple[int,...]
    qstart: int
    qend: int
    family: tuple[int,...]

def parse(text):
    """Surface-only candidate segmentation. No status dictionary or generator inputs."""
    *clauses,query=text.split('。')
    target,=re.findall(r'(.)队',query)
    starts,stops,keys,vals,kinds=[],[],[],[],[]
    at=0
    for c in clauses:
        starts.append(at)
        at+=len(c)+1
        stops.append(at-1)
        (k,x),(v,y)=ENTITY_RE.findall(c)
        kinds.append({('队','牌'):0,('牌','厅'):1}[x,y])
        keys.append(k)
        vals.append(v)
    return tuple(keys),tuple(vals),tuple(kinds),tuple(stops),target,at,len(text)-1

def generate(seed=181217, splits=None):
    rng=random.Random(seed)
    signatures=set()
    result=[]
    for split,(count,n,names,style,pol) in (SPLITS if splits is None else splits).items():
        out=[]
        while len(out)<count:
            teams,colors,halls=[rng.sample(list(pool),n) for pool in ENTITIES[names]]
            # Each value has a plausible but unconfirmed competitor. No bijection is assumed.
            options=[rng.sample(colors,2) for _ in teams]+[rng.sample(halls,2) for _ in colors]
            a,b=options[0]
            row=n+colors.index(a)
            other=n+colors.index(b)
            if options[row][0]==options[other][0]:
                continue   # both interventions change the correct destination
            labels=teams+colors
            signature=tuple(sorted((k,*v) for k,v in zip(labels,options)))
            if signature in signatures:continue
            signatures.add(signature)
            phrases=PHRASES[pol]
            family=[rng.randrange(len(phrases)) for _ in labels]
            shuffled=[(i,j) for i in range(2*n) for j in range(2)]
            rng.shuffle(shuffled)
            pred=[rng.choice(TEMPLATE[style][int(i>=n)]).format(labels[i],options[i][j]) for i,j in shuffled]
            q=rng.choice(QUERIES[style]).format(teams[0])
            group=len(out)
            cases=[]
            changes=[None] if split in ('train','dev') else [None,0,row,1]
            for variant,change in zip(VARIANTS,changes):
                chosen=[int(i==change) for i in range(2*n)]
                statuses=[int(j==chosen[i]) for i,j in shuffled]
                sentences=[s+'，'+phrases[family[i]][1-ok]+'。' for s,(i,j),ok in zip(pred,shuffled,statuses)]
                text=''.join(sentences)+q
                keys,vals,kinds,stops,target,start,end=parse(text)
                # Gold labels from world state, never by parsing status strings.
                card=options[0][chosen[0]]
                r=n+colors.index(card)
                hall=options[r][chosen[r]]
                proof=(shuffled.index((0,chosen[0])),shuffled.index((r,chosen[r])))
                assert target==teams[0] and (vals[proof[0]],vals[proof[1]])==(card,hall)
                assert keys[proof[0]]==target and keys[proof[1]]==card
                assert all(statuses[p] for p in proof)
                cases.append(Record(split,group,variant,text,n,target,keys,vals,kinds,tuple(statuses),proof,
                    (card,hall),stops,start,end,tuple(family[i] for i,j in shuffled)))
            if len(cases)>1:
                assert all(Counter(c.text)==Counter(cases[0].text) for c in cases)
                assert cases[0].answer==cases[3].answer
                assert cases[0].answer[1]!=cases[1].answer[1] and cases[0].answer[1]!=cases[2].answer[1]
                assert cases[0].answer[0]!=cases[1].answer[0] and cases[0].answer[0]==cases[2].answer[0]
            out.append(cases)
        result.extend(c for group in out for c in group)
    assert len(set(c.text for c in result))==len(result)
    return result

def digest(rows):
    return sha256('\n'.join(r.text for r in rows).encode('utf-8')).hexdigest()

if __name__=='__main__':
    rows=generate()
    print(Counter(x.split for x in rows),digest(rows))
    print(rows[0])
    print(rows[-1])
