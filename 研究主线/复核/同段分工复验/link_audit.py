"""Post-hoc path witnesses, address and panel sensitivity. No scoring changes."""
import csv,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
D=Path(__file__).resolve().parent
def read(p,h):
    raw=(D/p).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    return json.loads(raw)
def paths(edges):
    neighbors=defaultdict(list)
    for i,j in sorted(edges):
        neighbors[i].append(j)
        neighbors[j].append(i)
    def route(i):
        reached={i:[i]}
        todo=[i]
        for b in todo:
            for j in sorted(neighbors.get(b,())):
                if j not in reached:
                    todo.append(j)
                    reached[j]=[*reached[b],j]
        return reached
    return {i:route(i)for i in neighbors}
def main():
    a=read('允许复用程序1/output/cues.json','b154d3c07714b277ba81fe80efd15c0b337d7cfbb7d708dddda11f613354d930')
    b=read('分图核对程序1/output/cues.json','b9cdd16faaa1c8eecdb428968b074f9f7b0f090a4abd96b4cc3f49191649d5cc')
    with (D/'三套段号.tsv').open(encoding='utf8')as f:t=list(csv.DictReader(f,delimiter='\t'))
    assert all(int(row['global'])==i for i,row in enumerate(t))and len(t)==637
    scores={(i,j):r[1] for chunk in a['clear']['edges']for i,j,r in chunk}
    true={(i,j)for i,j in scores if t[i]['rid']==t[j]['rid']}
    panels={(i,j):s for i,j,s in b['same']['edges']}
    assert set(panels)==true and len(scores)==5631 and len(true)==344
    def close(edges,pool):
        p=paths(edges)
        return {(i,j):p[i][j] for i,j in pool if j in p.get(i,{})}
    top={(i,j)for (i,j),(x,y,_)in scores.items()if max(x,y)<=2}
    raw=close(top,scores)
    verified=close(top&true,scores)
    bad=raw.keys()&true-verified.keys()
    assert (len(top),len(raw),len(top&true),len(raw.keys()&true),len(verified),len(bad))==(301,457,37,47,40,7)
    for edge in sorted(bad):
        line=raw[edge]
        assert any(tuple(sorted(pair)) not in true for pair in zip(line,line[1:]))
        print(t[line[0]]['doc'],' '.join(str(i)+':'+t[i]['rid'].split('.')[-1]for i in line))
    single={e for e,(x,y,_)in scores.items() if min(x,y)==1}
    assert (469,482)in single
    assert (469,482)not in true
    gone=close(single,scores).keys()-close(single-{(469,482)},scores).keys()
    print('bridge removed',len(gone),len(gone&true))
    assert len(gone)==20 and not gone&true
    for omit in [set(),{538}]:
        states={e:s for e,s in panels.items()if omit.isdisjoint(e)}
        shared={e for e,s in states.items() if s in (1,2)}
        extra=sorted(e for e in close(shared,states)if states[e]==3)
        forks=[]
        for x,y in extra:
            for z in set(i for e in shared for i in e):
                if tuple(sorted((x,z)))in shared and tuple(sorted((y,z)))in shared:forks.append([x,z,y])
        assert sorted(forks)==sorted(triple for triple in b['same']['forks']if omit.isdisjoint(triple))
        assert (len(extra),len(forks))==((3,1)if omit else(20,8))
        print('omit',omit,Counter(states.values()),'forks',forks,'extra',extra)
    for e in ((526,530),(527,530),(526,527),(28,29),(534,537)):print(e,panels.get(e))
if __name__=='__main__':
    assert __debug__
    main()
