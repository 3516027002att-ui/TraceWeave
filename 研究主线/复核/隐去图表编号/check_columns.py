"""从原表的行和括号重建列，不按已有的配对或首行名单选择表。"""
from pathlib import Path
import json,itertools,re,sys
from xml.etree import ElementTree as et

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    data=load('逐行复算/full.json')
    old=load('两张表复算/result.json')['pairwise_comparisons']
    columns={}
    for table in et.parse("原件/i0.xml").iter("table-wrap"):
        rows=[[" ".join("".join(c.itertext()).split()) for c in r] for r in table.findall(".//tbody/tr")]
        if not any(r[0]=='insur' and any(re.search('[0-9]',x) for x in r[1:]) for r in rows): continue
        assert len(set(map(len,rows)))==1
        for c,values in enumerate(list(zip(*rows))[1:],1):
            i=table.get("id")[-4:]+':'+str(c)
            assert i not in columns
            bucket=columns[i]={}
            for k,r in enumerate(rows):
                if r[0]:continue
                name=rows[k-1][0]
                assert k>0 and name and name not in bucket and any('(' in v for v in r)
                bucket[name]=[k-1,values[k-1],values[k]]
    assert columns==data["columns"] and not data['exceptions']
    pairs={}
    for a,b in itertools.combinations(sorted(columns),2):
        A,B=columns[a],columns[b]
        U=A.keys()|B.keys()
        both={k for k in A.keys()&B.keys() if A[k][1] and B[k][1]}
        eq=lambda c:sorted(k for k in both if A[k][c] and A[k][c]==B[k][c])
        pairs[a,b]=dict(a=a,b=b,has_insur='insur' in both,both=sorted(both),same=eq(1),brackets=eq(2),missing=sorted(U-both))
    for item in data['pairs']:
        assert item==pairs[item['a'],item['b']],(item,pairs[item['a'],item['b']])
    assert list(pairs.values())==data['pairs']
    discrepancies=[]
    seen=set()
    for x in old:
        key=tuple(sorted(t['table_id'][-4:]+':'+str(t['column']) for t in [x['column_a'],x['column_b']]))
        assert key not in seen
        seen.add(key)
        for new,orig in [('same','coefficient_identical_with_stars'),('brackets','parenthetical_same'),('missing','missing')]:
            if pairs[key][new]!=sorted(x[orig]):discrepancies.append([key,new,pairs[key][new],sorted(x[orig])])
    assert seen=={k for k in pairs if not any(x.startswith('t004') for x in k)}
    matches=[p for p in pairs.values() if p['both'] and p['both']==p['same']]
    report=dict(columns=len(columns),pairs=len(pairs),both_insur=sum(x['has_insur'] for x in pairs.values()),old_pairs=len(seen),old_differences=discrepancies,
                equal_on_all_shared=matches,shared_count_histogram={k:sum(len(p['same'])==k for p in pairs.values()) for k in sorted({len(p['same']) for p in pairs.values()})},
                identical_insur_pairs=[[a,b]for (a,b),p in pairs.items() if 'insur' in p['same']])
    print({k:v if not isinstance(v,list)else len(v)for k,v in report.items()})
    if len(sys.argv)>1:
        with open(sys.argv[1],'x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
