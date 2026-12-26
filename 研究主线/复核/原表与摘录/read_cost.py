"""开发对照。只读冻结输入和分词器，不访问阅读器提交，不启动模型。"""
import hashlib, sys
from pathlib import Path
from itertools import product, combinations
from functools import lru_cache
from collections import Counter
from dispatch import R, free, read, write, verify, sha
from pack import packet, article

TK=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
SOURCE=R/'材料/d05/full.txt'
CELLS={'t9':['T9R8','T9R10'],'t11':['T11R9','T11R11']}
def digest(s):return hashlib.sha256(s).hexdigest()
def variants(tk):
    x=article('d05')
    doc=x['full']
    assert packet(x,'full')==SOURCE.read_bytes()
    toy=read(R/'同摘录构造.json')
    prev=read(R/'同数异项.json')
    orig={e['full'] for e in prev['versions']}
    out=[];fixed_p=set();masks=Counter()
    for r in toy['edited']:
        e=tk.encode(r['insert'],add_special_tokens=False)
        tok=[r['insert'][a:b] for a,b in e.offsets]
        assert len(tok)==27 and tok[22:26]==list('3.58')
        assert {tok[2],tok[5]}=={' intrinsic',' total'} and tok[10] in (' former',' latter')
        source=tok[2 if tok[10]==' former' else 5].strip()
        assert source+' motivation'==r['points_to']
        for i,j in product((0,1),repeat=2):
            d=doc.copy()
            d['A1']=d['A1'].replace(toy['removed'],r['insert'])
            for name,v in zip(CELLS,(i,j)):
                pos=CELLS[name][v] # v=1 blanks Total, retaining Intrinsic.
                assert d[pos].count('4=3.58')==1
                d[pos]=d[pos].replace('4=3.58','4=[NR]')
            raw=packet({**x,'full':d},'full')
            assert packet({**x,'short':{s:d[s] for s in x['short']}},'short')==(R/'材料/d05/short.txt').read_bytes()
            assert (digest(raw) in orig)==(i==j)
            s=raw.decode('utf8')
            enc=tk.encode(s,add_special_tokens=False)
            assert tk.decode(enc.ids,skip_special_tokens=False)==s
            start=s.index(r['insert'])
            inds=[l for l,(a,b) in enumerate(enc.offsets) if a>=start and b<=start+len(r['insert'])]
            assert [enc.ids[l] for l in inds]==e.ids
            pos=s.index('3.58',s.index('\nP81\t'))
            loc=[l for l,(a,b) in enumerate(enc.offsets) if a>=pos and b<=pos+4]
            assert [enc.ids[l] for l in loc]==e.ids[22:26]
            fixed_p.add(tuple(loc))
            assert s.count('3.58')==4 and s.count('[NR]')==2
            observed=[]
            for name,rows in CELLS.items():
                a,b=rows
                assert ('4=3.58' in d[a])!=('4=3.58' in d[b])
                observed.append('intrinsic' if '4=3.58' in d[a] else 'total')
            events=[source,'total',*observed]
            out.append(dict(order=tok[2].strip(),word=tok[10].strip(),t9=observed[0],t11=observed[1],
                bytes=len(raw),tokens=len(enc.ids),whole=digest(raw),
                source=source,first=int('total' not in events[:1]),count=len(set(events)),
                allocation=[int(a not in events[:k]) for k,a in enumerate(events)],
                slots=[inds[k]for k in (2,5,10,22,23,24,25)],p81=loc))
    assert len({r['whole'] for r in out})==16 and len(fixed_p)==1
    for k in ('bytes','tokens','slots'):assert len({str(r[k])for r in out})==1
    for a,b in combinations(out,2):
        if sum(a[k]!=b[k] for k in ('order','word','t9','t11'))==1:
            changed=next(k for k in ('order','word','t9','t11') if a[k]!=b[k])
            masks[changed]+=1
            assert (a['first']!=b['first'])==(changed in ('order','word'))
    assert set(masks.values())=={8}
    return out
def optimal(rows,keys,goal):
    # A query returns exactly one field. The tree must answer correctly on every allowed row.
    @lru_cache(None)
    def cost(indices,unused):
        if len({tuple(rows[i][k] for k in goal) for i in indices})<=1:
            return (0,0,())
        options={}
        for k in unused:
            values=sorted({rows[i][k]for i in indices})
            if len(values)<2:continue
            children=[cost(tuple(i for i in indices if rows[i][k]==v),tuple(j for j in unused if j!=k))for v in values]
            options[k]=(len(indices)+sum(t[0]for t in children),1+max(t[1]for t in children))
        a,b=min(options.values())
        return a,b,tuple(k for k in options if options[k]==(a,b))
    full=tuple(range(len(rows)))
    a,b,w=cost(full,keys)
    guesses=Counter(tuple(r[k]for k in goal)for r in rows)
    return dict(mean=a/len(rows),worst_at_min_mean=b,start=list(w),constant_hits=max(guesses.values()),n=len(rows))
def main():
    verify(R/'阅读前.json')
    verify(R/'原件后.json')
    assert free()>=3150, 'need memory for tokenizer'
    from tokenizers import Tokenizer
    h=sha(TK)
    assert h==read(R.parent/'立论与回顾/原生词核对.json')['qwen']['tokenizer']
    rows=variants(Tokenizer.from_file(str(TK)))
    goals={'first':('first',),'count':('count',),'pair':('first','count'),'allocation':('allocation_key',)}
    summary={}
    for name,keys,slice_ in [
        ('bundled',('source','t9'),[r for r in rows if r['t9']==r['t11']]),
        ('tied',('order','word','t9'),[r for r in rows if r['t9']==r['t11']]),
        ('independent',('order','word','t9','t11'),rows)]:
        view=[dict(r,allocation_key=tuple(r['allocation']))for r in slice_]
        summary[name]={k:optimal(view,keys,g)for k,g in goals.items()}
    assert [summary[n]['pair']['mean'] for n in summary]==[1.5,2.5,2.75]
    assert [summary[n]['count']['mean'] for n in summary]==[1.5,2,2]
    assert summary['independent']['count']['start']==['t9','t11']
    assert summary['independent']['pair']['start']==['order','word']
    assert sum(r['count']!=1+int(r['first'] or r['t9']=='intrinsic') for r in rows)==2
    assert sum(r['allocation']!=[1,r['first'],int(not r['first'] and r['t9']=='intrinsic'),0] for r in rows)==2
    return dict(tokenizer=h,packet=sha(SOURCE),summary=summary,rows=rows)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    out=main()
    if sys.argv[1]=='--make':write(R/'回读次序.json',out)
    assert out==read(R/'回读次序.json')
    print(out['summary'])
    print(out['rows'][0])
