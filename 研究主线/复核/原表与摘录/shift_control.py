"""同一表格值在两个位置。比较绝对词位与按行列对齐的改变。"""
from read_cost import R, TK, read, write, verify, sha, packet, article, CELLS, free, digest
from collections import Counter
import sys
def probe(tk,blank):
    x=article('d05')
    base=read(R/'同摘录构造.json')
    ex=read(R/'回读次序.json')['rows']
    records={}
    for flag in (0,1):
        d=x['full'].copy()
        d['A1']=d['A1'].replace(base['removed'],base['edited'][0]['insert'])
        for locs in CELLS.values():
            d[locs[flag]]=d[locs[flag]].replace('4=3.58','4='+blank)
        raw=packet({**x,'full':d},'full')
        if blank=='[NR]': assert digest(raw)==ex[flag*3]['whole']
        s=raw.decode('utf8')
        e=tk.encode(s,add_special_tokens=False)
        assert tk.decode(e.ids,skip_special_tokens=False)==s
        records[flag]=(e,s)
    (ea,sa),(eb,sb)=records.values()
    assert len(ea.ids)==len(eb.ids) and len(sa)==len(sb)
    assert Counter(ea.ids)==Counter(eb.ids)
    delta=[i for i,(a,b)in enumerate(zip(ea.ids,eb.ids))if a!=b]
    def at(enc,s,i):
        lo,hi=enc.offsets[i]
        rowstart=s.rfind('\n',0,lo)+1
        rowend=s.find('\n',lo)
        loc=s[rowstart:rowend].split('\t')[0]
        return loc,s[lo:hi],lo-rowstart
    def on_value(enc,s,i):
        lo,hi=enc.offsets[i]
        rowstart=s.rfind('\n',0,lo)+1
        rowend=s.find('\n',lo)
        line=s[rowstart:rowend]
        if line.partition('\t')[0] not in sum(CELLS.values(),[]):return False
        l=rowstart+line.index('4=')+1
        r=s.index(' | 5=',l)
        return hi>l and lo<r
    point={}
    for i in delta:
        lab='cell' if on_value(ea,sa,i) and on_value(eb,sb,i) else 'one' if on_value(ea,sa,i) or on_value(eb,sb,i) else 'neither'
        point.setdefault(lab,[]).append([i,list(at(ea,sa,i)),list(at(eb,sb,i))])
    # Print a control in a row that has exactly the same original content.
    other=[p for p in point.get('neither',[]) if p[1][0]==p[2][0]=='T9R9' and p[1][1].isalpha() and p[2][1].strip()]
    example=(other or [p for p in point.get('neither',[])if p[1][0]==p[2][0]=='T9R9'])[:1]
    assert ('\nT9R9\t'+x['full']['T9R9']+'\n') in sa and ('\nT9R9\t'+x['full']['T9R9']+'\n') in sb
    return dict(blank=blank,length=len(ea.ids),different=len(delta),types={k:len(v)for k,v in point.items()},
                example=example,details=point)
def main():
    verify(R/'阅读前.json')
    assert free()>3150
    from tokenizers import Tokenizer
    assert sha(TK)==read(R/'回读次序.json')['tokenizer']
    tk=Tokenizer.from_file(str(TK))
    a,b=(probe(tk,w)for w in ['[NR]','[not reported here]'])
    assert a['example'] and a['types']['neither']>0
    assert b['types']=={'cell':20}
    return [a,b]
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    out=main()
    if sys.argv[1]=='--make':write(R/'平移对照.json',out)
    assert out==read(R/'平移对照.json')
    for r in out:print({k:v for k,v in r.items()if k!='details'})
