"""Check the enumerated modifiers with continuous bounds, plus two distinct text roles."""
import json,sys,re,argparse
from pathlib import Path
from prepare import HERE,verify,read,sha
from check_frames import check
from tokenizers import Tokenizer
sys.path.insert(0,str(HERE.parent))
from four_readers import FOLDERS
def possible(raw):
    # A linear difference of two printed observations ranges over [center-1,center+1].
    return {'upper':raw+1>0 and raw-1<100,'point':raw+1>=50 and raw-1<=150,
            'either':raw+1>0 and raw-1<=150,'sign':raw+1>0}
def closed(v):
    return dict(upper=0<v<100,point=50<=v<=150,either=0<v<=150,sign=v>0)
def amounts(q):
    a,b,c=q
    return dict(M=c-b,R=b-a,U=c-a)
def main():
    for f in ['上界封存.json','上界删词前.json','提议封存.json']:verify(f)
    assert sha(HERE/'上界复算/input.json')==sha(HERE/'上界输入.json')
    out={};ref=read(HERE/'上界复算/bounds.json')
    rows=read(HERE/'文字输出.json');frames=read(HERE/'首读两基准.json')['months']
    assert len(ref)==10
    for x in read(HERE/'上界输入.json'):
        k=x['tag'];month=k[:7];key=k[7:]
        d=frames[month]['records'][key]
        [j]=d['rows'];y=rows[month][j];sgn=y['direction']
        assert x['abc']==d['ABC'] and x['dir']==sgn and key==y['kind']+y['col'] and y['lt'] and y['amount']=='0.1'
        q=y['quotes'][0];text=read(HERE/'正文'/(month+'.json'))[q[0]]['text']
        assert text[q[1]:q[2]]==q[3] and q[3].count('less than $0.1')==1
        info=out[k]=dict(diff=amounts(x['abc']),para=q[0],original=q[3],deleted=q[3].replace('less than $0.1','$0.1'))
        for mode,seen in ref[k].items():
            valid=[v for v,amt in info['diff'].items() if possible(amt*sgn)[mode]]
            assert set(valid)==set(seen)
            for v,off in seen.items():
                assert len(off)==3 and all(h in [-.5,-.25,0,.25,.5] for h in off)
                vals=[a+b for a,b in zip(x['abc'],off)]
                assert closed(sgn*amounts(vals)[v])[mode]
            info[mode]=valid
        for v in 'MRU':
            assert check(x['abc'],[(v,y)])==(v in info['upper'])
            assert check(x['abc'],[(v,dict(y,lt=False))])==(v in info['point'])
        assert set(info['either'])==set(info['point'])|set(info['upper'])
        info['lost']=sorted(set(info['upper'])-set(info['point']))
        info['added']=sorted(set(info['point'])-set(info['upper']))
        print(k,info['diff'],info['upper'],info['point'],info['either'],info['sign'])
    assert out.keys()==ref.keys()
    q=read(HERE/'正文/2025-02.json');s='\n'.join(x['text'] for x in q)
    i=out['2025-02MH'];u=s.index(i['original']);j=[m.start()+u for m in re.finditer('less than',i['original'])];assert len(j)==2
    words=[('upper',j[0],j[0]+9),('comparison',j[1],j[1]+9)]
    for label,part in [('current','February imports'),('amount','$0.1 billion'),('reference','January imports')]:
        a=s.index(part,u);words.append((label,a,a+len(part)))
    result={}
    for k,f in FOLDERS.items():
        path=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/f/'tokenizer.json'
        tok=Tokenizer.from_file(str(path));pack=tok.encode(s,add_special_tokens=False)
        assert tok.decode(pack.ids,skip_special_tokens=False)==s
        span={}
        for label,a,b in words:
            ix=[v for v,(start,stop) in enumerate(pack.offsets) if start<b and stop>a]
            assert ix==list(range(ix[0],ix[-1]+1))
            span[label]=[s[a:b],a,b,ix[0],ix[-1]+1,pack.ids[ix[0]:ix[-1]+1]]
        result[k]=dict(sha256=sha(path),spans=span,same_ids=span['upper'][-1]==span['comparison'][-1])
        print(k,span['upper'],span['comparison'])
    contrasts={}
    for col in 'BEHIJ':
        a=frames['2025-02']['records']['M'+col]
        contrasts[col]=[s for s in ['M','U'] if a['amount']['valid'][s]]
    print(contrasts)
    return dict(examples=out,addresses=result,monthly_vs_prior=contrasts)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
