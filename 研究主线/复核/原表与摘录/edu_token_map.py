"""Locate role words and all five mutable last digits in frozen packets. Tokenizer only."""
import sys,re,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_math import *
import psutil
def run():
    assert psutil.virtual_memory().available>=3150*2**20
    from tokenizers import Tokenizer
    file=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
    digest=sha(file.read_bytes())
    assert digest==load('回读次序.json')['tokenizer']
    tk=Tokenizer.from_file(str(file))
    result=dict(model='Qwen3.5-0.8B-Base',tokenizer=digest,packets={})
    for doc in ('c06','d05','d00'):
        a=article(doc)
        s=(ROOT/'材料'/doc/'full.txt').read_bytes().decode()
        enc=tk.encode(s,add_special_tokens=False)
        offset=enc.offsets;ids=enc.ids
        rec=result['packets'][doc]=dict(tokens=len(ids),spans=[])
        def locate(loc,phrase,n=0,focus=None):
            start=s.index('\n'+loc+'\t')+len(loc)+2
            assert s[start:start+len(a[loc])]==a[loc]
            p=start+[m.start()for m in re.finditer(re.escape(phrase),a[loc])][n]
            lo,hi=(p,p+len(phrase))if focus is None else (p+focus,p+focus+1)
            ix=[j for j,(b,e)in enumerate(offset)if b<hi and e>lo]
            assert ix and ix==list(range(ix[0],ix[-1]+1))
            assert offset[ix[0]][0]<=lo<hi<=offset[ix[-1]][1]
            text=tk.decode([ids[j]for j in ix],skip_special_tokens=False)
            assert s[offset[ix[0]][0]:offset[ix[-1]][1]]==text
            out=dict(loc=loc,phrase=phrase,occurrence=n,chars=[lo,hi],tokens=[ix[0],ix[-1]+1],decoded=text,
                     ids=[ids[j]for j in ix])
            rec['spans'].append(out)
            return out
        if doc=='c06':
            g=load('差额的证据.json')
            digit_map={}
            for i,v in zip(g['fixed'],g['gap_cents']):
                prefix='8=-$0.'+str(-v)
                loc=locate('T4R'+str(i),prefix,0,len(prefix)-1)
                assert loc['decoded']==prefix[-1]
                pos=loc['chars'][0];idx=loc['tokens'][0]
                for alt in g['options'][str(i)]:
                    assert str(-alt)[0]==prefix[-2]
                    repl=str(-alt)[-1]
                    change=tk.encode(s[:pos]+repl+s[pos+1:],add_special_tokens=False)
                    assert change.offsets==offset
                    assert [j for j,(x,y)in enumerate(zip(ids,change.ids,strict=True))if x!=y]==([] if v==alt else [idx])
                    digit_map.setdefault(repl,change.ids[idx]);assert digit_map[repl]==change.ids[idx]
                print(i,idx,loc['decoded'])
            rec['digit_map']=digit_map
        if doc=='d05':
            for loc,terms in {
                 'A1':['intrinsic motivation','total motivation','3.58','3.58','4.477','2.889'],
                 'P43':['intrinsic motivation','Q16, Q14, and Q15'],
                 'P77':['independent sample','paired sample'],
                 'P81':['2.77','3.58','4.477'],
                 'T9R8':['Intrinsic','3.58','0.94'],'T9R10':['Total','3.58','0.69'],
                 'T11R8':['Intrinsic','-4.605'],'T11R9':['3.58'],
                 'T11R10':['Total','-7.408'],'T11R11':['3.58'],
                 'P87':['0.547','intrinsic motivation'],
                 'T16R6':['Intrinsic','0.547'],'P88':['intrinsic motivation','independent variables','autonomous learning motivation'],
                 'T17R6':['Autonomous','2.654'],'T17R7':['Intrinsic','3.926','3.467'],
                 'P95':['autonomous learning motivation','intrinsic motivation'],
                 'P102':['autonomous learning motivation','intrinsic motivation','Moreover','Hence','significantly predict']}.items():
                for j,t in enumerate(terms):locate(loc,t,terms[:j].count(t))
        if doc=='d00':
            for loc,terms in {'P14':['Fig 2'],'P20':['284','36.2%'],'T1R3':['Male','38.0%'],
                              'T3R1':['75','107','101'],'T3R2':['15.53','−6.36'],
                              'P41':['Fig 2','7.701','.805','.987'],'F2':['Fig 2','GPA']}.items():
                for t in terms:locate(loc,t)
        print(doc,len(ids),len(rec['spans']))
    return result
if __name__=='__main__':execute('教育与时薪词位.json',run)
