"""Keep the original masked texts for retrieval. Verify a bit-identical Qwen view at the input IDs and offsets."""
import unicodedata,tokenizers
from cohort import HERE,read,dump,sha,verify,local_words,clause
from pathlib import Path
def run():
    verify(HERE/'材料封存.json')
    tokpath=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
    tok=tokenizers.Tokenizer.from_file(str(tokpath))
    tok.no_padding();tok.no_truncation()
    pack={};local={};cut={};q={};log=[];tokens=0
    normal=lambda s:unicodedata.normalize('NFC',s)
    for k in read(HERE/'资格.json')['selected']:
        pack[k]=z=read(HERE/'盲包'/(k+'.json'))
        local[k]=dict(f=z['f'],p=[x for p in z['p']for x in local_words(p)])
        cut[k]=dict(f=z['f'],p=[x for p in z['p']for x,_ in clause(p)])
        q[k]={role:list(map(normal,t))for role,t in z.items()}
        for r in ('p','f'):
            for i,s in enumerate(z[r]):
                t=q[k][r][i]
                a,b=tok.encode(s,add_special_tokens=False),tok.encode(t,add_special_tokens=False)
                assert len(s)==len(t)and a.ids==b.ids and a.offsets==b.offsets
                assert tok.decode(a.ids,skip_special_tokens=False)==t
                tokens+=len(a.ids)
                for j,(u,v)in enumerate(zip(s,t)):
                    if u!=v:
                        assert (k,r,i)==('t16','p',6) and (ord(u),ord(v))in ((9001,12296),(9002,12297))
                        log.append([k,r,i,j,ord(u),ord(v)])
    assert len(log)==4
    for key,what in [('pack',pack),('local',local),('clause',cut)]:
        assert {k:v for k,v in what.items()if k!='t16'}==read(HERE/(key+'.json'))
    for key,z in [('readers',pack),('qwenpack',q),('local33',local),('clause33',cut),('unicode',dict(n=tokens,changes=log,tokenizer=sha(tokpath)))]:
        dump(key+'.json',z,(HERE/(key+'.json')).exists())
    print(len(pack),tokens,len(log),sum(len(x['p'])for x in pack.values()),sum(len(x['f'])for x in pack.values()),sum(len(x['p'])for x in cut.values()))
if __name__=='__main__':run()
