"""Post-score correction. Preserve the old key and score, disclose changed criterion separately."""
from fractions import Fraction
import sys
import rules as r
d=r.d
def verify():
    assert d.sha(r.S)=='e22574bf101011bfa361d58ce2bbc5bb7f09b95da2e356d18cc102e979834a6e'
    assert d.sha(r.B/'close.json')=='ecc01ff41aa14d5e308cc4512a8801db92b875a6b33c53567a623510916ad921'
    s=r.pin()
    raw=list(r.KEY)
    assert raw[11]==2 and raw[16]==50
    for k,phrase in [('prev','Old mapping + new assumption adds only assumption'),('live','Old mapping + new assumption adds only assumption'),('CN','旧映射加新假设只增假设')]:
        assert phrase in s[k]
    lines=(r.D/'边界题.txt').read_text(encoding='utf8').splitlines()
    assert lines[12]=='12 某段直接重述先前配对，第一次加入一个额外假设，另一句等义重复这个假设。新增几项？'
    seen={'mapping'}
    now=['mapping','assumption','assumption']
    corrected=raw.copy()
    corrected[11]=len(set(now)-seen)
    assert corrected[11]==1 and raw[16]==100*(Fraction(3,3)+Fraction(0,12))/2
    receipt=d.read(r.B/'close.json')['receipts']
    assert set(receipt)=={k+'1'for k in r.ORDER}
    out={}
    for k in r.ORDER:
        f=r.B/(k+'1')
        assert d.sha(f/'run.json')==receipt[k+'1']
        rec=d.read(f/'run.json')
        assert rec['valid']and rec['exit']==0 and not rec.get('aborted')and not rec['extra']
        assert (rec['provider'],rec['endpoint'],rec['model'])==r.dr.ROUTE
        assert rec['input']==r.dr.sha(r.message(k)[0].encode())
        assert d.sha(f/'values.json')==rec['sha']
        xs=d.read(f/'values.json')
        def missed(key,number=False):
            return [n for n,(a,b)in enumerate(zip(xs,key,strict=True),1)
                    if str(a).strip()!=str(b)and not(number and n==17 and a=='50%'and b==50)]
        out[k]=[missed(raw),missed(corrected),missed(corrected,True)]
    assert out=={'prev':[[12,15,16,17],[15,16,17],[15,16]],'CN':[[12,17],[17],[]],'live':[[12],[],[]]}
    print('misses original / corrected / corrected accepting 50% only on Q17',out)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['check']
    verify()
