"""Exact conditional identification. Two percentage conventions share one set of latent coefficients."""
from check_paths import *
def main():
    paths=read('两表同算核对.json')['paths']
    a=F('.0884')
    out={}
    for n,entry in paths.items():
        A,B,D,I,T,P=map(F,entry['printed'])
        b,d=(F('-.064'),F('-.483')) if n=='initial_level' else (F('.2324'),F('.31353'))
        i=a*b;t=d+i
        assert [rounding(x,3)for x in [a,b,d,i,t]]==[A,B,D,I,T]
        assert all(abs(x-y)<F(1,2000)for x,y in zip([a,b,d,i,t],[A,B,D,I,T]))
        num=rounding(i,3)
        cert={}
        for r in (0,1):
            den=rounding(t,3)if r else t
            valid=100*num/den
            assert abs(P-valid)<F(1,200)
            # The rounded total belongs to the admissible total interval too.
            max_raw=max(100*x*y/z for x,y,z in product(*map(endpoints,[A,B,T])))
            assert max_raw<P-F(1,200)
            cert[str(r)]={'fraction':str(valid),'percent':float(valid),'round':str(rounding(valid,2))}
        out[n]={'witness':dict(zip('ABDIT',map(str,[a,b,d,i,t]))),'raw_numerator_upper':str(max_raw),
                'lower_percent':str(P-F(1,200)), 'printed_numerator':cert}
    print(out);writenew('两种舍入顺序.json',out)
if __name__=='__main__':main()
