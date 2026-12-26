"""Five fixed full-text conditions. Use the same source bytes in unchanged replicates."""
from check_swap import *
def inputs():
    verify('切分封存')
    A=load('first.json');B=load('second.json')
    m=swap(A['21'],128,160,'false','true')
    t=B['20']
    f=swap(t,454,800,'more','less')
    assert 'let us assume them to be false' in m and 'make it more probable' in f
    a,b,c='you make it less probable','; or if such a common motive exists,','. Besides other impediments'
    u,v,w=[t.index(k) for k in (a,b,c)]
    # Restrict the new agreement claim to these two local predictions.
    inv=t[:u]+'if a common motive to invade the rights of other citizens exists,'+t[v+len(b):w]+'; or '+t[u:v]+t[w:]
    assert inv.count('if a common motive to invade the rights of other citizens exists,')==1
    assert inv.count('you make it less probable')==1
    return {str(i)+'.json':r for i,r in enumerate((A,{**A,'21':m},B,{**B,'20':f},{**B,'20':inv}),1)}
if __name__=='__main__':handle(inputs)
