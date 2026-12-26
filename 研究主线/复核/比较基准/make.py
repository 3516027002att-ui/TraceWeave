"""Four independent roles and an irrelevant prefix. No target labels are passed to the model."""
from itertools import product
from pathlib import Path
import json,sys,hashlib
HERE=Path(__file__).resolve().parent
HEAD=('Consider a hypothetical trade report. The change in the trade balance equals the change in exports minus the change in imports. '
      'Compare two changes in the same units and in the same direction, both nonzero. ')
FILL='The report is printed on recycled paper. '
QUESTIONS=['Did the item increase this quarter?', 'Did the item decrease this quarter?',
           'Is the comparison with an earlier estimate of the same quarter?', 'Is the comparison with a different quarter?',
           'Was the signed change in the item higher than the reference change?', 'Was the signed change in the item lower than the reference change?',
           'Was this item’s signed contribution to the change in the trade balance higher than its reference contribution?',
           'Was this item’s signed contribution to the change in the trade balance lower than its reference contribution?']
def build():
    out=[]
    for w,f,r,s,d,m in product(range(4),range(2),range(2),range(2),range(2),range(2)):
        item=['exports','imports'][s]
        verb=['increased','decreased'][d]
        adv=['more','less'][m]
        name=['rise','fall'][d]
        adj=['larger','smaller'][m]
        old=['the previous estimate','the previous quarter'][r]
        ref=['the earlier estimate for this quarter','the prior quarter in this report'][r]
        cross=['the first estimate of this quarter','last quarter'][r]
        body=HEAD+FILL*f+[
            f'{item.capitalize()} {verb} {adv} than in {old}.',
            f'Compared with {ref}, {item} {verb} {adv} this quarter.',
            f'The {name} in {item} this quarter was {adj} than the one in {ref}.',
            f'Relative to {cross}, this quarter saw a {adj} {name} in {item}.'
        ][w]
        out.append(dict(id=f'{len(out)//4:03}{len(out)%4}',body=body,
            prompts=[body+'\n'+q+' Answer Yes or No.\nAnswer:' for q in QUESTIONS]))
    assert len(set(u['body'] for u in out))==128
    assert len(set(t for u in out for t in u['prompts']))==1024
    return json.dumps(out,indent=1,ensure_ascii=False).encode()
if __name__=='__main__':
    buf=build();dest=HERE/'inputs.json'
    if '--create' in sys.argv:
        with dest.open('xb') as f:f.write(buf)
    assert dest.read_bytes()==buf
    print(hashlib.sha256(buf).hexdigest())
