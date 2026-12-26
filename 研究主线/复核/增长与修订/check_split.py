"""Use explicit witnesses on a half-unit grid, and full native-token offsets in the two paragraphs."""
import json,argparse,itertools,re,sys
from pathlib import Path
from text_method import read,HERE,verify,NEW
from links import sha
sys.path.append(str(HERE.parent))
from four_readers import FOLDERS
from tokenizers import Tokenizer
def witness(r,u):
    # r = [total,goods,services]. Units are 0.01 percentage point.
    t,g,s=map(lambda i:2*i,r)
    for x,y in itertools.product(range(g-u,g+u+1),range(s-u,s+u+1)):
        if abs(x+y-t)<=u:return [x+y,x,y]
    assert abs(g+s-t)>3*u
    return None
def audit():
    for fn in ['同差封存.json','两项同差前.json','提议前.json','工作簿封存.json','提议2封存.json']:verify(fn)
    d=read(HERE/'同差/split.json')
    nums=read(HERE/'数值核对.json')['quarters']
    cards=read(HERE/'表格/cells.json')
    assert set(d)==set(NEW)
    out={}
    for q in NEW:
        c=d[q];a=nums[q]
        vals=[]
        for w in ('2','3'):
            s=a[w]['items'][1];l=cards[q+'_'+w+'.xlsx']['tables'][1]['rows']
            assert [e[2].strip() for e in l if e[1] and 44<=int(e[1])<=49]==['Exports','Goods','Services','Imports','Goods','Services']
            vals.append([[s[str(k+r)] for r in (0,1,2)] for k in (44,47)])
        vals.append([[v-u for u,v in zip(x,y)] for x,y in zip(*vals)])
        assert vals==[c[n] for n in ('old','new','diff')]
        gap=abs(vals[2][0][0]-vals[2][1][0])
        assert bool(c['same_total'])==(gap<=2)
        cases={}
        for r in c['switch']:
            i,j=r['g'],r['s']
            mtx=[[[v[h][0],v[h^i][1],v[h^j][2]] for h in [0,1]] for v in vals]
            res=[[u-v-w for u,v,w in x] for x in mtx]
            assert res==r['residual']
            ws=[[witness(z,k) for z in rows] for k,rows in zip([1,1,2],mtx)]
            allowed=[all(w) for w in ws]
            both=all(allowed[:2])
            if both:
                assert allowed[2]
                for h in [0,1]:
                    diff=[v-u for u,v in zip(ws[0][h],ws[1][h])]
                    assert diff[0]==sum(diff[1:]) and max(abs(2*a-b) for a,b in zip(mtx[-1][h],diff))<=2
            assert allowed+[both]==r['possible']
            assert f'{i}{j}' not in cases
            cases[f'{i}{j}']=dict(valid=allowed+[both],witness_in_half_units=ws)
        assert len(cases)==4
        one=out[q]=dict(total_gap=gap,switches=cases,
            by_check=[[s for s,t in cases.items() if t['valid'][j]] for j in range(4)])
        print(q,gap,one['by_check'])
    z=read(HERE/'正文/2025Q2.json');p=read(HERE/'提议2/result.json')['B']
    assert all(i!=29 for a in p for i,_ in a['quotes'])
    spans={27:['upward revision to consumer spending','partly offset by','downward revision to exports',
               'Imports','decreased','less than','previous estimate'],
           29:['For both exports and imports',"BEA's International Transactions Accounts",'Within exports','downward revision was mainly to goods','Within imports',
               'upward revision to services','partly offset by','downward revision to goods']}
    assert 'Imports decreased less than in the previous estimate.' in [x[1] for x in p[1]['quotes']]
    tokens={}
    for k,path in FOLDERS.items():
        fp=(Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/path/'tokenizer.json'
        tok=Tokenizer.from_file(str(fp))
        result=tokens[k]={'sha256':sha(fp)}
        for i,words in spans.items():
            t=z[i]['text'];rec=tok.encode(t,add_special_tokens=False)
            assert tok.decode(rec.ids,skip_special_tokens=False)==t
            items=[]
            for s in words:
                loc=[m.start() for m in re.finditer(re.escape(s),t)]
                left=loc[-1] if i==27 and s=='previous estimate' else loc[0]
                b=left+len(s)
                h=[j for j,(x,y) in enumerate(rec.offsets) if y>left and x<b]
                assert h==list(range(h[0],h[-1]+1))
                assert rec.offsets[h[0]][0]<=left and rec.offsets[h[-1]][1]>=b
                items.append([s,left,b,h[0],h[-1]+1])
            result[str(i)]=dict(tokens=[[j,idx,x,y,t[x:y]] for j,(idx,(x,y)) in enumerate(zip(rec.ids,rec.offsets))],spans=items)
    print('dec',tokens['dec']['27']['spans'],tokens['dec']['29']['spans'])
    return dict(quarters=out,addresses=tokens)
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
