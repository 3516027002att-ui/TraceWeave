"""Only scores in the public question order, no text, labels, predictions or corpus ids."""
from pathlib import Path
import json,random,hashlib,sys
HERE=Path(__file__).resolve().parent
MODELS=('dec','qwen','bloom','smol')
def read(p):return json.loads(p.read_bytes())
def records():
    all_rows=[]
    for k in MODELS:
        x=read(HERE.parent/'名次解释'/'核对.json')[k]['raw']
        # do not use position of the actual industry or the actual rank
        for g in range(8):
            for w in range(2):
                u=list(range(17*g,17*g+9)) if w==0 else list(range(17*g+9,17*g+17))
                if w==1:u.insert(4,17*g+4)
                for c in range(3):
                    for a in range(2):
                        l=[[ (x[j][a+1][q]-x[i][a+1][q])*(1-2*a) for q in range(4)]
                            for i,j in [(u[c],u[c+6]),(u[3*c],u[3*c+2])]]
                        all_rows.append((('old',k,g,w,c,a),l))
        for g in range(128):
            raw=read(HERE/'执行'/k/f'{g:03}.json')['answers']
            for a in range(2):
                l=[[(raw[8*(2*h+1)+4*a+j]['difference']-raw[16*h+4*a+j]['difference'])*(1-2*a) for j in range(4)] for h in range(2)]
                all_rows.append((('new',k,g,a),l))
    random.Random(12222026).shuffle(all_rows)
    return all_rows
def build():
    return json.dumps([e[1] for e in records()],separators=(',',':'),allow_nan=False).encode()
if __name__=='__main__':
    x=build()
    if '--create' in sys.argv:
        with (HERE/'送出.json').open('xb') as f:f.write(x)
    assert (HERE/'送出.json').read_bytes()==x
    print(len(json.loads(x)),hashlib.sha256(x).hexdigest())
