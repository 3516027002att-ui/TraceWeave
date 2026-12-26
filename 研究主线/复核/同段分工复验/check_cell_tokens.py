"""Keep the six column boundaries externally. Test a formatting effect before any model."""
from pathlib import Path
from hashlib import file_digest
import argparse, json, os, sys
from collections import Counter
from check_six_costs import HERE, load, D

sys.path.insert(0,str(HERE.parent/'接续开销'))
from compare import hot


def local(name):
    record=HERE.parent/'同组子项'/'执行'/name/'009.json'
    meta=json.loads(record.read_bytes())
    root=Path.home()/'.cache/huggingface/hub' if name=='dec' else Path('D:/model/OpenO1')
    return root/meta['revision']/'tokenizer.json',meta['tokenizer']

def get(name, path):
    if name=='o200k_base':
        enc=hot.offline_encoding()
        def run(s):
            ids=enc.encode_ordinary(s)
            pieces=[enc.decode_single_token_bytes(i).decode('ascii') for i in ids]
            assert ''.join(pieces)==s
            return ids,pieces
    else:
        os.environ['TOKENIZERS_PARALLELISM']='false'
        from tokenizers import Tokenizer
        default,digest=local(name)
        path=path or default
        with path.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==digest
        enc=Tokenizer.from_file(str(path))
        def run(s):
            tokens=enc.encode(s,add_special_tokens=False)
            pieces=[s[a:b] for a,b in tokens.offsets]
            assert ''.join(pieces)==s and enc.decode(tokens.ids,skip_special_tokens=False)==s
            return tokens.ids,pieces
    return run


def solve(name,path):
    enc=get(name,path)
    tables,meta=load()
    original=tables[10][1]
    assert original==['Basic scenario','20','0.8','0.01%','975.33','175.85']
    sep_cases={}
    for sep in ('\t',''):
        rows=[]
        for x in ['975.33','975.34']:
            for y in ['175.85','275.85']:
                fields=original[:4]+[x,y]
                assert list(map(len,fields))==list(map(len,original))
                assert D(tables[10][2][4])<D(x)<D(tables[10][3][4])
                assert D(tables[10][2][5])>D(y)>D(tables[10][3][5])
                line=sep.join(fields)
                ids,pieces=enc(line)
                rows.append(dict(line=line,ids=ids,pieces=pieces))
        # rows 00,01,10,11. Fix (position, id) as the basis, including repeats.
        a,b,c,d=[r['ids'] for r in rows]
        assert len(set(map(len,[a,b,c,d])))==1
        fixed=all(list(map(len,r['pieces']))==list(map(len,rows[0]['pieces'])) for r in rows)
        dx=[i for i in range(len(a)) if a[i]!=c[i] or b[i]!=d[i]]
        dy=[i for i in range(len(a)) if a[i]!=b[i] or c[i]!=d[i]]
        diff=Counter()
        for sign,r in zip([1,-1,-1,1],rows):
            for i,token in enumerate(r['ids']):
                diff[i,token]+=sign
        norm2=sum(t*t for t in diff.values())
        fused=(name=='o200k_base' and sep=='')
        shifted=(name=='bloom' and sep=='')
        assert fixed != shifted
        assert len(dx)==len(dy)==(2 if shifted else 1)
        assert (dx==dy)==(fused or shifted) and norm2==(4 if fused or shifted else 0)
        if fused:
            assert [r['pieces'][dx[0]] for r in rows]==['331','332','341','342']
        if shifted:
            assert dx==[9,10]
            assert [r['pieces'][9:11] for r in rows]==[['33','175'],['332','75'],['34','175'],['34','275']]
        for r in rows:
            assert enc(r['line'])[0]==r['ids']
        # Local support at the original print, not union of positions that ever vary.
        places=sorted(set(dx+dy))
        singles=[i for i in places if all(a[i]!=alt[i] for alt in [b,c,d])]
        assert len(places)<=2 and len(set(tuple(t[i] for i in places) for t in [a,b,c,d]))==4
        if shifted: assert singles==[9]
        sep_cases['tabs' if sep else 'joined']=dict(cost0=dx,time0=dy,unit_square=norm2,
            field_count=2, token_count=len(a), supports_joint=1 if singles else 2, variants=rows)
    return dict(sha256=meta['xml_sha256'], tokenizer=name, widths=list(map(len,original)), cases=sep_cases)


if __name__=='__main__':
    if not __debug__: raise SystemExit('requires assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['o200k_base','qwen','dec','bloom','smol'])
    parser.add_argument('command',choices=['make','check'])
    parser.add_argument('--path',type=Path)
    cli=parser.parse_args()
    out=solve(cli.name,cli.path)
    target=HERE/('两列分词-'+cli.name+'.json')
    raw=json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n'
    if cli.command=='make':
        with target.open('x',encoding='utf8',newline='\n') as f: f.write(raw)
    if raw!=target.read_text(encoding='utf8'): raise SystemExit('mismatch')
    for label,case in out['cases'].items(): print(cli.name,label,{k:v for k,v in case.items() if k!='variants'})
