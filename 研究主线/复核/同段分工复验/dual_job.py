"""Frozen text and tokenizers. Code-only request, separate approval of returned source."""
import sys
from pathlib import Path
import cue_job as j
D=j.D
name='两处方向'
pin=D/(name+'读前.json')
j.PLAN=D/(name+'前.md')
j.SPEC=D/(name+'.txt')
hashes=dict(qwen='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927',
            dec='06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523',
            bloom='3fa39cd4b1500feb205bcce3b9703a4373414cafe4970e0657b413f7ddd2a9d3',
            smol='9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c')
def inputs():
    import ast
    file=j.SOURCE/'four_readers.py'
    assert j.digest(file)==j.d.read(j.SOURCE/'qwen.json')['hashes'][file.name]
    tree=ast.parse(file.read_text(encoding='utf8'))
    folder=ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id',None)=='FOLDERS'))
    out={'pack.json':j.SOURCE/'pack.json'}
    assert j.digest(out['pack.json'])=='659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6'
    for k,v in hashes.items():
        home=Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1')
        p=home/folder[k]/'tokenizer.json'
        assert j.digest(p)==v
        out[k+'.json']=p
    return out
j.inputs=inputs
def pins():
    docs=[Path(__file__),D/'cue_job.py',j.PLAN,j.SPEC,D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py',
          j.SOURCE/'four_readers.py',j.SOURCE/'qwen.json',D/'取材/w17.xml',D/'先后与方向结果.json']
    return {'docs':{p.relative_to(D.parent).as_posix():j.digest(p) for p in docs},'inputs':{k:j.digest(p) for k,p in inputs().items()}}
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        j.d.write(pin,dict(when=j.d.utc(),hash=pins()))
        print('sealed')
    else:
        assert j.d.read(pin)['hash']==pins()
        mode,n=sys.argv[1:3]
        assert n in ['1','2']
        folder=D/(name+'程序'+n)
        if mode=='ask' and len(sys.argv)==3:
            if n=='2':
                prior=j.d.read(D/(name+'程序1')/'run.json')
                assert not prior['outputs'] and not prior['stdout_bytes'] and prior['exit']
            j.ask(folder)
        elif mode=='run' and len(sys.argv)==4:j.run(folder,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
