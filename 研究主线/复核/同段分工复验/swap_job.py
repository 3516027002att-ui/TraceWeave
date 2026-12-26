"""Use the sealed code-only runner with a separate allowed input map and output directory."""
from pathlib import Path
import json,sys
import cue_job as job

D=job.D
prefix='同词换位'
job.PLAN=D/(prefix+'前.md')
job.SPEC=D/(prefix+'.txt')
PINS={
    'pack.json':(D/'原位续接/pack.json','659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6'),
    'old.json':(D/'自动选词程序1/output/cues.json','e6a91c570df99af717be88d52cf63abfcb53ff6f2398cb4da8cfbc3446cbdc30'),
    'combined.npz':(D/'全体提议/combined.npz','d3d3a2448d3f84a02f3b3043fe3eb85ee5d9a570e32e05c2b7cea790e208a64b'),
    'tokenizer.json':(job.TK,'fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'),
}
def inputs():
    for p,h in PINS.values():
        assert not p.is_symlink() and job.digest(p)==h
    return {k:v[0] for k,v in PINS.items()}
job.inputs=inputs

def verify():
    assert job.digest(D/'cue_job.py')=='64f8737c5454521fac5e9858341a793c6d6931c732e0af531b11df399f0054a0'
    assert job.digest(D/'自动选词复核.json')=='9d042b2916401088cd2489a45fd77c5ae8ed5d03d9fd4c5038e4b8cf7e3be73e'
    return {p.name:job.digest(p) for p in (job.SPEC,job.PLAN,Path(__file__),D/'cue_job.py',
             D/'return_code.py',D/'dispatch_fifty.py',job.B/'dispatch.py',D/'自动选词复核.json')}

if __name__=='__main__':
    assert __debug__
    file=D/(prefix+'读前.json')
    if sys.argv[1:]==['seal']:
        inputs()
        with file.open('x',encoding='utf8')as f:
            json.dump(dict(when=job.d.utc(),hash=verify()),f,ensure_ascii=False,indent=1)
        print('sealed')
    else:
        assert job.d.read(file)['hash']==verify()
        assert sys.argv[2] in ('1','2')
        dest=D/(prefix+'程序'+sys.argv[2])
        if sys.argv[1]=='ask' and len(sys.argv)==3:
            if sys.argv[2]=='2':
                prev=job.d.read(D/(prefix+'程序1')/'run.json')
                assert not prev['outputs'] and (prev['exit'] or prev.get('issue') or prev.get('aborted'))
            job.ask(dest)
        elif sys.argv[1]=='run' and len(sys.argv)==4:job.run(dest,sys.argv[3])
        else:raise SystemExit('seal | ask N | run N accepted_sha256')
