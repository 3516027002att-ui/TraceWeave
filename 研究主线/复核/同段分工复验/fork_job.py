"""Freeze the grouping task before seeking a program. Only anonymous inputs reach it."""
import sys
import cue_job as j
D=j.D
name='停读分歧'
j.PLAN=D/(name+'前.md')
j.SPEC=D/(name+'.txt')
pin=D/(name+'读前.json')
base=j.inputs

def inputs():
    f={k:v for k,v in base().items() if k in ('pack.json','tokenizer.json')}
    f.update({'plan.json':D/'按需后读程序1/output/cues.json','votes.json':D/'连续首选程序1/output/cues.json'})
    assert j.digest(f['plan.json'])=='450fe6577f250151c3f17ff27da49ee85e6f2ccb3d193cc5594694f25db4cd9f'
    assert j.digest(f['votes.json'])=='b69fa08f93232c51fc6279b000b62f824286a074969aed83f3dd543f2c6de06e'
    return f
j.inputs=inputs
def verify():
    files=[D/'fork_job.py',D/'cue_job.py',D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py',
           j.PLAN,j.SPEC,D/'后读地址复核.json',D/'三套段号.tsv',D/'连续首选复核.json',
           D/'后读地址程序1/output/cues.json']
    return {p.name:j.digest(p) for p in files}|{k:j.digest(p)for k,p in inputs().items()}
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:
        j.d.write(pin,dict(when=j.d.utc(),hash=verify()))
        print('sealed')
    else:
        assert j.d.read(pin)['hash']==verify()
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
