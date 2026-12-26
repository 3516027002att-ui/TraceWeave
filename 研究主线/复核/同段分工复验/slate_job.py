"""Locked replay of a development test using cached scores, without labels."""
import sys
import cue_job as j
D=j.D
name='保留早选'
j.PLAN=D/(name+'前.md')
j.SPEC=D/(name+'.txt')
pin=D/(name+'读前.json')

def inputs():
    p=D/'后读地址程序1/output/cues.json'
    assert j.digest(p)=='75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'
    q=D/'连续首选程序1/output/cues.json'
    assert j.digest(q)=='b69fa08f93232c51fc6279b000b62f824286a074969aed83f3dd543f2c6de06e'
    return {'scores.json':p,'votes.json':q}
j.inputs=inputs
def verify():
    files=[D/'slate_job.py',D/'cue_job.py',D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py',
           j.PLAN,j.SPEC,D/'后读地址复核.json',D/'三套段号.tsv',D/'连续首选复核.json',D/'停读分歧复核.json']
    return {p.name:j.digest(p) for p in files}|{k:j.digest(p) for k,p in inputs().items()}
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
