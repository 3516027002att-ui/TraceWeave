"""Resolve text ties or admit a new candidate. No labels in the implementation inputs."""
import sys
import cue_job as j

D = j.D
name = '文字并列'
pin = D / (name+'读前.json')
j.PLAN = D/(name+'前.md')
j.SPEC = D/(name+'.txt')

def inputs():
    p = D/'后读地址程序1/output/cues.json'
    assert j.digest(p)=='75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'
    text=D/'局部文字程序1/output/cues.json'
    assert j.digest(text)=='f588f1b3dd4b8ee30c99661b7fcb25a1ff2bad5b8c70beee5bba566699e2da9d'
    return {'scores.json':p,'text.json':text}

j.inputs = inputs
def verify():
    files=[D/'tie_job.py',D/'cue_job.py',D/'return_code.py',D/'dispatch_fifty.py',j.B/'dispatch.py',
           j.PLAN,j.SPEC,D/'后读地址复核.json',D/'三套段号.tsv',D/'原件逐处.json',D/'局部文字复核.json',D/'第二名额复核.json',D/'local_verify.py']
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
        elif mode=='run' and len(sys.argv)==4:
            j.run(folder,sys.argv[3])
        else:
            raise SystemExit('seal | ask N | run N accepted_sha256')
