"""One controlled small forward on two openings. Preserve all variants and provenance."""
from pathlib import Path
import sys,os,hashlib,json,time,datetime,subprocess,tempfile,psutil,shutil
D=Path(__file__).resolve().parent
OLD=D/'原位续接'
BASE=D.parent/'four_readers.py'
M=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68')
PIN=D/'方法名换位读前.json'
B=D/'方法名换位'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,v):
    with p.open('x',encoding='utf8')as f:json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=1)
def free():return psutil.virtual_memory().available/2**20
def pins():
    files=[D/'runner12.py',BASE,OLD/'qwen.json',D/'取材/w14.xml',OLD/'pack.json',D/'后读地址程序1/output/cues.json',
           M/'config.json',M/'tokenizer.json',D/'方法名换位前.md',D/'late_verify.py',Path(__file__)]
    h={p.name:sha(p)for p in files}
    assert h['runner12.py']=='5ec392af7717656fbc69c757184f9fb84b46d8c6667b6af2910a5ce937a2ad13'
    assert h['qwen.json']=='8bc263277ca012597ba3010bae75b89b784a36e8ada7dc263cbcdd1a25269270'
    assert h['w14.xml']=='0231ad73a2b00c60b935d40442b37066f4674bec63936bb51b493f45272ad910'
    assert h['cues.json']=='75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'
    for f in ('four_readers.py','config.json','tokenizer.json','pack.json'):assert h[f]==read(OLD/'qwen.json')['hashes'][f]
    return h
def design():
    from tokenizers import Tokenizer
    from lxml import etree as et
    enc=Tokenizer.from_file(str(M/'tokenizer.json'))
    enc.no_truncation();enc.no_padding()
    def tok(s):return enc.encode(s,add_special_tokens=False)
    p=read(OLD/'pack.json')['w14']
    xy=['PMG','mean group','pooled mean group','MG']
    start='[REF] presents the empirical results using the '
    end=[' for both the long-run and short-run',' regression. The GINI coefficient is the']
    src=p['p'][6:8]
    root=et.parse(str(D/'取材/w14.xml'),et.XMLParser(resolve_entities=False,no_network=True))
    orig=root.xpath('//body//p')
    text=lambda i:' '.join(''.join(orig[i].itertext()).split())
    assert 'the mean group (MG), the pooled mean group (PMG)'in text(24)
    for j,i in enumerate([29,33]):
        assert text(i).replace('Table '+str(4+j),'[REF]',1).startswith(start+xy[j]+end[j])
        assert src[j].startswith(start+xy[j]+end[j])
        t=root.xpath('//table-wrap/caption/title')
        assert ''.join(t[3+j].itertext()).strip()==p['f'][[7,4][j]]
    assert p['f'][7].replace('pooled ','')==p['f'][4]
    assert len(tok('[REF]').ids)==3
    rows=[]
    inputs=[]
    def add(x):
        if x not in inputs:inputs.append(x)
        assert len(tok(x).ids)<=24
        return inputs.index(x)
    for a,method in enumerate(xy):
        name=start+method
        for b,tail in enumerate(end):
            line=name+src[b][len(start+xy[b]):]
            z=tok(line)
            piece=line[:z.offsets[18][1]]
            assert tok(piece).ids==z.ids[:19] and piece.startswith(name)
            assert tok(name+tail).ids==z.ids[:len(tok(name+tail).ids)]
            rows.append([a,b,add(piece),add(name+tail),add(name)])
    assert len(p['f'])==8
    lengths=[len(tok(s).ids)for s in inputs+p['f']]
    assert sum(lengths)<=550
    return dict(rows=rows,pack={'anon':{'p':inputs,'f':p['f']}},lengths=lengths)
def seal():
    data=dict(when=utc(),pins=pins(),**design())
    save(PIN,data)
    print('sealed',len(data['lengths']),sum(data['lengths']))
def run(k):
    pin=read(PIN)
    assert pin['pins']==pins()
    if k==2:
        prev=read(B/'1'/'run.json')
        assert prev['exit'] or 'aborted'in prev
    dest=B/str(k)
    assert not dest.exists() and free()>=2820
    dest.mkdir(parents=True,exist_ok=False)
    rec=dict(sha=sha(PIN),start=utc(),minimum=free(),peak=0,timeout=150,reserve=1950,cap=610)
    save(dest/'start.json',rec)
    with tempfile.TemporaryDirectory(prefix='method_')as w:
        w=Path(w)
        shutil.copyfile(BASE,w/BASE.name)
        shutil.copyfile(D/'runner12.py',w/'runner12.py')
        save(w/'pack.json',pin['pack'])
        for f in ('four_readers.py','runner12.py'):assert sha(w/f)==pin['pins'][f]
        t=time.monotonic()
        with (dest/'out.txt').open('xb')as log:
            p=subprocess.Popen([sys.executable,'-B','-X','utf8','runner12.py','qwen'],cwd=w,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            child=psutil.Process(p.pid)
            try:
                while p.poll()is None:
                    rec['minimum']=min(rec['minimum'],free())
                    try:
                        a=child.memory_info()
                        rec['peak']=max(rec['peak'],getattr(a,'peak_wset',a.rss)/2**20)
                    except psutil.NoSuchProcess:break
                    if rec['minimum']<1950 or rec['peak']>610 or time.monotonic()-t>150:
                        rec['aborted']='resources'
                        break
                    time.sleep(.05)
            finally:
                if p.poll()is None:p.terminate()
                rec.update(exit=p.wait(timeout=15),seconds=time.monotonic()-t,end=utc())
        rec['files']={}
        for f in ('qwen.json','qwen.npz','pack.json'):
            if (w/f).is_file():
                shutil.copyfile(w/f,dest/f)
                rec['files'][f]=sha(dest/f)
        save(dest/'run.json',rec)
        print(rec)
        assert not rec['exit']and 'aborted'not in rec
def score(k):
    pin=read(PIN)
    assert pin['pins']==pins()and all(pin[z]==v for z,v in design().items())
    root=B/str(k)
    run=read(root/'run.json')
    assert run['sha']==sha(PIN)and not run['exit'] and 'aborted'not in run
    assert {f:sha(root/f)for f in ('qwen.npz','qwen.json','pack.json')}==run['files']
    assert read(root/'pack.json')==pin['pack']
    meta=read(root/'qwen.json')
    assert meta['peak_mib']<=610 and meta['lengths']==pin['lengths']
    for f,h in meta['hashes'].items():
        assert h==(sha(root/f) if f=='pack.json' else pin['pins'].get(f,read(OLD/'qwen.json')['hashes'][f] if f.endswith('safetensors')else None)),f
    import numpy as np
    from late_verify import words,rank
    z=pin['pack']['anon'];n=len(z['p'])
    sources=read(D/'后读地址程序1/output/cues.json')
    scores=[]
    with np.load(root/'qwen.npz',allow_pickle=False)as output:
        for k in (0,12):
            m=output['m'+str(k)]
            unit=m/np.linalg.norm(m,axis=1,keepdims=True)
            scores.append((unit[:n]@unit[n:].T).tolist())
    def sim(a,b):return len(a&b)/(len(a)*len(b))**.5 if a and b else 0.
    scores.append([[sim(words(x),words(y))for y in z['f']]for x in z['p']])
    error=0
    actual=[]
    for a,b,i,j,h in pin['rows']:
        gold=[7,4][a%2]
        results=[]
        for pos in (i,j,h):
            results.append([[rank(m[pos]),m[pos][7]-m[pos][4]]for m in scores])
        actual.append([a,b,gold,results])
        if a==b:
            old=sources[318+a][5][3]
            assert z['p'][i]==read(OLD/'pack.json')['w14']['p'][6+a][:old[1]]
            for m,ref in zip(scores,old[3:],strict=True):
                error=max(error,max(abs(x-y)for x,y in zip(m[i],ref,strict=True)))
                assert rank(m[i])==rank(ref)
    assert error<1e-5
    return dict(run=sha(root/'run.json'),error=error,rows=actual,scores=scores)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['seal']:seal()
    else:
        op,k=sys.argv[1:];k=int(k)
        assert k in(1,2)
        if op=='run':run(k)
        else:
            assert op in ('make','check')
            result=score(k)
            out=D/'方法名换位复核.json'
            if op=='make':save(out,result)
            assert read(out)==result
            print('error',result['error'])
            for a,b,g,rr in result['rows']:
                print(a,b,g,*[str(x[1][0])+(' %+.7f'%x[1][1])for x in rr],'other',rr[0][0][0],rr[0][2][0])
            for t in (0,1,2):
                print(t,[sum(r[t][m][0]==[g]for a,b,g,r in result['rows']if t<2 or b==0)for m in range(3)])
