"""Compare fresh deterministic replay with the published fieldreuse results."""
import os,sys,json,psutil,tempfile,subprocess,hashlib,platform
from importlib.metadata import version
from pathlib import Path
from openhop_source import verified,DIGEST
BASE=Path(__file__).resolve().parent
OUTPUT=BASE/'fieldreuse_results.json'
REFERENCE=BASE/'reusepool_results.json'
FILES=['openhop_source.py','openhop_wire.py','openhop_rank.py','openhop_light.py','openhop_skim.txt',
       'openhop_design.json','seam_core.py','evidence_units.py','probe.py','reusepool_extract.py',
       REFERENCE.name,'fieldreuse_logic.py','fieldreuse_audit.py','fieldreuse_clock.py',
       'fieldreuse_run.py','fieldreuse_check.py']
STAGES=('rank','audit','clock')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def protocol():
    ref=json.loads(REFERENCE.read_bytes())['protocol']
    fingerprints={name:sha(BASE/name) for name in FILES}
    for k in set(fingerprints)&set(ref['script_sha']):assert fingerprints[k]==ref['script_sha'][k]
    return dict(sha=fingerprints,source=DIGEST,tokenizer=ref['tokenizer'],
                packages={n:version(n) for n in ('tokenizers','pyarrow','lightgbm','numpy')},
                python=platform.python_version(),budget=[256,1024],ranker='skim',stage='audit',
                scope='One worker, request-local exact reuse, fixed ranking, no gold fields. Warmed sender profile excludes ranking, I/O, tokenizer load and prefix table preparation.')

def rank(folder):
    from reusepool_extract import rankdata
    path=folder/'fieldreuse_rank.tmp'
    p=psutil.Process()
    if hasattr(p,'cpu_affinity'):
        try:p.cpu_affinity([p.cpu_affinity()[-2 if len(p.cpu_affinity())>1 else 0]])
        except psutil.Error:pass
    data=rankdata(path)
    data['sha']=sha(path)
    assert data['sha']==json.loads(REFERENCE.read_bytes())['measure']['ranking_sha']
    (folder/'fieldreuse_rank.json').write_text(json.dumps(data),encoding='utf8')

def assemble(folder):
    data=dict(protocol=protocol())
    for key in STAGES:data[key]=json.loads((folder/f'fieldreuse_{key}.json').read_bytes())
    return data

def reproducible(data):
    clean=json.loads(json.dumps(data))
    del clean['audit']['peak_mib'],clean['rank']['peak_mib']
    clean['clock']={k:v for k,v in clean['clock'].items() if k in ('n','rounds','warmup','seed','question_ids','order')}
    return clean

def run():
    assert __debug__ and verified()
    with tempfile.TemporaryDirectory(prefix='fieldreuse_') as temp:
        folder=Path(temp)
        for stage in STAGES:
            cmd=['fieldreuse_run.py','--rank'] if stage=='rank' else [f'fieldreuse_{stage}.py']
            with subprocess.Popen([sys.executable,'-B','-u',*cmd,temp],cwd=BASE,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as p:
                proc=psutil.Process(p.pid)
                while p.poll() is None:
                    try:
                        info=proc.memory_info()
                        if getattr(info,'peak_wset',info.rss)>398*2**20:
                            p.terminate()
                            raise MemoryError(stage)
                    except psutil.NoSuchProcess:pass
                    try:p.wait(timeout=.2)
                    except subprocess.TimeoutExpired:pass
            assert p.returncode==0,(stage,p.returncode)
        obj=assemble(folder)
        from fieldreuse_check import check
        check(obj)
        assert reproducible(obj)==reproducible(json.loads(OUTPUT.read_bytes()))
        print('PASS fixed rankings, packets, counters, stress and timing schedule')

if __name__=='__main__':
    if sys.argv[1:2]==['--rank']:rank(Path(sys.argv[2]))
    else:
        assert len(sys.argv)==1
        run()
