"""Offline counts. A live snapshot needs repeating after the log or dispatch state changes."""
import sys,hashlib,os,json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from compare import hot,DEFAULT
from unittest.mock import patch
import psutil
SNAPSHOTS={
    '--frozen':('启动快照.json','aa49aba748955c26e9db2a8e9f346336fa7dfe29e8999f9c261d02b213e8525e'),
    '--0053':('接续0053.json','e5c7290e634ec281e5624639c1666aae00739a141cef98e02fe4c8cdec58cb4b'),
    '--0207':('接续0207.json','5103dc18cff38a7ddf9142605e5e7c67698df7a70e34cd08ce94ae999b25e9fe'),
}
def run(*args):
    buf=StringIO()
    with redirect_stdout(buf):hot.main(list(args))
    return buf.getvalue()

def main(reader,frozen=False):
    assert reader in ('qwen','o200k_base')
    if reader=='qwen':
        os.environ['TOKENIZERS_PARALLELISM']='false'
        from tokenizers import Tokenizer
        with DEFAULT.open('rb')as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
        enc=Tokenizer.from_file(str(DEFAULT))
        enc.no_truncation()
        enc.no_padding()
        def count(s):return len(enc.encode(s,add_special_tokens=False).ids)
    else:
        enc=hot.offline_encoding()
        def count(s):return len(enc.encode_ordinary(s))
    def cost(path):
        return count(path.read_text(encoding='utf-8-sig'))
    pairs=hot.reference_pairs()
    if frozen:
        path,pin=SNAPSHOTS[frozen]
        raw=Path(__file__).with_name(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==pin
        snap=json.loads(raw)
        assert snap['old']=={k:hashlib.sha256(old.read_bytes()).hexdigest() for k,(_,old) in pairs.items()}
        sources=[(cost(old),count(snap['notes'][k])) for k,(_,old) in pairs.items()]
        s=snap['read']
    else:
        sources=[(cost(old),cost(new)) for new,old in pairs.values()]
        s=run()
    a,b=map(sum,zip(*sources))
    base=sources[0][1]+count(s)
    print(reader,'old/current',a,b,round(100*(1-b/a),2),'%',dict(zip(pairs,sources)))
    print('rules+live',base,'snapshot',hashlib.sha256(s.encode()).hexdigest()[:12])
    if not frozen:
        print('aux old/current',*[cost(hot.AUX/name)for name in ('README.20261223.md','README.md')])
    # Historical startup examples, not a billing claim. Keep article boundaries exact.
    aim=hot.lines(pairs['aim'][1])
    log=hot.lines(pairs['log'][1])
    starts=[i for i,s0 in enumerate(log)if s0.startswith('## ')]
    assert '当前主问题'in aim[2] and aim[369]=='## 记录约定' and starts[-3:]==[1024,1032,1042]
    fixed=sources[0][0]+count(aim[2])+count('\n'.join(aim[369:]))
    print('old rules+goal+record',fixed,'with last 1/3/4 entries',
          *[fixed+count('\n'.join(log[starts[-n]:])) for n in (1,3,4)])
    if frozen:
        for arg,text in snap['args'].items():
            k=count(text)
            print(arg,'+',k,'=',base+k)
        return
    for args in (['map'],['all'],['def'],['def.2'],['ops','test'],['ops.2'],['test.3'],['01'],['01','原'],['141-143','原']):
        k=count(run(*args))
        print(' '.join(args),'+',k,'=',base+k)
    ids=list(hot.index())
    # Retain source checks. Avoid re-resolving 190 paths for every simulated query.
    with patch.object(hot,'index',lambda:iter(ids)):
        for subset in [ids,[entry for entry in ids if entry[0] in ('141','142','143')]]:
            plain=[count(run(row[0],'原')) for row in subset]
            grouped={}
            for row in subset:grouped.setdefault(row[3],[]).append(row[0])
            merged=[count(run(*numbers,'原'))for numbers in grouped.values()]
            print('source retrieval',len(subset),'anchors',len(merged),'files',
                  sum(plain),sum(merged),'saved',sum(plain)-sum(merged))
    assert list(hot.index())==ids and s==run(),'snapshot changed, repeat'
    print('peak MiB',psutil.Process().memory_info().peak_wset//2**20)
if __name__=='__main__':
    assert __debug__ and (len(sys.argv)==2 or (len(sys.argv)==3 and sys.argv[2] in SNAPSHOTS))
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else False)
