"""只读。本地接续、关键词速查、指定证据行。无模型、网络或提交目录访问。"""
from pathlib import Path
import hashlib
import json
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DOC = ROOT / '研究主线'
RUN = DOC / '复核' / '原表与摘录'
PAIR = RUN.with_name('同段分工复验')
AUX=ROOT/'backward_evidence'
NOTES = {
    'def': DOC / '开放式研究的证据与可辨识性.md',
    'ops': DOC / '从原文提议到独立复核的交接.md',
    'test': DOC / '独立验证规范.md',
    'lit': DOC / '相关工作与创新边界.md',
    'aim': ROOT / 'README.md',
}
TOPICS = {
    'def.1':('顺序','order','首报','明报'),
    'def.2':('token','增量','定义','增量token','信息增量token','增量定义','增量token定义','信息增量token定义','novelty'),
    'def.3':('逻辑网','逻辑图','归因','织网','graph'),
    'def.4':('深度','广度','广深','广度与深度','W(d)','W_sep','depth','breadth'),
    'def.5':('重构','reconstruction'),
    'def.6':('停读','共享前向','提前停止','读够','停止条件','shortlist'),
    'def.7':('表文冲突','分歧取证','conflicts'),
    'def.8':('后用','reuse','采用','实际采用'),
    'ops.1':('委派','分工','路由','dsh','dispatch'),
    'ops.2':('咨询','咨询计数','停咨询','advice'),
    'ops.3':('盲测','封存','blind'),
    'test.1':('泄题','leakage'),
    'test.2':('预算','强基线','baselines','budget'),
    'test.3':('计分','验收','评测','F1','scoring'),
    'test.4':('未见追问','下游','鲁棒性','robustness'),
    'lit':('先例','相关工作'),
}
MENU={'def':'order token graph depth reconstruction shortlist conflicts reuse',
      'ops':'dispatch advice 盲测','test':'leakage budget scoring robustness','lit':'先例'}
PACKET=tuple(MENU)
MAP='\n'.join(k+' '+v if k=='lit' else k+ ' '.join(f'.{i} {s}' for i,s in enumerate(v.split(),1))
              for k,v in MENU.items())


def lines(path):
    return path.read_text(encoding='utf-8-sig').splitlines()


def active():
    """Optional local process hints. No answer access. Never rely on PID alone."""
    key = hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
    info = Path(tempfile.gettempdir()) / f'o1-{key}-progress.json'
    live = set()
    if not info.is_file():
        return live
    try:
        import psutil
    except ImportError:
        return live
    try:
        for name, (pid, start) in json.loads(info.read_bytes()).items():
            try:
                p = psutil.Process(pid)
                if p.create_time()==start and p.name().lower()=='python.exe' and Path(p.cwd()) in (ROOT,RUN,PAIR):
                    live.add(name)
            except psutil.Error:
                continue
    except (ValueError, TypeError, AttributeError, OSError):
        pass
    return live


def closed_audits():
    """Only suppress known, settled attempts. A new job must always surface."""
    try:
        data = (PAIR / '分组与配对复核.json').read_bytes()
        if hashlib.sha256(data).hexdigest() != '83cb51c2be6bf256b309854689921cb3fe3087279b614a52845e7fad6df075fb':
            return set()
        done = set()
        for (name,src,outputs),info in zip((
            ('拆票复算程序1','split.py',{'pairs.json','blocks.json','test.json'}),
            ('同源复算程序1','identity.py',{'rows.json','groups.json','summary.json'}),
        ),json.loads(data)['sha256'],strict=True):
            folder = PAIR / name
            if not same_files(folder,{'run.json':info['run'],'output/receipt.json':info['receipt']}):
                continue
            rec=json.loads((folder/'output/receipt.json').read_bytes())
            if set(rec['outputs'])==outputs and same_files(folder,
                    {src:rec['code'], **{'output/'+f:rec['outputs'][f] for f in outputs}}):
                done.add(name)
        if same_files(PAIR,{'拆票复算/run.json':'d39f050d6eed2ff1b3bef5d83a8fb64ab32fcee010f76a67688938a58f79de9d'}):
            done.add('拆票复算')
        return done
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return set()


def same_files(base, expected, checked=None):
    """Only fixed local paths. Reuse successful reads within one status call, never across calls."""
    def version(path):
        s=path.stat()
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    try:
        for name,sha in expected.items():
            path=base/name
            if path.is_symlink() or path.resolve()!=path or not path.is_file():
                return False
            if checked is not None:
                before=version(path)
                if checked.get((path,sha))==before:
                    continue
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
                    return False
            if checked is not None:
                if version(path)!=before:
                    return False
                checked[path,sha]=before
        return True
    except OSError:
        return False


def scored_release():
    if not same_files(RUN, {
        '收件与分题复核.json':'55e9d4eb36292a829793cbf9cc254cca93ad3f8635a783a404de20dec3f83a96',
        'free运行.jsonl':'eb52645bf571fa563b681d876ad52eccf86f9ac69ce7f1d5200f5546d3c56d14',
        'located运行.jsonl':'341b13a71a8d926fe5760b49966e5cde71f91937799af5ae17c976b622303231',
    }):
        return False
    pins=json.loads((RUN/'收件与分题复核.json').read_bytes())['hashes']
    names=('阅读前','开答前','free收件','located收件','原计分','独立复算','开答后短引复查','缺交诊断')
    return same_files(RUN, {k+'.json':pins[k] for k in names})


RELEASE_FILE=DOC/'复核'/'接续开销'/'已核程序.json'
RELEASE_HASH='f849794fecce9f2a8c56d74e1427c6bf4bd8b846864ac8b8db085ab03ec769e4'
HISTORY_FILE=RELEASE_FILE.with_name('历史收件.json')
HISTORY_HASH='c34518efbf9e66c4f8ad411ed30ac88b4001658ec7e525ad57fe55d87fe89052'
LOCAL_FILE=RELEASE_FILE.with_name('本地核验.json')
LOCAL_HASH='9c5f52ff763a759788b55e19ad92ca8acec3e3b152f035b7f7d24f202b5f0a21'


def manifest(path,expected):
    try:
        if path.is_symlink() or path.resolve()!=path:
            return {}
        raw=path.read_bytes()
        return json.loads(raw) if hashlib.sha256(raw).hexdigest()==expected else {}
    except (OSError, ValueError):
        return {}

def releases():
    return manifest(RELEASE_FILE,RELEASE_HASH)

CODE_RELEASES=releases()
OLD_RECEIPTS=manifest(HISTORY_FILE,HISTORY_HASH)


def status(compact=False):
    """Only dispatch events and seal flags. A dispatch log can omit receipts after interruption."""
    if not CODE_RELEASES or releases()!=CODE_RELEASES:
        print('程序清单待核，勿重派')
    if not OLD_RECEIPTS or manifest(HISTORY_FILE,HISTORY_HASH)!=OLD_RECEIPTS:
        print('历史收件清单待核，勿重派')
    live = active()
    has_log=False
    closed=[]
    malformed=False
    for phase in ('free', 'located'):
        records = RUN / (phase + '运行.jsonl')
        if not records.exists():
            continue
        has_log=True
        try:
            raw = records.read_bytes()
            events = [json.loads(s) for s in raw.splitlines() if s.strip()]
            event = events[-1]
            total = next(r['items'] for r in events if r['event'] == 'begin')
            seen = {r['item'] for r in events if r['event'] == 'collected' and r['files']}
            stamp = event['utc'][5:16].replace('T', ' ')
            kind = event['event']
            pause = RUN / '停派记录.md'
            if (phase == 'free' and kind == 'watch' and pause.is_file()
                    and hashlib.sha256(raw).hexdigest() in pause.read_text(encoding='utf8')):
                stamp, kind, detail = lines(pause)[1][5:16], '停派记录', '78'
                if '原表' in live:
                    detail += ' → 等内存'
            elif kind == 'watch':
                detail = f"{','.join(event['running']) or '-'} +{event['pending']} {int(event['free_MiB'])}MiB"
            elif kind == 'start':
                detail = f"{event['item']} #{event['attempt']}"
            else:
                detail = str(event.get('item', ''))
            count=event.get('returned', len(seen))
            if compact and kind=='close' and (RUN/(phase+'收件.json')).is_file():
                closed.append(f"{phase} {count}/{total}")
            else:
                print(f"{phase} {stamp}Z {count}/{total} {kind} {detail}".strip())
        except (StopIteration, IndexError, KeyError, TypeError, ValueError, OSError, AttributeError):
            malformed=True
            print(phase, '日志异常或写入中，重查')
    if '原表' in live:
        print('原表进程活跃，勿重派')
    released=compact and len(closed)==2 and '原表' not in live and scored_release()
    if closed and not released:
        print('已收',*closed)
    flags = ['free收件', 'located收件', '开答前']
    scored=(RUN / '原计分.json').is_file()
    if has_log or scored or any((RUN / (p + '.json')).exists() for p in flags):
        sealed=all((RUN / (p + '.json')).is_file() for p in flags)
        if released:
            print('原表已核，勿重开')
        elif malformed or not sealed:
            print('禁开答' + (' 已计分，勿重开' if scored else ''))
        elif scored:
            missing=[name for name in ('独立复算','开答后短引复查','缺交诊断') if not (RUN/(name+'.json')).is_file()]
            changed=compact and len(closed)==2 and not missing and '原表' not in live
            print('已计分，勿重开' + (' 待核 '+' '.join(missing) if missing else ' 记录变化，复核' if changed else ''))
        else:
            print('先验两轮封存')
    settled=closed_audits() if compact else set()
    checked={}
    # Track new code jobs even before the first receipt. Only inspect direct child metadata.
    expected=set(CODE_RELEASES)|{'拆票复算','拆票复算程序1','同源复算程序1'}
    jobs={d.name:d for d in PAIR.iterdir() if d.is_dir() and
          (d.name in expected or d.name in live or d.name.startswith(('拆票复算','同源复算'))
           or re.search(r'程序[0-9]+$',d.name) or any((d/f).is_file() for f in
                 ('start.json','run.json','output/receipt.json')))}
    for name,d in sorted(jobs.items()):
        if d.is_symlink() or d.resolve()!=d:
            print(name,'目录待核')
            continue
        if name in OLD_RECEIPTS and name not in live:
            recorded=OLD_RECEIPTS[name]
            if (not (d/'output/receipt.json').exists() and
                    (d/'start.json').exists()==(name+'/start.json' in recorded) and same_files(PAIR,recorded,checked)):
                if not compact:
                    print(name,'历史收件',next((k for k in recorded if '/' not in k),''))
                continue
            print(name,'历史收件变化，复核')
        if compact and name not in live and (name in settled or
                name in CODE_RELEASES and same_files(PAIR,CODE_RELEASES[name],checked)):
            continue
        if not (d/'run.json').is_file():
            print(name, '运行中' if name in live else '有执行回执，缺派发回执' if
                  (d/'output/receipt.json').is_file() else '无回执')
            continue
        try:
            r=json.loads((d/'run.json').read_bytes())
            label_status=r.get('aborted') or f"exit{r['exit']}"
            check=d/'output/receipt.json'
            if check.is_file():
                v=json.loads(check.read_bytes())
                n=len(v['outputs']) if 'outputs' in v else int(bool(v.get('output')))
                label_status+=f" → run{v['exit']}×{n}"
            if name in live:
                label_status+=' 运行中'
            elif compact:
                label_status+=' 记录变化，复核' if name in expected else ' 待核'
            print(name,f"{len(r['outputs'])}件",label_status)
        except (KeyError, TypeError, ValueError, OSError, AttributeError):
            print(name, '回执待核')
    for name in sorted(live-{'原表'}-jobs.keys()):
        print(name,'等内存')
    if (PAIR/'分组与配对复核.json').is_file() or any(PAIR.glob('*复核.json')):
        for name in sorted((expected | OLD_RECEIPTS.keys())-jobs.keys()):
            print(name,'缺目录，复核')


def plain(rows):
    return re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', '\n'.join(rows)).strip()


def notes(args):
    """Read a whole note or just selected numbered non-heading lines, once per line."""
    seen=set()
    for arg in args:
        name,sep,selector=arg.partition('.')
        rows=lines(NOTES[name])
        body=[i for i,row in enumerate(rows) if row.strip() and not row.startswith('#')]
        if sep:
            if not re.fullmatch('[1-9][0-9]?(-[1-9][0-9]?)?',selector):
                raise SystemExit(f'{name}.1-{len(body)}')
            ends=list(map(int,selector.split('-')))
            if not ends[0]<=ends[-1]<=len(body):
                raise SystemExit(f'{name}.1-{len(body)}')
            indices=body[ends[0]-1:ends[-1]]
        else:
            indices=[i for i in range(len(rows)) if not rows[i].startswith('#') or name=='aim']
        for i in indices:
            if (name,i) not in seen and rows[i].strip():
                print(plain([rows[i]]))
                seen.add((name,i))


def topic(term):
    key=''.join(term.split()).casefold()
    return next((k for k,names in TOPICS.items() if key in (v.casefold()for v in names)),None)


def section(arg):
    """An old numbered section's own text, stopping at the next heading (even a child)."""
    name, _, number = arg.partition('§')
    if name not in PACKET or not re.fullmatch(r'[0-9]+(?:\.[0-9]+)*',number):
        raise SystemExit('def|ops|test|lit§N[.N]')
    path=reference_pairs()[name][1]
    pins={p:s for s,p in (row.split('  ',1) for row in lines(DOC/'归档校验.sha256'))}
    rel=path.relative_to(ROOT).as_posix()
    if rel not in pins or not same_files(ROOT,{rel:pins[rel]}):
        raise ValueError('详稿变化 '+rel)
    src=lines(path)
    matches=[i for i,row in enumerate(src)
             if re.match(r'^#{2,6}\s+'+re.escape(number)+r'(?:\s|$)',row)]
    if len(matches)!=1:
        raise SystemExit('missing/ambiguous § · find "### '+number+'"')
    start,=matches
    end=next((i for i in range(start+1,len(src)) if re.match(r'^#{1,6}\s',src[i])),len(src))
    print(rel,f'{start+1}-{end}', '历史节，子节另查')
    print('\n'.join(src[start:end]).rstrip())


def lookup(term, page=1, direct=False):
    """Quick answers for common intents. Explicit kw searches pinned notes by page."""
    key=term.strip().casefold()
    if not key or page<1:
        raise SystemExit('kw 词 [页≥1]')
    name=topic(key) if direct else None
    if name:
        notes([name])
        return
    matches=[r for r in index() if key in (r[1]+' '+r[3].stem+' '+r[4]).casefold()]
    if not matches:
        if direct:
            return find(term)
        print('∅')
        return
    matches.sort(key=lambda r:(key!=r[1].casefold(),key not in r[1].casefold(),key not in r[4].casefold()))
    pages=(len(matches)+5)//6
    if page>pages:
        raise SystemExit('pages '+str(pages))
    for num,tag,span,path,desc,digest in matches[6*(page-1):6*page]:
        source(path,span,digest)
        print(num,tag,desc)
    if pages>1:
        print(f'{page}/{pages} · kw {term} [页]')


def advice(log):
    state = next((s for s in reversed(log) if s.startswith('dsh 咨询状态｜')), '')
    parts = state.split('｜')
    counts = re.findall(r'(?<!\d)[0-3]/3(?!\d)', parts[-2] if len(parts)>=6 else state)
    if len(counts)!=1:
        return 'dsh 咨询计数待核，先查原记录'
    return 'dsh '+counts[0]+(' STOP' if counts[0]=='3/3' else '')

def pending(log):
    """One task ID per event. A later close or reopening supersedes the old event."""
    active={}
    heading=None
    for i,line in enumerate(log):
        if line.startswith('## '):
            heading=i
        elif line.startswith(('!','# done ')):
            opening=line.startswith('!')
            rest=line[1:] if opening else line[7:]
            if not rest.strip():
                raise ValueError('待办缺 ID')
            key=rest.split()[0]
            active[key]=(heading,i) if opening else None
    return active

def carry(log):
    """For a new volume, keep the latest advice state and pending items with their dates."""
    if not advice(log).startswith('dsh ') or '待核' in advice(log):
        raise ValueError('先核 dsh 咨询计数')
    state=next(s for s in reversed(log) if s.startswith('dsh 咨询状态｜'))
    return [state,*recent_log([s for s in log if s.startswith(('## ','!','# done '))])]


def check_carry(log):
    """One volume back only. Explicitly closed pins must never turn into live jobs."""
    header = re.fullmatch(r'# UTC \[archive\]\((研究日志至[0-9]{8}(?:T[0-9]{4})?\.md)\)',log[0] if log else '')
    if not header:
        raise ValueError('日志缺上一卷入口')
    p=ROOT/header[1]
    if p.is_symlink() or p.resolve()!=p:
        raise ValueError('日志路径异常')
    old=lines(p)
    # "# ID" looks plausible in terse handoffs but pending() sees a heading.
    # Never infer completion from it. Flag a collision with a real task ID.
    known = {k for k,v in pending(old).items() if v}
    for line in log[1:]:
        if line.startswith('!') and line[1:].strip():
            known.add(line[1:].split()[0])
        if line.rstrip()=='# done':
            raise ValueError('待办缺 ID')
        if line.startswith('# ') and not line.startswith('# done ') and line[2:].strip() in known:
            raise ValueError('检查关闭格式 # done '+line[2:].strip())
    states=[s for s in log if s.startswith('dsh 咨询状态｜')]
    if not states or '待核' in advice(log) or advice(states[:1])!=advice(old):
        raise ValueError('咨询状态未接续')
    pins={k for k,v in pending(old).items() if v}-pending(log).keys()
    if pins:
        raise ValueError('待办未接续或未记 # done '+','.join(sorted(pins)))


def open_tasks():
    """Also surface outstanding tasks outside the two legacy receipt directories."""
    try:
        log=lines(ROOT/'研究日志.md')
        check_carry(log)
        for _,i in sorted(v for v in pending(log).values() if v):
            print(log[i])
    except (OSError,ValueError) as error:
        print('接续待核，禁咨询、勿重派',error)


def summary():
    aim = lines(NOTES['aim'])
    print(plain(aim[1:aim.index('')]))
    try:
        log = lines(ROOT / '研究日志.md')
        check_carry(log)
    except (OSError,ValueError) as error:
        print('接续待核，禁咨询、勿重派',error)
    else:
        print(advice(log))
        print(plain(recent_log(log)))
    status(compact=True)


def recent_log(log):
    """Keep all ! lines regardless of age, with the last four other entries and their dates."""
    heading=None
    rows=[]
    pins={x for x in pending(log).values() if x}
    for i,s in enumerate(log):
        if s.startswith('## '):
            heading=i
        elif s.strip() and not s.startswith(('!', '# ', 'dsh 咨询状态｜')):
            rows.append((heading,i))
    keep={n for pair in pins.union(rows[-4:]) for n in pair if n is not None}
    return (['…研究日志.md'] if len(rows)>4 else [])+[log[i] for i in sorted(keep)]


def index():
    allowed = {'同段分工复验/读数前', '原表与摘录/计分细则',
               '原表与摘录/续接说明', '同段分工复验/拆票前',
               '同段分工复验/同源复算前', '同段分工复验/验收',
               '原表与摘录/停派记录', '同段分工复验/按程序续接',
               '前一步结果怎样进入下一步', '同段分工复验/选材前',
               '比较接收/复现', '哪版在用/读前', '原表与摘录/缺交与可判范围',
               '原表与摘录/补查约定'}
    for s in lines(DOC / '速查.tsv'):
        key, tag, span, stem, desc, digest = s.split('\t')
        path = (DOC / (stem + '.md')).resolve()
        if path.parent != DOC and not any(path == DOC / '复核' / (a + '.md') for a in allowed):
            raise ValueError(stem)
        yield key, tag, span, path, desc, digest


def source(path, span, digest, parts=False):
    src = lines(path)
    chunks = []
    for section in span.split(','):
        a, b = map(int, section.split('-'))
        if not 1 <= a <= b <= len(src):
            raise ValueError((path.name, section))
        chunks.append('\n'.join(src[a-1:b]))
    s = '\n…\n'.join(chunks)
    if hashlib.sha256(s.encode()).hexdigest()[:20] != digest:
        raise ValueError('原段变化，停用该摘要并回查原件 ' + path.name)
    return chunks if parts else s


def catalog():
    """Non-recursive by design. No submission or temporary trees."""
    out = {}
    for base in (ROOT, DOC, DOC/'复核', AUX):
        if base.resolve()!=base:
            raise ValueError(base)
        for path in sorted(base.glob('*.md')):
            if path.is_symlink() or not path.is_file() or path.resolve().parent != base:
                continue
            rid = hashlib.sha256(path.relative_to(ROOT).as_posix().encode()).hexdigest()[:6]
            if rid in out:
                raise ValueError('ID collision ' + rid)
            out[rid] = path
    for _, _, _, path, _, _ in index():
        rid = hashlib.sha256(path.relative_to(ROOT).as_posix().encode()).hexdigest()[:6]
        if out.setdefault(rid, path) != path:
            raise ValueError('ID collision ' + rid)
    return out


def history_tags():
    """History is searchable. Obsolete instructions must stay marked at every entry."""
    tags={ROOT/'研究索引.md':'旧→aim',ROOT/'协作约定至20261223T1729.md':'旧→AGENTS',
          AUX/'README.20261223.md':'旧→aux/README'}
    for _,_,_,path,desc,_ in index():
        notice=re.match(r'历史→[0-9]+已结',desc)
        if notice:
            tags[path]=notice[0]
    tags.update({p:'旧→UTC' for p in ROOT.glob('研究日志至*.md')})
    return tags


def find(term, page=1):
    key = term.strip().casefold()
    if not key or page<1:
        raise SystemExit('find 关键词 [页≥1]')
    hits = []
    tags=history_tags()
    for rid,path in catalog().items():
        head, body = [], []
        for i,line in enumerate(lines(path),1):
            if key in line.casefold():
                (head if line.startswith('#') else body).append(i)
        in_title = key in path.stem.casefold()
        if head or body or in_title:
            spots = sorted(head + body)
            hint = ','.join(map(str,spots[:4]))+('+' if len(spots)>4 else '')
            title=('aux/' if path.parent==AUX else '')+path.stem
            hits.append((path in tags,not in_title,not head,-min(len(body),9),title,rid,hint,tags.get(path)))
    count = len(hits)
    if not count:
        print('∅')
        return
    start = (page-1)*6
    if start >= count:
        raise SystemExit('pages '+str((count+5)//6))
    for *_,name,rid,hint,notice in sorted(hits)[start:start+6]:
        print(rid,name,hint or '1',*([notice] if notice else []))
    if count>6:
        print(f'{page}/{(count+5)//6}')


def excerpt(rid, span):
    path = catalog().get(rid)
    if path is None:
        raise SystemExit('unknown id')
    src = lines(path)
    notice=history_tags().get(path)
    print(path.relative_to(ROOT),*([notice] if notice else []))
    if not span:
        headings=[(i,s) for i,s in enumerate(src,1) if re.match(r'^#{1,6}\s',s)]
        if len(headings)>10:
            major=[row for row in headings if row[1].startswith('## ')]
            headings=major or headings
        for i,s in headings[:10]:
            print(i,s.lstrip('# ')[:48])
        if len(headings)>10:
            print('…',len(headings)-10,'more · at',rid,str(headings[10][0])+'-'+str(len(src)))
        return
    if not re.fullmatch(r'\d+(-\d+)?',span):
        raise SystemExit('at ID [start-end]')
    ends = list(map(int,span.split('-')))
    lo,hi = ends[0],ends[-1]
    if not 1<=lo<=hi<=len(src):
        raise SystemExit('range 1-'+str(len(src)))
    print('\n'.join(src[lo-1:hi]))


def check_refs(path,keys):
    """Check compact anchor lists such as (01,129,228–230), not page numbers."""
    for s in lines(path):
        if s.startswith('#'):
            continue
        for refs in re.findall(r'\(([0-9]{2,3}(?:[–-][0-9]{2,3})?(?:,[0-9]{2,3}(?:[–-][0-9]{2,3})?)*)(?:, at [^)]*)?\)',s):
            for item in refs.split(','):
                bounds=re.split('[–-]',item)
                if not set(bounds)<=keys or int(bounds[0])>int(bounds[-1]):
                    raise ValueError(f'{path.name} → 速查 {item}')


def verify():
    """Validate the compact index, primary links and byte-exact snapshots."""
    if not CODE_RELEASES or releases()!=CODE_RELEASES:
        raise ValueError('已核程序清单变化')
    if not OLD_RECEIPTS or manifest(HISTORY_FILE,HISTORY_HASH)!=OLD_RECEIPTS:
        raise ValueError('历史收件清单变化')
    local = manifest(LOCAL_FILE,LOCAL_HASH)
    if not local or not same_files(ROOT,local):
        raise ValueError('本地核验记录变化')
    for rows in (CODE_RELEASES, OLD_RECEIPTS):
        for job, pins in rows.items():
            if not pins or not same_files(PAIR,pins):
                raise ValueError('已核文件变化 '+job)
    keys = set()
    for key, tag, span, path, desc, digest in index():
        source(path, span, digest)
        if key != str(len(keys)+1).zfill(2) or not tag.strip() or not desc.strip():
            raise ValueError('编号不连续或缺摘要 ' + key)
        keys.add(key)
    for path in [ROOT/'AGENTS.md', *(NOTES[n] for n in PACKET)]:
        check_refs(path,keys)
    docs = catalog()
    known = set(docs.values())
    for p in known:
        lines(p)
    archived = set()
    for row in lines(DOC/'归档校验.sha256'):
        h, name = row.split('  ', 1)
        p = (ROOT/name).resolve()
        if p not in known or p in archived or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError('归档变化或清单重复 ' + name)
        archived.add(p)
    required = {AUX/'README.20261223.md', ROOT / '协作约定至20261223T1729.md',ROOT / '研究索引.md',
                ROOT / '研究日志至20261223.md',ROOT / '研究日志至20261223T1814.md',
                ROOT / '研究日志至20261223T1852.md',ROOT/'研究日志至20261223T2006.md',DOC / '逐项复核索引.md',
                DOC / '独立验证规范详稿.md',DOC / '开放式研究的证据与可辨识性详稿.md',
                DOC / '相关工作与创新边界详录.md'}
    required.update(p for p in ROOT.glob('研究日志至*.md')
                    if re.fullmatch(r'研究日志至[0-9]{8}(?:T[0-9]{4})?\.md',p.name))
    if not required<=archived:
        raise ValueError('归档清单缺项')
    current=lines(ROOT/'研究日志.md')
    check_carry(current)
    volumes=sorted(p for p in archived if p.parent==ROOT and p.name.startswith('研究日志至'))
    if not volumes or current[0]!=f'# UTC [archive]({volumes[-1].name})':
        raise ValueError('日志未接最新卷')
    for old,new in zip(volumes,volumes[1:]):
        header=lines(new)[0]
        if not header.endswith(']('+old.name+')'):
            raise ValueError('旧卷断链 '+new.name)
        if header.startswith('# UTC [archive]'):
            check_carry(lines(new))
    names=set()
    for arg,terms in TOPICS.items():
        name,_,n=arg.partition('.')
        body=[s for s in lines(NOTES[name]) if s.strip() and not s.startswith('#')]
        if n and not 1<=int(n)<=len(body):
            raise ValueError('topic '+arg)
        for term in terms:
            if term.casefold() in names or topic(term)!=arg:
                raise ValueError('ambiguous topic '+term)
            names.add(term.casefold())
    refs = 0
    for label,names in MENU.items():
        for i,word in enumerate(names.split(),1):
            if topic(word)!=(label if label=='lit' else f'{label}.{i}'):
                raise ValueError('map mismatch '+word)
    for p in [ROOT/'AGENTS.md', ROOT/'研究日志.md', AUX/'README.md', *NOTES.values()]:
        for name in re.findall(r'\[[^]\n]+\]\(([^()\n]+)\)', p.read_text(encoding='utf8')):
            if '://' in name:
                continue
            target = (p.parent/name.split('#')[0]).resolve()
            if target not in known:
                raise ValueError(f'{p.name} → {name}')
            refs += 1
    print('OK',len(keys),'anchors',len(docs),'docs',len(archived),'archives',refs,'hot links',
          len(CODE_RELEASES), 'jobs',len(OLD_RECEIPTS),'receipts',len(local),'local')


def offline_encoding():
    """Never fetch vocabulary."""
    import os
    try:
        import tiktoken
        import tiktoken.load as bpe
    except ImportError:
        raise SystemExit('需要本地 tiktoken') from None
    cache = os.environ.get('TIKTOKEN_CACHE_DIR', os.environ.get('DATA_GYM_CACHE_DIR',
                           str(Path(tempfile.gettempdir())/'data-gym-cache')))
    url = 'https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken'
    vocab = Path(cache)/hashlib.sha1(url.encode()).hexdigest()
    if not cache or not vocab.is_file():
        raise SystemExit('未找到本地 o200k_base 词表')
    def offline(*_args, **_kw):
        raise SystemExit('本地词表未通过校验')
    read_file = bpe.read_file
    try:
        bpe.read_file = offline
        enc = tiktoken.get_encoding('o200k_base')
    finally:
        bpe.read_file = read_file
    return enc


def reference_pairs():
    return {
        'rules':(ROOT/'AGENTS.md', ROOT/'协作约定至20261223T1729.md'),
        'aim':(NOTES['aim'], ROOT/'研究索引.md'),
        'log':(ROOT/'研究日志.md', ROOT/'研究日志至20261223.md'),
        'def':(NOTES['def'], DOC/'开放式研究的证据与可辨识性详稿.md'),
        'ops':(NOTES['ops'], DOC/'逐项复核索引.md'),
        'test':(NOTES['test'], DOC/'独立验证规范详稿.md'),
        'lit':(NOTES['lit'], DOC/'相关工作与创新边界详录.md'),
    }
def tokens():
    """Compare editable hot files to immutable full references."""
    from contextlib import redirect_stdout
    from io import StringIO
    enc=offline_encoding()
    def size(p):
        return len(enc.encode_ordinary(p.read_text(encoding='utf-8-sig')))
    pairs=reference_pairs()
    print('o200k_base   old   now')
    a = b = 0
    for label, (new, old) in pairs.items():
        x,y = size(old),size(new)
        a += x
        b += y
        print(f'{label:9} {x:6} {y:5}')
    print(f'{"total":9} {a:6} {b:5}  -{(1-b/a)*100:.2f}%')
    out = StringIO()
    with redirect_stdout(out):
        summary()
    n = len(enc.encode_ordinary(out.getvalue()))
    rules = size(ROOT/'AGENTS.md')
    print('rules + live',rules,'+',n,'=',rules+n)
    for parts in (['def'],['ops','test'],['01'],['01','原']):
        extra=StringIO()
        with redirect_stdout(extra):
            main(parts)
        delta=len(enc.encode_ordinary(extra.getvalue()))
        print('+',' '.join(parts),delta,'=',rules+n+delta)


def main(args):
    if not args:
        summary()
        return
    if args==['map']:
        print(MAP)
        return
    if len(args)==1 and '§' in args[0]:
        return section(args[0])
    if args==['all']:
        return notes(PACKET)
    if args in (['run'],['run','all']):
        open_tasks()
        status(compact=len(args)==1)
        return
    if args == ['carry']:
        print('\n'.join(carry(lines(ROOT/'研究日志.md'))))
        return
    # Normalize copied numeric ranges only. Text search must preserve original punctuation.
    if args[0] not in ('find','kw'):
        args=[re.sub(r'(?<=\d)[–—−‑‒－](?=\d)','-',s)
              if re.fullmatch(r'(?:(?:[a-z]+)\.)?[0-9]+[–—−‑‒－][0-9]+',s)
              and (args[0]!='at' or i==2) else s for i,s in enumerate(args)]
    if args[0] in ('find','at','kw'):
        if len(args) not in (2,3):
            raise SystemExit('kw/find 关键词 [page] | at ID [start-end]')
        if args[0] in ('find','kw'):
            if len(args)==3 and (not args[2].isascii() or not args[2].isdigit()):
                raise SystemExit('kw/find 关键词 [页≥1]')
            fn=find if args[0]=='find' else lookup
            return fn(args[1], int(args[2]) if len(args)==3 else 1)
        return excerpt(args[1], args[2] if len(args)==3 else None)
    if args == ['--check']:
        return verify()
    if args == ['--tokens']:
        return tokens()
    if len(args)==1 and re.fullmatch(r'[0-9]{4}',args[0]):
        return find(args[0])
    # One request can combine short notes and exact evidence. Validate BEFORE printing.
    original = args[-1] == '原' and len(args) > 1
    ids,parts=[],[]
    for arg in (args[:-1] if original else args):
        if re.fullmatch(r'[0-9]{1,3}(-[0-9]{1,3})?',arg):
            ids.append(arg)
        elif arg=='all':
            parts.extend(PACKET)
        else:
            code=arg if arg.partition('.')[0] in NOTES else topic(arg)
            if not code:
                if len(args)==1:break
                raise SystemExit('unknown topic · map | kw | find')
            parts.append(code)
    if original and not ids:
        raise SystemExit('原 requires evidence IDs')
    if parts:
        from contextlib import redirect_stdout
        from io import StringIO
        buf=StringIO()
        with redirect_stdout(buf):
            notes(parts)
        if not ids:
            return print(buf.getvalue(),end='')
    if ids:
        by_num = {int(row[0]): row for row in index()}
        wanted = []
        for arg in ids:
            ends = list(map(int,arg.split('-')))
            if ends[0]>ends[-1] or ends[-1] - ends[0] >= len(by_num):
                raise SystemExit('invalid id range')
            wanted.extend(range(ends[0],ends[-1]+1))
        if not all(i in by_num for i in wanted):
            raise SystemExit('unknown id · 数字查词用 find')
        grouped={}
        validated=[]
        for i in dict.fromkeys(wanted):
            key, tag, span, path, desc, digest = by_num[i]
            passage=source(path,span,digest,parts=True)
            validated.append((key,tag,span,path,desc,passage))
        if parts:
            print(buf.getvalue(),end='')
        for key,tag,span,path,desc,passage in validated:
            if original:
                grouped.setdefault(path,[]).append((key,tag,span,desc,passage))
            else:
                print(key,tag,desc)
        for path,requests in grouped.items():
            if len(requests)==1:
                key,tag,span,desc,passage=requests[0]
                print(key,tag,desc)
                print(path.relative_to(ROOT),span)
                print('\n…\n'.join(passage))
                continue
            print(path.relative_to(ROOT))
            selected={}
            for key,tag,span,desc,passage in requests:
                print(key,tag,span,desc)
                for part,chunk in zip(span.split(','),passage,strict=True):
                    lo,hi=map(int,part.split('-'))
                    for j,line in zip(range(lo,hi+1),chunk.split('\n'),strict=True):
                        if selected.setdefault(j,line)!=line:
                            raise ValueError('原段变化 '+path.name)
            ordered=sorted(selected)
            start=ordered[0]
            for a,b in zip(ordered,ordered[1:]+[ordered[-1]+2]):
                if b!=a+1:
                    print(f'{start}-{a}')
                    print('\n'.join(selected[n] for n in range(start,a+1)))
                    start=b
        return
    if len(args)!=1 or re.fullmatch(r'[-0-9]+',args[0]):
        raise SystemExit('读.py [map|run|aim|all|def|ops|test|lit|主题…|编号或区间… [原]|--check]')
    q = args[0].strip()
    if not q:
        raise SystemExit('empty query')
    lookup(q,direct=True)


if __name__ == '__main__':
    main(sys.argv[1:])
