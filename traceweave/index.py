"""SQLite 是本地收据索引。数据始终在原目录，使用前从封存记录重新验证。"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3

from .budget import BYTES_PER_TOKEN
from .common import (CACHE, HEX, MODELS, ROOT, SOURCE, Problem, below, canonical, linked,
                     parse_json, sha_prefix, utc)
from .layout import BATCHES, anchor_map
from .observation import ARRAYS, BAD_RECORD, files, job, shapes, validate, window_file

DB = ROOT / '.traceweave/index.sqlite3'
VERSION = 1
SCHEMA = """
CREATE TABLE meta(id INTEGER PRIMARY KEY CHECK (id=1), roots TEXT NOT NULL, scan TEXT);
CREATE TABLE obs(batch TEXT, model TEXT, input TEXT, log TEXT, stamp TEXT,
                 state TEXT, weight TEXT, full INTEGER, details TEXT,
                 PRIMARY KEY(batch,model,input));
CREATE INDEX by_input ON obs(input,model);
"""


def register(subparsers):
    for command, info in [('scan', '按锁定的运行收据增量建索引'),
                          ('lookup', '按输入、模型或批次定位缓存和依赖'),
                          ('reuse', '按输入重核完整状态和所需位置'),
                          ('probe', '按词片或字符范围读取原生概率和已封状态统计')]:
        p = subparsers.add_parser(command, help=info)
        p.add_argument('--db', type=Path, default=DB)
        if command == 'scan':
            p.add_argument('--source', type=Path, default=SOURCE)
            p.add_argument('--cache', type=Path, default=CACHE)
            p.add_argument('--full', action='store_true', help='重新计算所有在场 NPZ 的 SHA-256')
            p.add_argument('--require-complete', action='store_true', help='缺任一已知收据就返回非零')
            p.set_defaults(handler=scan)
        else:
            p.add_argument('--batch', choices=tuple(BATCHES))
            p.add_argument('--model', required=command != 'lookup', choices=MODELS)
            p.add_argument('--sha', required=command != 'lookup', help='原文摘要，至少 8 位')
            if command == 'lookup':
                p.add_argument('--limit', type=int, default=10)
                p.add_argument('--offset', type=int, default=0)
                p.add_argument('--details', action='store_true', help='包含采集条件和摘要')
                p.set_defaults(handler=lookup)
            else:
                for flag in ['weight', 'tokenizer', 'config', 'worker', 'recipe', 'state']:
                    p.add_argument('--' + flag, help='要求匹配完整 SHA-256')
                p.add_argument('--array', action='append', help='必需的数组名，可多次传入')
                which = p if command == 'reuse' else p.add_mutually_exclusive_group(required=True)
                which.add_argument('--position', action='append', type=int, help='原生词片下标，起点为 0，可重复')
                p.add_argument('--chunk', type=int, help='分块长度，0 表示不分块')
                if command == 'probe':
                    which.add_argument('--span', help='原文字符半开区间，例如 0:20，最多选 64 个词片')
                    p.add_argument('--text', action='store_true', help='显式包含词片覆盖的原文，限研究端')
                    p.set_defaults(handler=probe)
                else:
                    p.set_defaults(handler=reuse)


def _connect(path, *, write=False):
    if linked(path):
        raise Problem('unsafe_path', '拒绝链接索引文件')
    exists = path.is_file()
    if not write and not exists:
        raise Problem('no_index', '未找到索引，请先 scan', 3)
    if write:
        path.parent.mkdir(exist_ok=True, parents=True)
    mode = 'rwc' if write else 'ro'
    con = sqlite3.connect(path.resolve().as_uri() + '?mode=' + mode, uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        con.execute('PRAGMA trusted_schema=off')
        if write:
            con.execute('BEGIN IMMEDIATE')
        version = con.execute('PRAGMA user_version').fetchone()[0]
        if write and version == 0 and con.execute('SELECT count(*) FROM sqlite_master').fetchone()[0] == 0:
            for statement in SCHEMA.strip().split(';'):
                if statement.strip():
                    con.execute(statement)
            con.execute(f'PRAGMA user_version={VERSION}')
        elif version != VERSION:
            raise Problem('index_version', '索引版本不符，请以新路径重建', 6)
        return con
    except BaseException:
        con.close()
        raise


def _roots(con):
    row = con.execute('SELECT roots FROM meta WHERE id=1').fetchone()
    if not row:
        raise Problem('no_index', '未完成首次扫描', 3)
    return {k: Path(v) for k, v in parse_json(row[0]).items()}


def _stamp(paths, pin):
    stat = []
    for p in paths:
        s = p.stat()
        stat.append((s.st_size, s.st_mtime_ns, s.st_dev, s.st_ino))
    return hashlib.sha256(canonical([stat, pin, VERSION]).encode()).hexdigest()


def _stats(con):
    counts = con.execute("""
    SELECT count(*) records, count(distinct input) windows, count(distinct state) distinct_states,
      coalesce(sum(full),0) previously_hashed,
      coalesce(sum(json_extract(details,'$.state_bytes')),0) state_bytes FROM obs
    """).fetchone()
    variants = con.execute("""SELECT count(*) FROM (
        SELECT 1 FROM obs GROUP BY input,model,weight HAVING count(DISTINCT state)>1)""").fetchone()[0]
    return {**dict(counts), 'variant_groups': variants}


def scan(args):
    roots = dict(source=args.source.resolve(), cache=args.cache.resolve())
    if not roots['source'].is_dir():
        raise Problem('missing_source', '原文根目录不存在', 3, {'source': str(roots['source'])})
    pins = anchor_map()
    identity = canonical({k: str(p) for k, p in roots.items()})
    errors = []
    missing_jobs = []
    pilots = {}
    changed = reused = missing = 0
    with closing(_connect(args.db, write=True)) as db, db:
        previous = db.execute('SELECT roots FROM meta WHERE id=1').fetchone()
        if previous and previous[0] != identity:
            raise Problem('other_roots', '索引已绑定其他根目录，请改用 --db', 6)
        if previous and not roots['cache'].is_dir():
            indexed = {r[0] for r in db.execute('SELECT DISTINCT batch FROM obs')}
            if any(batch.volume == 'cache' and name in indexed for name, batch in BATCHES.items()):
                raise Problem('missing_cache', '缓存根目录不可访问，已保留原索引', 3)
        db.execute('CREATE TEMP TABLE seen(batch,model,input,PRIMARY KEY(batch,model,input))')
        for name, batch in BATCHES.items():
            for rel, pin in sorted(pins[name].items()):
                model = rel.split('/')[0]
                try:
                    marker = below(roots[batch.volume], batch.runs + '/' + rel)
                    if not marker.exists():
                        missing_jobs.append(f'{name}/{rel}')
                        continue
                    log = job(marker, pin, model)
                except BAD_RECORD as exc:
                    errors.append({'batch': name, 'job': rel, 'error': str(exc)})
                    continue
                for key in log['inputs']:
                    try:
                        paths = files(marker.parent, key)
                        if not paths[0].parent.exists():
                            missing += 1
                            continue
                        window, raw = window_file(roots['source'], name, key, pilots)
                        stamp = _stamp([*paths, window], pin)
                        row = db.execute('SELECT stamp FROM obs WHERE batch=? AND model=? AND input=?',
                                         (name, model, key)).fetchone()
                        if not args.full and row and row[0] == stamp:
                            reused += 1
                        else:
                            data = validate(model, key, log, paths, window, raw, full=args.full)
                            if _stamp([*paths, window], pin) != stamp:
                                raise Problem('changed', '扫描期间文件发生变化')
                            db.execute('INSERT OR REPLACE INTO obs VALUES(?,?,?,?,?,?,?,?,?)',
                                       (name, model, key, rel, stamp, data['state_sha256'],
                                        data['recipe']['weight'], int(args.full), canonical(data)))
                            changed += 1
                        db.execute('INSERT INTO seen VALUES (?,?,?)', (name, model, key))
                    except BAD_RECORD as exc:
                        errors.append(dict(batch=name, model=model, sha=key, error=str(exc)))
        removed = db.execute('DELETE FROM obs WHERE (batch,model,input) NOT IN (SELECT * FROM seen)').rowcount
        report = {**_stats(db), 'checked_at': utc(), 'db': str(args.db.resolve()), 'changed': changed,
                  'unchanged': reused, 'removed': removed, 'full': args.full, 'missing_jobs': missing_jobs,
                  'missing_windows_in_jobs': missing, 'invalid': len(errors), 'errors': errors[:10]}
        report['complete'] = not (errors or missing_jobs or missing)
        db.execute('INSERT OR REPLACE INTO meta VALUES(1,?,?)', (identity, canonical(report)))
    if errors:
        raise Problem('invalid_observations', '损坏项已从索引排除', 4, report)
    if not report['records'] or (args.require_complete and not report['complete']):
        raise Problem('incomplete', '本地缺少收录的观测，请核对根目录或取回所需附件', 3, report)
    return report


def _select(args):
    filters = ['input GLOB ?']
    params = [(sha_prefix(args.sha) if args.sha is not None else '') + '*']
    for name in ('batch', 'model'):
        val = getattr(args, name)
        if val is not None:
            filters.append(name + '=?')
            params.append(val)
    return ' FROM obs WHERE ' + ' AND '.join(filters), params


def lookup(args):
    if not 1 <= args.limit <= 500 or args.offset < 0:
        raise ValueError('limit 应在 1–500 之间，offset 不能为负')
    query, params = _select(args)
    with closing(_connect(args.db)) as db:
        _roots(db)
        db.execute('BEGIN')
        total = db.execute('SELECT count(*)' + query, params).fetchone()[0]
        rows = db.execute('SELECT *' + query + ' ORDER BY input,model,batch LIMIT ? OFFSET ?',
                          [*params, args.limit, args.offset])
        items = []
        for row in rows:
            d = parse_json(row['details'])
            result = dict(batch=row['batch'], model=row['model'], input_sha256=row['input'],
                          state_sha256=row['state'], tokens=d['tokens'], state_bytes=d['state_bytes'],
                          hashed_at_scan=bool(row['full']), recipe_sha256=d['recipe_sha256'])
            if args.details:
                result.update(d)
            items.append(result)
        groups = dict(db.execute('SELECT batch, count(*)' + query + ' GROUP BY batch', params).fetchall())
        return dict(total=total, by_batch=groups, items=items, offset=args.offset, verified_now=False)


def probe(args):
    from .probe import inspect
    if args.position and len(args.position) > 64:
        raise ValueError('每次至多 64 个位置')
    return reuse(args, reader=inspect)


def reuse(args, reader=None):
    for field in ('weight', 'tokenizer', 'config', 'worker', 'recipe', 'state'):
        value = getattr(args, field)
        if value is not None and not HEX.fullmatch(value.lower()):
            raise ValueError(f'--{field} 需要完整的 64 位 SHA-256')
    if args.chunk is not None and args.chunk < 0:
        raise ValueError('--chunk 不能为负数')
    query, params = _select(args)
    with closing(_connect(args.db)) as db:
        roots = _roots(db)
        candidates = db.execute('SELECT *' + query + ' ORDER BY batch', params).fetchall()
    if not candidates:
        raise Problem('cache_miss', '未找到匹配缓存', 3, {'reusable': False})
    if len({r['input'] for r in candidates}) != 1:
        raise Problem('ambiguous', '输入前缀不唯一，请增加位数', 6)
    if args.state is not None:
        candidates = [r for r in candidates if r['state'] == args.state.lower()]
        if not candidates:
            raise Problem('cache_miss', '没有匹配的状态摘要', 3, {'reusable': False})
    if len({(r['state'], parse_json(r['details'])['recipe_sha256'],
             parse_json(r['details'])['output_sha256']) for r in candidates}) > 1:
        raise Problem('variant', '同一输入有多种采集结果或条件，请指定批次或状态摘要', 6,
                      {'reusable': False, 'batches': [r['batch'] for r in candidates]})
    row = candidates[0]
    key, name, model = row['input'], row['batch'], row['model']
    batch = BATCHES[name]
    fail = dict(reusable=False, input_sha256=key, batch=name, model=model,
                array_bytes_if_recaptured=parse_json(row['details'])['tokens'] * BYTES_PER_TOKEN[model])
    try:
        pin = anchor_map()[name][row['log']]
        record = below(roots[batch.volume], batch.runs + '/' + row['log'])
        log = job(record, pin, model)
        paths = files(record.parent, key)
        window, raw = window_file(roots['source'], name, key, {})
        stamp = _stamp([*paths, window], pin)
        data = validate(model, key, log, paths, window, raw, full=True)
        if _stamp([*paths, window], pin) != stamp or canonical(data) != row['details']:
            raise Problem('stale', '数据在扫描后变化')
    except BAD_RECORD as exc:
        raise Problem('invalid_cache', '当前缓存未通过独立复核', 4,
                      {**fail, 'reason': str(exc)}) from exc
    reasons = []
    for k in ('weight', 'tokenizer', 'worker', 'config', 'recipe'):
        wanted = getattr(args, k)
        actual = data['recipe_sha256'] if k == 'recipe' else data['recipe'][k]
        if wanted is not None and wanted.lower() != actual:
            reasons.append(k)
    if args.chunk is not None and args.chunk != (data['recipe']['chunk'] or 0):
        reasons.append('chunk')
    reasons += ['array:' + n for n in (args.array or []) if n not in ARRAYS]
    reasons += [f'position:{i}' for i in (args.position or []) if not 0 <= i < data['tokens']]
    if reasons:
        raise Problem('incompatible', '现有观测不满足读法或模型约束', 4,
                      {**fail, 'unmet': reasons, 'tokens': data['tokens']})
    if reader is not None:
        try:
            result = reader(args, data, paths, window, raw, key, name)
            if _stamp([*paths, window], pin) != stamp:
                raise Problem('stale', '读取期间数据发生变化')
            return result
        except (OSError, KeyError, IndexError, TypeError, EOFError) as exc:
            raise Problem('invalid_cache', '读取观测期间文件不一致', 4, fail) from exc
    return {**data, 'batch': name, 'input_sha256': key, 'model': model,
            'reusable': True, 'forward_calls': 0, 'arrays': shapes(model, data['tokens']),
            'paths': dict(job=str(record), window=str(window), window_format='text' if raw is None else 'pilot_xml',
                          receipt=str(paths[0]), output=str(paths[1]), observations=str(paths[2])),
            'job_sha256': pin, 'receipt_sha256': log['receipts'][key],
            'verified': 'archived_job+receipt+window+output+array_headers+payload'}
