"""外刊实验统一入口。只在全部观察、提议和触发回执通过后加载评分器。"""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile

E = Path(__file__).resolve().parent
X, S = E.parent, E.parent.parent
A, G = S/'hold', S/'decisions'
CACHE = Path('D:/OpenO1-research/20261224/follow/external')
TASKS = ('numeric', 'joint')
K = ('qwen', 'dec', 'bloom', 'smol')
Q = K[:2]
MODELS = {'a': Q, 't': Q, 'b': K}
TASK = {'a': 'numeric', 'b': 'joint', 't': 'numeric'}
STAGES = tuple((stage, model) for stage in ('a', 't', 'b') for model in MODELS[stage])
SOFT = ('softtext', 'softnative', 'softhidden', 'soft12', 'softend')
sys.dont_write_bytecode = True
sys.path[:0] = [str(E), str(X), str(A), str(G), str(S)]
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[key] = '1'


def require(condition, why):
    if not condition:
        raise ValueError(why)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def put(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=1)


def persist(path, obj, write):
    if write and not path.exists():
        put(path, obj)
    require(read(path) == obj, f'已有记录不一致 {path}')
    return sha(path)


def cached(task):
    return CACHE/('tables' if task == 'numeric' else 'sentences')


def planfile(task):
    require(task in TASKS, '未知任务')
    return E/task/('input.json' if task == 'numeric' else 'plan.json')


def plan(task):
    """盲阶段仅校验文件摘要和窗口清单，不解析图、目录或覆盖明细。"""
    p = E/task
    obj = read(planfile(task))
    for key, path in (('graph', p/'private.json'), ('coverage', p/'coverage.json'),
                      ('pre', E/'pre.json'), ('source', E/'source_lock.json')):
        require(obj[key] == sha(path), f'{task} 的 {key} 封印失配')
    order = obj['order']
    require(order == sorted(set(order)) and all(re.fullmatch(r'[0-9a-f]{64}', h) for h in order),
            '窗口清单重复或命名错误')
    require(not obj['files'] and len(order) == obj['included'], '窗口数量失配')
    require(all(m in obj['tokens'] and 0 <= obj['tokens'][m] <= 2048*len(order) for m in K),
            '词片总数不合法')
    return obj


def lock_inputs():
    import weave
    weave.check()
    catalog = read(E/'source_lock.json')
    require(catalog['source'] == sha(E/'sources.json') and catalog['lock'] == sha(E/'lock.json'),
            '来源封印失配')
    for task in TASKS:
        q = plan(task)
        for h in q['order']:
            require(sha(E/task/'text'/(h+'.txt')) == h, f'{task} 正文摘要失配')


def receipt(base):
    mark = read(base/'seal.json')
    tag = mark['tag']
    require(tag.isalnum(), '异常运行标签')
    dest = base/tag
    require(sha(dest/'done.json') == mark['receipt'], '结束收据摘要失配')
    done, start = read(dest/'done.json'), read(dest/'start.json')
    require(done['start'] == sha(dest/'start.json') and done['log'] == sha(dest/'run.log')
            and not done['rc'] and not done['stop'], '启动、日志或结束状态失配')
    return dest, start, done


def weight_record(model, weight, held, tokenizer):
    import numpy as np
    base = E/'fit'/model
    work, start, done = receipt(base)
    require(weight == work/'weights.json' and done['outputs'] == {'weights.json': sha(weight)},
            '训练仅应产生一份权重')
    code = {'soft.py': E/'soft.py', 'relations.py': X/'relations.py',
            'propose.py': G/'propose.py', 'frames.py': G/'frames.py', 'tokenizer.json': tokenizer}
    training = {k: sha(v) for k, v in code.items()}
    bloom = model == 'bloom'
    require(start['entry'] == 'soft.py' and start['args'] == ['fit', 'bloom' if bloom else 'standard']
            and all(start['inputs'].get(k) == h for k, h in training.items()), '训练入口或程序不一致')
    saved = read(weight)
    require(saved['training'] == training and saved['version'] == np.__version__
            and saved['bloom'] is bloom and set(saved['methods']) == set(SOFT), '权重与评分程序不匹配')
    names = {k.split('/')[1] for k in start['inputs'] if k.startswith('data/')}
    require(saved['inputs'] == sorted(names) and names and not names.intersection(held),
            '训练窗口不匹配或与外刊正文重叠')
    return {p.relative_to(E).as_posix(): sha(p) for p in
            (base/'seal.json', work/'start.json', work/'run.log', work/'done.json', weight)}


def trained(full):
    import fit_job
    import isolated as iso
    held = set(plan('joint')['order'])
    output = {}
    baseline = None
    for m in K:
        path = fit_job.verify(m, full=full)
        tokenizer = iso.folder(m)/'tokenizer.json'
        require(sha(tokenizer) == iso.MODELS[m]['tokenizer'], '原分词器失配')
        output[m] = weight_record(m, path, held, tokenizer)
        state = read(path)
        comparison = (state['evidence'], state['methods']['softtext'])
        if baseline is None:
            baseline = comparison
        require(comparison == baseline, '各模型的弱标签训练清单或纯文字权重不同')
    return output


def prior_training(m):
    base = A/'numeric'/'blind'/m
    mark = read(base/'seal.json')
    require(mark['tag'].isalnum(), '旧训练标签失配')
    work = base/mark['tag']
    require(sha(work/'done.json') == mark['receipt'], 'A 旧训练收据失配')
    done = read(work/'done.json')
    require(done['outputs']['train.json'] == sha(work/'train.json') and not done['exit']
            and not done['stop'] and done['start'] == sha(work/'start.json')
            and done['log'] == sha(work/'run.log'), 'A 旧训练文件失配')
    return work


def old_pins():
    """对照上层既有封印，避免为已经变动的旧程序重新背书。"""
    import rank_job
    import graphs
    rank_job.checkpins()
    graphs.check_ref()
    tables = [(S, read(X/'lock_a.json')['files']),
              (S, read(X/'lock_b.json')['protocol']['files']),
              (X, read(X/'lock_t.json')['files']),
              (S, read(S/'frozen.json')['files'])]
    files = {}
    for root, manifest in tables:
        for name, expected in manifest.items():
            path = root/name
            require(sha(path) == expected, f'旧程序摘要变动 {name}')
            files[path.relative_to(S).as_posix()] = expected
    for m in Q:
        work = prior_training(m)
        for path in (work.parent/'seal.json', work/'start.json', work/'done.json', work/'train.json'):
            files[path.relative_to(S).as_posix()] = sha(path)
    for path in [S/n for n in ('frozen.json', 'calibration.json', 'operations.md',
                               'decisions/collect_states.py', 'hold/run_hold.py', 'hold/method.md')]+[
            X/n for n in ('lock_a.json', 'lock_b.json', 'lock_t.json', 'score_b.py', 'graphs.py')]:
        files[path.relative_to(S).as_posix()] = sha(path)
    return files


def protocol(full=False):
    import observations as obs
    require(__debug__, '既有程序的断言不可禁用')
    require(tuple(obs.K) == K and tuple(obs.rh.Q) == Q, '旧模型顺序不一致')
    lock_inputs()
    names = ('soft.py', 'soft.md', 'fit_job.py', 'fit_lock.json', 'score_ext.py',
             'score_ext_test.py', 'run_ext.py', 'run_ext_test.py', 'weave.py', 'pre.json',
             'sample.md', 'design.md', 'source_lock.json', 'lock.json')
    methods = {name: sha(E/name) for name in names}
    return dict(external=methods, old=old_pins(), fit=trained(full),
                plans={task: sha(planfile(task)) for task in TASKS},
                model_seal=sha(S.parent.parent/'seal.json'))


def verified_protocol(obj):
    require(read(E/'method_lock.json')['protocol'] == obj, '总方法锁失配')
    return sha(E/'method_lock.json')


def verify_lock(full=False):
    return verified_protocol(protocol(full))


def forward_pins(task, method):
    import observations as o
    return dict(plan=sha(planfile(task)), method=method, adapter=sha(Path(o.__file__)),
                pins={n: sha(S/n) for n in ('record.py', 'pool.py', 'frozen.json', 'operations.md',
                                            'calibration.json', 'batch.py', 'blind.py',
                                            'decisions/collect_states.py', 'hold/run_hold.py')})


def allow_lock():
    """缺少方法锁时，不能在前向或任何提议之后补锁。"""
    for task in TASKS:
        require(not any((E/task/name).exists() for name in
                        ('states.json', 'complete.json', 'forward.json', 'blind', 'triggers')),
                '已有前向或提议，禁止事后补锁')
        for name in ('runs_hold', 'reads_hold', 'runs_joint'):
            root = cached(task)/name
            require(not root.exists() or not any(root.iterdir()), '已有外刊计算缓存，禁止事后补锁')


def lock():
    path = E/'method_lock.json'
    if path.exists():
        method = verify_lock(True)
    else:
        allow_lock()
        frozen = protocol(True)
        allow_lock()
        put(path, dict(utc=now(), protocol=frozen))
        method = verified_protocol(frozen)
    for task in TASKS:
        dest = E/task/'forward.json'
        pins = forward_pins(task, method)
        if not dest.exists():
            put(dest, dict(utc=now(), lock=pins))
        require(read(dest)['lock'] == pins, '前向锁失配')
    print('locked', method, flush=True)
    return method


@contextmanager
def configured(task, method):
    """上层适配器含模块级路径。退出时完整还原，避免 A/B 互相写入缓存。"""
    import observations as o
    import rank_job as j
    require(read(E/task/'forward.json')['lock'] == forward_pins(task, method), '前向锁失配')
    saved = [(mod, key, getattr(mod, key)) for mod, keys in (
        (o, ['X', 'ROOT', 'plan', 'pins']), (o.pool, ['B', 'surface']),
        (o.rh, ['P', 'ROOT', 'project']), (j, ['P', 'ROOT']),
        (o.rh.batch, ['B', 'check_runs', 'check_locked', 'textfile']),
        (o.cs, ['G', 'ROOT', 'plan']), (tempfile, ['tempdir'])) for key in keys]
    try:
        o.X, o.ROOT, o.plan = E, CACHE, plan
        o.pins = lambda t: forward_pins(t, method)
        o.configure(task)
        if task == 'numeric':
            j.P, j.ROOT = E/task, cached(task)
            require(o.rh.P == j.P and o.rh.ROOT == j.ROOT, '表格缓存路径不一致')
        else:
            require(o.cs.G == E and o.cs.ROOT == cached(task), '正文缓存路径不一致')
        yield o
    finally:
        for mod, key, value in reversed(saved):
            setattr(mod, key, value)


def observed(task, full=False):
    method = verify_lock()
    with configured(task, method) as o:
        if task == 'joint':
            o.cs.seal('joint', False, full)
        else:
            o.rh.seal(False, full)


def gpu(task, tag):
    method = verify_lock()
    require(tag.isalnum(), '不合法的运行标签')
    with configured(task, method) as o:
        joint = task == 'joint'
        final = E/task/('states.json' if joint else 'complete.json')
        if final.exists():
            return o.cs.seal(task, False) if joint else o.rh.seal(False)
        for m in (K if joint else Q):
            if plan(task)['order']:
                if o.pool.free() < 3500:
                    raise MemoryError('前向前可用内存不足')
                o.pool.run('joint' if joint else 'hold', m, tag)
            if joint:
                o.cs.verified(task, m)
            else:
                o.rh.runs('hold', m)
        if joint:
            o.cs.seal(task, True)


def cpu(tag):
    method = verify_lock()
    require(tag.isalnum(), '不合法的运行标签')
    with configured('numeric', method) as o:
        if (E/'numeric/complete.json').exists():
            return o.rh.seal(False)
        for m in Q:
            o.rh.runs('hold', m)
            if plan('numeric')['order']:
                o.rh.batch.launch('hold', m, tag)
        o.rh.seal(True)


def destination(stage, m):
    return E/TASK[stage]/('triggers' if stage == 't' else 'blind')/m


def build(stage, m, method, o):
    """只给隔离工人所需程序、分词器、拟合系数、正文和已封原生观测。"""
    import fit_job
    import rank_job as j
    task = TASK[stage]
    p = E/task
    order = plan(task)['order']
    extra, files = {}, {}
    output = {h+'.json' for h in order}
    args = []
    if stage in ('t', 'b'):
        token = o.folder(m)/'tokenizer.json'
        require(sha(token) == o.MODELS[m]['tokenizer'], '分词器摘要失配')
        extra['tokenizer.json'] = token
    if stage == 'b':
        code = {'soft.py': E/'soft.py', 'relations.py': X/'relations.py',
                'propose.py': G/'propose.py', 'frames.py': G/'frames.py'}
        main = 'soft.py'
        extra['weights.json'] = fit_job.verify(m)
        args = ['bloom' if m == 'bloom' else 'standard']
        obs = p/'states.json'
        rec, logs = o.cs.verified('joint', m)
        expected = dict(logs=logs, files={h: r['files'] for h, r in rec.items()})
        require(sorted(rec) == order and read(obs)['models'][m] == expected, '正文观察记录不一致')
        for h, r in rec.items():
            require(set(r['files']) == {'output.json', 'observations.npz'}, '观测文件范围不一致')
            files[f'data/{h}/input.txt'] = (p/'text'/(h+'.txt'), h)
            for name, digest in r['files'].items():
                files[f'data/{h}/{name}'] = (cached(task)/'runs_joint'/m/h/name, digest)
    else:
        main = 'anchors.py' if stage == 'a' else 'trigger_a.py'
        code = {'ranker.py': A/'ranker.py', main: X/main}
        obs = p/'complete.json'
        if order:
            if stage == 'a':
                output.add('train.json')
            for kind in (('train', 'test') if stage == 'a' else ('test',)):
                items = j.origin_set(m, kind)
                if kind == 'train':
                    require(not set(items).intersection(order), '训练与外刊表窗重叠')
                else:
                    require(sorted(items) == order, '表格观察记录不一致')
                for h, (sources, checks) in items.items():
                    for n, f in sources.items():
                        files[f'{kind}/{h}/{n}'] = f, checks[n]
    pin = dict(lock=method, observations=sha(obs), model=m)
    return code, extra, files, main, args, output, pin


def empty_worker(base, tag, setup):
    """空窗没有工人进程。仅封存本次实际校验的输入，避免伪造运行资源或训练结果。"""
    code, extra, files, main, args, output, pin = setup
    require(not files and not output, '非空输入不得走空窗')
    inputs = {name: sha(path) for name, path in {**code, **extra}.items()}
    fields = dict(inputs=inputs, pin=pin, entry=main, args=args, empty=True)
    if tag and not (base/'seal.json').exists():
        require(tag.isalnum(), '标签格式错误')
        work = base/tag
        work.mkdir(parents=True)
        put(work/'start.json', dict(fields, utc=now()))
        with (work/'run.log').open('xb') as out:
            out.write(b'empty plan / no worker launched\n')
        put(work/'done.json', dict(start=sha(work/'start.json'), log=sha(work/'run.log'),
                                   utc=now(), rc=0, stop=None, empty=True, seconds=0,
                                   peak=None, low=None, outputs={}))
        put(base/'seal.json', dict(tag=tag, receipt=sha(work/'done.json')))
    work, start, done = receipt(base)
    require(start == dict(fields, utc=start['utc']) and done.get('empty') is True
            and done['outputs'] == {} and done['peak'] is None and done['low'] is None
            and done['seconds'] == 0, '空窗回执不一致')
    return work


def worker(stage, m, tag, method, o):
    import isolated as iso
    base = destination(stage, m)
    setup = build(stage, m, method, o)
    if not plan(TASK[stage])['order']:
        return empty_worker(base, tag, setup)
    if tag and not (base/'seal.json').exists():
        iso.launch(base, tag, cached(TASK[stage]), *setup)
    receipt(base)
    path = iso.verify(base, *setup)
    if stage == 'a':
        train = read(path/'train.json')
        add = train.pop('anchor_run')
        require(train == read(prior_training(m)/'train.json') and add['anchor_added'] == 69
                and add['native_added'] == 35, 'A 原训练结果或增量特征数不一致')
    return path


def workers(stage, method, tag='', full=False):
    require(stage in TASK and (not tag or tag.isalnum()), '提议阶段或标签不合法')
    task = TASK[stage]
    with configured(task, method) as o:
        if task == 'numeric':
            o.rh.seal(False, full)
        else:
            o.cs.seal(task, False, full)
        return {m: worker(stage, m, tag, method, o) for m in MODELS[stage]}


def gate(method):
    """先检查所有回执是否在场，再复核每项内容。此函数不读评分或私图。"""
    records = {}
    for stage, m in STAGES:
        base = destination(stage, m)
        path, start, done = receipt(base)
        task = TASK[stage]
        observations = E/task/('states.json' if stage == 'b' else 'complete.json')
        require(start['pin'] == dict(lock=method, observations=sha(observations), model=m),
                '提议未绑定同一方法锁和对应观察')
        empty = not plan(task)['order']
        require(bool(done.get('empty')) == empty and bool(start.get('empty')) == empty,
                '空窗状态与计划不符')
        records[f'{stage}/{m}'] = dict(seal=sha(base/'seal.json'), start=sha(path/'start.json'),
                                       done=sha(path/'done.json'), empty=empty)
    require(len(records) == 8, '须有六份盲提议和两份触发回执')
    return dict(lock=method, receipts=records,
                forward={t: sha(E/t/'forward.json') for t in TASKS},
                observations={t: sha(E/t/('states.json' if t == 'joint' else 'complete.json'))
                              for t in TASKS})


def verify_blind(write=False, full=False):
    method = verify_lock()
    initial = gate(method)
    out = E/'blind_lock.json'
    if not write or out.exists():
        require(read(out)['protocol'] == initial, '盲态总锁失配')
    else:
        targets = [E/'score_lock.json', E/'numeric/triggers.json', E/'numeric/common_a.json']
        for stage in ('a', 'b'):
            folder = E/TASK[stage]
            targets += [folder/('summary_'+stage+'.json')]
            targets += [folder/(m+'_'+stage+'.json') for m in MODELS[stage]]
        require(not any(p.exists() for p in targets), '已有评分，禁止事后补封盲态总锁')
    paths = {stage: workers(stage, method, full=full and stage != 't')
             for stage in ('a', 't', 'b')}
    require(gate(method) == initial and method == verify_lock(), '核验期间方法或盲收据变化')
    if write and not out.exists():
        put(out, dict(utc=now(), protocol=initial))
    require(read(out)['protocol'] == initial, '盲态总锁失配')
    print('blind', sha(out), flush=True)
    return method, paths


def aggregate_triggers(paths, method, write):
    p = E/'numeric'
    counts, files = {}, {}
    for m, work in paths.items():
        total = Counter()
        for h in plan('numeric')['order']:
            data = read(work/(h+'.json'))
            require(data['hash'] == h and data['counts']['prefixes'] == len(data['rows']),
                    '触发计数与提议不一致')
            total.update(data['counts'])
        counts[m], files[m] = dict(total), sha(work/'done.json')
    return persist(p/'triggers.json', dict(receipts=files, counts=counts, lock=method), write)


def score(write):
    """按顺序复验八份封印，再导入研究端评分。既有单模型结果只比对，不覆盖。"""
    method, paths = verify_blind()
    import common_a
    import score_a
    import score_ext
    blinded = sha(E/'blind_lock.json')
    final = {}
    for stage in ('a', 'b'):
        task = TASK[stage]
        p = E/task
        results = {}
        for m, work in paths[stage].items():
            new = write and not (p/(m+'_'+stage+'.json')).exists()
            if stage == 'a':
                r = score_a.score(p, cached(task), work, m, new)
            else:
                r = score_ext.score(p, work, m, new)
            results[m] = r
            print(stage, m, r['score'], r['meets'], flush=True)
        if stage == 'b':
            # softnative、内部态及并列个数可随模型不同。仅原五文字法与 softtext 需相同。
            same = ('near', 'syntax', 'ordered', 'parallel', 'linked', 'softtext')
            anchor = results[K[0]]
            for r in results.values():
                for key in ('articles', 'groups', 'items'):
                    require(r['primary'][key] == anchor['primary'][key], '模型间主组分母不一致')
                for key in ('macro', 'individual', 'hits', 'full'):
                    require(all(anchor['primary'][key][n] == r['primary'][key][n] for n in same),
                            '模型间纯文字分数不一致')
        summary = dict(lock=method, graph=sha(p/'private.json'),
                       receipts={m: sha(work/'done.json') for m, work in paths[stage].items()},
                       results=results, passes=all(results[m]['meets'] for m in Q))
        final[stage] = persist(p/('summary_'+stage+'.json'), summary, write)
        print('summary', stage, summary['passes'], final[stage], flush=True)
    final['triggers'] = aggregate_triggers(paths['t'], method, write)
    p = E/'numeric'
    final['common'] = common_a.compute(p, Q, write and not (p/'common_a.json').exists())['score']
    require(sha(E/'blind_lock.json') == blinded and read(E/'blind_lock.json')['protocol'] == gate(method)
            and verify_lock() == method, '评分过程中输入失配')
    stamp = persist(E/'score_lock.json', dict(method=method, blind=blinded, files=final), write)
    print('scores', stamp, flush=True)
    return final


def run_all(tag):
    """显式请求才顺序执行所有阶段。既有收据只核对，未封阶段按给定新标签续跑。"""
    intact = (E/'method_lock.json').exists() and all((E/t/'forward.json').exists() for t in TASKS)
    method = verify_lock() if intact else lock()
    gpu('numeric', tag)
    cpu(tag)
    gpu('joint', tag)
    for stage in ('a', 't', 'b'):
        workers(stage, method, tag)
    verify_blind(write=True, full=True)
    score(True)


def cli(argv=None):
    require(__debug__, '必须启用 Python 断言')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='op', required=True)
    for name in ('lock', 'verify-lock', 'gpu', 'cpu', 'observed', 'run', 'blind',
                 'seal', 'verify-blind', 'score', 'check', 'all'):
        cmd = commands.add_parser(name)
        if name in ('gpu', 'observed'):
            cmd.add_argument('task', choices=TASKS)
        if name in ('run', 'blind'):
            cmd.add_argument('stage', choices=tuple(MODELS))
        if name in ('all', 'run', 'cpu', 'gpu'):
            cmd.add_argument('tag')
        if name in ('verify-lock', 'observed', 'verify-blind'):
            cmd.add_argument('full', nargs='?', choices=('full',))
    ns = parser.parse_args(argv)
    op = ns.op
    if hasattr(ns, 'tag'):
        require(ns.tag.isalnum(), '标签必须为字母或数字')
    if op == 'lock':
        return lock()
    if op == 'verify-lock':
        method = verify_lock(bool(ns.full))
        require(all(read(E/t/'forward.json')['lock'] == forward_pins(t, method) for t in TASKS),
                '前向锁不一致')
        print('verified', method)
        return method
    if op == 'gpu':
        return gpu(ns.task, ns.tag)
    if op == 'cpu':
        return cpu(ns.tag)
    if op == 'observed':
        return observed(ns.task, bool(ns.full))
    if op in ('run', 'blind'):
        return workers(ns.stage, verify_lock(), ns.tag if op == 'run' else '')
    if op in ('seal', 'verify-blind'):
        return verify_blind(op == 'seal', op == 'seal' or bool(ns.full))
    if op in ('score', 'check'):
        return score(op == 'score')
    return run_all(ns.tag)


if __name__ == '__main__':
    cli()
