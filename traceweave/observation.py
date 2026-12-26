"""只核验封存前向的文件与依赖。查询、登记、核验都不会向模型提供输入。"""
from __future__ import annotations

import ast
import hashlib
import math
import struct
import zipfile

from .common import HEX, ROOT, Problem, below, canonical, digest, parse_json
from .layout import BATCHES, SCALE, pilot_windows

ARRAYS = ('h0', 'q12', 'k12', 'h12', 'qend', 'kend', 'hend', 'norm')
# h, query heads, key heads, head dimension, block count
ARCH = {'qwen': (1024, 8, 2, 256, 24), 'dec': (1024, 8, 2, 256, 24),
        'bloom': (1024, 16, 16, 64, 24), 'smol': (960, 15, 5, 64, 32)}


def require(ok, reason):
    if not ok:
        raise Problem('invalid_observation', reason)


def shapes(model, n):
    hidden, q, k, d, _ = ARCH[model]
    return {name: (n, hidden) if name[0] in ('h', 'n') else
            (n, q if name[0] == 'q' else k, d) for name in ARRAYS}


def headers(path, model, n):
    """只读 NPY 头，不导入 NumPy 或 pickle。拒绝截短、缺层和多余成员。"""
    expected = shapes(model, n)
    with zipfile.ZipFile(path, 'r') as archive:
        wanted = {name + '.npy' for name in expected}
        require(len(archive.namelist()) == len(wanted) and set(archive.namelist()) == wanted,
                '数组字段缺失、重复或多余')
        for name, shape in expected.items():
            member = archive.getinfo(name + '.npy')
            with archive.open(member) as src:
                require(src.read(8) == b'\x93NUMPY\x01\x00', '采集格式需要 NPY v1.0')
                size = struct.unpack('<H', src.read(2))[0]
                require(0 < size <= 4096, 'NPY 头长度无效')
                header = ast.literal_eval(src.read(size).decode('ascii').strip())
                require(header == {'descr': '<f4', 'shape': shape, 'fortran_order': False}
                        and member.file_size == 10 + size + math.prod(shape) * 4,
                        f'{name} 的位置、维度或精度不符')
    return expected


def sealed(path, pin, limit=2**24):
    require(path.stat().st_size <= limit, f'{path.name} 超长')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, f'{path.name} 摘要不符')
    return data


def job(path, pin, model):
    d = parse_json(sealed(path, pin))
    require(d['rc'] == 0 and d['model'] == model and len(d['inputs']) == len(d['receipts'])
            and set(d['inputs']) == set(d['receipts']), '采集任务未成功结束或清单不完整')
    require(all(HEX.fullmatch(h) and HEX.fullmatch(sha) and d['before']['text/' + h + '.txt'] == h
                for h, sha in d['receipts'].items()), '输入与逐窗收据不符')
    worker = 'long/reader.py' if 'reader' in d else 'record.py'
    code_pin = d.get('worker') or d['reader']
    original = 'read.py' if worker.startswith('long/') else 'record.py'
    require(code_pin == d['before'][original] == digest(ROOT / SCALE / worker), '采集代码与快照不符')
    model_pin = d['pin']
    require(all(HEX.fullmatch(model_pin[k]) for k in ('expected_sha256', 'config', 'tokenizer')),
            '模型或分词器标识缺失')
    return d


def window_file(source, batch, key, pilots):
    rel = BATCHES[batch].text + '/' + key + '.txt'
    path = below(source, rel)
    if path.is_file() or batch not in ('pilot', 'long-trial'):
        return path, None
    if not pilots:
        pilots.update({k: (xml, text) for k, xml, text in pilot_windows(source)})
    return pilots[key]


def files(folder, key):
    base = below(folder, key)
    return [below(base, name) for name in ('receipt.json', 'output.json', 'observations.npz')]


def _native(out, n, text):
    require(len(out['ids']) == len(out['offsets']) == n
            and all(type(i) is int and i >= 0 for i in out['ids']), '词片序列长度或类型有误')
    require(all(len(out[k]) == n for k in ('best', 'logz', 'maxlogit')) and
            all(len(out[k]) == n - 1 for k in ('true_logit', 'rank', 'logp')) and
            all(math.isfinite(v) and v <= 1e-6 for v in out['logp']), '原生输出长度或概率有误')
    require(all(type(y) is int and y >= 0 for y in out['best'])
            and all(type(y) is int and y > 0 for y in out['rank'])
            and all(type(y) in (float, int) and math.isfinite(y)
                    for k in ('logz', 'maxlogit', 'logp', 'true_logit') for y in out[k])
            and all(math.isclose(p, t - z, abs_tol=1e-7)
                    for p, t, z in zip(out['logp'], out['true_logit'], out['logz'])),
            '目标词片概率或排名无效')
    prev = 0
    for left, right in out['offsets']:
        require(type(left) is int and type(right) is int and 0 <= left < right <= len(text)
                and left <= prev <= right, '词片偏移有缺口或越界')
        prev = right
    require(prev == len(text), '词片未覆盖全文')


def validate(model, key, log, paths, window, raw=None, *, full):
    rec, output, npz = paths
    receipt = parse_json(sealed(rec, log['receipts'][key], limit=1 << 16))
    pin = log['pin']
    n = receipt['size']
    require(type(n) is int and 0 < n <= 16384 and receipt['model'] == model
            and receipt['layers'] == ARCH[model][-1] and receipt['sha'] == key
            and receipt['weight'] == pin['expected_sha256'] and receipt.get('chunk') == log.get('chunk')
            and set(receipt['files']) == {'output.json', 'observations.npz'}
            and all(HEX.fullmatch(h) for h in receipt['files'].values()), '输入、模型、分块或收据字段不符')
    raw = sealed(window, key) if raw is None else raw
    require(hashlib.sha256(raw).hexdigest() == key, '输入与采集窗口不符')
    out = parse_json(sealed(output, receipt['files']['output.json']))
    _native(out, n, raw.decode('utf-8'))
    if full:
        require(digest(npz) == receipt['files']['observations.npz'], 'observations.npz 摘要不符')
    headers(npz, model, n)
    recipe = dict(model=model, weight=receipt['weight'], tokenizer=pin['tokenizer'],
                  config=pin['config'], worker=log.get('worker') or log['reader'],
                  chunk=log.get('chunk'), dtype='float32', torch=receipt['torch'],
                  transformers=receipt['version'], module=receipt['module'], layers=receipt['layers'])
    return dict(tokens=n, recipe=recipe, recipe_sha256=hashlib.sha256(canonical(recipe).encode()).hexdigest(),
                offsets_ids_sha256=hashlib.sha256(canonical([out['ids'], out['offsets']]).encode()).hexdigest(),
                output_sha256=receipt['files']['output.json'], state_sha256=receipt['files']['observations.npz'],
                state_bytes=npz.stat().st_size)


BAD_RECORD = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError,
              OverflowError, SyntaxError, zipfile.BadZipFile, struct.error, EOFError, Problem)
