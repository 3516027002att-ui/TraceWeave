"""从已核原生观测中读取小范围统计。原始词号、向量及文本默认不输出。"""
from __future__ import annotations

import hashlib
import math
import re
import struct
import zipfile

from .common import Problem, parse_json
from .observation import require, sealed, shapes


def _positions(args, offsets, length):
    if args.position:
        return list(dict.fromkeys(args.position))
    if not re.fullmatch('[0-9]+:[0-9]+', args.span):
        raise ValueError('--span 使用零基半开字符区间，例如 3:8')
    start, stop = map(int, args.span.split(':'))
    if not 0 <= start < stop <= length:
        raise ValueError('字符范围越界或为空')
    positions = [i for i, (left, right) in enumerate(offsets) if left < stop and start < right]
    if not 1 <= len(positions) <= 64:
        raise ValueError('字符范围须覆盖 1 至 64 个原生词片')
    return positions


def _native(out, i):
    # project() 用位置 j 的分布评价位置 j+1 的词片。首词片没有此项。
    j = i - 1
    result = dict(position=i, char_span=out['offsets'][i], observed=None,
                  next_best_logp=out['maxlogit'][i] - out['logz'][i], vectors={})
    if i:
        logp = out['logp'][j]
        rank = out['rank'][j]
        require(type(rank) is int and rank > 0 and math.isfinite(logp)
                and math.isclose(logp, out['true_logit'][j] - out['logz'][j], abs_tol=1e-7),
                '原生概率、目标和排名不一致')
        result['observed'] = dict(predicted_at=j, logp=logp, probability=math.exp(logp),
                                  surprisal_bits=-logp / math.log(2), rank=rank)
    return result


def _read_rows(file, info, shape, positions):
    """固定为已核验过的未压缩、C 顺序、FP32 的 NPY。仅定位所需行。"""
    require(info.compress_type == zipfile.ZIP_STORED and info.flag_bits == 0,
            '只支持封存格式的未压缩 NPY')
    file.seek(info.header_offset)
    header = file.read(30)
    require(len(header) == 30 and header[:4] == b'PK\x03\x04', 'NPZ 本地头错误')
    length, extra = struct.unpack_from('<HH', header, 26)
    require(file.read(length) == info.filename.encode('ascii'), 'NPZ 数组名不一致')
    file.seek(extra, 1)
    raw = file.read(10)
    require(len(raw) == 10 and raw[:8] == b'\x93NUMPY\x01\x00', 'NPY 格式变化')
    skip = struct.unpack_from('<H', raw, 8)[0]
    row = struct.Struct(f'<{math.prod(shape[1:])}f')
    require(10 + skip + shape[0] * row.size == info.file_size, '行数和容器字节数不符')
    base = file.tell() + skip
    for pos in sorted(positions):
        file.seek(base + pos * row.size)
        block = file.read(row.size)
        require(len(block) == row.size, '数组行不完整')
        values = row.unpack(block)
        require(all(math.isfinite(x) for x in values), '数组含非有限数字')
        yield pos, dict(l2=math.sqrt(math.fsum(x*x for x in values)),
                        mean=math.fsum(values) / len(values),
                        row_sha256=hashlib.sha256(block).hexdigest())


def inspect(args, data, paths, window, raw, key, batch):
    text = (sealed(window, key) if raw is None else raw).decode('utf-8')
    output = parse_json(sealed(paths[1], data['output_sha256']))
    positions = _positions(args, output['offsets'], len(text))
    rows = {p: _native(output, p) for p in positions}
    if args.text:
        for row in rows.values():
            start, end = row['char_span']
            row['text'] = text[start:end]
    arrays = shapes(args.model, data['tokens'])
    dims = {k: arrays[k][1:] for k in args.array or ()}
    if dims:
        try:
            with paths[2].open('rb') as file, zipfile.ZipFile(file) as archive:
                for k in dims:
                    info = archive.getinfo(k + '.npy')
                    for p, stats in _read_rows(file, info, arrays[k], positions):
                        rows[p]['vectors'][k] = stats
        except (struct.error, zipfile.BadZipFile) as exc:
            raise Problem('invalid_cache', '读取时 NPZ 格式变化') from exc
    return dict(batch=batch, model=args.model, input_sha256=key, state_sha256=data['state_sha256'],
                output_sha256=data['output_sha256'], recipe_sha256=data['recipe_sha256'],
                tokens=data['tokens'], chars=len(text), row_shapes=dims, rows=list(rows.values()),
                log_base='e', offsets='unicode_codepoints_zero_based_half_open', forward_calls=0)
