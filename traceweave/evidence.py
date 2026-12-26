"""沿快照中的原始行号取证，不在历史文件内写入状态。"""
import argparse
import hashlib
import os
import subprocess
import sys

from .common import ROOT, Problem
from .replay import DEFAULT_SHA


def register(subparsers):
    p = subparsers.add_parser('evidence', help='按编号、关键词或原段查证')
    which = p.add_mutually_exclusive_group()
    which.add_argument('--id', help='编号或闭区间，例如 279、273-279')
    which.add_argument('--query', help='在主题、路径和摘要中查找，不搜索私图或原文库')
    p.add_argument('--lines', action='store_true', help='返回已核对的研究原段')
    p.add_argument('--limit', type=int, default=10)
    p.add_argument('--offset', type=int, default=0)
    p.set_defaults(handler=find)
    v = subparsers.add_parser('verify', help='离线核验已收录的研究快照')
    v.add_argument('--tests', action='store_true', help='附加 NumPy 合成评分测试')
    v.set_defaults(handler=verify)


def find(args: argparse.Namespace):
    import 读 as archive

    if not 1 <= args.limit <= 300 or args.offset < 0:
        raise ValueError('limit 应在 1–300 之间，offset 不能为负')
    if args.query is not None and not args.query.strip():
        raise ValueError('查询不能为空')
    needle = (args.query or '').strip().casefold()
    lo, hi = 1, sys.maxsize
    if args.id is not None:
        import re
        if not re.fullmatch('[0-9]{1,6}(-[0-9]{1,6})?', args.id):
            raise ValueError('请用编号或区间，例如 273-279')
        ends = args.id.split('-')
        lo, hi = int(ends[0]), int(ends[-1])
        if lo < 1 or lo > hi:
            raise ValueError('无效编号范围')
    matches = []
    try:
        for index, tag, span, path, note, pin in archive.index():
            rel = path.relative_to(ROOT).as_posix()
            if not lo <= int(index) <= hi or needle not in ' '.join((tag, note, rel)).casefold():
                continue
            matches.append((index, tag, span, path, note, pin))
        results = []
        for index, tag, span, path, note, pin in matches[args.offset:args.offset+args.limit]:
            original = archive.source(path, span, pin)
            item = dict(id=index, topic=tag, path=path.relative_to(ROOT).as_posix(),
                        lines=span, summary=note, excerpt_sha256=hashlib.sha256(original.encode()).hexdigest())
            if args.lines:
                item['excerpt'] = original
            if index in ('276', '277', '279'):
                item['related'] = dict(scope='mediation/old', role='同池观测回放，不复算主检得分',
                                       example_input=DEFAULT_SHA, package='mediation-demo',
                                       command=['replay', '--sha', DEFAULT_SHA])
            if index == '278':
                item['related'] = dict(command=['budget', '--each', '100000'])
            results.append(item)
    except (ValueError, OSError) as exc:
        raise Problem('evidence_mismatch', str(exc)) from exc
    if args.id and len(matches) != hi - lo + 1:
        raise Problem('not_found', '研究编号超出收录范围', 3)
    return dict(total=len(matches), offset=args.offset, items=results)


def verify(args):
    cmd = [sys.executable, '-B', '-X', 'utf8', str(ROOT / '核验.py')]
    if args.tests:
        cmd.append('--tests')
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, encoding='utf8',
                          cwd=ROOT, env={**os.environ, 'PYTHONOPTIMIZE': '0', 'OPENBLAS_NUM_THREADS': '1'})
    if proc.returncode:
        raise Problem('snapshot_invalid', '研究快照核验失败', 4,
                      {'diagnostic': (proc.stdout + proc.stderr)[-1500:]})
    return dict(scope='snapshot', tests=args.tests, checks=proc.stdout.splitlines(),
                diagnostics=proc.stderr.splitlines())
