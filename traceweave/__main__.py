"""TraceWeave 的唯一输出通道为一行 UTF-8 JSON。"""
import argparse
import os
import sqlite3
import sys

from . import __version__, budget, data, evidence, index, legacy, origin, replay, study
from .common import Problem, canonical


class Help(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('allow_abbrev', False)
        super().__init__(*args, **kwargs)

    def error(self, message):
        raise Problem('usage', message, 2, {'usage': self.format_usage().strip()})

    def print_help(self, file=None):
        raise Help(self.format_help())


def make_parser():
    parser = Parser(prog='traceweave', description='迹织 · Agent 研究端。默认离线，无交互输入。')
    subs = parser.add_subparsers(dest='command', required=True)
    for module in (evidence, budget, study, replay, data, index, origin, legacy):
        module.register(subs)
    return parser


def run(argv):
    head = {'schema': 1, 'version': __version__, 'command': argv[0] if argv and not argv[0].startswith('-') else None}
    try:
        if argv == ['--version']:
            result = {'version': __version__}
        else:
            parsed = make_parser().parse_args(argv)
            result = parsed.handler(parsed)
        return 0, {**head, 'ok': True, 'result': result}
    except Help as info:
        return 0, {**head, 'ok': True, 'result': {'help': str(info)}}
    except Problem as exc:
        problem = exc
    except FileNotFoundError as exc:
        problem = Problem('not_found', f'路径未找到 {exc.filename or str(exc)}', 3)
    except (FileExistsError, sqlite3.OperationalError) as exc:
        problem = Problem('conflict', str(exc), 6)
    except (ValueError, OverflowError, RecursionError) as exc:
        problem = Problem('invalid_argument', str(exc), 2)
    except (OSError, sqlite3.DatabaseError) as exc:
        problem = Problem('io_error', str(exc), 4)
    except KeyboardInterrupt:
        problem = Problem('interrupted', '任务已中止', 130)
    except Exception as exc:
        problem = Problem('internal_error', type(exc).__name__, 1)
    return problem.exit_code, {**head, 'ok': False, 'error': {
        'code': problem.code, 'message': str(problem), 'detail': problem.detail}}


def main():
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[var] = '1'
    code, obj = run(sys.argv[1:])
    sys.stdout.buffer.write((canonical(obj) + '\n').encode('utf-8', errors='backslashreplace'))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
