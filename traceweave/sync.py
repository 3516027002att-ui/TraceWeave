"""显式选包，按包校验和接续。计划离线且只读，恢复至独立目录。"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

from . import data
from .common import Problem, below, canonical, digest, linked, parse_json, sha_prefix


def register(sub):
    for name, help_text in (('plan', '离线核对已恢复包并估算下载与空间上界'),
                            ('sync', '按包取回并接续，已验证包无需重下')):
        p = sub.add_parser(name, help=help_text)
        select = p.add_mutually_exclusive_group(required=True)
        select.add_argument('--package', action='append', help='精确包名，可重复')
        select.add_argument('--group', action='append', help='精确分组，可重复')
        select.add_argument('--sha', help='一个输入的唯一 SHA-256 前缀，选含它的全部观测包')
        select.add_argument('--all', action='store_true', help='显式选择整份清单')
        p.add_argument('--dest', required=True, type=Path, help='独立的恢复目录')
        mode = p.add_mutually_exclusive_group()
        mode.add_argument('--from-dir', type=Path, help='仅使用该目录下的本地密文，禁止联网')
        mode.add_argument('--encrypted-only', action='store_true', help='只下载并校验密文')
        p.add_argument('--max-download-bytes', type=int, help='本次计划的密文总字节上限')
        p.add_argument('--reserve-bytes', type=int, default=0, help='恢复后至少保留的可用空间')
        if name == 'sync':
            p.add_argument('--identity', type=Path, default=data.IDENTITY)
            p.add_argument('--age', type=Path)


def selected(args, items):
    if args.package:
        unknown = set(args.package) - items.keys()
        keys = dict.fromkeys(args.package)
    elif args.group:
        unknown = set(args.group) - {i['group'] for i in items.values()}
        keys = [k for k, i in items.items() if i['group'] in args.group]
    elif args.sha is not None:
        prefix = sha_prefix(args.sha)
        matches = {h for i in items.values() for h in i['inputs'] if h.startswith(prefix)}
        if len(matches) > 1:
            raise Problem('ambiguous', '输入摘要不唯一，请增加位数', 6)
        unknown = set() if matches else {prefix}
        keys = [k for k, i in items.items() if matches.intersection(i['inputs'])]
    else:
        unknown, keys = set(), items.keys()
    if unknown or not keys:
        raise Problem('not_found', '清单中没有匹配项', 3, {'missing': sorted(unknown)})
    return {k: items[k] for k in keys}


def receipt_name(slug):
    return '.traceweave/receipts/' + slug + '.json'


def receipt_file(info, members, slug):
    raw = canonical({'schema': 1, 'package': slug, 'files': members}).encode()
    data.check(hashlib.sha256(raw).hexdigest() == info['manifest_sha256'], '内层收据与包索引不符')
    return receipt_name(slug), raw


def completed(args, slug, info):
    if args.encrypted_only:
        path = below(args.dest, info['name'])
        if not path.exists():
            return False
        data.check_cipher(path, info)
        return True
    path = below(args.dest, receipt_name(slug))
    if not path.exists():
        return False
    data.check(path.is_file() and path.stat().st_size <= data.MAX_MANIFEST, '本地收据无效', package=slug)
    raw = path.read_bytes()
    data.check(hashlib.sha256(raw).hexdigest() == info['manifest_sha256'], '本地收据摘要不符', package=slug)
    receipt = parse_json(raw)
    members = receipt['files']
    data.check(receipt['schema'] == 1 and receipt['package'] == slug and len(members) == info['files']
               and sum(v[0] for v in members.values()) == info['unpacked'], '本地收据与包索引不符', package=slug)
    complete = True
    for rel, (size, sha) in members.items():
        f = below(args.dest, rel)
        if not f.exists():
            complete = False
        elif not f.is_file() or f.stat().st_size != size or digest(f) != sha:
            raise Problem('destination_conflict', '已恢复文件内容变化，拒绝覆盖', 6,
                          {'member': rel, 'package': slug})
    return complete


def plan(args, items):
    if args.reserve_bytes < 0 or (args.max_download_bytes is not None and args.max_download_bytes < 0):
        raise ValueError('保留空间和下载预算不能为负数')
    if linked(args.dest) or (args.from_dir is not None and linked(args.from_dir)):
        raise Problem('unsafe_path', '拒绝链接目录')
    root = args.dest.resolve()
    while not root.exists() and root != root.parent:
        root = root.parent
    if not root.is_dir():
        raise ValueError('恢复目录或其上级不可用')
    remaining = []
    done = []
    download = peak = retained = 0
    for slug, info in items.items():
        if completed(args, slug, info):
            done.append(slug)
            continue
        if args.from_dir is not None:
            path = below(args.from_dir, info['name'])
            if not path.is_file():
                raise Problem('not_found', '离线目录缺密文', 3, {'package': slug})
            data.check_cipher(path, info)
        else:
            download += info['bytes']
        remaining.append(slug)
        # 串行恢复。保守地重复计入共享文件，为每份收据预留允许的最大长度。
        retained += info['bytes'] if args.encrypted_only else info['unpacked'] + data.MAX_MANIFEST
        temporary = info['bytes'] if not args.encrypted_only and args.from_dir is None else 0
        peak = max(peak, retained + temporary + (16 << 20))
    free = shutil.disk_usage(root).free
    fits = (not remaining or peak + args.reserve_bytes <= free) and (
        args.max_download_bytes is None or download <= args.max_download_bytes)
    return dict(packages=len(items), verified=done, pending=remaining, download_bytes=download,
                free_bytes=free, reserve_bytes=args.reserve_bytes, peak_extra_bytes=peak,
                max_download_bytes=args.max_download_bytes, fits=fits, dest=str(args.dest.resolve()),
                mode='encrypted' if args.encrypted_only else 'offline' if args.from_dir else 'restore')


def run(args, items):
    picked = selected(args, items)
    report = plan(args, picked)
    if not report['fits']:
        raise Problem('over_budget', '下载预算或可用空间不足', 5, report)
    if args.op == 'plan':
        return report
    finished = []
    for slug in report['pending']:
        info = picked[slug]
        one = argparse.Namespace(**vars(args))
        one.package = slug
        one.op = 'restore' if args.from_dir is not None else 'fetch'
        if args.from_dir is not None:
            one.file = below(args.from_dir, info['name'])
        try:
            required = (info['bytes'] if args.from_dir is None else 0) + (16 << 20)
            if not args.encrypted_only:
                required += info['unpacked'] + data.MAX_MANIFEST
            data.room(args.dest, required + args.reserve_bytes)
            data.transfer(one, info, receipt=not args.encrypted_only)
        except Problem as exc:
            raise Problem(exc.code, str(exc), exc.exit_code, {
                'package': slug, 'finished': finished, 'cause': exc.detail}) from exc
        except OSError as exc:
            code = 'conflict' if isinstance(exc, FileExistsError) else 'io_error'
            raise Problem(code, str(exc), 6 if code == 'conflict' else 4,
                          {'package': slug, 'finished': finished}) from exc
        finished.append(slug)
    return dict(packages=len(picked), restored=finished, verified=report['verified'],
                downloaded_bytes=report['download_bytes'], mode=report['mode'], dest=report['dest'])
