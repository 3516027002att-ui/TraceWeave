"""独立实验包的定位、校验和按需恢复。只允许从指定仓库的未发布草稿显式下载。"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from .common import HEX, ROOT, Problem, below, digest, linked, parse_json, parts, read_json, sha_prefix

REPO = '3516027002att-ui/TraceWeave'
REPO_ID = 1512039175
RELEASE = 497999844
TAG = 'v0.1.0'
FILE = ROOT / 'data/manifest.json'
HOME = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.local/share')) / 'TraceWeave'
IDENTITY = HOME / 'identity/traceweave.agekey'
SUFFIX = '.tar.zst.age'
MAX_MANIFEST = 8 * 2**20


def register(subparsers):
    p = subparsers.add_parser('data', help='查找、检查及按需取回加密复现包')
    sub = p.add_subparsers(dest='op', required=True)
    ls = sub.add_parser('list', help='按组名或输入摘要搜索本地清单')
    ls.add_argument('--group')
    ls.add_argument('--sha')
    ls.add_argument('--limit', type=int, default=10)
    ls.add_argument('--offset', type=int, default=0)
    ls.add_argument('--inputs', action='store_true', help='包含完整窗口 SHA-256')
    audit = sub.add_parser('audit', help='离线核对当前清单与独立分包计划')
    audit.add_argument('--require-complete', action='store_true', help='缺包返回非零')
    sub.add_parser('remote', help='联网，逐份比较 GitHub 草稿附件的大小和 SHA-256，需草稿访问权限')
    for op, label in [('verify', '离线核验本地密文'), ('restore', '离线解密、校验后恢复'),
                      ('fetch', '联网，下载并校验，可选直接恢复')]:
        item = sub.add_parser(op, help=label)
        item.add_argument('package', help='包名，例如 mediation-demo')
        if op != 'fetch':
            item.add_argument('--file', required=True, type=Path)
        if op == 'verify':
            item.add_argument('--contents', action='store_true', help='流式解密并核对全部成员，不写出明文')
        else:
            item.add_argument('--dest', required=True, type=Path, help='独立恢复目录，已有文件只允许同摘要')
        item.add_argument('--identity', type=Path, default=IDENTITY, help='age 身份文件路径')
        item.add_argument('--age', type=Path, help='age 可执行文件')
        if op == 'fetch':
            item.add_argument('--encrypted-only', action='store_true', help='只下载密文，不需要密钥')
    from . import sync
    sync.register(sub)
    p.set_defaults(handler=run)


def check(condition, message, **detail):
    if not condition:
        raise Problem('integrity', message, 4, detail or None)


def catalog():
    try:
        doc = read_json(FILE)
        check(type(doc['schema']) is int and type(doc['release']) is int
              and (doc['schema'], doc['repository'], doc['release'], doc['tag']) == (1, REPO, RELEASE, TAG)
              and isinstance(doc['assets'], list) and 0 < len(doc['assets']) <= 1000,
              '数据清单不属于当前版本')
        result = {}
        seen = set()
        for asset in doc['assets']:
            name = asset['name']
            slug = name.removesuffix(SUFFIX)
            check(re.fullmatch('[a-z0-9][a-z0-9-]{1,69}', slug) and name == slug + SUFFIX
                  and slug not in result and asset['asset_id'] not in seen, '附件名称或编号无效')
            seen.add(asset['asset_id'])
            check(all(type(asset[k]) is int and asset[k] > 0 for k in
                      ('files', 'bytes', 'unpacked', 'asset_id')) and asset['bytes'] < 2**31
                  and asset['unpacked'] < 4 * 2**30 and asset['files'] <= 50000
                  and HEX.fullmatch(asset['sha256']) and HEX.fullmatch(asset['manifest_sha256']),
                  '附件长度或摘要无效', package=slug)
            check(isinstance(asset['group'], str) and re.fullmatch('[a-z0-9-]+(?:/[a-z0-9-]+)*', asset['group'])
                  and type(asset['windows']) is int and type(asset['observations']) is int
                  and 0 <= asset['windows'] <= asset['observations'] <= asset['files']
                  and isinstance(asset['inputs'], list)
                  and all(HEX.fullmatch(h) for h in asset['inputs'])
                  and len(set(asset['inputs'])) == asset['windows'] == len(asset['inputs']),
                  '窗口清单损坏', package=slug)
            if 'models' in asset:
                models = asset['models']
                check(isinstance(models, list) and all(isinstance(m, str) and m for m in models)
                      and len(set(models)) == len(models) and len(models) * asset['windows'] == asset['observations'],
                      '模型列表与观测数不符', package=slug)
            result[slug] = asset
        return result
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        raise Problem('integrity', '数据清单格式有误') from exc


def listing(items, args):
    if not 1 <= args.limit <= 1000 or args.offset < 0:
        raise ValueError('limit 应在 1–1000 之间，offset 不能为负')
    prefix = sha_prefix(args.sha) if args.sha is not None else None
    hits = []
    groups = {}
    for slug, item in items.items():
        group = item['group']
        if args.group is not None and group != args.group:
            continue
        if prefix and not any(h.startswith(prefix) for h in item['inputs']):
            continue
        groups[group] = groups.get(group, 0) + 1
        hits.append({'package': slug, **{k: v for k, v in item.items() if k != 'inputs' or args.inputs}})
    return dict(total=len(hits), offset=args.offset, groups=groups,
                bytes=sum(a['bytes'] for a in hits), unpacked=sum(a['unpacked'] for a in hits),
                observations=sum(a['observations'] for a in hits),
                items=hits[args.offset:args.offset + args.limit])


def github(endpoint, out=subprocess.PIPE):
    gh = shutil.which('gh')
    if gh is None:
        raise Problem('dependency', '请安装并登录 GitHub CLI', 3)
    cmd = [gh, 'api', '--hostname', 'github.com', f'repos/{REPO}' + endpoint]
    if out is not subprocess.PIPE:
        cmd += ['-H', 'Accept: application/octet-stream']
    env = {**os.environ, 'GH_PROMPT_DISABLED': '1', 'GH_NO_UPDATE_NOTIFIER': '1'}
    env.pop('GH_DEBUG', None)
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL,
                              env=env, timeout=3600 if out is not subprocess.PIPE else 90)
    except subprocess.TimeoutExpired as exc:
        raise Problem('timeout', 'GitHub 请求超时', 7) from exc
    if proc.returncode:
        raise Problem('github', '无法访问 GitHub 仓库或附件，请核对网络、gh 登录账号和发布草稿读取权限', 7)
    if out is subprocess.PIPE:
        return parse_json(proc.stdout)


def draft_target():
    """分别核对仓库身份和草稿状态。GitHub 负责判定当前账号的草稿访问权限。"""
    info = github('')
    check(isinstance(info, dict) and info.get('full_name') == REPO and info.get('id') == REPO_ID,
          '远端仓库名称或编号不符')
    private = info.get('private')
    check((private is True and info.get('visibility', 'private') == 'private') or
          (private is False and info.get('visibility') == 'public'), '仓库可见性不明')
    release = github(f'/releases/{RELEASE}')
    check(isinstance(release, dict) and release.get('id') == RELEASE and release.get('tag_name') == TAG
          and release.get('draft') is True and release.get('published_at') is None,
          '实验包必须来自指定的未发布草稿')
    return private


def remote(items):
    private = draft_target()
    rows = {}
    ids = set()
    for page in range(1, 12):
        assets = github(f'/releases/{RELEASE}/assets?per_page=100&page={page}')
        check(isinstance(assets, list) and len(assets) <= 100, '远端分页数据不完整')
        for row in assets:
            check(isinstance(row, dict) and isinstance(row.get('name'), str) and type(row.get('id')) is int
                  and row['name'] not in rows and row['id'] not in ids and len(ids) < 1000,
                  '远端附件编号、名称或分页重复')
            ids.add(row['id'])
            rows[row['name']] = row
        if len(assets) < 100:
            break
    bad = []
    for slug, info in items.items():
        row = rows.get(info['name'], {})
        if (row.get('id') != info['asset_id'] or row.get('size') != info['bytes'] or
                row.get('state') != 'uploaded' or row.get('digest') != 'sha256:' + info['sha256']):
            bad.append(slug)
    check(not bad, '部分收录附件与 GitHub 不一致', failed=bad)
    return dict(matched=len(items), remote_assets=len(rows), bytes=sum(i['bytes'] for i in items.values()),
                extra=sorted(set(rows) - {i['name'] for i in items.values()}), private=private, draft=True,
                verification='GitHub asset ID, size, state, SHA-256')


def check_cipher(file, info):
    check(not linked(file) and file.is_file() and file.stat().st_size == info['bytes']
          and digest(file) == info['sha256'], '密文不完整或摘要不符', name=info['name'])


def age_tool(specified):
    path = specified or HOME / 'tools/age/age.exe'
    if not path.is_file() and not specified:
        path = Path(shutil.which('age') or path)
    if not path.is_file():
        raise Problem('dependency', '解密需要 age 1.4 或更高版本，使用 --age 指定路径', 3)
    return str(path.resolve())


def _stream(ar, folder, info):
    """只读常规文件，逐项限长、核 SHA。folder 为 None 时不创建任何文件。"""
    members = {}
    size = 0
    manifest = None
    for member in ar:
        name = member.name
        check(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.sparse
              and manifest is None and member.size >= 0, '压缩包包含非普通文件或清单后的数据')
        with ar.extractfile(member) as src:
            if name == 'traceweave.json':
                check(member.size <= MAX_MANIFEST, '包内清单超长')
                raw = src.read(MAX_MANIFEST + 1)
                check(hashlib.sha256(raw).hexdigest() == info['manifest_sha256'], '包内清单摘要不符')
                manifest = parse_json(raw)
                continue
            size += member.size
            check(name.startswith(('source/', 'cache/', 'provenance/', 'derived/'))
                  and size <= info['unpacked'] and len(members) < info['files'], '包内成员越界')
            check(name not in members, '重复文件名', member=name)
            if folder is None:
                parts(name)
                path = None
            else:
                path = below(folder, name)
                check(not path.exists(), '重复文件名', member=name)
                path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            received = 0
            with (path.open('xb') if path is not None else nullcontext()) as dest:
                while block := src.read(1 << 20):
                    if dest is not None:
                        dest.write(block)
                    received += len(block)
                    h.update(block)
            check(received == member.size and (path is None or path.stat().st_size == member.size), '成员长度不符')
            members[name] = [member.size, h.hexdigest()]
    check(len(members) == info['files'] and size == info['unpacked'] and
          manifest == {'schema': 1, 'package': info['name'].removesuffix(SUFFIX), 'files': members},
          '逐件校验不符')
    return members


def decrypt(file, folder, info, exe, identity):
    try:
        import zstandard
    except ImportError as exc:
        raise Problem('dependency', '请安装 requirements-data.txt 中的 zstandard', 3) from exc
    if not identity.is_file():
        raise Problem('identity_missing', '缺少 age 身份文件，请传 --identity 路径', 3)
    cmd = [exe, '-d', '-i', str(identity.resolve()), str(file.resolve())]
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env={**os.environ, 'GOMAXPROCS': '2'}) as proc:
        try:
            with zstandard.ZstdDecompressor(max_window_size=2**27).stream_reader(
                    proc.stdout, closefd=False) as raw:
                with tarfile.open(mode='r|', fileobj=raw, bufsize=262144) as archive:
                    members = _stream(archive, folder, info)
                    # 流式 tar 会预读。先检查其内部缓冲，再读到底以验证压缩帧。
                    while trailing := archive.fileobj.read(1 << 16):
                        check(not any(trailing), '压缩包尾部含附加内容')
                while trailing := raw.read(1 << 16):
                    check(not any(trailing), '压缩包尾部含附加内容')
            check(proc.wait(timeout=60) == 0, 'age 完整性验证失败')
            return members
        except (zstandard.ZstdError, tarfile.TarError, EOFError, ValueError,
                subprocess.TimeoutExpired) as exc:
            raise Problem('decrypt_failed', '恢复失败，请核对密钥、age 版本和附件完整性') from exc
        finally:
            if proc.poll() is None:
                proc.kill()


def install(folder, dest, members):
    todo = []
    for name, (size, sha) in members.items():
        target = below(dest, name)
        if any((dest / parent).exists() and not (dest / parent).is_dir()
               for parent in target.relative_to(dest).parents):
            raise Problem('destination_conflict', '已有文件阻挡目录，拒绝覆盖', 6, {'member': name})
        if target.exists():
            if not target.is_file() or target.stat().st_size != size or digest(target) != sha:
                raise Problem('destination_conflict', '已有文件内容不同，拒绝覆盖', 6, {'member': name})
        else:
            todo.append((folder / name, target))
    for src, target in todo:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, target)  # 目标存在即失败。临时目录清理后仍保留同一份字节。
    return len(todo)


def room(dest, required):
    if linked(dest) or (dest.exists() and not dest.is_dir()):
        raise ValueError('dest 必须是普通目录')
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    if free < required:
        raise Problem('over_budget', '恢复目录空间不足', 5, dict(free_bytes=free, required_bytes=required))


@contextmanager
def payload(args, info, tmp):
    if args.op == 'fetch':
        draft_target()
        file = tmp / info['name']
        with file.open('xb') as output:
            github(f"/releases/assets/{info['asset_id']}", output)
    else:
        file = args.file
    check_cipher(file, info)
    yield file


def run(args):
    items = catalog()
    if args.op == 'audit':
        from .coverage import audit
        return audit(items, args.require_complete)
    if args.op == 'list':
        return listing(items, args)
    if args.op == 'remote':
        return remote(items)
    if args.op in ('plan', 'sync'):
        from . import sync
        return sync.run(args, items)
    if args.package not in items:
        raise Problem('not_found', '无此包，请用 data list 搜索', 3)
    return transfer(args, items[args.package])


def transfer(args, info, *, receipt=False):
    result = dict(package=args.package, sha256=info['sha256'], bytes=info['bytes'])
    if args.op == 'verify':
        check_cipher(args.file, info)
        if args.contents:
            members = decrypt(args.file, None, info, age_tool(args.age), args.identity)
            return dict(**result, verified='ciphertext+manifest+files', files=len(members),
                        unpacked=info['unpacked'], installed=False)
        return dict(**result, verified='ciphertext')
    only = args.op == 'fetch' and args.encrypted_only
    if not only:
        exe = age_tool(args.age)
        if not args.identity.is_file():
            raise Problem('identity_missing', '缺少 age 身份文件，请传 --identity 路径', 3)
    room(args.dest, (info['bytes'] if args.op == 'fetch' else 0) +
         (info['unpacked'] if not only else 0) + (16 << 20))
    with tempfile.TemporaryDirectory(dir=args.dest, prefix='.tw-') as tmp:
        tmp = Path(tmp)
        with payload(args, info, tmp) as file:
            if only:
                target = below(args.dest, file.name)
                if target.exists():
                    check_cipher(target, info)
                else:
                    os.link(file, target)
                return dict(**result, file=str(target), verified='ciphertext')
            stage = tmp / 'unpacked'
            stage.mkdir()
            members = decrypt(file, stage, info, exe, args.identity)
            if receipt:
                from .sync import receipt_file
                member, raw = receipt_file(info, members, args.package)
                path = below(stage, member)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                # 先装数据，最后发布收据。若中断，原命令可以重跑。
                combined = {**members, member: [len(raw), info['manifest_sha256']]}
                is_new = not below(args.dest, member).exists()
                added = install(stage, args.dest, combined) - int(is_new)
            else:
                added = install(stage, args.dest, members)
    return dict(**result, verified='ciphertext+manifest+files', files=len(members), added=added,
                reused=len(members) - added, unpacked=info['unpacked'], dest=str(args.dest.resolve()))
