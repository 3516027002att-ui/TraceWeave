"""TraceWeave 研究快照核验。默认仅用 Python 标准库，--tests 增加 NumPy 合成评分测试。"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
from urllib.parse import quote

import 读

ROOT = Path(__file__).resolve().parent
DOC = ROOT / '研究主线'
FOLLOW = DOC / '复核/同段分工复验/预织局部网/raw/scale/follow'
INDEX = ROOT / '证据/索引.md'
MANIFEST = ROOT / '证据/收录文件.sha256'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def link(path):
    return quote('../' + path.relative_to(ROOT).as_posix(), safe='/-._')


def index_text():
    rows = list(读.index())
    sources = {r[3] for r in rows}
    lines = [
        '# 研究证据索引',
        '',
        f'{len(rows)} 条索引，共涉及 {len(sources)} 份研究文档。点击行号查看证据段。编号按研究记录顺序排列，旧条目可能已被后续复核修正。',
        '',
        '[返回首页](../README.md) · [最近一次开发复核](开发复核摘要.json) · [原始索引](../研究主线/速查.tsv)',
        '',
        'GitHub 如未定位到行，请在源码视图查看标注的行号，或在本地运行 `python -B -X utf8 读.py 273 原`。'
    ]
    for i, (key, tag, span, path, desc, digest) in enumerate(rows):
        require(key == str(i+1).zfill(2), '编号不连续 ' + key)
        读.source(path, span, digest)
        if i % 25 == 0:
            lines.extend(['', f'## {key} – {rows[min(i + 24, len(rows)-1)][0]}',
                          '', '|编号|主题|发现与限制|文档与行号|', '|---|---|---|---|'])
        target = link(path)
        links = []
        for s in span.split(','):
            lo, hi = s.split('-')
            suffix = f'#L{lo}' + (f'-L{hi}' if lo != hi else '')
            links.append(f'[{s}]({target}?plain=1{suffix})')
        title = html.escape(path.stem).replace('|', '&#124;')
        desc = html.escape(desc).replace('|', '&#124;')
        lines.append(f'|{key}|{tag}|{desc}|[{title}]({target}) {" · ".join(links)}|')
    return '\n'.join(lines) + '\n'


def verify_files():
    seen = set()
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        path = ROOT / rel
        require(re.fullmatch('[0-9a-f]{64}', digest) and path.resolve() == path
                and path.is_relative_to(ROOT) and path not in seen, '清单无效 ' + rel)
        seen.add(path)
        with path.open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, '文件摘要不符 ' + rel)
    require({DOC/'速查.tsv', ROOT/'读.py', DOC/'归档校验.sha256'} <= seen, '研究快照清单缺项')
    for line in (DOC/'归档校验.sha256').read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        if rel == '协作约定至20261223T1729.md':
            continue  # 旧协作指令仅保存在本机
        path = ROOT / rel
        require(path in seen and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                '历史归档不符 ' + rel)
    print(f'研究快照已核对 {len(seen)} 个文件的 SHA-256。')


def verify_evidence():
    require(index_text() == INDEX.read_text(encoding='utf-8'), '证据目录与行号不符')
    print(f'已逐段核对 {len(list(读.index()))} 条研究索引。')
    for path in (ROOT/'README.md', INDEX):
        for url in re.findall(r'\]\(([^)\n]+)\)', path.read_text(encoding='utf-8')):
            if '://' in url:
                continue
            from urllib.parse import unquote
            rel = unquote(url.split('#')[0].split('?')[0])
            dest = (path.parent / rel).resolve()
            require(dest.is_relative_to(ROOT) and dest.exists(), '导航链接缺失 ' + url)
    stats = json.loads((ROOT/'证据/开发复核摘要.json').read_bytes())
    base = ROOT / stats['base']
    require(base == FOLLOW / 'revisit', '统计目录不符')
    path = base / 'mediation/old/scored.json'
    require(stats['source_sha256']['mediation/old/scored.json'] ==
            hashlib.sha256(path.read_bytes()).hexdigest(), '旧评分摘要不符')
    x = json.loads(path.read_bytes())
    audit = stats['277_column_audit']['primary']
    require(sum(audit['roles'].values()) == audit['positions'], '列角色数量异常')
    for model, z in x['primary'].items():
        require((z['items'], z['groups'], z['papers']) ==
                (audit['positions'], audit['paragraphs'], audit['papers']), model + ' 分母不符')
        require(stats['source_sha256'][f'mediation/old/{model}_scores.json'] == x['files'][model],
                model + ' 分项摘要不符')
    print('导航链接与旧池统计分母一致。原始语料、模型状态和私有评分图未参与本次核验。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests', action='store_true', help='增加合成评分测试，需要 NumPy')
    args = parser.parse_args()
    verify_files()
    verify_evidence()
    for rel in ('revisit/grid_check.py', 'revisit/mediation/column_audit.py'):
        subprocess.run([sys.executable, '-B', '-X', 'utf8', rel, 'selftest'], cwd=FOLLOW, check=True)
    if args.tests:
        for wd, tests in [(FOLLOW, ['score_a_test', 'common_a_test', 'score_b_test']),
                          (FOLLOW/'external', ['score_ext_test'])]:
            subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', *tests],
                           cwd=wd, check=True)


if __name__ == '__main__':
    main()
