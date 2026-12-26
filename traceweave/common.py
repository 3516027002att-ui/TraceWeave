"""CLI 契约与跨模块共用校验。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'OpenO1'
CACHE = Path('D:/OpenO1-research')
MODELS = ('qwen', 'dec', 'bloom', 'smol')
HEX = re.compile(r'[0-9a-f]{64}')


class Problem(Exception):
    """可预期失败。2 参数、3 缺失、4 完整性、5 资源、6 冲突、7 外部服务。"""

    def __init__(self, code: str, message: str, exit_code: int = 4, detail=None):
        super().__init__(message)
        self.code, self.exit_code, self.detail = code, exit_code, detail


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def digest(path: Path) -> str:
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _unique(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f'JSON 重复键 {key}')
        obj[key] = val
    return obj


def _bad(value):
    raise ValueError(f'JSON 中含非有限数字 {value}')


def parse_json(data):
    return json.loads(data, object_pairs_hook=_unique, parse_constant=_bad)


def read_json(path: Path, max_size=16 << 20):
    with path.open('rb') as f:
        contents = f.read(max_size + 1)
    if len(contents) > max_size:
        raise ValueError(f'JSON 超长 {path.name}')
    return parse_json(contents)


def linked(p: Path) -> bool:
    return p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction())


def parts(rel: str):
    """只验证文件名，不访问磁盘。"""
    if not rel or '\\' in rel or ':' in rel or '\x00' in rel:
        raise ValueError('无效路径')
    names = rel.split('/')
    for name in names:
        if name in ('', '.', '..') or name.endswith((' ', '.')) or (
            os.name == 'nt' and Path(name).is_reserved()
        ):
            raise ValueError('无效路径分量')
    return names


def below(root: Path, rel: str) -> Path:
    """跨平台的相对文件名，拒绝 Windows 盘符、ADS、跳转及路径穿越。"""
    p = root
    for name in parts(rel):
        p = p / name
        if linked(p):
            raise Problem('unsafe_path', f'拒绝链接路径 {rel}')
    return p


def sha_prefix(value: str) -> str:
    if not re.fullmatch('[0-9a-fA-F]{8,64}', value):
        raise ValueError('请输入 8 至 64 位 SHA-256 十六进制前缀')
    return value.lower()
