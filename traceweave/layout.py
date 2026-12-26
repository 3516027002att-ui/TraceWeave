"""已完成的采集批。只按清单访问指定目录，采集端和盲提议端不得访问。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .common import ROOT, Problem, below, parse_json
from .replay import MED, RUNS

SCALE = MED.split('/follow/')[0]
DATE = '20261224'
PILOT = {
    'w01': (34, 52, '3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'),
    'w19': (27, 37, '157052ed05d37ae36c275e19a9a1948ce56ee3b15cfcbfee7f4c198851aabeae'),
}


@dataclass(frozen=True)
class Batch:
    volume: str
    runs: str
    text: str


def _source(name, text):
    return Batch('source', f'{SCALE}/runs_{name}', f'{SCALE}/{text}')


def _cache(path, text):
    return Batch('cache', f'{DATE}/{path}', f'{SCALE}/{text}')


BATCHES = {
    'mediation': Batch('cache', RUNS, MED + '/old/text'),
    'base': _source('base', 'text'),
    'extra': _source('extra', 'extra/text'),
    'correct': _source('correct', 'correct/text'),
    'correct-long': _source('correct_long', 'correct_long/text'),
    'new': _source('new', 'new/text'),
    'roles': _source('roles', 'roles/text'),
    'pilot': _source('pilot', 'pilot/text'),
    'hold': _cache('hold/runs_hold', 'hold/numeric/text'),
    'promote': _cache('promote/runs_hold', 'decisions/numeric/text'),
    'decisions-dev': _cache('decisions/runs_dev', 'decisions/dev/text'),
    'decisions-test': _cache('decisions/runs_test', 'decisions/test/text'),
    'tables': _cache('follow/tables/runs_hold', 'follow/numeric/text'),
    'extra-tables': _cache('follow/extra/tables/runs_hold', 'follow/extra/numeric/text'),
    'sentences': _cache('follow/sentences/runs_joint', 'follow/joint/text'),
    'extra-sentences': _cache('follow/extra/sentences/runs_joint', 'follow/extra/joint/text'),
    'repeat': _cache('follow/revisit', 'follow/revisit/chain'),
    'long-dev': _cache('long/dev/main', 'long/dev/text'),
    'long-test': _cache('long/test/main', 'long/test/text'),
    'long-other': _cache('long/dev/other', 'long/dev/text'),
    'long-trial': _cache('long/short/trial', 'pilot/text'),
}


JOBS_SHA256 = '8629ef80d7aad28c9702b9f9081b5245642dbb8448e67e66e6e19058c2cfd825'


def anchor_map():
    raw = below(ROOT, 'data/anchors.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != JOBS_SHA256:
        raise Problem('anchor_mismatch', '已封存的 21 批任务清单发生变化')
    return parse_json(raw)['jobs']


def pilot_windows(source: Path):
    """复现 raw/ref.py 的两个正文截窗，原始树无独立 txt。先验来源摘要。"""
    from xml.etree import ElementTree as ET
    for code, (lo, hi, expected) in PILOT.items():
        xml = below(source, '研究主线/复核/同段分工复验/后三类补取/' + code + '.xml')
        raw = xml.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise Problem('source_mismatch', f'{code} 来源摘要不符')
        body = ET.fromstring(raw).find('body')
        paragraphs = [''.join(p.itertext()) for p in body.iter('p')][lo:hi]
        data = '\n'.join(paragraphs).encode()
        yield hashlib.sha256(data).hexdigest(), xml, data
