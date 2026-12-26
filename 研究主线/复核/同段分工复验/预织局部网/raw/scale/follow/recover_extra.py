"""Finish the interrupted index. No network, source or criteria changes."""
from extend_sources import *
assert __debug__
plan=Z/'sample.md'
assert f.digest(X/'extension.md')==f.read(Z/'fetch_spec.json')['files']['extension.md']
if not plan.exists():
    with plan.open('xb')as fp:fp.write((X/'extension.md').read_bytes())
assert f.digest(plan)==f.digest(X/'extension.md')
original=s.put
def exact(path,item):
    if path==Z/'sources.json':
        assert path.exists() and s.read(path)==item
    else:
        assert path==Z/'source_lock.json'
        original(path,item)
s.put=exact
s.scan(not (Z/'source_lock.json').exists())
s.put=original
s.scan(False)
