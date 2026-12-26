"""把版本清单与独立的分包预期比较。无需联网、模型、密钥或原磁盘。"""
import hashlib
import re

from .common import ROOT, Problem, canonical

LAYOUT = ROOT / "data/layout.sha256"
LAYOUT_SHA = "e9e76f57244f13eac91f29d4b3c15c12ac9d89e75511a89c127b83a1f9694508"
FIELDS = ("name", "group", "models", "windows", "observations", "inputs", "files", "unpacked")


def layouts():
    raw = LAYOUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LAYOUT_SHA:
        raise Problem("integrity", "独立的分包预期摘要不符")
    layout = {}
    for line in raw.decode("ascii").splitlines():
        parsed = re.fullmatch(r"([0-9a-f]{64})  ([a-z0-9-]+)", line)
        if not parsed or parsed[2] in layout:
            raise Problem("integrity", "分包预期无效或重复")
        layout[parsed[2]] = parsed[1]
    return layout


def audit(items, require_complete):
    expected = layouts()
    missing = sorted(expected.keys() - items.keys())
    extra = sorted(items.keys() - expected.keys())
    bad = []
    for name in expected.keys() & items.keys():
        selected = {field: items[name].get(field) for field in FIELDS}
        actual = hashlib.sha256(canonical(selected).encode()).hexdigest()
        if actual != expected[name]:
            bad.append(name)
    if bad or extra:
        raise Problem("integrity", "清单出现计划外包或包内容布局不符", 4,
                      {"unexpected": extra, "changed": sorted(bad)})
    assets = items.values()
    result = dict(expected=len(expected), packages=len(items), missing=missing,
                  complete=not missing, layout_sha256=LAYOUT_SHA,
                  batch_inputs=sum(a["windows"] for a in assets),
                  inputs=len({x for a in assets for x in a["inputs"]}),
                  observations=sum(a["observations"] for a in assets),
                  legacy_arrays=sum(a["files"] for a in assets if a["group"].startswith("legacy/")),
                  metadata_packages=sum(a["group"] == "provenance" for a in assets),
                  member_occurrences=sum(a["files"] for a in assets),
                  bytes=sum(a["bytes"] for a in assets), unpacked=sum(a["unpacked"] for a in assets),
                  verification="local_manifest_layout")
    if require_complete and missing:
        raise Problem("incomplete", "当前版本清单缺包", 4, result)
    return result
