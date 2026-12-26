"""按输入或 DOI 双向定位经过验证的来源。默认只读两个解密目录文件。"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from . import data
from .common import HEX, Problem, below, canonical, linked, parse_json, sha_prefix
from .layout import BATCHES
from .render import SINGLE, located_text, read_body, rendering

SOURCE = "provenance/sources.json"
MAPPING = "provenance/window-sources.json"
FIELDS = ("doi", "title", "license", "license_url", "url", "source_path")


def register(sub):
    p = sub.add_parser("origin", help="按输入或 DOI 溯源，可选从本地 XML 重新渲染核验")
    p.add_argument("--root", required=True, type=Path, help="恢复 sources 和 window-sources 的目录")
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--sha", help="原文输入的唯一摘要前缀")
    select.add_argument("--doi", help="完整 DOI，例如 10.1371/journal.pone.0269256")
    select.add_argument("--all", action="store_true", help="汇总全部批次和来源")
    p.add_argument("--batch", choices=sorted(BATCHES), help="限定采集批次")
    p.add_argument("--xml-root", type=Path, help="可选，本地 XML 树根目录，核验所选全部位置")
    p.add_argument("--attribution", action="store_true", help="返回完整署名、版权及来源记录")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(handler=find)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def metadata(root, catalog, slug, rel):
    """单文件元数据包可直接重建内层收据，无需本地数据库或另存密文。"""
    if linked(root):
        raise Problem("unsafe_path", "拒绝链接目录")
    info = catalog.get(slug)
    if info is None:
        raise Problem("not_found", "当前清单缺少元数据包", 3, {"package": slug})
    file = below(root, rel)
    if not file.is_file():
        raise Problem("not_found", "请先用 data sync 恢复元数据包", 3, {"package": slug})
    data.check(info["group"] == "provenance" and info["files"] == 1
               and 0 < info["unpacked"] == file.stat().st_size <= 16 << 20,
               "元数据文件长度或分组不符", package=slug)
    with file.open("rb") as fp:
        raw = fp.read(info["unpacked"] + 1)
    check = sha(raw)
    receipt = {"schema": 1, "package": slug, "files": {rel: [len(raw), check]}}
    data.check(len(raw) == info["unpacked"] and sha(canonical(receipt).encode()) == info["manifest_sha256"],
               "元数据文件与包摘要不符", package=slug)
    try:
        return parse_json(raw), check
    except (ValueError, RecursionError) as exc:
        raise Problem("integrity", "元数据不是有效的 JSON", 4, {"package": slug}) from exc


def map_packages(items):
    result = {}
    for name, asset in items.items():
        batch = "mediation" if asset["group"] == "mediation/old" else asset["group"]
        for h in asset["inputs"]:
            data.check(batch in BATCHES and (batch, h) not in result, "采集批次或所属包有歧义")
            result[batch, h] = name
    return result


def validate(sources, mapping, source_hash, packages):
    data.check(sources["schema"] == "traceweave.sources.v1"
               and mapping["schema"] == "traceweave.window-sources.v1"
               and mapping["sources_sha256"] == source_hash, "来源清单与窗口索引版本不符")
    registry = {}
    for src in sources["sources"]:
        x = src["xml_sha256"]
        data.check(HEX.fullmatch(x) and x not in registry
                   and all(isinstance(src[k], str) and src[k].strip() for k in FIELDS)
                   and src["doi"] == src["doi"].strip()
                   and isinstance(src["authors"], list)
                   and type(src["xml_bytes"]) is int and src["xml_bytes"] > 0, "来源登记损坏")
        registry[x] = src
    absent = set(mapping["xml_without_body"])
    data.check(absent <= registry.keys(), "无正文的 XML 未登记")
    seen = set()
    for row in mapping["windows"]:
        b, h = row["batch"], row["input"]
        data.check(b in BATCHES and HEX.fullmatch(h) and (b, h) not in seen
                   and row["rendering"] == rendering(b) and isinstance(row["matches"], list),
                   "批次、渲染方式或输入摘要无效")
        seen.add((b, h))
        positions = set()
        for hit in row["matches"]:
            x = hit["xml_sha256"]
            lo, hi = hit["span"]
            valid = (type(hit.get("paragraph")) is int and hit["paragraph"] >= 0
                     if row["rendering"] == SINGLE else "paragraph" not in hit)
            pos = (x, hit.get("paragraph"), lo, hi)
            data.check(x in registry and x not in absent and valid and pos not in positions
                       and type(lo) is int and type(hi) is int and 0 <= lo < hi, "来源候选位置无效")
            positions.add(pos)
    data.check(packages.keys() <= seen, "已收录观测缺来源索引记录")
    return registry


def verify(rows, registry, root):
    """逐篇重读，每次只驻留一份 XML。核验不受输出页长影响。"""
    if linked(root):
        raise Problem("unsafe_path", "拒绝链接目录")
    by_version = defaultdict(list)
    for row in rows:
        for hit in row["matches"]:
            by_version[hit["xml_sha256"]].append((row, hit))
    checked = 0
    for x, targets in by_version.items():
        source = registry[x]
        file = below(root, source["source_path"])
        data.check(file.is_file() and file.stat().st_size == source["xml_bytes"], "缺失或长度异常的 XML",
                   doi=source["doi"], xml_sha256=x)
        body = read_body(file.read_bytes(), source)
        for row, hit in targets:
            raw = located_text(body, row["rendering"], hit)
            data.check(sha(raw.encode()) == row["input"], "渲染与输入摘要不同",
                       batch=row["batch"], sha=row["input"], xml_sha256=x)
            checked += 1
    return {"xml_versions": len(by_version), "positions": checked}


def find(args):
    if not 1 <= args.limit <= 500 or args.offset < 0:
        raise ValueError("limit 应在 1–500 之间，offset 不能为负")
    prefix = sha_prefix(args.sha) if args.sha is not None else None
    doi = args.doi.strip().casefold() if args.doi is not None else None
    if doi is not None and (not doi.startswith("10.") or "/" not in doi or doi.endswith("/")):
        raise ValueError("请提供完整 DOI")
    catalog = data.catalog()
    sources, src_hash = metadata(args.root, catalog, "sources", SOURCE)
    mapping, map_hash = metadata(args.root, catalog, "window-sources", MAPPING)
    try:
        packages = map_packages(catalog)
        registry = validate(sources, mapping, src_hash, packages)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise Problem("integrity", "来源索引结构异常") from exc
    versions = {x for x, s in registry.items() if doi is None or s["doi"].casefold() == doi}
    rows = []
    for row in mapping["windows"]:
        if args.batch is not None and row["batch"] != args.batch:
            continue
        if prefix and not row["input"].startswith(prefix):
            continue
        if doi and not any(hit["xml_sha256"] in versions for hit in row["matches"]):
            continue
        rows.append(row)
    inputs = {r["input"] for r in rows}
    if prefix and len(inputs) > 1:
        raise Problem("ambiguous", "原文摘要不唯一，请增加位数", 6)
    if (prefix and not inputs) or (doi and not versions):
        raise Problem("not_found", "无对应原文或 DOI", 3)
    matched = {p["xml_sha256"] for r in rows for p in r["matches"]}
    counts = Counter(len(r["matches"]) for r in rows)
    check = verify(rows, registry, args.xml_root) if args.xml_root is not None else None
    page = []
    include = set(versions) if doi else set()
    for row in rows[args.offset:args.offset + args.limit]:
        package = packages.get((row["batch"], row["input"]))
        page.append({**row, "package": package})
        include.update(p["xml_sha256"] for p in row["matches"])
    keys = (*FIELDS, "xml_bytes")
    papers = {x: registry[x] if args.attribution else {k: registry[x][k] for k in keys} for x in sorted(include)}
    return dict(total=len(rows), inputs=len(inputs), doi_count=len({registry[x]["doi"].casefold() for x in matched}),
                xml_versions=len(matched), unique=counts[1], unmatched=counts[0],
                multiple=len(rows) - counts[1] - counts[0], offset=args.offset, items=page, sources=papers,
                missing_packages=sum((r["batch"], r["input"]) not in packages for r in rows),
                registry_versions=len(registry), xml_without_body=len(mapping["xml_without_body"]),
                verification=check, sources_sha256=src_hash, mapping_sha256=map_hash)
