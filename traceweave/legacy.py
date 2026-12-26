"""只读旧数组目录。按 v0.1 格式再分包，逐包重建内层收据，不依赖文件名猜测。"""
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from . import data
from .common import HEX, Problem, below, digest, linked, sha_prefix
from .origin import metadata
from .sync import receipt_file

TYPES = ("calibration", "observation", "prediction", "reading", "result")
LIMIT = 950 * 1024**2


def register(sub):
    p = sub.add_parser("legacy", help="在加密目录恢复后按路径、类别或文件摘要定位历史数组")
    p.add_argument("--root", required=True, type=Path, help="已恢复 legacy-index 的目录")
    p.add_argument("--kind", choices=TYPES)
    p.add_argument("--volume", choices=("source", "cache"))
    p.add_argument("--path", help="匹配原相对路径中的连续字符，区分大小写")
    p.add_argument("--sha", help="历史文件本身 SHA-256 的前缀，最少 8 位")
    p.add_argument("--check-dir", type=Path, help="核对所有命中项在恢复目录下的文件大小和摘要")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(handler=find)


def group_rows(rows):
    seen = set()
    groups = defaultdict(list)
    for r in rows:
        path = r["path"]
        name = r["volume"] + "/" + path
        data.check(r["kind"] in TYPES and r["volume"] in ("source", "cache") and name not in seen
                   and type(r["bytes"]) is int and 0 < r["bytes"] <= LIMIT and HEX.fullmatch(r["sha256"])
                   and PurePosixPath(path).suffix in (".npz", ".npy", ".bin")
                   and not any(x in path for x in ("\\", ":", "\x00"))
                   and not {"", ".", ".."}.intersection(path.split("/")), "历史清单内含异常文件")
        seen.add(name)
        groups[r["kind"]].append((name, r))
    return groups


def packages(rows, catalog):
    groups = group_rows(rows)
    actual = {}
    for kind, members in groups.items():
        chunk, size, i = {}, 0, 1
        for name, r in members:
            if size + r["bytes"] > LIMIT:
                actual[f"legacy-{kind}-{i:03}"] = (kind, chunk)
                chunk, size, i = {}, 0, i + 1
            chunk[name] = [r["bytes"], r["sha256"]]
            size += r["bytes"]
        actual[f"legacy-{kind}-{i:03}"] = (kind, chunk)
    mapped = {}
    for slug, asset in catalog.items():
        if not asset["group"].startswith("legacy/"):
            continue
        data.check(slug in actual, "历史包在目录中不存在", package=slug)
        kind, chunk = actual[slug]
        data.check(asset["group"] == "legacy/" + kind and asset["files"] == len(chunk)
                   and asset["unpacked"] == sum(pair[0] for pair in chunk.values()),
                   "历史包与目录条目不符", package=slug)
        receipt_file(asset, chunk, slug)
        mapped.update(dict.fromkeys(chunk, slug))
    return mapped


def find(args):
    if not 1 <= args.limit <= 500 or args.offset < 0 or (args.path is not None and not args.path.strip()):
        raise ValueError("limit 须为 1–500，offset 非负，路径不可为空")
    prefix = sha_prefix(args.sha) if args.sha is not None else None
    if args.check_dir is not None and linked(args.check_dir):
        raise Problem("unsafe_path", "拒绝链接目录")
    catalog = data.catalog()
    inventory, pin = metadata(args.root, catalog, "legacy-index", "provenance/extra_inventory.json")
    try:
        data.check(type(inventory["schema"]) is int and inventory["schema"] == 1
                   and isinstance(inventory["files"], list), "历史数组目录版本异常")
        rows = inventory["files"]
        by_path = packages(rows, catalog)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise Problem("integrity", "历史数组目录结构异常") from exc
    hits = []
    for row in rows:
        if (args.kind and row["kind"] != args.kind) or (args.volume and row["volume"] != args.volume):
            continue
        if args.path and args.path.replace("\\", "/") not in row["path"]:
            continue
        if prefix and not row["sha256"].startswith(prefix):
            continue
        name = row["volume"] + "/" + row["path"]
        if args.check_dir is not None:
            p = below(args.check_dir, name)
            if not p.is_file():
                raise Problem("not_found", "缺少待查历史文件", 3, {"member": name})
            data.check(p.stat().st_size == row["bytes"] and digest(p) == row["sha256"],
                       "历史文件与目录摘要不符", member=name)
        hits.append({**row, "package": by_path.get(name)})
    selected = sorted({r["package"] for r in hits} - {None})
    return dict(total=len(hits), offset=args.offset, distinct_files=len({r["sha256"] for r in hits}),
                bytes=sum(r["bytes"] for r in hits), by_kind=dict(Counter(r["kind"] for r in hits)),
                packages=selected, package_bytes=sum(catalog[s]["bytes"] for s in selected),
                missing_packages=sum(r["package"] is None for r in hits), inventory_sha256=pin,
                checked=len(hits) if args.check_dir is not None else None,
                items=hits[args.offset:args.offset + args.limit])
