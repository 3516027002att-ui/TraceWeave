"""Independent interval calculation. No enumeration of possible matchings or decision trees."""

from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
from math import factorial

from check_class import HERE, read, verify
from verify_passes import cli


def sign(z):
    return int(z > 0) - int(z < 0)


def intervals(e, v):
    n = len(v)
    assert len(e) == n and n
    # A row can use any remaining value. A comparison is constant exactly when
    # it agrees on the extreme values still possible.
    table = [[sign(a - b) for a in v] for b in e]
    signatures = Counter(tuple(row) for row in zip(*table))
    uncertain = [i for i, row in enumerate(table) if len(set(row)) > 1]
    by_dest = min(n - 1, len(uncertain))
    by_src = n - max(signatures.values())
    assignments = []
    for l, h in combinations_with_replacement(sorted(set(v)), 2):
        inside = {i for i, a in enumerate(v) if l <= a <= h}
        cut = {i for i, a in enumerate(e) if sign(l - a) != sign(h - a)}
        need = set(range(n)) - inside
        mask = sum(1 << i for i in need | cut)
        assignments.append((len(need) + len(cut), mask, [l, h]))
    chosen = min(a[0] for a in assignments)
    cert = min(a[1].bit_count() for a in assignments)
    masks = sorted({s for _, s, _ in assignments if s.bit_count() == cert})
    pool = {s for _, s, _ in assignments}
    irreducible = sorted(s for s in pool if not any(t != s and t & s == t for t in pool))
    actual = [table[i][i] for i in range(n)]
    swaps = []
    robust = []
    for i, j in combinations(range(n), 2):
        if any(table[a][b] != actual[a] for a, b in [(i, j), (j, i)]):
            swaps.append([i, j])
        if any(
            (v[a] - e[a] > 1 and v[b] - e[a] < -1)
            or (v[a] - e[a] < -1 and v[b] - e[a] > 1)
            for a, b in [(i, j), (j, i)]
        ):
            robust.append([i, j])
    assert all(x in swaps for x in robust)
    assert cert <= chosen <= min(by_src, by_dest)
    return dict(
        truth=actual,
        changes=swaps,
        uncertain=uncertain,
        masks=masks,
        costs=[by_dest, by_src, chosen, chosen],
    ), dict(
        cert=cert,
        inclusion_minimal=irreducible,
        optimum=[r for price, _, r in assignments if price == chosen],
        stable_reverse=robust,
        exact=n-max(Counter(v).values()),
        exact_source=n-1,
        ways=factorial(n),
    )


def main():
    for f in ("回查封存.json", "回查前.json", "表内对照封存.json"):
        verify(HERE / f)
    pairs = read(HERE / "表内对照/result.json")["pairs"]
    known = read(HERE / "分类检验/hold.json")
    groups = defaultdict(list)
    excluded = Counter()
    for m, out, inc, a, b, order, e, v, _ in pairs:
        if not order:
            excluded["order"] += 1
        elif type(e) != int or type(v) != int:
            excluded["non_integer"] += 1
        elif abs(v) <= 50 or abs(v) % 100 == 50:
            excluded["precision"] += 1
        else:
            k = (v + 50) // 100
            assert k != 0 and abs(100 * k - v) < 50
            groups[m,a,b,k].append((out, inc, e, v))
    given = read(HERE / "回查/audit.json")
    assert len(given) == len(groups)
    summary = Counter()
    output = []
    for key, batch in zip(sorted(groups), given, strict=True):
        m, a, b, k = key
        data = sorted(groups[key])
        out, inc, e, v = zip(*data)
        report, more = intervals(e, v)
        report.update(key=list(key), rows=[[o,i] for o,i in zip(out,inc)])
        # The received program returned all inclusion-minimal certificates.
        # Check the full set independently before extracting the requested shortest ones.
        assert batch == dict(report, masks=more["inclusion_minimal"]), (report, batch)
        minimal_size = min(m.bit_count() for m in batch["masks"])
        shortest = [m for m in batch["masks"] if m.bit_count() == minimal_size]
        assert report == dict(batch, masks=shortest), (report, batch)
        source = known[m + ".xlsx"]["sheets"]
        names = []
        for o, i, x, y in data:
            def at(sheet, row):
                [record] = [a for a in source[str(sheet)]["rows"] if a[0] == row]
                return record[3]
            assert (at(7,o)[3], at(8,i)[3]) == (x,y)
            assert at(7,a)[0] == at(8,b)[0]
            names.append([at(7,o)[0],at(8,i)[0]])
        count = len(data)
        dest, src, mixed, _ = report["costs"]
        stats = {
            "groups": 1, "items": count,
            "multi_groups": int(count > 1), "multi_items": count if count>1 else 0,
            "affects": int(mixed > 0), "uncertain": len(report["uncertain"]),
            "cert": more["cert"], "dest":dest, "src":src, "mixed":mixed,
            "exact":more["exact"], "provenance":count-1,
            "trials":count*(count-1)//2, "changed":len(report["changes"]),
            "robust":len(more["stable_reverse"]),
            "multiple_cert": int(len(report["masks"])>1),
            "extra_irreducible": len(batch["masks"]) - len(shortest),
            "wrong_mask_groups": int(batch["masks"] != shortest),
            "cert_less": int(more["cert"] < mixed),
            "mixed_less": int(mixed < min(dest,src)),
            "dest_less": int(dest < src), "src_less": int(src < dest),
            "permutations_within": more["ways"],
        }
        summary.update(stats)
        output.append(dict(key=list(key), names=names, e=list(e), v=list(v), **more, report=report))
    assert summary["items"] + sum(excluded.values()) == len(pairs)
    print(dict(summary), "excluded",dict(excluded))
    for tag, fn in [
        ("gap",lambda r:r["cert"] < r["report"]["costs"][2]),
        ("both",lambda r:r["report"]["costs"][2] < min(r["report"]["costs"][:2])),
        ("dest",lambda r:r["report"]["costs"][0] < r["report"]["costs"][1]),
        ("src",lambda r:r["report"]["costs"][0] > r["report"]["costs"][1]),
        ("gem",lambda r:r["key"][0]=="2024-08" and any("Gem diamonds" in z for z in r["names"])),
    ]:
        print(tag,next((r for r in output if fn(r)), None))
    return dict(summary=dict(summary),excluded=dict(excluded),items=output)


if __name__ == "__main__":
    cli(main)
