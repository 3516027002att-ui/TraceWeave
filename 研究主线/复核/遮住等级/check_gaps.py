"""事后核验。用相邻等级词之间的整个间隔找自然换位，复查同段交换和七处特殊引文。"""

import argparse
from collections import defaultdict, Counter
from pathlib import Path
import re, unicodedata, json, hashlib
from prepare import docs, extract, HERE, load, sha, TOKEN, pymupdf


def layout_keys(folder, old):
    code_by_addr = defaultdict(dict)
    for k, z in old["sources"].items():
        code_by_addr[k[0]][tuple(z[:3])] = k
    for k, z in old["res"]["a"]["LR"]["rows"].items():
        addr = (z["section"], z["at"], z["at"] + len(z["term"]))
        code_by_addr["t"][addr] = k
    tables = {}
    records = {}
    for code, data in docs(folder):
        table = defaultdict(list)
        prev = None
        for unit, i, j, grade, left, right in extract(data):
            name = code_by_addr[code][unit, i, j]
            s = data[unit]
            records[name] = (unit, i, j, grade, s, left, right)
            if prev and prev[0] == unit:
                _, a, b, pre = prev
                chunk = s[b:i]
                key = tuple(TOKEN.findall(chunk.lower()))
                if len(key) >= 8:
                    # 前一处括号后有句界，最后一项带括号和句号，间隔内部不能另有句界。
                    first = re.match(r"^\)\.\s+", chunk)
                    last = re.match(r"^\)\.(?:\s|$)", s[j:])
                    closed = bool(
                        first
                        and last
                        and chunk.endswith(" (")
                        and not re.search(
                            r"(?<!\d)[.?!]|[.?!](?!\d)", chunk[first.end() :]
                        )
                    )
                    table[key].append(
                        dict(
                            unit=unit,
                            start=b,
                            end=i,
                            prev=pre,
                            next=name,
                            n=len(key),
                            closed=closed,
                            head=chunk[:3],
                            tail=chunk[-2:],
                        )
                    )
            prev = (unit, i, j, name)
        tables[code] = table
    return tables, records


def exact(tables, records, src):
    pairs = []
    for sig, targets in tables["t"].items():
        for a in targets:
            for b in tables[src].get(sig, []):
                x, y = [[records[w[c]][3] for c in ("prev", "next")] for w in (a, b)]
                kind = ("1" if x[0] == y[0] else "0") + ("1" if x[1] == y[1] else "0")
                same = sorted(set(x) & set(y))
                pairs.append(
                    dict(
                        t=a,
                        s=b,
                        directions=kind,
                        common=same,
                        unique_both=len(same) == 1 and len(set(x)) == len(set(y)) == 2,
                        closed=a["closed"] and b["closed"],
                        tokenhash=hashlib.sha256(" ".join(sig).encode()).hexdigest(),
                    )
                )
    stats = {}
    for which in ("all", "closed"):
        rows = [r for r in pairs if which == "all" or r["closed"]]
        stats[which] = dict(
            n=len(rows),
            target=len({r["t"]["prev"] for r in rows}),
            paragraphs=len({r["t"]["unit"] for r in rows}),
            same=Counter(r["directions"] for r in rows),
            common=Counter(str(len(r["common"])) for r in rows),
            both_unique=sum(r["unique_both"] for r in rows),
        )
    print(src, stats)
    return dict(
        pairs=pairs,
        stats=stats,
        targets=sum(map(len, tables["t"].values())),
        external=sum(map(len, tables[src].values())),
    )


def check_cases(folder, records):
    third = folder / "WGIII.pdf"
    assert (
        sha(third) == "fdec68c55cbf64ddf2d65c468f9125c1111413fcc35aa01c94810e4548e6c778"
    )
    with pymupdf.open(third) as book:
        s = " ".join(
            unicodedata.normalize("NFKC", book[14].get_text())
            .replace(chr(7), " ")
            .split()
        )
        pos = [
            s.index(m)
            for m in (
                "Innovation has lagged in developing countries due to weaker enabling conditions.",
                "(high confidence) (Figure SPM.3)",
                "B.4.2 Policy packages",
                "Adoption of low-emission technologies lags in most developing countries",
                "(medium confidence) {9.9, 13.6",
            )
        ]
        assert pos == sorted(pos)
    assert records["t157"][3] == "medium confidence"
    assert records["a600"][3] == records["b223"][3] == "high confidence"
    assert (
        records["a600"][6] == records["b223"][6] == records["t157"][6]
        and len(records["t157"][6]) == 12
    )
    assert "0.63–1.01 m by 2100 (medium confidence)" in records["t157"][4]
    assert (
        "ice mass loss increase with higher global surface temperatures (high confidence)"
        in records["a600"][4]
    )
    assert (
        "will remain elevated for thousands of years (high confidence)"
        in records["b223"][4]
    )
    highs = {}
    for pool, question in [
        ("a", "0.63 to 1.01 m under SSP5-8.5"),
        ("b", "0.63–1.01 m under the very high GHG emissions scenario (SSP5-8.5)"),
    ]:
        ids = []
        for k, (unit, i, j, term, s, *_) in records.items():
            if k[0] != pool or question not in s:
                continue
            a = s.index(question)
            if i < a or term != "medium confidence":
                continue
            if not ("by 2100" in s[max(a - 330, 0) : a] and "by 2150" in s[a:i]):
                continue
            ids.append((i - a, k))
        dist, name = min(ids)
        highs[pool] = dict(address=name, chars=dist)
    a, b = records["t231"], records["a677"]
    assert a[3] == "high confidence" and b[3] == "medium confidence"
    assert a[5] == b[5] and len(a[5]) == 12
    assert a[4][a[1] - 3 : a[1]] == ". (" and b[4][b[1] - 2 : b[1]] == " ("
    u, v = a[4][: a[1] - 3], b[4][: b[1] - 2]
    whole = "adoption of low-emission technologies lags in most developing countries"
    assert u.lower().endswith(v.lower()[v.lower().index(whole) :])
    assert u.lower().endswith("innovation and " + v.lower()[v.lower().index(whole) :])
    suffix = v[v.lower().index(whole) :]
    return dict(
        footnote=pos,
        sea=highs,
        shared_words=len(TOKEN.findall(suffix)),
        shared_chars=len(suffix),
    )


def moves(r, rec):
    out = {}
    for f, u in r["res"].items():
        a, b = [u[x] for x in ["L", "LR"]]
        changes = defaultdict(list)
        for x, y in zip(a["pairs"], b["pairs"], strict=True):
            assert (x["first"], x["second"]) == (y["first"], y["second"])
            if x["good"] != y["good"]:
                changes["lost" if x["good"] else "gained"].append(
                    [x["first"], x["second"]]
                )
        terms = defaultdict(list)
        types = Counter()
        for n, z in b["rows"].items():
            l = a["rows"][n]
            if (l["pred"] == z["term"]) != (z["pred"] == z["term"]):
                terms["lost" if z["pred"] != z["term"] else "gained"].append(n)
            if not z["pred"]:
                continue
            ways = set()
            p, q = rec[n][5:]
            for t in z["sources"]:
                x, y = rec[t][5:]
                ways.add(
                    (bool(p and x and p[-1] == x[-1]), bool(q and y and q[0] == y[0]))
                )
            if len(ways) > 1:
                side = "various"
            else:
                side = {
                    (True, True): "both",
                    (True, False): "left",
                    (False, True): "right",
                }[ways.pop()]
            types[side + ("_correct" if z["pred"] == z["term"] else "_wrong")] += 1
        out[f] = dict(pairs=changes, terms=terms, sides=types)
    both = {
        k
        for k, row in r["res"]["a"]["LR"]["rows"].items()
        if row["pred"] and row["pred"] == r["res"]["b"]["LR"]["rows"][k]["pred"]
    }
    out["agree"] = sorted(both)
    out["agree_wrong"] = sorted(
        k for k in both if r["res"]["a"]["LR"]["rows"][k]["pred"] != rec[k][3]
    )
    return out


def main(folder):
    d = load(HERE / "核对.json")
    tabs, rec = layout_keys(folder, d)
    assert len(rec) == 1360
    return dict(
        reuse={k: exact(tabs, rec, k) for k in ("a", "b")},
        focus=check_cases(folder, rec),
        moves=moves(d, rec),
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = main(args.folder)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    if args.check:
        assert report == load(args.check)
