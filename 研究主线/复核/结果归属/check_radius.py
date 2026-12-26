"""只核旧提议。逐步放宽查找产物的范围，接收处始终为目标用途的动词。"""

from collections import Counter
from check_pairs import ROOT, cases, read, every_output, matches


def inspect(entry, edge, text, field):
    a, b = edge["source"]
    left = b - len("weights")
    assert text[left:b] == "weights"
    uses = [edge["receiver"][0], edge["receiver"][0] + len(edge["use"])]

    def contains(span):
        return span[0] <= left and b <= span[1]

    source_ids = set()
    use_ids = set()
    starts = [0]
    for para in text.split("\n"):
        starts.append(starts[-1] + len(para) + 1)
    for r in entry["actions"]:
        i = r["id"]
        if r["predicate"]["c"] == uses:
            use_ids.add(i)
        if field in ["output", "nominal", "address"]:
            roles = {
                "output": ["output"],
                "nominal": ["output", "subject", "object"],
                "address": list(r["role"]),
            }[field]
            ok = any(
                contains(c["c"])
                for k in roles
                for c in r["role"][k]
                if isinstance(c, dict) and "c" in c
            )
        elif field == "clause":
            ok = contains(r["clause"]["c"])
        elif field == "sentence":
            w = entry["parts"][r["s"]]
            assert w["p"] == r["p"]
            z = starts[w["p"]]
            ok = contains([z + w["words"][0][0], z + w["words"][-1][1]])
        elif field == "paragraph":
            ok = contains([starts[r["p"]], starts[r["p"] + 1] - 1])
        else:
            raise ValueError(field)
        if ok:
            source_ids.add(i)
    hit, oriented = set(), set()
    for j, r in enumerate(entry["groups"]):
        if r["source"] in source_ids and r["use"] in use_ids:
            oriented.add(j)
        if (r["early"] in source_ids and r["late"] in use_ids) or (
            r["late"] in source_ids and r["early"] in use_ids
        ):
            hit.add(j)
    assert oriented <= hit
    return hit, oriented


def check():
    fields = ["output", "nominal", "address", "clause", "sentence", "paragraph"]
    total = {k: Counter() for k in fields}
    for h, text, form, edges in cases():
        entry = read(ROOT / "旧法/out" / (h + ".json.gz"))["entry"]
        possible = set().union(*every_output(entry))
        ref = [matches(entry, edges, direct) for direct in (False, True)]
        for k in fields:
            pairs = [inspect(entry, edge, text, k) for edge in edges]
            for t, name in enumerate(("address", "directed")):
                x, y = [v[t] for v in pairs]
                if k == "address":
                    assert [x, y] == ref[t]
                total[k][name] += int(bool(x)) + int(bool(y))
                total[k]["both_" + name] += int(bool(x and y and len(x | y) > 1))
                total[k]["possible_" + name] += int(bool(x & possible)) + int(
                    bool(y & possible)
                )
    for k in fields:
        print(k, dict(total[k]))
    assert [total[k]["address"] for k in fields] == [32, 40, 40, 52, 52, 56]
    assert [total[k]["directed"] for k in fields] == [4, 4, 4, 6, 18, 18]
    assert not any(total[k]["possible_address"] for k in fields)


if __name__ == "__main__":
    assert __debug__
    check()
