"""Check saved counters and reproduce a joint-flip example, without retiming."""
import json
import re
from statistics import median

from ambcert_check import HERE, digest, rows, Pending, TABLES, split, worlds, Trace, offline
from ambcert_logic import positions


def read(name):
    return json.loads((HERE / f"ambcert_{name}.json").read_bytes())


def joint_flip():
    item = next(r for r in rows("test") if r[0] == "AttNonegNatLang-OWA-55")
    key, text, targets, _ = item
    p = Pending(split(text), TABLES)
    actual = p.resolve()
    assert list(p.hidden) == [0, 1, 3, 5]
    assert [actual[i] for i in p.hidden] == [True, False, True, False]
    orig, base, mask, family = offline(Trace(p, actual), targets)
    assert list(positions(base)) == [3, 5] and family == (3,)
    assert mask.bit_count() == 3
    w = list(worlds(p, actual, targets))
    assert orig == w[0][1] == w[1][1] == w[2][1]
    changed = {q: (x, y) for q, x, y in zip(targets, orig, w[3][1]) if x != y}
    assert changed == {("eric", a): (None, (1, ((1, 3),))) for a in ("red", "kind")}
    assert all(y != orig for _, y in w[4:])
    print(key, "joint flip", changed)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    d, extra = read("results"), read("prune")
    for files in (d["sha256"], extra["files"]):
        for name, value in files.items():
            assert digest(HERE / name) == value, name
    for name in ("resources", "prune_resources"):
        z = read(name)
        assert z["exit"] == 0 and z["samples"]
        assert max(r["rss_mib"] for r in z["samples"]) == z["max_sampled"]["rss_mib"]
        assert min(r["ram_available_mib"] for r in z["samples"]) == z["max_sampled"]["min_ram_available_mib"]
    for data in ("train", "dev", "test"):
        row = d[data]
        total = sum(int(n)*v for n, v in row["hidden_histogram"].items())
        states = sum((1 << int(n))*v for n, v in row["hidden_histogram"].items())
        assert row["all_worlds"]["counts"]["instances"] == states
        for key, value in row["by"].items():
            c = value["counts"]
            assert c["hidden"] == total and c["worlds"] == states
            assert c["base"] <= c["singleton"] <= c["exhaustive"] <= total
            assert c["instances"] == c["singleton_exact"] + c["needs_more_than_singletons"]
            assert c["exhaustive"] == extra[data][key]["proved_minimum"]
            for method in ("relax", "defer", "compat"):
                op = value[method]
                assert op["refined"] == op["overhead"] + c["exhaustive"]
                assert op["refined"] + c["instances"] == op["rounds"] <= op["forests"]
            print(data, key, c["base"], c["singleton"], c["exhaustive"], value["offline"]["forests"])
    assert sum(d[k]["all_worlds"]["counts"]["instances"] for k in ("train", "dev", "test")) == 21139
    assert sum(d[k]["all_worlds"]["counts"]["queries"] for k in ("train", "dev", "test")) == 294535
    for key, rec in d["timings"].items():
        counts = d["test"]["by"][key]
        for method, entry in rec.items():
            assert len(entry["samples_ms"]) == 5 and median(entry["samples_ms"]) == entry["median_ms"]
            if method in ("certificate", "exhaustive"):
                assert entry["count"] == counts["counts"]["exhaustive"]
            elif method == "complete":
                assert entry["count"] == counts["counts"]["hidden"]
            else:
                assert entry["count"] == counts["relax" if method == "parent" else method]["refined"]
        for method in ("relax", "defer"):
            full = rec["complete"]
            threshold = (rec[method]["median_ms"]-full["median_ms"])/(full["count"]-rec[method]["count"])
            print(key, method, "marginal break-even microseconds", round(threshold*1000, 2))
    assert all(x["algorithm"]["forests"] == (1 << (x["bits"]+1))-1
               for x in d["scaling"]["conflicts"])
    assert extra["scale"]["conflicts"][-1]["counts"]["forests"] == 2
    assert extra["scale"]["conflicts"][-1]["counts"]["support_checks"] == 48
    assert extra["synthetic"]["stats"]["worlds"] == 4316
    notes = (HERE/"ambcert_notes.md").read_text(encoding="utf8")
    for path in re.findall(r"\]\(([^)]+)\)", notes):
        if not path.startswith("https://"):
            assert (HERE / path).is_file(), path
    joint_flip()
    print("PASS")


if __name__ == "__main__":
    main()
