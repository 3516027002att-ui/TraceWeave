"""Offline checks of work identities, stored measurements and prior controls."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import re


BASE = Path(__file__).resolve().parent


def read(stem):
    return json.loads((BASE/f"{stem}.json").read_bytes())


def verify_costs(row):
    n = row["workers"]
    totals = row["totals"]
    assert totals["appends"] == row["rounds"] * n
    routes = row["methods"]
    R = (1, row["root_chars"], row["root_bytes"], row["root_ids"])
    fields = ["calls", "encoded_chars", "encoded_bytes", "encoded_ids"]
    for mode, rec in routes.items():
        factor = n if mode == "private" else 1
        entry, tail, physical = [Counter(rec[k]) for k in ("root", "tails", "physical")]
        assert rec["roots"] == factor and rec["threads"] == n
        assert rec["resident_root_ids"] == factor * row["root_ids"]
        assert tail["verified_appends"] == totals["appends"]
        assert tail["updates"] + tail["sibling_hits"] == totals["appends"]
        assert physical["updates"] == factor + tail["updates"]
        assert tail["delivered_patches"] == totals["delivered"]
        assert tail["delivered_pops"] == totals["retracted"]
        assert tail["trials"] == tail["joins"] + tail["retry"]
        assert tail["updates"] + tail["retry"] == tail["calls"] + tail["call_hits"]
        assert tail["max_retracted"] == totals["worst_retraction"]
        if mode in {"siblings", "both"}:
            assert tail["updates"] == rec["forecast"]["unique_path_edges"]
        if mode in {"lookup", "both"}:
            assert tail["call_hits"] == rec["forecast"]["repeated_local_inputs"]
        for cost, unit in zip(fields, R):
            assert entry[cost] == factor * unit
            assert physical[cost] == entry[cost] + tail[cost]
            if "private" in routes:
                assert routes["private"]["physical"][cost] - routes["root"]["physical"][cost] == (n-1)*unit
                assert routes["both"]["physical"][cost] == routes["lookup"]["physical"][cost]
                assert routes["both"]["physical"][cost] <= routes["siblings"]["physical"][cost]
                assert routes["siblings"]["physical"][cost] <= routes["root"]["physical"][cost]
        if rec["wall_ms"]:
            assert len(rec["wall_ms"]) == 5 and median(rec["wall_ms"]) == rec["median_ms"]
    return totals["appends"] * len(routes)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    d = read("sharedstream_results")
    bench, audit = read("seam_bench"), read("seam_audit")
    for record in (d, bench, audit):
        for path, digest in record["code"].items():
            assert sha256((BASE/path).read_bytes()).hexdigest() == digest, path
    assert d["sha"] == bench["tokenizer_sha"] == audit["tokenizer_sha"]
    assert d["tokenizers"] == audit["version"]
    control = sum((Counter(r["counts"]) for r in audit["tests"].values()), Counter())
    assert control["prefixes"] == 825279 and control["oracle_ids"] == 31603425
    assert control["bad_prefix_split"] == 759667 and control["bad_prefix_one"] == 594088
    assert max(r["counts"]["max_retract"] for r in audit["tests"].values()) == 7
    assert audit["forks"]["updates"] == 36710
    tested = sum(verify_costs(row) for group in (d["tests"], d["width"], d["stress"]["tests"])
                 for row in group.values())
    assert tested == 38544 and len(d["tests"]) == 30
    assert sum(row["totals"]["appends"] for row in d["tests"].values()) == 7008
    for corpus in ("laws", "vue"):
        gen = d["generator"][corpus]
        assert not gen["counts"]["native_encode_calls_for_id_replay"]
        assert gen["counts"]["root_ids"] + gen["counts"]["new_ids"] == gen["supplied_ids"]
        for n in (1, 2, 4, 8):
            group = d["tests"][f"{corpus}_{n}_private"]
            primary = group["methods"]
            private = primary["private"]["physical"]["encoded_ids"]
            root = primary["root"]["physical"]["encoded_ids"]
            assert primary["both"]["physical"]["encoded_ids"] == root
            if corpus == "laws" and n in (1, 4, 8):
                prior = bench["tests"][f"laws_k{n}_b8"]["methods"]
                assert prior["join"]["counts"]["encoded_ids"] == root
                assert prior["join_private"]["counts"]["encoded_ids"] == private
                assert prior["all"]["counts"]["encoded_ids"] == group["totals"]["full_prefix_ids"] + group["root_ids"]
            print(corpus, n, "private, shared root, saved %", private, root, round(100*(1-root/private), 3))
        row = d["tests"][f"{corpus}_8_private"]
        assert row["methods"]["root"]["resident_root_ids"] + row["methods"]["root"]["resident_local_ids"] == gen["supplied_ids"]
        for w in [1, 4, 8]:
            variant = d["width"][f"{corpus}_{w}"]
            assert row["input_sha"] == variant["input_sha"] and row["oracle_sha"] == variant["oracle_sha"]
        for design, expected in [("same", 48), ("fork", 216), ("pairs", 192), ("fanout", 180), ("converge", 384)]:
            set_ = d["tests"][f"{corpus}_8_{design}"]["methods"]
            assert set_["siblings"]["tails"]["updates"] == expected
            if design == "same":
                assert set_["siblings"]["physical"]["encoded_ids"] == d["tests"][f"{corpus}_1_private"]["methods"]["root"]["physical"]["encoded_ids"]
            print(corpus, design, [set_[method]["physical"]["encoded_ids"]
                                   for method in ["private", "root", "siblings", "both"]])
    assert sum(row["counts"]["appends"] for row in d["generator"].values()) == 755
    example = d["stress"]["tests"]["shift"]["methods"]["both"]
    assert example["forecast"]["repeated_with_offset_shift"] == 6
    assert d["stress"]["tests"]["fallback"]["methods"]["both"]["physical"]["normalized_text_diffs"] == 8
    res = read("sharedstream_resources")
    assert res["exit"] == 0 and res["command"] == ["sharedstream_bench.py"]
    assert res["max_sampled"]["min_ram_available_mib"] == min(x["ram_available_mib"] for x in res["samples"])
    assert res["max_sampled"]["rss_mib"] == max(x["rss_mib"] for x in res["samples"])
    assert d["peak_mib"] >= res["max_sampled"]["rss_mib"] - 0.5
    for path in re.findall(r"\]\(([^)]+)\)", (BASE/"seam_notes.md").read_text(encoding="utf8")):
        if not path.startswith("https://"):
            assert (BASE/path).is_file(), path
    print("PASS. Verified text updates", tested, "and 755 supplied ID blocks.")


if __name__ == "__main__":
    main()
