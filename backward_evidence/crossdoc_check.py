"""Offline check for crossdoc benchmark summaries and deterministic replays."""
import hashlib
import json
import re
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE / f"crossdoc_{name}.json").read_text(encoding="utf8"))


def sha(name):
    return hashlib.sha256((BASE / name).read_bytes()).hexdigest()


def check_monitor(key, arguments):
    record = load("resource_" + key)
    assert record["exit"] == 0 and record["command"] == arguments
    assert record["samples"]
    low = min(r["ram_available_mib"] for r in record["samples"])
    assert low == record["max_sampled"]["min_ram_available_mib"]
    return low


def check_trial(data, replay):
    """Recompute every reported per-phase median from the raw repeat values."""
    deterministic = 0
    meta = data["metadata"]
    assert set(data["summary"]) == set(data["samples"]) == set(data["config"])
    for method, samples in data["samples"].items():
        assert len(samples) == data["reps"]
        summary = data["summary"][method]
        assert all(len(sample["phase"]) == 3 for sample in samples)
        assert len(summary["phase"]) == 3
        for stat, key in [("max_payload", "payload"), ("max_keys", "peak_keys"),
                          ("max_drops", "evictions")]:
            assert summary[stat] == max(s[key] for s in samples)
        assert summary["max_payload"] <= data["budget_payload"]
        assert summary["max_keys"] <= data["config"][method][3]
        for index, phase in enumerate(summary["phase"]):
            values = [s["phase"][index] for s in samples]
            for key in ["wall_ms", "first_wave_ms"]:
                assert phase[key] == round(median(x[key] for x in values), 4)
            counts = [x["count"] for x in values]
            keys = set().union(*(x.keys() for x in counts))
            assert phase["count"] == {
                key: median(c.get(key, 0) for c in counts) for key in keys
            }
            for c in counts:
                for field in ["ids", "chars"]:
                    assert c.get("input_" + field, 0) + c.get("hit_" + field, 0) == meta[field]
                if method in {"unit_private", "unit_private_small"}:
                    cap = data["config"][method][3]
                    pred = replay[f"lru_{cap}_private"]["phase"][index]
                    for source, target in [("hit_ids", "hit_ids"), ("miss_pieces", "calls"),
                                           ("hits", "hits"), ("miss_ids", "input_ids")]:
                        assert pred[source] == c[target]
                    deterministic += 1
    return deterministic


def check_merges(key, replay, meta):
    counts = replay["counts"]
    full, doc, lane, shared = [counts[k] for k in [
        "all_merges", "doc_unique_merges", "lane_unique_merges", "unique_merges"
    ]]
    assert full == meta["utf8"] - meta["ids"] and full >= doc >= lane >= shared
    for record in replay["replays"].values():
        assert record["phase"][0]["miss_merges"] >= shared
        for c in record["phase"]:
            assert c["ids"] == meta["ids"] and c["bytes"] == meta["utf8"]
            assert c["all_merges"] == full == c["hit_merges"] + c["miss_merges"]
            assert c["miss_merges"] == c["miss_raw_bytes"] - c["miss_ids"]
    print(key, "full", full, "saved within doc, within lane, across lanes, total (%)",
          [round(100 * w / full, 3) for w in [full-doc, doc-lane, lane-shared, full-shared]])
    print("  schedule-independent upper bound for cross-document savings",
          doc - shared, round(100 * (doc - shared) / full, 3), "%")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep assertions enabled")
    audit = load("audit")
    assert audit["bench_sha256"] == sha("crossdoc_bench.py")
    assert audit["audit_sha256"] == sha("crossdoc_audit.py")
    assert all(row["ref"] != row["split"] for row in audit["bad_examples"])
    low_audit = check_monitor("audit", ["crossdoc_audit.py"])
    phases = 0
    lows, loads, peaks = [], [], []
    for corpus, count in [("laws", 36), ("markdown", 24)]:
        fullmeta = load(f"{corpus}_main")["metadata"]
        for mode in ["main", "disjoint", "small", "one"]:
            key = f"{corpus}_{mode}"
            data = load(key)
            lows.append(check_monitor(key, ["crossdoc_bench.py", corpus, mode]))
            assert data["name"] == corpus and data["design"] == mode
            assert data["tokenizer_sha256"] == audit["tk_sha256"]
            assert data["tokenizer_rev"] == audit["tk_rev"]
            assert data["tokenizers"] == "0.23.2"
            assert data["reps"] == (5 if mode == "main" else 3)
            assert len(data["orders"]) == data["reps"]
            assert all(sorted(order) == sorted(data["config"]) for order in data["orders"])
            assert set(data["files"]) == {"natural_ref.py", "natural_ref_sources.json",
                                          "crossdoc_bench.py", "crossdoc_sources.json"}
            for path, digest in data["files"].items():
                assert sha(path) == digest, path
            for scheme in ["lines", "unit", "doc"]:
                assert data["checks"][scheme] == dict(cases=2536, fallback=0 if scheme == "doc" else 650)
            meta = data["metadata"]
            assert meta["documents"] == count and sorted(meta["indices"]) == list(range(count))
            assert len(meta["cuts"]) == count
            if mode == "disjoint":
                assert meta["distinct_first_ids"] == count
            else:
                assert meta == fullmeta and not any(meta["cuts"])
            audit_key = key if mode == "disjoint" else f"{corpus}_main"
            replay = audit["datasets"][audit_key]
            if mode in {"main", "disjoint"}:
                check_merges(key, replay, meta)
            phases += check_trial(data, replay["replays"])
            loads.append(data["tokenizer_load_ms"])
            peaks.extend(row[1] for row in data["resources"])
    assert phases == 66
    for path in re.findall(r"\]\(([^)]+)\)", (BASE / "crossdoc_notes.md").read_text(encoding="utf8")):
        if not path.startswith("https://"):
            assert (BASE / path).is_file(), path
    print("PASS: 8 benchmarks, 1 audit, 66 private LRU phases")
    print("load ms (min, median, max)", min(loads), median(loads), max(loads))
    print("peak working set MiB, minimum available MiB (bench / audit)",
          max(peaks), min(lows), "/", round(audit["peak_mib"], 1), low_audit)


if __name__ == "__main__":
    main()
