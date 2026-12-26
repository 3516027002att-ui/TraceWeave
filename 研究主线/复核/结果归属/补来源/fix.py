import gzip
import json
import time
from pathlib import Path

import psutil
import join


MIB = 1 << 20
MIN_AVAILABLE = 350 * MIB
MAX_WORKING_SET = 180 * MIB


def locate(w, pair):
    verb_start, verb_end = pair[0]
    phrase_start, phrase_end = pair[1]

    v = None
    for idx, word in enumerate(w):
        if word["a"] == verb_start:
            if v is not None:
                raise ValueError("duplicate verb start")
            v = idx
    if v is None:
        return None
    if w[v]["b"] != verb_end:
        raise ValueError("verb end mismatch")

    i = None
    for idx, word in enumerate(w):
        if word["a"] == phrase_start:
            if i is not None:
                raise ValueError("duplicate phrase start")
            i = idx
    if i is None:
        raise ValueError("phrase start not found")

    last = None
    for idx, word in enumerate(w):
        if word["b"] == phrase_end:
            if last is not None:
                raise ValueError("duplicate phrase end")
            last = idx
    if last is None:
        raise ValueError("phrase end not found")
    if w[last]["b"] != phrase_end:
        raise ValueError("phrase end mismatch")

    j = last + 1
    if not (0 <= i < j <= len(w)):
        raise ValueError("invalid phrase span")
    return (v, i, j)


def make_wrapper(raw, case_pairs, mode):
    counts = [0] * len(case_pairs)

    def wrapped(w):
        original = raw(w)
        matched = []
        for pos, pair in enumerate(case_pairs):
            hit = locate(w, pair)
            if hit is not None:
                matched.append(hit)
                counts[pos] += 1
        if not matched:
            return original

        if mode == 1:
            triples = list(original) + matched
        elif mode == 2:
            affected = {t[0] for t in matched}
            triples = [t for t in original if t[0] not in affected] + matched
        else:
            raise ValueError("unknown mode")
        return sorted(set(triples), key=lambda t: (t[1], t[0], t[2]))

    return wrapped, counts


def main():
    proc = psutil.Process()
    available = psutil.virtual_memory().available
    if available < MIN_AVAILABLE:
        print(
            json.dumps(
                {
                    "status": "stopped",
                    "reason": "low_memory",
                    "available": available,
                    "available_mib": available / MIB,
                    "threshold_mib": 350,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return 1

    root = Path(".")
    tick = time.perf_counter()
    compute = 0.0
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    pairs = json.loads((root / "pairs.json").read_text(encoding="utf-8"))
    raw = join.origins
    n = 0
    peak = proc.memory_info().rss

    try:
        with (root / "fixed.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as out:
            for k, doc in cases.items():
                texts = doc["text"]
                with gzip.open(
                    root / "out" / (k + ".json.gz"),
                    "rt",
                    encoding="utf-8",
                ) as fh:
                    parts = json.load(fh)["entry"]["parts"]
                case_pairs = pairs[k]
                if len(case_pairs) != 2:
                    raise ValueError("case must have two source pairs")

                outputs = []
                join.origins = raw
                t0 = time.perf_counter()
                outputs.append(join.extract(texts, parts))
                compute += time.perf_counter() - t0

                for mode in (1, 2):
                    wrapped, counts = make_wrapper(raw, case_pairs, mode)
                    join.origins = wrapped
                    try:
                        t0 = time.perf_counter()
                        result = join.extract(texts, parts)
                        compute += time.perf_counter() - t0
                    finally:
                        join.origins = raw
                    if counts != [1, 1]:
                        raise AssertionError(
                            "case %s mode %d injections %r"
                            % (k, mode, counts)
                        )
                    outputs.append(result)

                out.write(
                    json.dumps(
                        [k, outputs[0], outputs[1], outputs[2]],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                out.flush()
                n += 1

                mi = proc.memory_info()
                current = mi.rss
                peak = max(peak, getattr(mi, "peak_wset", current))
                if current > MAX_WORKING_SET or peak > MAX_WORKING_SET:
                    raise MemoryError(
                        "working set exceeded: current=%d peak=%d" % (current, peak)
                    )
    finally:
        join.origins = raw

    if n != 28:
        raise AssertionError("expected 28 cases, got %d" % n)
    mi = proc.memory_info()
    peak = max(peak, getattr(mi, "peak_wset", mi.rss))
    print(
        json.dumps(
            {
                "status": "ok",
                "lines": n,
                "wall": time.perf_counter() - tick,
                "extract": compute,
                "available": available,
                "peak_working_set": peak,
                "peak_working_set_mib": peak / MIB,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
