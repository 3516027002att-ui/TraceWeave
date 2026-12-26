"""按匿名键字典序批量运行 propose.evaluate/choose，并逐例落盘。"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"

sys.path.insert(0,str(Path('core/接收结果').resolve()))
import propose as p

import psutil

BASE = Path(__file__).resolve().parent
CASES_PATH = BASE / "cases.json"
TEXT_PATH = BASE / "text.json"
UD_PATH = BASE / "english-ewt-ud-2.5-191206.udpipe"
TOK_PATH = BASE / "tokenizer.json"
OUT_DIR = BASE / "out"
SUMMARY_PATH = BASE / "summary.json"

METHODS = (
    "entity",
    "text",
    "different",
    "log",
    "square",
    "overlap",
    "sentence",
    "all",
)
AVAILABLE_FLOOR = 380 * 1024 * 1024
PEAK_CEILING = 400 * 1024 * 1024
RECHECK_LIMIT = 6
RECHECK_INTERVAL = 10.0


def compact_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def peak_bytes():
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def available_bytes():
    return int(psutil.virtual_memory().available)


def wait_for_available():
    available = available_bytes()
    rechecks = 0
    while available < AVAILABLE_FLOOR and rechecks < RECHECK_LIMIT:
        time.sleep(RECHECK_INTERVAL)
        rechecks += 1
        available = available_bytes()
    return available, rechecks


def write_summary(obj):
    tmp = SUMMARY_PATH.with_name(SUMMARY_PATH.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(compact_bytes(obj))
    os.replace(tmp, SUMMARY_PATH)


def process_one(key, case, headings, out_path, available_before):
    started = time.perf_counter()
    texts = list(case["text"])
    joined = "\n".join(texts)
    if sha256(joined.encode("utf-8")).hexdigest() != key:
        raise ValueError("sha256 mismatch")
    doc = {"text": texts, "headings": list(headings)}
    result, request = p.evaluate(doc, UD_PATH, TOK_PATH)
    p.add_sides(result)
    result["methods"] = {method: p.choose(result, method) for method in METHODS}
    payload = {"entry": result, "request": request}
    packed = compact_bytes(payload)
    compressed = gzip.compress(packed, compresslevel=9, mtime=0)
    tmp = out_path.with_name("." + key + ".json.gz.tmp")
    with tmp.open("wb") as handle:
        handle.write(compressed)
    os.replace(tmp, out_path)
    seconds = time.perf_counter() - started
    return {
        "key": key,
        "status": "ok",
        "seconds": round(seconds, 6),
        "peak_bytes": peak_bytes(),
        "available_bytes": available_before,
        "available_after_bytes": available_bytes(),
        "actions": len(result["actions"]),
        "pairs": len(result["groups"]),
        "rows": len(result["active"]),
        "overflow": result["overflow"],
    }


def load_existing(key, out_path):
    with gzip.open(out_path, "rb") as handle:
        payload = json.loads(handle.read().decode("utf-8"))
    entry = payload["entry"]
    available = available_bytes()
    return {
        "key": key,
        "status": "existing",
        "seconds": 0.0,
        "peak_bytes": peak_bytes(),
        "available_bytes": available,
        "available_after_bytes": available,
        "actions": len(entry["actions"]),
        "pairs": len(entry["groups"]),
        "rows": len(entry["active"]),
        "overflow": entry["overflow"],
    }


def main():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    base_doc = json.loads(TEXT_PATH.read_text(encoding="utf-8"))
    headings = base_doc["headings"]
    keys = sorted(cases)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prior_cases = {}
    prior_total = 0.0
    if SUMMARY_PATH.exists():
        try:
            old = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            prior_total = float(old.get("total_seconds", 0.0))
            prior_cases = {
                item["key"]: item
                for item in old.get("cases", [])
                if isinstance(item, dict) and isinstance(item.get("key"), str)
            }
        except Exception:
            prior_cases = {}
            prior_total = 0.0

    run_started = time.perf_counter()
    summary_cases = []
    failures = []
    stopped = None
    done_keys = set()
    initial_available = available_bytes()
    min_available = initial_available
    max_peak = peak_bytes()

    def snapshot():
        total = prior_total + (time.perf_counter() - run_started)
        return {
            "cases": summary_cases,
            "completed": sum(
                1
                for item in summary_cases
                if item.get("status") in {"ok", "existing"}
            ),
            "failed": len(failures),
            "unprocessed": len(keys) - len(done_keys),
            "total_seconds": round(total, 6),
            "failures": failures,
            "stopped": stopped,
            "peak_bytes": max_peak,
            "min_available_bytes": min_available,
        }

    for index, key in enumerate(keys, 1):
        if stopped is not None:
            break
        out_path = OUT_DIR / (key + ".json.gz")
        if out_path.exists():
            try:
                if key in prior_cases:
                    record = dict(prior_cases[key])
                else:
                    record = load_existing(key, out_path)
                summary_cases.append(record)
                done_keys.add(key)
                max_peak = max(max_peak, int(record.get("peak_bytes", 0)))
                avail = int(record.get("available_bytes", min_available))
                min_available = min(min_available, avail)
                after = int(record.get("available_after_bytes", avail))
                min_available = min(min_available, after)
                print(
                    "SKIP",
                    index,
                    key[:12],
                    record.get("actions"),
                    record.get("pairs"),
                    flush=True,
                )
            except Exception as exc:
                failures.append(
                    {
                        "key": key,
                        "type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                done_keys.add(key)
                print("FAIL(existing)", key[:12], type(exc).__name__, str(exc), flush=True)
            write_summary(snapshot())
            continue

        available, rechecks = wait_for_available()
        min_available = min(min_available, available)
        if available < AVAILABLE_FLOOR:
            stopped = {
                "reason": "insufficient_available_memory",
                "key": key,
                "available_bytes": available,
                "rechecks": rechecks,
            }
            print(
                "STOP insufficient available memory",
                key[:12],
                available,
                "rechecks",
                rechecks,
                flush=True,
            )
            write_summary(snapshot())
            break

        try:
            sample_started = time.perf_counter()
            record = process_one(key, cases[key], headings, out_path, available)
        except Exception as exc:
            peak = peak_bytes()
            max_peak = max(max_peak, peak)
            failures.append(
                {
                    "key": key,
                    "type": type(exc).__name__,
                    "error": str(exc),
                    "seconds": round(time.perf_counter() - sample_started, 6),
                    "peak_bytes": peak,
                }
            )
            done_keys.add(key)
            print("FAIL", index, key[:12], type(exc).__name__, str(exc), flush=True)
            if isinstance(exc, MemoryError) or peak > PEAK_CEILING:
                stopped = {
                    "reason": "memory_limit_exceeded",
                    "key": key,
                    "peak_bytes": peak,
                    "type": type(exc).__name__,
                }
                write_summary(snapshot())
                break
            write_summary(snapshot())
            continue

        summary_cases.append(record)
        done_keys.add(key)
        max_peak = max(max_peak, int(record["peak_bytes"]))
        min_available = min(
            min_available,
            int(record["available_bytes"]),
            int(record.get("available_after_bytes", record["available_bytes"])),
        )
        print(
            "OK",
            index,
            key[:12],
            record["actions"],
            record["pairs"],
            record["rows"],
            record["overflow"],
            round(record["seconds"], 3),
            flush=True,
        )
        write_summary(snapshot())
        if record["peak_bytes"] > PEAK_CEILING:
            stopped = {
                "reason": "peak_memory_exceeded",
                "key": key,
                "peak_bytes": record["peak_bytes"],
            }
            print("STOP peak memory", key[:12], record["peak_bytes"], flush=True)
            write_summary(snapshot())
            break

    write_summary(snapshot())
    print(
        "DONE",
        "completed",
        len(summary_cases),
        "failed",
        len(failures),
        "unprocessed",
        len(keys) - len(done_keys),
        "seconds",
        round(prior_total + (time.perf_counter() - run_started), 3),
        "peak",
        max_peak,
        "min_available",
        min_available,
        flush=True,
    )


if __name__ == "__main__":
    main()
