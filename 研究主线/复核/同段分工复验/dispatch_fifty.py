"""Two bounded audits of already released scores. No access to pending submissions."""
import sys
import hashlib
import json
import psutil
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("一段里的不同用处")
READER = HERE.with_name("原表与摘录")
sys.path.insert(0, str(READER))
import dispatch as d

JOBS = {
    "split": ("拆票复算", "拆票前.md", 1080, ["split.py", "pairs.json", "blocks.json", "test.json"]),
    "same": ("同源复算", "同源复算前.md", 960, ["identity.py", "rows.json", "groups.json", "summary.json"]),
}

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def files():
    paths = {}
    for label, home, archive, seal in [
        ("new", HERE, "全体提议/combined.npz", "全体提议封存.json"),
        ("old", OLD, "相同输入/fixed.npz", "相同输入封存.json"),
    ]:
        for ext, name, lock in [("npz", archive, seal), ("json", "answers.json", "材料封存.json")]:
            p = home / name
            assert digest(p) == d.read(home / lock)["files"][name], name
            paths[label + "." + ext] = p
    return paths

def idle():
    for phase in ("free", "located"):
        log = READER / (phase + "运行.jsonl")
        if not log.exists() or (READER / (phase + "收件.json")).exists():
            continue
        try:
            last = json.loads(log.read_bytes().splitlines()[-1])
            return last["event"] == "watch" and not last["running"]
        except (ValueError, KeyError, IndexError):
            return False
    return (READER / "开答前.json").is_file()

def budget():
    # If no reader is active, fit a single bounded audit in the sub-3300 MiB gap.
    # The sealed reader has priority once a launch becomes possible.
    avail = d.free()
    if idle() and 2700 <= avail < 3200:
        return 2620, 1840, 760
    if avail >= 4650:
        return 4500, 2900, 820
    if (READER / "开答前.json").is_file() and avail >= 3000:
        return 2900, 2100, 800
    return None

def main(key):
    name, note, seconds, outputs = JOBS[key]
    out, spec = HERE / name, HERE / (name + ".txt")
    before = HERE / (name + "前.json")
    assert not out.exists() and not before.exists()
    d.verify(READER / "阅读前.json")
    inputs = files()
    timeout = time.monotonic() + 1800
    while True:
        limits = budget()
        if limits:
            break
        if time.monotonic() >= timeout:
            raise SystemExit("No slot. No requests sent.")
        time.sleep(12)
    need, stop, peak = limits
    d.write(before, dict(when=d.utc(), input_sha256={n:digest(p) for n,p in inputs.items()},
                         files={p.name:digest(p) for p in [HERE/note, spec, Path(__file__), READER/'dispatch.py', READER/'opencode-go.yml']},
                         limits=[seconds,need,stop,peak], free=d.free(), cpu=psutil.cpu_percent(interval=.2)))
    rec = d.run(out, spec, inputs, outputs, seconds=seconds, need=need, stop=stop, peak=peak)
    assert rec["inputs"] == d.read(before)["input_sha256"]
    assert rec["spec_sha256"] == digest(spec)
    assert rec["input_unchanged"]
    assert rec["provider"]=="opencode-free" and rec["endpoint"]=="https://opencode.ai/inference/go/v1"
    assert rec["model"]=="deepseek-v4.1-flash"
    assert all(digest(out/n)==v for n,v in rec["outputs"].items())
    d.write(HERE / (name+"交回.json"), dict(when=d.utc(), files={p.relative_to(HERE).as_posix(): digest(p) for p in [before, *sorted(out.glob("*"))] if p.is_file()}))
    if rec["exit"] or set(rec["outputs"]) != set(outputs):
        raise SystemExit("incomplete")

if __name__ == "__main__":
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in JOBS
    main(sys.argv[1])
