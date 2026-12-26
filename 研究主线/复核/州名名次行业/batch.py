"""单次离线调用的资源检查。按可用物理内存放行，等待子进程结束。"""

from pathlib import Path
import time, subprocess, sys, psutil, json
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
todo = list(sys.argv[1:])
assert (
    todo
    and len(todo) == len(set(todo))
    and set(todo) <= set(("dec", "qwen", "bloom", "smol"))
)
running = {}
started = time.monotonic()
low = 1e9
maximum = 0
events = []
stop = False
last = time.monotonic() - 3
while running or (todo and not stop):
    now = time.monotonic()
    avail = psutil.virtual_memory().available / 2**20
    low = min(low, avail)
    for k, proc in list(running.items()):
        rc = proc.poll()
        if rc is None:
            continue
        events.append([k, "finish", rc, now - started, avail])
        print(k, "finish", rc, round(avail), flush=True)
        del running[k]
        if rc:
            stop = True
    if not stop and todo and now - last >= 2 and avail >= 2200 + 550 * len(running) and len(running) < 3:
        k = todo.pop(0)
        path = HERE / k
        remaining = [f"{i:02}" for i in range(12) if not (path / f"{i:02}.json").exists()]
        if any(
            (path / f"{i:02}.npz").exists() != (path / f"{i:02}.json").exists()
            for i in range(12)
        ):
            events.append([k, "partial", remaining])
            stop = True
            continue
        if not remaining:
            events.append([k, "skip", 0])
            continue
        events.append([k, "start", remaining, now - started, avail])
        print(k, "start", remaining, round(avail), flush=True)
        running[k] = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(HERE / "runner.py"),
                k,
                "--only",
                *remaining,
            ],
            cwd=HERE,
        )
        maximum = max(maximum, len(running))
        last = now
    if now - started > 6200 or (todo and not running and now - last > 600):
        stop = True
    if running or (todo and not stop):
        time.sleep(1)
info = dict(
    utc=datetime.now(timezone.utc).isoformat(),
    elapsed=time.monotonic() - started,
    min_free_mib=low,
    concurrency=maximum,
    events=events,
    waiting=todo,
    stopped=stop,
)
print(json.dumps(info), flush=True)
fn = HERE / ("batch-" + str(time.time_ns()) + ".json")
with fn.open("x", encoding="utf8") as h:
    json.dump(info, h, indent=1)
sys.exit(int(stop))
