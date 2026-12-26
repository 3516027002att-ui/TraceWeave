"""Copy a closed list of inputs into a fresh directory. Never run the scorer here."""
import sys
from pathlib import Path
from resume_receipts import H, copy, digest, lock, read, validate_provider

JOBS = {"原位分数":"score", "移位分数":"score", "距离分数":"distance", "全体提议":"predict", "指派核算":"judge"}
OUTPUTS = {"score":["scores.npz","stats.json"],"distance":["distance.npz","weights.json","stats.json"],
           "predict":["combined.npz","ranks.json","offers.json","stats.json"],"judge":["judge.json"]}
COMMON = ["guard.json","stdout.txt","error.txt"]
EXTRA = ["提议合并实现封存","读数登记","移位登记","分数实现前","分数实现封存","距离实现封存",
         "四窗文字封存","分句文字封存","盲读齐备","输入封存"]
CHECKS = ["stage_scores.py","guard_judge.py","resume_receipts.py","check_choices.py","verify_assign.py",
          "results.py","dot_parts.py","second_frame.py","guard.py","只留前三名.md","收分前.md"]
TKN=Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json")


def sealed(path):
    for f,h in read(path)["files"].items():
        assert digest(path.parent/f)==h,f


def exclusive(path,data):
    if path.exists():
        assert path.read_bytes()==data,path
    else:
        with path.open("xb") as handle:handle.write(data)


def spec(task):
    job=JOBS[task]
    guard="guard_judge.py" if job=="judge" else "guard.py"
    return (f"仅在当前临时目录运行一次 python -B -X utf8 {guard} {job}。"
        "不读输入，不查答案，不联网，不调参，不改程序，不安装，不委派，不重试。"
        "只等待这次运行结束，最多 32 分钟。看守负责资源限制。"
        "若失败，仅报告退出状态和 error.txt 最后五行中的异常类型，不输出材料或分数。"
        "完成只回复退出状态和看守记录，有无异常即停。\n").encode("utf8")


def register():
    for n in EXTRA:sealed(H/(n+".json"))
    for n in JOBS:exclusive(H/(n+".txt"),spec(n))
    lock(H/"收分登记.json",[H/f for f in CHECKS]+[H/(n+".json")for n in EXTRA]+[H/(n+".txt")for n in JOBS])


def sources(task):
    job=JOBS[task]
    x={"guard.py":H/"guard.py"}
    records=["收分登记","输入封存"]
    if job=="score":
        stage=task[:2]+"续接"
        records += ["分数实现前","分数实现封存","四窗文字封存","分句文字封存",stage+"封存",stage+"检验",stage+"核对"]
        x.update({"local.json":H/"local33.json","clause.json":H/"clause33.json","mini.npz":H/"四窗文字/result.npz",
                  "clause.npz":H/"分句文字/result.npz","qwen-pool.npz":H/stage/"qwen-pool.npz",
                  "retrieval.py":H.parent/"隐去图表编号/retrieval.py","slot_score.py":H.parent/"一段里的不同用处/逐处排序实现/slot_score.py",
                  "score.py":H/"分数实现/score.py"})
    elif job=="distance":
        records += ["原位续接封存","原位续接检验","原位续接核对","距离实现封存"]
        assert digest(TKN)==read(H/"原位续接/qwen.json")["hashes"]["tokenizer.json"]
        x.update({"pack.json":H/"qwenpack.json","tokenizer.json":TKN,"distance.py":H/"距离实现/distance.py"})
        for f in ["qwen-h0.bin","qwen-h12.bin","tap.json"]:x[f]=H/"原位续接"/f
    elif job=="predict":
        records += ["原位分数封存","距离分数封存","原位分数核对","距离分数核对","提议合并实现封存"]
        x.update({"pack.json":H/"qwenpack.json","predict.py":H/"提议合并实现/predict.py",
                  "scores.npz":H/"原位分数/scores.npz","distance.npz":H/"距离分数/distance.npz"})
    else:
        assert job=="judge" and (H/"原件逐处.json").is_file()
        sealed(H/"提议齐备.json")
        records += ["提议齐备","原件逐处","原件范围","../一段里的不同用处/分配计分实现封存"]
        x.update({"judge.py":H/"../一段里的不同用处/分配计分实现/judge.py","guard_judge.py":H/"guard_judge.py",
                  "answers.json":H/"answers.json","scores.npz":H/"全体提议/combined.npz"})
    return x,records


def prepare(task,work):
    sealed(H/"收分登记.json")
    assert not work.exists()
    job=JOBS[task]
    x,records=sources(task)
    for n in records:
        if n.endswith(("封存","登记","前","齐备")):sealed(H/(n+".json"))
    work.mkdir()
    for f,src in x.items():
        if f=="score.py" and task=="移位分数":
            src_bytes=src.read_bytes()
            assert b"qwen24" in src_bytes and b"m24" in src_bytes
            exclusive(work/f,src_bytes.replace(b"qwen24",b"qwen6").replace(b"m24",b"m6"))
        else:copy(src,work/f)
    inputs={f:digest(work/f)for f in x}
    import json
    registry=H/(task+"输入.json")
    exclusive(registry,(json.dumps(inputs,ensure_ascii=False,indent=1)+"\n").encode())
    lock(H/(task+"前.json"),[H/(n+".json")for n in records]+[registry,H/(task+".txt")])
    print("prepared", task,job,len(inputs))


def collect(task,work):
    job=JOBS[task]
    dst=H/task
    sealed(H/(task+"前.json"))
    inputs=read(H/(task+"输入.json"))
    for name,h in inputs.items():assert digest(work/name)==h,name
    run=read(dst/"run.json")
    validate_provider(run)
    assert run["spec_sha256"]==digest(H/(task+".txt"))
    control=read(work/"guard.json")
    assert control["job"]==job and control["exit"]==run["exit"]==0 and "reason" not in control,(task,control)
    assert (work/"error.txt").stat().st_size==0,(task,"check stderr")
    for f in COMMON+OUTPUTS[job]+[job+".py"]:copy(work/f,dst/f)
    lock(H/(task+"封存.json"),[H/(task+"前.json")]+[f for f in dst.iterdir() if f.is_file()])
    print("received",task,control)


def finish():
    assert not (H/"原件逐处.json").exists()
    registry=EXTRA[:]+["收分登记","英文向量核对"]
    for tag in ("原位","移位"):
        registry.extend([tag+"续接前",tag+"续接封存",tag+"续接检验",tag+"续接核对"])
    for tag in list(JOBS)[:-1]:registry.extend([tag+"前",tag+"封存",tag+"核对"])
    for item in registry:
        if item.endswith(("封存","登记","前","齐备")):sealed(H/(item+".json"))
    assert read(H/"移位续接核对.json")["controls_pass"]
    assert read(H/"全体提议核对.json")["matrices"]==78*33
    assert read(H/"盲读收件.json")["totals"]["entries"]==637
    lock(H/"提议齐备.json",[H/(n+".json")for n in registry]+[H/s for s in CHECKS])
    print("sealed anonymous proposals",len(registry))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1:] == ["register"]:register()
    elif sys.argv[1:] == ["seal"]:finish()
    else:
        action,task,work=sys.argv[1:]
        assert task in JOBS
        {"prepare":prepare,"collect":collect}[action](task,Path(work))
