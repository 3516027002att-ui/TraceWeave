"""Registered diagnostic variant. Keep the original scores, failed merge, and receipts intact."""
from stage_scores import H, Path, sealed, exclusive, copy, lock, read, digest, validate_provider, OUTPUTS, COMMON
import sys, json
from affinity_retry import replacement

F=H/"全体提议"
R=H/"同文距离"
O=H/"提议复算"
FAIL=H/"合并异常.json"
PLAN=H/"同文核验前.json"


def replace_once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


def implementation():
    code=replacement().decode("utf8")
    code=replace_once(code,'"explanation_segments": explanation_segments,',
                      '"explanation_segments": explanation_segments, "texts": doc["f"],')
    return replace_once(code,"        overall_mean = explanation_means.mean(",'''        groups = {}
        for c, t in enumerate(article["texts"]):
            groups.setdefault(t, []).append(c)
        for cols in groups.values():
            if len(cols) > 1:
                explanation_means[cols] = explanation_means[cols].mean(axis=0)
        overall_mean = explanation_means.mean(''').encode("utf8")


def check_source():
    src=(H/"check_choices.py").read_text(encoding="utf8")
    src=src.replace("'距离分数封存'","'同文距离封存'").replace("H/'距离分数/","H/'同文距离/").replace("folder=H/'距离分数'","folder=H/'同文距离'")
    src=replace_once(src,"sha(H/'距离实现/distance.py')","sha(H/'同文距离程序.py')")
    src=replace_once(src,"save('距离分数核对',data)","save('同文距离核对',data)")
    src=replace_once(src,"v=means-means.mean(0);", "means=group(means,caps)\n                v=means-means.mean(0);")
    return src.encode("utf8")


def register(work):
    sealed(H/"全体提议前.json")
    sealed(H/"距离分数封存.json")
    sealed(H/"收分登记.json")
    assert (H/"距离复算程序.py").read_bytes()==replacement()
    assert read(work/"guard.json")["exit"]!=0
    assert "duplicate candidate text columns" in (work/"error.txt").read_text(encoding="utf8")
    for f,h in read(H/"全体提议输入.json").items():assert digest(work/f)==h
    for f in COMMON+OUTPUTS["predict"]:
        if (work/f).exists():copy(work/f,F/"首次"/f)
    for f in ("run.json","run.json.stdout"):copy(F/f,F/"首次"/f)
    lock(FAIL,[H/"全体提议前.json"]+sorted((F/"首次").iterdir()))
    exclusive(H/"同文距离程序.py",implementation())
    exclusive(H/"同文复核.py",check_source())
    src=(H/"dot_parts.py").read_text(encoding="utf8")
    src=src.replace("'距离分数封存'","'同文距离封存'").replace("H/'距离分数/","H/'同文距离/")
    exclusive(H/"同文逐词.py",src.encode("utf8"))
    for a,b in [("距离分数","同文距离"),("全体提议","提议复算")]:copy(H/(a+".txt"),H/(b+".txt"))
    lock(PLAN,[FAIL,H/"收分登记.json",H/"距离分数封存.json",H/"原位分数封存.json",H/"同文距离程序.py",
               H/"同文复核.py",H/"同文逐词.py",H/"同文距离.txt",H/"提议复算.txt",H/"相同说明复算前.md",
               Path(__file__),H/"compare_columns.py"])


def prepare(task,source,target):
    assert task in ("同文距离","提议复算") and not target.exists()
    sealed(PLAN)
    files=[PLAN,H/(task+".txt")]
    if task=="提议复算":
        sealed(H/"同文距离封存.json")
        files.extend([H/"同文距离封存.json",H/"同文距离核对.json",H/"同文前后比较.json"])
    base="距离分数" if task=="同文距离" else "全体提议"
    for f,h in read(H/(base+"输入.json")).items():
        if f=="distance.py":
            assert (source/f).read_bytes()==replacement()
            copy(H/"同文距离程序.py",target/f)
        elif f=="distance.npz":
            assert digest(source/f)==h
            copy(R/f,target/f)
        else:
            assert digest(source/f)==h
            copy(source/f,target/f)
    data={p.name:digest(p)for p in target.iterdir()}
    path=H/(task+"输入.json")
    exclusive(path,(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())
    lock(H/(task+"前.json"),files+[path])
    print(task,len(data))


def collect(task,work):
    assert task in ("同文距离","提议复算")
    job="distance" if task=="同文距离" else "predict"
    sealed(PLAN)
    sealed(H/(task+"前.json"))
    for f,h in read(H/(task+"输入.json")).items():assert digest(work/f)==h
    run=read(H/task/"run.json")
    validate_provider(run)
    assert run["spec_sha256"]==digest(H/(task+".txt")) and run["exit"]==0
    control=read(work/"guard.json")
    assert control["exit"]==0 and "reason" not in control and control["job"]==job
    assert not (work/"error.txt").stat().st_size
    for name in COMMON:copy(work/name,H/task/name)
    target=R if task=="同文距离" else F
    for name in OUTPUTS[job]+[job+".py"]:copy(work/name,target/name)
    lock(H/(target.name+"封存.json"),[PLAN,H/(task+"前.json")]+
        [p for folder in sorted({target,H/task})for p in folder.rglob("*")if p.is_file()])
    print(control)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="register":register(Path(sys.argv[2]))
    else:{"prepare":prepare,"collect":collect}[sys.argv[1]](sys.argv[2],*map(Path,sys.argv[3:]))
