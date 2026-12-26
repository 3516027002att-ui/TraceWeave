"""Preserve failed affinity call separately from the same job with an additional except clause."""
import sys
from stage_scores import H, sealed, exclusive, lock, digest, copy, read, Path, validate_provider, OUTPUTS, COMMON

D=H/"距离分数"
R=H/"距离复算"
FAILED=H/"距离分数失败.json"
PRE=H/"距离复算前.json"


def replacement():
    source=(H/"距离实现/distance.py").read_bytes()
    a=b"except (AttributeError, OSError, ValueError, NotImplementedError):"
    b=b"except (AttributeError, OSError, ValueError, NotImplementedError, psutil.AccessDenied):"
    assert source.count(a)==1 and source.index(a)<source.index(b"_INITIAL_AVAILABLE_MIB")
    return source.replace(a,b)


def prepare(old,work):
    sealed(H/"距离分数前.json")
    sealed(H/"收分登记.json")
    sealed(H/"距离实现封存.json")
    validate_provider(read(D/"run.json"))
    assert not work.exists()
    assert read(old/"guard.json")["exit"]==1
    assert b"psutil.AccessDenied" in (old/"error.txt").read_bytes()
    assert not any((old/name).exists() for name in OUTPUTS["distance"])
    for f in COMMON:copy(old/f,D/"首次"/f)
    for f in ["run.json","run.json.stdout"]:copy(D/f,D/"首次"/f)
    copy(old/"distance.py",D/"distance.py")
    lock(FAILED,[H/"距离分数前.json",D/"distance.py"]+list((D/"首次").iterdir()))
    for name,h in read(H/"距离分数输入.json").items():
        assert h==digest(old/name)
        if name!="distance.py":copy(old/name,work/name)
    exclusive(work/"distance.py",replacement())
    exclusive(H/"距离复算程序.py",replacement())
    copy(H/"距离分数.txt",H/"距离复算.txt")
    lock(PRE,[FAILED,H/"收分登记.json",H/"距离复算.txt",H/"距离复算程序.py",Path(__file__),H/"距离复算说明.md"])


def collect(work):
    sealed(PRE)
    sealed(FAILED)
    sealed(H/"距离分数前.json")
    for name,h in read(H/"距离分数输入.json").items():
        if name=="distance.py":
            assert (work/name).read_bytes()==replacement()==(H/"距离复算程序.py").read_bytes()
        else:assert digest(work/name)==h
    run=read(R/"run.json")
    validate_provider(run)
    assert run["exit"]==0 and run["spec_sha256"]==digest(H/"距离复算.txt")
    control=read(work/"guard.json")
    assert control["exit"]==0 and "reason" not in control and control["job"]=="distance"
    assert not (work/"error.txt").stat().st_size
    for name in COMMON:copy(work/name,R/name)
    for name in OUTPUTS["distance"]:copy(work/name,D/name)
    # Canonical distance.py is the original for the unchanged verifier. Only the registered
    # one-clause variant was run successfully. Both scripts and both guard receipts are sealed.
    lock(H/"距离分数封存.json",[FAILED,PRE,H/"距离复算程序.py",H/"距离复算说明.md",H/"距离分数前.json"]+
         [p for folder in (D,R) for p in folder.rglob("*")if p.is_file()])
    print(control)


if __name__=="__main__":
    assert __debug__
    {"prepare":prepare,"collect":collect}[sys.argv[1]](*map(Path,sys.argv[2:]))
