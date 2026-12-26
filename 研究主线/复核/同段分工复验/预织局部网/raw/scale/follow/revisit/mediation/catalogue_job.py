"""Local execution. Only the specification travels beyond this machine."""
import sys
from pathlib import Path
M=Path(__file__).resolve().parent
sys.path.insert(0,str(M.parent))
import xref_job as x
j=x.j
j.PLAN=M/'scope.md'
j.SPEC=M/'request.txt'
if __name__=='__main__':
    where=M/'volume1'
    assert __debug__
    if sys.argv[1:]==['ask']:j.ask(where)
    elif len(sys.argv)==3 and sys.argv[1]=='run':j.run(where,sys.argv[2])
    else:raise ValueError()
