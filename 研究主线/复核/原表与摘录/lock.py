"""Commit input packets, questions, evidence records and test code before starting any reader."""
from grade import *
from pack import P,generate
from dispatch import seal,free
import os
def files():
    return [R/i for i in ('取件前.json','原件前.json','原件后.json','结构.json','阅读前规则.md','计分细则.md','取舍.tsv','选文说明.md','定位题.txt','自由提议.txt','名单.json','核验键.json','输入核对.json','数字检索.json','启动前复核.md','路由与预算.md','lock.py','launch.py','keylib.py','pack.py','grade.py','guardtests.py','oracle.py','dispatch.py','opencode-go.yml','原表核算.json')]+sorted((R/'清单').glob('*.tsv'))+sorted(p for p in P.rglob('*') if p.is_file())
def main(do):
    os.chdir(R)
    keys=generate(False)
    from guardtests import tests
    from oracle import check
    tests()
    base=baseline(keys)
    if do:
        assert not (R/'提交').exists()
        if not Path('数字检索.json').exists():write('数字检索.json',base)
        if not Path('原表核算.json').exists():write('原表核算.json',check(keys))
    assert base==read('数字检索.json') and check(keys)==read('原表核算.json')
    if do:seal('阅读前.json',files())
    verify('阅读前.json')
    print('seal',len(files()),read('阅读前.json')['when'],free())
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--lock'],['--check'])
    main(sys.argv[1]=='--lock')
