"""固定图号、引文及原提交的每个选择，仅改一处用途。需原检查所用的 lxml。"""
from contextlib import redirect_stdout
import io
import sys
from unittest.mock import patch
from audit_receipts import ROOT, read, check_digest
import check_reader

REPORTS = [
    '同一图再次出现，指向同一模型。',
    '此处还是图一，展示的仍是该模型。',
    '同一图再次出现，指向同一模型。研究者另外完成了第二次验证。',
    '同一图再次出现，指向同一模型。研究者没有另外完成第二次验证。',
    '同一图再次出现，指向同一模型。仅凭图号不能判断是否另有第二次验证。',
]


def ensure_same(report):
    original = check_reader.read
    touched = []
    def change(path):
        data = original(path)
        if path == ROOT/'逐处阅读/u02/result.json':
            row = data[1]
            assert (row['p'], row['i'], row['f']) == (0, 1, data[0]['f'])
            assert row['use'] == read('只换用途.json')['tests'][0]['actual']
            touched.append(row['f'])
            row['use'] = report
        return data
    out = io.StringIO()
    # 旧程序会和未修改的完整定位记录及收件统计比较，任一项变化就失败。
    with patch.object(check_reader, 'read', change), redirect_stdout(out):
        check_reader.check()
    assert len(touched) == 1
    return out.getvalue()


def main():
    for n in ['盲读收件.json', '盲读位置.json', 'check_reader.py', '逐处阅读/u02/result.json']:
        check_digest(n, read('盲读齐备.json')['files'][n])
    assert read('原件逐处.json')['u02']['paragraphs'][0]['targets'] == ['pone.0335960.g001'] * 2
    out = io.StringIO()
    with redirect_stdout(out):
        check_reader.check()
    for n, report in enumerate(REPORTS):
        assert ensure_same(report) == out.getvalue()
        print(n, report, '旧定位及收件统计未变')
    check_digest('逐处阅读/u02/result.json', read('盲读齐备.json')['files']['逐处阅读/u02/result.json'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['--check']
    main()
