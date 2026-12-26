"""可在任意工作目录用绝对路径调用，行为与 python -m traceweave 相同。"""
from traceweave.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main())
