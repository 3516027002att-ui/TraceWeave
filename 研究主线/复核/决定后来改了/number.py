"""Check contiguous keys and save a byte-identical runner input."""
import pathlib,sys,json
root=pathlib.Path(__file__).resolve().parent
b=(root/'输入/cases.json').read_bytes()
data=json.loads(b)
assert list(data)==['%03d'%i for i in range(48)]
dst=root/'cases.json'
if sys.argv[1:]==['--out']:
    with dst.open('xb') as f:f.write(b)
elif sys.argv[1:]==['--check']:assert dst.read_bytes()==b
else:raise SystemExit('use --out or --check')
