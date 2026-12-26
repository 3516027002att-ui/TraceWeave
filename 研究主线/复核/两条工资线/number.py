"""Normalize only the outer file keys from (c,h,g) to sequential batch numbers."""
import json,pathlib,sys
p=pathlib.Path(__file__).resolve().parent
orig=json.loads((p/'输入/cases.json').read_bytes())
assert list(orig)==[f'{i//4}{i//2%2}{i%2}' for i in range(12)]
mapped={f'{i:03d}':v for i,v in enumerate(orig.values())}
assert list(mapped.values())==list(orig.values())
file=p/'cases.json'
if sys.argv[1:]==['--out']:
    with file.open('x',encoding='utf8') as f:
        json.dump(mapped,f,ensure_ascii=False,separators=(',',':'))
elif sys.argv[1:]==['--check']:
    assert mapped==json.loads(file.read_bytes())
else:raise SystemExit('choose --out or --check')
