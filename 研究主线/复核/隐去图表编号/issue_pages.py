import json,time
from fetch import fetch_one,build_opener,NoRedirect,MIN_GAP_SECONDS
from pathlib import Path
opener=build_opener(NoRedirect())
articles={'t1':'0330266','t2':'0321691','i2':'0302173','i3':'0321271','h0':'0324239','h1':'0330660','h2':'0330932'}
records={}
with open("log.jsonl","x",encoding="utf8")as f:
 for k,v in articles.items():
  if records:time.sleep(MIN_GAP_SECONDS)
  records[k]=fetch_one("https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone."+v+"&type=printable",k+".pdf",opener)
  print(json.dumps({k:records[k]}),file=f,flush=True)
print([x.name for x in Path(".").glob("*.pdf")])
