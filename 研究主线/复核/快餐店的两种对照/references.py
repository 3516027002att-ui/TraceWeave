"""Collect only public bibliographic records, preserving lookup errors separately."""
import json,time,sys,urllib.request,urllib.parse,hashlib
from datetime import datetime,timezone
from pathlib import Path

Q='Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania'
fields='title,year,authors,venue,externalIds,url'
URLS={
"crossref":"https://api.crossref.org/works?"+urllib.parse.urlencode({"query.bibliographic":Q+" Card Krueger 1994","rows":"6","select":"DOI,title,author,published,page,volume,issue,container-title"}),
"openalex":"https://api.openalex.org/works?"+urllib.parse.urlencode({"filter":"title.search:Minimum Wages and Employment New Jersey and Pennsylvania","per_page":10,"select":"id,doi,title,publication_year,authorships,primary_location"}),
"s2":"https://api.semanticscholar.org/graph/v1/paper/search?"+urllib.parse.urlencode({"query":Q,"limit":5,"fields":fields}),
"nber":"https://api.crossref.org/works/10.3386/w4509",
"reply":"https://api.crossref.org/works/10.1257/aer.90.5.1397",
"comment":"https://api.crossref.org/works/10.1257/aer.90.5.1362",
}
def get(name,url,dir):
    line=dict(when=datetime.now(timezone.utc).isoformat(),name=name,url=url)
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"OpenO1-Research/1.0 (bibliographic verification)","Accept":"application/json"})
        with urllib.request.urlopen(req,timeout=12) as r:
            b=r.read(2**20)
            x=json.loads(b)
            line.update(status=r.status,final=r.url,sha256=hashlib.sha256(b).hexdigest())
            p=dir/(name+'.json')
            with p.open('xb') as h:h.write(b)
            if name=='openalex':print(name,[(z['publication_year'],z['doi'],z['title'][:120]) for z in x['results'][:7]])
            elif name=='s2':print(name,[(z['year'],z['title'][:120],z['externalIds']) for z in x['data'][:4]])
            else:
                print(name,[(z['DOI'],z.get('title',['-'])[0][:120]) for z in x['message'].get('items',[x['message']])])
    except Exception as e:
        line.update(error=str(e));print(name,line['error'])
    with (dir/'calls.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(line,ensure_ascii=False)+'\n')
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    for n,u in URLS.items():get(n,u,out)
