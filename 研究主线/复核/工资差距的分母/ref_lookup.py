"""Locate public records for the exact three works used in P39. Save metadata, not source-dependent inferences."""
from collect import HERE,SRC,ET,load,write,now,digest,requests,psutil,sys,re
from urllib.parse import quote
def query(title):
    try:
        r=requests.get('https://api.crossref.org/works',params={'query.title':title,'rows':4,'select':'DOI,title,published,container-title,page,author'},timeout=(6,13))
        r.raise_for_status()
        return [dict(doi=z.get('DOI'),title=z.get('title',[''])[0],year=z['published']['date-parts'][0][0],journal=z.get('container-title'),page=z.get('page'))for z in r.json()['message']['items']]
    except Exception as e:return [dict(err=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))]
def oa(s,bydoi=False):
    try:
        r=requests.get(('https://api.openalex.org/works/https://doi.org/'+s if bydoi else 'https://api.openalex.org/works'),params={}if bydoi else {'search':s,'per_page':4},timeout=(7,15))
        r.raise_for_status()
        out=[]
        for i in ([r.json()] if bydoi else r.json()['results']):
            out.append(dict(doi=i['doi'],title=i['title'],year=i['publication_year'],authors=[a['author']['display_name']for a in i['authorships'][:6]],
               sites=[[a.get('landing_page_url'),a.get('pdf_url')]for a in i['locations'] if a.get('pdf_url') or a.get('is_oa')]))
        return out
    except Exception as e:return [dict(err=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))]
def main():
    assert digest(SRC.read_bytes())==load(HERE/'回执.json')['sha']
    out={}
    for i in (33,34,35):
        r,=[r for r in ET.parse(SRC).iter('ref')if int(r.get('id')[-3:])==i]
        title=' '.join(''.join(r.find('.//article-title').itertext()).split()).strip(' .')
        print(i,title,flush=True)
        cr=query(title)
        print('cr',cr[:1],flush=True)
        ok=cr and cr[0].get('doi') and cr[0].get('year')==2015 and cr[0].get('title','').lower().startswith(title.split()[0].lower())
        ox=oa(cr[0]['doi'],True) if ok else oa(title)
        print('open',ox[:1],flush=True)
        out[i]=dict(title=title,cr=cr,oa=ox)
    write(HERE/'农业题录.json',dict(utc=now(),refs=out))
if __name__=='__main__':
    assert sys.argv[1:]==['--lookup']and __debug__ and not (HERE/'农业题录.json').exists()and psutil.virtual_memory().available>901*2**20
    main()
