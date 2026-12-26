"""Screen publications without exposing assignments. Recreate the anonymous views only after freezing eligibility."""
from pathlib import Path
import sys,re,itertools,json,hashlib,secrets,collections
from urllib.parse import urlparse,parse_qs
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'一段里的不同用处'))
from mask import mask,prep,collect,parse,danger,words_and_sites,windows,local_words,MARK
from structure import read,sha,verify
from blind import extract
BASE='JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[2020-01-01 TO 2025-12-31] AND ('
def dump(rel,data,check=False):
    p=HERE/rel
    if check:
        assert read(p)==data,rel
        return
    with p.open('x',encoding='utf8')as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
def lines(p):return [json.loads(line)for line in p.read_bytes().splitlines()]
def catalogue(folder):
    tags=dict(re.findall('^([udwts]) 为 (TITLE:.*)$',(HERE/'取材.txt').read_text(encoding='utf-8-sig'),re.M))
    log=lines(folder/'log.jsonl')
    bycode={r['code']:r for r in log}; seq=[]; fields={}
    old=set(read(HERE/'前次排除.json'));assert old==set(read(folder/'old.json'))and len(old)==23
    assert list(tags)==list('udwts')and len(bycode)==len(log)
    seen=set()
    for k,tag in tags.items():
        rec=bycode[k];seq.append(k)
        assert rec['status']=='ok' and rec['file']==k+'.json' and sha(folder/rec['file'])==rec['sha256']
        uri=urlparse(rec['url']);args=parse_qs(uri.query)
        assert uri.hostname=='www.ebi.ac.uk' and args=={'format':['json'],'resultType':['core'],'pageSize':['22'],'query':[BASE+tag+')']}
        d=read(folder/rec['file']);assert d['request']['queryString']==BASE+tag+')'
        rows=d['resultList']['result'];assert len(rows)==min(d['hitCount'],22)
        for i,r in enumerate(rows):
            code=f'{k}{i:02d}';seq.append(code)
            u=bycode[code];doi=r['doi'].lower();pmc=r['pmcid']
            assert u['doi']==doi and u['pmcid']==pmc
            assert re.fullmatch('10[.]1371/journal[.]pone[.][0-9]+',doi)and re.fullmatch('PMC[0-9]+',pmc)
            assert r['journalInfo']['journal']['title'].lower()=='plos one' and 2020<=int(r['firstPublicationDate'][:4])<=2025
            why=''
            if doi in old:why='old'
            elif doi in seen:why='duplicate'
            elif r.get('language')!='eng':why='language'
            elif r.get('commentCorrectionList')or re.match(r'(?i)(correction|erratum|retraction|expression of concern|editorial note)\b',r['title']):why='notice'
            elif any(re.search('(?i)review|meta-analysis',p)for p in r['pubTypeList']['pubType']):why='review'
            elif code in 'u11 u16 u19 s00 s01 s06 s13 s14 s18'.split():why='scope'
            seen.add(doi)
            if u['status']=='skipped' and not why:why='not_taken_'+u['skip']
            if u['status']!='skipped':
                assert u['url']==f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML'
            if u['status']=='ok':
                p=folder/(code+'.xml')
                assert p.name==u['file'] and p.stat().st_size==u['bytes'] and sha(p)==u['sha256']
            else:assert u['status']in ('error','skipped')
            fields[code]=dict(doi=doi,pmcid=pmc,title=r['title'],reason=why,taken=u['status'],error=u['error'],skip=u['skip'])
    assert seq==list(bycode)
    return fields
def retrylist(t,letters):
    return [dict(code=k,doi=x['doi'],cause=x['error'])for k,x in t.items() if k[0]in letters and not x['reason'] and x['taken']=='error']
def files():
    t=catalogue(HERE/'取材');sources={}
    for k,r in t.items():
        if not r['reason'] and r['taken']=='ok':sources[k]=HERE/'取材'/(k+'.xml')
    for letters,folder in [('ud','前两类补取'),('wts','后三类补取')]:
        expected=retrylist(t,letters);root=HERE/folder
        assert expected==read(HERE/(folder+'清单.json'))==read(root/'missing.json')
        res=lines(root/'results.jsonl')
        for q,a in zip(expected,res,strict=True):
            k=q['code'];assert a['code']==k and k not in sources
            assert parse_qs(urlparse(a['url']).query)['id']==[q['doi']]
            if a['saved_filename']:
                assert a['saved_filename']==k+'.xml'
                p=root/a['saved_filename'];assert p.stat().st_size==a['raw_bytes'] and sha(p)==a['sha256']
                sources[k]=p
            else:t[k]['reason']='failed_recovery'
    return t,sources
def valid_pairs(slots):
    for (i,a),(j,b) in itertools.combinations(enumerate(slots),2):
        if a['p']==b['p']and min(a['j'],b['j'])>=0 and a['j']!=b['j']and b['at']-a['at']>=8 and not (a['risk']or b['risk']):yield i,j
def assess(path,k,row):
    root=parse(path)
    doi=root.findtext('front/article-meta/article-id[@pub-id-type="doi"]')
    assert doi and doi.lower()==row['doi'],(k,doi)
    if root.get('article-type')!='research-article':return 'type'
    if root.get('{http://www.w3.org/XML/1998/namespace}lang','en')not in ('en','eng','en-US','en-GB'):return 'xml_language'
    pars,_,objs,_,_=collect(root)
    row['m']=len(objs)
    if not 4<=len(objs)<=25:return 'size'
    if any(o.find('caption')is None or not re.search('[A-Za-z0-9]',extract(o.find('caption')))for o in objs):return 'caption'
    if not any(mask(p)[1] for p in pars):return 'no_reference'
    pack,ans,meta=prep(k,root,list(range(len(objs))))
    row.update(p=len(pack['p']),slots=len(ans['slots']),pair_count=sum(1 for _ in valid_pairs(ans['slots'])))
    return '' if row['pair_count'] else 'no_pair'
def screen(check):
    t,paths=files();keep=collections.Counter();selected=[]
    for k,x in t.items():
        if not x['reason']:
            assert k in paths
            x['reason']=assess(paths[k],k,x)
            if not x['reason']:
                if keep[k[0]]>=8:x['reason']='capacity'
                else:keep[k[0]]+=1;selected.append(k);x['reason']='in'
    dump('资格.json',dict(records=t,selected=selected),check)
    print(keep,collections.Counter(x['reason']for x in t.values()),len(paths),selected)
def clause(s):
    toks,spots=words_and_sites(s)
    ends=[m for m in re.finditer(r'[;!?]|(?<![0-9])\.|\.(?![0-9])',s)]
    for t,win in zip(spots,windows(s),strict=True):
        lo=max((m.end()for m in spots+ends if m.end()<=t.start()),default=0)
        hi=min((m.start()for m in spots+ends if m.start()>=t.end()),default=len(s))
        txt=' '.join((s[lo:t.start()].split()[-24:]+s[t.end():hi].split()[:24]))
        fallback=not re.search('[A-Za-z0-9]',txt)
        if fallback:txt=' '.join(z.group()for z in win['b'])or 'missing'
        yield txt,fallback
def make(check):
    import tokenizers
    verify(HERE/'资格封存.json')
    _,paths=files();select=read(HERE/'资格.json')['selected']
    tokpath=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
    tok=tokenizers.Tokenizer.from_file(str(tokpath));tok.no_padding();tok.no_truncation()
    packs={};ans={};ids={};local={};c={};stats={}
    if not check:(HERE/'盲包').mkdir()
    for k in select:
        root=parse(paths[k]);perm=list(range(len(collect(root)[2])))
        if check:perm=read(HERE/'地址.json')[k]['order']
        else:secrets.SystemRandom().shuffle(perm)
        pack,answers,meta=prep(k,root,perm)
        ans[k]=answers;ids[k]=meta
        lens=[];errors=0
        for line in pack['p']+pack['f']:
            enc=tok.encode(line,add_special_tokens=False)
            errors+=int(tok.decode(enc.ids,skip_special_tokens=False)!=line)
            lens.append(len(enc.ids))
        clauses=[item for s in pack['p']for item in clause(s)]
        n=sum(s.count(MARK)for s in pack['p']);assert len(clauses)==n
        stats[k]=dict(p=len(pack['p']),f=len(pack['f']),sites=n,length=max(lens),tokens=sum(lens),
                       fallback=sum(b for _,b in clauses),risk=sum(danger(s)for s in pack['p']),caprisk=len(meta['caprisk']),bad=errors)
        dump('盲包/'+k+'.json',pack,check)
        if max(lens)>1536 or errors:continue
        packs[k]=pack
        local[k]=dict(p=[s for t in pack['p']for s in local_words(t)],f=pack['f'])
        c[k]=dict(p=[t for t,b in clauses],f=pack['f'])
        assert len(local[k]['p'])==4*len(c[k]['p'])==4*n
    for name,z in [('pack',packs),('地址',ids),('answers',ans),('local',local),('clause',c),('视图',stats)]:
        dump(name+'.json',z,check)
    print(len(stats),len(packs),[k for k in select if k not in packs],max(r['length']for r in stats.values()))
    print({f:sum(stats[k][f]for k in packs)for f in ('p','f','sites','tokens','fallback','risk','caprisk')})
if __name__=='__main__':
    assert __debug__
    mode=sys.argv[1]
    if mode=='--retry':
        t=catalogue(Path(sys.argv[2]))
        assert retrylist(t,'ud')==read(HERE/'前两类补取清单.json')
        print(collections.Counter(x['reason']for x in t.values()),len(retrylist(t,'wts')))
        dump('后三类补取清单.json',retrylist(t,'wts'))
    elif mode in ('--screen','--check-screen'):screen(mode.startswith('--check'))
    elif mode in ('--make','--check'):make(mode=='--check')
    else:raise ValueError(mode)
