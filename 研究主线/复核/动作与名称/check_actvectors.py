"""Independently verify the raw conditional log scores and pre-answer states."""
from check_inputs_action import ROOT, PREV, CASES, B, cases, path, folder, Tokenizer, read, verify, sha, MODELS, cli, np, base
from collections import Counter
import hashlib

RAW=ROOT/'执行'
HALVES={'前两款':MODELS[:2],'后两款':MODELS[2:]}


def raw(k,data,reference):
    md=folder(k)
    tok=Tokenizer.from_file(str(md/'tokenizer.json'))
    meta=dict(key=k,script=sha(ROOT/'runner.py'),input=sha(CASES),weight=base.HASH[k],
              tokenizer=sha(md/'tokenizer.json'),config=sha(md/'config.json'),
              revision=base.FOLDERS[k],core=sha(ROOT.parent/'four_readers.py'),
              layers=[0,1,16,32] if k=='smol' else [0,1,12,24])
    hist=[]
    table=Counter()
    embeddings={}
    assert len(list((RAW/k).glob('*.npz')))==len(list((RAW/k).glob('*.json')))==38
    for g,rows in data.items():
        stem=RAW/k/g
        dat=read(stem.with_suffix('.json'))
        assert all(dat[i]==x for i,x in meta.items())
        assert dat['arrays']==sha(stem.with_suffix('.npz')) and dat['g']==g
        head=reference['table'][int(g)]
        assert [g,*rows[0][:2]]==head[:3] and head[3]==dat['count']
        assert dat['min_free']>=1750 and dat['peak']<=800
        p=np.array(dat['lp'])
        assert np.isfinite(p).all() and p.max()<=1e-6
        assert p.shape==(len(dat['obs']),) and len(dat['ids'])==len(p)
        seen={}
        nodes={}
        cursor=0
        seqs={}
        for row,ref in zip(rows,dat['refs'],strict=True):
            ids,l,w=path(tok,row)
            assert [l,w,cursor,cursor+w-l]==ref
            assert ids[l:]==dat['ids'][cursor:cursor+w-l]
            tag=row[2]
            if tag[-1] in '23':
                key=tag[:-1]
                assert ids[:l]==seqs[key+'1'] and w-l==2 and ids[l:] in reference['candidates']
                table['answers']+=1
            elif tag[-1]=='1':
                before=seqs[tag[:-1]+'0']
                assert before==ids[:len(before)]
                table['stems']+=1
            seqs[tag]=ids
            h=hashlib.sha256()
            for j,v in enumerate(ids):
                h.update(v.to_bytes(4,'little'))
                ix=nodes.setdefault(h.digest(),len(nodes))
                if j>=l:
                    assert dat['obs'][cursor+j-l]==ix
                    assert seen.setdefault(ix,p[cursor+j-l])==p[cursor+j-l]
            cursor+=w-l
            table['paths']+=1
            table['naive']+=w
        assert cursor==len(p) and len(nodes)==dat['count']
        table['nodes']+=len(nodes)
        table['used']+=len(seen)
        assert len(seqs)==128
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            assert z.files==list(map(str,meta['layers']))
            for name in z.files:
                vec=z[name]
                assert vec.shape==(len(p),960 if k=='smol' else 1024) and vec.dtype==np.float32
                assert np.isfinite(vec).all()
                if name=='0':
                    for ix,tid in enumerate(dat['ids']):
                        assert np.array_equal(embeddings.setdefault(tid,vec[ix].copy()),vec[ix])
        hist.append([g,dat['peak'],dat['min_free'],dat['seconds'],dat['weight_bytes']])
    assert table['stems']==38*32 and table['answers']==2*38*32 and table['paths']==4*38*32
    print(k,dict(table),min(r[2] for r in hist))
    return dict(stats=dict(table),cost=hist,peak=max(r[1] for r in hist),minfree=min(r[2] for r in hist))


def main(which=None):
    for f in ('读前','输入封存','执行前'):
        verify(ROOT/(f+'.json'))
    inputs=read(ROOT/'输入核对.json')
    data,_=cases()
    results={}
    for group,models in HALVES.items():
        if which and which!=group:continue
        verify(ROOT/(group+'前.json'))
        for k in models:
            results[k]=raw(k,data,inputs['models'][k])
    if not which:
        verify(ROOT/'执行封存.json')
        [schedule]=RAW.glob('batch-*.json')
        report=read(schedule)
        assert not report['waiting'] and not report['stopped'] and report['concurrency']<=2
        assert sorted(r[0] for r in report['events'] if r[1]=='finish' and r[2]==0)==sorted(MODELS)
        results['batch']=report
    return results


if __name__=='__main__':
    cli(main)
