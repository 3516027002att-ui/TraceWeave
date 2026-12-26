"""Move placeholders beyond the observable causal prefix. Keep lengths, batches and position lookup explicit."""
from pathlib import Path
import numpy as np
import sys,json,re
import runner as r
import pool
import emit
def relocate(entries,data,tok):
    all_order=[];n=0
    for doc in data.values():
        for role in ('p','f'):
            for s in doc[role]:
                enc=tok.encode(s,add_special_tokens=False)
                entry=entries[len(all_order)]
                assert enc.ids==entry.ids.tolist()
                marks=[m.span()for m in re.finditer(re.escape('[REF]'),s)]
                assert bool(marks)==(role=='p')
                moved=[j for j,(a,b)in enumerate(enc.offsets)if any(l<b and a<h for l,h in marks)]
                skip=set(moved)
                good=[i for i in range(entry.length)if i not in skip]
                assert len(moved)==3*len(marks)
                for offset in range(0,len(moved),3):
                    assert tok.decode([enc.ids[j]for j in moved[offset:offset+3]],skip_special_tokens=False).strip()=='[REF]'
                n+=len(moved)
                text=tok.decode([enc.ids[i]for i in good],skip_special_tokens=False)
                assert text.split()==s.replace('[REF]',' ').split()
                assert tok.encode(text,add_special_tokens=False).ids==[enc.ids[i]for i in good]
                order=good+moved
                assert sorted(order)==list(range(entry.length))
                entry.ids=entry.ids[order]
                all_order.append(dict(keep=len(good),first=moved[0]if moved else len(good),order=order))
    assert n==637*3 and len(all_order)==len(entries)==793
    return all_order
def main():
    assert __debug__ and sys.argv[1:]==['qwen']
    original=r.load_entries
    path=Path('D:/model/OpenO1')/r.base.FOLDERS['qwen']/'tokenizer.json'
    tok=r.tokenizers.Tokenizer.from_file(str(path));tok.no_truncation();tok.no_padding()
    data=json.loads(Path('pack.json').read_bytes())
    plan,starts,lengths=pool.index('qwen',Path('pack.json'))
    a,_=original(Path('pack.json'),path)
    info=relocate(a,data,tok)
    r.write_json_exclusive(Path('move.json'),info)
    for rows,x in zip(plan,info,strict=True):
        reverse={j:i for i,j in enumerate(x['order'][:x['keep']])}
        for row in rows:row[:]=[reverse[j]for j in row]
    def changed(pack_path,tok_path):
        seq,c=original(pack_path,tok_path)
        assert relocate(seq,data,tok)==info
        return seq,c
    r.load_entries=changed
    pool.index=lambda k,p:(plan,starts,lengths)
    emit.main()
if __name__=='__main__':main()
