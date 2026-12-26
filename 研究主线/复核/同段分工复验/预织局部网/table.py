"""Export the fixed screen with one column per task and recoverable errors. No model or labels for the reader."""
from pathlib import Path
import json,csv,sys,io
B=Path(__file__).resolve().parent
def get(name):return json.loads((B/name).read_bytes())
def table():
    result=get('results.json')
    coverage=get('coverage.json')['out']
    diag=get('bias.json')['detail']
    lines=io.StringIO(newline='')
    t=csv.writer(lines,delimiter='\t',lineterminator='\n')
    t.writerow(['model','method','task','n','forward','reverse','both','changed_answer','abstain_of_2n','theme_both','role_given_theme_both',
        'later_both_of_2','flip_pairs_of_4','top2_both','worst_rank','text_plus_second','mean_of_orders','same_slot_of_n',
        'missed_when_both_required','changed_at_1e-6'])
    codes=[q['label']for q in get('judge.lock.json')['labels'][:28]]
    for k,block in result.items():
        for name,score in block.items():
            for group in 'RMF':
                a=score['stats'][group]
                v=coverage[k][name]['groups'][group]
                w=diag[k]['score'][name][group]
                misses=sorted(c for c in codes if c[0]==group and score['cases'][c]['got']!=[score['cases'][c]['target']]*2)
                assert a['n']-len(misses)==a['both']==w['both']
                assert sum(w['slots'])==2*a['n']
                t.writerow([k,name,group,*[a[f]for f in ('n','forward','reverse','both','flip','reject','theme','constrained')],
                    a.get('p50',''),a.get('paired',''),len(v['kept2']),v['all'][1],len(v['hybrid']),w['averaged'],w['same_slot'],
                    ' '.join(misses),' '.join(q for q in score['changes']if q[0]==group)])
    text=lines.getvalue()
    assert len(text.splitlines())==1+(21*4+4)*3
    return text
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    data=table()
    path=B/'matrix.tsv'
    if sys.argv[1]=='write':
        with path.open('x',encoding='utf-8-sig',newline='')as f:f.write(data)
    assert path.read_text(encoding='utf-8-sig')==data
    print('verified rows',len(data.splitlines())-1)
