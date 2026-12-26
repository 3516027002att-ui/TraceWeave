"""Accuracy accounting for native sign edits. Includes counterexamples."""
from collections import Counter,defaultdict
import flipworld_logic as f
def classify(a,b):
    if a==b:return 'unchanged'
    if b==3:return 'conflict'
    if b==0:return 'loss'
    if a==0:return 'gain'
    return 'reversal'

def example(d,qid,clauses,spans,questions,changes,w,base,after,drop,single):
    target=questions[qid]
    t=d['theory']
    alt,_=f.edit(t,[f.NOT]*(max(c.pos for c in changes)+1),changes,w)
    new,sp2=f.parse_theory(alt)
    return dict(doc=d['id'],qid=qid,query=d['questions'][qid]['question'],original=f.STATE[base],edited=f.STATE[after],
                dropped=f.STATE[drop],single_states=[f.STATE[x] for x in single],
                edits=[dict(slot=changes[i].export(),before=t[slice(*spans[changes[i].source])],
                            after=alt[slice(*sp2[changes[i].source])]) for i in w],
                old_proofs=f.explain(clauses,target,t,spans),new_proofs=f.explain(new,target,alt,sp2))

def summarize(stats,examples,doc,cls,spans,q,cs,ws,rows,dropped):
    stats['docs']['queries']+=len(rows)
    stats['docs']['distinct_unsigned_goals']+=len({x[:3] for x in q.values()})
    for idx,(w,row) in enumerate(zip(ws,zip(*rows))):
        if idx==0:continue
        stats['worlds'+str(len(w))]['total']+=1
        stats['worlds'+str(len(w))]['any_change']+=any(x!=r[0] for x,r in zip(row,rows))
    tags=[None]
    for w in ws[1:]:
        s='single' if len(w)==1 else 'pair'
        role='+'.join(sorted(cs[x].role for x in w))
        kinds='+'.join(sorted(('del' if cs[x].delete else 'ins') for x in w))
        shared=len(w)==2 and cs[w[0]].source==cs[w[1]].source
        tags.append((s,role,kinds,shared))
    for qid,states,control in zip(q,rows,dropped):
        a=states[0]
        assert a<3 and control[0]==a
        anysingle=False
        anyjoint=False
        for i,(b,d) in enumerate(zip(states,control)):
            if not i:continue
            w=ws[i]
            s,role,kinds,shared=tags[i]
            assert d in (a,0)
            t=stats[s]
            t['tested']+=1
            t['transition_'+f.STATE[a]+f.STATE[b]]+=1
            t['control_exact_state']+=int(b==d)
            t['control_false_change']+=int(a==b and a!=d)
            t['control_missed_change']+=int(a!=b and a==d)
            t['both_changed_wrong_state']+=int(a!=b and a!=d and d!=b)
            t['control_predict_change']+=int(a!=d)
            reason=classify(a,b)
            t[reason]+=1
            stats['role_'+role][reason]+=1
            stats['op_'+kinds][reason]+=1
            if shared:stats['same_source'][reason]+=1
            if s=='pair' and states[w[0]+1]==a and states[w[1]+1]==a:t['neither_single_changes']+=1
            if a==b:continue
            t['changed']+=1
            labels=[]
            single=[states[x+1] for x in w]
            if s=='single':
                anysingle=True
                labels.append(reason)
                labels.append('single_'+role+'_'+reason)
            elif all(x==a for x in single):
                anyjoint=True
                t['joint_only']+=1
                t['joint_only_'+reason]+=1
                if shared:t['joint_only_same_source']+=1
                labels.append('joint_'+reason)
                labels.append('joint_'+role+'_'+reason)
                if shared:labels.append('joint_same_source')
            if a==d:labels.append(s+'_missed_'+reason)
            for key in labels:
                if key not in examples:
                    examples[key]=example(doc,qid,cls,spans,q,cs,w,a,b,d,single)
        stats['docs']['queries_any_single_effect']+=anysingle
        stats['docs']['queries_any_joint_only']+=anyjoint
        stats['docs']['queries_joint_but_no_single_anywhere']+=(anyjoint and not anysingle)
