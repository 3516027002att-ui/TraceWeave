"""Evaluation side only. Word-offset alignment and official support replay."""
from collections import Counter, defaultdict
import re
from proofext_logic import oracle_atoms
from natrewrite_logic import words, split, STRONG_CUE, CUE, ATTRS,NAMES


def align(row,parts):
    segments=row.get('sentences',{})
    mappings=row.get('mappings',{})
    source={**row['triples'],**row['rules']}
    exact=' '.join(segments.values())==row['theory']
    aligned=words(' '.join(segments.values()))==words(row['theory'])
    valid=source.keys()==mappings.keys() and set(mappings.values())<=segments.keys()
    report=Counter(docs=1,raw_segments=len(parts),official_units=len(segments),origins=len(source),
                   keys_complete=int(source.keys()==mappings.keys()),
                   destinations_exact=int(set(mappings.values())==segments.keys()),
                   exact_surface=int(exact),aligned_word_sequence=int(aligned),valid=int(valid and aligned))
    loc=[]
    for i,p in enumerate(parts):
        loc.extend([i]*len(p.words))
    offset=0
    unit_spans={}
    bindings=defaultdict(set)
    unit2clauses=defaultdict(list)
    for key,u in mappings.items():
        unit2clauses[u].append(key)
    if not aligned:
        return {},{},report
    for name,s in segments.items():
        ws=words(s)
        ids=frozenset(loc[offset:offset+len(ws)])
        unit_spans[name]=ids
        report['unit_split']+=len(ids)>1
        report['semicolon_units']+=';' in s
        report['semicolon_and_split']+=';' in s and len(ids)>1
        report['contains_cue']+=bool(CUE.search(s))
        report['strong_cue']+=bool(STRONG_CUE.search(s))
        report['not_substring']+=s not in row['theory']
        report['many_to_one']+=len(unit2clauses[name])>1
        if not ids:
            valid=False
        for idx in ids:
            bindings[idx].add(name)
        offset+=len(ws)
    report['part_spans_two_units']=sum(len(units)>1 for units in bindings.values())
    report['valid']=int(valid)
    return (unit_spans if valid else {}), (dict(bindings) if valid else {}),report


def extract(row,units):
    official={}
    source={**row['triples'],**row['rules']}
    for key,v in source.items():
        group=row['mappings'].get(key)
        if group not in units:
            continue
        atoms=oracle_atoms(v['representation'])
        if not atoms or any(p!='is' or sign!='+' for _,p,_,sign in atoms):
            continue
        if key.startswith('triple') and len(atoms)==1:
            official[key]=(units[group],atoms[0][0].lower(),frozenset(),atoms[0][2])
        elif key.startswith('rule') and all(a[0] in ('someone','something') for a in atoms):
            official[key]=(units[group],None,frozenset(a[2] for a in atoms[:-1]),atoms[-1][2])
    return official


def references(q,official):
    supports=[]
    for proof in q.get('proofsWithIntermediates',()):
        keys=set(re.findall(r'(?:triple|rule)\d+',proof['representation']))
        if keys and keys<=official.keys():
            supports.append(frozenset(i for k in keys for i in official[k][0]))
    return set(supports)


def replay(official,kept,name):
    """Positive unary rules derived from official metadata. A source is enabled
    only if every overlapping raw part was retained. No language parser here.
    """
    known=set()
    rules=[]
    for ids,person,body,head in official.values():
        if not ids<=kept:
            continue
        if person is None:
            rules.append((body,head))
        elif person==name:
            known.add(head)
    while True:
        extra={h for c,h in rules if c<=known}-known
        if not extra:
            return known
        known.update(extra)


def parse_quality(graph,row,units,official):
    actual=defaultdict(set)
    for key,(idx,s,body,head) in official.items():
        actual[idx].add((s,body,head))
    proposed=defaultdict(set)
    for group,(kind,key,props) in zip(graph.groups,graph.units):
        idx=frozenset(group)
        if kind=='fact':
            proposed[idx].update((key,frozenset(),h) for h in props)
        elif kind=='rule':
            proposed[idx].add((None,props,key))
    scores=Counter(groups_predicted=len(graph.groups),groups_official=len(units),
                   fully_aligned_groups=sum(frozenset(g) in actual for g in graph.groups))
    for category in ('facts','rules'):
        observed={(i,a) for i,items in proposed.items() for a in items if (a[0] is None)==(category=='rules')}
        target={(i,a) for i,items in actual.items() for a in items if (a[0] is None)==(category=='rules')}
        scores[category+'_predicted']=len(observed)
        scores[category+'_reference']=len(target)
        scores[category+'_correct']=len(target&observed)
    return scores

