"""Exploratory grammar adaptation after every birds-electricity input failed parsing.
Original scripts and first-run data remain immutable. No new inference operators.
"""
import confirm_main as m
import confirm_aggregate as agg
import proofext_logic as base
from collections import Counter
from pathlib import Path
import re,json,sys,random,datetime
a=m.a
f=m.f
DIR=a.BASE
LOCK=DIR/'confirm_transfer_lock.json'
OUT=DIR/'confirm_transfer_results.json'
TRACE=DIR/'confirm_transfer_trace.jsonl'
KIND='birds-electricity'
OLD_CANDIDATES=f.candidates
subject=r'(?P<subject>the [a-z]+(?: [a-z]+)?|[A-Za-z]+)'
attribute=re.compile(subject+r' (?:is|are) (?P<neg>not )?(?P<word>(?:an? )?[a-z]+)',re.I)
binary=re.compile(subject+r' (?P<verb>has|includes|runs through|does (?:not )?(?:have|include|run through)) the (?P<object>[a-z ]+)',re.I)
modal=re.compile(subject+r' (?P<modal>can|cannot) fly',re.I)
def canonical(s):
    if s.lower().startswith('the '):return s[4:].lower()
    if s=='they':return 'someone'
    return s
def atom(s,fallback=None):
    if v:=attribute.fullmatch(s):
        return canonical(v['subject']),'is',v['word'],'-' if v['neg'] else '+'
    if v:=binary.fullmatch(s):
        p=v['verb'].removeprefix('does ').removeprefix('not ')
        p={'have':'has','include':'includes','run through':'runs through'}.get(p,p)
        return canonical(v['subject']),p,v['object'],'-' if ' not ' in v['verb'] else '+'
    if v:=modal.fullmatch(s):
        # A single capability predicate distinct from physical 'is flying'.
        return canonical(v['subject']),'is','able-to-fly','-' if v['modal']=='cannot' else '+'
    if fallback and re.fullmatch(r'(?:not )?[a-z]+',s):
        return fallback,'is',s.split()[-1],'-' if ' ' in s else '+'
    raise ValueError(s)
def sentence(text):
    assert text.endswith('.')
    stem=text[:-1]
    if not stem.startswith('If '):return (),atom(stem)
    body,head=stem[3:].split(' then ')
    terms=[]
    for term in body.split(' and '):terms.append(atom(term,terms[0][0] if terms else None))
    return tuple(terms),atom(head)
def candidates(text,clauses,spans,enc):
    # The native edit library accepts negative lexical verbs with separate not,
    # and is/are attributes. can/cannot are outside this one-token grammar.
    def slot(term):
        return (term[0],'modal','fly','+') if term[2]=='able-to-fly' else term
    dummy={k:(tuple(slot(i) for i in body),slot(h)) for k,(body,h) in clauses.items()}
    actions,exclude=OLD_CANDIDATES(text,dummy,spans,enc)
    excluded=sum(t[2]=='able-to-fly' for b,h in clauses.values() for t in b+(h,))
    exclude['affirmative_lexical_verbs']-=excluded
    exclude['modal_fly']=excluded
    return actions,exclude
def adapt():
    # A separate interpreter, scoped bindings for the same frozen benchmark harness.
    base.parse_sentence=sentence
    f.parse_sentence=sentence
    f.candidates=candidates

def config():
    orig=json.loads(m.OUT.read_text(encoding='utf8'))
    assert orig['lock']==a.digest(m.LOCK)
    assert json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']==m.config()
    return dict(scope='Exploratory re-test after seeing all distinct source clauses and question wordings. Frozen first attempt 0/140 parsed remains unchanged. Extend attribute articles, 2-word subjects, has/includes/runs through, modal can fly and cannot fly as its own predicate. Exclude modal signs without a space-separated native not. All other methods and metrics unchanged, same caps, same independent checks.',
        orig=a.digest(m.OUT),lock=a.digest(m.LOCK),transfer=a.digest(Path(__file__)),aggregate=a.digest(DIR/'confirm_aggregate.py'),
        raw=orig['datasets'][KIND]['source'],seed=m.SEED)
def run():
    assert json.loads(LOCK.read_text(encoding='utf8'))['protocol']==config()
    m.guard()
    source=m.data
    t=m.now()
    prior=source.excluded()
    with m.TRACE.open(encoding='utf8') as file:
        for line in file:prior.add(json.loads(line)['hash'])
    print('prior',len(prior),m.guard())
    adapt()
    tok=m.tokenizers.Tokenizer.from_file(str(a.TOKEN))
    print('loaded',m.guard())
    with TRACE.open('w',encoding='utf8',newline='\n') as stream:
        result=m.run_set(KIND,tok,prior,stream,random.Random(m.SEED))
    assert result['source']==config()['raw']
    print(result['counts'],result['errors'],result['failures'][:4],result['scope'])
    report=dict(lock=a.digest(LOCK),dataset=result,trace=a.digest(TRACE),peak=a.mem())
    for scope,y in result['scope'].items():
        if not y.get('finished'):continue
        with TRACE.open(encoding='utf8') as stream:
            summary=agg.summarize((row['id'],row['scopes'][scope]) for line in stream
                                  if scope in (row:=json.loads(line))['scopes'])
        report[scope]=summary
        print(scope,summary['totals'])
        for sched,vals in summary['times'].items():
            print(sched,{arm:round(v['ns']/1e6,3) for arm,v in vals.items()})
    report['seconds']=(m.now()-t)/1e9
    a.write(OUT,report)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        a.write(LOCK,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=config()))
        print(a.digest(LOCK))
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
