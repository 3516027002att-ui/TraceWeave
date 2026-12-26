"""Use the same graph and native workers in a separate supplemental release."""
import graphs as g,observations as o
from graphs import *
Z=X/'extra';CACHE=o.ROOT/'extra'
def charter():
    g.check_ref()
    assert read(Z/'source_lock.json')['source']==sha(Z/'sources.json')
    assert not {z['doi']for z in read(Z/'sources.json').values()}&{v['doi']for v in read(X/'sources.json').values()}
    return {p.name:sha(p)for p in [X/n for n in ('pre.json','design.md','extension.md','observations.py','extra_job.py','extend_sources.py','source_lock.json')]+[Z/'sources.json',Z/'fetch_spec.json']}
# Keep the primary source files and graph identity distinct.
def check():
    assert read(Z/'pre.json')['pins']==charter()
def plan(t):
    check();assert t in ['joint','numeric']
    p=Z/t;z=read(p/('input.json'if t=='numeric'else 'plan.json'))
    assert z['graph']==sha(p/'private.json')and z['pre']==sha(Z/'pre.json') and z['source']==sha(Z/'source_lock.json')
    assert not set(z['order'])&set(o.plan_main(t)['order'])
    return z
def build(t,write):
    # Reuse the scoring-side constructor with local sources and output target.
    import types
    env={**vars(g),'X':Z,'check_ref':check}
    run=types.FunctionType(g.run.__code__,env)
    run(t,write)
def instrument():
    import types
    if not hasattr(o,'plan_main'):o.plan_main=o.plan
    o.plan=plan;o.X=Z;o.ROOT=CACHE
    # o.plan_main references o.X at call time, so bind the original primary paths.
    o.plan_main=types.FunctionType(o.plan_main.__code__,{**vars(o),'X':X})
if __name__=='__main__':
    assert __debug__
    op=sys.argv[1]
    if op=='pin':put(Z/'pre.json',dict(utc=now(),pins=charter()))
    elif op in ('build','rebuild'):build(sys.argv[2],op=='build')
    else:
        instrument()
        o.job(sys.argv[2],op,sys.argv[3]if len(sys.argv)>3 else '')
