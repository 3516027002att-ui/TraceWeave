"""Single-variable OWA controlled English, signed certificates and routing.

All inputs are parsed clauses and successive signed query atoms. No gold data.
A certificate is an immutable depth, source set and intermediate-node set.
"""
from collections import defaultdict
from proofext_logic import dual, compile_full, close_full

VAR = {'someone', 'something'}


def bound(atom, subject):
    if atom[0] in VAR:
        return (subject,*atom[1:])
    return atom


def fact_index(clauses):
    return {head:(0,key,()) for key,(body,head) in clauses.items() if not body}


def prove(reasons, atom, certs):
    """Share subproofs on demand across returned certificates. Cache by signed atom."""
    if atom in certs:
        return certs[atom]
    d, key, body = reasons[atom]
    sources = frozenset([key])
    mids = frozenset([atom]) if body else frozenset()
    for a in body:
        _, s, m = prove(reasons, a, certs)
        sources |= s
        mids |= m
    ans = d, sources, mids
    certs[atom] = ans
    return ans


def compile_anchor(clauses):
    """Each rule stores only one trigger. A variable premise binds the entity.
    At most two premises per rule in this controlled language.
    """
    facts = {}
    fixed, generic = defaultdict(list), defaultdict(list)
    for key,(body,head) in clauses.items():
        if not body:
            facts[head] = (0,key,())
            continue
        first = body[0]
        other = body[1] if len(body)==2 else None
        if other and other[0] in VAR and first[0] not in VAR:
            first, other = other, first
        if first[0] in VAR:
            generic[first[1:]].append((key,other,head))
        else:
            fixed[first].append((key,other,head))
    return facts, fixed, generic


def forward(components):
    """Linear event dispatch, one template lookup per settled signed atom.
    A pending guard is keyed by the grounded second atom. FIFO settlement
    ensures a newly released rule has minimum depth 1 + max of its parents.
    """
    facts, fixed, generic = components
    proof = dict(facts)
    settled = set()
    pending = defaultdict(list)
    queue = list(facts)
    anchors = guards = waiting = released = 0
    for atom in queue:
        d = proof[atom][0] + 1
        settled.add(atom)
        for key, first, target in pending.pop(atom, ()):
            released += 1
            if target not in proof:
                proof[target] = (d,key,(first,atom))
                queue.append(target)
        for templates in (fixed.get(atom,()),generic.get(atom[1:],())):
            for key, second, head in templates:
                anchors += 1
                target = bound(head, atom[0])
                if target in proof:
                    continue
                if second:
                    guards += 1
                    condition = bound(second, atom[0])
                    if condition not in settled:
                        pending[condition].append((key,atom,target))
                        waiting += 1
                        continue
                    body = (atom,condition)
                else:
                    body = (atom,)
                proof[target] = (d,key,body)
                queue.append(target)
    return proof, (len(queue),anchors,guards,waiting,released)


def compile_sparse(clauses):
    """Head index and active entity domain. Build no ground rule set."""
    facts, fixed, generic = {}, defaultdict(list), defaultdict(list)
    need_domain = False
    for key,(body,head) in clauses.items():
        if not body:
            facts[head] = (0,key,())
        elif head[0] in VAR:
            generic[head[1:]].append((key,body))
        else:
            has_var = body[0][0] in VAR or len(body)==2 and body[1][0] in VAR
            need_domain |= has_var
            fixed[head].append((key,body,has_var))
    domain = ()
    if need_domain:
        entities = set()
        for body,head in clauses.values():
            for s,p,o,_ in (*body,head):
                if s not in VAR:
                    entities.add(s)
                if p!='is':
                    entities.add(o)
        domain = tuple(sorted(entities))
    return facts, fixed, generic, domain


class Lazy:
    """Saturate only fresh dependency cones. A returned completed cone is final.
    A capped call can return False, at which point the whole state is discarded.
    """
    __slots__ = ('proof','fixed','generic','domain','seen','checks','edges','charges','reads')
    def __init__(self, components):
        facts, self.fixed, self.generic, self.domain = components
        self.proof = dict(facts)
        self.seen = set()
        self.checks = self.edges = self.charges = self.reads = 0

    def expand(self, roots, budget=None):
        proof, seen = self.proof, self.seen
        pending = []
        while roots:
            target = roots.pop()
            self.reads += 1
            if target in seen:
                continue
            # B buys the full closure instead of performing the B-th fresh expansion.
            if budget is not None and self.charges+1>=budget:
                return False
            self.charges += 1
            seen.add(target)
            if target in proof:
                continue
            for key,body in self.generic.get(target[1:],()):
                a = bound(body[0],target[0])
                b = bound(body[1],target[0]) if len(body)==2 else None
                pending.append((target,key,a,b))
                roots.append(a)
                if b:
                    roots.append(b)
            for key,body,has_var in self.fixed.get(target,()):
                for s in self.domain if has_var else (None,):
                    a = bound(body[0],s)
                    b = bound(body[1],s) if len(body)==2 else None
                    pending.append((target,key,a,b))
                    roots.append(a)
                    if b:
                        roots.append(b)
        # Positive signed Horn clauses. Relax depths to a least fixed point.
        # Old completed nodes never depend on a fresh unconsidered antecedent.
        self.edges += len(pending)
        changed = True
        while changed and pending:
            self.checks += len(pending)
            changed = False
            for target,key,a,b in reversed(pending):
                if a not in proof or (b and b not in proof):
                    continue
                d = 1 + (max(proof[a][0],proof[b][0]) if b else proof[a][0])
                if target not in proof or d<proof[target][0]:
                    proof[target] = (d,key,(a,b) if b else (a,))
                    changed = True
        return True


def pair(proof, a, opposite, certs):
    return (prove(proof,a,certs) if a in proof else None,
            prove(proof,opposite,certs) if opposite in proof else None)


def deliver(memo, a, opposite, result):
    memo[a] = result
    memo[opposite] = (result[1],result[0])


def run(clauses, requests, method, param=0):
    """Return certificates in request order and explicit operation counters.

    Known batches may inspect the whole request list at entry. Online methods
    only use a for-loop, the current query and caches from earlier requests.
    """
    answers, memo, certs = [], {}, {}
    preselected = switched = 0
    lazy = None
    n_ground = 0
    fstats = (0,0,0,0,0)
    aggregate = [0,0,0,0]
    proof = None
    if method in ('batch_union','batch_route','batch_cap'):
        unique = {}
        for a in requests:
            if a not in unique:
                opposite = dual(a)
                unique[a] = opposite
                unique[opposite] = a
        if ((method=='batch_route' and len(unique)//2 >= param)
                or (method=='batch_cap' and len(unique)>=param)):
            preselected = 1
            proof, fstats = forward(compile_anchor(clauses))
        else:
            lazy = Lazy(compile_sparse(clauses))
            ok = lazy.expand(list(unique),param if method=='batch_cap' else None)
            if not ok:
                switched = 1
                proof, fstats = forward(compile_anchor(clauses))
            else:
                proof = lazy.proof
    elif method=='ground':
        index = compile_full(clauses)
        n_ground = len(index[-1])
        d, reasons, _ = close_full(index)
        proof = {a:(d[a],e.key,e.body) for a,e in reasons.items()}
    elif method=='anchor':
        proof, fstats = forward(compile_anchor(clauses))
    elif method=='independent':
        shared_index = compile_sparse(clauses)
    elif method in ('online_union','online_cap'):
        lazy = Lazy(compile_sparse(clauses))
    else:
        raise ValueError(method)
    for a in requests:
        if a in memo:
            answers.append(memo[a])
            continue
        opposite = dual(a)
        if method=='independent':
            current = Lazy(shared_index)
            current.expand([a,opposite])
            proof = current.proof
            aggregate[0] += current.charges
            aggregate[1] += current.edges
            aggregate[2] += current.checks
            aggregate[3] += current.reads
        elif proof is None:
            if not lazy.expand([a,opposite],param if method=='online_cap' else None):
                switched = 1
                proof, fstats = forward(compile_anchor(clauses))
                # Old proofs may have other equally short witnesses. Avoid splicing
                # their subproofs into the new closure; prior delivered pairs stand.
                certs = {}
        result = pair(proof if proof is not None else lazy.proof,a,opposite,certs)
        deliver(memo,a,opposite,result)
        answers.append(result)
    if lazy is not None:
        aggregate = (lazy.charges,lazy.edges,lazy.checks,lazy.reads)
    return answers, (len(memo)//2, preselected, switched, n_ground, *aggregate, *fstats)


NAMES = ('distinct','preselected','switched','ground_instances','expanded','lazy_instances',
         'relaxations','pops','settled','anchor_bindings','guard_tests','guard_waits','guard_releases')

