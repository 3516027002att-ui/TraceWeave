"""ProofWriter OWA controlled-English parser and exact streaming deduction.
No model, dataset metadata, supporting IDs, question labels or proofs are used.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
import re

# A rule uses a single variable shared by pronouns. Explicit '-' is a positive
# literal over a signed relation in Datalog, not failure of its '+' counterpart.
VARS = {'something', 'someone'}
SUBJ = r'(?:the [a-z]+(?: eagle)?|[A-Za-z]+)'
PREDICATE = re.compile(
    rf'(?P<subj>{SUBJ}) (?:(?:is|are) (?P<neg>not )?(?P<prop>[a-z]+)'
    r'|(?P<aux>do(?:es)? (?:not )?)?(?P<verb>needs?|visits?|sees?|chases?|eats?|likes?|helps?) the (?P<obj>[a-z ]+))', re.I)
GENERIC = re.compile(r'(?:all )?([a-z]+(?:, [a-z]+)?) (people|things) are (not )?([a-z]+)', re.I)
SENTENCE = re.compile(r'[^.]+\.')
ATOM = re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)')


def parse_atom(piece, fallback=None):
    m = PREDICATE.fullmatch(piece)
    if not m:
        if not fallback or not re.fullmatch(r'(?:not )?[a-z]+', piece):
            raise ValueError(piece)
        return fallback, 'is', piece.split()[-1], '-' if ' ' in piece else '+'
    s = m['subj']
    subject = (s[4:].lower() if s.lower().startswith('the ') else
               {'it': 'something', 'they': 'someone'}.get(s, s))
    if m['prop']:
        return subject, 'is', m['prop'], '-' if m['neg'] else '+'
    return subject, m['verb'].removesuffix('s') + 's', m['obj'], '-' if 'not' in (m['aux'] or '') else '+'


def parse_sentence(text):
    assert text.endswith('.')
    text = text[:-1]
    if text.startswith('If '):
        before, after = text[3:].split(' then ')
        body = []
        for part in before.split(' and '):
            body.append(parse_atom(part, body[0][0] if body else None))
        return tuple(body), parse_atom(after)
    if m := GENERIC.fullmatch(text):
        var = 'someone' if m[2] == 'people' else 'something'
        body = tuple((var, 'is', prop, '+') for prop in m[1].lower().split(', '))
        return body, (var, 'is', m[4], '-' if m[3] else '+')
    return (), parse_atom(text)


def parse_theory(text):
    clauses = {}
    spans = {}
    facts = rules = 0
    for m in SENTENCE.finditer(text):
        lo, hi = m.start(), m.end()
        if text[lo] == ' ':
            lo += 1
        body, head = parse_sentence(text[lo:hi])
        if body:
            rules += 1
            key = 'rule' + str(rules)
        else:
            facts += 1
            key = 'triple' + str(facts)
        spans[key] = (lo, hi)
        clauses[key] = (body, head)
    if ' '.join(text[lo:hi] for lo, hi in spans.values()) != text:
        raise ValueError('unsupported segmentation')
    return clauses, spans


def dual(a):
    return (*a[:3], '-' if a[-1] == '+' else '+')


def domain_of(clauses):
    domain = set()
    for body, head in clauses.values():
        for s, p, o, _ in (*body, head):
            if s not in VARS:
                domain.add(s)
            if p != 'is':
                domain.add(o)
    return tuple(sorted(domain))


def bind(a, entity):
    return (entity, *a[1:]) if a[0] in VARS else a


@dataclass(frozen=True, slots=True)
class Edge:
    key: str
    body: tuple
    head: tuple
    binding: str | None


def instances(key, body, head, domain):
    variables = {a[0] for a in body if a[0] in VARS}
    assert len(variables) <= 1 and (head[0] not in VARS or head[0] in variables)
    for s in domain if variables else (None,):
        yield Edge(key, tuple(bind(a, s) for a in body), bind(head, s), s)


def answer(depths, a):
    x, y = a in depths, dual(a) in depths
    return 'Conflict' if x and y else True if x else False if y else 'Unknown'


def reconstruct(reasons, goal):
    """Canonical acyclic proof DAG reachable from one signed goal."""
    pending = [goal]
    support, nodes, mids = set(), set(), set()
    while pending:
        a = pending.pop()
        if a in nodes:
            continue
        nodes.add(a)
        e = reasons[a]
        support.add(e.key)
        if e.body:
            mids.add(a)
            pending.extend(e.body)
    return frozenset(support), frozenset(mids)


def compile_full(clauses):
    domain = domain_of(clauses)
    facts, uses, missing, edges = {}, defaultdict(list), [], []
    for key, (body, head) in clauses.items():
        if not body:
            facts.setdefault(head, Edge(key, (), head, None))
            continue
        for e in instances(key, body, head, domain):
            for a in e.body:
                uses[a].append(len(edges))
            edges.append(e)
            missing.append(len(e.body))
    return facts, uses, missing, edges


def close_full(compiled):
    """Indexed forward closure. Each satisfied antecedent occurrence wakes once."""
    facts, uses, need, edges = compiled
    missing = list(need)
    depths = dict.fromkeys(facts, 0)
    reasons = dict(facts)
    pending = deque(facts)
    checks = 0
    while pending:
        a = pending.popleft()
        for i in uses.get(a, ()):
            checks += 1
            missing[i] -= 1
            if not missing[i]:
                e = edges[i]
                if e.head not in depths:
                    depths[e.head] = depths[a] + 1
                    reasons[e.head] = e
                    pending.append(e.head)
    return depths, reasons, checks


def compile_lazy(clauses):
    """Index each template once. No full grounding here."""
    facts = {}
    indexed = defaultdict(list)
    for key, (body, head) in clauses.items():
        if body:
            index = (None, *head[1:]) if head[0] in VARS else head
            indexed[index].append((key, body, head))
        else:
            facts.setdefault(head, Edge(key, (), head, None))
    return facts, indexed, domain_of(clauses)


class Demand:
    """Freeze the completed dependency cone of earlier questions in one theory.
    A cycle of new nodes is solved by its least fixed point, never by negation
    as failure. Already completed nodes cannot depend on an unexpanded node.
    """
    def __init__(self, compiled):
        self.facts, self.indexed, self.domain = compiled
        self.closed = set()
        self.depths = {}
        self.reasons = {}
        self.n_edges = self.n_inputs = self.n_wakes = self.n_facts = 0
        self.n_reads = self.n_reused = 0

    def expand(self, goal):
        goals = [goal, dual(goal)]
        uses = defaultdict(list)
        edges, counts, max_depths, active = [], [], [], []
        while goals:
            target = goals.pop()
            self.n_reads += 1
            if target in self.closed:
                self.n_reused += 1
                continue
            self.closed.add(target)
            if (fact := self.facts.get(target)) is not None:
                # A direct fact has minimum depth 0, so its producers can be skipped.
                self.depths[target] = 0
                self.reasons[target] = fact
                self.n_facts += 1
                continue
            generic = (None, *target[1:])
            for pattern in (target, generic):
                for key, body, head in self.indexed.get(pattern, ()):
                    pool = (target[0],) if head[0] in VARS else self.domain
                    for e in instances(key, body, head, pool):
                        assert target == e.head
                        self.n_edges += 1
                        self.n_inputs += len(e.body)
                        count = maximum = 0
                        for a in e.body:
                            if a in self.depths:
                                maximum = max(maximum, self.depths[a])
                            else:
                                count += 1
                                uses[a].append(len(edges))
                                goals.append(a)
                        if not count:
                            active.append((maximum + 1, len(edges)))
                        counts.append(count)
                        max_depths.append(maximum)
                        edges.append(e)
        # New facts could have been discovered as dependencies after a rule was
        # indexed. Release their waiting edges before the depth-ordered agenda.
        def release(atom, depth):
            for i in uses.get(atom, ()):
                self.n_wakes += 1
                counts[i] -= 1
                if depth > max_depths[i]:
                    max_depths[i] = depth
                if not counts[i]:
                    heappush(active, (max_depths[i] + 1, i))

        from heapq import heapify, heappush, heappop
        heapify(active)
        for a in uses:
            if a in self.depths:
                release(a, self.depths[a])
        while active:
            d, i = heappop(active)
            e = edges[i]
            if e.head not in self.depths:
                self.depths[e.head] = d
                self.reasons[e.head] = e
                release(e.head, d)
        return answer(self.depths, goal)


def oracle_atoms(text):
    """Evaluation only. Never call from parser, compilation or inference."""
    return tuple((s, p, o, '-' if v == '~' else v) for s, p, o, v in ATOM.findall(text))

