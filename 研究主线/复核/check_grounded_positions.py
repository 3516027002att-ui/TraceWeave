"""检查先定原词的用处，再辨认所填内容的共同取证条件。
python -B -X utf8 check_grounded_positions.py [梁文.html tokenizer.json]
使用已读的《敬业与乐业》定版，在末句做有限改写。无模型前向。
"""

from itertools import product
from pathlib import Path
from sys import argv
from typing import NamedTuple

from check_named_effect import minimal, token_span
from check_role_transport import frames
from check_use_bundles import subsets


class Record(NamedTuple):
    text: str
    tokens: tuple
    roles: dict
    answers: dict
    names: tuple
    nouns: tuple
    signs: tuple


class Alternative(NamedTuple):
    data: frozenset  # 相对原文，全体可观察位置的变化
    moved: bool  # 一组固定地址里有一个工作发生变化，含已不再是填词
    changed: frozenset  # 发生变化的回答


def diff(x, y, positions):
    return Alternative(
        frozenset(i for i in positions if x.tokens[i] != y.tokens[i]),
        any(y.roles.get(i) != z for i, z in x.roles.items()),
        frozenset(q for q, a in x.answers.items() if y.answers[q] != a),
    )


def direct(s, role, rows, before):
    """按文字定义直接逐项检查。允许改名的同答行只影响预先识别。"""
    selected = frozenset(role) | s
    if before and any(y.moved and not s & y.data for y in rows):
        return False
    wrong = [y for y in rows if y.changed]
    if any(not selected & y.data for y in wrong):
        return False
    for i, q in role.items():
        lost = [y for y in wrong if not (selected - {i}) & y.data]
        if not lost or any(q not in y.changed for y in lost):
            return False
    return True


def constraints(k, role, rows, before=True):
    forced = set()
    private = {i: set() for i in role}
    for d, moved, changed in rows:
        ctx, hit = d & k, d & role.keys()
        if before and moved:
            forced.add(ctx)
        if not changed:
            continue
        if not hit:
            forced.add(ctx)
        if len(hit) == 1:
            (i,) = hit
            if role[i] in changed:
                private[i].add(ctx)
            else:
                forced.add(ctx)
    return minimal(forced), {i: minimal(f) for i, f in private.items()}


def solve(k, role, rows, before=True):
    assert role and not k & role.keys()
    rows = tuple(rows)
    b, w = constraints(k, role, rows, before)
    witnesses = set()
    for selected in product(*w.values()):
        u = frozenset().union(*selected)
        if not any(edge <= u for edge in b):
            witnesses.add(k - u)
    direct_sets = {s for s in subsets(k) if direct(s, role, rows, before)}
    assert bool(witnesses) == bool(direct_sets)
    assert witnesses <= direct_sets
    assert all(any(s <= t for t in witnesses) for s in direct_sets)
    # 先取所有按包含极小的定位和保答集，再核私有见证。删上下文不能丢掉已有见证。
    first = minimal({s for s in subsets(k) if all(s & e for e in b)})
    answers = {s for s in first if all(any(not s & e for e in ws) for ws in w.values())}
    assert minimal(direct_sets) == answers
    return answers, b, w


def local():
    def row(d, move, c):
        return Alternative(frozenset(d), move, frozenset(c))

    k = frozenset("ab")
    role = {"i": "J", "j": "L"}
    # 每个位置各有一种周边能作证。两个都要时，唯一共同见证会放过一次同答换位。
    rows = [row("ia", False, "J"), row("jb", False, "L"), row("ab", True, "")]
    assert solve(k, role, rows)[0] == set()
    assert solve(k, role, rows, False)[0] == {frozenset()}
    for s, i in (("a", "j"), ("b", "i")):
        assert solve(k, {i: role[i]}, rows)[0] == {frozenset(s)}
    # 保住两项时，一处见证若只改变另一项，须另加一处排除它。
    rows = [row("i", False, "J"), row("j", False, "L"), row("ia", False, "L")]
    assert solve(k, role, rows)[0] == {frozenset("a")}
    # 一份看不见任何文字差异的同答换位与一份空差异异答，都阻止确定归属。
    for new in (row("", True, ""), row("", False, "J")):
        assert not solve(k, role, [*rows, new])[0]
    print("共同定位与分别取证、同答错位、异答无差异通过")


def records(ps, tk):
    ((j, p, q),) = frames(ps)
    subjects = (p[0], q[0])
    objects = (p[1], q[1])
    assert (j, subjects, objects) == (9, ("敬業", "樂業"), ("責任心", "趣味"))
    before = ps[j][: p[2] - len(p[0])]
    after = ps[j][q[3] + len(q[1]) :]
    signs = ("即是", "不是")
    # 生成与读取分开。此处先用已知模板给各个填入位置定真值，只核这个定义域。
    out = []
    for L, R, x, y, a, b in product(subjects, subjects, objects, objects, signs, signs):
        text = L + a + x + "，" + R + b + y
        s = before + text + after
        t = tk.encode(s, add_special_tokens=False)
        roles = {}
        for subject, op, k in (
            (L, a, len(before + L)),
            (R, b, len(before + L + a + x + "，" + R)),
        ):
            m, n = token_span(tk, s, k, k + len(op))
            assert m + 1 == n and t.offsets[m] == (k, k + len(op))
            roles[m] = subject
        result = {
            z: tuple(v for key, v in [(L, a), (R, b)] if key == z) for z in subjects
        }
        out.append(Record(text, tuple(t.ids), roles, result, (L, R), (x, y), (a, b)))
    assert len({v.tokens for v in out}) == 64
    assert {len(v.tokens) for v in out} == {72, 73, 74}
    return out


def display(f):
    return sorted([sorted(s) for s in f], key=lambda s: (len(s), s))


def test_addresses(out):
    small = [x for x in out if len(set(x.names)) == len(set(x.nouns)) == 2]
    assert len(small) == 16
    scope = frozenset(range(45, 55))
    for text, later in (
        ("敬業即是責任心，樂業即是趣味", 51),
        ("樂業即是趣味，敬業即是責任心", 50),
    ):
        (x,) = [t for t in small if t.text == text]
        core = frozenset(x.roles)
        for label, pool in (
            ("原16", small),
            ("准重复题目", [y for y in out if len(set(y.nouns)) == 2]),
            ("准重复说明", [y for y in out if len(set(y.names)) == 2]),
            ("双端均放宽", out),
            ("肯否始终相同", [y for y in small if y.signs[0] == y.signs[1]]),
        ):
            rows = [diff(x, y, scope) for y in pool]
            other = frozenset().union(*(y.roles for y in pool)) - core
            assert len(other) == 1
            prev, _, _ = solve(scope - core, x.roles, rows, False)
            full, _, _ = solve(scope - core, x.roles, rows)
            clean, blocks, w = solve(scope - core - other, x.roles, rows)
            assert clean == {s for s in full if not other & s}
            if label == "原16":
                assert display(prev) == [[45], [later]]
                assert len(full) == 6 and len(clean) == 5
                assert display(full)[0] == [later]
                assert all(all(not y.moved or s & y.data for y in rows) for s in clean)
                assert display(blocks) == [[45, later], [48, 49, 50, 51, 54]]
                assert any(y.moved and not y.changed and 45 not in y.data for y in rows)
                print(
                    "可看除当前两处外的字段", display(full), "最小冲突", display(blocks)
                )
                print(
                    "只换说明",
                    [
                        (y.text, y.roles)
                        for y in pool
                        if y.names == x.names
                        and y.nouns != x.nouns
                        and y.signs == x.signs
                    ],
                )
            if label in ("准重复题目", "双端均放宽"):
                assert clean == {frozenset([45, later])}
            if label == "准重复说明":
                assert len(clean) == 5 and display(clean)[0] == [later]
            if label == "肯否始终相同":
                assert not clean
                # 一并看作一个片段时，仍能确定整组有用。
                assert all(
                    y.changed == set(x.roles.values()) for y in rows if y.changed
                )
                assert any(y.data == core and y.changed for y in rows)
                assert direct(frozenset({later}), x.roles, rows, True) is False
                assert all(not y.moved or later in y.data for y in rows) and all(
                    not y.changed or (core | {later}) & y.data for y in rows
                )
            print(
                text,
                label,
                len(pool),
                "预先定位",
                display(clean),
                "私有反例",
                {i: display(fs) for i, fs in w.items()},
            )


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (1, 3):
        raise SystemExit(__doc__)
    local()
    if len(argv) == 3:
        from check_open_questions import paragraphs
        from check_hu import checked
        from tokenizers import Tokenizer

        test_addresses(
            records(
                paragraphs(Path(argv[1]), "2027137"),
                Tokenizer.from_file(str(checked(Path(argv[2]), 2))),
            )
        )
