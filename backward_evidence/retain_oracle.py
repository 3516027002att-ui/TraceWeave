"""Synthetic binary policy records and an independent closed-world oracle.

There are no calls to the text parser, proof search or hitting-set solver here.
"""
from itertools import product

# These catalogues are the public channel priors, not inferred private labels.
# Name order in this catalogue determines the two alternatives of each choice.
CATALOGUE = (
    ("云山", "甲乙", "总", "赞成", "选", "反转", (0,1,2,3,4,5,6,7), (0,0,0)),
    ("松竹", "丙丁", "终", "同意", "采纳", "翻转", (1,0,4,5,3,2,6,7), (1,0,1)),
    ("星月", "甲乙", "总", "赞成", "选择", "翻转", (0,1,3,2,4,5,7,6), (1,1,0)),
    ("星月", "甲乙", "总", "赞同", "听从", "取反", (0,1,3,2,4,5,7,6), (1,1,0)),
)

def render(schema, bits):
    names, cases, root, vote, choose, invert, order, swaps = CATALOGUE[schema]
    def signed(b):
        return "已" if b else "未"
    def single(name, b):
        return name + "案" + signed(b) + invert
    def pair(name, b, options, suffix, rev):
        i = rev
        j = 1-rev
        return "，".join(name + "案" + signed(b == k) + choose + options[k] + suffix for k in (i,j))
    u, v, left, local_l, right, local_r, parent, global_ = bits
    parts = (names[0]+"组"+signed(u)+vote, names[1]+"组"+signed(v)+vote,
             pair(cases[0],left,names,"组",swaps[0]), single(cases[0],local_l),
             pair(cases[1],right,names,"组",swaps[1]), single(cases[1],local_r),
             pair(root,parent,cases,"案",swaps[2]), single(root,global_))
    return "".join(parts[j]+"。" for j in order)

# Branch requests and their exact meanings are part of the shared protocol.
def questions(schema):
    names, cases, root = CATALOGUE[schema][:3]
    a,b=cases
    return (
        root+'案结论', root+'案最终组别', root+'案所选案件', root+'案是否翻转',
        a+'案结论', b+'案结论', a+'案所选组别', b+'案所选组别',
        a+'案是否翻转', b+'案是否翻转', names[0]+'组投票', names[1]+'组投票',
        root+'案翻转前结论', root+'案最终组别的原投票', root+'案所选案件是否翻转',
        root+'案完整依据',
    )

def ground(schema,bits):
    names,cases,root=CATALOGUE[schema][:3]
    a,b,c,d,e,f,g,h=bits
    voter=(a,b)
    group=(c,e)
    flip=(d,f)
    local=(a if not c else b, b if e else a)
    results=tuple(int(local[k] != flip[k]) for k in (0,1))
    source=group[g]
    answer=int(results[g] != h)
    trace=(cases[g],names[source],voter[source],flip[g],h,answer)
    return (answer,names[source],cases[g],h,results[0],results[1],names[c],names[e],
            d,f,a,b,results[g],voter[source],flip[g],trace)

def universe(schema):
    for b in product((0,1),repeat=8):
        yield render(schema,b),ground(schema,b)
