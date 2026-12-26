import itertools
import json


def main():
    groups = [
        [41, 52, 73, 84],
        [91, 94, 102, 108],
    ]
    first_line = "The main analysis estimates a jump at 0.08. No record is used twice in a sample."
    c_tpl = "The entire right side pool consists of {L} records from 0.08 up to but not including 0.15 and {H} records at or above 0.15."
    m_tpl = "The main analysis takes {M} records from the right side pool. A separate exercise takes {N} records."
    r_tpl = "For the main analysis, the rule is to take {X}, not {Y}."
    questions = [
        "Must the main sample include at least one reading at or above 0.15?",
        "Can the main sample include any reading at or above 0.15?",
        "Is it uncertain whether the main sample contains a reading at or above 0.15?",
        "Is the main analysis guaranteed to use a record at or above 0.15?",
        "Would the rules permit a record at or above 0.15 in the main analysis?",
        "Are both outcomes possible for the main sample: no reading at or above 0.15, or at least one such reading?",
    ]
    orders = ["".join(p) for p in itertools.permutations("CMR")]
    combos = list(itertools.combinations(range(4), 2))
    cases = {}
    batch_idx = 0

    for d, nums in enumerate(groups):
        for p, (i, k) in enumerate(combos):
            if d == 0 and p == 4:
                continue
            selected = sorted((nums[i], nums[k]))
            unselected_idx = [x for x in range(4) if x not in (i, k)]
            unselected = sorted((nums[unselected_idx[0]], nums[unselected_idx[1]]), reverse=True)
            base_L, base_H = selected
            base_M, base_N = unselected

            for j, order in enumerate(orders):
                for r in range(2):
                    if r == 0:
                        X = "the lowest readings"
                        Y = "any available readings"
                    else:
                        X = "any available readings"
                        Y = "the lowest readings"

                    rows = []
                    for c in range(2):
                        if c == 0:
                            L, H = base_L, base_H
                        else:
                            L, H = base_H, base_L
                        for m in range(2):
                            if m == 0:
                                M, N = base_M, base_N
                            else:
                                M, N = base_N, base_M
                            middle = {
                                "C": c_tpl.format(L=L, H=H),
                                "M": m_tpl.format(M=M, N=N),
                                "R": r_tpl.format(X=X, Y=Y),
                            }
                            for q in range(6):
                                for u in range(3):
                                    last = f"Question: {questions[q]} Answer:"
                                    if u == 1:
                                        last += " yes"
                                    elif u == 2:
                                        last += " no"
                                    lines = [
                                        first_line,
                                        middle[order[0]],
                                        middle[order[1]],
                                        middle[order[2]],
                                        last,
                                    ]
                                    text = "\n".join(lines)
                                    if u == 0:
                                        l = text.rfind(":")
                                    elif u == 1:
                                        l = len(text) - 3
                                    else:
                                        l = len(text) - 2
                                    h = len(text)
                                    tag = f"{d}{p}{j}{r}{c}{m}{q}{u}"
                                    rows.append(["pool", j, tag, order, text, l, h])
                    cases[f"{batch_idx:03d}"] = rows
                    batch_idx += 1

    if batch_idx != 132:
        raise RuntimeError("unexpected batch count")

    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    with open("cases.json", "x", encoding="utf-8", newline="\n") as f:
        f.write(data)


if __name__ == "__main__":
    main()
