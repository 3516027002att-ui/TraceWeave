import json
from itertools import permutations

CS = {
    0: ("10", "9", "12", "8"),
    1: ("102,541", "89,916", "127,204", "86,534"),
}

QUESTIONS = [
    "Does the appendix study a jump at 0.15?",
    "Must the main sample include at least one reading at or above 0.15?",
    "Can the main sample include any reading at or above 0.15?",
    "Is it uncertain whether the main sample contains a reading at or above 0.15?",
    "Is 0.15 the cutoff examined in the appendix?",
    "Is the main analysis guaranteed to use a record at or above 0.15?",
    "Would the rules permit a record at or above 0.15 in the main analysis?",
    "Are both outcomes possible for the main sample: no reading at or above 0.15, or at least one such reading?",
    "Is the main sample required, forbidden or free to contain at least one reading at or above 0.15?",
]

ORDERS = ["".join(p) for p in permutations("FMR")]

payload = {}
batch_index = 0

for c in (0, 1):
    C, H, P, Q = CS[c]
    for j, order in enumerate(ORDERS):
        for r in (0, 1):
            key = f"{batch_index:03d}"
            batch_index += 1
            if r == 0:
                X, Y = "the lowest readings", "any available readings"
            else:
                X, Y = "any available readings", "the lowest readings"

            batch = []
            for f in (0, 1):
                if f == 0:
                    A, B = "0.15", "0.18"
                else:
                    A, B = "0.18", "0.15"

                main_line = f"The main analysis estimates a jump at 0.08. Its entire right side pool consists of {C} records from 0.08 up to but not including 0.15 and {H} records at or above 0.15. No record is used twice in a sample."
                f_line = f"The appendix, using separate data, studies a jump at {A}, not at {B}."

                for m in (0, 1):
                    if m == 0:
                        M, N = P, Q
                    else:
                        M, N = Q, P

                    m_line = f"The main analysis takes {M} records from the right side pool. A separate exercise takes {N} records."
                    r_line = f"For the main analysis, the rule is to take {X}, not {Y}."
                    line_by_letter = {"F": f_line, "M": m_line, "R": r_line}

                    for q in range(9):
                        base_last = f"Question: {QUESTIONS[q]} Answer:"
                        u_limit = 4 if q == 8 else 3
                        for u in range(u_limit):
                            if u == 0:
                                answer = None
                                last_line = base_last
                            else:
                                if q < 8:
                                    answer = "yes" if u == 1 else "no"
                                else:
                                    answer = {1: "required", 2: "forbidden", 3: "free"}[u]
                                last_line = base_last + " " + answer

                            text = "\n".join([
                                main_line,
                                line_by_letter[order[0]],
                                line_by_letter[order[1]],
                                line_by_letter[order[2]],
                                last_line,
                            ])
                            h = len(text)
                            l = h - 1 if u == 0 else h - len(answer)
                            tag = f"{c}{j}{f}{m}{r}{q}{u}"
                            batch.append(["RD", j, tag, order, text, l, h])

            payload[key] = batch

with open("cases.json", "x", encoding="utf-8", newline="") as fh:
    json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
