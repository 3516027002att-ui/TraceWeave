import itertools
import json


HEADER = "The main analysis estimates a jump at 0.08. No record is used twice in a sample."
QUESTIONS = [
    "Must the main sample include at least one reading at or above 0.15?",
    "Can the main sample include any reading at or above 0.15?",
    "Is it uncertain whether the main sample contains a reading at or above 0.15?",
    "Is the main analysis guaranteed to use a record at or above 0.15?",
    "Would the rules permit a record at or above 0.15 in the main analysis?",
    "Are both outcomes possible for the main sample: no reading at or above 0.15, or at least one such reading?",
]
SCALES = [
    (10, 18, 14, 8),
    (52, 84, 73, 41),
    (10, 18, 18, 10),
]
C_TEMPLATE = (
    "The entire right side pool consists of {L} records from 0.08 up to but not "
    "including 0.15 and {H} records at or above 0.15."
)
M_TEMPLATE = (
    "The main analysis takes {M} records from the right side pool. "
    "A separate exercise takes {N} records."
)
R_TEMPLATE = "For the main analysis, the rule is to take {X}, not {Y}."


def main():
    permutations = ["".join(p) for p in itertools.permutations("CMR")]
    cases = {}
    batch_index = 0
    record_count = 0

    for scale in range(3):
        base_l, base_h, base_m, base_n = SCALES[scale]
        for j, order in enumerate(permutations):
            for r in range(2):
                batch_key = f"{batch_index:03d}"
                batch = []
                for c in range(2):
                    l, h = base_l, base_h
                    if c == 1:
                        l, h = h, l
                    for m in range(2):
                        main_count, other_count = base_m, base_n
                        if m == 1:
                            main_count, other_count = other_count, main_count
                        if r == 0:
                            x = "the lowest readings"
                            y = "any available readings"
                        else:
                            x = "any available readings"
                            y = "the lowest readings"
                        for q in range(6):
                            for u in range(3):
                                templates = {
                                    "C": C_TEMPLATE.format(L=l, H=h),
                                    "M": M_TEMPLATE.format(M=main_count, N=other_count),
                                    "R": R_TEMPLATE.format(X=x, Y=y),
                                }
                                middle = [templates[ch] for ch in order]
                                last = f"Question: {QUESTIONS[q]} Answer:"
                                if u == 1:
                                    last += " yes"
                                elif u == 2:
                                    last += " no"
                                text = "\n".join([HEADER, *middle, last])
                                if u == 0:
                                    l_pos = len(text) - 1
                                elif u == 1:
                                    l_pos = len(text) - 3
                                else:
                                    l_pos = len(text) - 2
                                h_len = len(text)
                                tag = f"{scale}{j}{r}{c}{m}{q}{u}"
                                batch.append(
                                    ["pool", j, tag, order, text, l_pos, h_len]
                                )
                                record_count += 1
                cases[batch_key] = batch
                batch_index += 1

    assert len(cases) == 36
    assert batch_index == 36
    assert record_count == 2592
    for key, batch in cases.items():
        assert len(key) == 3
        assert len(batch) == 72
        for record in batch:
            assert len(record) == 7
            assert record[0] == "pool"
            assert len(record[2]) == 7
            text, l_pos, h_len = record[4], record[5], record[6]
            assert h_len == len(text)
            assert text[l_pos] in ":yn"
            assert text == text.rstrip()

    with open("cases.json", "x", encoding="utf-8", newline="\n") as f:
        json.dump(cases, f, ensure_ascii=False, separators=(",", ":"))

    print(f"batches={len(cases)} records={record_count} exceptions=none")


if __name__ == "__main__":
    main()
