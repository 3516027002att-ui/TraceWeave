import json
import time


def enumerate_normal_schemes(v1_candidates, v2_candidates, fixed):
    """Enumerate schemes by choosing one adjacent candidate in each version."""
    schemes = []
    for side1, pos1, value1 in v1_candidates:
        for side2, pos2, value2 in v2_candidates:
            if value1 != value2:
                continue
            if fixed == 1 and side1 != side2:
                continue
            schemes.append((side1, side2, pos1, pos2))
    return schemes


def enumerate_rule_selections(p_schemes, q_schemes, exclusive, required):
    """Count all P/Q choices with at least `required` normal schemes."""
    p_choices = p_schemes + [None]  # None is the unique omission choice.
    q_choices = q_schemes + [None]
    count = 0
    for p in p_choices:
        for q in q_choices:
            normal_count = (p is not None) + (q is not None)
            if normal_count < required:
                continue
            if exclusive == 1 and p is not None and q is not None:
                # Tuple layout: (side1, side2, pos1, pos2).
                if p[2] == q[2] or p[3] == q[3]:
                    continue
            count += 1
    return count


def main():
    started = time.perf_counter()
    rows = []

    for k in range(2, 10):
        A = 0
        B = 1
        for C in range(k):
            for D in range(k):
                if C == D:
                    continue
                for x in range(k):
                    for y in range(k):
                        # Version 1: A(0), P(1), x(2), Q(3), B(4)
                        # Version 2: C(0), Q(1), y(2), P(3), D(4)
                        p_v1 = [("L", 0, A), ("R", 2, x)]
                        p_v2 = [("L", 2, y), ("R", 4, D)]
                        q_v1 = [("L", 2, x), ("R", 4, B)]
                        q_v2 = [("L", 0, C), ("R", 2, y)]

                        p_schemes = {
                            0: enumerate_normal_schemes(p_v1, p_v2, 0),
                            1: enumerate_normal_schemes(p_v1, p_v2, 1),
                        }
                        q_schemes = {
                            0: enumerate_normal_schemes(q_v1, q_v2, 0),
                            1: enumerate_normal_schemes(q_v1, q_v2, 1),
                        }

                        counts = []
                        for fixed in [0, 1]:
                            for exclusive in [0, 1]:
                                for required in [0, 1, 2]:
                                    counts.append(
                                        enumerate_rule_selections(
                                            p_schemes[fixed],
                                            q_schemes[fixed],
                                            exclusive,
                                            required,
                                        )
                                    )

                        rows.append([k, C, D, x, y, counts])

    rows.sort(key=lambda row: row[:5])

    with open("counted.json", "x", encoding="utf-8") as output:
        output.write("[\n")
        last_index = len(rows) - 1
        for index, row in enumerate(rows):
            output.write(json.dumps(row, separators=(",", ":")))
            output.write(",\n" if index != last_index else "\n")
        output.write("]\n")

    elapsed = time.perf_counter() - started
    total_schemes = sum(sum(row[5]) for row in rows)
    print(f"输入行数: {len(rows)}")
    print(f"方案总数: {total_schemes}")
    print(f"秒数: {elapsed:.6f}")
    print("异常: 无")


if __name__ == "__main__":
    main()
