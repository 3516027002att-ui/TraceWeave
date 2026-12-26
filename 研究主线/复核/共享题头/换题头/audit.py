import json
import sys
import traceback

INPUT = "shared.json"
OUTPUT = "audit.jsonl"
FAILURE = "audit_failure.log"


def sign(v):
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def observe(v, mode):
    if mode == 0:
        return v
    if mode == 1:
        return sign(v) * ((abs(v) + 50) // 100)
    if mode == 2:
        return sign(v)
    raise ValueError(f"unknown observation mode: {mode}")


def load_rows():
    with open(INPUT, "r", encoding="utf-8") as f:
        raw = f.read()
    if not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        rows = []
        for line_no, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON on line {line_no}") from exc
        return rows
    if isinstance(data, list) and data and isinstance(data[0], list) and len(data[0]) == 7:
        return data
    if isinstance(data, list) and len(data) == 7 and not isinstance(data[0], list):
        return [data]
    raise ValueError("shared.json is not a row or list of rows")


def minimal_subsets(candidates):
    minimal = []
    for s in candidates:
        is_min = True
        for t in candidates:
            if t != s and (t & s) == t:
                is_min = False
                break
        if is_min:
            minimal.append(s)
    return minimal


def build_targets(lost):
    lost_int = [lost[0], lost[3], lost[5], lost[7]]
    targets = []
    for u in range(64):
        if lost[7] & u:
            targets.append(None)
            continue
        fine_cands = [s for s in range(8) if (lost[s] & u) == 0]
        fine_min = minimal_subsets(fine_cands)
        fine_list = []
        for s in fine_min:
            inf_h = (lost[s & 6] & u) if (s & 1) else 0
            inf_a = (lost[s & 5] & u) if (s & 2) else 0
            inf_b = (lost[s & 3] & u) if (s & 4) else 0
            fine_list.append([s, inf_h, inf_a, inf_b])
        int_cands = [t for t in range(4) if (lost_int[t] & u) == 0]
        int_min = minimal_subsets(int_cands)
        int_list = []
        for t in int_min:
            inf_j = (lost_int[t & 2] & u) if (t & 1) else 0
            inf_y = (lost_int[t & 1] & u) if (t & 2) else 0
            int_list.append([t, inf_j, inf_y])
        targets.append([fine_list, int_list])
    return targets


def process_row(row, row_index):
    month, _heading, orig_no, _jia_id, _yi_id, worlds, _prior = row
    matches = [w for w in worlds if w[0] == month and w[1] == orig_no]
    if len(matches) != 1:
        raise ValueError(f"row {row_index}: expected 1 actual world, got {len(matches)}")
    aw = matches[0]
    act_h, act_a, act_b = aw[1], aw[4], aw[5]
    act_sign_a = sign(act_a)
    act_sign_b = sign(act_b)
    act_sign_diff = sign(act_a - act_b)
    act_q4 = act_h == 8 and act_a > 0
    act_q5 = act_h == 8 and act_b > 0

    base = [(w[1], w[4], w[5]) for w in worlds]
    unique_a = list(dict.fromkeys(a for _h, a, _b in base))
    unique_b = list(dict.fromkeys(b for _h, _a, b in base))

    def make_worlds(domain):
        if domain == 0:
            for h, a, b in base:
                yield h, a, b
        elif domain == 1:
            for _h, a, b in base:
                yield 7, a, b
                yield 8, a, b
        elif domain == 2:
            for h in (7, 8):
                for a in unique_a:
                    for b in unique_b:
                        yield h, a, b
        else:
            raise ValueError(domain)

    lines = []
    for domain in (0, 1, 2):
        generated = list(make_worlds(domain))
        r_values = []
        for h, a, b in generated:
            r = 0
            if h != act_h:
                r |= 1
            if sign(a) != act_sign_a:
                r |= 2
            if sign(b) != act_sign_b:
                r |= 4
            if sign(a - b) != act_sign_diff:
                r |= 8
            if (h == 8 and a > 0) != act_q4:
                r |= 16
            if (h == 8 and b > 0) != act_q5:
                r |= 32
            r_values.append(r)

        for obs in (0, 1, 2):
            act_oa = observe(act_a, obs)
            act_ob = observe(act_b, obs)
            counts = {}
            for (h, a, b), r in zip(generated, r_values):
                d = 0
                if h != act_h:
                    d |= 1
                if observe(a, obs) != act_oa:
                    d |= 2
                if observe(b, obs) != act_ob:
                    d |= 4
                key = (d, r)
                counts[key] = counts.get(key, 0) + 1
            counts_list = [[d, r, c] for (d, r), c in sorted(counts.items())]
            lost = [0] * 8
            for (d, r), c in counts.items():
                if c:
                    for s in range(8):
                        if (d & s) == 0:
                            lost[s] |= r
            targets = build_targets(lost)
            lines.append([row_index, domain, obs, counts_list, lost, targets])
    return lines


def main():
    rows = load_rows()
    written = 0
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as out:
        for idx, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError(f"row {idx}: expected 7 fields")
            for item in process_row(row, idx):
                out.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
                out.write("\n")
                written += 1
    print(f"processed_rows={len(rows)} output_lines={written}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        with open(FAILURE, "a", encoding="utf-8") as f:
            f.write(tb)
        sys.stderr.write(tb)
        sys.exit(1)
