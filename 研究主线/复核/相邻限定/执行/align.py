import json
import math
import sys
import time


def lcs_suffix_len(a, b):
    i = len(a) - 1
    j = len(b) - 1
    n = 0
    while i >= 0 and j >= 0 and a[i] == b[j]:
        n += 1
        i -= 1
        j -= 1
    return n


def lcp_prefix_len(a, b):
    limit = len(a)
    if len(b) < limit:
        limit = len(b)
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def compute_loc(q_loc, s_loc):
    src = [(sid, rec[0], rec[1]) for sid, rec in s_loc.items()]
    result = {}
    for qid, qrec in q_loc.items():
        ql = qrec[0]
        qr = qrec[1]
        best_l = 0
        ties_l = []
        best_r = 0
        ties_r = []
        best_lr = 0
        ties_lr = []

        for sid, sl, sr in src:
            lscore = lcs_suffix_len(ql, sl)
            rscore = lcp_prefix_len(qr, sr)
            lrscore = lscore + rscore

            if lscore > best_l:
                best_l = lscore
                ties_l = [sid]
            elif lscore == best_l:
                ties_l.append(sid)

            if rscore > best_r:
                best_r = rscore
                ties_r = [sid]
            elif rscore == best_r:
                ties_r.append(sid)

            if lrscore > best_lr:
                best_lr = lrscore
                ties_lr = [sid]
            elif lrscore == best_lr:
                ties_lr.append(sid)

        if best_l < 5:
            out_l = [best_l, []]
        else:
            out_l = [best_l, sorted(ties_l)]
        if best_r < 5:
            out_r = [best_r, []]
        else:
            out_r = [best_r, sorted(ties_r)]
        if best_lr < 5:
            out_lr = [best_lr, []]
        else:
            out_lr = [best_lr, sorted(ties_lr)]

        result[qid] = {"L": out_l, "R": out_r, "LR": out_lr}
    return result


def make_grams(seq):
    n = len(seq)
    if n < 8:
        return set()
    return {seq[i:i + 8] for i in range(n - 7)}


def compute_gap(q_gap, s_gap):
    q_items = []
    for qid, val in q_gap.items():
        seq = tuple(val[1])
        q_items.append((qid, seq, make_grams(seq)))

    s_items = []
    for sid, val in s_gap.items():
        seq = tuple(val[1])
        s_items.append((sid, seq, make_grams(seq)))

    nq = len(q_items)
    ns = len(s_items)
    equal_lists = [[] for _ in range(nq)]
    count_best = [0] * nq
    count_ties = [[] for _ in range(nq)]
    dice_best_n = [0] * nq
    dice_best_d = [1] * nq
    dice_ties = [[] for _ in range(nq)]

    src_best_n = [0] * ns
    src_best_d = [1] * ns
    src_best_t = [-1] * ns
    src_best_count = [0] * ns

    for i, (qid, qseq, qgrams) in enumerate(q_items):
        qlen = len(qgrams)
        c_best = 0
        c_ties = []
        d_best_n = 0
        d_best_d = 1
        d_ties = []
        eq = []

        for j, (sid, sseq, sgrams) in enumerate(s_items):
            if qseq == sseq:
                eq.append(sid)

            inter = len(qgrams & sgrams)
            slen = len(sgrams)

            if inter > c_best:
                c_best = inter
                c_ties = [sid]
            elif inter == c_best:
                c_ties.append(sid)

            total = qlen + slen
            if total == 0:
                n = 0
                d = 1
            else:
                n = inter * 2
                d = total

            if n * d_best_d > d_best_n * d:
                d_best_n = n
                d_best_d = d
                d_ties = [sid]
            elif n * d_best_d == d_best_n * d:
                d_ties.append(sid)

            sbn = src_best_n[j]
            sbd = src_best_d[j]
            if n * sbd > sbn * d:
                src_best_n[j] = n
                src_best_d[j] = d
                src_best_t[j] = i
                src_best_count[j] = 1
            elif n * sbd == sbn * d:
                src_best_count[j] += 1

        equal_lists[i] = eq
        count_best[i] = c_best
        count_ties[i] = c_ties
        dice_best_n[i] = d_best_n
        dice_best_d[i] = d_best_d
        dice_ties[i] = d_ties

    sid_to_j = {sid: j for j, (sid, _seq, _grams) in enumerate(s_items)}

    result = {}
    for i, (qid, _qseq, _qgrams) in enumerate(q_items):
        cb = count_best[i]
        if cb == 0:
            ct = []
        else:
            ct = sorted(count_ties[i])

        n = dice_best_n[i]
        d = dice_best_d[i]
        g = math.gcd(n, d)
        rn = n // g
        rd = d // g

        if 2 * rn >= rd:
            dt = sorted(dice_ties[i])
        else:
            dt = []

        mutual = []
        if 2 * rn >= rd and len(dice_ties[i]) == 1:
            sid = dice_ties[i][0]
            j = sid_to_j[sid]
            if src_best_count[j] == 1 and src_best_t[j] == i:
                mutual = [sid]

        result[qid] = {
            "equal": sorted(equal_lists[i]),
            "count": [cb, ct],
            "dice": [rn, rd, dt],
            "mutual": mutual,
        }
    return result


def main():
    started = time.perf_counter()
    try:
        with open("numbers.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        q = data["q"]
        out = {}
        for name in ("z", "a", "t"):
            src = data[name]
            out[name] = {
                "loc": compute_loc(q["loc"], src["loc"]),
                "gap": compute_gap(q["gap"], src["gap"]),
            }

        with open("links.json", "x", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except Exception as exc:
        import traceback
        tb = traceback.extract_tb(exc.__traceback__)
        line = tb[-1].lineno if tb else -1
        print("exception=" + type(exc).__name__ + " line=" + str(line), file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - started
    print(
        "loc q=%d z=%d a=%d t=%d; gap q=%d z=%d a=%d t=%d; seconds=%.3f"
        % (
            len(data["q"]["loc"]),
            len(data["z"]["loc"]),
            len(data["a"]["loc"]),
            len(data["t"]["loc"]),
            len(data["q"]["gap"]),
            len(data["z"]["gap"]),
            len(data["a"]["gap"]),
            len(data["t"]["gap"]),
            elapsed,
        )
    )


if __name__ == "__main__":
    main()
