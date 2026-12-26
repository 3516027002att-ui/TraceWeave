from pathlib import Path
import json
import math
import numpy as np

EPS = 1e-8
BASE = 12.0
TEXT_TAGS = ("Sym", "BM", "Chr", "Mini")
MODES = ("paper", "row")


def _score_sequence(value, n):
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if n == 1:
            return [value]
        raise ValueError("scalar h score for n != 1")
    if isinstance(value, dict):
        raise ValueError("unexpected dict in h score")
    seq = list(value)
    if len(seq) != n:
        raise ValueError(f"score list length {len(seq)} != {n}")
    return seq


def _extract_score_pair(scores, n):
    if scores is None:
        return None, None
    if isinstance(scores, dict):
        h0_raw = scores.get("h0", None)
        h12_raw = scores.get("h12", None)
        if h0_raw is None and h12_raw is None:
            return None, None
        return _score_sequence(h0_raw, n), _score_sequence(h12_raw, n)
    if isinstance(scores, list):
        if len(scores) == n and all(isinstance(item, dict) for item in scores):
            return (
                [item.get("h0", None) for item in scores],
                [item.get("h12", None) for item in scores],
            )
        if len(scores) == n and all(
            isinstance(item, (list, tuple)) and len(item) == 2 for item in scores
        ):
            return ([item[0] for item in scores], [item[1] for item in scores])
        if len(scores) == 2 and all(
            isinstance(item, (list, tuple)) and len(item) == n for item in scores
        ):
            return (list(scores[0]), list(scores[1]))
    raise ValueError("unrecognized scores layout")


def _build_score_matrices(records, n):
    rows = len(records)
    h0 = np.zeros((rows, n), dtype=np.float64)
    h12 = np.zeros((rows, n), dtype=np.float64)
    v0 = np.zeros((rows, n), dtype=bool)
    v12 = np.zeros((rows, n), dtype=bool)

    for r, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        scores = rec.get("scores", None)
        if scores is None:
            continue
        h0_seq, h12_seq = _extract_score_pair(scores, n)

        if h0_seq is not None:
            for c, val in enumerate(h0_seq):
                if val is None:
                    continue
                x = float(val)
                if not math.isfinite(x):
                    raise ValueError("non-finite h0 score")
                h0[r, c] = x
                v0[r, c] = True

        if h12_seq is not None:
            for c, val in enumerate(h12_seq):
                if val is None:
                    continue
                x = float(val)
                if not math.isfinite(x):
                    raise ValueError("non-finite h12 score")
                h12[r, c] = x
                v12[r, c] = True

    return h0, v0, h12, v12


def _paper_full_votes(raw, valid):
    safe = np.where(valid, raw, 0.0).astype(np.float64, copy=False)
    out = np.zeros(safe.shape, dtype=np.float64)
    vals = safe[valid]
    if vals.size == 0:
        return out

    sorted_vals = np.sort(vals)
    total = vals.size
    counts = total - np.searchsorted(sorted_vals, safe - EPS, side="left")
    out[valid] = 1.0 / (BASE + counts[valid])
    return out


class _Ranker:
    __slots__ = (
        "raw",
        "valid",
        "thresh",
        "paper_full",
        "paper_counts",
        "row_full",
        "row_counts",
    )

    def __init__(self, raw, valid):
        raw = np.asarray(raw, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if raw.ndim != 2 or raw.shape != valid.shape:
            raise ValueError("matrix/mask shape mismatch")

        safe = np.where(valid, raw, 0.0)
        self.raw = safe
        self.valid = valid
        self.thresh = safe - EPS

        rows, cols = safe.shape
        vals = safe[valid]
        paper_counts = np.zeros(safe.shape, dtype=np.int64)
        paper_full = np.zeros(safe.shape, dtype=np.float64)

        if vals.size:
            sorted_vals = np.sort(vals)
            total = vals.size
            paper_counts = total - np.searchsorted(
                sorted_vals, self.thresh, side="left"
            )
            paper_full[valid] = 1.0 / (BASE + paper_counts[valid])

        self.paper_counts = paper_counts
        self.paper_full = paper_full

        row_counts = np.zeros(safe.shape, dtype=np.int64)
        row_full = np.zeros(safe.shape, dtype=np.float64)

        for r in range(rows):
            row_mask = valid[r]
            if np.any(row_mask):
                row_vals = safe[r, row_mask]
                sorted_row = np.sort(row_vals)
                total = row_vals.size
                counts = total - np.searchsorted(
                    sorted_row, row_vals - EPS, side="left"
                )
                row_counts[r, row_mask] = counts
                row_full[r, row_mask] = 1.0 / (BASE + counts)

        self.row_counts = row_counts
        self.row_full = row_full

    def paper_drop(self, col):
        raw = self.raw
        valid = self.valid
        mask = valid.copy()
        mask[:, col] = False
        out = np.zeros(raw.shape, dtype=np.float64)
        if not np.any(mask):
            return out

        col_vals = raw[valid[:, col], col]
        if col_vals.size:
            sorted_col = np.sort(col_vals)
            col_counts = col_vals.size - np.searchsorted(
                sorted_col, self.thresh, side="left"
            )
            counts = self.paper_counts - col_counts
        else:
            counts = self.paper_counts

        out[mask] = 1.0 / (BASE + counts[mask])
        return out

    def row_drop(self, col):
        raw = self.raw
        valid = self.valid
        mask = valid.copy()
        mask[:, col] = False
        out = np.zeros(raw.shape, dtype=np.float64)
        if not np.any(mask):
            return out

        col_valid = valid[:, col][:, None]
        sub = col_valid & (raw[:, col][:, None] >= self.thresh)
        counts = self.row_counts - sub.astype(np.int64)
        out[mask] = 1.0 / (BASE + counts[mask])
        return out


def _text_vote_sum(rankers, mode, drop):
    if mode == "paper":
        if drop < 0:
            total = rankers[0].paper_full.copy()
            for ranker in rankers[1:]:
                total += ranker.paper_full
        else:
            total = rankers[0].paper_drop(drop)
            for ranker in rankers[1:]:
                total += ranker.paper_drop(drop)
    else:
        if drop < 0:
            total = rankers[0].row_full.copy()
            for ranker in rankers[1:]:
                total += ranker.row_full
        else:
            total = rankers[0].row_drop(drop)
            for ranker in rankers[1:]:
                total += ranker.row_drop(drop)
    return total


def _single_vote(ranker, mode, drop):
    if mode == "paper":
        return ranker.paper_full if drop < 0 else ranker.paper_drop(drop)
    return ranker.row_full if drop < 0 else ranker.row_drop(drop)


def _write_matrix(handle, matrix):
    handle.write(
        json.dumps(matrix.tolist(), allow_nan=False, separators=(",", ":"))
    )


def main():
    pack_path = Path("pack.json")
    old_path = Path("old.json")
    npz_path = Path("combined.npz")
    output_path = Path("cues.json")

    with pack_path.open("r", encoding="utf-8") as fh:
        pack = json.load(fh)
    with old_path.open("r", encoding="utf-8") as fh:
        old = json.load(fh)

    if not isinstance(pack, dict):
        raise ValueError("pack.json must be an object")
    if not isinstance(old, list):
        raise ValueError("old.json must be a list")
    if len(pack) != 33:
        raise ValueError("pack.json must contain 33 docs")
    if len(old) != 637:
        raise ValueError("old.json must contain 637 records")

    records_by_doc = {doc: [] for doc in pack.keys()}
    for rec in old:
        if not isinstance(rec, dict):
            raise ValueError("old.json record must be an object")
        doc = rec.get("doc")
        if doc not in records_by_doc:
            raise ValueError(f"unknown doc in old.json: {doc!r}")
        records_by_doc[doc].append(rec)

    if sum(len(v) for v in records_by_doc.values()) != len(old):
        raise ValueError("old.json records not fully accounted for")

    for doc, info in pack.items():
        if not isinstance(info, dict) or "p" not in info or "f" not in info:
            raise ValueError(f"invalid pack entry for {doc!r}")
        if not isinstance(info["p"], list) or not isinstance(info["f"], list):
            raise ValueError(f"p/f must be lists for {doc!r}")

    with np.load(npz_path, allow_pickle=False) as npz:
        for doc, info in pack.items():
            n = len(info["f"])
            recs = records_by_doc[doc]
            rows = len(recs)

            bt = np.asarray(npz[doc + "_b_T"], dtype=np.float64)
            if bt.shape != (rows, n):
                raise ValueError(f"shape mismatch for {doc}_b_T")
            if not np.isfinite(bt).all():
                raise ValueError(f"non-finite values in {doc}_b_T")

            t_full = np.zeros((rows, n), dtype=np.float64)
            valid_all = np.ones((rows, n), dtype=bool)

            for tag in TEXT_TAGS:
                arr = np.asarray(npz[doc + "_b_" + tag], dtype=np.float64)
                if arr.shape != (rows, n):
                    raise ValueError(f"shape mismatch for {doc}_b_{tag}")
                if not np.isfinite(arr).all():
                    raise ValueError(f"non-finite values in {doc}_b_{tag}")
                t_full += _paper_full_votes(arr, valid_all)

            if not np.all(np.abs(t_full - bt) <= 1e-10):
                max_diff = float(np.max(np.abs(t_full - bt))) if t_full.size else 0.0
                raise ValueError(f"paper T check failed for {doc}: {max_diff}")

            _build_score_matrices(recs, n)

    with np.load(npz_path, allow_pickle=False) as npz:
        with output_path.open("x", encoding="utf-8", newline="\n") as out:
            out.write("{")
            first_doc = True

            for doc, info in pack.items():
                if not first_doc:
                    out.write(",")
                first_doc = False

                n = len(info["f"])
                recs = records_by_doc[doc]
                rows = len(recs)
                valid_all = np.ones((rows, n), dtype=bool)

                text_rankers = []
                for tag in TEXT_TAGS:
                    arr = np.asarray(npz[doc + "_b_" + tag], dtype=np.float64)
                    if arr.shape != (rows, n) or not np.isfinite(arr).all():
                        raise ValueError(f"invalid text matrix for {doc}_b_{tag}")
                    text_rankers.append(_Ranker(arr, valid_all))

                h0, v0, h12, v12 = _build_score_matrices(recs, n)
                h0_ranker = _Ranker(h0, v0)
                h12_ranker = _Ranker(h12, v12)

                out.write(json.dumps(doc, ensure_ascii=False))
                out.write(":{")

                drops = [-1] + list(range(n))
                for mode_index, mode in enumerate(MODES):
                    if mode_index:
                        out.write(",")
                    out.write(json.dumps(mode))
                    out.write(":[")

                    for drop_index, drop in enumerate(drops):
                        if drop_index:
                            out.write(",")

                        t_votes = _text_vote_sum(text_rankers, mode, drop)
                        h0_votes = _single_vote(h0_ranker, mode, drop)
                        h12_votes = _single_vote(h12_ranker, mode, drop)

                        if (
                            t_votes.shape != (rows, n)
                            or h0_votes.shape != (rows, n)
                            or h12_votes.shape != (rows, n)
                        ):
                            raise ValueError("output matrix shape mismatch")
                        if not (
                            np.isfinite(t_votes).all()
                            and np.isfinite(h0_votes).all()
                            and np.isfinite(h12_votes).all()
                        ):
                            raise ValueError("non-finite output vote")

                        out.write("[")
                        _write_matrix(out, t_votes)
                        out.write(",")
                        _write_matrix(out, h0_votes)
                        out.write(",")
                        _write_matrix(out, h12_votes)
                        out.write("]")

                    out.write("]")

                out.write("}")

            out.write("}")


if __name__ == "__main__":
    main()
