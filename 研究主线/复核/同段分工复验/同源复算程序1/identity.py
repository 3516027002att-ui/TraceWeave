# identity.py
import ast
import hashlib
import json
import math
import struct
import zipfile
from collections import Counter
from fractions import Fraction

HELD_DOCS = frozenset(("h4", "h5", "h7", "i4", "i5", "i7", "t5", "t6"))
BASE_METHODS = ("T", "qwen0", "qwen12", "Tqwen0", "Tqwen12")
OLD_EXTRA_METHODS = ("dec0", "dec12", "bloom0", "bloom12", "smol0", "smol16")
OLD_METHODS = BASE_METHODS + OLD_EXTRA_METHODS + tuple("T" + m for m in OLD_EXTRA_METHODS)
NEW_METHODS = BASE_METHODS
NEAR_MAX_EPS = 1e-8


def no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key %r" % (key,))
        obj[key] = value
    return obj


def load_manifest(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh, object_pairs_hook=no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid JSON in %s: %s" % (path, exc)) from exc
    except ValueError as exc:
        raise ValueError("invalid JSON in %s: %s" % (path, exc)) from exc

    if not isinstance(data, dict):
        raise ValueError("%s: top-level JSON must be an object" % (path,))

    result = {}
    for doc, record in data.items():
        if not isinstance(doc, str) or doc == "":
            raise ValueError("%s: paper id must be a non-empty string" % (path,))
        if not isinstance(record, dict):
            raise ValueError("%s: record for paper %r must be an object" % (path, doc))
        if "m" not in record or "slots" not in record:
            raise ValueError("%s: record for paper %r requires 'm' and 'slots'" % (path, doc))

        m = record["m"]
        if type(m) is not int or m <= 0:
            raise ValueError("%s: paper %r has invalid candidate count m=%r" % (path, doc, m))

        slots = record["slots"]
        if not isinstance(slots, list):
            raise ValueError("%s: paper %r slots must be a list" % (path, doc))

        normalized_slots = []
        for idx, slot in enumerate(slots):
            if not isinstance(slot, dict):
                raise ValueError("%s: paper %r slot %d must be an object" % (path, doc, idx))
            for key in ("p", "j", "at", "risk"):
                if key not in slot:
                    raise ValueError("%s: paper %r slot %d is missing %r" % (path, doc, idx, key))

            p = slot["p"]
            if type(p) is not int or p < 0:
                raise ValueError("%s: paper %r slot %d has invalid paragraph %r" % (path, doc, idx, p))

            j = slot["j"]
            if type(j) is not int or j < 0 or j >= m:
                raise ValueError("%s: paper %r slot %d has invalid true column %r" % (path, doc, idx, j))

            at = slot["at"]
            if type(at) is int:
                if at < 0:
                    raise ValueError("%s: paper %r slot %d has negative word offset %r" % (path, doc, idx, at))
            elif type(at) is float:
                if not math.isfinite(at) or at < 0:
                    raise ValueError("%s: paper %r slot %d has invalid word offset %r" % (path, doc, idx, at))
            else:
                raise ValueError("%s: paper %r slot %d has non-numeric word offset %r" % (path, doc, idx, at))

            risk = slot["risk"]
            if type(risk) is not bool:
                raise ValueError("%s: paper %r slot %d has non-boolean risk flag %r" % (path, doc, idx, risk))

            normalized_slots.append({"p": p, "j": j, "at": at, "risk": risk})

        result[doc] = {"m": m, "slots": normalized_slots}

    return result


def parse_npy_header(raw, expected_shape, member):
    if len(raw) < 10:
        raise ValueError("%s: NPY data is too short" % (member,))
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("%s: invalid NPY magic" % (member,))
    major = raw[6]
    minor = raw[7]
    if major != 1 or minor != 0:
        raise ValueError("%s: unsupported NPY version %d.%d; expected v1" % (member, major, minor))

    header_len = int.from_bytes(raw[8:10], "little")
    header_end = 10 + header_len
    if header_end > len(raw):
        raise ValueError("%s: NPY header length exceeds data size" % (member,))

    try:
        header_text = raw[10:header_end].decode("latin-1")
        header = ast.literal_eval(header_text)
    except Exception as exc:
        raise ValueError("%s: invalid NPY header: %s" % (member, exc)) from exc

    if not isinstance(header, dict):
        raise ValueError("%s: NPY header must be a dict" % (member,))
    if header.get("descr") != "<f8":
        raise ValueError("%s: NPY dtype must be '<f8'" % (member,))
    if header.get("fortran_order") is not False:
        raise ValueError("%s: NPY array must be C order" % (member,))

    shape = header.get("shape")
    if not isinstance(shape, tuple):
        raise ValueError("%s: NPY shape must be a tuple" % (member,))
    if len(shape) != len(expected_shape):
        raise ValueError("%s: NPY shape %r does not match expected %r" % (member, shape, expected_shape))
    for dim in shape:
        if type(dim) is not int or dim < 0:
            raise ValueError("%s: invalid NPY shape %r" % (member, shape))
    if shape != expected_shape:
        raise ValueError("%s: NPY shape %r does not match expected %r" % (member, shape, expected_shape))

    payload_len = len(raw) - header_end
    expected_len = expected_shape[0] * expected_shape[1] * 8
    if payload_len != expected_len:
        raise ValueError(
            "%s: NPY payload has %d bytes, expected %d" % (member, payload_len, expected_len)
        )
    return header_end


def compute_picks_and_top(raw, data_offset, n, m, member):
    if n == 0:
        return [], []

    unpacker = struct.Struct("<" + str(m) + "d")
    row_bytes = m * 8
    offset = data_offset
    picks = []
    tops = []
    isfinite = math.isfinite

    for r in range(n):
        row = unpacker.unpack_from(raw, offset)
        offset += row_bytes

        max_val = row[0]
        if not isfinite(max_val):
            raise ValueError("%s: non-finite score at row %d column 0" % (member, r))
        winner = 0
        for c in range(1, m):
            val = row[c]
            if not isfinite(val):
                raise ValueError("%s: non-finite score at row %d column %d" % (member, r, c))
            if val > max_val:
                max_val = val
                winner = c

        top = []
        for c, val in enumerate(row):
            if max_val - val <= NEAR_MAX_EPS:
                top.append(c)

        picks.append(winner)
        tops.append(top)

    return picks, tops


def same_pick_probability(counter, n):
    if n < 2:
        return Fraction(0, 1)
    numerator = 0
    for count in counter.values():
        numerator += count * (count - 1)
    return Fraction(numerator, n * (n - 1))


def preserves_equality(picks, true_columns):
    true_to_pick = {}
    pick_to_true = {}
    for picked, truth in zip(picks, true_columns):
        if truth in true_to_pick:
            if true_to_pick[truth] != picked:
                return False
        else:
            true_to_pick[truth] = picked

        if picked in pick_to_true:
            if pick_to_true[picked] != truth:
                return False
        else:
            pick_to_true[picked] = truth
    return True


def new_subtotal():
    return {
        "counts": [[[0, 0, 0] for _ in range(2)] for _ in range(2)],
        "expected_same": {
            "paper": [Fraction(0, 1), Fraction(0, 1)],
            "paragraph": [Fraction(0, 1), Fraction(0, 1)],
        },
    }


def new_totals_entry():
    return {
        "all": new_subtotal(),
        "safe": new_subtotal(),
        "paragraphs": 0,
        "partition": 0,
        "exact": 0,
        "papers_renamable": 0,
    }


def initialize_totals():
    totals = {}
    totals["held"] = {method: new_totals_entry() for method in OLD_METHODS}
    totals["develop"] = {method: new_totals_entry() for method in OLD_METHODS}
    totals["new"] = {method: new_totals_entry() for method in NEW_METHODS}
    return totals


def update_summary_for_paper(
    group,
    doc,
    method,
    n,
    true_columns,
    offsets,
    risks,
    paragraph_groups,
    picks,
    totals,
    output_groups,
):
    total_entry = totals[group][method]
    paper_prob = same_pick_probability(Counter(picks), n)

    if preserves_equality(picks, true_columns):
        total_entry["papers_renamable"] += 1

    all_counts = total_entry["all"]["counts"]
    safe_counts = total_entry["safe"]["counts"]
    all_expected = total_entry["all"]["expected_same"]
    safe_expected = total_entry["safe"]["expected_same"]

    for paragraph, sites in paragraph_groups:
        site_count = len(sites)
        total_entry["paragraphs"] += 1

        paragraph_prob = same_pick_probability(
            Counter(picks[site] for site in sites), site_count
        )

        exact = True
        for site in sites:
            if picks[site] != true_columns[site]:
                exact = False
                break

        partition = True
        pairs = []
        all_true_diff = 0
        all_true_same = 0
        safe_true_diff = 0
        safe_true_same = 0

        for ii in range(site_count - 1):
            i = sites[ii]
            a = true_columns[i]
            u = picks[i]
            risk_i = risks[i]
            offset_i = offsets[i]

            for jj in range(ii + 1, site_count):
                j = sites[jj]
                b = true_columns[j]
                v = picks[j]

                true_equal = (a == b)
                pick_equal = (u == v)
                hits = (1 if u == a else 0) + (1 if v == b else 0)
                safe = (not risk_i) and (not risks[j]) and (offsets[j] - offset_i >= 8)

                if true_equal != pick_equal:
                    partition = False

                true_index = 1 if true_equal else 0
                pick_index = 1 if pick_equal else 0

                all_counts[true_index][pick_index][hits] += 1
                if true_equal:
                    all_true_same += 1
                else:
                    all_true_diff += 1

                if safe:
                    safe_counts[true_index][pick_index][hits] += 1
                    if true_equal:
                        safe_true_same += 1
                    else:
                        safe_true_diff += 1

                pairs.append(
                    [i, j, bool(safe), bool(true_equal), bool(pick_equal), int(hits)]
                )

        if all_true_diff:
            all_expected["paper"][0] += paper_prob * all_true_diff
            all_expected["paragraph"][0] += paragraph_prob * all_true_diff
        if all_true_same:
            all_expected["paper"][1] += paper_prob * all_true_same
            all_expected["paragraph"][1] += paragraph_prob * all_true_same
        if safe_true_diff:
            safe_expected["paper"][0] += paper_prob * safe_true_diff
            safe_expected["paragraph"][0] += paragraph_prob * safe_true_diff
        if safe_true_same:
            safe_expected["paper"][1] += paper_prob * safe_true_same
            safe_expected["paragraph"][1] += paragraph_prob * safe_true_same

        if partition:
            total_entry["partition"] += 1
        if exact:
            total_entry["exact"] += 1

        output_groups.append(
            {
                "group": group,
                "doc": doc,
                "method": method,
                "p": paragraph,
                "sites": sites,
                "pairs": pairs,
                "partition": bool(partition),
                "exact": bool(exact),
            }
        )


def process_batch(batch_kind, manifest, npz_path, methods, totals, rows, groups):
    try:
        zf = zipfile.ZipFile(npz_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("invalid NPZ archive %s: %s" % (npz_path, exc)) from exc

    with zf:
        for doc in sorted(manifest.keys()):
            record = manifest[doc]
            m = record["m"]
            slots = record["slots"]
            n = len(slots)

            if batch_kind == "new":
                group = "new"
            else:
                group = "held" if doc in HELD_DOCS else "develop"

            paragraph_map = {}
            true_columns = []
            offsets = []
            risks = []

            for idx, slot in enumerate(slots):
                paragraph = slot["p"]
                paragraph_map.setdefault(paragraph, []).append(idx)
                true_columns.append(slot["j"])
                offsets.append(slot["at"])
                risks.append(slot["risk"])

            paragraph_groups = [
                (paragraph, paragraph_map[paragraph])
                for paragraph in sorted(paragraph_map.keys())
                if len(paragraph_map[paragraph]) >= 2
            ]

            for method in methods:
                member = doc + "_b_" + method + ".npy"
                try:
                    raw = zf.read(member)
                except KeyError as exc:
                    raise ValueError("%s: missing NPY member %r" % (npz_path, member)) from exc
                except Exception as exc:
                    raise ValueError(
                        "%s: cannot read NPY member %r: %s" % (npz_path, member, exc)
                    ) from exc

                member_label = npz_path + ":" + member
                data_offset = parse_npy_header(raw, (n, m), member_label)
                picks, tops = compute_picks_and_top(raw, data_offset, n, m, member_label)
                del raw

                rows.append(
                    {
                        "group": group,
                        "doc": doc,
                        "method": method,
                        "picks": picks,
                        "top": tops,
                    }
                )

                update_summary_for_paper(
                    group,
                    doc,
                    method,
                    n,
                    true_columns,
                    offsets,
                    risks,
                    paragraph_groups,
                    picks,
                    totals,
                    groups,
                )


def serialize_subtotal(subtotal):
    return {
        "counts": subtotal["counts"],
        "expected_same": {
            "paper": [
                str(subtotal["expected_same"]["paper"][0]),
                str(subtotal["expected_same"]["paper"][1]),
            ],
            "paragraph": [
                str(subtotal["expected_same"]["paragraph"][0]),
                str(subtotal["expected_same"]["paragraph"][1]),
            ],
        },
    }


def serialize_totals(totals):
    serialized = {}
    for group, methods in totals.items():
        serialized[group] = {}
        for method, entry in methods.items():
            serialized[group][method] = {
                "all": serialize_subtotal(entry["all"]),
                "safe": serialize_subtotal(entry["safe"]),
                "paragraphs": entry["paragraphs"],
                "partition": entry["partition"],
                "exact": entry["exact"],
                "papers_renamable": entry["papers_renamable"],
            }
    return serialized


def sha256_file(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise OSError("cannot read input %s: %s" % (path, exc)) from exc
    return digest.hexdigest()


def write_json(path, value):
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                value,
                fh,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            fh.write("\n")
    except OSError as exc:
        raise OSError("cannot write %s: %s" % (path, exc)) from exc


def main():
    old_manifest = load_manifest("old.json")
    new_manifest = load_manifest("new.json")

    input_names = ("old.json", "new.json", "old.npz", "new.npz")
    sha256 = {name: sha256_file(name) for name in input_names}

    rows = []
    groups = []
    totals = initialize_totals()

    process_batch("old", old_manifest, "old.npz", OLD_METHODS, totals, rows, groups)
    process_batch("new", new_manifest, "new.npz", NEW_METHODS, totals, rows, groups)

    summary = {
        "sha256": sha256,
        "totals": serialize_totals(totals),
    }

    write_json("rows.json", rows)
    write_json("groups.json", groups)
    write_json("summary.json", summary)

    print("rows.json: written")
    print("groups.json: written")
    print("summary.json: written")


if __name__ == "__main__":
    main()
