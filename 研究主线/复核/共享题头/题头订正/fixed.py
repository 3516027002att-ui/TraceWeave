#!/usr/bin/env python3
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import json
import sys
from tokenizers import Tokenizer


if hasattr(int, "bit_count"):
    def popcount(value):
        return value.bit_count()
else:
    def popcount(value):
        return bin(value).count("1")


def shape_texts(shape):
    texts = []
    if shape == "short":
        for i in range(4):
            d_bit = i & 1
            f_bit = (i >> 1) & 1
            d_value = "Exports" if d_bit == 0 else "Imports"
            f_value = "7" if f_bit == 0 else "8"
            texts.append(f"{d_value} (exhibits 6 and {f_value})")
    else:
        for i in range(8):
            d_bit = i & 1
            e_bit = (i >> 1) & 1
            f_bit = (i >> 2) & 1
            d_value = "Exports" if d_bit == 0 else "Imports"
            e_value = "3" if e_bit == 0 else "4"
            f_value = "7" if f_bit == 0 else "8"
            if shape == "forward":
                texts.append(f"{d_value} (exhibits {e_value}, 6, and {f_value})")
            else:
                texts.append(f"{d_value} (exhibits {f_value}, 6, and {e_value})")
    return texts


def first_mismatch(original, decoded):
    common = min(len(original), len(decoded))
    for index in range(common):
        if original[index] != decoded[index]:
            return index
    if len(original) != len(decoded):
        return common
    return None


def encode_shape(tokenizer, tokenizer_name, shape):
    versions = []
    for version_index, text in enumerate(shape_texts(shape)):
        encoding = tokenizer.encode(text, add_special_tokens=False)
        ids = [int(value) for value in encoding.ids]
        offsets = [[int(start), int(end)] for start, end in encoding.offsets]
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        cut = first_mismatch(text, decoded)
        if cut is not None:
            print(
                f"[stop-shape] tokenizer={tokenizer_name} shape={shape} "
                f"version={version_index} original={text!r} cut={cut}",
                file=sys.stderr,
            )
            return None
        versions.append([text, ids, offsets])

    reference_length = len(versions[0][1])
    for version_index, (text, ids, _offsets) in enumerate(versions):
        if len(ids) != reference_length:
            cut = min(reference_length, len(ids))
            print(
                f"[stop-shape] tokenizer={tokenizer_name} shape={shape} "
                f"version={version_index} original={text!r} cut={cut} "
                f"token_lengths={len(ids)}!={reference_length}",
                file=sys.stderr,
            )
            return None
    return versions


def make_diff_mask(ids_a, ids_b):
    length_a = len(ids_a)
    length_b = len(ids_b)
    mask = 0
    for index in range(max(length_a, length_b)):
        if (
            index >= length_a
            or index >= length_b
            or ids_a[index] != ids_b[index]
        ):
            mask |= 1 << index
    return mask


def mask_positions(mask):
    positions = []
    while mask:
        bit = mask & -mask
        positions.append(bit.bit_length() - 1)
        mask ^= bit
    return positions


def minimal_hitting_sets(edges):
    unique_edges = set(edges)
    if not unique_edges or 0 in unique_edges:
        return []

    ordered_edges = sorted(unique_edges, key=lambda edge: (popcount(edge), edge))
    reduced_edges = []
    for edge in ordered_edges:
        redundant = False
        for kept_edge in reduced_edges:
            if (kept_edge & edge) == kept_edge:
                redundant = True
                break
        if not redundant:
            reduced_edges.append(edge)

    candidates = {0}
    for edge in reduced_edges:
        bits = []
        remaining = edge
        while remaining:
            bit = remaining & -remaining
            bits.append(bit)
            remaining ^= bit

        next_candidates = set()
        for candidate in candidates:
            if candidate & edge:
                next_candidates.add(candidate)
            else:
                for bit in bits:
                    next_candidates.add(candidate | bit)

        if not next_candidates:
            return []

        ordered_candidates = sorted(
            next_candidates, key=lambda candidate: (popcount(candidate), candidate)
        )
        kept_candidates = []
        for candidate in ordered_candidates:
            is_minimal = True
            for kept in kept_candidates:
                if (kept & candidate) == kept:
                    is_minimal = False
                    break
            if is_minimal:
                kept_candidates.append(candidate)
        candidates = set(kept_candidates)

    return list(candidates)


def analyze_shape(versions):
    count = len(versions)
    max_version = count - 1
    pair_masks = {}
    for left in range(count):
        for right in range(left + 1, count):
            pair_masks[(left, right)] = make_diff_mask(
                versions[left][1], versions[right][1]
            )

    def diff_mask(left, right):
        if left < right:
            return pair_masks[(left, right)]
        return pair_masks[(right, left)]

    set_entries = []
    for m in range(1 << count):
        if (m & 1) == 0 or (m & (1 << max_version)) == 0:
            continue

        selected = [i for i in range(count) if (m >> i) & 1]

        d_pair_masks = []
        for left_index in range(len(selected)):
            for right_index in range(left_index + 1, len(selected)):
                left = selected[left_index]
                right = selected[right_index]
                if (left & 1) != (right & 1):
                    d_pair_masks.append(diff_mask(left, right))

        def build_groups(pairs):
            edges = [diff_mask(left, right) for left, right in pairs]
            d_pair_masks = [
                diff_mask(left, right)
                for left, right in pairs
                if (left & 1) != (right & 1)
            ]
            hitting_sets = minimal_hitting_sets(edges)
            groups = []
            for hit_set in hitting_sets:
                witness_bits = 0
                for d_mask in d_pair_masks:
                    intersection = d_mask & hit_set
                    if (
                        intersection != 0
                        and (intersection & (intersection - 1)) == 0
                    ):
                        witness_bits |= intersection
                groups.append(
                    [
                        mask_positions(hit_set),
                        mask_positions(witness_bits),
                    ]
                )
            groups.sort(key=lambda group: group[0])
            return groups

        relative_zero_pairs = [(0, version) for version in selected if version != 0]
        relative_max_pairs = [
            (max_version, version)
            for version in selected
            if version != max_version
        ]
        all_pairs = [
            (selected[left_index], selected[right_index])
            for left_index in range(len(selected))
            for right_index in range(left_index + 1, len(selected))
        ]

        set_entries.append(
            [
                m,
                build_groups(relative_zero_pairs),
                build_groups(relative_max_pairs),
                build_groups(all_pairs),
            ]
        )

    return {"versions": versions, "sets": set_entries}


def main():
    with open("native.json", "w", encoding="utf-8", newline="\n") as output:
        output.write("{")
        first_tokenizer = True
        for tokenizer_name in ("dec", "qwen", "bloom", "smol"):
            tokenizer = Tokenizer.from_file(tokenizer_name + ".json")
            tokenizer.no_padding()
            tokenizer.no_truncation()

            encoded_shapes = {}
            for shape in ("forward", "reverse", "short"):
                versions = encode_shape(tokenizer, tokenizer_name, shape)
                if versions is not None:
                    encoded_shapes[shape] = versions

            del tokenizer
            gc.collect()

            tokenizer_result = {}
            for shape in ("forward", "reverse", "short"):
                if shape in encoded_shapes:
                    tokenizer_result[shape] = analyze_shape(encoded_shapes[shape])

            del encoded_shapes
            gc.collect()

            if not first_tokenizer:
                output.write(",")
            first_tokenizer = False
            output.write(json.dumps(tokenizer_name, ensure_ascii=False))
            output.write(":")
            json.dump(
                tokenizer_result,
                output,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            output.flush()

            del tokenizer_result
            gc.collect()
        output.write("}")


if __name__ == "__main__":
    main()
