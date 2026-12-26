import json
from itertools import product


def main():
    ref_word = (2, 1, 1, 2, 1, 1)
    ref_choices = (1, 1, 1, 1)
    candidates = ((0, 1), (1, 2), (3, 4), (4, 5))

    word_options = []
    for keep in range(64):
        domains = []
        for j in range(6):
            if (keep >> j) & 1:
                domains.append((ref_word[j],))
            else:
                domains.append((0, 1, 2))
        word_options.append(list(product(*domains)))

    choice_options = []
    for mask in range(16):
        domains = []
        for i in range(4):
            if (mask >> i) & 1:
                domains.append((1,))
            else:
                domains.append((0, 1))
        choice_options.append(list(product(*domains)))

    ref_values = tuple(
        ref_word[candidates[i][ref_choices[i]]] for i in range(4)
    )

    rows = []
    for same in (0, 1):
        for mask in range(16):
            choices_list = choice_options[mask]
            for keep in range(64):
                words_list = word_options[keep]
                n = 0
                x_values = set()
                value_tuples = set()
                choice_vectors = set()
                joint_values = set()

                for words in words_list:
                    x = words[1]
                    for choices in choices_list:
                        values = tuple(
                            words[candidates[i][choices[i]]] for i in range(4)
                        )
                        if same and not (
                            values[0] == values[3]
                            and values[1] == values[2]
                        ):
                            continue
                        n += 1
                        x_values.add(x)
                        value_tuples.add(values)
                        choice_vectors.add(choices)
                        joint_values.add((values, choices))

                if ref_word not in words_list:
                    raise AssertionError("reference word missing")
                if ref_choices not in choices_list:
                    raise AssertionError("reference choices missing")
                if same and not (
                    ref_values[0] == ref_values[3]
                    and ref_values[1] == ref_values[2]
                ):
                    raise AssertionError("reference violates same")
                if ref_word[1] not in x_values:
                    raise AssertionError("reference x missing")
                if ref_values not in value_tuples:
                    raise AssertionError("reference values missing")
                if ref_choices not in choice_vectors:
                    raise AssertionError("reference choices projection missing")
                if (ref_values, ref_choices) not in joint_values:
                    raise AssertionError("reference joint missing")

                rows.append(
                    [
                        same,
                        mask,
                        keep,
                        n,
                        len(x_values),
                        len(value_tuples),
                        len(choice_vectors),
                        len(joint_values),
                    ]
                )

    if len(rows) != 2048:
        raise AssertionError("unexpected row count")

    text = "[\n" + ",\n".join(
        json.dumps(row, separators=(",", ":")) for row in rows
    ) + "\n]\n"

    with open("answers.json", "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
