import json
import math
import re
from collections import Counter


def load_inputs():
    with open("passage.json", "r", encoding="utf-8") as f:
        passage = json.load(f)
    with open("questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)
    if not isinstance(questions, list) or len(questions) != 9:
        raise ValueError("questions must have 9 rows")
    for row in questions:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("each question row must have 2 columns")
    return passage, questions


def make_text(passage, lo, hi):
    parts = []
    for number in range(lo, hi + 1):
        key = str(number)
        if key not in passage:
            raise KeyError("missing passage key: " + key)
        parts.append(passage[key])
    return "\n\n".join(parts)


def make_snippets(text):
    matches = list(re.finditer(r"\b0\.08\b", text))
    if len(matches) != 9:
        raise ValueError("expected 9 matches, got %d" % len(matches))

    positions = [m.start() for m in matches]

    windows = []
    for m in matches:
        start = max(0, m.start() - 90)
        end = min(len(text), m.end() + 90)
        windows.append([start, end, text[start:end]])

    separator = re.compile(r"(?<=[.!?])\s+")
    sentence_bounds = []
    prev = 0
    for sep in separator.finditer(text):
        sentence_bounds.append((prev, sep.start()))
        prev = sep.end()
    sentence_bounds.append((prev, len(text)))

    sentences = []
    for m in matches:
        found = None
        for start, end in sentence_bounds:
            if start <= m.start() and m.end() <= end:
                found = (start, end)
                break
        if found is None:
            raise ValueError("sentence containing match not found")
        start, end = found
        sentences.append([start, end, text[start:end]])

    return positions, windows, sentences


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.casefold())


def bm25_matrix(docs, queries):
    tokenized_docs = [tokenize(d) for d in docs]
    lengths = [len(tokens) for tokens in tokenized_docs]
    mean_length = sum(lengths) / 9.0
    if mean_length == 0.0:
        raise ZeroDivisionError("mean document length is zero")

    doc_sets = [set(tokens) for tokens in tokenized_docs]
    matrix = []
    for query in queries:
        query_tokens = tokenize(query)
        idf_cache = {}
        row = []
        for i in range(9):
            tf_counter = Counter(tokenized_docs[i])
            score = 0.0
            for term in query_tokens:
                if term not in idf_cache:
                    df = sum(1 for s in doc_sets if term in s)
                    idf_cache[term] = math.log(
                        1.0 + (9.0 - df + 0.5) / (df + 0.5)
                    )
                tf = tf_counter.get(term, 0)
                if tf > 0:
                    score += (
                        idf_cache[term]
                        * tf
                        * 2.2
                        / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / mean_length))
                    )
            row.append(score)
        matrix.append(row)
    return matrix


def trigram_counter(s):
    folded = s.casefold()
    return Counter(folded[i : i + 3] for i in range(len(folded) - 2))


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = 0.0
    for key, value in a.items():
        other = b.get(key)
        if other is not None:
            dot += value * other
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def trigram_matrix(docs, queries):
    doc_vectors = [trigram_counter(d) for d in docs]
    query_vectors = [trigram_counter(q) for q in queries]
    matrix = []
    for qv in query_vectors:
        row = [float(cosine(dv, qv)) for dv in doc_vectors]
        matrix.append(row)
    return matrix


def main():
    passage, questions = load_inputs()
    ranges = (("0", 8, 19), ("1", 8, 24))
    result = {}

    for j_key, lo, hi in ranges:
        text = make_text(passage, lo, hi)
        positions, windows, sentences = make_snippets(text)
        window_docs = [item[2] for item in windows]
        sentence_docs = [item[2] for item in sentences]
        last_matrix = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for _ in range(9)
        ]

        query_output = {}
        for w in (0, 1):
            queries = [row[w] for row in questions]
            query_output[str(w)] = {
                "wb": bm25_matrix(window_docs, queries),
                "wc": trigram_matrix(window_docs, queries),
                "sb": bm25_matrix(sentence_docs, queries),
                "sc": trigram_matrix(sentence_docs, queries),
                "last": [row[:] for row in last_matrix],
            }

        result[j_key] = {
            "pos": positions,
            "window": windows,
            "sentence": sentences,
            "query": query_output,
        }

    with open("scores.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
