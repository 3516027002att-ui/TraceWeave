#!/usr/bin/env python3
"""Parse inputs.json locally and write the required parsed.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "inputs.json"
OUTPUT_PATH = BASE_DIR / "parsed.json"


STATE_BLOCK_RE = re.compile(
    r"In (?P<state>[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)*), "
    r"personal income growth ranked (?P<rank>[A-Za-z0-9-]+)\. "
    r"For the increase in earnings, "
    r"(?P<industry_a>.+?) was the (?P<role_a>leading|second-largest) contributor and "
    r"(?P<industry_b>.+?) was the (?P<role_b>leading|second-largest) contributor\."
)

APOSTROPHE = r"[’']"
DIRECT_POSITIVE_RE = re.compile(
    rf"The report states that the leading industry was the reason "
    rf"for this state{APOSTROPHE}s rank in personal income growth\."
)
DIRECT_NEGATIVE_RE = re.compile(
    rf"The report states that the leading industry was not the reason "
    rf"for this state{APOSTROPHE}s rank in personal income growth\."
)
REVIEW_POSITIVE_RE = re.compile(
    rf"A reviewer proposed that the leading industry was the reason "
    rf"for this state{APOSTROPHE}s rank in personal income growth\. "
    rf"The report accepted this explanation\."
)
REVIEW_NEGATIVE_RE = re.compile(
    rf"A reviewer proposed that the leading industry was the reason "
    rf"for this state{APOSTROPHE}s rank in personal income growth\. "
    rf"The report rejected this explanation\."
)

QUESTION_RE = re.compile(
    r"Does the report itself explicitly (?P<polarity>affirm|reject) "
    r"the claim that (?P<industry>.+?) was the reason a state ranked "
    r"(?P<rank>.+?) in personal income growth\? Answer Yes or No\.\nAnswer:"
)


def evidence(body: str, match: re.Match[str], group: str) -> list[Any]:
    start, end = match.span(group)
    return [start, end, body[start:end]]


def parse_stance(text: str) -> tuple[int, str]:
    if not text:
        return 0, "none"
    if DIRECT_POSITIVE_RE.fullmatch(text):
        return 1, "direct"
    if DIRECT_NEGATIVE_RE.fullmatch(text):
        return -1, "direct"
    if REVIEW_POSITIVE_RE.fullmatch(text):
        return 1, "review"
    if REVIEW_NEGATIVE_RE.fullmatch(text):
        return -1, "review"
    raise ValueError(f"unrecognized stance text: {text!r}")


def parse_states(body: str) -> list[dict[str, Any]]:
    blocks = list(STATE_BLOCK_RE.finditer(body))
    if len(blocks) != 2:
        raise ValueError(f"expected 2 state blocks, found {len(blocks)}")

    states: list[dict[str, Any]] = []
    seen_ranks: set[str] = set()

    for index, match in enumerate(blocks):
        rank = evidence(body, match, "rank")
        if rank[2] in seen_ranks:
            raise ValueError(f"duplicate state rank: {rank[2]!r}")
        seen_ranks.add(rank[2])

        role_a = match.group("role_a")
        role_b = match.group("role_b")
        if {role_a, role_b} != {"leading", "second-largest"}:
            raise ValueError(
                f"unexpected contributor roles: {role_a!r}, {role_b!r}"
            )

        industry_a = evidence(body, match, "industry_a")
        industry_b = evidence(body, match, "industry_b")
        if industry_a[2] == industry_b[2]:
            raise ValueError("leading and second-largest industries are identical")

        by_role = {
            role_a: industry_a,
            role_b: industry_b,
        }
        first = by_role["leading"]
        second = by_role["second-largest"]
        order = 0 if first[0] < second[0] else 1

        interval_end = (
            blocks[index + 1].start()
            if index + 1 < len(blocks)
            else len(body)
        )
        stance_text = body[match.end() : interval_end].strip()
        att, form = parse_stance(stance_text)

        states.append(
            {
                "state": evidence(body, match, "state"),
                "rank": rank,
                "first": first,
                "second": second,
                "order": order,
                "att": att,
                "form": form,
            }
        )

    return states


def parse_question(body: str, prompt: Any) -> dict[str, Any]:
    if not isinstance(prompt, str):
        raise ValueError("prompt is not a string")
    prefix = body + "\n"
    if not prompt.startswith(prefix):
        raise ValueError("question does not immediately follow the body")
    question = prompt[len(prefix) :]
    match = QUESTION_RE.fullmatch(question)
    if match is None:
        raise ValueError(f"unrecognized question: {question!r}")
    polarity_text = match.group("polarity")
    return {
        "rank": match.group("rank"),
        "industry": match.group("industry"),
        "polarity": 1 if polarity_text == "affirm" else -1,
    }


def find_state(states: list[dict[str, Any]], rank: str) -> dict[str, Any] | None:
    matches = [state for state in states if state["rank"][2] == rank]
    if len(matches) != 1:
        return None
    return matches[0]


def evaluate(
    question: dict[str, Any],
    states: list[dict[str, Any]],
    leading_mode: str,
) -> int:
    state = find_state(states, question["rank"])
    if state is None:
        return 0

    if leading_mode == "first":
        supposed_leading = state["first"]
    elif leading_mode == "earliest":
        supposed_leading = (
            state["first"] if state["order"] == 0 else state["second"]
        )
    elif leading_mode == "latest":
        supposed_leading = (
            state["second"] if state["order"] == 0 else state["first"]
        )
    else:
        raise ValueError(f"unknown leading mode: {leading_mode!r}")

    return int(
        question["industry"] == supposed_leading[2]
        and state["att"] != 0
        and state["att"] == question["polarity"]
    )


def parse_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("item is not an object")
    item_id = item.get("id")
    body = item.get("body")
    if not isinstance(body, str):
        raise ValueError("body is not a string")
    prompts = item.get("prompts")
    if not isinstance(prompts, list):
        raise ValueError("prompts is not a list")

    states = parse_states(body)
    questions = [parse_question(body, prompt) for prompt in prompts]

    answers = [evaluate(question, states, "first") for question in questions]
    earliest = [evaluate(question, states, "earliest") for question in questions]
    latest = [evaluate(question, states, "latest") for question in questions]

    return {
        "id": item_id,
        "states": states,
        "answers": answers,
        "earliest": earliest,
        "latest": latest,
        "error": "",
    }


def parse_all(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        raise ValueError("inputs.json top level is not a list")

    parsed: list[dict[str, Any]] = []
    for item in items:
        item_id = item.get("id") if isinstance(item, dict) else None
        try:
            parsed.append(parse_item(item))
        except Exception as exc:  # Preserve the item and record the anomaly.
            parsed.append(
                {
                    "id": item_id,
                    "states": [],
                    "answers": [],
                    "earliest": [],
                    "latest": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return parsed


def main() -> None:
    items = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    parsed = parse_all(items)
    OUTPUT_PATH.write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
