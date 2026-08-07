"""Compare opt-in RoboMME rollout traces and report the first divergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


IGNORED_FIELDS = {"infer_time_ms"}


def load_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def without_ignored_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: without_ignored_fields(item)
            for key, item in value.items()
            if key not in IGNORED_FIELDS
        }
    if isinstance(value, list):
        return [without_ignored_fields(item) for item in value]
    return value


def array_difference(left: Any, right: Any, prefix: str = "") -> str | None:
    if isinstance(left, dict) and isinstance(right, dict):
        if "blake2b_128" in left and "blake2b_128" in right:
            if left["blake2b_128"] == right["blake2b_128"]:
                return None
            if "values" in left and "values" in right:
                left_values = np.asarray(left["values"])
                right_values = np.asarray(right["values"])
                if left_values.shape == right_values.shape:
                    difference = np.abs(left_values - right_values)
                    flat_index = int(np.argmax(difference))
                    index = np.unravel_index(flat_index, difference.shape)
                    return (
                        f"{prefix or 'array'} hash differs; "
                        f"max_abs={float(difference[index]):.9g} at {index}, "
                        f"left={left_values[index]!r}, right={right_values[index]!r}"
                    )
            return f"{prefix or 'array'} hash differs"

        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{prefix}{key} is present on only one side"
            difference = array_difference(
                left[key], right[key], f"{prefix}{key}."
            )
            if difference is not None:
                return difference
        return None

    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{prefix}length differs: {len(left)} != {len(right)}"
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            difference = array_difference(
                left_item, right_item, f"{prefix}{index}."
            )
            if difference is not None:
                return difference
        return None

    if left != right:
        return f"{prefix.rstrip('.')} differs: {left!r} != {right!r}"
    return None


def compare(reference_path: Path, candidate_path: Path) -> bool:
    reference = load_trace(reference_path)
    candidate = load_trace(candidate_path)
    for index, (left, right) in enumerate(zip(reference, candidate)):
        difference = array_difference(
            without_ignored_fields(left), without_ignored_fields(right)
        )
        if difference is not None:
            print(
                f"DIFF {candidate_path.name}: sequence={index}, "
                f"events={left.get('event')}/{right.get('event')}: {difference}"
            )
            return False
    if len(reference) != len(candidate):
        print(
            f"DIFF {candidate_path.name}: event count "
            f"{len(reference)} != {len(candidate)}"
        )
        return False
    print(f"IDENTICAL {candidate_path.name}: {len(reference)} events")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.traces) < 2:
        parser.error("provide a reference trace and at least one candidate")

    reference = args.traces[0]
    print(f"reference: {reference}")
    identical = True
    for candidate in args.traces[1:]:
        identical = compare(reference, candidate) and identical
    if not identical:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
