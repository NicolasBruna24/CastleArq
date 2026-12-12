# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
"""Explicit removal of complete, client-authorized historical rounds."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextCompaction:
    initial_input_tokens: int
    compacted_input_tokens: int
    discarded_turns: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "initial_input_tokens": self.initial_input_tokens,
            "compacted_input_tokens": self.compacted_input_tokens,
            "discarded_turns": list(self.discarded_turns),
        }


def validate_discardable_turns(value: object, messages: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
    latest = sum(message["role"] == "user" for message in messages) - 1
    if (not isinstance(value, list) or not value
            or any(type(index) is not int or not 0 <= index < latest for index in value)
            or len(set(value)) != len(value)):
        raise ValueError("Expected unique indexes of earlier complete user rounds")
    return tuple(sorted(value))


def retained_indices(messages: Sequence[Mapping[str, object]], discarded: tuple[int, ...]) -> tuple[int, ...]:
    # The normalized history starts each round with a user message. Tool
    # interactions inside a round share that index with their initiating user.
    discarded = validate_discardable_turns(list(discarded), messages)
    turn = -1
    retained = []
    for index, message in enumerate(messages):
        if message["role"] == "user":
            turn += 1
        if turn not in discarded:
            retained.append(index)
    return tuple(retained)
