# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
"""Context selection from the pinned llama.cpp memory planner."""

import re
from collections.abc import Callable
from dataclasses import dataclass


RESIDENT_CONTEXT_MIN = 16384
RESIDENT_CONTEXT_MAX = 65536
CONTEXT_STEP = 256
CONTEXT_RESERVE = 1

_MIB = 1024**2
_VRAM_LIMIT_MIB = 24 * 1024
_DEVICE_HEADROOM_MIB = 2 * 1024
_LOAD_MARGIN_MIB = 1024
_HOST_MIN_MIB = 16 * 1024
_HOST_HEADROOM_MIB = 12 * 1024


class ResidentContextEstimateError(ValueError):
    """The resident context cannot be estimated or fitted safely."""


@dataclass(frozen=True)
class MemoryBreakdown:
    model_mib: int
    context_mib: int
    compute_mib: int

    @property
    def total_mib(self) -> int:
        return self.model_mib + self.context_mib + self.compute_mib


@dataclass(frozen=True)
class ResidentMemoryEstimate:
    vram: MemoryBreakdown
    host: MemoryBreakdown


@dataclass(frozen=True)
class ResidentContextEstimate:
    native_tokens: int
    recommended_tokens: int
    memory: ResidentMemoryEstimate

    def confirmed(self, effective: int, max_output: int) -> dict[str, int]:
        return {
            "native_tokens": self.native_tokens,
            "recommended_tokens": self.recommended_tokens,
            "requested_tokens": self.recommended_tokens,
            "effective_tokens": effective,
            "max_output_tokens": max_output,
            "input_tokens_at_max_output": effective - max_output - CONTEXT_RESERVE,
            "reserved_tokens": CONTEXT_RESERVE,
        }


def resident_context_size_valid(size: object) -> bool:
    return type(size) is int and RESIDENT_CONTEXT_MIN <= size <= RESIDENT_CONTEXT_MAX and size % CONTEXT_STEP == 0


def parse_fit_print(stdout: str, device: str) -> ResidentMemoryEstimate:
    """Read build 10666's stdout rows: device, model, context and compute MiB."""
    rows = {}
    for line in stdout.strip().splitlines():
        columns = line.split()
        if (len(columns) != 4 or columns[0] not in (device, "Host") or columns[0] in rows
                or any(re.fullmatch(r"[0-9]{1,9}", value) is None for value in columns[1:])):
            raise ResidentContextEstimateError("incomplete llama-fit-params memory breakdown")
        rows[columns[0]] = MemoryBreakdown(*(int(value) for value in columns[1:]))
    if rows.keys() != {device, "Host"} or any(
        value <= 0 for value in (rows[device].model_mib, rows[device].context_mib, rows[device].compute_mib)
    ):
        raise ResidentContextEstimateError("incomplete llama-fit-params memory breakdown")
    return ResidentMemoryEstimate(rows[device], rows["Host"])


def select_resident_context(
    native_tokens: int | None, vram_available_mib: int | None, ram_available_bytes: int | None,
    probe: Callable[[int], ResidentMemoryEstimate],
) -> ResidentContextEstimate:
    if vram_available_mib is None or ram_available_bytes is None:
        raise ResidentContextEstimateError("incomplete free VRAM or available RAM evidence")
    if type(native_tokens) is not int or native_tokens <= 0:
        raise ResidentContextEstimateError("incomplete GGUF native context evidence")
    ceiling = min(native_tokens, RESIDENT_CONTEXT_MAX) // CONTEXT_STEP
    minimum = RESIDENT_CONTEXT_MIN // CONTEXT_STEP
    if ceiling < minimum:
        raise ResidentContextEstimateError("GGUF native context is below the resident profile minimum")

    vram_budget = min(vram_available_mib - _DEVICE_HEADROOM_MIB, _VRAM_LIMIT_MIB) - _LOAD_MARGIN_MIB
    ram_available_mib = ram_available_bytes // _MIB
    host_budget = ram_available_mib - _HOST_HEADROOM_MIB - _LOAD_MARGIN_MIB
    if vram_budget <= 0 or ram_available_mib < _HOST_MIN_MIB:
        raise ResidentContextEstimateError("insufficient resources for the resident profile")

    def fits(estimate: ResidentMemoryEstimate) -> bool:
        return estimate.vram.total_mib <= vram_budget and estimate.host.total_mib <= host_budget

    high = probe(ceiling * CONTEXT_STEP)
    if fits(high):
        return ResidentContextEstimate(native_tokens, ceiling * CONTEXT_STEP, high)
    if ceiling == minimum:
        raise ResidentContextEstimateError("the minimum resident context exceeds the memory budget")
    best = probe(RESIDENT_CONTEXT_MIN)
    if not fits(best):
        raise ResidentContextEstimateError("the minimum resident context exceeds the memory budget")

    # Search the aligned interval and keep only sizes the native planner evaluated.
    while ceiling - minimum > 1:
        midpoint = (minimum + ceiling) // 2
        estimate = probe(midpoint * CONTEXT_STEP)
        if fits(estimate):
            minimum, best = midpoint, estimate
        else:
            ceiling = midpoint
    return ResidentContextEstimate(native_tokens, minimum * CONTEXT_STEP, best)
